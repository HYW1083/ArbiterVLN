"""Paired comparison of evaluation runs on the same episodes (e.g. a policy alone vs the policy with ArbiterVLN).

    python tools/paired_test.py RUN BASE [OTHER ...]

Each argument is a result directory in one of three layouts, detected from its contents:
  Uni-NaVid   <dir>/log/stats_<id>.json    (success, spl, oracle_success, distance_to_goal, id)
  CorrectNav  <dir>/shard*.jsonl            (one episode per line: episode_id, success, spl, oracle_success, distance_to_goal)
  StreamVLN   <dir>/shard*/result.json      (one episode per line: episode_id, success, spl, os, ne)
Prints SR / SPL / OS / NE of every run on all its episodes and on the episodes common to all runs, then RUN against each
other run on the common episodes: the SR difference, wins (episodes only RUN solves) / losses, and the exact two-sided
McNemar p-value.
"""
import glob
import json
import math
import os
import sys


def load(d):
    """{episode id: (success, spl, oracle success, navigation error)}."""
    eps = {}
    for f in glob.glob(os.path.join(d, "log", "stats_*.json")):
        x = json.load(open(f))
        eps[str(x["id"])] = (x["success"] > 0, x["spl"], x["oracle_success"] > 0, x["distance_to_goal"])
    if eps:
        return eps
    for f in glob.glob(os.path.join(d, "shard*.jsonl")):
        for line in open(f):
            x = json.loads(line)
            if "success" in x:
                eps[str(x["episode_id"])] = (x["success"] > 0, x["spl"], x["oracle_success"] > 0, x["distance_to_goal"])
    if eps:
        return eps
    for f in glob.glob(os.path.join(d, "shard*", "result.json")):
        for line in open(f):
            x = json.loads(line)
            if "success" in x and "episode_id" in x:
                eps[str(x["episode_id"])] = (x["success"] > 0, x["spl"], x["os"] > 0, x["ne"])
    return eps


def stats(eps, keys):
    n = len(keys)
    return n, *(100 * sum(eps[k][i] for k in keys) / n for i in (0, 1, 2)), sum(eps[k][3] for k in keys) / n


def mcnemar(w, l):
    n = w + l
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    runs = [d.rstrip("/") for d in sys.argv[1:]]
    assert len(runs) >= 2, __doc__
    data = {d: load(d) for d in runs}
    names = {d: os.path.basename(d) for d in runs}
    common = sorted(set.intersection(*(set(e) for e in data.values())))
    print("episodes: " + ", ".join(f"{names[d]} {len(data[d])}" for d in runs) + f"; common {len(common)}")
    for label, pick in (("all its episodes", None), ("common episodes", common)):
        for d in runs:
            keys = sorted(data[d]) if pick is None else pick
            n, sr, spl, os_, ne = stats(data[d], keys)
            print(f"{names[d]:34s} n={n}  SR {sr:5.2f}  SPL {spl:5.2f}  OS {os_:5.2f}  NE {ne:5.2f}   ({label})")
    a = runs[0]
    for b in runs[1:]:
        w = sum(data[a][k][0] and not data[b][k][0] for k in common)
        l = sum(data[b][k][0] and not data[a][k][0] for k in common)
        print(f"{names[a]} vs {names[b]}: SR {100 * (w - l) / len(common):+.2f}, wins {w} / losses {l}, "
              f"exact McNemar p={mcnemar(w, l):.3g}")


if __name__ == "__main__":
    main()
