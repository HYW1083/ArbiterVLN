"""SR / SPL / OS / NE of an evaluation directory (the shard*.jsonl files of arbiter_eval.py), overall and per scene.

    python scripts/summarize_eval.py --output_dir results/arbiter/r2r_val_unseen

As the official evaluation, an episode with a non-finite metric is left out of the means; the count is printed.
"""
import argparse
import collections
import glob
import json
import math
import os


def load(output_dir):
    records = {}
    for path in sorted(glob.glob(os.path.join(output_dir, "shard*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                records[record["episode_id"]] = record
    return list(records.values())


def row(records):
    finite = [r for r in records if all(math.isfinite(r[k]) for k in ("success", "spl", "distance_to_goal"))]
    n = max(len(finite), 1)
    return {
        "n": len(finite),
        "SR": 100 * sum(r["success"] for r in finite) / n,
        "SPL": 100 * sum(r["spl"] for r in finite) / n,
        "OS": 100 * sum(r["oracle_success"] for r in finite) / n,
        "NE": sum(r["distance_to_goal"] for r in finite) / n,
        "steps": sum(r["steps"] for r in finite) / n,
    }


def show(name, stats):
    print(f"{name:14s} n={stats['n']:5d}  SR {stats['SR']:6.2f}  SPL {stats['SPL']:6.2f}  OS {stats['OS']:6.2f}  "
          f"NE {stats['NE']:5.2f}  steps {stats['steps']:6.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_steps", type=int, default=162)
    args = parser.parse_args()
    records = load(args.output_dir)
    if not records:
        print("no finished episodes")
        return
    show("all", row(records))
    print(f"episodes {len(records)}, non-finite {len(records) - row(records)['n']}, "
          f"hit step limit {sum(r['steps'] >= args.max_steps for r in records)}, calls {sum(r['calls'] for r in records)}, "
          f"no_match actions {sum(r['no_match'] for r in records)}, "
          f"mean collisions {sum(r['collisions'] for r in records) / len(records):.2f}, "
          f"mean s/call {sum(r['seconds'] for r in records) / max(sum(r['calls'] for r in records), 1):.2f}")
    by_scene = collections.defaultdict(list)
    for record in records:
        by_scene[record["scene"]].append(record)
    for scene in sorted(by_scene):
        show(scene, row(by_scene[scene]))


if __name__ == "__main__":
    main()
