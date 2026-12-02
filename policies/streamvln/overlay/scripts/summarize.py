"""Summarise a sharded StreamVLN run: SR / SPL / OS / NE from the shards' result.json and, for RxR-CE, nDTW / SDTW
from the logged trajectories.

nDTW follows VLN-CE: exact DTW between the deduplicated agent positions and the guide's dense ground-truth locations,
nDTW = exp(-DTW / (len(gt) * 3.0)), SDTW = success * nDTW.

    python scripts/summarize.py --output_path runs/streamvln/rxr_val_unseen \
        --gt_path data/datasets/RxR_VLNCE_v0/val_unseen/val_unseen_guide_gt.json.gz
"""
import argparse
import glob
import gzip
import json
import math
import os

import numpy as np

SUCCESS_DISTANCE = 3.0


def iter_json_objects(path):
    """streamvln_eval appends its summary to result.json, so records are decoded as a stream of JSON objects."""
    decoder = json.JSONDecoder()
    with open(path) as f:
        text = f.read()
    i = 0
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        obj, i = decoder.raw_decode(text, i)
        yield obj


def load_results(output_path):
    """(scene_id, episode_id) -> per-episode result, across all shards."""
    results = {}
    for path in glob.glob(os.path.join(output_path, "**", "result.json"), recursive=True):
        for obj in iter_json_objects(path):
            if "scene_id" in obj:
                results[(obj["scene_id"], str(obj["episode_id"]))] = obj
    return results


def load_trajectories(output_path):
    """(scene_id, episode_id) -> per-step log of sharded_eval.py, across all shards."""
    trajectories = {}
    for path in glob.glob(os.path.join(output_path, "**", "trajectories_*.jsonl"), recursive=True):
        for obj in iter_json_objects(path):
            trajectories[(obj["scene_id"], str(obj["episode_id"]))] = obj
    return trajectories


def dtw(a, b):
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        row, prev = acc[i], acc[i - 1]
        c = cost[i - 1]
        for j in range(1, m + 1):
            row[j] = c[j - 1] + min(prev[j], row[j - 1], prev[j - 1])
    return acc[n, m]


def dedupe(positions):
    out = [positions[0]]
    for p in positions[1:]:
        if p != out[-1]:
            out.append(p)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--gt_path", default="none", help='RxR-CE nDTW ground truth (.json.gz); "none" skips nDTW / SDTW')
    args = parser.parse_args()

    gt = {}
    if args.gt_path != "none":
        with gzip.open(args.gt_path, "rt") as f:
            gt = json.load(f)
    results = load_results(args.output_path)
    trajectories = load_trajectories(args.output_path)
    if not results:
        print("no finished episodes yet")
        return

    ndtw, sdtw = [], []
    for key, r in results.items():
        if key not in trajectories or key[1] not in gt:
            continue
        agent = np.asarray(dedupe(trajectories[key]["positions"]))
        gt_locations = np.asarray(gt[key[1]]["locations"])
        score = math.exp(-dtw(agent, gt_locations) / (len(gt_locations) * SUCCESS_DISTANCE))
        ndtw.append(score)
        sdtw.append(r["success"] * score)

    def mean(field):
        # An agent that ends on a navmesh island cut off from the goal gets distance inf and SPL nan; SPL counts as 0.
        return 100 * float(np.mean(np.nan_to_num([r[field] for r in results.values()], nan=0.0)))

    ne = np.array([r["ne"] for r in results.values()], dtype=float)
    unreachable = int(np.sum(~np.isfinite(ne)))
    print(f"episodes: {len(results)}")
    print(f"SR {mean('success'):.2f} | SPL {mean('spl'):.2f} | OS {mean('os'):.2f} | NE {ne[np.isfinite(ne)].mean():.2f}"
          + (f" (over finite; {unreachable} episodes ended unreachable from the goal)" if unreachable else ""))
    if ndtw:
        print(f"nDTW {100 * np.mean(ndtw):.2f} | SDTW {100 * np.mean(sdtw):.2f}")


if __name__ == "__main__":
    main()
