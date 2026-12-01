"""Step 3 of a critic dataset (StreamVLN, CorrectNav): the Move Critic's per-call inputs other than the views, aligned
with the rows (policy calls) of <dataset>/cache (step 1). Writes <dataset>/index/index.npz and instructions.json.

For a call at step s of its episode, the critic sees the views StreamVLN itself keeps at that call:
  memory rows  StreamVLN restarts its dialogue every 32 steps; at the window start w = 32 * (s // 32) > 0 it adds
               8 frames sampled from steps range(0, w, w // 8) as memory, kept for the whole window
  window rows  the calls of the current window, steps w, w + 4, ..., s (one view per call; the last is the current view)
Calls happen every 4 steps from step 0, so every memory and window step is a call row. Also stored: the last 8 executed
actions, the goal in the agent frame (right, forward, up, distance) and its bearing bin (24 bins, for the auxiliary
target), and the distance to the reference path.

    python -m arbitervln.data.build_index --collect runs/streamvln/collect/r2r --out runs/streamvln/critic_data/r2r \
        --episodes data/datasets/R2R_VLNCE_v1-3/train/train.json.gz
"""
import argparse
import glob
import gzip
import json
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402

WINDOW, MEMORY, RECENT, BINS = 32, 8, 8, 24


def path_distance(p, path):
    if len(path) == 1:
        return float(np.linalg.norm(p - path[0]))
    a, b = path[:-1], path[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t[:, None] * ab), axis=1).min())


def goal_in_agent_frame(position, heading, goal):
    """From the logged heading (degrees): right, forward, up, distance."""
    v = np.asarray(goal, np.float64) - np.asarray(position, np.float64)
    h = np.radians(heading)
    right, forward = np.array([np.cos(h), 0.0, -np.sin(h)]), np.array([-np.sin(h), 0.0, -np.cos(h)])
    return np.array([v @ right, v @ forward, v[1], np.linalg.norm(v)], np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", required=True, help="collect run directory (trajectories_shard*.jsonl)")
    parser.add_argument("--out", required=True, help="critic dataset directory with cache/ from step 1")
    parser.add_argument("--episodes", required=True, help="VLN-CE dataset file of the collected split (.json.gz)")
    args = parser.parse_args()
    out = os.path.join(args.out, "index")
    os.makedirs(out, exist_ok=True)

    meta = np.load(os.path.join(args.out, "cache", "meta.npz"))
    names, sizes, steps = list(meta["name"]), meta["size"].astype(int), meta["step"].astype(int)
    n = len(steps)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    episodes = {str(e["episode_id"]): e for e in json.load(gzip.open(args.episodes))["episodes"]}
    logs = {}
    for f in glob.glob(os.path.join(args.collect, "**", "trajectories_shard*.jsonl"), recursive=True):
        for line in open(f):
            log = json.loads(line)
            logs[(log["scene_id"], str(log["episode_id"]))] = log

    mem = np.full((n, MEMORY), -1, np.int32)
    win = np.full((n, WINDOW // 4), -1, np.int32)
    recent = np.full((n, RECENT), -1, np.int8)
    goal_rel = np.zeros((n, 4), np.float32)
    dev = np.zeros(n, np.float32)
    instructions = []
    for e, (name, size, off) in enumerate(zip(names, sizes, offsets)):
        scene, eid = name[:-4].rsplit("_", 1)
        log, ep = logs[(scene, eid)], episodes[eid]
        assert ep["scene_id"].split("/")[1] == scene and len(log["decisions"]) == size, name
        instructions.append(ep["instruction"]["instruction_text"])
        goal_rel[off:off + size] = [goal_in_agent_frame(log["positions"][s], log["headings"][s], ep["goals"][0]["position"])
                                    for s in steps[off:off + size].tolist()]
        path, positions = np.asarray(ep["reference_path"], float), np.asarray(log["positions"], float)
        row_of = {int(s): off + i for i, s in enumerate(steps[off:off + size])}
        for i in range(size):
            r, s = off + i, int(steps[off + i])
            assert log["decisions"][i]["step"] == s
            w = WINDOW * (s // WINDOW)
            if w > 0:
                mem[r] = [row_of[t] for t in range(0, w, w // MEMORY)]
            rows = [row_of[t] for t in range(w, s + 1, 4)]
            win[r, :len(rows)] = rows
            acts = log["actions"][max(0, s - RECENT):s]
            recent[r, RECENT - len(acts):] = acts
            dev[r] = path_distance(positions[s], path)
    bearing = np.degrees(np.arctan2(goal_rel[:, 0], goal_rel[:, 1]))  # 0 = ahead, + = right
    goal_bin = (np.floor((bearing + 180.0 + 7.5) / (360.0 / BINS)) % BINS).astype(np.int16)  # bin 12 = straight ahead
    np.savez(os.path.join(out, "index.npz"), mem=mem, win=win, recent=recent, goal_rel=goal_rel, bearing=bearing,
             goal_bin=goal_bin, dev=dev, episode=meta["episode"], step=steps, scene=meta["scene"])
    json.dump(instructions, open(os.path.join(out, "instructions.json"), "w"))
    print(f"{n} calls, {len(names)} episodes | memory views in {np.mean(mem[:, 0] >= 0):.1%} of calls | "
          f"window views per call {np.mean((win >= 0).sum(1)):.2f}")


if __name__ == "__main__":
    main()
