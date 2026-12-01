"""Uni-NaVid collect (ARBITER_MODE=collect) -> a critic dataset in the layout arbitervln reads:
  <out>/cache/meta.npz   per call: actions [13, 4] (-1 padded), cost, logp, model_index (the policy's own candidate), chosen,
                         explored, step, d_now (geodesic distance at the call); per episode: name "<scene>_<episode>.npz",
                         size; per call: scene and episode
  <out>/cache/z.npy      [calls, 13, 4096] float16: layer 16 at each candidate's last action token
  <out>/index/index.npz  window rows = the last 8 calls including the current one (Uni-NaVid decides every 2 steps and sees
                         every earlier frame, compressed); memory rows = up to 8 calls spread evenly over the calls before the
                         window; the last 8 executed actions; the goal in the agent frame (right, forward, up, distance) from
                         the logged pose, its bearing and 24-bin class; the distance to the reference path.
                         instructions.json: one per episode.
The views (<out>/views/frames8.npy) come from encode_critic_views.py. Episodes are those with a decision log (written last,
so complete). Each call's step must equal the actions executed before it, which is checked. --delete_features removes each
raw feature file once its rows are copied and read back equal (the cache holds the same numbers); a rerun after a crash then
resumes: with the same episodes in the same order (cache/order.json) it reopens z.npy and keeps the rows whose raw file is gone.
Only numpy is needed.

    python build_critic_data.py --collect results/collect/r2r \
        --episodes data/datasets/R2R_VLNCE_v1-3/train/train.json.gz --out critic_data/uninavid/r2r
"""
import argparse
import gzip
import json
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402

STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
CANDIDATES = [[STOP]] + [[a, b] for a in (FORWARD, LEFT, RIGHT) for b in (STOP, FORWARD, LEFT, RIGHT)]  # the agent's order
WINDOW, MEMORY, RECENT, BINS = 8, 8, 8, 24


def rotate(q, v):
    """Vector v rotated by the unit quaternion q = (w, x, y, z)."""
    w, u = q[0], np.asarray(q[1:], np.float64)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def goal_in_agent_frame(position, rotation, goal):
    """right, forward, up, distance (the agent looks along -z)."""
    v = np.asarray(goal, np.float64) - np.asarray(position, np.float64)
    right, forward = rotate(rotation, np.array([1.0, 0.0, 0.0])), rotate(rotation, np.array([0.0, 0.0, -1.0]))
    return np.array([v @ right, v @ forward, v[1], np.linalg.norm(v)], np.float32)


def path_distance(p, path):
    if len(path) == 1:
        return float(np.linalg.norm(p - path[0]))
    a, b = path[:-1], path[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t[:, None] * ab), axis=1).min())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", required=True, help="a collect run directory (decisions/, features/)")
    parser.add_argument("--episodes", required=True, help="the VLN-CE episodes file of that split (.json.gz)")
    parser.add_argument("--out", required=True, help="critic dataset directory")
    parser.add_argument("--layer", type=int, default=16, help="the stored layer used as z")
    parser.add_argument("--delete_features", action="store_true")
    args = parser.parse_args()
    cache, index = os.path.join(args.out, "cache"), os.path.join(args.out, "index")
    os.makedirs(cache, exist_ok=True)
    os.makedirs(index, exist_ok=True)

    episodes = {str(e["episode_id"]): e for e in json.load(gzip.open(args.episodes))["episodes"]}
    ids = sorted(f[:-6] for f in os.listdir(os.path.join(args.collect, "decisions")) if f.endswith(".jsonl"))
    logs, names = {}, {}
    for eid in ids:
        logs[eid] = [json.loads(line) for line in open(os.path.join(args.collect, "decisions", f"{eid}.jsonl"))]
        names[eid] = f"{episodes[eid]['scene_id'].split('/')[1]}_{eid}.npz"
    ids.sort(key=lambda e: names[e])  # by "<scene>_<episode>.npz", as arbitervln.data.build_cache orders episodes
    sizes = np.array([len(logs[e]) for e in ids])
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    n, k = int(offsets[-1]), len(CANDIDATES)
    print(f"{len(ids)} episodes, {n} calls", flush=True)

    order_file = os.path.join(cache, "order.json")
    resume = os.path.exists(order_file) and json.load(open(order_file)) == ids
    missing = [e for e in ids if not os.path.exists(os.path.join(args.collect, "features", f"{e}.npz"))]
    assert resume or not missing, f"{len(missing)} raw feature files are gone but there is no matching cache to resume from"
    if not resume:
        json.dump(ids, open(order_file, "w"))
    z = np.lib.format.open_memmap(os.path.join(cache, "z.npy"), "r+" if resume else "w+", np.float16, (n, k, 4096))
    assert z.shape == (n, k, 4096), z.shape
    print(f"{'resuming' if resume else 'new cache'}: {len(missing)} episodes already copied", flush=True)
    cand = np.full((k, 4), -1, np.int8)
    for j, c in enumerate(CANDIDATES):
        cand[j, :len(c)] = c
    meta = {"actions": np.broadcast_to(cand, (n, k, 4)).copy(), "cost": np.zeros((n, k), np.float32),
            "logp": np.zeros((n, k), np.float32), "model_index": np.zeros(n, np.int16), "chosen": np.zeros(n, np.int16),
            "explored": np.zeros(n, bool), "step": np.zeros(n, np.int32), "d_now": np.zeros(n, np.float32)}
    mem = np.full((n, MEMORY), -1, np.int32)
    win = np.full((n, WINDOW), -1, np.int32)
    recent = np.full((n, RECENT), -1, np.int8)
    goal_rel = np.zeros((n, 4), np.float32)
    dev = np.zeros(n, np.float32)
    instructions = []
    deleted = 0
    for e, eid in enumerate(ids):
        off, log, ep = int(offsets[e]), logs[eid], episodes[eid]
        rows = slice(off, off + len(log))
        feature_file = os.path.join(args.collect, "features", f"{eid}.npz")
        copied = not os.path.exists(feature_file)  # resumed: copied and deleted by the earlier run
        if copied:
            assert np.abs(z[rows].astype(np.float32)).sum((-1, -2)).all(), f"{eid}: raw features gone and its cache rows empty"
        else:
            f = np.load(feature_file)
            layer = list(f["layers"]).index(args.layer)
            assert f["candidates"].shape[:2] == (len(log), k), (eid, f["candidates"].shape)
            z[rows] = f["candidates"][:, :, layer]
        meta["cost"][rows] = [d["cost"] for d in log]
        meta["logp"][rows] = [d["logp"] for d in log]
        meta["model_index"][rows] = [d["policy"] for d in log]
        meta["chosen"][rows] = [d["chosen"] for d in log]
        meta["explored"][rows] = [d["explored"] for d in log]
        meta["step"][rows] = [d["step"] for d in log]
        meta["d_now"][rows] = [d["dtg"] if d["dtg"] is not None and np.isfinite(d["dtg"]) else np.inf for d in log]
        instructions.append(ep["instruction"]["instruction_text"])
        goal, path = ep["goals"][0]["position"], np.asarray(ep["reference_path"], np.float64)
        executed = []
        for i, d in enumerate(log):
            r = off + i
            assert d["step"] == len(executed), (eid, i, d["step"], len(executed))
            first = max(0, i - WINDOW + 1)
            win[r, :i - first + 1] = np.arange(off + first, r + 1)
            if first > 0:
                pick = np.unique(np.linspace(0, first - 1, min(MEMORY, first)).round().astype(int))
                mem[r, :len(pick)] = off + pick
            acts = executed[-RECENT:]
            recent[r, RECENT - len(acts):] = acts
            goal_rel[r] = goal_in_agent_frame(d["pos"], d["rot"], goal)
            dev[r] = path_distance(np.asarray(d["pos"], np.float64), path)
            executed += CANDIDATES[d["chosen"]]
        if args.delete_features and not copied:
            z.flush()
            assert np.array_equal(z[rows], f["candidates"][:, :, layer]), eid
            os.remove(feature_file)
            deleted += 1
    z.flush()
    meta["name"] = np.asarray([names[e] for e in ids])
    meta["size"] = sizes
    meta["scene"] = np.concatenate([[names[e].rsplit("_", 1)[0]] * s for e, s in zip(ids, sizes)])
    meta["episode"] = np.concatenate([[i] * s for i, s in enumerate(sizes)])
    np.savez(os.path.join(cache, "meta.npz"), **meta)
    bearing = np.degrees(np.arctan2(goal_rel[:, 0], goal_rel[:, 1]))  # 0 = ahead, + = right
    goal_bin = (np.floor((bearing + 180.0 + 7.5) / (360.0 / BINS)) % BINS).astype(np.int16)  # bin 12 = straight ahead
    np.savez(os.path.join(index, "index.npz"), mem=mem, win=win, recent=recent, goal_rel=goal_rel, bearing=bearing,
             goal_bin=goal_bin, dev=dev, episode=meta["episode"], step=meta["step"], scene=meta["scene"])
    json.dump(instructions, open(os.path.join(index, "instructions.json"), "w"))
    stop = (meta["actions"] == STOP).any(-1)
    print(f"{n} calls, {len(ids)} episodes, {len(set(meta['scene'].tolist()))} scenes | explored {meta['explored'].mean():.1%} | "
          f"policy STOP {stop[np.arange(n), meta['model_index']].sum()} | successful STOP candidates "
          f"{(stop & (meta['cost'] < 1000)).sum()} of {stop.sum()} | memory views in {np.mean(mem[:, 0] >= 0):.1%} of calls | "
          f"raw feature files deleted {deleted}", flush=True)


if __name__ == "__main__":
    main()
