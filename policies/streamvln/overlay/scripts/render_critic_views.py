"""Step 2 of a critic dataset (StreamVLN, CorrectNav): the Move Critic's views. For every policy call of a collect run,
the agent's RGB view at that call is re-rendered from the logged pose and encoded by the policy's own fine-tuned SigLIP
tower (penultimate layer, 27 x 27 x 1152 tokens), pooled as StreamVLN's get_2dPool does (bilinear to 14 x 14) and then
2 x 2-averaged to 7 x 7. Rows follow <dataset>/cache/meta.npz (step 1): row r of views/frames14.npy and
views/frames7.npy is the view at call r.

Run once with --prepare to allocate the arrays, then any number of workers (--rank i --world n, one GPU each):

    python scripts/render_critic_views.py --dataset runs/streamvln/critic_data/r2r --prepare
    CUDA_VISIBLE_DEVICES=0 python scripts/render_critic_views.py --dataset runs/streamvln/critic_data/r2r \
        --collect runs/streamvln/collect/r2r --checkpoint checkpoints/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3 \
        --rank 0 --world 4

CorrectNav: the same script, run from a StreamVLN checkout, with --checkpoint pointing at CorrectNav's checkpoint (the
same SigLIP architecture) and --camera correctnav (512 x 512, HFOV 120).
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import habitat_sim  # noqa: E402
import numpy as np  # noqa: E402
import quaternion  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower  # noqa: E402

CAMERAS = {"streamvln": (640, 480, 79.0), "correctnav": (512, 512, 120.0)}  # width, height, HFOV of the eval sensors
CAM_POS, AGENT_HEIGHT, AGENT_RADIUS, DIM = [0.0, 1.25, 0.0], 1.5, 0.1, 1152


def make_sim(scenes_dir, scene, camera):
    width, height, hfov = CAMERAS[camera]
    stem = os.path.join(scenes_dir, scene, scene)
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = f"{stem}.glb"
    cfg.gpu_device_id = 0
    cfg.enable_physics = False
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid, rgb.sensor_type = "rgb", habitat_sim.SensorType.COLOR
    rgb.resolution, rgb.position, rgb.hfov = [height, width], CAM_POS, hfov
    agent = habitat_sim.agent.AgentConfiguration(height=AGENT_HEIGHT, radius=AGENT_RADIUS, sensor_specifications=[rgb])
    sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
    sim.pathfinder.load_nav_mesh(f"{stem}.navmesh")
    return sim


def render(sim, agent, position, rotation):
    state = habitat_sim.AgentState()
    state.position = np.asarray(position, dtype=np.float32)
    state.rotation = rotation
    agent.set_state(state, reset_sensors=False, infer_sensor_states=True)
    return sim.get_sensor_observations()["rgb"][..., :3].copy()


def load_tower(checkpoint, device):
    """SigLIP tower as StreamVLN builds it, with the checkpoint's fine-tuned weights."""
    tower = SigLipVisionTower("google/siglip-so400m-patch14-384", None, delay_load=False)
    index = json.load(open(os.path.join(checkpoint, "model.safetensors.index.json")))["weight_map"]
    prefix = "model.vision_tower."
    state = {}
    for shard in sorted({f for k, f in index.items() if k.startswith(prefix)}):
        with safe_open(os.path.join(checkpoint, shard), framework="pt") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = f.get_tensor(k)
    missing, unexpected = tower.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    tower.vision_tower.to(device, torch.bfloat16).eval()
    return tower


@torch.no_grad()
def pooled_views(tower, frames, pool, device, batch=64):
    """[n, H, W, 3] uint8 -> ([n, 196, 1152], [n, 49, 1152]) float16."""
    pixels = list(pool.map(lambda f: tower.image_processor.preprocess(Image.fromarray(f), return_tensors="pt")["pixel_values"][0],
                           frames))
    out14, out7 = [], []
    for i in range(0, len(pixels), batch):
        x = torch.stack(pixels[i:i + batch]).to(device, torch.bfloat16)
        tokens = tower(x).float()                                                  # [b, 729, 1152]
        side = int(math.isqrt(tokens.shape[1]))
        grid = tokens.transpose(1, 2).reshape(len(x), DIM, side, side)
        g14 = F.interpolate(grid, size=[math.ceil(side / 2)] * 2, mode="bilinear")  # StreamVLN get_2dPool(stride=2)
        g7 = F.avg_pool2d(g14, 2)
        out14.append(g14.flatten(2).transpose(1, 2).half().cpu())
        out7.append(g7.flatten(2).transpose(1, 2).half().cpu())
    return torch.cat(out14).numpy(), torch.cat(out7).numpy()


def assign(jobs, world):
    """Scenes to workers, largest first onto the least-loaded worker (load = calls)."""
    loads, buckets = [0] * world, [[] for _ in range(world)]
    for scene, episodes, n in sorted(jobs, key=lambda j: -j[2]):
        k = int(np.argmin(loads))
        loads[k] += n
        buckets[k].append((scene, episodes))
    return buckets, loads


def prepare(dataset):
    out = os.path.join(dataset, "views")
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    n = len(np.load(os.path.join(dataset, "cache", "meta.npz"))["step"])
    for name, tokens in (("frames14", 196), ("frames7", 49)):
        np.lib.format.open_memmap(os.path.join(out, f"{name}.npy"), "w+", np.float16, (n, tokens, DIM)).flush()
    print(f"allocated {out}: {n} calls")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="critic dataset directory with cache/ from step 1")
    parser.add_argument("--collect", help="collect run directory (trajectories_shard*.jsonl)")
    parser.add_argument("--checkpoint", help="policy checkpoint whose vision tower encodes the views")
    parser.add_argument("--camera", choices=sorted(CAMERAS), default="streamvln")
    parser.add_argument("--scenes_dir", default="data/scene_datasets/mp3d")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--prepare", action="store_true", help="allocate the arrays and exit")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.dataset)
        return
    assert args.collect and args.checkpoint, "--collect and --checkpoint are needed"
    out = os.path.join(args.dataset, "views")
    start = time.time()

    def say(text):
        print(f"[rank {args.rank} {(time.time() - start) / 60:6.1f} min] {text}", flush=True)

    meta = np.load(os.path.join(args.dataset, "cache", "meta.npz"))
    names, sizes = list(meta["name"]), [int(s) for s in meta["size"]]
    offset = dict(zip(names, np.concatenate([[0], np.cumsum(sizes)[:-1]]).tolist()))
    by_scene = {}
    for name, size in zip(names, sizes):
        by_scene.setdefault(name.rsplit("_", 1)[0], []).append((name, size))
    buckets, loads = assign([(s, eps, sum(n for _, n in eps)) for s, eps in by_scene.items()], args.world)
    mine = buckets[args.rank]
    wanted = {(scene, name[:-4].rsplit("_", 1)[1]) for scene, eps in mine for name, _ in eps}
    say(f"{sum(len(eps) for _, eps in mine)} episodes in {len(mine)} scenes, {loads[args.rank]} calls")

    logs = {}
    for f in glob.glob(os.path.join(args.collect, "**", "trajectories_shard*.jsonl"), recursive=True):
        for line in open(f):
            log = json.loads(line)
            key = (log["scene_id"], str(log["episode_id"]))
            if key in wanted:
                logs[key] = log
    assert len(logs) == len(wanted), (len(logs), len(wanted))
    tower = load_tower(args.checkpoint, "cuda")
    pool = ThreadPoolExecutor(8)
    out14 = np.load(os.path.join(out, "frames14.npy"), mmap_mode="r+")
    out7 = np.load(os.path.join(out, "frames7.npy"), mmap_mode="r+")

    done = 0
    for scene, eps in mine:
        todo = [(n, s) for n, s in eps if not os.path.exists(os.path.join(out, "done", n))]
        if not todo:
            continue
        sim = make_sim(args.scenes_dir, scene, args.camera)
        agent = sim.get_agent(0)
        for name, size in todo:
            log = logs[(scene, name[:-4].rsplit("_", 1)[1])]
            decisions = log["decisions"]
            assert len(decisions) == size, (name, len(decisions), size)
            frames = []
            for dec in decisions:
                position = np.asarray(log["positions"][dec["step"]], np.float32)
                rotation = quaternion.from_rotation_vector([0.0, math.radians(log["headings"][dec["step"]]), 0.0])
                frames.append(render(sim, agent, position, rotation))
            f14, f7 = pooled_views(tower, frames, pool, "cuda")
            off = offset[name]
            out14[off:off + size], out7[off:off + size] = f14, f7
            open(os.path.join(out, "done", name), "w").close()
            done += 1
            if done % 25 == 0 or done <= 2:
                say(f"{done} episodes | last {name}: {size} calls")
        sim.close()
    out14.flush()
    out7.flush()
    say(f"finished {done} episodes")


if __name__ == "__main__":
    main()
