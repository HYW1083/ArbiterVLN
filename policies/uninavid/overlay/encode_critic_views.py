"""Per-call views of a Uni-NaVid critic dataset: the RGB frame of every policy call of a collect run (frames/<episode>.npz,
the JPEG the agent saw) through Uni-NaVid's own vision tower (EVA-ViT-G with the checkpoint's weights and image processor,
i.e. the same 224 x 224 center crop the policy sees; its 16 x 16 patch tokens, 1408-d, before the projector), 2 x 2 averaged
to 8 x 8, the grid Uni-NaVid itself gives its current frame. Every view (memory, window and current) is shown to the Move
Critic at 8 x 8. Rows follow <dataset>/cache/meta.npz (build_critic_data.py); output <dataset>/views/frames8.npy.
--prepare allocates the array; workers take every world-th episode and leave a marker in <dataset>/views/done/, so a rerun
resumes. Run from the NaVid-VLN-CE checkout (it loads the policy from model_zoo/).

    python encode_critic_views.py --collect results/collect/r2r --dataset critic_data/uninavid/r2r --prepare
    CUDA_VISIBLE_DEVICES=0 python encode_critic_views.py --collect results/collect/r2r --dataset critic_data/uninavid/r2r \
        --rank 0 --world 4
"""
import argparse
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

DIM, GRID = 1408, 8
MODEL_PATH = "model_zoo/uninavid-7b-full-224-video-fps-1-grid-2"


def jpegs(path, pool):
    f = np.load(path)
    data, off = f["jpeg"], f["offsets"]
    return list(pool.map(lambda i: np.asarray(Image.open(io.BytesIO(data[off[i]:off[i + 1]].tobytes())).convert("RGB")),
                         range(len(off) - 1)))


@torch.no_grad()
def pooled(tower, processor, frames, batch=64):
    """[n] RGB frames -> [n, 64, 1408] fp16."""
    out = []
    for i in range(0, len(frames), batch):
        x = processor.preprocess(np.asarray(frames[i:i + batch]), return_tensors="pt")["pixel_values"].half().cuda()
        tokens = tower(x)
        assert tokens.shape[1:] == (257, DIM), tokens.shape  # CLS + 16 x 16 patches
        grid = tokens[:, 1:].float().reshape(len(x), 16, 16, DIM).permute(0, 3, 1, 2)
        out.append(F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2).half().cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", required=True, help="a collect run directory (frames/)")
    parser.add_argument("--dataset", required=True, help="the critic dataset directory with cache/ (output goes to views/)")
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    out = os.path.join(args.dataset, "views")
    meta = np.load(os.path.join(args.dataset, "cache", "meta.npz"))
    names, sizes = list(meta["name"]), meta["size"].astype(int)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    if args.prepare:
        os.makedirs(os.path.join(out, "done"), exist_ok=True)
        np.lib.format.open_memmap(os.path.join(out, f"frames{GRID}.npy"), "w+", np.float16,
                                  (int(offsets[-1]), GRID * GRID, DIM)).flush()
        print(f"prepared frames{GRID}.npy for {offsets[-1]} calls of {len(names)} episodes", flush=True)
        return

    from uninavid.mm_utils import get_model_name_from_path
    from uninavid.model.builder import load_pretrained_model
    _, model, processor, _ = load_pretrained_model(args.model_path, None, get_model_name_from_path(args.model_path))
    tower = model.get_model().get_vision_tower()
    array = np.load(os.path.join(out, f"frames{GRID}.npy"), mmap_mode="r+")
    pool = ThreadPoolExecutor(8)
    mine = [e for e in range(len(names)) if e % args.world == args.rank and not os.path.exists(os.path.join(out, "done", names[e]))]
    start, done = time.time(), 0
    for e in mine:
        eid = names[e][:-4].rsplit("_", 1)[1]
        frames = jpegs(os.path.join(args.collect, "frames", f"{eid}.npz"), pool)
        assert len(frames) == sizes[e], (names[e], len(frames), sizes[e])
        array[offsets[e]:offsets[e + 1]] = pooled(tower, processor, frames)
        array.flush()
        open(os.path.join(out, "done", names[e]), "w").close()
        done += 1
        if done % 100 == 0:
            print(f"rank {args.rank}: {done}/{len(mine)} episodes, {(time.time() - start) / done:.1f} s each", flush=True)
    print(f"rank {args.rank}: all {len(mine)} episodes done", flush=True)


if __name__ == "__main__":
    main()
