"""Step 1 of a critic dataset (StreamVLN, CorrectNav): gather the training labels and the policy states z of a collect
run into <dataset>/cache.

A collect run (the policy's evaluation script with ARBITER_MODE=collect on training episodes) writes one
<scene>_<episode>.npz per episode under <collect>/**/probe/, with per policy call: the candidates' actions, the policy's
log-likelihoods, the oracle costs, the geodesic distances, and the hidden states at each candidate's last action token
for one or more layers. This keeps one layer (z) and concatenates the episodes:

  cache/z.npy     [calls, K, D] float16
  cache/meta.npz  actions [calls, K, 4], logp, cost [calls, K], d_now, model_index, step [calls], name and size
                  (episode file and its call count), scene and episode (per call)

    python -m arbitervln.data.build_cache --collect runs/streamvln/collect/r2r --out runs/streamvln/critic_data/r2r --layer 24
"""
import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import numpy as np  # noqa: E402

KEYS = ("actions", "logp", "cost", "d_after", "d_now", "model_index", "step")


def build_cache(collect, cache, layer=24):
    if os.path.exists(os.path.join(cache, "meta.npz")):
        print(f"{cache} exists, nothing to do")
        return
    os.makedirs(cache, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(collect, "**", "probe", "*.npz"), recursive=True))
    assert paths, f"no episode files under {collect}/**/probe"
    names = [os.path.basename(p) for p in paths]
    first = np.load(paths[0])
    width, dim = first["last_states"].shape[1], first["last_states"].shape[-1]
    sizes = [np.load(p)["step"].shape[0] for p in paths]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    z = np.lib.format.open_memmap(os.path.join(cache, "z.npy"), "w+", np.float16, (int(offsets[-1]), width, dim))
    meta = {k: [None] * len(paths) for k in KEYS}

    def one(i):
        d = np.load(paths[i])
        z[offsets[i]:offsets[i + 1]] = d["last_states"][:, :, list(d["layers"]).index(layer)]
        for k in KEYS:
            meta[k][i] = d[k]

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, range(len(paths))))
    z.flush()
    out = {k: np.concatenate(v) for k, v in meta.items()}
    out["name"] = np.asarray(names)
    out["size"] = np.asarray(sizes)
    out["scene"] = np.concatenate([[nm.rsplit("_", 1)[0]] * s for nm, s in zip(names, sizes)])
    out["episode"] = np.concatenate([[i] * s for i, s in enumerate(sizes)])
    np.savez(os.path.join(cache, "meta.npz"), **out)
    print(f"{cache}: {len(paths)} episodes, {offsets[-1]} calls, z [{width}, {dim}] from layer {layer}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collect", required=True, help="collect run directory")
    parser.add_argument("--out", required=True, help="critic dataset directory; writes <out>/cache")
    parser.add_argument("--layer", type=int, default=24, help="policy layer used as z")
    args = parser.parse_args()
    build_cache(args.collect, os.path.join(args.out, "cache"), args.layer)


if __name__ == "__main__":
    main()
