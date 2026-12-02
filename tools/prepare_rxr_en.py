"""English RxR-CE guide episodes of a split in the R2RVLN-v1 format that the StreamVLN and CorrectNav evaluations load:
<rxr_root>/<split>/<split>_guide_en.json.gz.

Keeps English instructions only (en-US + en-IN), drops RxR-specific instruction fields that habitat's InstructionData does
not accept, and adds an empty instruction_vocab. Uni-NaVid reads the original guide files and filters the language itself.

    python tools/prepare_rxr_en.py --split train
    python tools/prepare_rxr_en.py --split val_unseen
"""
import argparse
import gzip
import json
import os

EPISODE_KEYS = ["episode_id", "trajectory_id", "scene_id", "info", "reference_path",
                "start_position", "start_rotation", "goals"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rxr_root", default="data/datasets/RxR_VLNCE_v0")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--out_split", default=None, help="defaults to --split")
    parser.add_argument("--languages", nargs="+", default=["en-US", "en-IN"])
    parser.add_argument("--num_episodes", type=int, default=None, help="keep only the first N (smoke tests)")
    args = parser.parse_args()
    out_split = args.out_split or args.split

    src = os.path.join(args.rxr_root, args.split, f"{args.split}_guide.json.gz")
    with gzip.open(src, "rt") as f:
        episodes = json.load(f)["episodes"]

    converted = []
    for ep in episodes:
        if ep["instruction"]["language"] not in args.languages:
            continue
        new_ep = {k: ep[k] for k in EPISODE_KEYS if k in ep}
        new_ep["instruction"] = {"instruction_text": ep["instruction"]["instruction_text"]}
        converted.append(new_ep)
    if args.num_episodes is not None:
        converted = converted[: args.num_episodes]

    out_dir = os.path.join(args.rxr_root, out_split)
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"{out_split}_guide_en.json.gz")
    with gzip.open(dst, "wt") as f:
        json.dump({"episodes": converted, "instruction_vocab": {"word_list": []}}, f)
    print(f"{src} -> {dst}: {len(converted)} episodes, {len({e['scene_id'] for e in converted})} scenes")


if __name__ == "__main__":
    main()
