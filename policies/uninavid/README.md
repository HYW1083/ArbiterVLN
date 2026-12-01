# Uni-NaVid + ArbiterVLN

Uni-NaVid is evaluated on VLN-CE with [NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE) and the
[Uni-NaVid](https://github.com/jzhzhang/Uni-NaVid) model code. This directory holds only what ArbiterVLN adds; `setup.sh`
puts it on top of both repositories at the commits used in the paper.

| Setting | Value |
|---|---|
| Candidates per call | 13: STOP, and a first move (forward, left, right) followed by STOP, forward, left or right |
| Turn angle | 30 degrees (Uni-NaVid's action space) |
| Policy state z | layer 16 at each candidate's last action token (4096-d) |
| Critic views | Uni-NaVid's EVA-ViT-G tokens of each call's frame, 8 x 8 (1408-d) |
| Bound alpha | 0.836 (rho* = 0.8 on the R2R-CE + RxR-CE training collects) |
| Temperature tau | 4 |
| STOP | initiation: the critics may start a STOP as well as confirm or reject one |

## Files

```
setup.sh                       clone NaVid-VLN-CE (ce2f804) and Uni-NaVid (79ef5ea), link, patch, copy the overlay
patches/run.py.patch           run.py: episode lists, uneven splits, resume, the uni-navid-arbiter agent, nDTW / SDTW
overlay/                       copied into the NaVid-VLN-CE checkout
  agent_uninavid_arbiter.py    the agent: candidates, prior, rule, critics, collect mode (ARBITER_MODE)
  uninavid_critic.py           the Move Critic's inputs (memory / window views, recent actions, request)
  build_critic_data.py         collect -> critic dataset: cache/ (labels, z) and index/
  encode_critic_views.py       collect frames -> views/frames8.npy
  VLN_CE/.../*_arbiter.yaml    val-unseen evaluation configs (R2R-CE; RxR-CE English guide episodes)
  VLN_CE/.../*_collect.yaml    train-split collect configs
scripts/
  collect.sh                   training data on the episodes in ../../episodes/ (R2R-CE 2,705, RxR-CE 5,000)
  build_critic_data.sh         critic datasets (cache, index, views)
  train_critics.sh             Stop Critic and Move Critic
  eval.sh                      closed-loop evaluation (Move Critic servers + policy processes)
```

## Setup

1. Environments.
   - The policy environment as NaVid-VLN-CE's README describes it: Python 3.8, habitat-sim 0.1.7 (headless), habitat-lab
     v0.1.7, PyTorch 2.0.1 and the repository's requirements (with `tokenizers==0.13.3` and `opencv-python==4.5.5.64` on
     Python 3.8). ArbiterVLN adds no package to it; the scripts put this repository on `PYTHONPATH`.
   - The critic environment of the repository root (Python >= 3.10, PyTorch, transformers >= 5 for Qwen3.5-0.8B).
2. `bash policies/uninavid/setup.sh` (default target: `third_party/`).
3. Weights into `third_party/NaVid-VLN-CE/model_zoo/`: the folder `uninavid-7b-full-224-video-fps-1-grid-2` of
   [Jzzhang/Uni-NaVid](https://huggingface.co/Jzzhang/Uni-NaVid) and `eva_vit_g.pth` (the EVA-ViT-G link in Uni-NaVid's README).
4. Data into `third_party/NaVid-VLN-CE/data/` (a symlink is fine): `datasets/R2R_VLNCE_v1-3/`, `datasets/rxr/` (with the
   `{split}_guide.json.gz` and `{split}_guide_gt.json.gz` files) and `scene_datasets/mp3d/`.

The scripts read `POLICY_PY` (python of the policy environment), `CRITIC_PY` (python of the critic environment) and, if the
checkout is elsewhere, `NAVID_DIR`. If habitat-sim cannot create an EGL context with the environment's libglvnd
("GL::Context: cannot retrieve OpenGL version"), preloading the system's loader helps, e.g.
`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLdispatch.so.0:/usr/lib/x86_64-linux-gnu/libEGL.so.1`.

## Evaluation with trained critics

```bash
GPUS="0 0 0 1 1 1" MOVE_CRITIC=critics/uninavid/move/best.pt STOP_CRITIC=critics/uninavid/stop_critic.pt \
    bash policies/uninavid/scripts/eval.sh r2r runs/uninavid/r2r_arbiter
GPUS="0 0 0 1 1 1" bash policies/uninavid/scripts/eval.sh rxr runs/uninavid/rxr_arbiter
```

Each GPUS entry is one policy process (about 24-30 GB); each GPU also runs one Move Critic server (about 5 GB). Results go to
`<out>/log/stats_<episode>.json` (the official format), per-call decisions to `<out>/decisions/`, and `summary.txt`. With
`BASELINE=<run>`, `tools/paired_test.py` compares the run with that one on the common episodes.

`MODE=none` runs the policy alone through the same agent; `MODE=oracle` uses the privileged oracle costs instead of the
critics (an upper bound). The paper's baseline rows are the official agent (`run.py --model-name uni-navid`, as in
NaVid-VLN-CE's README). Both sample the policy's reply; this agent seeds the draw by scene, episode and step, so its runs are
repeatable, while the official agent's are not. ArbiterVLN's decisions with initiation do not depend on the draw.

## Training the critics

```bash
GPUS="0 0 1 1 2 2 3 3" bash policies/uninavid/scripts/collect.sh                  # runs/uninavid/collect/{r2r,rxr}
GPUS="0 1 2 3" DELETE_FEATURES=1 bash policies/uninavid/scripts/build_critic_data.sh   # runs/uninavid/critic_data/{r2r,rxr}
GPUS=0,1,2,3 bash policies/uninavid/scripts/train_critics.sh                      # critics/uninavid/
PYTHONPATH=. python -m arbitervln.calibrate_alpha --collect runs/uninavid/collect/r2r runs/uninavid/collect/rxr --rho 0.8
```

- The collect visits the training episodes with the policy's own sampled choice, except that 20% of the calls execute a random
  move candidate (`ARBITER_EXPLORE=0.2`). In the paper it gave 97,201 R2R-CE and 343,501 RxR-CE calls.
- The critic datasets take about 47 GB for z and 79 GB for the views; the raw features (about 50 GB) can be deleted once
  copied (`DELETE_FEATURES=1`).
- The Move Critic trained for 540 minutes on 4 A100 GPUs (3 epochs, 41,223 steps); the Stop Critic needs about 30 GB of RAM.
- `arbitervln.calibrate_alpha` prints alpha = 0.8359 on the paper's collects.
