# ArbiterVLN with Uni-NaVid

The frozen policy is [Uni-NaVid](https://github.com/jzhzhang/Uni-NaVid), evaluated on VLN-CE with
[NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE). At every call ArbiterVLN scores 13 candidates with the
policy's likelihoods and the critics, and executes the candidate chosen by the bounded two-stage rule
(`arbitervln/rule.py`).

Setup, data, evaluation and training work the same way for every policy and are described in the
[main README](../../README.md). This page lists what is specific to Uni-NaVid.

| Setting | Value |
|---|---|
| Candidates per call | 13: STOP, and a first move (forward, left, right) followed by STOP, forward, left or right |
| Turn angle | 30° |
| Policy state z | layer 16 at each candidate's last action token (4096-d) |
| Critic views | Uni-NaVid's own EVA-ViT-G tokens of each call's frame, 8 × 8 (1408-d) |
| Bound α (ρ* = 0.8) | 0.836 |
| τ | 4 actions |
| Move Critic servers | one per GPU of `GPUS`: the processes call the critic about 16 times per second at 12 processes |
| Move Critic training | 3 epochs on every scene (540 min on 4 A100) |

## Setup

- `bash policies/uninavid/setup.sh` clones NaVid-VLN-CE at `ce2f804` and Uni-NaVid at `79ef5ea` into `third_party/`,
  links Uni-NaVid's `uninavid` package into NaVid-VLN-CE, applies `patches/run.py.patch`, copies `overlay/` into it and
  links its `data/` to `data/` of this repository.
- Environment: NaVid-VLN-CE's README (Python 3.8, habitat-sim 0.1.7 headless, habitat-lab v0.1.7, PyTorch 2.0.1; with
  `tokenizers==0.13.3` and `opencv-python==4.5.5.64` on Python 3.8).
- Weights in `third_party/NaVid-VLN-CE/model_zoo/`: the folder `uninavid-7b-full-224-video-fps-1-grid-2` of
  [Jzzhang/Uni-NaVid](https://huggingface.co/Jzzhang/Uni-NaVid) and `eva_vit_g.pth` (the EVA-ViT-G link in Uni-NaVid's
  README).
- If habitat-sim cannot create an EGL context ("GL::Context: cannot retrieve OpenGL version"), preload the system's
  loader: `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLdispatch.so.0:/usr/lib/x86_64-linux-gnu/libEGL.so.1`.

## Commands

```bash
GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/uninavid/scripts/eval.sh r2r          # or rxr
MODE=none GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/uninavid/scripts/eval.sh r2r   # Uni-NaVid alone
GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/uninavid/scripts/collect.sh
DELETE_FEATURES=1 GPUS="0 1 2 3" bash policies/uninavid/scripts/build_critic_data.sh
GPUS="0 1 2 3" bash policies/uninavid/scripts/train_critics.sh
```

- A policy process holds about 16 GB and peaks at 24–30 GB, so 2 per 80 GB GPU is safe. A process that runs out of
  memory restarts and resumes its split (`ATTEMPTS`, default 5).
- Uni-NaVid samples its reply. This agent seeds the draw by scene, episode and step, so its runs are repeatable. The
  paper's baseline rows are the official agent (`run.py --model-name uni-navid`, as in NaVid-VLN-CE's README), whose
  draws are not seeded. ArbiterVLN's decisions do not depend on the draw.
- The collect cuts each dataset into splits (`R2R_SPLITS`, default 24; `RXR_SPLITS`, default 48) that the processes take
  from a queue; rerunning `collect.sh` resumes the unfinished ones.
- The critic datasets take about 47 GB for z and 79 GB for the views. `DELETE_FEATURES=1` removes the raw features of
  the collect (about 50 GB) once they are copied. The Stop Critic needs about 30 GB of RAM.

## Files

| Path | Role |
|---|---|
| `setup.sh` | clone both repositories, link, patch, copy `overlay/`, link `data/` |
| `patches/run.py.patch` | `run.py`: episode lists, uneven splits, resume, the `uni-navid-arbiter` agent, nDTW / SDTW |
| `overlay/agent_uninavid_arbiter.py` | the agent: candidates, prior, rule, critics, collect mode (`ARBITER_MODE`) |
| `overlay/uninavid_critic.py` | the Move Critic's inputs: memory and window views, recent actions, request |
| `overlay/build_critic_data.py` | collect → critic dataset: `cache/` (labels, z) and `index/` |
| `overlay/encode_critic_views.py` | collect frames → `views/frames8.npy` |
| `overlay/VLN_CE/…/*_arbiter.yaml`, `*_collect.yaml` | val-unseen evaluation and train-split collect configs (R2R-CE; RxR-CE English guide episodes) |
| `scripts/` | `common.sh` (Uni-NaVid's settings) and the pipeline: `collect.sh`, `build_critic_data.sh`, `train_critics.sh`, `eval.sh` |
