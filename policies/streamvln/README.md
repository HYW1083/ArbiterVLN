# ArbiterVLN with StreamVLN

The frozen policy is [StreamVLN](https://github.com/OpenRobotLab/StreamVLN) (checkpoint
`StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3`). ArbiterVLN wraps its evaluation from outside: at every model
call it scores the policy's chunk, nine library move chunks and STOP, and executes the candidate chosen by the bounded
two-stage rule (`arbitervln/rule.py`).

Setup, data, evaluation and training work the same way for every policy and are described in the
[main README](../../README.md). This page lists what is specific to StreamVLN.

| Setting | Value |
|---|---|
| Candidates per call | the policy's chunk, 9 library move chunks, STOP |
| Turn angle | 15° |
| Policy state z | layer 24 at each candidate's last action token (3584-d) |
| Critic views | StreamVLN's own SigLIP tokens of the view, re-rendered from the logged pose (1152-d) |
| Bound α (ρ* = 0.8) | 1.733 |
| τ | 4 actions |
| Move Critic servers | one, on the first GPU of `GPUS` (`CRITIC_SERVERS=per_gpu` for one per GPU) |
| Move Critic training | 3 epochs with the scenes of fold 0 held out, then 1 epoch on every scene at half the learning rates |

| R2R-CE val-unseen | NE | OS | SR | SPL |
|---|---|---|---|---|
| StreamVLN | 4.92 | 64.1 | 56.8 | 50.6 |
| StreamVLN + ArbiterVLN | 4.44 | 70.2 | 61.2 | 53.8 |

## Setup

- `bash policies/streamvln/setup.sh` clones StreamVLN at `e188b08` into `third_party/StreamVLN`, applies
  `patches/streamvln.patch`, copies `overlay/` into it and links its `data/` to `data/` of this repository.
- Environment: StreamVLN's README (Python 3.9, habitat-sim 0.2.4).
- Checkpoint: `third_party/StreamVLN/checkpoints/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3`, or set
  `CHECKPOINT`.

## Commands

```bash
GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/streamvln/scripts/eval.sh r2r          # or rxr
MODE=none GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/streamvln/scripts/eval.sh r2r   # StreamVLN alone
GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/streamvln/scripts/collect.sh
GPUS="0 1 2 3" bash policies/streamvln/scripts/build_critic_data.sh
GPUS="0 1 2 3" bash policies/streamvln/scripts/train_critics.sh
```

A policy process takes about 22 GB, so 3 fit on an 80 GB GPU next to a Move Critic server. `SAVE_VIDEO=1` also writes a
video of every episode.

## Files

| Path | Role |
|---|---|
| `setup.sh` | clone, patch, copy `overlay/`, link `data/` |
| `patches/streamvln.patch` | resumes a partial run, fixes the memory update at off-grid steps, falls back when cv2 lacks a module |
| `overlay/streamvln/arbiter_eval.py` | the evaluation with ArbiterVLN: candidates, their log-likelihoods and states, the critics and the rule (`ARBITER_MODE` none, critic, oracle, collect) |
| `overlay/streamvln/sharded_eval.py` | episode selection (`EPISODE_LIST`) and sharding |
| `overlay/config/vln_r2r_v1_3.yaml`, `vln_rxr.yaml` | habitat configs of R2R-CE and RxR-CE (English) |
| `overlay/scripts/eval_sharded.sh` | one process per GPU entry; retries a shard that dies |
| `overlay/scripts/render_critic_views.py` | the critic views from the logged poses (also used for CorrectNav) |
| `overlay/scripts/summarize.py` | SR, SPL, OS, NE (and nDTW on RxR-CE) |
| `scripts/` | `common.sh` (StreamVLN's settings) and the pipeline: `collect.sh`, `build_critic_data.sh`, `train_critics.sh`, `eval.sh` |
