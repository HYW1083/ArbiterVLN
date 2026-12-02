# ArbiterVLN with CorrectNav

The frozen policy is [CorrectNav](https://github.com/owlet914/CorrectNav) (`checkpoint-1400`). At every call it predicts
6 actions and executes the first 4. ArbiterVLN scores these 4 actions together with 9 library move chunks and STOP, and
executes the candidate chosen by the bounded two-stage rule (`arbitervln/rule.py`).

Setup, data, evaluation and training work the same way for every policy and are described in the
[main README](../../README.md). This page lists what is specific to CorrectNav.

| Setting | Value |
|---|---|
| Candidates per call | the policy's 4 executed actions, 9 library move chunks, STOP |
| Turn angle | 30° |
| Camera | 1024 px, HFOV 120° (the critic views are 512 × 512) |
| Policy state z | layer 24 at each candidate's last action token (3584-d) |
| Critic views | CorrectNav's own SigLIP tokens of the view, re-rendered from the logged pose (1152-d) |
| Bound α (ρ* = 0.8) | 4.173 |
| τ | 4 actions |
| Move Critic servers | one, on the first GPU of `GPUS` (`CRITIC_SERVERS=per_gpu` for one per GPU) |
| Move Critic training | 3 epochs on every scene |

## Setup

- `bash policies/correctnav/setup.sh` clones CorrectNav at `f719e7f` into `third_party/CorrectNav` and copies
  `overlay/` into it. No upstream file is modified. The scripts read the data from `data/` of this repository
  (`VLN_DATA`).
- Environment: CorrectNav's README (Python 3.10, habitat-sim 0.3.3, habitat-lab 0.3.1, the `CorrectNav` package).
- Checkpoint: `third_party/CorrectNav/checkpoints/checkpoint-1400`, or set `CHECKPOINT`.
- `build_critic_data.sh` renders the critic views with the StreamVLN overlay's renderer, which builds the same SigLIP
  tower class. It needs the StreamVLN checkout and environment: `policies/streamvln/setup.sh`, then `STREAMVLN_PY`
  (default `python`) and `STREAMVLN_DIR` (default `third_party/StreamVLN`).

## Commands

```bash
GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/correctnav/scripts/eval.sh r2r          # or rxr
MODE=none GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/correctnav/scripts/eval.sh r2r   # CorrectNav alone
GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/correctnav/scripts/collect.sh
STREAMVLN_PY=<streamvln env>/bin/python GPUS="0 1 2 3" bash policies/correctnav/scripts/build_critic_data.sh
GPUS="0 1 2 3" bash policies/correctnav/scripts/train_critics.sh
```

A policy process takes about 22 GB. The step limit is 162 on R2R-CE and 400 on RxR-CE.

## Evaluation switches

These keep the settings of the paper; `common.sh` sets them.

| Switch | Default | Meaning |
|---|---|---|
| `FIX_RGB` | 1 | Feeds Habitat's RGB frame as it is. The official loop swaps red and blue. |
| `AUTOCAST_FP16` | 0 | Runs the bf16 weights as they are. The official loop uses fp16 autocast. |
| `STOP_AFTER` | 4 | Stops decoding after the 4 executed actions. Decoding is greedy, so the executed actions are unchanged. |

## Files

| Path | Role |
|---|---|
| `setup.sh` | clone and copy `overlay/` |
| `overlay/arbiter_policy.py` | the policy as ArbiterVLN sees it: the official inference, the candidates, their log-likelihoods and states, the critic views |
| `overlay/arbiter_eval.py` | the evaluation with ArbiterVLN (`ARBITER_MODE` none, critic, oracle, collect), sharded over processes |
| `overlay/scripts/summarize_eval.py` | SR, SPL, OS, NE of a run |
| `scripts/` | `common.sh` (CorrectNav's settings), `run_shards.sh` (one process per GPU entry, retries) and the pipeline: `collect.sh`, `build_critic_data.sh`, `train_critics.sh`, `eval.sh` |
