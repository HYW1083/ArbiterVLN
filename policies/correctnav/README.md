# ArbiterVLN with CorrectNav

[CorrectNav](https://github.com/owlet914/CorrectNav) with its checkpoint `checkpoint-1400`. Setup, data, evaluation and
training follow the [main README](../../README.md); this page lists what is specific to CorrectNav.

| Setting | Value |
|---|---|
| Candidates per call | the policy's 4 executed actions, 9 library move chunks, STOP |
| Policy state z | layer 24 (3584-d) |
| Critic views | CorrectNav's own SigLIP tokens of the view at its camera (HFOV 120°, 512 × 512; 1152-d) |
| α | 4.173 |

## Setup

- `setup.sh` clones CorrectNav at `f719e7f` into `third_party/CorrectNav` and copies `overlay/` into it.
- Environment: CorrectNav's README (Python 3.10, habitat-sim 0.3.3, habitat-lab 0.3.1).
- Checkpoint: `third_party/CorrectNav/checkpoints/checkpoint-1400`.
- `build_critic_data.sh` renders the critic views in the StreamVLN checkout and environment (`streamvln`, or set
  `STREAMVLN_PY`), so set up StreamVLN as well.
- The evaluation feeds Habitat's RGB frames as they are (the official loop swaps red and blue) and runs the bf16 weights
  without fp16 autocast (`FIX_RGB=1`, `AUTOCAST_FP16=0` in `common.sh`).

## Files

| Path | Role |
|---|---|
| `overlay/arbiter_policy.py` | the policy as ArbiterVLN sees it: official inference, candidates, their log-likelihoods and states |
| `overlay/arbiter_eval.py` | the evaluation with ArbiterVLN, and the collect |
| `overlay/scripts/summarize_eval.py` | SR, SPL, OS, NE of a run |
| `scripts/` | `common.sh` (CorrectNav's settings), `run_shards.sh` and the pipeline scripts |
