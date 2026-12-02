# ArbiterVLN with StreamVLN

[StreamVLN](https://github.com/OpenRobotLab/StreamVLN) with its checkpoint
`StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3`. Setup, data, evaluation and training follow the
[main README](../../README.md); this page lists what is specific to StreamVLN.

| Setting | Value |
|---|---|
| Candidates per call | the policy's chunk, 9 library move chunks, STOP |
| Policy state z | layer 24 (3584-d) |
| Critic views | StreamVLN's own SigLIP tokens of the view (1152-d) |
| α | 1.733 |

## Setup

- `setup.sh` clones StreamVLN at `e188b08` into `third_party/StreamVLN`, applies `patches/streamvln.patch` and copies
  `overlay/` into it.
- Environment: StreamVLN's README (Python 3.9, habitat-sim 0.2.4).
- Checkpoint: `third_party/StreamVLN/checkpoints/`.
- `SAVE_VIDEO=1` also writes a video of every episode.

## Files

| Path | Role |
|---|---|
| `patches/streamvln.patch` | resume of a partial run, memory update at off-grid steps, cv2 import fallback |
| `overlay/streamvln/arbiter_eval.py` | the evaluation with ArbiterVLN, and the collect |
| `overlay/streamvln/sharded_eval.py` | episode selection and sharding |
| `overlay/config/` | habitat configs of R2R-CE and RxR-CE (English) |
| `overlay/scripts/` | sharded launcher, critic-view renderer (also used for CorrectNav), summary |
| `scripts/` | `common.sh` (StreamVLN's settings) and the pipeline scripts |
