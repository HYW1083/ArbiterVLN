# ArbiterVLN with Uni-NaVid

[Uni-NaVid](https://github.com/jzhzhang/Uni-NaVid), evaluated on VLN-CE with
[NaVid-VLN-CE](https://github.com/jzhzhang/NaVid-VLN-CE). Setup, data, evaluation and training follow the
[main README](../../README.md); this page lists what is specific to Uni-NaVid.

| Setting | Value |
|---|---|
| Candidates per call | 13: STOP, and a first move (forward, left, right) followed by STOP, forward, left or right |
| Policy state z | layer 16 (4096-d) |
| Critic views | Uni-NaVid's own EVA-ViT-G tokens of the frame, 8 × 8 (1408-d) |
| α | 0.836 |

## Setup

- `setup.sh` clones NaVid-VLN-CE at `ce2f804` and Uni-NaVid at `79ef5ea` into `third_party/`, applies
  `patches/run.py.patch` and copies `overlay/` into NaVid-VLN-CE.
- Environment: NaVid-VLN-CE's README (Python 3.8, habitat-sim 0.1.7, habitat-lab v0.1.7, PyTorch 2.0.1), with
  `tokenizers==0.13.3` and `opencv-python==4.5.5.64`.
- Weights in `third_party/NaVid-VLN-CE/model_zoo/`: `uninavid-7b-full-224-video-fps-1-grid-2` from
  [Jzzhang/Uni-NaVid](https://huggingface.co/Jzzhang/Uni-NaVid) and `eva_vit_g.pth` (link in Uni-NaVid's README).
- If habitat-sim cannot create an EGL context, preload the system's loader:
  `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLdispatch.so.0:/usr/lib/x86_64-linux-gnu/libEGL.so.1`.
- Uni-NaVid samples its reply; this agent seeds the draw by scene, episode and step. The paper's baseline rows come from
  the official agent (`run.py --model-name uni-navid`).
- The critic datasets take about 130 GB. `DELETE_FEATURES=1 bash policies/uninavid/scripts/build_critic_data.sh` removes
  the raw features of the collect (about 50 GB) once they are copied.

## Files

| Path | Role |
|---|---|
| `patches/run.py.patch` | `run.py`: episode lists, uneven splits, resume, the ArbiterVLN agent, nDTW / SDTW |
| `overlay/agent_uninavid_arbiter.py` | the agent: candidates, prior, rule, critics, collect |
| `overlay/uninavid_critic.py` | the Move Critic's inputs |
| `overlay/build_critic_data.py`, `encode_critic_views.py` | critic datasets from the collect |
| `overlay/VLN_CE/` | evaluation and collect configs (R2R-CE; RxR-CE English guide episodes) |
| `scripts/` | `common.sh` (Uni-NaVid's settings) and the pipeline scripts |
