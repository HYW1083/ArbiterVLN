# ArbiterVLN with CorrectNav

CorrectNav stays frozen. At every call it predicts 6 actions and executes the first 4. ArbiterVLN scores these 4 actions together with a library of 9 move chunks and STOP, then picks one with the bounded two-stage rule (`arbitervln/rule.py`).

| Setting | Value |
|---|---|
| Bound α (ρ* = 0.8) | 4.173 |
| τ | 4 actions |
| STOP | veto: the critics confirm or reject a STOP the policy proposes, but never start one |
| Policy state z | decoder layer 24 at each candidate's last action token |
| Turn angle | 30° |
| Camera | 1024 px, HFOV 120° (the critic views are 512 × 512) |

## Files

| Path | Role |
|---|---|
| `setup.sh` | Clones CorrectNav at commit `f719e7f` and copies `overlay/` into it. No upstream file is modified. |
| `overlay/arbiter_policy.py` | The policy as ArbiterVLN sees it: the official inference, candidates, their log-likelihoods and states, and the critic views. |
| `overlay/arbiter_eval.py` | Closed-loop evaluation and data collection. `ARBITER_MODE` is `none` (baseline), `critic` (ArbiterVLN), `oracle` (upper bound with simulator costs) or `collect` (critic training data). |
| `overlay/scripts/summarize_eval.py` | SR / SPL / OS / NE of an evaluation directory. |
| `scripts/common.sh` | Paths and environments shared by the launchers, all overridable. |
| `scripts/run_shards.sh` | Runs `arbiter_eval.py` in shards and retries failed ones. |
| `scripts/collect.sh` | Collects critic training data on `episodes/r2r_train.txt` and `episodes/rxr_train_en.txt`. |
| `scripts/build_critic_data.sh` | Builds the critic datasets: cache, views and index. |
| `scripts/train_critics.sh` | Trains the Move Critic and the Stop Critic, and calibrates α. |
| `scripts/eval.sh` | Evaluates on R2R-CE or RxR-CE val-unseen, with one Move Critic server per GPU. |

## Setup

1. Clone and install CorrectNav:

   ```bash
   bash policies/correctnav/setup.sh
   ```

   This creates `third_party/CorrectNav`. Install its environment as its README describes: habitat-sim and habitat-lab 0.3.1, plus the `CorrectNav` package. Put its checkpoint at `third_party/CorrectNav/checkpoints/checkpoint-1400`, or set `CKPT`.

2. Prepare the data. `VLN_DATA` defaults to `data/` in this repository and must contain:
   - `datasets/R2R_VLNCE_v1-3/{train,val_unseen}/*.json.gz`
   - `datasets/rxr/{train,val_unseen}/*_guide_en.json.gz` (English guide episodes)
   - `scene_datasets/mp3d/`

3. Choose the Python interpreters. The launchers call `POLICY_PY` (the CorrectNav environment) and `CRITIC_PY` (an environment with torch and transformers ≥ 5, for the Qwen3.5-0.8B Move Critic). Both default to `python`.

## Evaluation

```bash
GPUS="0 0 0 1 1 1" bash policies/correctnav/scripts/eval.sh r2r
GPUS="0 0 0 1 1 1" bash policies/correctnav/scripts/eval.sh rxr
```

- **Critics:** by default the script reads `critics/correctnav/move/best.pt` (with its `model_config.json`) and `critics/correctnav/stop_critic.pt`. Use `MOVE_CRITIC` and `STOP_CRITIC` to point elsewhere.
- **GPUs:** each entry of `GPUS` is one shard process; repeat a GPU id to run several processes on it. One process takes about 20 GB, and a Move Critic server about 6 GB.
- **Baseline:** `ARBITER_MODE=none` evaluates the policy alone.
- **Paired comparison:** set `BASELINE=<baseline run directory>` to also run `tools/paired_test.py`.
- **Upper bound:** `ARBITER_MODE=oracle` uses the simulator's costs instead of the critics.
- **Settings:** `ARBITER_ALPHA`, `ARBITER_STOP` (`initiation` / `veto`) and `ARBITER_FUSION=linear` with `ARBITER_LAMBDA` override the paper's settings.

## Training the critics

```bash
GPUS="0 0 1 1 2 2 3 3" bash policies/correctnav/scripts/collect.sh       # runs/correctnav/collect_{r2r,rxr}
RENDER_GPUS="0 1 2 3" bash policies/correctnav/scripts/build_critic_data.sh  # runs/correctnav/critic_data/{r2r,rxr}
NPROC=4 bash policies/correctnav/scripts/train_critics.sh                # critics/correctnav, and alpha
```

1. **Collect.** CorrectNav drives on 2,705 R2R-CE and 5,000 RxR-CE English training episodes. These are the same ids as for the other policies. At 20% of the calls it executes a random library move chunk instead of its own. Every call stores the candidates, their log-likelihoods, oracle costs and layer-24 states.
2. **Build the datasets.** The critic views are rendered at CorrectNav's camera and encoded by CorrectNav's own SigLIP tower. The renderer belongs to the StreamVLN overlay, so this step needs a StreamVLN checkout and environment (`STREAMVLN_ROOT`, `STREAMVLN_PY`; see `policies/streamvln`).
3. **Train and calibrate.**
   - Move Critic: 3 epochs on every scene of both datasets.
   - Stop Critic: 2 epochs on the STOP candidates.
   - α: half the 0.8-quantile of the policy's top-1 minus top-2 log-likelihood over the collects. The paper's collects give 4.173.

## Switches kept from the CorrectNav evaluation

| Switch | Default | Meaning |
|---|---|---|
| `FIX_RGB` | 1 | Feeds Habitat's RGB frame as it is. The official loop swaps red and blue. |
| `AUTOCAST_FP16` | 0 | Runs the bf16 weights as they are. The official loop uses fp16 autocast. |
| `STOP_AFTER` | 0 (scripts: 4) | Stops decoding after the 4 executed actions. Decoding is greedy, so the executed actions are unchanged. |
| `MAX_STEPS` | 162 | Step limit. The scripts use 400 on RxR-CE. |
