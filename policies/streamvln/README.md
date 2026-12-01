# ArbiterVLN with StreamVLN

The frozen policy is [StreamVLN](https://github.com/OpenRobotLab/StreamVLN) (checkpoint
`StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3`). ArbiterVLN wraps its evaluation from outside: it intercepts
every model call, scores the policy's chunk, nine library move chunks and STOP, and executes the candidate chosen by the
bounded two-stage rule.

## Setup

```bash
bash policies/streamvln/setup.sh            # clones StreamVLN at e188b08 into third_party/StreamVLN, patches it, adds our files
```

* **Policy environment** (`streamvln`): follow StreamVLN's README (habitat-sim 0.2.4, its requirements). Put the
  checkpoint under `third_party/StreamVLN/checkpoints/` (or set `CHECKPOINT`) and the data under
  `third_party/StreamVLN/data/`: `scene_datasets/mp3d`, `datasets/R2R_VLNCE_v1-3`, `datasets/rxr`.
* **Critic environment** (`arbitervln`): Python 3.11 with `pip install -r requirements-critic.txt`. The Move Critic starts
  from [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B); set `ARBITERVLN_QWEN` to a local copy if needed.
* RxR-CE in StreamVLN's format, English guides only (once, in the policy environment):

```bash
cd third_party/StreamVLN
python scripts/prepare_rxr_ce_en.py --split train
python scripts/prepare_rxr_ce_en.py --split val_unseen
```

All scripts read their settings from environment variables with defaults in `scripts/common.sh`: `POLICY_PY` and
`CRITIC_PY` (the python of each environment), `STREAMVLN_DIR`, `CHECKPOINT`, `RUNS` (collects, critic datasets and
evaluations; default `runs/streamvln`), `CRITICS` (default `critics/streamvln`), `GPUS`, `SHARDS_PER_GPU`.

## Evaluation with trained critics

```bash
export POLICY_PY=<streamvln env>/bin/python CRITIC_PY=<arbitervln env>/bin/python
GPUS="0 1 2 3" SHARDS_PER_GPU=3 MOVE_CRITIC=<move>/best.pt STOP_CRITIC=<stop_critic.pt> \
    bash policies/streamvln/scripts/eval.sh r2r          # or rxr
MODE=none GPUS="0 1 2 3" SHARDS_PER_GPU=3 bash policies/streamvln/scripts/eval.sh r2r   # StreamVLN alone
python tools/paired_test.py runs/streamvln/r2r_val_unseen_critic_a1.733 runs/streamvln/r2r_val_unseen_alone
```

The paper's setting is `ALPHA=1.733` with STOP initiation (`ARBITER_STOP=initiation`).

| R2R-CE val-unseen | NE | OS | SR | SPL |
|---|---|---|---|---|
| StreamVLN | 4.92 | 64.1 | 56.8 | 50.6 |
| StreamVLN + ArbiterVLN | 4.44 | 70.2 | 61.2 | 53.8 |

## Training the critics

```bash
GPUS="0 1 2 3" SHARDS_PER_GPU=3 bash policies/streamvln/scripts/collect.sh            # 1. rollouts on 2,705 R2R + 5,000 RxR training episodes
GPUS="0 1 2 3" bash policies/streamvln/scripts/build_critic_data.sh                   # 2. critic datasets
GPUS="0 1 2 3" bash policies/streamvln/scripts/train_critics.sh                       # 3. Move Critic and Stop Critic
python -m arbitervln.calibrate_alpha --collect runs/streamvln/collect/r2r runs/streamvln/collect/rxr --rho 0.8   # 4. alpha
```

1. **Collect.** StreamVLN runs on the training episodes listed in `episodes/` (a quarter of R2R-CE and of RxR-CE
   English). At 20% of the calls a random library move chunk is executed instead of the policy's chunk, so that
   off-path states are visited. Every call stores the policy's layer-24 state `z` at each candidate's last action token,
   the candidates' log-likelihoods and their oracle costs.
2. **Critic datasets** (`runs/streamvln/critic_data/{r2r,rxr}`): `cache/` holds `z` and the labels, `views/` the policy's
   own SigLIP tokens of the view at every call (re-rendered from the logged poses), `index/` the memory and window rows,
   the recent actions and the goal bearing.
3. **Critics.** The Move Critic is trained in two stages: 3 epochs with the scenes of fold 0 held out, then 1 epoch on
   every scene at half the learning rates. The Stop Critic is an MLP on `z`, trained for 2 epochs (CPU).
4. **alpha** is half the 0.8-quantile of the policy's lead (top-1 minus top-2 log-likelihood) over the collect calls:
   1.733 for StreamVLN.

## Options of `streamvln/arbiter_eval.py`

| Variable | Values |
|---|---|
| `ARBITER_MODE` | `none` (policy alone), `critic` (ArbiterVLN), `oracle` (privileged upper bound), `collect` |
| `ARBITER_ALPHA`, `ARBITER_TAU` | the bound and the temperature (default 4 actions) |
| `ARBITER_STOP` | `initiation` (critics may start a STOP) or `veto` (they only confirm or reject the policy's STOP) |
| `ARBITER_ONLY` | `move` or `stop`: only one critic acts (ablation) |
| `ARBITER_FUSION`, `ARBITER_LAMBDA` | `linear`: the unbounded rule `log p + lambda * A` (ablation) |
| `MOVE_CRITIC_SOCKET`, `STOP_CRITIC` | the Move Critic server's socket (`{gpu}` is replaced by the GPU id) and the Stop Critic file |
| `EPISODE_LIST`, `EPISODE_STRIDE`, `NUM_SHARDS`, `SHARD_ID` | episode selection and sharding (`sharded_eval.py`) |

Every decision is logged in `trajectories_shard*.jsonl`: the candidates, their log-likelihoods, the critics' costs and
STOP probabilities, and the chosen candidate. The oracle costs are also logged for analysis; outside `oracle` and
`collect` mode they never reach the decision.
