#!/usr/bin/env bash
# Trains CorrectNav's critics on the R2R-CE and RxR-CE critic datasets, every scene, and calibrates alpha.
#   Move Critic: Qwen3.5-0.8B, 3 epochs (about 7 h on 4 A100 80 GB) -> <CRITICS>/move/best.pt + model_config.json
#   Stop Critic: MLP on layer 24, 2 epochs (CPU)                    -> <CRITICS>/stop_critic.pt
#     NPROC=4 bash policies/correctnav/scripts/train_critics.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NPROC="${NPROC:-4}"
mkdir -p "${CRITICS}"
"${CRITIC_PY}" -m torch.distributed.run --nproc_per_node "${NPROC}" --master_port "${MASTER_PORT:-29671}" \
    -m arbitervln.move_critic.train --out "${CRITICS}/move" --data "${CRITIC_DATA}/r2r" "${CRITIC_DATA}/rxr" \
    --all_scenes --epochs 3 --goal_weight 1 --seed 1234 --batch 8 --workers 6
"${CRITIC_PY}" -m arbitervln.train_stop_critic --data "${CRITIC_DATA}/r2r" "${CRITIC_DATA}/rxr" --layer 24 --epochs 2 \
    --out "${CRITICS}/stop_critic.pt"
# alpha = 1/2 x the 0.8-quantile of the policy's top-1 minus top-2 log-likelihood over the collects (paper: 4.173)
"${CRITIC_PY}" -m arbitervln.calibrate_alpha --collect "${RUNS}/collect_r2r" "${RUNS}/collect_rxr" --rho 0.8
