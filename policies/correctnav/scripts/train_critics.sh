#!/bin/bash
# CorrectNav's critics from its critic datasets, in $CRITICS, and alpha from its collects.
#   Stop Critic: MLP on z, 2 epochs (CPU, in parallel with the Move Critic)
#   Move Critic: 3 epochs on every scene (about 7 h on 4 A100 80 GB)
#
#   GPUS="0 1 2 3" bash policies/correctnav/scripts/train_critics.sh
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$CRITICS"
train_stop_critic > "$CRITICS/stop_critic.log" 2>&1 &
STOP_PID=$!
train_move_critic --out "$CRITICS/move" --all_scenes --epochs 3
wait $STOP_PID
calibrate_alpha
echo "critics: $CRITICS/move/best.pt (with model_config.json), $CRITICS/stop_critic.pt"
