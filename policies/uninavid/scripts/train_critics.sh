#!/bin/bash
# Uni-NaVid's critics from its critic datasets, in $CRITICS, and alpha from its collects.
#   Stop Critic: MLP on z, 2 epochs (CPU, in parallel with the Move Critic; holds the 1.76 M STOP candidates, about 30 GB)
#   Move Critic: 3 epochs on every scene (540 min on 4 A100)
#
#   GPUS="0 1 2 3" bash policies/uninavid/scripts/train_critics.sh
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$CRITICS"
train_stop_critic > "$CRITICS/stop_critic.log" 2>&1 &
STOP_PID=$!
train_move_critic --out "$CRITICS/move" --all_scenes --epochs 3
wait $STOP_PID
calibrate_alpha
echo "critics: $CRITICS/move/best.pt (with model_config.json), $CRITICS/stop_critic.pt"
