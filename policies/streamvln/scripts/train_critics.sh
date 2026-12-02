#!/bin/bash
# StreamVLN's critics from its critic datasets, in $CRITICS, and alpha from its collects.
#   Stop Critic: MLP on z, 2 epochs (CPU, in parallel with the Move Critic)
#   Move Critic: 3 epochs with the scenes of fold 0 held out (the dev pairwise accuracy picks the epoch), then 1 more epoch
#   on every scene from that checkpoint at half the learning rates
#
#   GPUS="0 1 2 3" bash policies/streamvln/scripts/train_critics.sh
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$CRITICS"
train_stop_critic > "$CRITICS/stop_critic.log" 2>&1 &
STOP_PID=$!
train_move_critic --out "$CRITICS/move_fold0" --fold 0 --epochs 3
train_move_critic --out "$CRITICS/move" --all_scenes --init "$CRITICS/move_fold0/best.pt" --epochs 1 --freeze_steps 0 \
    --lr_lm 1e-5 --lr_new 1.5e-4
wait $STOP_PID
calibrate_alpha
echo "critics: $CRITICS/move/best.pt (with model_config.json), $CRITICS/stop_critic.pt"
