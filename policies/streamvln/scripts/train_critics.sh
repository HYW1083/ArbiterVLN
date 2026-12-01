#!/bin/bash
# The two critics of StreamVLN from the critic datasets (build_critic_data.sh), in $CRITICS.
#   Move Critic, two stages: 3 epochs with the scenes of fold 0 held out (the dev pairwise accuracy picks the epoch, the
#   test scenes are scored), then 1 more epoch on every scene from that checkpoint at half the learning rates.
#   Stop Critic: 2 epochs on every scene (CPU), in parallel.
#
#   GPUS="0 1 2 3" bash policies/streamvln/scripts/train_critics.sh
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
D=$RUNS/critic_data
mkdir -p "$CRITICS"
"$POLICY_PY" -m arbitervln.train_stop_critic --data "$D/r2r" "$D/rxr" --layer 24 --epochs 2 --out "$CRITICS/stop_critic.pt" \
    > "$CRITICS/stop_critic.log" 2>&1 &
STOP_PID=$!
export CUDA_VISIBLE_DEVICES=$(echo $GPUS | tr ' ' ',') PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$(echo $GPUS | wc -w)
"$CRITIC_PY" -m torch.distributed.run --nproc_per_node "$N" --master_port 29641 -m arbitervln.move_critic.train \
    --out "$CRITICS/move_fold0" --data "$D/r2r" "$D/rxr" --fold 0 --epochs 3 --goal_weight 1 --seed 1234 --batch 8
"$CRITIC_PY" -m torch.distributed.run --nproc_per_node "$N" --master_port 29643 -m arbitervln.move_critic.train \
    --out "$CRITICS/move" --data "$D/r2r" "$D/rxr" --all_scenes --init "$CRITICS/move_fold0/best.pt" --epochs 1 \
    --freeze_steps 0 --lr_lm 1e-5 --lr_new 1.5e-4 --goal_weight 1 --seed 1234 --batch 8
wait $STOP_PID
echo "critics: $CRITICS/move/best.pt (with model_config.json), $CRITICS/stop_critic.pt"
