#!/bin/bash
# Critic datasets from the collects, in $RUNS/critic_data/{r2r,rxr}: the states z and the labels (cache/), the policy's
# view at every call, rendered from the logged pose and encoded by StreamVLN's own SigLIP tower (views/, one worker per
# GPU), and the critic's index (index/).
#
#   GPUS="0 1 2 3" bash policies/streamvln/scripts/build_critic_data.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS=$(datasets "$@")
cd "$POLICY_DIR"
for d in $DATASETS; do
  preset "$d"
  C=$RUNS/collect/$d
  D=$RUNS/critic_data/$d
  "$CRITIC_PY" -m arbitervln.data.build_cache --collect "$C" --out "$D" --layer $LAYER
  "$POLICY_PY" scripts/render_critic_views.py --dataset "$D" --prepare
  gpus=($GPUS)
  for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$i]} "$POLICY_PY" scripts/render_critic_views.py --dataset "$D" --collect "$C" \
        --checkpoint "$CHECKPOINT" --camera streamvln --scenes_dir "$VLN_DATA/scene_datasets/mp3d" --rank "$i" \
        --world "${#gpus[@]}" > "$D/views/rank$i.log" 2>&1 &
  done
  wait
  "$CRITIC_PY" -m arbitervln.data.build_index --collect "$C" --out "$D" --episodes "$TRAIN_EPISODES"
done
