#!/bin/bash
# Critic datasets from the collects, in $RUNS/critic_data/{r2r,rxr}: the states z and the labels (cache/) with the critic's
# index (index/), and every call's frame encoded by Uni-NaVid's own EVA-ViT-G tower at 8 x 8 (views/, one worker per GPU).
# DELETE_FEATURES=1 removes each raw feature file of the collect once its rows are in the cache (about 50 GB in all).
#
#   GPUS="0 1 2 3" bash policies/uninavid/scripts/build_critic_data.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS=$(datasets "$@")
cd "$POLICY_DIR"
for d in $DATASETS; do
  preset "$d"
  C=$RUNS/collect/$d
  D=$RUNS/critic_data/$d
  "$CRITIC_PY" build_critic_data.py --collect "$C" --episodes "$TRAIN_EPISODES" --out "$D" --layer $LAYER \
      $([ "${DELETE_FEATURES:-0}" = 1 ] && echo --delete_features)
  [ -f "$D/views/frames8.npy" ] || "$POLICY_PY" encode_critic_views.py --collect "$C" --dataset "$D" --prepare
  gpus=($GPUS)
  for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$i]} "$POLICY_PY" encode_critic_views.py --collect "$C" --dataset "$D" --rank "$i" \
        --world "${#gpus[@]}" > "$D/views/rank$i.log" 2>&1 &
  done
  wait
  echo "$d: views of $(ls "$D/views/done" | wc -l) episodes"
done
