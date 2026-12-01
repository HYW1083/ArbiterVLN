#!/bin/bash
# Critic datasets from the collects (collect.sh), in $RUNS/critic_data/{r2r,rxr}: layer-24 states and labels (cache/), the
# policy's view at every call rendered from the logged pose and encoded with StreamVLN's own SigLIP tower (views/, one
# worker per GPU), and the critic's index (index/).
#
#   GPUS="0 1 2 3" bash policies/streamvln/scripts/build_critic_data.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$STREAMVLN_DIR"
for d in ${@:-r2r rxr}; do
  preset "$d"
  C=$RUNS/collect/$d
  D=$RUNS/critic_data/$d
  "$POLICY_PY" -m arbitervln.data.build_cache --collect "$C" --out "$D" --layer 24
  "$POLICY_PY" scripts/render_critic_views.py --dataset "$D" --prepare
  gpus=($GPUS)
  for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$i]} "$POLICY_PY" scripts/render_critic_views.py --dataset "$D" --collect "$C" \
        --checkpoint "$CHECKPOINT" --camera streamvln --rank "$i" --world "${#gpus[@]}" > "$D/views/rank$i.log" 2>&1 &
  done
  wait
  "$POLICY_PY" -m arbitervln.data.build_index --collect "$C" --out "$D" --episodes "$TRAIN_EPISODES"
done
