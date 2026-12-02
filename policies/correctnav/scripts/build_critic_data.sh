#!/bin/bash
# Critic datasets from the collects, in $RUNS/critic_data/{r2r,rxr}: the states z and the labels (cache/), the policy's
# view at every call, rendered at CorrectNav's camera (512 x 512, HFOV 120) and encoded by CorrectNav's own SigLIP tower
# (views/, one worker per GPU), and the critic's index (index/). The renderer runs in the StreamVLN checkout and
# environment (STREAMVLN_DIR, STREAMVLN_PY in common.sh).
#
#   GPUS="0 1 2 3" bash policies/correctnav/scripts/build_critic_data.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS=$(datasets "$@")
cd "$STREAMVLN_DIR"
for d in $DATASETS; do
  preset "$d"
  C=$RUNS/collect/$d
  D=$RUNS/critic_data/$d
  "$CRITIC_PY" -m arbitervln.data.build_cache --collect "$C" --out "$D" --layer $LAYER
  render=("$STREAMVLN_PY" scripts/render_critic_views.py --dataset "$D" --collect "$C" --checkpoint "$CHECKPOINT"
          --camera correctnav --scenes_dir "$VLN_DATA/scene_datasets/mp3d")
  "${render[@]}" --prepare
  gpus=($GPUS)
  for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$i]} "${render[@]}" --rank "$i" --world "${#gpus[@]}" > "$D/views/rank$i.log" 2>&1 &
  done
  wait
  "$CRITIC_PY" -m arbitervln.data.build_index --collect "$C" --out "$D" --episodes "$TRAIN_EPISODES"
done
