#!/bin/bash
# Critic datasets from the collect (scripts/collect.sh), one per benchmark, in the layout arbitervln reads:
#   1. cache + index (build_critic_data.py; numpy only)
#   2. views: every call's frame through Uni-NaVid's own vision tower, 8 x 8 (encode_critic_views.py, one worker per GPU)
#
#     GPUS="0 1 2 3" bash policies/uninavid/scripts/build_critic_data.sh
#
# Variables: GPUS, COLLECT (default runs/uninavid/collect), DATA (output, default runs/uninavid/critic_data), NAVID_DIR,
# POLICY_PY, DELETE_FEATURES=1 (remove each raw feature file once its rows are in the cache; the R2R and RxR features take
# about 50 GB).
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
N=${NAVID_DIR:-$REPO/third_party/NaVid-VLN-CE}
PY=${POLICY_PY:-python}
COLLECT=$(cd "${COLLECT:-$REPO/runs/uninavid/collect}" && pwd)
DATA=$(mkdir -p "${DATA:-$REPO/runs/uninavid/critic_data}" && cd "${DATA:-$REPO/runs/uninavid/critic_data}" && pwd)
GPU_LIST=(${GPUS:-0})
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}

for data in r2r rxr; do
  episodes=$N/data/datasets/R2R_VLNCE_v1-3/train/train.json.gz
  [ $data = rxr ] && episodes=$N/data/datasets/rxr/train/train_guide.json.gz
  "$PY" "$N/build_critic_data.py" --collect "$COLLECT/$data" --episodes "$episodes" --out "$DATA/$data" \
      $([ "${DELETE_FEATURES:-0}" = 1 ] && echo --delete_features)
  [ -f "$DATA/$data/views/frames8.npy" ] || ( cd "$N" && "$PY" encode_critic_views.py --collect "$COLLECT/$data" --dataset "$DATA/$data" --prepare )
  for i in "${!GPU_LIST[@]}"; do
    ( cd "$N" && CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} "$PY" encode_critic_views.py --collect "$COLLECT/$data" \
        --dataset "$DATA/$data" --rank $i --world ${#GPU_LIST[@]} ) > "$DATA/$data/views_rank$i.log" 2>&1 &
  done
  wait
  n=$(ls "$DATA/$data/views/done" | wc -l)
  echo "$data: views of $n episodes"
done
