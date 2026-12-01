#!/bin/bash
# Training data for the critics: StreamVLN runs on the training episodes of episodes/ (R2R-CE 2,705 and RxR-CE English
# 5,000, a quarter of each training set), executing its own chunk except for a random library move chunk at 20% of the
# calls; every call stores layer 24 at each candidate's last action token with the candidates' oracle costs.
#
#   GPUS="0 1 2 3" SHARDS_PER_GPU=3 bash policies/streamvln/scripts/collect.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$STREAMVLN_DIR"
for d in ${@:-r2r rxr}; do
  preset "$d"
  GPUS="$(shard_gpus)" CHECKPOINT=$CHECKPOINT OUTPUT_PATH=$RUNS/collect/$d CONFIG=$CONFIG SPLIT=train \
  EPISODE_LIST=$TRAIN_LIST ARBITER_MODE=collect ARBITER_EXPLORE=0.2 ARBITER_LAYERS=24 PORT_BASE=24600 \
      bash scripts/eval_sharded.sh
done
