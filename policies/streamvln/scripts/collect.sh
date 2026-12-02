#!/bin/bash
# Training data for the critics: StreamVLN runs on the training episodes of episodes/ and executes its own chunk, except
# for a random library move chunk at 20% of the calls. Every call stores layer 24 at each candidate's last action token,
# the candidates' log-likelihoods and their oracle costs. Output: $RUNS/collect/{r2r,rxr}.
#
#   GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/streamvln/scripts/collect.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS=$(datasets "$@")
cd "$POLICY_DIR"
for d in $DATASETS; do
  preset "$d"
  GPUS="$(proc_gpus)" CHECKPOINT=$CHECKPOINT OUTPUT_PATH=$RUNS/collect/$d CONFIG=$CONFIG SPLIT=train \
  EPISODE_LIST=${EPISODES:-$(train_list "$d")} ARBITER_MODE=collect ARBITER_EXPLORE=0.2 ARBITER_LAYERS=$LAYER PORT_BASE=24600 \
      bash scripts/eval_sharded.sh
done
