#!/bin/bash
# Training data for the critics: CorrectNav runs on the training episodes of episodes/ and executes its own chunk, except
# for a random library move chunk at 20% of the calls. Every call stores layer 24 at each candidate's last action token,
# the candidates' log-likelihoods and their oracle costs. Output: $RUNS/collect/{r2r,rxr}.
#
#   GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/correctnav/scripts/collect.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS=$(datasets "$@")
for d in $DATASETS; do
  preset "$d"
  GPUS="$(proc_gpus)" OUTPUT_DIR=$RUNS/collect/$d SPLIT=train EPISODE_IDS=${EPISODES:-$(train_list "$d")} ARBITER_MODE=collect \
  ARBITER_EXPLORE=0.2 ARBITER_LAYERS=$LAYER bash "$HERE/run_shards.sh"
done
