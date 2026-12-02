#!/bin/bash
# Closed-loop evaluation of StreamVLN on val_unseen: with ArbiterVLN (MODE=critic, default), alone (MODE=none) or with the
# privileged oracle costs (MODE=oracle). Variables: policies/lib.sh and the README.
#
#   GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/streamvln/scripts/eval.sh r2r      (or rxr)
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASET=$(datasets "${1:-r2r}")
preset "$DATASET"
eval_settings
start_move_critic
cd "$POLICY_DIR"
GPUS="$(proc_gpus)" CHECKPOINT=$CHECKPOINT OUTPUT_PATH=$OUT CONFIG=$CONFIG SPLIT=val_unseen GT_PATH=$GT_PATH \
EPISODE_LIST=${EPISODES:-} bash scripts/eval_sharded.sh
stop_move_critic
paired_test
