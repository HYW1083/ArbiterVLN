#!/bin/bash
# Closed-loop evaluation of CorrectNav on val_unseen: with ArbiterVLN (MODE=critic, default), alone (MODE=none) or with the
# privileged oracle costs (MODE=oracle). Variables: policies/lib.sh and the README.
#
#   GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/correctnav/scripts/eval.sh r2r      (or rxr)
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASET=$(datasets "${1:-r2r}")
preset "$DATASET"
eval_settings
start_move_critic
GPUS="$(proc_gpus)" OUTPUT_DIR=$OUT SPLIT=val_unseen EPISODE_IDS=${EPISODES:-} bash "$HERE/run_shards.sh"
stop_move_critic
paired_test
