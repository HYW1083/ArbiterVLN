#!/usr/bin/env bash
# Critic training data: CorrectNav drives on the training episodes of episodes/ (R2R-CE 2,705 and RxR-CE English 5,000,
# the same ids for every policy), executing a random library move chunk instead of its own at 20% of the calls, and every
# call stores the candidates, their log-likelihoods, oracle costs and layer-24 states.
#     GPUS="0 0 1 1 2 2 3 3" bash policies/correctnav/scripts/collect.sh [r2r|rxr|both]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
WHICH="${1:-both}"
export ARBITER_MODE=collect ARBITER_EXPLORE=0.2 ARBITER_LAYERS=24 SPLIT=train FIX_RGB=1 AUTOCAST_FP16=0 STOP_AFTER=4
if [ "${WHICH}" = r2r ] || [ "${WHICH}" = both ]; then
    EPISODE_IDS="${REPO}/episodes/r2r_train.txt" MAX_STEPS=162 \
    DATA_PATH="${VLN_DATA}/datasets/R2R_VLNCE_v1-3/{split}/{split}.json.gz" \
    OUTPUT_DIR="${RUNS}/collect_r2r" bash "${HERE}/run_shards.sh"
fi
if [ "${WHICH}" = rxr ] || [ "${WHICH}" = both ]; then
    EPISODE_IDS="${REPO}/episodes/rxr_train_en.txt" MAX_STEPS=400 \
    DATA_PATH="${VLN_DATA}/datasets/rxr/{split}/{split}_guide_en.json.gz" \
    OUTPUT_DIR="${RUNS}/collect_rxr" bash "${HERE}/run_shards.sh"
fi
