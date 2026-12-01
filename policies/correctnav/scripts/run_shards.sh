#!/usr/bin/env bash
# Runs arbiter_eval.py in shards, one process per GPUS entry (repeat a GPU id for several processes on it), retrying a
# shard that dies (finished episodes are skipped), then summarizes. The ARBITER_*, MOVE_CRITIC_SOCKET, STOP_CRITIC,
# DATA_PATH, MAX_STEPS, EPISODE_IDS, FIX_RGB, AUTOCAST_FP16 and STOP_AFTER variables are passed through.
#     OUTPUT_DIR=runs/correctnav/x GPUS="0 0 1 1" SPLIT=val_unseen bash policies/correctnav/scripts/run_shards.sh
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"
GPUS=(${GPUS:-0})
NUM_SHARDS=${#GPUS[@]}
MAX_EPISODES="${MAX_EPISODES:-0}"
mkdir -p "${OUTPUT_DIR}/logs"
echo "$(date) ${NUM_SHARDS} shards on GPUs ${GPUS[*]}: mode ${ARBITER_MODE:-none}, alpha ${ARBITER_ALPHA:-}, stop ${ARBITER_STOP:-initiation}, split ${SPLIT:-val_unseen} -> ${OUTPUT_DIR}"

run_shard() {
    local shard=$1 gpu=$2
    for attempt in 1 2 3; do
        (cd "${CN_ROOT}" && CUDA_VISIBLE_DEVICES=${gpu} "${POLICY_PY}" -u arbiter_eval.py --pretrained "${CKPT}" \
            --output_dir "${OUTPUT_DIR}" --shard_id "${shard}" --num_shards "${NUM_SHARDS}" --max_episodes "${MAX_EPISODES}" \
            --split "${SPLIT:-val_unseen}") >> "${OUTPUT_DIR}/logs/shard${shard}.log" 2>&1 && return 0
        echo "shard ${shard} attempt ${attempt} failed, retrying" >> "${OUTPUT_DIR}/logs/shard${shard}.log"
        sleep 30
    done
    echo "shard ${shard} gave up" | tee -a "${OUTPUT_DIR}/logs/failed_shards.txt"
}

for i in "${!GPUS[@]}"; do
    run_shard "${i}" "${GPUS[$i]}" &
done
wait
"${POLICY_PY}" "${CN_ROOT}/scripts/summarize_eval.py" --output_dir "${OUTPUT_DIR}" --max_steps "${MAX_STEPS:-162}" \
    | tee "${OUTPUT_DIR}/summary.txt"
