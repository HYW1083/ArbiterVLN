#!/usr/bin/env bash
# Closed-loop evaluation of CorrectNav + ArbiterVLN on val_unseen: one Move Critic server per GPU, the shards of
# run_shards.sh, then the summary and, with BASELINE set to a baseline run directory, the paired comparison.
#     GPUS="0 0 0 1 1 1" bash policies/correctnav/scripts/eval.sh r2r        (or rxr)
#     ARBITER_MODE=none GPUS="0 0 0" bash policies/correctnav/scripts/eval.sh r2r   (the policy alone, no server)
# Defaults are the paper's: alpha 4.173, tau 4, veto-only STOP; RxR-CE English with a 400-step limit.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASET="${1:-r2r}"
export ARBITER_MODE="${ARBITER_MODE:-critic}" ARBITER_ALPHA="${ARBITER_ALPHA:-4.173}" ARBITER_TAU="${ARBITER_TAU:-4}"
export ARBITER_STOP="${ARBITER_STOP:-veto}" FIX_RGB=1 AUTOCAST_FP16=0 STOP_AFTER=4
case "${DATASET}" in
    r2r) export DATA_PATH="${VLN_DATA}/datasets/R2R_VLNCE_v1-3/{split}/{split}.json.gz" MAX_STEPS=162 ;;
    rxr) export DATA_PATH="${VLN_DATA}/datasets/rxr/{split}/{split}_guide_en.json.gz" MAX_STEPS=400 ;;
    *) echo "dataset: r2r or rxr" >&2; exit 1 ;;
esac
TAG="${TAG:-${ARBITER_MODE}_a${ARBITER_ALPHA}_${ARBITER_STOP}}"
[ "${ARBITER_MODE}" = none ] && TAG="${TAG_BASELINE:-baseline}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS}/${DATASET}_val_unseen/${TAG}}"
mkdir -p "${OUTPUT_DIR}/logs"
GPUS="${GPUS:-0}"
PIDS=()
if [ "${ARBITER_MODE}" = critic ]; then
    MOVE_CRITIC="${MOVE_CRITIC:-${CRITICS}/move/best.pt}"
    export STOP_CRITIC="${STOP_CRITIC:-${CRITICS}/stop_critic.pt}"
    export MOVE_CRITIC_SOCKET="${SOCKET_DIR}/arbitervln_correctnav_$$_gpu{gpu}.sock"
    for g in $(echo ${GPUS} | tr ' ' '\n' | sort -un); do
        CUDA_VISIBLE_DEVICES=${g} "${CRITIC_PY}" -u -m arbitervln.move_critic.server --ckpt "${MOVE_CRITIC}" \
            --socket "${MOVE_CRITIC_SOCKET//\{gpu\}/${g}}" > "${OUTPUT_DIR}/logs/critic_gpu${g}.log" 2>&1 &
        PIDS+=($!)
    done
    trap 'kill ${PIDS[*]} 2>/dev/null' EXIT
fi
GPUS="${GPUS}" SPLIT=val_unseen bash "${HERE}/run_shards.sh"
if [ -n "${BASELINE:-}" ]; then
    "${POLICY_PY}" "${REPO}/tools/paired_test.py" "${OUTPUT_DIR}" "${BASELINE}" | tee "${OUTPUT_DIR}/paired_test.txt"
fi
