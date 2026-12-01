#!/bin/bash
# Sharded StreamVLN evaluation with ArbiterVLN (streamvln/arbiter_eval.py): one single-GPU process per entry of GPUS
# (repeat an id to run several shards on one GPU). Run from the StreamVLN checkout, with PYTHONPATH containing the
# ArbiterVLN repository (POLICY_PY: python of the StreamVLN environment). A shard that dies is retried; finished episodes are skipped on a rerun.
#
#   GPUS="0 0 1 1" CHECKPOINT=<StreamVLN checkpoint> OUTPUT_PATH=<dir> CONFIG=config/vln_r2r_v1_3.yaml SPLIT=val_unseen \
#   ARBITER_MODE=critic ARBITER_ALPHA=1.733 MOVE_CRITIC_SOCKET=/tmp/critic_gpu{gpu}.sock STOP_CRITIC=<stop_critic.pt> \
#       bash scripts/eval_sharded.sh
#
# GT_PATH: RxR-CE nDTW ground truth for the summary ("none" for R2R-CE). SAVE_VIDEO=1 also writes videos.
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet NUMPY_MADVISE_HUGEPAGE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${POLICY_PY:-python}
GPUS=(${GPUS:-0})
NUM_SHARDS=${#GPUS[@]}
CHECKPOINT=${CHECKPOINT:?set CHECKPOINT to the StreamVLN checkpoint directory}
OUTPUT_PATH=${OUTPUT_PATH:?set OUTPUT_PATH}
CONFIG=${CONFIG:-config/vln_r2r_v1_3.yaml}
SPLIT=${SPLIT:-val_unseen}
GT_PATH=${GT_PATH:-none}
PORT_BASE=${PORT_BASE:-20400}
VIDEO_FLAG=$([ "${SAVE_VIDEO:-0}" = 1 ] && echo --save_video)
mkdir -p "$OUTPUT_PATH/logs"
echo "$(date) shards on GPUs ${GPUS[*]}: $CONFIG $SPLIT mode=${ARBITER_MODE:-none} alpha=${ARBITER_ALPHA:-} stop=${ARBITER_STOP:-initiation} -> $OUTPUT_PATH" \
    >> "$OUTPUT_PATH/launcher.log"

run_shard() {
  local shard=$1 gpu=$2
  for attempt in 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu NUM_SHARDS=$NUM_SHARDS SHARD_ID=$shard \
    "$PY" -m torch.distributed.run --nproc_per_node=1 --master_port=$((PORT_BASE + shard)) streamvln/arbiter_eval.py \
        --model_path "$CHECKPOINT" --habitat_config_path "$CONFIG" --eval_split "$SPLIT" \
        --output_path "$OUTPUT_PATH/shard$shard" $VIDEO_FLAG >> "$OUTPUT_PATH/logs/shard$shard.log" 2>&1 && return 0
    echo "shard $shard attempt $attempt failed, retrying" >> "$OUTPUT_PATH/logs/shard$shard.log"
    sleep 30
  done
}

for i in "${!GPUS[@]}"; do
  run_shard "$i" "${GPUS[$i]}" &
done
wait
"$PY" scripts/summarize.py --output_path "$OUTPUT_PATH" --gt_path "$GT_PATH" | tee "$OUTPUT_PATH/summary.txt"
