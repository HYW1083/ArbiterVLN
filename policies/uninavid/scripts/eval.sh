#!/bin/bash
# Closed-loop evaluation of Uni-NaVid on val_unseen: with ArbiterVLN (MODE=critic, default), alone (MODE=none) or with the
# privileged oracle costs (MODE=oracle). Variables: policies/lib.sh and the README. One run.py process per GPU slot, each
# on its split of the episodes; a failed split restarts and resumes (ATTEMPTS, default 5).
#
#   GPUS="0 1 2 3" PROCS_PER_GPU=3 bash policies/uninavid/scripts/eval.sh r2r      (or rxr)
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASET=$(datasets "${1:-r2r}")
preset "$DATASET"
eval_settings
start_move_critic
SLOTS=($(proc_gpus))
rm -f "$OUT/failed_splits.txt"
PIDS=()
for i in "${!SLOTS[@]}"; do
  ( for attempt in $(seq 1 "${ATTEMPTS:-5}"); do
      EPISODE_LIST=${EPISODES:-} CUDA_VISIBLE_DEVICES=${SLOTS[$i]} run_split "$CONFIG" ${#SLOTS[@]} $i "$OUT" \
          >> "$OUT/logs/split$i.log" 2>&1 && exit 0
      echo "split $i failed on GPU ${SLOTS[$i]} (attempt $attempt)" | tee -a "$OUT/launcher.log"; sleep 30
    done
    echo $i >> "$OUT/failed_splits.txt" ) &
  PIDS+=($!)
  sleep 20  # stagger model loading
done
wait "${PIDS[@]}"  # the splits only: the servers never exit by themselves
stop_move_critic
(cd "$POLICY_DIR" && "$POLICY_PY" analyze_results.py --path "$OUT") > "$OUT/summary.txt" 2>&1 || true
[ ! -s "$OUT/failed_splits.txt" ] || echo "failed splits: $(tr '\n' ' ' < "$OUT/failed_splits.txt")" | tee -a "$OUT/launcher.log"
head -n 1 "$OUT/summary.txt"
paired_test
