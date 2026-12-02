#!/bin/bash
# Training data for the critics: Uni-NaVid runs on the training episodes of episodes/ with its own sampled choice, except
# for a random move candidate at 20% of the calls. Every call stores layer 16 at each of the 13 candidates, their
# log-likelihoods and oracle costs, the agent's pose and the RGB frame. Output: $RUNS/collect/{r2r,rxr}.
# Each dataset is cut into splits (R2R_SPLITS, RXR_SPLITS) that the processes take from a queue; a failed split restarts
# up to three times and resumes, and rerunning the script resumes the unfinished ones.
#
#   GPUS="0 1 2 3" PROCS_PER_GPU=2 bash policies/uninavid/scripts/collect.sh [r2r] [rxr]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASETS=$(datasets "$@")
OUT=$RUNS/collect
R2R_SPLITS=${R2R_SPLITS:-24}
RXR_SPLITS=${RXR_SPLITS:-48}
SLOTS=($(proc_gpus))
export ARBITER_MODE=collect ARBITER_EXPLORE=0.2 ARBITER_LAYERS=$LAYER
mkdir -p "$OUT"
say() { echo "$(date '+%F %T') $1" | tee -a "$OUT/status"; }

JOBS=()
for d in $DATASETS; do
  n=$R2R_SPLITS; [ "$d" = rxr ] && n=$RXR_SPLITS
  for ((i = 0; i < n; i++)); do JOBS+=("$d $n $i"); done
done
echo 0 > "$OUT/.queue"
next_job() { flock "$OUT/.queue.lock" bash -c 'n=$(cat "$0"); echo $((n + 1)) > "$0"; echo $n' "$OUT/.queue"; }

run_job() {  # dataset splits split gpu
  local d=$1 n=$2 id=$3 gpu=$4 attempt
  preset "$d"
  mkdir -p "$OUT/$d/logs"
  for attempt in 1 2 3; do
    EPISODE_LIST=${EPISODES:-$(train_list "$d")} CUDA_VISIBLE_DEVICES=$gpu run_split "$COLLECT_CONFIG" "$n" "$id" "$OUT/$d" \
        >> "$OUT/$d/logs/split$id.log" 2>&1 && { say "$d split $id done on GPU $gpu"; return 0; }
    say "$d split $id failed on GPU $gpu (attempt $attempt)"
  done
  echo "$d $id" >> "$OUT/failed_splits.txt"
}

rm -f "$OUT/failed_splits.txt"
say "start: processes on GPUs ${SLOTS[*]}, datasets $(echo $DATASETS) -> $OUT"
for s in "${!SLOTS[@]}"; do
  ( while true; do
      j=$(next_job)
      [ "$j" -lt ${#JOBS[@]} ] || break
      run_job ${JOBS[$j]} ${SLOTS[$s]}
    done ) &
  sleep 20  # stagger model loading
done
wait
for d in $DATASETS; do say "$d: $(ls "$OUT/$d/decisions" | wc -l) episodes collected"; done
[ ! -s "$OUT/failed_splits.txt" ] || say "failed splits (rerun this script to resume them): $(tr '\n' ' ' < "$OUT/failed_splits.txt")"
