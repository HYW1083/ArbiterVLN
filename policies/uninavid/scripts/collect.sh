#!/bin/bash
# Training data for Uni-NaVid's critics: the policy runs on the training episodes listed in episodes/ (R2R-CE: 2,705 of the
# train split; RxR-CE: 5,000 English guide episodes of the train split; the same ids for every policy) with ARBITER_MODE=collect:
# its own sampled choice, a random move candidate with probability 0.2, layer 16 at the decision point and at each of the 13
# candidates, log-likelihoods, oracle costs, the agent's pose and the RGB frame of every call.
# Each dataset is cut into splits that the GPU slots take from a queue; a failed split restarts up to three times and resumes
# (SKIP_DONE=1).
#
#     GPUS="0 0 1 1" bash policies/uninavid/scripts/collect.sh
#
# Variables: GPUS (slots; repeat a GPU id for two processes on it), OUT (default runs/uninavid/collect), NAVID_DIR (the
# NaVid-VLN-CE checkout made by setup.sh), POLICY_PY (python of the Uni-NaVid environment), R2R_SPLITS, RXR_SPLITS.
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
N=${NAVID_DIR:-$REPO/third_party/NaVid-VLN-CE}
PY=${POLICY_PY:-python}
OUT=$(mkdir -p "${OUT:-$REPO/runs/uninavid/collect}" && cd "${OUT:-$REPO/runs/uninavid/collect}" && pwd)
SLOTS=(${GPUS:-0})
R2R_SPLITS=${R2R_SPLITS:-24}
RXR_SPLITS=${RXR_SPLITS:-48}
MODEL_PATH=model_zoo/uninavid-7b-full-224-video-fps-1-grid-2
export NUMPY_MADVISE_HUGEPAGE=0 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet GLOG_minloglevel=2 PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export ARBITER_MODE=collect ARBITER_EXPLORE=0.2 ARBITER_LAYERS=16 UNEVEN_SPLITS=1 SKIP_DONE=1
say() { echo "$(date '+%F %T') $1" | tee -a "$OUT/status"; }

JOBS=()
for ((i = 0; i < R2R_SPLITS; i++)); do JOBS+=("r2r $i"); done
for ((i = 0; i < RXR_SPLITS; i++)); do JOBS+=("rxr $i"); done
echo 0 > "$OUT/.queue"
next_job() { flock "$OUT/.queue.lock" bash -c 'n=$(cat "$0"); echo $((n + 1)) > "$0"; echo $n' "$OUT/.queue"; }

run_job() {  # data split gpu
  local data=$1 id=$2 gpu=$3 cfg list n
  if [ "$data" = r2r ]; then
    cfg=VLN_CE/vlnce_baselines/config/r2r_baselines/uninavid_r2r_collect.yaml list=$REPO/episodes/r2r_train.txt n=$R2R_SPLITS
  else
    cfg=VLN_CE/vlnce_baselines/config/rxr_baselines/uninavid_rxr_collect.yaml list=$REPO/episodes/rxr_train_en.txt n=$RXR_SPLITS
  fi
  mkdir -p "$OUT/$data/logs"
  for attempt in 1 2 3; do
    ( cd "$N" && EPISODE_LIST=$list CUDA_VISIBLE_DEVICES=$gpu "$PY" run.py --exp-config $cfg --split-num $n --split-id $id \
        --model-path $MODEL_PATH --result-path "$OUT/$data" --model-name uni-navid-arbiter --exp-save data ) \
        >> "$OUT/$data/logs/split$id.log" 2>&1 && { say "$data split $id done on GPU $gpu"; return 0; }
    say "$data split $id failed on GPU $gpu (attempt $attempt)"
  done
  echo "$data $id" >> "$OUT/failed_splits.txt"
}

say "start: slots ${SLOTS[*]}, R2R $R2R_SPLITS splits, RxR $RXR_SPLITS splits -> $OUT"
for s in "${!SLOTS[@]}"; do
  ( while true; do
      j=$(next_job)
      [ "$j" -lt ${#JOBS[@]} ] || break
      run_job ${JOBS[$j]} ${SLOTS[$s]}
    done ) &
  sleep 20  # stagger model loading
done
wait
for data in r2r rxr; do
  say "$data: $(ls "$OUT/$data/decisions" | wc -l) episodes collected"
done
[ -s "$OUT/failed_splits.txt" ] && say "failed splits (rerun this script to resume them): $(tr '\n' ' ' < "$OUT/failed_splits.txt")"
say "all done"
