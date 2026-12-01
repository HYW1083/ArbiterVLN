#!/bin/bash
# Uni-NaVid + ArbiterVLN on the val-unseen split of R2R-CE or RxR-CE (English guide episodes).
#   1. one Move Critic server per GPU used (arbitervln.move_critic.server, in the critic environment); every policy process
#      on that GPU sends its requests to it
#   2. one policy process per GPUS entry, each on its split of the episodes (all of them: UNEVEN_SPLITS=1); a failed split
#      restarts and resumes (SKIP_DONE=1)
#   3. summary.txt (analyze_results.py) and, with BASELINE set, tools/paired_test.py against that run
#
#     GPUS="0 0 0 1 1 1" bash policies/uninavid/scripts/eval.sh r2r
#     GPUS="0 0 0 1 1 1" BASELINE=runs/uninavid/r2r_alone bash policies/uninavid/scripts/eval.sh r2r runs/uninavid/r2r_arbiter
#     MODE=none GPUS="0 0 0 1 1 1" bash policies/uninavid/scripts/eval.sh r2r runs/uninavid/r2r_alone     (the policy alone)
#
# Variables: GPUS (one process per entry; Uni-NaVid needs about 24-30 GB each, the critic server about 5 GB per GPU), MODE
# (critic | none | oracle), ALPHA (default 0.836, the calibrated bound), STOP (initiation | veto; default initiation),
# MOVE_CRITIC (default critics/uninavid/move/best.pt), STOP_CRITIC (default critics/uninavid/stop_critic.pt), BASELINE,
# NAVID_DIR, POLICY_PY, CRITIC_PY, SOCKET_DIR (where the servers' Unix sockets go, default /tmp; keep the path short), ATTEMPTS.
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
BENCH=${1:?usage: eval.sh r2r|rxr [OUT]}
case $BENCH in
  r2r) CONFIG=VLN_CE/vlnce_baselines/config/r2r_baselines/uninavid_r2r_arbiter.yaml ;;
  rxr) CONFIG=VLN_CE/vlnce_baselines/config/rxr_baselines/uninavid_rxr_arbiter.yaml ;;
  *) echo "unknown benchmark $BENCH (r2r or rxr)"; exit 1 ;;
esac
MODE=${MODE:-critic}
ALPHA=${ALPHA:-0.836}
STOP=${STOP:-initiation}
OUT=$(mkdir -p "${2:-$REPO/runs/uninavid/${BENCH}_${MODE}_a${ALPHA}}" && cd "${2:-$REPO/runs/uninavid/${BENCH}_${MODE}_a${ALPHA}}" && pwd)
N=${NAVID_DIR:-$REPO/third_party/NaVid-VLN-CE}
PY=${POLICY_PY:-python}
CPY=${CRITIC_PY:-python}
MOVE_CRITIC=$(realpath -m "${MOVE_CRITIC:-$REPO/critics/uninavid/move/best.pt}")
STOP_CRITIC=$(realpath -m "${STOP_CRITIC:-$REPO/critics/uninavid/stop_critic.pt}")
SOCKET_DIR=${SOCKET_DIR:-/tmp}  # Unix socket paths are limited to about 107 bytes: keep it short
SOCKET="$SOCKET_DIR/arbitervln_uninavid_$$_gpu{gpu}.sock"  # "{gpu}" is filled with each process's CUDA_VISIBLE_DEVICES
SLOTS=(${GPUS:-0})
ATTEMPTS=${ATTEMPTS:-5}
MODEL_PATH=model_zoo/uninavid-7b-full-224-video-fps-1-grid-2
export NUMPY_MADVISE_HUGEPAGE=0 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet GLOG_minloglevel=2 PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT/logs"
say() { echo "$(date '+%F %T') $1" | tee -a "$OUT/launcher.log"; }

SERVERS=()
stop_servers() {
  local p g
  for p in "${SERVERS[@]}"; do kill "$p" 2>/dev/null || true; done
  for g in $(printf '%s\n' "${SLOTS[@]}" | sort -un); do rm -f "${SOCKET/\{gpu\}/$g}"; done
  SERVERS=()
}
trap stop_servers EXIT
if [ "$MODE" = critic ]; then
  for g in $(printf '%s\n' "${SLOTS[@]}" | sort -un); do
    CUDA_VISIBLE_DEVICES=$g "$CPY" -u -m arbitervln.move_critic.server --ckpt "$MOVE_CRITIC" --socket "${SOCKET/\{gpu\}/$g}" \
        > "$OUT/logs/server_gpu$g.log" 2>&1 &
    SERVERS+=($!)
  done
  say "Move Critic servers ${SERVERS[*]} ($MOVE_CRITIC), Stop Critic $STOP_CRITIC"
fi

run_split() {  # split_num split_id gpu
  ( cd "$N" && CUDA_VISIBLE_DEVICES=$3 ARBITER_MODE=$MODE ARBITER_ALPHA=$ALPHA ARBITER_TAU=4 ARBITER_STOP=$STOP \
      MOVE_CRITIC_SOCKET="$SOCKET" STOP_CRITIC="$STOP_CRITIC" UNEVEN_SPLITS=1 SKIP_DONE=1 \
      "$PY" run.py --exp-config $CONFIG --split-num $1 --split-id $2 --model-path $MODEL_PATH --result-path "$OUT" \
      --model-name uni-navid-arbiter --exp-save data ) >> "$OUT/logs/split$2.log" 2>&1
}

say "$BENCH val_unseen, mode $MODE, alpha $ALPHA, stop $STOP, slots ${SLOTS[*]} -> $OUT"
PIDS=()
rm -f "$OUT/failed_splits.txt"
for i in "${!SLOTS[@]}"; do
  ( for attempt in $(seq 1 "$ATTEMPTS"); do
      run_split ${#SLOTS[@]} $i ${SLOTS[$i]} && exit 0
      say "split $i failed on GPU ${SLOTS[$i]} (attempt $attempt)"; sleep 30
    done
    echo $i >> "$OUT/failed_splits.txt" ) &
  PIDS+=($!)
  sleep 20  # stagger model loading
done
wait "${PIDS[@]}"  # the splits only: the servers never exit by themselves
stop_servers
( cd "$N" && "$PY" analyze_results.py --path "$OUT" ) > "$OUT/summary.txt" 2>&1 || true
[ -s "$OUT/failed_splits.txt" ] && say "splits that failed $ATTEMPTS times: $(tr '\n' ' ' < "$OUT/failed_splits.txt")"
if [ -n "$BASELINE" ]; then
  "$PY" "$REPO/tools/paired_test.py" "$OUT" "$BASELINE" | tee "$OUT/paired_test.txt"
fi
say "done: $(head -n 1 "$OUT/summary.txt")"
