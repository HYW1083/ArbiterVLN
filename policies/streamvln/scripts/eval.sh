#!/bin/bash
# Closed-loop evaluation on val_unseen: StreamVLN with ArbiterVLN (MODE=critic, default), alone (MODE=none) or with the
# privileged oracle (MODE=oracle). In critic mode one Move Critic server runs on every GPU. The paper's setting is
# alpha 1.733 (rho* = 0.8, arbitervln.calibrate_alpha) with STOP initiation.
#
#   GPUS="0 1 2 3" SHARDS_PER_GPU=3 bash policies/streamvln/scripts/eval.sh r2r
#   MODE=none GPUS="0 1 2 3" SHARDS_PER_GPU=3 bash policies/streamvln/scripts/eval.sh rxr
#
# MOVE_CRITIC / STOP_CRITIC default to the outputs of train_critics.sh; BASELINE=<run dir> adds tools/paired_test.py.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
DATASET=${1:-r2r}
preset "$DATASET"
MODE=${MODE:-critic}
ALPHA=${ALPHA:-1.733}
STOP=${STOP:-initiation}
MOVE_CRITIC=$(realpath -m "${MOVE_CRITIC:-$CRITICS/move/best.pt}")
STOP_CRITIC=$(realpath -m "${STOP_CRITIC:-$CRITICS/stop_critic.pt}")
if [ "$MODE" = none ]; then TAG=alone; else TAG=${MODE}_a$ALPHA; fi
OUT=$(realpath -m "${OUT:-$RUNS/${DATASET}_val_unseen_$TAG}")
SOCKET=$SOCKET_DIR/arbitervln_streamvln_$$
mkdir -p "$OUT/logs"
SERVERS=()
if [ "$MODE" = critic ]; then
  for g in $GPUS; do
    CUDA_VISIBLE_DEVICES=$g "$CRITIC_PY" -u -m arbitervln.move_critic.server --ckpt "$MOVE_CRITIC" \
        --socket "${SOCKET}_gpu$g.sock" > "$OUT/logs/critic_gpu$g.log" 2>&1 &
    SERVERS+=($!)
  done
  trap 'kill ${SERVERS[*]} 2>/dev/null; rm -f ${SOCKET}_gpu*.sock' EXIT
fi
cd "$STREAMVLN_DIR"
GPUS="$(shard_gpus)" CHECKPOINT=$CHECKPOINT OUTPUT_PATH=$OUT CONFIG=$CONFIG SPLIT=val_unseen GT_PATH=$GT_PATH \
ARBITER_MODE=$MODE ARBITER_ALPHA=$ALPHA ARBITER_STOP=$STOP MOVE_CRITIC_SOCKET="${SOCKET}_gpu{gpu}.sock" \
STOP_CRITIC=$STOP_CRITIC bash scripts/eval_sharded.sh
if [ -n "${BASELINE:-}" ]; then
  "$POLICY_PY" "$REPO/tools/paired_test.py" "$OUT" "$BASELINE" | tee "$OUT/paired_test.txt"
fi
