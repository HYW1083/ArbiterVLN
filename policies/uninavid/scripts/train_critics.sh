#!/bin/bash
# Uni-NaVid's critics on its R2R-CE + RxR-CE critic datasets (scripts/build_critic_data.sh). Every scene trains; there is no
# dev or test split.
#   Stop Critic: MLP on layer-16 states, 2 epochs, seed 0 (CPU; holds the 1.76 M STOP candidates in memory, about 30 GB)
#   Move Critic: Qwen3.5-0.8B, 3 epochs, auxiliary goal-bearing weight 1, seed 1234, 8 calls per GPU (4 GPUs in the paper)
#
#     GPUS=0,1,2,3 bash policies/uninavid/scripts/train_critics.sh
#
# Variables: GPUS, DATA (default runs/uninavid/critic_data), CRITICS (output, default critics/uninavid), CRITIC_PY (python of
# the critic environment, transformers >= 5), ARBITERVLN_QWEN (optional local snapshot of Qwen3.5-0.8B), TRAIN_ARGS (extra
# arguments of arbitervln.move_critic.train, e.g. "--save_every 2000 --resume" to make the run restartable).
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PY=${CRITIC_PY:-python}
DATA=${DATA:-$REPO/runs/uninavid/critic_data}
CRITICS=${CRITICS:-$REPO/critics/uninavid}
GPUS=${GPUS:-0}
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
mkdir -p "$CRITICS/move"
cd "$REPO"
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES= "$PY" -m arbitervln.train_stop_critic --data "$DATA/r2r" "$DATA/rxr" --layer 16 --epochs 2 --seed 0 \
    --out "$CRITICS/stop_critic.pt" 2>&1 | tee "$CRITICS/stop_critic.log"

CUDA_VISIBLE_DEVICES=$GPUS "$PY" -m torch.distributed.run --nproc_per_node "$NGPU" --master_port ${MASTER_PORT:-29661} \
    -m arbitervln.move_critic.train --out "$CRITICS/move" --data "$DATA/r2r" "$DATA/rxr" --all_scenes --epochs 3 \
    --goal_weight 1 --seed 1234 --batch 8 --workers 6 ${TRAIN_ARGS:-}
echo "critics in $CRITICS: move/best.pt (+ model_config.json), stop_critic.pt"
