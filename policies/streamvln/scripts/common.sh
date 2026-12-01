# Shared settings of the StreamVLN scripts; every variable can be overridden from the environment.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
STREAMVLN_DIR=${STREAMVLN_DIR:-$REPO/third_party/StreamVLN}             # checkout prepared by setup.sh
CHECKPOINT=${CHECKPOINT:-$STREAMVLN_DIR/checkpoints/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3}
RUNS=${RUNS:-$REPO/runs/streamvln}                                     # collects, critic datasets, evaluations
CRITICS=${CRITICS:-$REPO/critics/streamvln}                            # trained critics
POLICY_PY=${POLICY_PY:-python}       # python of the StreamVLN environment (its README)
CRITIC_PY=${CRITIC_PY:-python}       # python of the critic environment (requirements-critic.txt)
GPUS=${GPUS:-0}                      # GPU ids, e.g. "0 1 2 3"
SHARDS_PER_GPU=${SHARDS_PER_GPU:-1}  # policy processes per GPU (about 22 GB each)
SOCKET_DIR=${SOCKET_DIR:-/tmp}       # Unix sockets of the Move Critic servers (paths are limited to about 107 bytes)
export POLICY_PY PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} NUMPY_MADVISE_HUGEPAGE=0

# "0 1" with SHARDS_PER_GPU=2 -> "0 0 1 1"
shard_gpus() {
  local out="" g i
  for g in $GPUS; do for ((i = 0; i < SHARDS_PER_GPU; i++)); do out="$out $g"; done; done
  echo $out
}

# dataset presets: habitat config, training episode list, VLN-CE training episodes, nDTW ground truth
preset() {
  case $1 in
    r2r) CONFIG=config/vln_r2r_v1_3.yaml; TRAIN_LIST=$REPO/episodes/r2r_train.txt
         TRAIN_EPISODES=data/datasets/R2R_VLNCE_v1-3/train/train.json.gz; GT_PATH=none ;;
    rxr) CONFIG=config/vln_rxr.yaml; TRAIN_LIST=$REPO/episodes/rxr_train_en.txt
         TRAIN_EPISODES=data/datasets/rxr/train/train_guide_en.json.gz
         GT_PATH=data/datasets/rxr/val_unseen/val_unseen_guide_gt.json.gz ;;
    *) echo "unknown dataset $1 (r2r or rxr)" >&2; exit 1 ;;
  esac
}
