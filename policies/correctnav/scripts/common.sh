# Shared settings of the CorrectNav launchers; every value can be overridden from the environment.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"                        # the ArbiterVLN repository
CN_ROOT="${CN_ROOT:-${REPO}/third_party/CorrectNav}"          # CorrectNav checkout made by setup.sh
CKPT="${CKPT:-${CN_ROOT}/checkpoints/checkpoint-1400}"         # the CorrectNav checkpoint
VLN_DATA="${VLN_DATA:-${REPO}/data}"                           # datasets/ (R2R_VLNCE_v1-3, rxr) and scene_datasets/ (mp3d)
RUNS="${RUNS:-${REPO}/runs/correctnav}"                        # collects and evaluations
CRITIC_DATA="${CRITIC_DATA:-${RUNS}/critic_data}"              # critic datasets (cache, index, views)
CRITICS="${CRITICS:-${REPO}/critics/correctnav}"               # trained critics
POLICY_PY="${POLICY_PY:-python}"    # python of the CorrectNav environment
CRITIC_PY="${CRITIC_PY:-python}"    # python of the critic environment (torch, transformers >= 5 for Qwen3.5)
SOCKET_DIR="${SOCKET_DIR:-/tmp}"    # Unix sockets of the Move Critic servers
export NUMPY_MADVISE_HUGEPAGE=0 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet GLOG_minloglevel=2 MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export VLN_DATA PYTHONPATH="${CN_ROOT}:${REPO}:${PYTHONPATH:-}"
