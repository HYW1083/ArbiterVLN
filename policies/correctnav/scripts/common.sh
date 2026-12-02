# Settings of the CorrectNav scripts; the shared ones (GPUs, environments, data, outputs) are in policies/lib.sh.
POLICY=correctnav
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/lib.sh"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
POLICY_DIR=$(realpath -m "${POLICY_DIR:-$REPO/third_party/CorrectNav}")   # checkout made by setup.sh
CHECKPOINT=$(realpath -m "${CHECKPOINT:-$POLICY_DIR/checkpoints/checkpoint-1400}")
LAYER=24                 # policy state z
DEFAULT_ALPHA=4.173      # paper (rho* = 0.8)
DEFAULT_STOP=veto        # paper
DEFAULT_CRITIC_SERVERS=one  # about 4.6 calls/s with 12 processes: one server is busy 40% of the time
PROC_GB=22                # GPU memory of one policy process
# The critic views are rendered by the StreamVLN overlay's renderer (it builds the same SigLIP tower class), so
# build_critic_data.sh needs the StreamVLN checkout and environment (policies/streamvln/setup.sh).
STREAMVLN_DIR=$(realpath -m "${STREAMVLN_DIR:-$REPO/third_party/StreamVLN}")
STREAMVLN_PY=${STREAMVLN_PY:-$(conda_python streamvln)}
STREAMVLN_PY=${STREAMVLN_PY:-python}
# CorrectNav's evaluation switches, at the paper's values: RGB as Habitat renders it (the official loop swaps red and
# blue), bf16 without fp16 autocast, decoding stops after the 4 executed actions.
export FIX_RGB=${FIX_RGB:-1} AUTOCAST_FP16=${AUTOCAST_FP16:-0} STOP_AFTER=${STOP_AFTER:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONPATH=$POLICY_DIR:$PYTHONPATH

# episodes file ("{split}" filled in by arbiter_eval.py), step limit and VLN-CE training episodes of a dataset
preset() {
  case $1 in
    r2r) DATA_PATH=$R2R_DIR/{split}/{split}.json.gz; MAX_STEPS=162; TRAIN_EPISODES=$R2R_DIR/train/train.json.gz ;;
    rxr) DATA_PATH=$RXR_DIR/{split}/{split}_guide_en.json.gz; MAX_STEPS=400
         TRAIN_EPISODES=$RXR_DIR/train/train_guide_en.json.gz ;;
  esac
  export DATA_PATH MAX_STEPS
}
