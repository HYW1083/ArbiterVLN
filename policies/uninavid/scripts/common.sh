# Settings of the Uni-NaVid scripts; the shared ones (GPUs, environments, data, outputs) are in policies/lib.sh.
POLICY=uninavid
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/lib.sh"
POLICY_DIR=$(realpath -m "${POLICY_DIR:-$REPO/third_party/NaVid-VLN-CE}")   # checkout made by setup.sh
CHECKPOINT=$(realpath -m "${CHECKPOINT:-$POLICY_DIR/model_zoo/uninavid-7b-full-224-video-fps-1-grid-2}")
LAYER=16                 # policy state z
DEFAULT_ALPHA=0.836      # paper (rho* = 0.8)
DEFAULT_STOP=initiation  # paper
DEFAULT_CRITIC_SERVERS=per_gpu  # about 16 calls/s with 12 processes: more than one server can handle
PROC_GB=30                # GPU memory of one policy process (peak)

# evaluation and collect configs (relative to the checkout) and VLN-CE training episodes of a dataset
preset() {
  case $1 in
    r2r) CONFIG=VLN_CE/vlnce_baselines/config/r2r_baselines/uninavid_r2r_arbiter.yaml
         COLLECT_CONFIG=VLN_CE/vlnce_baselines/config/r2r_baselines/uninavid_r2r_collect.yaml
         TRAIN_EPISODES=$R2R_DIR/train/train.json.gz ;;
    rxr) CONFIG=VLN_CE/vlnce_baselines/config/rxr_baselines/uninavid_rxr_arbiter.yaml
         COLLECT_CONFIG=VLN_CE/vlnce_baselines/config/rxr_baselines/uninavid_rxr_collect.yaml
         TRAIN_EPISODES=$RXR_DIR/train/train_guide.json.gz ;;
  esac
}

# One run.py process: config, number of splits, split id, output directory; extra environment from the caller.
run_split() {
  (cd "$POLICY_DIR" && UNEVEN_SPLITS=1 SKIP_DONE=1 "$POLICY_PY" run.py --exp-config "$1" --split-num "$2" --split-id "$3" \
      --model-path "$CHECKPOINT" --result-path "$4" --model-name uni-navid-arbiter --exp-save data)
}
