# Settings of the StreamVLN scripts; the shared ones (GPUs, environments, data, outputs) are in policies/lib.sh.
POLICY=streamvln
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/lib.sh"
POLICY_DIR=$(realpath -m "${POLICY_DIR:-$REPO/third_party/StreamVLN}")   # checkout made by setup.sh
CHECKPOINT=$(realpath -m "${CHECKPOINT:-$POLICY_DIR/checkpoints/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3}")
LAYER=24                 # policy state z
DEFAULT_ALPHA=1.733      # paper (rho* = 0.8)
DEFAULT_STOP=initiation  # paper
DEFAULT_CRITIC_SERVERS=one  # about 6.7 calls/s with 12 processes: one server is busy 40% of the time
PROC_GB=22                # GPU memory of one policy process

# habitat config (relative to the checkout), VLN-CE training episodes and the nDTW ground truth of a dataset
preset() {
  case $1 in
    r2r) CONFIG=config/vln_r2r_v1_3.yaml; TRAIN_EPISODES=$R2R_DIR/train/train.json.gz; GT_PATH=none ;;
    rxr) CONFIG=config/vln_rxr.yaml; TRAIN_EPISODES=$RXR_DIR/train/train_guide_en.json.gz
         GT_PATH=$RXR_DIR/val_unseen/val_unseen_guide_gt.json.gz ;;
  esac
}
