# Shared by the pipeline scripts of every policy (policies/<policy>/scripts/*.sh). Each policy's common.sh sets POLICY and
# sources this file. Every variable can be overridden from the environment.
#
#   POLICY_PY       python of the policy's environment (default: python, i.e. the active environment)
#   CRITIC_PY       python of the critic environment, requirements-critic.txt (default: the conda environment "arbitervln")
#   VLN_DATA        datasets/R2R_VLNCE_v1-3, datasets/RxR_VLNCE_v0 and scene_datasets/mp3d (default: data/)
#   RUNS            collects, critic datasets and evaluations (default: runs/<policy>)
#   CRITICS         trained critics (default: critics/<policy>)
#   GPUS            GPU ids (default: CUDA_VISIBLE_DEVICES, else every GPU)
#   PROCS_PER_GPU   policy processes per GPU during collect and evaluation (default: as many as the GPU memory holds,
#                   at most 3: 3 on an 80 GB GPU, 2 for Uni-NaVid)
#   CRITIC_SERVERS  evaluation: "one" Move Critic server on the first GPU of GPUS for all processes, or one server
#                   "per_gpu" (the default depends on the policy's call rate, common.sh)
#   SOCKET_DIR      directory of the servers' Unix sockets (default /tmp; socket paths are limited to 107 bytes)
#   POLICY_DIR      the policy checkout made by setup.sh (default: third_party/..., common.sh)
#   CHECKPOINT      the policy checkpoint (default: the official one under POLICY_DIR, common.sh)
#   EPISODES        a file of episode ids: collect or evaluate only these episodes
#   TRAIN_ARGS      extra arguments of arbitervln.move_critic.train, e.g. "--save_every 2000 --resume"
#
# Evaluation (eval.sh):
#   MODE            critic (ArbiterVLN, default), none (the policy alone) or oracle (privileged oracle costs)
#   ALPHA, TAU      the arbitration bound (default: the policy's, common.sh) and the temperature (default 4 actions)
#   MOVE_CRITIC     the Move Critic checkpoint (default: CRITICS/move/best.pt, with its model_config.json)
#   STOP_CRITIC     the Stop Critic checkpoint (default: CRITICS/stop_critic.pt)
#   OUT             output directory (default: RUNS/<dataset>_val_unseen_<mode>)
#   BASELINE        a run directory of the same split: adds the paired McNemar test (tools/paired_test.py)
#   ARBITER_FUSION=linear with ARBITER_LAMBDA: the unbounded rule log p + lambda * A instead of the bounded one (ablation)
LIB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$LIB_DIR/.." && pwd)

# The python of a conda environment, found by its name (empty if conda does not know it).
conda_python() { "${CONDA_EXE:-conda}" env list 2>/dev/null | awk -v n="$1" '$1 == n { print $NF "/bin/python"; exit }'; }

POLICY_PY=${POLICY_PY:-python}
CRITIC_PY=${CRITIC_PY:-$(conda_python arbitervln)}
CRITIC_PY=${CRITIC_PY:-python}
VLN_DATA=$(realpath -m "${VLN_DATA:-$REPO/data}")
RUNS=$(realpath -m "${RUNS:-$REPO/runs/$POLICY}")
CRITICS=$(realpath -m "${CRITICS:-$REPO/critics/$POLICY}")
GPUS_GIVEN=${GPUS:+1}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)}}
GPUS=$(echo ${GPUS:-0} | tr ',' ' ')
SOCKET_DIR=${SOCKET_DIR:-/tmp}
R2R_DIR=$VLN_DATA/datasets/R2R_VLNCE_v1-3
RXR_DIR=$VLN_DATA/datasets/RxR_VLNCE_v0
export POLICY_PY CRITIC_PY VLN_DATA NUMPY_MADVISE_HUGEPAGE=0 PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet GLOG_minloglevel=2

# Policy processes per GPU: PROCS_PER_GPU, or as many as fit in the first GPU's memory next to a Move Critic server
# (PROC_GB per process, common.sh), at most 3.
procs_per_gpu() {
  if [ -n "${PROCS_PER_GPU:-}" ]; then echo "$PROCS_PER_GPU"; return; fi
  local mib n
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPUS%% *}" 2>/dev/null | head -n 1)
  n=$(( (${mib:-0} / 1024 - 8) / PROC_GB ))
  [ "$n" -ge 1 ] || n=1
  [ "$n" -le 3 ] || n=3
  echo "$n"
}

# One entry per policy process: GPUS="0 1" with 2 processes per GPU gives "0 0 1 1".
proc_gpus() {
  local out="" g i n
  n=$(procs_per_gpu)
  for g in $GPUS; do for ((i = 0; i < n; i++)); do out="$out $g"; done; done
  echo $out
}

unique_gpus() { printf '%s\n' $GPUS | sort -un | tr '\n' ' '; }


# The datasets named on the command line (r2r, rxr), both by default.
datasets() {
  local d
  for d in ${@:-r2r rxr}; do
    case $d in r2r | rxr) echo "$d" ;; *) echo "unknown dataset $d (r2r or rxr)" >&2; exit 1 ;; esac
  done
}

# The critics' training episodes: a quarter of R2R-CE train and of RxR-CE train (English guide), the same for every policy.
train_list() { if [ "$1" = r2r ]; then echo "$REPO/episodes/r2r_train.txt"; else echo "$REPO/episodes/rxr_train_en.txt"; fi; }

# Evaluation settings shared by every policy; ALPHA and STOP default to the policy's (common.sh).
eval_settings() {
  MODE=${MODE:-critic}
  ALPHA=${ALPHA:-$DEFAULT_ALPHA}
  TAU=${TAU:-4}
  STOP=${STOP:-$DEFAULT_STOP}
  case $MODE in critic | none | oracle) ;; *) echo "MODE must be critic, none or oracle" >&2; exit 1 ;; esac
  if [ "$MODE" = none ]; then TAG=alone; else TAG=${MODE}_a$ALPHA; fi
  OUT=$(realpath -m "${OUT:-$RUNS/${DATASET}_val_unseen_$TAG}")
  MOVE_CRITIC=$(realpath -m "${MOVE_CRITIC:-$CRITICS/move/best.pt}")
  STOP_CRITIC=$(realpath -m "${STOP_CRITIC:-$CRITICS/stop_critic.pt}")
  [ -z "${EPISODES:-}" ] || EPISODES=$(realpath "$EPISODES")
  export ARBITER_MODE=$MODE ARBITER_ALPHA=$ALPHA ARBITER_TAU=$TAU ARBITER_STOP=$STOP STOP_CRITIC
  mkdir -p "$OUT/logs"
  echo "$(date '+%F %T') $POLICY $DATASET val_unseen: mode $MODE, alpha $ALPHA, processes on GPUs $(proc_gpus) -> $OUT" \
      | tee -a "$OUT/launcher.log"
}

# Move Critic servers of an evaluation in critic mode, in the critic environment: CRITIC_SERVERS=one starts a single server
# on the first GPU of GPUS for all processes, per_gpu one server on every GPU of GPUS. A server handles one request at a
# time (about 60-90 ms), so one server suffices unless the processes call it more than about 6 times per second. Exports
# MOVE_CRITIC_SOCKET; each policy process replaces "{gpu}" by its CUDA_VISIBLE_DEVICES.
MOVE_CRITIC_SERVERS=()
start_move_critic() {
  [ "$MODE" = critic ] || return 0
  local base=$SOCKET_DIR/arbitervln_${POLICY}_$$ g gpus
  case ${CRITIC_SERVERS:=$DEFAULT_CRITIC_SERVERS} in
    one) gpus=${GPUS%% *}; MOVE_CRITIC_SOCKET=$base.sock ;;
    per_gpu) gpus=$(unique_gpus); MOVE_CRITIC_SOCKET=${base}_gpu{gpu}.sock ;;
    *) echo "CRITIC_SERVERS must be one or per_gpu" >&2; exit 1 ;;
  esac
  export MOVE_CRITIC_SOCKET
  trap stop_move_critic EXIT
  for g in $gpus; do
    CUDA_VISIBLE_DEVICES=$g "$CRITIC_PY" -u -m arbitervln.move_critic.server --ckpt "$MOVE_CRITIC" \
        --socket "${MOVE_CRITIC_SOCKET//\{gpu\}/$g}" > "$OUT/logs/move_critic_gpu$g.log" 2>&1 &
    MOVE_CRITIC_SERVERS+=($!)
  done
  echo "Move Critic $MOVE_CRITIC: $CRITIC_SERVERS server(s), GPU(s) $gpus; Stop Critic $STOP_CRITIC" | tee -a "$OUT/launcher.log"
}

stop_move_critic() {
  [ ${#MOVE_CRITIC_SERVERS[@]} -eq 0 ] || kill "${MOVE_CRITIC_SERVERS[@]}" 2>/dev/null || true
  MOVE_CRITIC_SERVERS=()
  rm -f "$SOCKET_DIR/arbitervln_${POLICY}_$$"*.sock
}

# After an evaluation: the paired comparison with BASELINE (a run directory of the same split), if set.
paired_test() {
  [ -z "${BASELINE:-}" ] || "$CRITIC_PY" "$REPO/tools/paired_test.py" "$OUT" "$BASELINE" | tee "$OUT/paired_test.txt"
}

# The last step of train_critics.sh: alpha = 1/2 x the 0.8-quantile of the policy's top-1 minus top-2 log-likelihood
# over its collects.
calibrate_alpha() {
  "$CRITIC_PY" -m arbitervln.calibrate_alpha --collect "$RUNS/collect/r2r" "$RUNS/collect/rxr" --rho 0.8 \
      | tee "$CRITICS/alpha.txt"
}

# Move Critic training with torchrun, as in the paper on 4 GPUs x 8 calls: the first 4 GPUs, or every GPU of GPUS when it
# is set. TRAIN_ARGS adds arguments of arbitervln.move_critic.train.
train_move_critic() {
  local gpus=$GPUS
  [ -n "$GPUS_GIVEN" ] || gpus=$(echo $GPUS | cut -d' ' -f1-4)
  CUDA_VISIBLE_DEVICES=$(echo $gpus | tr ' ' ',') PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$CRITIC_PY" \
      -m torch.distributed.run --nproc_per_node "$(echo $gpus | wc -w)" \
      --master_port "${MASTER_PORT:-29641}" -m arbitervln.move_critic.train --data "$RUNS/critic_data/r2r" \
      "$RUNS/critic_data/rxr" "$@" ${TRAIN_ARGS:-}
}

# Stop Critic training on the CPU (2 epochs, seed 0).
train_stop_critic() {
  CUDA_VISIBLE_DEVICES= "$CRITIC_PY" -m arbitervln.train_stop_critic --data "$RUNS/critic_data/r2r" "$RUNS/critic_data/rxr" \
      --layer "$LAYER" --epochs 2 --seed 0 --out "$CRITICS/stop_critic.pt"
}

# ---- setup.sh helpers ----

# Clone a repository (once) and check out the commit the paper used.
clone_at() {  # url dir commit
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" checkout -q "$3"
  echo "$2 at $(git -C "$2" rev-parse --short HEAD)"
}

# Apply the patches of a directory to a checkout; a patch that is already applied is left as it is.
apply_patches() {  # patch_dir checkout
  local p
  for p in "$1"/*.patch; do
    [ -e "$p" ] || continue
    if git -C "$2" apply --reverse --check "$p" 2>/dev/null; then
      echo "already applied: $(basename "$p")"
    elif git -C "$2" apply --check "$p" 2>/dev/null; then
      git -C "$2" apply "$p" && echo "applied: $(basename "$p")"
    else
      echo "$(basename "$p") does not apply to $2: is it at the right commit?" >&2; return 1
    fi
  done
}

# Copy our files into a checkout (rerun after editing them).
copy_overlay() {  # overlay_dir checkout
  cp -r "$1"/. "$2"/
  echo "copied $1 into $2"
}

# data/ of a checkout -> VLN_DATA, for configs that read data/datasets and data/scene_datasets relative to the checkout.
link_data() {  # checkout
  [ -e "$1/data" ] || [ -L "$1/data" ] || ln -s "$VLN_DATA" "$1/data"
  echo "data: $1/data -> $(readlink -f "$1/data")"
}
