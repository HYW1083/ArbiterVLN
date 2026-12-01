#!/usr/bin/env bash
# Critic datasets from the collects: for r2r and rxr, <CRITIC_DATA>/<name>/{cache,views,index}.
#   1. cache: layer-24 states and labels of every call (arbitervln.data.build_cache)
#   2. views: the agent's view at every call, rendered at CorrectNav's camera (512 x 512, HFOV 120) and passed through
#      CorrectNav's own SigLIP tower. The renderer is the StreamVLN overlay's (it builds the same SigLIP tower class), so it
#      runs in a StreamVLN checkout and environment (policies/streamvln/setup.sh): STREAMVLN_ROOT, STREAMVLN_PY.
#   3. index: memory and window views, recent actions, goal bearing (arbitervln.data.build_index)
#     RENDER_GPUS="0 1 2 3" bash policies/correctnav/scripts/build_critic_data.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STREAMVLN_ROOT="${STREAMVLN_ROOT:-${REPO}/third_party/StreamVLN}"
STREAMVLN_PY="${STREAMVLN_PY:-python}"
DATA_PY="${DATA_PY:-${POLICY_PY}}"  # any python with numpy
WORKERS=(${RENDER_GPUS:-0})
for name in r2r rxr; do
    collect="${RUNS}/collect_${name}"
    out="${CRITIC_DATA}/${name}"
    if [ "${name}" = r2r ]; then episodes="${VLN_DATA}/datasets/R2R_VLNCE_v1-3/train/train.json.gz"
    else episodes="${VLN_DATA}/datasets/rxr/train/train_guide_en.json.gz"; fi
    "${DATA_PY}" -m arbitervln.data.build_cache --collect "${collect}" --out "${out}" --layer 24
    render=("${STREAMVLN_PY}" "${STREAMVLN_ROOT}/scripts/render_critic_views.py" --dataset "${out}" --collect "${collect}"
            --checkpoint "${CKPT}" --camera correctnav --scenes_dir "${VLN_DATA}/scene_datasets/mp3d")
    (cd "${STREAMVLN_ROOT}" && "${render[@]}" --prepare)
    for i in "${!WORKERS[@]}"; do
        (cd "${STREAMVLN_ROOT}" && CUDA_VISIBLE_DEVICES=${WORKERS[$i]} "${render[@]}" --rank "${i}" --world "${#WORKERS[@]}") \
            > "${out}/views_rank${i}.log" 2>&1 &
    done
    wait
    "${DATA_PY}" -m arbitervln.data.build_index --collect "${collect}" --out "${out}" --episodes "${episodes}"
done
