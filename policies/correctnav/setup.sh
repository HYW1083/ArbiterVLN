#!/bin/bash
# CorrectNav for ArbiterVLN: clones the official repository at the commit the paper used and copies overlay/ into it (no
# upstream file is modified). Rerun after editing overlay/. The scripts read the data from VLN_DATA directly.
#
#   bash policies/correctnav/setup.sh [TARGET_DIR]       (default: third_party/CorrectNav)
#
# Then build the CorrectNav environment as its README describes and put the checkpoint at
# TARGET_DIR/checkpoints/checkpoint-1400.
set -eo pipefail
POLICY=correctnav
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../lib.sh"
TARGET=$(realpath -m "${1:-$REPO/third_party/CorrectNav}")
clone_at "${CORRECTNAV_URL:-https://github.com/owlet914/CorrectNav.git}" "$TARGET" f719e7f
copy_overlay "$HERE/overlay" "$TARGET"
