#!/bin/bash
# Uni-NaVid for ArbiterVLN: clones NaVid-VLN-CE (the VLN-CE evaluation of Uni-NaVid) and Uni-NaVid at the commits the paper
# used, links Uni-NaVid's uninavid package into NaVid-VLN-CE, applies patches/ to it, copies overlay/ into it and links
# its data/ to VLN_DATA. Rerun after editing overlay/.
#
#   bash policies/uninavid/setup.sh [DIR]        (default: third_party; the checkouts are DIR/NaVid-VLN-CE and DIR/Uni-NaVid)
#
# Then build the environment as NaVid-VLN-CE's README describes and put the Uni-NaVid weights under
# DIR/NaVid-VLN-CE/model_zoo/ (uninavid-7b-full-224-video-fps-1-grid-2/ and eva_vit_g.pth).
set -eo pipefail
POLICY=uninavid
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../lib.sh"
DIR=$(realpath -m "${1:-$REPO/third_party}")
TARGET=$DIR/NaVid-VLN-CE
clone_at "${NAVID_URL:-https://github.com/jzhzhang/NaVid-VLN-CE.git}" "$TARGET" ce2f804
clone_at "${UNINAVID_URL:-https://github.com/jzhzhang/Uni-NaVid.git}" "$DIR/Uni-NaVid" 79ef5ea
[ -e "$TARGET/uninavid" ] || ln -s ../Uni-NaVid/uninavid "$TARGET/uninavid"
apply_patches "$HERE/patches" "$TARGET"
copy_overlay "$HERE/overlay" "$TARGET"
mkdir -p "$TARGET/model_zoo"
link_data "$TARGET"
