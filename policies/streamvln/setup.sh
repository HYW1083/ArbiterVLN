#!/bin/bash
# StreamVLN for ArbiterVLN: clones OpenRobotLab/StreamVLN at the commit the paper used, applies patches/, copies overlay/
# into it and links its data/ to VLN_DATA. Rerun after editing overlay/.
#
#   bash policies/streamvln/setup.sh [TARGET_DIR]        (default: third_party/StreamVLN)
#
# Then build the StreamVLN environment as its README describes and put the checkpoint under TARGET_DIR/checkpoints/.
set -eo pipefail
POLICY=streamvln
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../lib.sh"
TARGET=$(realpath -m "${1:-$REPO/third_party/StreamVLN}")
clone_at "${STREAMVLN_URL:-https://github.com/OpenRobotLab/StreamVLN.git}" "$TARGET" e188b08
apply_patches "$HERE/patches" "$TARGET"
copy_overlay "$HERE/overlay" "$TARGET"
link_data "$TARGET"
