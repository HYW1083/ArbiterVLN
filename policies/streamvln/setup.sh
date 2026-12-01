#!/bin/bash
# Prepare a StreamVLN checkout for ArbiterVLN: clone OpenRobotLab/StreamVLN at the commit the paper used, apply the
# small patch in patches/ and copy the files of overlay/ into it. Rerun after editing anything under overlay/.
#
#   bash policies/streamvln/setup.sh [TARGET_DIR]        (default: third_party/StreamVLN in this repository)
#
# Then follow StreamVLN's own README for its environment, checkpoint and data (data/datasets, data/scene_datasets).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
TARGET=${1:-$REPO/third_party/StreamVLN}
URL=${STREAMVLN_URL:-https://github.com/OpenRobotLab/StreamVLN.git}
COMMIT=e188b08

if [ ! -d "$TARGET/.git" ]; then
  git clone "$URL" "$TARGET"
fi
cd "$TARGET"
git checkout -q "$COMMIT"
if git apply --check "$HERE/patches/streamvln.patch" 2>/dev/null; then
  git apply "$HERE/patches/streamvln.patch"
  echo "applied patches/streamvln.patch"
elif git apply --reverse --check "$HERE/patches/streamvln.patch" 2>/dev/null; then
  echo "patches/streamvln.patch is already applied"
else
  echo "patches/streamvln.patch does not apply to $TARGET; is it at commit $COMMIT?" >&2
  exit 1
fi
(cd "$HERE/overlay" && find . -type f -not -name "*.pyc") | while read -r f; do
  mkdir -p "$(dirname "$f")"
  cp "$HERE/overlay/$f" "$f"
done
echo "StreamVLN checkout ready: $TARGET"
echo "Run its scripts with PYTHONPATH=$REPO so that 'import arbitervln' works."
