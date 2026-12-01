#!/bin/bash
# Uni-NaVid with ArbiterVLN: clones NaVid-VLN-CE (the VLN-CE evaluation of Uni-NaVid) and Uni-NaVid at the commits the paper
# used, links Uni-NaVid's uninavid package into NaVid-VLN-CE, applies our patch to run.py and copies our files in.
# Running it again refreshes the copied files and leaves the patch as it is.
#
#     bash policies/uninavid/setup.sh [DIR]        (default DIR: third_party/ under the repository root)
#
# Afterwards (see policies/uninavid/README.md): put the Uni-NaVid weights under DIR/NaVid-VLN-CE/model_zoo/ and the VLN-CE
# datasets and MP3D scenes under DIR/NaVid-VLN-CE/data/ (a symlink is fine).
# NAVID_URL / UNINAVID_URL override the clone sources (e.g. local mirrors).
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
DIR=${1:-$REPO/third_party}
NAVID_URL=${NAVID_URL:-https://github.com/jzhzhang/NaVid-VLN-CE.git}
UNINAVID_URL=${UNINAVID_URL:-https://github.com/jzhzhang/Uni-NaVid.git}
NAVID_COMMIT=ce2f804
UNINAVID_COMMIT=79ef5ea
mkdir -p "$DIR"
DIR=$(cd "$DIR" && pwd)

clone() {  # url dir commit
  if [ ! -d "$2/.git" ]; then
    git clone "$1" "$2"
  fi
  git -C "$2" checkout -q "$3"
  echo "$2 at $(git -C "$2" rev-parse --short HEAD)"
}
clone "$NAVID_URL" "$DIR/NaVid-VLN-CE" $NAVID_COMMIT
clone "$UNINAVID_URL" "$DIR/Uni-NaVid" $UNINAVID_COMMIT

N=$DIR/NaVid-VLN-CE
[ -e "$N/uninavid" ] || ln -s ../Uni-NaVid/uninavid "$N/uninavid"

for p in "$HERE"/patches/*.patch; do
  if git -C "$N" apply --reverse --check "$p" 2>/dev/null; then
    echo "already applied: $(basename "$p")"
  else
    git -C "$N" apply "$p"
    echo "applied: $(basename "$p")"
  fi
done

cp -r "$HERE"/overlay/. "$N"/
echo "copied the overlay into $N"
mkdir -p "$N/model_zoo"
[ -e "$N/data" ] || echo "next: link the VLN-CE data into $N/data (data/datasets/R2R_VLNCE_v1-3, data/datasets/rxr, data/scene_datasets/mp3d)"
echo "next: Uni-NaVid weights into $N/model_zoo (uninavid-7b-full-224-video-fps-1-grid-2/ and eva_vit_g.pth)"
