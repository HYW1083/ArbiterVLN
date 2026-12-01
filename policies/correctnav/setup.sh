#!/usr/bin/env bash
# Sets up CorrectNav for ArbiterVLN: clones the official repository at the commit the paper used and copies this
# directory's overlay files into it (no upstream file is modified). Run it again after updating the overlay.
#
#     bash policies/correctnav/setup.sh [TARGET_DIR]      (default: third_party/CorrectNav under the repository root)
#
# Then, in the CorrectNav environment (see the official README for its packages and the habitat-lab 0.3.1 install),
# link the policy checkpoint and the data (README.md of this directory).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
TARGET="${1:-${REPO}/third_party/CorrectNav}"
URL="${CORRECTNAV_URL:-https://github.com/owlet914/CorrectNav.git}"
COMMIT=f719e7f

if [ ! -d "${TARGET}/.git" ]; then
    git clone "${URL}" "${TARGET}"
fi
git -C "${TARGET}" checkout -q "${COMMIT}"
if [ -d "${HERE}/patches" ]; then
    for p in "${HERE}"/patches/*.patch; do
        git -C "${TARGET}" apply --check "${p}" 2>/dev/null && git -C "${TARGET}" apply "${p}"
    done
fi
(cd "${HERE}/overlay" && find . -type f ! -name "*.pyc" | while read -r f; do
    mkdir -p "${TARGET}/$(dirname "${f}")"
    cp "${f}" "${TARGET}/${f}"
done)
echo "CorrectNav at ${COMMIT} with the ArbiterVLN overlay: ${TARGET}"
