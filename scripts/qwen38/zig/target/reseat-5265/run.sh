#!/usr/bin/env bash
# run.sh TREE OUT - re-seat the r5-dev composition onto the base checked out in TREE (b25ea98de), using the
# resolvers in this directory. resolve_NNNN.py copies this directory's NNNN/<path> files over the conflicted tree.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$1; OUT=$2
git -C "$TREE" reset -q --hard b25ea98de72b708746501b2082a0c77d6932c1eb
git -C "$TREE" clean -fdq
# this re-seat's source is the 1ece6e6db series (reseat.py now defaults to the b25ea98de package)
export SERIES=patches/main-1ece6e6db-r5-dev OLD_BASE=1ece6e6dbbc073582d50738ce8e73e3c3261a73b
python3 "$HERE/../reseat_tree.py" "$TREE" "$OUT" "$HERE"
