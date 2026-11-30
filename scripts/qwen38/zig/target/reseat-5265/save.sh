#!/usr/bin/env bash
# save.sh TREE NNNN FILE... - store the hand-resolved FILEs (repo paths) as patch NNNN's resolution; they are copied over
# the merged tree by resolve_NNNN.py on every run. Adds to an existing resolution.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TREE=$1; N=$2; shift 2
for f in "$@"; do
  ! grep -q '^<<<<<<< ' "$TREE/$f" || { echo "$f still has markers"; exit 1; }
  mkdir -p "$HERE/$N/$(dirname "$f")"; cp "$TREE/$f" "$HERE/$N/$f"
done
cat > "$HERE/resolve_$N.py" <<P
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _copy
_copy.run(os.path.dirname(os.path.abspath(__file__)), "$N", sys.argv[1])
P
