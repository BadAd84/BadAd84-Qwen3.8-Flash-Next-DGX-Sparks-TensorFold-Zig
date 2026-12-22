#!/usr/bin/env bash
# apply.sh [--check] TREE - the r5-dev composition, in filename order onto a pristine TensorFold checkout at the base.
# Base: upstream ashhart/TensorFold main at 57554ff216c188e5b190cfdfc74ef567b3713209 (2026-12-19). CHECKPOINT: OTS-1907 + OTS-1929 re-seat + OTS-1909's 0066, OTS-1986's 0067, OTS-2009's 0068, OTS-2172's 0069, 44 patches + the 0065 pins file = 46 files, see RECORD.md.
# Unified series combining main (b25ea98de-r5-dev: 0004 Windows fix, 0046 packers_max=16, 0051-0055, 0060 contract
# limits SMS/ABSENT + qmmf_ld 13.3 receipts) and checkpoint-resync-qwen (0050, 0056, 0057/0051, 0058/0060, 0059),
# with upstream-merged patches 0001 (#4075), 0014 (#3218), 0024 (#5738), 0042 (#5704, keeping cuda_part_rows_test.zig
# as 0042-part-rows-test.patch), and 0043 (#5704) retired.
# --check proves every patch applies and writes nothing to TREE's files or index: it uses a scratch index.
set -euo pipefail
BASE=57554ff216c188e5b190cfdfc74ef567b3713209
check=0
if [ "${1:-}" = "--check" ]; then check=1; shift; fi
TREE=$(cd "${1:?usage: apply.sh [--check] TREE}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
( cd "$HERE" && sha256sum -c --quiet SHA256SUMS ) || { echo "apply.sh: this package's patches do not match SHA256SUMS"; exit 2; }
cd "$TREE"
[ "$(git rev-parse HEAD)" = "$BASE" ] || { echo "apply.sh: $TREE is not at $BASE"; exit 2; }
n=0
if [ "$check" = 1 ]; then
  idx="$(git rev-parse --git-dir)/r5-dev-check.index"
  rm -f "$idx"
  trap 'rm -f "$idx"' EXIT
  export GIT_INDEX_FILE="$idx"
  git read-tree HEAD
  for p in "$HERE"/[0-9]*.patch; do
    git apply --cached --whitespace=nowarn "$p" || { echo "apply.sh: $(basename "$p") does not apply"; exit 1; }
    n=$((n + 1))
  done
  echo "apply.sh: $n patches apply on $BASE in order (nothing written)"
  exit 0
fi
[ -z "$(git status --porcelain)" ] || { echo "apply.sh: $TREE has local changes"; exit 2; }
for p in "$HERE"/[0-9]*.patch; do
  git apply --whitespace=nowarn "$p" || { echo "apply.sh: $(basename "$p") does not apply"; exit 1; }
  n=$((n + 1))
done
echo "apply.sh: $n patches applied on $BASE"
