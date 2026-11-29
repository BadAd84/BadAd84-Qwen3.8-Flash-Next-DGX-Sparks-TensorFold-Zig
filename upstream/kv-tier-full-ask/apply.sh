#!/usr/bin/env bash
# apply.sh [--check] TREE - this package's patch on ashhart/TensorFold main edb66d7e6d86c5f9de3792d21e72681d8609fda7, in filename order.
# --check proves every patch applies and writes nothing to TREE's files or index (a scratch index holds the result).
set -euo pipefail
BASE=edb66d7e6d86c5f9de3792d21e72681d8609fda7
check=0
if [ "${1:-}" = "--check" ]; then check=1; shift; fi
TREE=$(cd "${1:?usage: apply.sh [--check] TREE}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
( cd "$HERE" && sha256sum -c --quiet SHA256SUMS ) || { echo "apply.sh: the patches do not match SHA256SUMS"; exit 2; }
cd "$TREE"
[ "$(git rev-parse HEAD)" = "$BASE" ] || { echo "apply.sh: $TREE is not at $BASE"; exit 2; }
n=0
if [ "$check" = 1 ]; then
  idx="$(git rev-parse --git-dir)/kv-tier-full-ask-check.index"
  rm -f "$idx"
  trap 'rm -f "$idx"' EXIT
  export GIT_INDEX_FILE="$idx"
  git read-tree HEAD
  for p in "$HERE"/[0-9]*.patch; do
    git apply --cached --whitespace=nowarn "$p" || { echo "apply.sh: $(basename "$p") does not apply"; exit 1; }
    n=$((n + 1))
  done
  echo "apply.sh: $n patch(es) apply on $BASE (nothing written)"
  exit 0
fi
for p in "$HERE"/[0-9]*.patch; do
  git apply --whitespace=nowarn "$p" || { echo "apply.sh: $(basename "$p") does not apply"; exit 1; }
  n=$((n + 1))
done
echo "apply.sh: $n patch(es) applied on $BASE"
