#!/usr/bin/env bash
# check-dev-env-values.sh COMPOSED_TREE DEV_ENV - host gate (forge, no GPU): every `export NAME=value` row of DEV_ENV is run
# through the engine's own validator (platform/environment.zig `check`) from COMPOSED_TREE, so a value the engine refuses at
# startup (OTS-1227: TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB=0, min 1) fails here, not on spark6. The rule table is the tree's own;
# nothing is re-implemented. COMPOSED_TREE = a checkout with the package applied (apply.sh), at the tree the image was built from.
# Exit: 0 none refused, 1 a row refused, 2 usage/build failure. Needs zig 0.17.0 on PATH (run it under forge-build).
set -euo pipefail
tree=$(cd "${1:?usage: check-dev-env-values.sh COMPOSED_TREE DEV_ENV}" && pwd)
env=$(readlink -f "${2:?usage: check-dev-env-values.sh COMPOSED_TREE DEV_ENV}")
here=$(cd "$(dirname "$0")" && pwd)
dst=$tree/zig/src/platform/envcheck_dev.zig
[ -f "$tree/zig/src/platform/environment.zig" ] || { echo "check-dev-env-values: $tree is not a TensorFold tree" >&2; exit 2; }
cp "$here/envcheck_dev.zig" "$dst"; trap 'rm -f "$dst"' EXIT
cd "$tree/zig/src/platform"
zig run envcheck_dev.zig -- "$env"
