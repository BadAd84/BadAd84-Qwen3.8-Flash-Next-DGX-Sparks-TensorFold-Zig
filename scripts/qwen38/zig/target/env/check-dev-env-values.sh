#!/usr/bin/env bash
# check-dev-env-values.sh COMPOSED_TREE DEV_ENV - host gate (forge, no GPU), two checks:
#  1. every `export NAME=value` row of DEV_ENV is run through the engine's own validator (platform/environment.zig `check`) from
#     COMPOSED_TREE, so a value the engine refuses at startup (OTS-1227: TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB=0, min 1) fails here, not on
#     spark6. The rule table is the tree's own; nothing is re-implemented.
#  2. every exported name with no rule row must be read as a literal somewhere in COMPOSED_TREE/zig/src (a raw-getenv reader), or be
#     listed with a reason in dev-env-unread-allow.txt; otherwise it is a dead row and the gate fails (OTS-1227 Senior ruling).
# COMPOSED_TREE = a checkout with the package applied (apply.sh), at the tree the image was built from.
# Exit: 0 clean, 1 a row refused or an unlisted unread name, 2 usage/build failure. Needs zig 0.17.0 on PATH (run under forge-build).
set -euo pipefail
tree=$(cd "${1:?usage: check-dev-env-values.sh COMPOSED_TREE DEV_ENV}" && pwd)
env=$(readlink -f "${2:?usage: check-dev-env-values.sh COMPOSED_TREE DEV_ENV}")
here=$(cd "$(dirname "$0")" && pwd)
dst=$tree/zig/src/platform/envcheck_dev.zig
[ -f "$tree/zig/src/platform/environment.zig" ] || { echo "check-dev-env-values: $tree is not a TensorFold tree" >&2; exit 2; }
cp "$here/envcheck_dev.zig" "$dst"; trap 'rm -f "$dst"' EXIT
out=$(mktemp); trap 'rm -f "$dst" "$out"' EXIT
rc=0
( cd "$tree/zig/src/platform" && zig run envcheck_dev.zig -- "$env" ) > "$out" 2>&1 || zrc=$?
# envcheck_dev exits 1 when a row is refused; any other non-zero status is the build or run itself failing (documented exit 2)
if [ "${zrc:-0}" = 1 ] && grep -q "^REFUSED " "$out"; then rc=1; elif [ "${zrc:-0}" != 0 ]; then cat "$out" >&2; echo "check-dev-env-values: zig run failed (rc ${zrc})" >&2; exit 2; fi
grep -v '^UNREGISTERED ' "$out" || true
dead=0
while read -r _ name; do
  # the quoted literal, as every real reader spells it ("NAME" in a getenv/read call); a bare word match would count comments and tests
  if grep -rIqF --include='*.zig' --include='*.cu' --include='*.h' -- "\"$name\"" "$tree/zig/src"; then continue; fi
  if grep -qE "^$name[[:space:]]" "$here/dev-env-unread-allow.txt"; then
    echo "unread (allowed, see dev-env-unread-allow.txt): $name"
  else
    echo "UNREAD $name: no rule row and no reader in zig/src, and not in dev-env-unread-allow.txt (dead row)"; dead=1
  fi
done < <(grep '^UNREGISTERED ' "$out" || true)
[ "$dead" = 0 ] || rc=1
exit $rc
