#!/usr/bin/env bash
# check-prod-env-selftest.sh: prove check-prod-env.py takes its carried set from the record's FORM.
#
# Fixtures are synthetic and self-contained (a three-row record, a register whose verdicts are all of
# non-carried kinds, a docker-inspect with the pinned r2 image), so the cases do not move when prod.env does.
# An `export` row is carried whatever its verdict kind; an `unset` row is not. Cases:
#   clean           record and container agree                       -> rc 0, no findings
#   missing         export row not in the container                  -> MISSING, rc 1
#   extra           container name not in the record                 -> EXTRA, rc 1
#   present         `unset` row present in the container             -> PRESENT, rc 1
#   diff            value differs                                    -> DIFF, rc 1
#   wrong-image     the container is not the pinned image            -> rc 3
#   real-r2-record  prod.env against ProdEnvR2/inspect.json          -> rc 0, 0 problems
# The `clean` case is itself the verdict-kind proof: every row is `debt`/`inert`, kinds the old
# CARRIED_KINDS gate treated as "not carried".
# `--mutant` restores the old CARRIED_KINDS gating in a copy of the gate and expects this selftest to FAIL.
# Prints one line a case and SELFTEST-OK <n>, or SELFTEST-BAD <n> and exit 1.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
GATE=$HERE/../../../scripts/qwen38/zig/target/env/check-prod-env.py
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
FAIL=0
CASES=0
if [ "${1:-}" = "--mutant" ]; then
  python3 - "$GATE" "$T/mutant-gate.py" <<'PY'
import sys
s = open(sys.argv[1], encoding="utf-8").read()
old = 'carried = {n: v for n, v in stated.items() if v[0] == "value"}'
assert old in s, "mutant anchor moved"
new = ('CARRIED_KINDS = {"measured", "launcher"}\n'
       '    carried = {n: v for n, v in stated.items() if kinds.get(n) in CARRIED_KINDS or n in baked}')
open(sys.argv[2], "w", encoding="utf-8").write(s.replace(old, new))
PY
  [ -s "$T/mutant-gate.py" ] || { echo "MUTANT-NOT-BUILT"; exit 2; }
  GATE=$T/mutant-gate.py
fi

IMG=tensorfold-qwen38:ckpt-r2-qwen-b366fa83
cat > "$T/prod.env" <<'E'
# Cite: x:1
export TF_ONE=1
# Cite: x:2
export TF_TWO=2
# Cite: x:3
unset TF_THREE
E
cat > "$T/register.env" <<'E'
# prod debt TF_ONE: a default nobody measured
# prod inert TF_TWO: cannot be a lever here
# prod debt TF_THREE: dev unsets it
E
mk() { # file image env...
  local f=$1 img=$2; shift 2
  python3 - "$f" "$img" "$@" <<'PY'
import json, sys
json.dump({"Config": {"Image": sys.argv[2], "Env": sys.argv[3:]}}, open(sys.argv[1], "w"))
PY
}
mk "$T/clean.json" "$IMG" TF_ONE=1 TF_TWO=2 PATH=/bin
mk "$T/missing.json" "$IMG" TF_ONE=1
mk "$T/extra.json" "$IMG" TF_ONE=1 TF_TWO=2 TF_FOUR=4
mk "$T/present.json" "$IMG" TF_ONE=1 TF_TWO=2 TF_THREE=3
mk "$T/diff.json" "$IMG" TF_ONE=1 TF_TWO=9
mk "$T/img.json" "tensorfold-qwen38:other" TF_ONE=1 TF_TWO=2

run() { # name inspect want_rc pattern
  local name=$1 insp=$2 want=$3 pattern=$4
  CASES=$((CASES + 1))
  python3 "$GATE" --prod "$T/prod.env" --register "$T/register.env" --inspect "$insp" > "$T/out" 2>&1
  local rc=$?
  if [ "$rc" = "$want" ] && { [ -z "$pattern" ] && ! grep -qE '^(DIFF|MISSING|PRESENT|EXTRA)' "$T/out" || [ -n "$pattern" ] && grep -q "$pattern" "$T/out"; }; then
    echo "PROD-ENV-SELFTEST $name ok [rc $rc${pattern:+, $pattern}]"
  else
    echo "PROD-ENV-SELFTEST $name FAILED want rc $want${pattern:+ with $pattern} got rc $rc: $(head -2 "$T/out" | tr '\n' '|')"
    FAIL=$((FAIL + 1))
  fi
}
run clean "$T/clean.json" 0 ''
run missing "$T/missing.json" 1 '^MISSING TF_TWO'
run extra "$T/extra.json" 1 '^EXTRA TF_FOUR'
run present "$T/present.json" 1 '^PRESENT TF_THREE'
run diff "$T/diff.json" 1 '^DIFF TF_TWO'
run wrong-image "$T/img.json" 3 ''

# the real r2 record against the captured r2 container (274 exports carried, 48 unsets absent)
CASES=$((CASES + 1))
ENVD=$HERE/../../../scripts/qwen38/zig/target/env
python3 "$GATE" --prod "$ENVD/prod.env" --register "$ENVD/register.env" --inspect "$HERE/../ProdEnvR2/inspect.json" > "$T/out" 2>&1
rc=$?
if [ "$rc" = 0 ] && grep -q ' 0 problem(s)' "$T/out"; then
  echo "PROD-ENV-SELFTEST real-r2-record ok [rc 0, $(tail -1 "$T/out")]"
else
  echo "PROD-ENV-SELFTEST real-r2-record FAILED rc $rc: $(tail -2 "$T/out" | tr '\n' '|')"
  FAIL=$((FAIL + 1))
fi

if [ "$FAIL" = 0 ]; then
  echo "SELFTEST-OK $CASES"
  exit 0
fi
echo "SELFTEST-BAD $FAIL"
exit 1
