#!/usr/bin/env bash
# check-env-coverage-selftest.sh: prove the passage gate's two directions on fixtures, with no real tree.
#
# One fixture table carries a name the launcher's filter cannot carry and one it can. The gate must fail a
# stated value it cannot carry ABOVE the defaults marker (a measured lever) and BELOW it (a stated default)
# with the same PASSAGE-LOST class, and must pass the same file when the filter matches both names. Prints
# one line a case and SELFTEST-OK, or SELFTEST-BAD n and exit 1.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
GATE=$HERE/check-env-coverage.py
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
FAIL=0
CHECKS=0

proof() { # name expected actual
  CHECKS=$((CHECKS + 1))
  if [ "$2" = "$3" ]; then
    echo "GATE-SELFTEST $1 ok [$3]"
  else
    echo "GATE-SELFTEST $1 FAILED want [$2] got [$3]"
    FAIL=$((FAIL + 1))
  fi
}

cat > "$T/table-plain.zig" <<'EOF'
        .{ .name = "TF_FLASHNEXT_A", .scope = .cuda, .forms = "bool" },
        .{ .name = "TF_PLAIN_B", .scope = .cuda, .forms = "bool" },
EOF
cat > "$T/table-ok.zig" <<'EOF'
        .{ .name = "TF_FLASHNEXT_A", .scope = .cuda, .forms = "bool" },
        .{ .name = "TF_FLASHNEXT_B", .scope = .cuda, .forms = "bool" },
EOF
printf '# measured lever\nexport TF_FLASHNEXT_A=1\n# --- explicit defaults\nexport TF_PLAIN_B=0\n' > "$T/env-below.env"
printf '# measured lever\nexport TF_PLAIN_B=1\n# --- explicit defaults\nexport TF_FLASHNEXT_A=0\n' > "$T/env-above.env"
printf '# measured lever\nexport TF_FLASHNEXT_A=1\n# --- explicit defaults\nexport TF_FLASHNEXT_B=0\n' > "$T/env-ok.env"
: > "$T/register.env"

run() { # dev passes -> exit code, output in $T/out
  python3 "$GATE" --table "$1" --dev "$2" --register "$T/register.env" --scopes cuda \
    --passes "$3" > "$T/out" 2>&1
}

run "$T/table-plain.zig" "$T/env-below.env" '^(TENSORFOLD|TF_FLASHNEXT)_'
proof below-marker-fails 1 "$?"
proof below-marker-line 1 "$(grep -c 'PASSAGE-LOST TF_PLAIN_B.*a stated default' "$T/out" || true)"

run "$T/table-plain.zig" "$T/env-above.env" '^(TENSORFOLD|TF_FLASHNEXT)_'
proof above-marker-fails 1 "$?"
proof above-marker-line 1 "$(grep -c 'PASSAGE-LOST TF_PLAIN_B.*a measured lever' "$T/out" || true)"

run "$T/table-ok.zig" "$T/env-ok.env" '^(TENSORFOLD|TF_FLASHNEXT)_'
proof carried-below-passes 0 "$?"

run "$T/table-plain.zig" "$T/env-below.env" '^TF_'
proof wider-filter-passes 0 "$?"

# --strict-carried: a carried name outside the table passes only on a raw or launcher verdict.
printf '%s\n' "$(cat "$T/env-ok.env")" 'export TF_OUTSIDE_C=1' > "$T/env-outside.env"
printf '# launcher TF_OUTSIDE_C: fixture, a boot-computed value; evidence docs/ENV-REGISTER.md\n' > "$T/reg-launcher.env"
printf '# raw TF_OUTSIDE_C: fixture, a raw getenv; evidence docs/ENV-REGISTER.md\n' > "$T/reg-raw.env"
printf '# retired TF_OUTSIDE_C: fixture, a name the engine no longer reads; evidence docs/ENV-REGISTER.md\n' > "$T/reg-retired.env"
: > "$T/reg-none.env"
run_strict() { # register -> exit code, output in $T/out
  python3 "$GATE" --table "$T/table-ok.zig" --dev "$T/env-outside.env" --register "$1" --scopes cuda \
    --passes '^TF_' --strict-carried > "$T/out" 2>&1
}
run_strict "$T/reg-launcher.env"
proof strict-launcher-passes 0 "$?"
run_strict "$T/reg-raw.env"
proof strict-raw-passes 0 "$?"
run_strict "$T/reg-none.env"
proof strict-unverdicted-fails 1 "$?"
proof strict-unverdicted-line 1 "$(grep -c 'UNREAD TF_OUTSIDE_C' "$T/out" || true)"
run_strict "$T/reg-retired.env"
proof strict-retired-fails 1 "$?"
proof strict-retired-line 1 "$(grep -c 'UNREAD TF_OUTSIDE_C' "$T/out" || true)"

if [ "$FAIL" = 0 ]; then
  echo "SELFTEST-OK $CHECKS"
  exit 0
fi
echo "SELFTEST-BAD $FAIL"
exit 1
