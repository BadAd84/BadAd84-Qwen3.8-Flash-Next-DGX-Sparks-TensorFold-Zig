#!/usr/bin/env bash
# test-require-dispatcher-off-qwen.sh - CPU-only test for require-dispatcher-off-qwen.sh (OTS-652). Stub CLI, scratch
# lock; proves every refusal exits 3 and a refused driver never reaches its flock on the lock file.
set -u
D=$(cd "$(dirname "$0")" && pwd); G=$D/require-dispatcher-off-qwen.sh
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail=0
ck() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got $2 want $3"; fail=1; fi; }
stub() { printf '#!/bin/sh\n%s\n' "$1" > "$T/cli"; chmod +x "$T/cli"; }
run() { MULTICA_CLI_PATH=$T/cli "$G" >"$T/out" 2>"$T/err"; echo $?; }

stub 'echo "{\"id\":\"x\",\"model\":\"ds4.1-local\"}"';        ck "ds4.1-local passes" "$(run)" 0
stub 'echo "{\"model\":\"qwen3.8-local\"}"';                    ck "qwen3.8-local refused" "$(run)" 3
grep -q 'ds4.1-local first' "$T/err" && echo "ok   message names the fix" || { echo "FAIL message"; fail=1; }
stub 'echo "{\"id\":\"x\"}"';                                   ck "missing model refused" "$(run)" 3
stub 'echo "{\"model\":null}"';                                 ck "null model refused" "$(run)" 3
stub 'echo "{\"model\":\"\"}"';                                 ck "empty model refused" "$(run)" 3
stub 'echo "not json"';                                         ck "garbage refused" "$(run)" 3
stub 'echo "{\"model\":\"ds4.1-local\"}"; exit 1';              ck "CLI failure refused (even with output)" "$(run)" 3
MULTICA_CLI_PATH=$T/nonexistent "$G" >/dev/null 2>&1;           ck "missing CLI refused" "$?" 3
DISPATCHER_MODEL_OVERRIDE=qwen3.8-local "$G" >/dev/null 2>&1;   ck "override wrong refused" "$?" 3
DISPATCHER_MODEL_OVERRIDE=ds4.1-local "$G" >/dev/null 2>&1;     ck "override right passes" "$?" 0

# A driver shaped like window.sh: guard first, then flock the lock. Refused => lock never taken.
: > "$T/gpu.lock"
cat > "$T/driver.sh" <<DRV
#!/usr/bin/env bash
"$G" || { echo fail-open > "$T/WINDOW-DONE"; exit 1; }
touch "$T/REACHED-LOCK"; flock -o "$T/gpu.lock" true
DRV
DISPATCHER_MODEL_OVERRIDE=qwen3.8-local bash "$T/driver.sh" >/dev/null 2>&1; rc=$?
ck "refused driver exits non-zero" "$rc" 1
[ ! -e "$T/REACHED-LOCK" ] && echo "ok   refused driver never reached the lock" || { echo "FAIL reached lock"; fail=1; }
DISPATCHER_MODEL_OVERRIDE=ds4.1-local bash "$T/driver.sh" >/dev/null 2>&1; ck "allowed driver proceeds" "$?" 0
[ -e "$T/REACHED-LOCK" ] && echo "ok   allowed driver reached the lock" || { echo "FAIL"; fail=1; }
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }
