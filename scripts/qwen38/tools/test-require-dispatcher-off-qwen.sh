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
if grep -q 'ds4.1-local first' "$T/err"; then echo "ok   message names the fix"; else echo "FAIL message"; fail=1; fi
stub 'echo "{\"id\":\"x\"}"';                                   ck "missing model refused" "$(run)" 3
stub 'echo "{\"model\":null}"';                                 ck "null model refused" "$(run)" 3
stub 'echo "{\"model\":\"\"}"';                                 ck "empty model refused" "$(run)" 3
stub 'echo "not json"';                                         ck "garbage refused" "$(run)" 3
stub 'echo "{\"model\":\"ds4.1-local\"}"; exit 1';              ck "CLI failure refused (even with output)" "$(run)" 3
MULTICA_CLI_PATH=$T/nonexistent "$G" >/dev/null 2>&1;           ck "missing CLI refused" "$?" 3
# env bypass attempts must not pass
DISPATCHER_MODEL_OVERRIDE=ds4.1-local DISPATCHER_WANT_MODEL=qwen3.8-local DISPATCHER_ID=x MULTICA_CLI_PATH=$T/cli "$G" >/dev/null 2>&1
ck "env bypass vars ignored (qwen stub still refused)" "$?" 3

# launcher: stub ssh/scp on PATH, count calls
mkdir "$T/bin"; : > "$T/calls"
for c in ssh scp; do printf '#!/bin/sh\necho %s "$@" >> %s/calls\n' "$c" "$T" > "$T/bin/$c"; chmod +x "$T/bin/$c"; done
echo 'echo hi' > "$T/drv.sh"; L=$D/launch-spark6-window.sh
stub 'echo "{\"model\":\"qwen3.8-local\"}"'
PATH=$T/bin:$PATH MULTICA_CLI_PATH=$T/cli "$L" "$T/drv.sh" a >/dev/null 2>&1; ck "launcher refused exits 3" "$?" 3
ck "launcher refused: zero ssh/scp calls" "$(wc -l < "$T/calls")" 0
stub 'exit 1'
PATH=$T/bin:$PATH MULTICA_CLI_PATH=$T/cli "$L" "$T/drv.sh" >/dev/null 2>&1; ck "launcher CLI-fail exits 3" "$?" 3
ck "launcher CLI-fail: zero ssh/scp calls" "$(wc -l < "$T/calls")" 0
stub 'echo "{\"model\":\"ds4.1-local\"}"'
PATH=$T/bin:$PATH MULTICA_CLI_PATH=$T/cli "$L" "$T/drv.sh" a "b c" >/dev/null 2>&1; ck "launcher pass exits 0" "$?" 0
ck "launcher pass: exactly one scp" "$(grep -c '^scp' "$T/calls")" 1
ck "launcher pass: exactly one ssh" "$(grep -c '^ssh' "$T/calls")" 1
if grep -Eq '^scp -q .*/drv\.sh spark6:work/drv\.launch-[0-9TZ]+-[0-9]+\.sh$' "$T/calls"; then echo "ok   driver copied to a fresh per-launch name"; else echo "FAIL remote name"; fail=1; fi
if grep -q 'b\\ c' "$T/calls"; then echo "ok   args quoted for the remote shell"; else echo "FAIL arg quoting"; fail=1; fi
"$L" >/dev/null 2>&1; ck "launcher usage exits 2" "$?" 2
if [ $fail = 0 ]; then echo "ALL PASS"; else echo "FAILED"; exit 1; fi
