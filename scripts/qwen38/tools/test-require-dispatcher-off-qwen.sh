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
for c in scp; do printf '#!/bin/sh\necho %s "$@" >> %s/calls\n' "$c" "$T" > "$T/bin/$c"; chmod +x "$T/bin/$c"; done
# ssh stub: the OTS-1458 preflight (its command holds `docker ps`) is answered from $T/facts and logged as "pre", every
# other ssh is logged as "ssh" so the launch-call counts below stay what they were
cat > "$T/bin/ssh" <<STUB
#!/bin/sh
case "\$*" in *"docker ps"*) echo pre >> $T/calls; [ -e $T/pre_fail ] && exit 255; cat $T/facts; exit 0 ;; esac
echo ssh "\$@" >> $T/calls
STUB
chmod +x "$T/bin/ssh"
serve_only() { printf 'C qwen38-flash-next-tf\nD 4194304 4189504 1%%\n' > "$T/facts"; }
serve_only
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

# ---- OTS-1458 preflight: no builds beside production, root overlay (stubbed ssh, no live spark6) ----
pf() { : > "$T/calls"; PATH=$T/bin:$PATH MULTICA_CLI_PATH=$T/cli "$@" >"$T/out" 2>"$T/err"; echo $?; }
nolaunch() { if ! grep -Eq '^(scp|ssh)' "$T/calls"; then echo "ok   $1: nothing copied or started"; else echo "FAIL $1: scp/ssh launch call made"; fail=1; fi; }
stub 'echo "{\"model\":\"ds4.1-local\"}"'
serve_only; echo 'echo hi' > "$T/drv.sh"
ck "P1 serving, no STAGING, only the serve container -> launches" "$(pf "$L" "$T/drv.sh" a)" 0
ck "P1 launched: one scp" "$(grep -c '^scp' "$T/calls")" 1
ck "P2 STAGING=1 in env while serving -> refused 3" "$(STAGING=1 pf "$L" "$T/drv.sh")" 3
nolaunch "P2"; grep -q 'forge-build' "$T/err" && echo "ok   P2 message points to forge-build" || { echo "FAIL P2 message"; fail=1; }
ck "P2b STAGING=1 as a driver arg while serving -> refused 3" "$(pf "$L" "$T/drv.sh" STAGING=1)" 3; nolaunch "P2b"
printf 'STAGING=${STAGING:-0}\necho hi\n' > "$T/drv-default.sh"
ck "P2c driver that only defaults STAGING to 0 -> launches" "$(pf "$L" "$T/drv-default.sh")" 0
printf 'export STAGING=1\necho hi\n' > "$T/drv-staging.sh"
ck "P2d driver file that sets STAGING=1 while serving -> refused 3" "$(pf "$L" "$T/drv-staging.sh")" 3; nolaunch "P2d"
printf 'D 4194304 4189504 1%%\n' > "$T/facts"
ck "P3 STAGING=1 while the serve is DOWN -> launches" "$(STAGING=1 pf "$L" "$T/drv.sh")" 0
printf 'C qwen38-flash-next-tf\nC nvcc-build\nD 4194304 4189504 1%%\n' > "$T/facts"
ck "P4 serving + a non-serve container -> refused 3" "$(pf "$L" "$T/drv.sh")" 3; nolaunch "P4"
grep -q 'nvcc-build' "$T/err" && echo "ok   P4 message names the container" || { echo "FAIL P4 message"; fail=1; }
printf 'C nvcc-build\nD 4194304 4189504 1%%\n' > "$T/facts"
ck "P4b serve down, a container running (a window's own) -> launches" "$(pf "$L" "$T/drv.sh")" 0
printf 'C qwen38-flash-next-tf\nD 4194304 3000000 90%%\n' > "$T/facts"
ck "P5 / at 90 pct used -> refused 3" "$(pf "$L" "$T/drv.sh")" 3; nolaunch "P5"
grep -q '90% used with 2929 MB free' "$T/err" && echo "ok   P5 message prints the numbers" || { echo "FAIL P5 message: $(cat "$T/err")"; fail=1; }
printf 'C qwen38-flash-next-tf\nD 4194304 300000 83%%\n' > "$T/facts"
ck "P6 / at 83 pct but only 292 MB free -> refused 3" "$(pf "$L" "$T/drv.sh")" 3; nolaunch "P6"
printf 'C qwen38-flash-next-tf\nD 4194304 3000000 89%%\n' > "$T/facts"
ck "P7 / at 89 pct with 2929 MB free -> launches" "$(pf "$L" "$T/drv.sh")" 0
printf 'garbage\n' > "$T/facts"
ck "P8 unreadable df -> refused 3 (fails closed)" "$(pf "$L" "$T/drv.sh")" 3; nolaunch "P8"
serve_only; : > "$T/pre_fail"
ck "P9 preflight ssh fails -> refused 3" "$(pf "$L" "$T/drv.sh")" 3; nolaunch "P9"; rm -f "$T/pre_fail"
stub 'echo "{\"model\":\"qwen3.8-local\"}"'
ck "P10 dispatcher refusal still wins first" "$(STAGING=1 pf "$L" "$T/drv.sh")" 3; ck "P10 zero ssh calls (not even the preflight)" "$(wc -l < "$T/calls")" 0
if [ $fail = 0 ]; then echo "ALL PASS"; else echo "FAILED"; exit 1; fi
