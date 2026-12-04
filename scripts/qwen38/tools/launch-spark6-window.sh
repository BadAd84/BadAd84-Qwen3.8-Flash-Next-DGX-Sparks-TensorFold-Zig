#!/usr/bin/env bash
# launch-spark6-window.sh - the ONLY way to start a spark6 window driver (OTS-652). Runs on FORGE.
# usage: launch-spark6-window.sh <driver.sh> [driver args...]
# 1. require-dispatcher-off-qwen.sh (same dir) runs FIRST; on refusal this exits non-zero before ANY ssh/scp,
#    so the lock is never taken and production is never stopped.
# 2. Only then: scp the driver to a NEW file spark6:~/work/<stem>.launch-<utc>-<pid>.sh (never the plain name: scp
#    rewrites an existing file in place, and bash would read the new bytes into a driver that is still running) and
#    start it detached (setsid nohup, log <that file>.nohup).
# Env: SPARK6_HOST (default spark6) - ssh target.
# Exit: 2 usage, 3 refused by the guard, else scp/ssh's own status.
set -u
[ $# -ge 1 ] && [ -f "$1" ] || { echo "usage: launch-spark6-window.sh <driver.sh> [args...]" >&2; exit 2; }
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
drv=$1; shift
"$D/require-dispatcher-off-qwen.sh" || exit 3
host=${SPARK6_HOST:-spark6}
stem=$(basename "$drv" .sh)
name=$stem.launch-$(date -u +%Y%m%dT%H%M%SZ)-$$.sh
scp -q "$drv" "$host:work/$name" || exit $?
q=$(printf ' %q' "$@")
rn=$(printf %q "$name")
exec ssh "$host" "cd ~/work && setsid nohup bash ./$rn$q > ./$rn.nohup 2>&1 < /dev/null & echo started ~/work/$rn pid \$!"
