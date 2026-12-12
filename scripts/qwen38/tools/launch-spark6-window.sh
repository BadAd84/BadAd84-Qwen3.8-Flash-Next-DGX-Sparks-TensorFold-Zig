#!/usr/bin/env bash
# launch-spark6-window.sh - the ONLY way to start a spark6 window driver (OTS-652, OTS-938, OTS-950). Runs on FORGE.
# usage: launch-spark6-window.sh [--issue <OTS-N|uuid>] [--notify <agent-uuid>] [--no-post] <driver.sh> [driver args...]
# 1. require-dispatcher-off-qwen.sh (same dir) runs FIRST; on refusal this exits non-zero before ANY ssh/scp,
#    so the lock is never taken and production is never stopped.
# 2. Only then: scp the driver to a NEW file spark6:~/work/<stem>.launch-<utc>-<pid>.sh (never the plain name: scp
#    rewrites an existing file in place, and bash would read the new bytes into a driver that is still running) and
#    start it detached (setsid nohup, log <that file>.nohup, exit status in <that file>.rc).
# 3. When --issue <OTS-N> (or OTS_ISSUE) is set, starts a lightweight systemd --user watcher unit on forge that
#    polls the remote PID read-only and posts one completion comment (unit, rc, wall time, log path) on exit (OTS-950).
# 2a. (OTS-1458) Preflight, read-only ssh, after the guard and before any scp: refuse with exit 3 when
#     - production's serve container (SPARK6_SERVE_CONTAINER, default qwen38-flash-next-tf, the name
#       ~/checkpoint-serve/start.sh and ~/upstream-serve/start.sh own) is running AND either the launch is a STAGING run
#       (STAGING=1 in this env, as a driver argument, or assigned in the driver file: window790.sh's step-0-only
#       build) or any other container already runs on the host (a build beside production, OTS-790: ~5 GB more host
#       memory than the old serve took spark6 down at 2026-12-12 10:08Z). Builds belong on forge-build (nvcc 13.3 sm_121).
#     - spark6's / (a 4 GB RAM-backed overlay) is >= 90% used or has < 400 MB free (SPARK6_ROOT_MAX_PCT, SPARK6_ROOT_MIN_FREE_MB).
#     A preflight that cannot read the host (ssh failure, garbled output) refuses too.
# Env: SPARK6_HOST (default spark6), OTS_ISSUE, SPARK6_SERVE_CONTAINER, SPARK6_ROOT_MAX_PCT, SPARK6_ROOT_MIN_FREE_MB, SPARK_LAUNCH_SYSTEMD_RUN, SPARK_LAUNCH_EVENT_BIN.
# Exit: 2 usage, 3 refused by the guard or failed to arm the watcher, else scp/ssh's own status.
set -u

usage() {
  echo "usage: launch-spark6-window.sh [--issue <OTS-N|uuid>] [--notify <agent-uuid>] [--no-post] <driver.sh> [args...]" >&2
  exit 2
}

issue="${OTS_ISSUE:-${MULTICA_ISSUE:-}}"
notify="${SPARK_WINDOW_NOTIFY:-}"
no_post="${SPARK_WINDOW_NO_POST:-0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --issue) [ $# -ge 2 ] || usage; issue=$2; shift 2 ;;
    --issue=*) issue=${1#--issue=}; shift ;;
    --notify) [ $# -ge 2 ] || usage; notify=$2; shift 2 ;;
    --notify=*) notify=${1#--notify=}; shift ;;
    --no-post) no_post=1; shift ;;
    -h|--help) usage ;;
    --) shift; break ;;
    -*) echo "launch-spark6-window.sh: unknown option: $1" >&2; usage ;;
    *) break ;;
  esac
done

if [ $# -lt 1 ] || [ ! -f "$1" ]; then
  usage
fi
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GUARD="${SPARK6_DISPATCHER_GUARD:-$D/require-dispatcher-off-qwen.sh}"
if [ ! -x "$GUARD" ] && [ -x "$HOME/work/tools/require-dispatcher-off-qwen.sh" ]; then
  GUARD="$HOME/work/tools/require-dispatcher-off-qwen.sh"
fi
drv=$1; shift
"$GUARD" || exit 3

host=${SPARK6_HOST:-spark6}

# ---- OTS-1458 preflight: no builds beside production, root overlay not full (read-only ssh, nothing is copied yet) ----
serve_c=${SPARK6_SERVE_CONTAINER:-qwen38-flash-next-tf}
root_max_pct=${SPARK6_ROOT_MAX_PCT:-90}
root_min_free_mb=${SPARK6_ROOT_MIN_FREE_MB:-400}
staging=0
[ "${STAGING:-0}" = 1 ] && staging=1
for a in "$@"; do case $a in STAGING=1|--staging|--staging=1) staging=1 ;; esac; done
grep -Eq '^[[:space:]]*(export[[:space:]]+)?STAGING=1([[:space:]]|$)' "$drv" && staging=1
# shellcheck disable=SC2029
facts=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "docker ps --format 'C {{.Names}}'; df -Pk / | awk 'NR==2 {print \"D \" \$2 \" \" \$4 \" \" \$5}'") \
  || { echo "launch-spark6-window.sh: REFUSED: preflight ssh to $host failed; not copying or starting anything" >&2; exit 3; }
serving=0; others=""
while read -r tag a b c; do
  [ "$tag" = C ] || continue
  if [ "$a" = "$serve_c" ]; then serving=1; elif [ -n "$a" ]; then others="${others:+$others,}$a"; fi
done <<<"$facts"
read -r _ size_k avail_k pct <<<"$(printf '%s\n' "$facts" | awk '$1 == "D"')"
case "${size_k:-}${avail_k:-}" in ''|*[!0-9]*) echo "launch-spark6-window.sh: REFUSED: preflight could not read df for / on $host (got: $(printf '%s' "$facts" | tr '\n' ' '))" >&2; exit 3 ;; esac
pct=${pct%\%}
case "$pct" in ''|*[!0-9]*) echo "launch-spark6-window.sh: REFUSED: preflight could not read the use% of / on $host" >&2; exit 3 ;; esac
if [ "$serving" = 1 ] && [ "$staging" = 1 ]; then
  echo "launch-spark6-window.sh: REFUSED: STAGING run requested while $serve_c is serving on $host. A staging step builds (zig fatbins + nvcc) beside production; do it on forge-build (nvcc 13.3 sm_121) and copy the staged binaries over. Nothing was copied or started." >&2
  exit 3
fi
if [ "$serving" = 1 ] && [ -n "$others" ]; then
  echo "launch-spark6-window.sh: REFUSED: $serve_c is serving on $host and another container is already running ($others), a build or bench beside production. Stop it, or build on forge-build (nvcc 13.3 sm_121). Nothing was copied or started." >&2
  exit 3
fi
free_mb=$((avail_k / 1024))
if [ "$pct" -ge "$root_max_pct" ] || [ "$free_mb" -lt "$root_min_free_mb" ]; then
  echo "launch-spark6-window.sh: REFUSED: / on $host (a RAM-backed overlay) is ${pct}% used with ${free_mb} MB free (limits: < ${root_max_pct}% used and >= ${root_min_free_mb} MB free). Clean it first. Nothing was copied or started." >&2
  exit 3
fi
stem=$(basename "$drv" .sh)
ts=$(date -u +%Y%m%dT%H%M%SZ)
name=$stem.launch-$ts-$$.sh
scp -q "$drv" "$host:work/$name" || exit $?
# Empty "$@" must produce NO argument: `printf ' %q' "$@"` with $# == 0 yields " ''", which would
# give every zero-arg driver a bogus empty "$1". (OTS-1203)
q=""
[ $# -gt 0 ] && q=$(printf ' %q' "$@")
rn=$(printf %q "$name")
t0=$(date +%s)

# shellcheck disable=SC2016
remote_runner='
base=$1; shift
rc=143
child=""
on_sig() {
  rc=$1
  trap "" TERM INT
  if [ -n "$child" ]; then
    kill -TERM -- -$$ 2>/dev/null || kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  echo "rc=$rc end $(date -u +%H:%M:%SZ)" >> "$base.nohup"
  printf "%s\n" "$rc" > "$base.rc"
  exit "$rc"
}
trap "on_sig 143" TERM
trap "on_sig 130" INT
"$@" &
child=$!
wait "$child"
rc=$?
trap - TERM INT
echo "rc=$rc end $(date -u +%H:%M:%SZ)" >> "$base.nohup"
printf "%s\n" "$rc" > "$base.rc"
exit "$rc"
'
rq=$(printf '%q' "$remote_runner")

# shellcheck disable=SC2029
out=$(ssh "$host" "cd ~/work || exit 1; setsid nohup bash -c $rq _ ./$rn bash ./$rn$q > ./$rn.nohup 2>&1 < /dev/null & echo started ~/work/$rn pid \$!")
ssh_rc=$?
printf '%s\n' "$out"
[ "$ssh_rc" -eq 0 ] || exit "$ssh_rc"

rpid=$(printf '%s\n' "$out" | awk '/^started /{print $NF}' | tail -1)
EVENT_BIN=${SPARK_LAUNCH_EVENT_BIN:-$HOME/.local/bin/multica-job-event}
SYSTEMD_RUN=${SPARK_LAUNCH_SYSTEMD_RUN:-systemd-run}
# 21600s (6h) matches org-delivery-hygiene detached-job wakeup ceiling; +300s grace lets watch post rc=124 before systemd stop.
max_wall=${SPARK_WATCH_MAX_SEC:-21600}
unit_max_sec=$(( max_wall + 300 ))

if [ "$no_post" != "1" ] && [ -n "$issue" ] && [[ "${rpid:-}" =~ ^[0-9]+$ ]] && [ -x "$EVENT_BIN" ]; then
  safe_stem=$(printf '%s' "$stem" | tr -cs 'A-Za-z0-9_-' '-' | cut -c1-32)
  wunit="spark6-watch-${safe_stem}-${ts}-$$"
  # 256M MemoryMax: light Python + ssh polling unit; RuntimeMaxSec bounds persistent SSH outages.
  "$SYSTEMD_RUN" --user --unit="$wunit" --collect -p MemoryMax=256M -p RuntimeMaxSec="$unit_max_sec" \
    -E "PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" -E "HOME=$HOME" \
    ${MULTICA_CLI_PATH:+-E "MULTICA_CLI_PATH=$MULTICA_CLI_PATH"} \
    ${MULTICA_JOB_EVENT_HOME:+-E "MULTICA_JOB_EVENT_HOME=$MULTICA_JOB_EVENT_HOME"} \
    ${MULTICA_JOB_EVENT_CONFIG:+-E "MULTICA_JOB_EVENT_CONFIG=$MULTICA_JOB_EVENT_CONFIG"} \
    ${MULTICA_JOB_EVENT_CLI:+-E "MULTICA_JOB_EVENT_CLI=$MULTICA_JOB_EVENT_CLI"} \
    -- /usr/bin/python3 -I "$EVENT_BIN" watch \
      --source spark-window \
      --issue "$issue" \
      --unit "$wunit" \
      --ssh-host "$host" \
      --pid "$rpid" \
      --rc-file "work/$name.rc" \
      --log-file "work/$name.nohup" \
      --log "$host:~/work/$name.nohup" \
      --start-epoch "$t0" \
      --max-wall "$max_wall" \
      --key "spark-window:$wunit:$issue:$rpid-$t0" \
      ${notify:+--notify "$notify"} >/dev/null
  # set -u only: "$SYSTEMD_RUN" status is NOT checked by the shell, and a silent failure would leave
  # the detached job running with no completion watcher while the launcher reported success. (OTS-1203)
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "launch: FAILED to arm watcher (systemd-run rc=$rc); the Spark job IS running without a completion watcher" >&2
    exit 3
  fi
  echo "watcher $wunit armed on forge -> posts completion comment on $issue when $host pid $rpid exits"
elif [ "$no_post" != "1" ] && [ -z "$issue" ]; then
  echo "launch-spark6-window.sh: note: pass --issue OTS-NNN (or OTS_ISSUE=OTS-NNN) to post a completion comment on exit" >&2
fi
if [ "$no_post" != "1" ] && [ -n "$issue" ]; then
  if ! [[ "${rpid:-}" =~ ^[0-9]+$ ]]; then
    echo "launch: WARNING no remote pid parsed from ssh output; the Spark job may be running WITHOUT a completion watcher" >&2
  elif [ ! -x "$EVENT_BIN" ]; then
    echo "launch: WARNING $EVENT_BIN is not executable; the Spark job IS running WITHOUT a completion watcher" >&2
  fi
fi
exit 0
