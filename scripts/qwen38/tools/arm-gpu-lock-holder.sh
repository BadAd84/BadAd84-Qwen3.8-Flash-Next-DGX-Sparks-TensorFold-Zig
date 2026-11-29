#!/usr/bin/env bash
# arm-gpu-lock-holder.sh - arm the spark6 gpu.lock restore holder DETACHED from the calling
# window driver (OTS-374). In the OTS-295 and OTS-57 windows the driver armed its restore
# holder inside its own process tree or transient unit; when the driver died the holder died
# with it, and the box was left without a gpu.lock holder while the production container ran.
# OTS-57 stayed served only because an older holder (pid 216156) happened to survive.
#
# The holder is DEFERRED by design: armed by the driver while the driver is alive, but it
# takes the lock only after the driver's pid is gone. That is what the RUNBOOK check demands
# (docs/RESTORE-HOLDER-RUNBOOK.md): after the driver exits, /proc/locks must show a gpu.lock
# holder whose process start time is LATER than the driver's exit - so the flock process is
# born after the death, not inherited from the driver's tree.
#
# usage: arm-gpu-lock-holder.sh [--after-pid PID] [LOCK] [CONTAINER]
#   --after-pid PID  wait until PID is gone, then take the lock. Default: the calling
#                    driver's pid. PASS --after-pid 0 (or a dead pid) to hold NOW.
#   LOCK             lock file. Default $GPU_LOCK_FILE, then $HOME/work/gpu.lock. A dry run
#                    passes a scratch file ($HOME/work/gpu.lock.drytest), never the real one.
#   CONTAINER        container the holder follows. Default $GPU_LOCK_CONTAINER, then
#                    qwen38-flash-next-tf.
#
# Holder contract (the launcher's, scripts/qwen38/zig/qwen6-start.sh): take the lock, wait up
# to ten minutes for the serve container to appear, hold while the container runs, release
# when it is gone or stopped. While the driver is still alive and holds the lock itself, the
# deferred holder simply has not taken the lock yet - there is a short gap between the
# driver's death and the holder's acquisition, and an earlier flock waiter wins it in FIFO
# order, which is correct.
#
# Mechanism, in preference order; the one used is printed and logged, never silent:
#   1. systemd-run --user, KillMode=mixed, one wrapper that waits for the driver's death and
#      then spawns the hold: outlives the driver's tree, the driver's own unit and the ssh
#      session that started it (spark6 runs Linger=yes); the hold process is born after the
#      driver dies, so the RUNBOOK check's start-time condition holds.
#   2. setsid nohup with fds on the log: outlives the driver's tree and its pgid/sid, but NOT
#      a KillMode=control-group teardown of the driver's own unit; the log says so.
#
# Refuses to arm a second holder for the same lock (exit 3) so a retry cannot double-arm;
# FORCE=1 overrides after a human has checked the existing holder.
#
# State: $HOME/work/gpu-lock-holder-<lock basename>.pid and .log. The RUNBOOK check is
# scripts/qwen38/tools/check-gpu-lock-holder.sh.
set -euo pipefail

# OTS-392: close every fd above 2 this process inherited. The window driver holds gpu.lock on fd 3;
# a holder or waiter that inherits that fd keeps the flock alive after the driver dies (a ghost
# lock), and its own `flock` then waits on that same lock (self-wait). Runs before anything else,
# so the --hold holder (exec flock) and both arm paths start with no driver fd. fd 255 is bash's
# own script fd; it is close-on-exec, so exec drops it anyway.
close_inherited_fds() {
  local d n
  for d in /proc/$BASHPID/fd/*; do
    n=${d##*/}
    if [ "$n" -gt 2 ] && [ "$n" -ne 255 ]; then eval "exec $n>&-"; fi
  done
}
close_inherited_fds

# internal modes first: they must not touch the default-argument parsing below
case "${1:-}" in
--hold)
  # unit main process / fallback child: become the flock holder (new process, born now)
  LOCK=${2:?}; CONTAINER=${3:-qwen38-flash-next-tf}
  # record the holder's own pid: the exec below keeps it, and the RUNBOOK check and the waiter test read it
  echo $$ > "$HOME/work/gpu-lock-holder-$(basename "$LOCK").pid"
  exec -a qwen6-gpu-lock-holder flock -o "$LOCK" bash -c '
    up() { [ "$(docker inspect -f {{.State.Running}} '"$CONTAINER"' 2>/dev/null)" = true ]; }
    for i in $(seq 1 60); do up && break; sleep 10; done
    while up; do sleep 10; done'
  ;;
--wait-gone)  # waiter: block until the driver's pid is gone (pid recycling accepted; a
  PID=${2:?}  # window driver's pid is not reused within the minutes this waits)
  until ! kill -0 "$PID" 2>/dev/null; do sleep 1; done
  exit 0
  ;;
esac

MODE=deferred
if [ "${1:-}" = --after-pid ]; then MODE=now; WAIT_PID=$2; shift 2; fi
LOCK=${1:-${GPU_LOCK_FILE:-$HOME/work/gpu.lock}}
CONTAINER=${2:-${GPU_LOCK_CONTAINER:-qwen38-flash-next-tf}}
SELF=$(readlink -f "$0")  # absolute: the systemd unit runs from $HOME, not the caller's cwd

STATE_DIR=$HOME/work
BASE=$(basename "$LOCK")
PIDFILE=$STATE_DIR/gpu-lock-holder-$BASE.pid
LOGFILE=$STATE_DIR/gpu-lock-holder-$BASE.log
UNIT=gpu-lock-holder-${BASE//[^A-Za-z0-9_.\-]/_}

log() { echo "[$(date -Is)] $*" >> "$LOGFILE"; }
# The arm records its waiter/unit pid only if no pid is recorded yet (noclobber). The hold always
# overwrites with its own pid, so a hold that started before this write (--after-pid 0) keeps its
# pid, and the arm's pid never replaces the real holder's (OTS-392 review).
record_pid() { ( set -C; echo "$1" > "$PIDFILE" ) 2>/dev/null || true; }

if [ "$MODE" = deferred ]; then WAIT_PID=$PPID; fi
if [ "$WAIT_PID" != 0 ] && ! kill -0 "$WAIT_PID" 2>/dev/null; then WAIT_PID=0; fi

# double-arm guard: a live pid file, or a hold already running for this lock
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null && [ "${FORCE:-0}" != 1 ]; then
  echo "gpu-lock-holder: already running pid $(cat "$PIDFILE") for $LOCK ($PIDFILE); not double-arming (FORCE=1 to override)"
  exit 3
fi
if [ "${FORCE:-0}" != 1 ] && pgrep -f "qwen6-gpu-lock-holder -o $LOCK " >/dev/null; then
  pgrep -af "qwen6-gpu-lock-holder -o $LOCK " || true
  echo "gpu-lock-holder: a holder for $LOCK is already on the box (above); not double-arming (FORCE=1 to override)"
  exit 3
fi

# no live holder past the guards: a pidfile left by a dead holder is stale
rm -f "$PIDFILE"
mkdir -p "$STATE_DIR"
touch "$LOCK"
log "arm-gpu-lock-holder: lock=$LOCK container=$CONTAINER after-pid=$WAIT_PID armed by pid $$ (ppid cmdline: $(cat /proc/$PPID/cmdline 2>/dev/null | tr '\0' ' '))"

# 1. systemd-run --user: the unit is outside the driver's tree, its unit and its session;
#    the hold child is born only after the driver's pid is gone. systemd-run cannot take
#    ExecStart/ExecStartPre via -p (it demands a command line), so the wait and the hold are
#    one wrapper; KillMode=mixed so a later `systemctl stop` kills the hold child too.
SYSSTATE=$(systemctl --user is-system-running 2>/dev/null || true)
if [ "$SYSSTATE" = running ] || [ "$SYSSTATE" = degraded ]; then
  if ! systemctl --user is-active --quiet "$UNIT" 2>/dev/null; then
    WAITLINE=':'
    if [ "$WAIT_PID" != 0 ]; then WAITLINE="until ! kill -0 $WAIT_PID 2>/dev/null; do sleep 1; done"; fi
    # the hold runs in a subshell: bash -c tail-call-optimizes a trailing command into an
    # exec, which would keep the unit main pid (born at arm time) as the holder and fail the
    # RUNBOOK start-time check; a subshell is a fresh process born after the driver's death
    if systemd-run --user --collect --unit="$UNIT" -p KillMode=mixed \
         -p Description="deferred gpu.lock holder for $LOCK (OTS-374)" \
         bash -c "$WAITLINE; ( bash $SELF --hold $LOCK $CONTAINER )" >> "$LOGFILE" 2>&1; then
      sleep 1
      MAINPID=$(systemctl --user show -p MainPID --value "$UNIT")
      record_pid "$MAINPID"
      log "armed via systemd-run --user unit=$UNIT KillMode=mixed wait_pid=$WAIT_PID mainpid=$MAINPID"
      log "NOTE: the hold child starts when driver pid $WAIT_PID dies; its start time is then later than the driver's exit"
      echo "gpu-lock-holder: armed via systemd-run --user unit=$UNIT (deferred on driver pid $WAIT_PID; log $LOGFILE)"
      exit 0
    fi
  fi
fi

# 2. setsid nohup: one detached waiter that spawns the hold as a fresh child (new pid, born
#    after the driver's death) and stays on it. The waiter has no lock fd (closed at the top).
#    The hold is a ( ) subshell, NOT the wrapper's last command: bash exec-optimizes a trailing
#    `bash -c` into the wrapper's own pid, which would be born at arm time and fail the RUNBOOK
#    start-time check (OTS-392). The subshell forks, so the holder is a fresh process.
if [ "${FORCE:-0}" != 1 ] && pgrep -f "qwen6-gpu-lock-holder -o $LOCK " >/dev/null; then
  echo "gpu-lock-holder: a holder appeared while arming; not double-arming"
  exit 3
fi
setsid nohup bash -c '
  [ 0 -eq '"$WAIT_PID"' ] || { until ! kill -0 '"$WAIT_PID"' 2>/dev/null; do sleep 1; done; }
  ( bash "'"$SELF"'" --hold "'"$LOCK"'" "'"$CONTAINER"'" )
' >> "$LOGFILE" 2>&1 < /dev/null &
PID=$!
record_pid "$PID"
sleep 1
if ! kill -0 "$PID" 2>/dev/null; then
  echo "gpu-lock-holder: waiter pid $PID died within 1s - see $LOGFILE" >&2
  exit 1
fi
log "armed via setsid nohup waiter pid=$PID (deferred on driver pid $WAIT_PID)"
log "CAVEAT: setsid does not escape a KillMode=control-group teardown of the driver's own unit; prefer the systemd path"
echo "gpu-lock-holder: armed via setsid nohup waiter pid=$PID (deferred on driver pid $WAIT_PID; log $LOGFILE)"
