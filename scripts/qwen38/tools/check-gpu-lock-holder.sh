#!/usr/bin/env bash
# check-gpu-lock-holder.sh - the OTS-374 RUNBOOK check, automated: after a window driver has
# exited, /proc/locks must show a gpu.lock holder (1) whose lock is the inode of the lock file
# itself (a ghost copy of the file under another name fails here), (2) whose start time is
# LATER than the driver's exit, (3) which is still alive, and (4) which is not blocked as a
# waiter on the same lock (the expected holder seen as a `->` waiter is a self-wait; OTS-392).
#
# usage: check-gpu-lock-holder.sh LOCK DRIVER_EXIT_TIME [HOLDER_PID]
#   HOLDER_PID         optional; the expected holder. Without it the helper's pidfile
#                      (~/work/gpu-lock-holder-<lock>.pid) is the expected pid for the self-wait check.
#   LOCK               the lock file, e.g. $HOME/work/gpu.lock or the drytest scratch file
#   DRIVER_EXIT_TIME   the driver's exit time, anything `date -d` parses: `date -Is` output,
#                      `ps -o lstart=` output, or an epoch. For a killed driver, the time the
#                      kill was issued is the exit time.
#   HOLDER_PID         optional; when given, the FLOCK entry's pid must equal it.
#
# Exit 0 all checks pass, 1 with one line per failure. The raw /proc/locks line, the holder
# pid, its start time and the driver exit time are printed either way.
#
# The manual form of this check (docs/RESTORE-HOLDER-RUNBOOK.md):
#   stat -c 'inode=%i' $LOCK
#   grep -w FLOCK /proc/locks                       # holder pid is field 5; "->" lines are waiters
#   ps -o pid,lstart,cmd -p <holder pid>
#   echo $(( $(date -d "$exit" +%s) - $(date -d "$start" +%s) ))   # must be negative
set -u

LOCK=${1:?usage: check-gpu-lock-holder.sh LOCK DRIVER_EXIT_TIME [HOLDER_PID]}
EXIT_T=${2:?missing DRIVER_EXIT_TIME}
WANT_PID=${3:-}

fail=0
if [ ! -f "$LOCK" ]; then
  echo "FAIL: lock file $LOCK does not exist"
  exit 1
fi
INODE=$(stat -c %i "$LOCK")
EXIT_EPOCH=$(date -d "$EXIT_T" +%s) || { echo "FAIL: cannot parse exit time '$EXIT_T'"; exit 1; }
echo "lock=$LOCK inode=$INODE driver_exit=$EXIT_T (epoch $EXIT_EPOCH)"

# /proc/locks FLOCK lines: "1: FLOCK ADVISORY WRITE <pid> <dev>:<inode> 0 EOF"; a conflict
# chain line inserts "->" after the id, shifting pid to field 6.
# Only the first form is a holder; a "->" line is a process BLOCKED waiting for the lock, which
# is printed but never counted as the holder.
MATCHES=$(awk -v ino=":$INODE " '/FLOCK/ && index($0, ino) && $2 != "->" { print $5 }' /proc/locks)
WAITERS=$(awk -v ino=":$INODE " '/FLOCK/ && index($0, ino) && $2 == "->" { print $6 }' /proc/locks)
# OTS-392: the expected holder (the pid passed in, else the helper's pidfile pid) must HOLD the lock.
# Seen as a waiter it is a self-wait: it was armed to take the lock and is blocked on a lock an
# inherited fd still holds.
EXPECT=${WANT_PID:-}
PIDFILE=$HOME/work/gpu-lock-holder-$(basename "$LOCK").pid
if [ -z "$EXPECT" ] && [ -f "$PIDFILE" ]; then EXPECT=$(cat "$PIDFILE" 2>/dev/null || true); fi
for W in $WAITERS; do
  echo "waiter (blocked, not the holder): pid=$W $(ps -o lstart=,args= -p "$W" 2>/dev/null | cut -c1-120)"
  if [ -n "$EXPECT" ] && [ "$W" = "$EXPECT" ]; then
    echo "FAIL: expected holder pid $EXPECT is a WAITER on $LOCK, not the holder (self-wait: an inherited fd still holds the lock)"
    fail=1
  fi
done

if [ -z "$MATCHES" ]; then
  echo "FAIL: no FLOCK entry on /proc/locks matches inode $INODE (lock $LOCK is not held)"
  grep -w FLOCK /proc/locks || true
  exit 1
fi

for PID in $MATCHES; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "FAIL: FLOCK holder pid $PID holds $LOCK but is not alive (ghost lock: the pid that took it is gone and an inherited fd still holds it)"
    fail=1
    continue
  fi
  START=$(ps -o lstart= -p "$PID")
  START_EPOCH=$(date -d "$START" +%s)
  CMD=$(ps -o args= -p "$PID")
  echo "holder pid=$PID start=$START (epoch $START_EPOCH) cmd=$CMD"
  if [ "$START_EPOCH" -lt "$EXIT_EPOCH" ]; then
    echo "FAIL: holder pid $PID started BEFORE the driver exit ($START < $EXIT_T) - it is not the new holder"
    fail=1
  elif [ "$START_EPOCH" -eq "$EXIT_EPOCH" ]; then
    # ps lstart has 1s resolution: a holder born in the driver's death second is the new
    # holder; a pre-window stale holder starts strictly earlier and fails above.
    echo "note: holder pid $PID started in the driver's exit second ($START == $EXIT_T); ps lstart has 1s resolution"
  fi
  if [ -n "$WANT_PID" ] && [ "$PID" != "$WANT_PID" ]; then
    echo "FAIL: expected holder pid $WANT_PID, found $PID"
    fail=1
  fi
done

[ "$fail" = 0 ] && echo "PASS: $LOCK is held by a live holder started after the driver exit"
exit $fail
