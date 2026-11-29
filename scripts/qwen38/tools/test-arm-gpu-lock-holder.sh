#!/usr/bin/env bash
# test-arm-gpu-lock-holder.sh - host regression test for OTS-392: a restore holder armed through
# the setsid fallback must not inherit the window driver's gpu.lock fd. Runs anywhere with
# Linux /proc, flock and bash; no GPU, no docker, no systemd, no production lock.
#
# The reproduction:
#   1. a driver takes flock on fd 3 of a SCRATCH lock, arms the holder with --after-pid $$,
#      writes its exit time in an EXIT trap and exits;
#   2. the holder must become the live holder of the lock after the driver is gone.
# Before the fix the waiter and the holder inherit fd 3, so the lock outlives the driver as a
# ghost: /proc/locks shows a dead holder pid, and the holder waits on the lock it should own.
#
# usage: test-arm-gpu-lock-holder.sh [HELPER] [CHECK]
#   HELPER  arm-gpu-lock-holder.sh to test   (default: next to this script)
#   CHECK   check-gpu-lock-holder.sh          (default: next to this script)
# Exit 0 when the holder is live and held after the driver exit (the check PASSes), 1 otherwise.
# The helper runs with a scratch HOME and a stub systemctl that reports "offline", so the
# systemd path is skipped and the setsid fallback is the one under test.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
HELPER=$(readlink -f "${1:-$HERE/arm-gpu-lock-holder.sh}")
CHECK=$(readlink -f "${2:-$HERE/check-gpu-lock-holder.sh}")

SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/gpu-lock-holder-test.XXXXXX") || exit 1
LOCK=$SCRATCH/gpu.lock.t
PIDFILE=$SCRATCH/home/work/gpu-lock-holder-gpu.lock.t.pid
CONTAINER=ots392-test-no-such-container

cleanup() {
  # kill only processes that name the scratch lock on their command line, and their children
  local pid c
  for pid in $(awk -v ino=":$(stat -c %i "$LOCK" 2>/dev/null) " \
      '/FLOCK/ && index($0, ino) { print ($2 == "->") ? $6 : $5 }' /proc/locks 2>/dev/null) \
      "$(cat "$PIDFILE" 2>/dev/null)"; do
    [ -n "$pid" ] && [ "$pid" -gt 1 ] 2>/dev/null || continue
    grep -qsF "$LOCK" "/proc/$pid/cmdline" || continue
    for c in $(pgrep -P "$pid" 2>/dev/null); do kill "$c" 2>/dev/null; done
    kill "$pid" 2>/dev/null
  done
  rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$SCRATCH/home/work" "$SCRATCH/bin"
printf '#!/bin/sh\necho offline\nexit 1\n' > "$SCRATCH/bin/systemctl"
chmod +x "$SCRATCH/bin/systemctl"

# the driver: holds the lock on fd 3 itself, arms the holder, then exits
cat > "$SCRATCH/driver.sh" <<EOF
#!/usr/bin/env bash
trap 'date -Is > "$SCRATCH/exit.t"' EXIT
exec 3>"$LOCK"
flock -n 3 || { echo "driver: could not take the scratch lock" >&2; exit 9; }
"$HELPER" --after-pid \$\$ "$LOCK" "$CONTAINER"
exit 0
EOF

export HOME=$SCRATCH/home
PATH=$SCRATCH/bin:$PATH
bash "$SCRATCH/driver.sh" > "$SCRATCH/driver.out" 2>&1
DRIVER_RC=$?
echo "== helper transcript"
cat "$SCRATCH/driver.out"
[ "$DRIVER_RC" = 0 ] || { echo "FAIL: driver exited $DRIVER_RC"; exit 1; }

# give a deferred holder time to notice the driver's death (it polls once a second)
sleep 4
EXIT_T=$(cat "$SCRATCH/exit.t")
echo "== /proc/locks entries on the scratch lock after the driver exit ($(date -Is))"
grep -w FLOCK /proc/locks | grep ":$(stat -c %i "$LOCK") " || true
echo "== check (driver exit $EXIT_T)"
HOLDER=$(cat "$PIDFILE" 2>/dev/null || true)
"$CHECK" "$LOCK" "$EXIT_T" ${HOLDER:+"$HOLDER"}
RC=$?
if [ "$RC" = 0 ]; then
  echo "TEST PASS: the holder took the lock after the driver died"
else
  echo "TEST FAIL: the lock is not held by a live holder started after the driver exit"
fi
exit "$RC"
