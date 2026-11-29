#!/usr/bin/env bash
# test-arm-gpu-lock-holder.sh - host regression test for OTS-392: a restore holder armed through
# the setsid fallback must not inherit the window driver's gpu.lock fd, and its pidfile must name
# the process that holds the lock. Runs anywhere with Linux /proc, flock and bash; no GPU, no
# docker, no systemd, no production lock.
#
# Case A (driver fd): a driver takes flock on fd 3 of a SCRATCH lock, arms the holder with
#   --after-pid $$, writes its exit time in an EXIT trap and exits. The holder must become the
#   live holder after the driver is gone. Before the fix the waiter and the holder inherit fd 3:
#   a ghost holder (dead pid) plus a self-waiter.
# Case B (pidfile): the holder is armed with --after-pid 0 (hold now). The pidfile must name the
#   pid /proc/locks reports as the holder, not the arm's own waiter pid (OTS-392 review).
#
# usage: test-arm-gpu-lock-holder.sh [HELPER] [CHECK]
#   HELPER  arm-gpu-lock-holder.sh to test   (default: next to this script)
#   CHECK   check-gpu-lock-holder.sh          (default: next to this script)
# Exit 0 when both cases pass, 1 otherwise. The helper runs with a scratch HOME and a stub
# systemctl that reports "offline", so the systemd path is skipped and the setsid fallback is tested.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
HELPER=$(readlink -f "${1:-$HERE/arm-gpu-lock-holder.sh}")
CHECK=$(readlink -f "${2:-$HERE/check-gpu-lock-holder.sh}")

SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/gpu-lock-holder-test.XXXXXX") || exit 1
LOCK_A=$SCRATCH/gpu.lock.t
LOCK_B=$SCRATCH/gpu.lock.now
CONTAINER=ots392-test-no-such-container
export HOME=$SCRATCH/home
PATH=$SCRATCH/bin:$PATH

# kill only holder/waiter processes that name one of this test's scratch locks, and their children
kill_scratch_holders() {
  local lock pid c
  for lock in "$LOCK_A" "$LOCK_B"; do
    for pid in $(awk -v ino=":$(stat -c %i "$lock" 2>/dev/null) " \
        '/FLOCK/ && index($0, ino) { print ($2 == "->") ? $6 : $5 }' /proc/locks 2>/dev/null) \
        "$(cat "$HOME/work/gpu-lock-holder-$(basename "$lock").pid" 2>/dev/null)"; do
      [ -n "$pid" ] && [ "$pid" -gt 1 ] 2>/dev/null || continue
      grep -qsF "$lock" "/proc/$pid/cmdline" || continue
      for c in $(pgrep -P "$pid" 2>/dev/null); do kill "$c" 2>/dev/null; done
      kill "$pid" 2>/dev/null
    done
  done
}
cleanup() { kill_scratch_holders; rm -rf "$SCRATCH"; }
trap cleanup EXIT

mkdir -p "$HOME/work" "$SCRATCH/bin"
printf '#!/bin/sh\necho offline\nexit 1\n' > "$SCRATCH/bin/systemctl"
chmod +x "$SCRATCH/bin/systemctl"

fail=0

# ---- case A: the driver holds fd 3, arms the holder, exits
cat > "$SCRATCH/driver.sh" <<EOF
#!/usr/bin/env bash
trap 'date -Is > "$SCRATCH/exit.t"' EXIT
exec 3>"$LOCK_A"
flock -n 3 || { echo "driver: could not take the scratch lock" >&2; exit 9; }
"$HELPER" --after-pid \$\$ "$LOCK_A" "$CONTAINER"
exit 0
EOF
echo "== case A: driver holds fd 3, holder armed through the fallback"
bash "$SCRATCH/driver.sh" > "$SCRATCH/driver.out" 2>&1
DRIVER_RC=$?
cat "$SCRATCH/driver.out"
if [ "$DRIVER_RC" != 0 ]; then
  echo "FAIL: driver exited $DRIVER_RC"; fail=1
else
  sleep 4   # a deferred holder notices the driver's death within a second; leave margin
  EXIT_T=$(cat "$SCRATCH/exit.t")
  echo "== /proc/locks entries on the scratch lock after the driver exit ($(date -Is))"
  grep -w FLOCK /proc/locks | grep ":$(stat -c %i "$LOCK_A") " || true
  echo "== check (driver exit $EXIT_T)"
  HOLDER=$(cat "$HOME/work/gpu-lock-holder-gpu.lock.t.pid" 2>/dev/null || true)
  "$CHECK" "$LOCK_A" "$EXIT_T" ${HOLDER:+"$HOLDER"} || fail=1
fi
echo

# ---- case B: hold now (--after-pid 0); the pidfile must name the lock's holder
echo "== case B: --after-pid 0, pidfile must name the lock's holder"
"$HELPER" --after-pid 0 "$LOCK_B" "$CONTAINER" > "$SCRATCH/now.out" 2>&1
cat "$SCRATCH/now.out"
sleep 3
HOLDER_PID=$(awk -v ino=":$(stat -c %i "$LOCK_B") " '/FLOCK/ && index($0, ino) && $2 != "->" { print $5 }' /proc/locks)
RECORDED=$(cat "$HOME/work/gpu-lock-holder-gpu.lock.now.pid" 2>/dev/null || true)
echo "holder on /proc/locks: ${HOLDER_PID:-none}   pidfile: ${RECORDED:-none}"
if [ -n "$HOLDER_PID" ] && [ "$HOLDER_PID" = "$RECORDED" ]; then
  echo "PASS: the pidfile names the lock's holder"
else
  echo "FAIL: the pidfile does not name the lock's holder"; fail=1
fi
echo

if [ "$fail" = 0 ]; then echo "TEST PASS: both cases"; else echo "TEST FAIL"; fi
exit "$fail"
