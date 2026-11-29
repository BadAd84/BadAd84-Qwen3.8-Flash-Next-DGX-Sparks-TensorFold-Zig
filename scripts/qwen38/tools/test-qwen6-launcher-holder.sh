#!/usr/bin/env bash
# test-qwen6-launcher-holder.sh - host regression test for OTS-392 (launcher holder block): a window
# driver that runs qwen6-start.sh with LOCK_HOLDER=1 while it holds gpu.lock on fd 3 must not hand
# fd 3 to the launcher's holder. Otherwise the lock outlives the driver and the holder's own flock
# waits on it (a self-wait). No GPU, no real docker, no systemd: docker and the recipe's start.sh are
# stubs, and HOME is a scratch directory.
#
# usage: test-qwen6-launcher-holder.sh [LAUNCHER]   (default: scripts/qwen38/zig/qwen6-start.sh)
# Exit 0 when a live holder holds the scratch lock after the driver exits and is not its own waiter.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
LAUNCHER=$(readlink -f "${1:-$HERE/../zig/qwen6-start.sh}")

SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/qwen6-launcher-test.XXXXXX") || exit 1
export HOME=$SCRATCH/home
LOCK=$HOME/work/gpu.lock
PATH=$SCRATCH/bin:$PATH

kill_scratch_holders() {
  local pid c
  for pid in $(awk -v ino=":$(stat -c %i "$LOCK" 2>/dev/null) " \
      '/FLOCK/ && index($0, ino) { print ($2 == "->") ? $6 : $5 }' /proc/locks 2>/dev/null); do
    [ -n "$pid" ] && [ "$pid" -gt 1 ] 2>/dev/null || continue
    grep -qsF "$LOCK" "/proc/$pid/cmdline" || continue
    for c in $(pgrep -P "$pid" 2>/dev/null); do kill "$c" 2>/dev/null; done
    kill "$pid" 2>/dev/null
  done
}
cleanup() { kill_scratch_holders; rm -rf "$SCRATCH"; }
trap cleanup EXIT

mkdir -p "$HOME/work" "$HOME/qwen-zig" "$SCRATCH/bin"
# docker: the image exists, and the serve container is never running (the holder waits out its loop)
cat > "$SCRATCH/bin/docker" <<'EOF'
#!/bin/sh
case "$1 $2" in
  "inspect "*) echo false ;;
esac
exit 0
EOF
chmod +x "$SCRATCH/bin/docker"
# the recipe's start.sh: the launcher execs it; it records its fds (OTS-395) and returns at once
cat > "$HOME/qwen-zig/start.sh" <<EOF
#!/usr/bin/env bash
ls /proc/\$\$/fd > "$SCRATCH/start-fds.txt"
exit 0
EOF
chmod +x "$HOME/qwen-zig/start.sh"

# the driver: takes gpu.lock on fd 3, runs the launcher with its holder on, exits
cat > "$SCRATCH/driver.sh" <<EOF
#!/usr/bin/env bash
trap 'date -Is > "$SCRATCH/exit.t"' EXIT
exec 3>"$LOCK"
flock -n 3 || { echo "driver: could not take the scratch lock" >&2; exit 9; }
LOCK_HOLDER=1 HOME="$HOME" PATH="$PATH" bash "$LAUNCHER" > "$SCRATCH/launcher.out" 2>&1
exit 0
EOF

bash "$SCRATCH/driver.sh" > "$SCRATCH/driver.out" 2>&1
DRIVER_RC=$?
echo "== launcher output"; cat "$SCRATCH/launcher.out" 2>/dev/null
echo "== driver output"; cat "$SCRATCH/driver.out"
[ "$DRIVER_RC" = 0 ] || { echo "FAIL: driver exited $DRIVER_RC"; exit 1; }

sleep 4
INODE=$(stat -c %i "$LOCK")
echo "== /proc/locks on the scratch lock after the driver exit ($(date -Is))"
grep -w FLOCK /proc/locks | grep ":$INODE " || true
HOLDER=$(awk -v ino=":$INODE " '/FLOCK/ && index($0, ino) && $2 != "->" { print $5 }' /proc/locks)
WAITERS=$(awk -v ino=":$INODE " '/FLOCK/ && index($0, ino) && $2 == "->" { print $6 }' /proc/locks)

fail=0
if [ -z "$HOLDER" ]; then
  echo "FAIL: no holder on the scratch lock (the launcher's holder did not arm, or it is blocked)"; fail=1
elif ! kill -0 "$HOLDER" 2>/dev/null; then
  echo "FAIL: holder pid $HOLDER is not alive (ghost lock: the pid that took it is gone and an inherited fd still holds it)"; fail=1
else
  echo "holder pid=$HOLDER alive: $(ps -o args= -p "$HOLDER" | cut -c1-120)"
fi
for W in $WAITERS; do
  echo "waiter (blocked): pid=$W $(ps -o args= -p "$W" 2>/dev/null | cut -c1-100)"
  if [ "$W" = "$HOLDER" ]; then echo "FAIL: holder pid $HOLDER is blocked as a waiter on its own lock (self-wait)"; fail=1; fi
done

# OTS-395: start.sh must see no fd above 2 (255 is bash's script fd, not inherited from the driver)
echo "== fds open in start.sh ($(tr '\n' ' ' < "$SCRATCH/start-fds.txt" 2>/dev/null))"
if [ ! -s "$SCRATCH/start-fds.txt" ]; then
  echo "FAIL: start.sh did not run (no fd listing)"; fail=1
else
  INHERITED=$(grep -vxE '[012]|255' "$SCRATCH/start-fds.txt")
  if [ -n "$INHERITED" ]; then
    echo "FAIL: start.sh inherited fd(s) from the driver: $(echo $INHERITED)"; fail=1
  else
    echo "start.sh sees no fd above 2"
  fi
fi

if [ "$fail" = 0 ]; then echo "PASS: the launcher's holder holds the lock after the driver exit, and start.sh inherits no fd"; echo "TEST PASS"; fi
exit "$fail"
