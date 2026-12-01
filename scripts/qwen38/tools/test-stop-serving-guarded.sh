#!/usr/bin/env bash
# test-stop-serving-guarded.sh - CPU-only regression test for OTS-542. Scratch lock, stub
# `docker` on PATH; no real gpu.lock, container or GPU.
#   (a) not holding: refuses (exit 3), message names the holder pid, docker NOT called
#   (b) holding via an ancestor flock: stops, docker called with `stop <name>`
#   (c) only waiting (`->`): refuses, docker NOT called
#   (b2) `exec 9>L; flock 9` (fd pattern; the flock pid in /proc/locks is already dead): stops
#   (b3) `( flock -n 9 && guard ) 9>L`: stops;  (b4) `flock -o L cmd`: stops
#   (a2) caller has the lock file open on an fd WITHOUT holding it, another process holds: refuses
#   (d) --rm and --check modes behave; (e) a missing lock file refuses
# usage: test-stop-serving-guarded.sh [GUARD]     exit 0 all pass, 1 otherwise
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
GUARD=$(readlink -f "${1:-$HERE/stop-serving-guarded.sh}")
S=$(mktemp -d "${TMPDIR:-/tmp}/stop-guard-test.XXXXXX") || exit 1
LOCK=$S/gpu.lock.t CN=ots542-dummy-container
mkdir -p "$S/bin"; : > "$LOCK"
printf '#!/bin/sh\necho "$@" >> "%s/docker.calls"\n' "$S" > "$S/bin/docker"; chmod +x "$S/bin/docker"
PATH=$S/bin:$PATH
bg=
killscratch() { pkill -f "^sleep 60.542$" 2>/dev/null; true; }
cleanup() { killscratch; rm -rf "$S"; }
trap cleanup EXIT
fail=0
ok()  { echo "PASS: $*"; }
bad() { echo "FAIL: $*"; fail=1; }
calls() { cat "$S/docker.calls" 2>/dev/null; }
wait_for() { local i; for i in $(seq 1 50); do eval "$1" && return 0; sleep 0.1; done; return 1; }
ino=$(stat -c %i "$LOCK")
holding() { awk -v i=":$ino" '$2=="FLOCK" && index($6,i) {f=1} END{exit !f}' /proc/locks; }
waiting() { awk -v i=":$ino" '$2=="->" && index($7,i) {f=1} END{exit !f}' /proc/locks; }

# (a) nobody holds
out=$("$GUARD" "$LOCK" "$CN" 2>&1); rc=$?
[ $rc -eq 3 ] && [ -z "$(calls)" ] && ok "(a0) no holder: refused rc=3, docker not called" || bad "(a0) rc=$rc calls=[$(calls)] $out"

# (a) held by an unrelated process (not our ancestor)
setsid flock "$LOCK" sleep 60.542 >/dev/null 2>&1 &
wait_for holding || { bad "setup: unrelated holder never took the lock"; exit 1; }
hpid=$(awk -v i=":$ino" '$2=="FLOCK" && index($6,i) {print $5}' /proc/locks)
out=$("$GUARD" "$LOCK" "$CN" 2>&1); rc=$?
if [ $rc -eq 3 ] && [ -z "$(calls)" ] && grep -q "pid $hpid" <<<"$out" && grep -q "sleep" <<<"$out"; then
  ok "(a) held by another process: refused, names holder pid $hpid + cmdline, docker not called"
else bad "(a) rc=$rc calls=[$(calls)] out=[$out]"; fi

# (c) only waiting: our own child queues on the lock behind the unrelated holder ('->' line, pid in
# our tree). A waiter is not a holder, so the guard must still refuse.
flock "$LOCK" true & w=$!
wait_for waiting || bad "setup: waiter never queued"
out=$("$GUARD" "$LOCK" "$CN" 2>&1); rc=$?
[ $rc -eq 3 ] && [ -z "$(calls)" ] && ok "(c) our child is a '->' waiter, another process holds: refused, docker not called" || bad "(c) rc=$rc calls=[$(calls)] $out"
killscratch; wait $w 2>/dev/null
wait_for '! holding' || bad "setup: lock not released"

# (b) holding via an ancestor flock process
rm -f "$S/docker.calls"
flock "$LOCK" bash -c "bash -c 'exec \"$GUARD\" \"$LOCK\" \"$CN\"'" > "$S/b.out" 2>&1; rc=$?
[ $rc -eq 0 ] && [ "$(calls)" = "stop $CN" ] && ok "(b) ancestor flock holds: stopped via 'docker stop $CN'" || bad "(b) rc=$rc calls=[$(calls)] $(cat "$S/b.out")"

# (b2) fd pattern: exec 9>L; flock 9 -- /proc/locks names the dead flock binary, the lock lives on fd 9
rm -f "$S/docker.calls"
bash -c "exec 9>\"$LOCK\"; flock -n 9 || exit 9; \"$GUARD\" \"$LOCK\" \"$CN\"" > "$S/b2.out" 2>&1; rc=$?
[ $rc -eq 0 ] && [ "$(calls)" = "stop $CN" ] && ok "(b2) exec 9>L; flock 9: stopped" || bad "(b2) rc=$rc calls=[$(calls)] $(cat "$S/b2.out")"

# (b3) subshell fd pattern
rm -f "$S/docker.calls"
( flock -n 9 || exit 9; "$GUARD" "$LOCK" "$CN" ) 9>"$LOCK" > "$S/b3.out" 2>&1; rc=$?
[ $rc -eq 0 ] && [ "$(calls)" = "stop $CN" ] && ok "(b3) ( flock -n 9 && guard ) 9>L: stopped" || bad "(b3) rc=$rc calls=[$(calls)] $(cat "$S/b3.out")"

# (b4) the quality-window wrapper: flock -o L bash driver
rm -f "$S/docker.calls"
flock -o "$LOCK" bash -c "\"$GUARD\" \"$LOCK\" \"$CN\"" > "$S/b4.out" 2>&1; rc=$?
[ $rc -eq 0 ] && [ "$(calls)" = "stop $CN" ] && ok "(b4) flock -o L driver: stopped" || bad "(b4) rc=$rc calls=[$(calls)] $(cat "$S/b4.out")"

# (a2) caller has the lock file open on fd 9 but does NOT hold it; an unrelated process does
rm -f "$S/docker.calls"
setsid flock "$LOCK" sleep 60.542 >/dev/null 2>&1 &
wait_for holding || bad "setup: holder (a2)"
bash -c "exec 9>\"$LOCK\"; \"$GUARD\" \"$LOCK\" \"$CN\"" > "$S/a2.out" 2>&1; rc=$?
[ $rc -eq 3 ] && [ -z "$(calls)" ] && ok "(a2) lock file open on an fd but not held: refused, docker not called" || bad "(a2) rc=$rc calls=[$(calls)] $(cat "$S/a2.out")"
killscratch; wait_for '! holding' || bad "setup: lock not released (a2)"

# (d) --rm and --check under an ancestor flock
rm -f "$S/docker.calls"
flock "$LOCK" "$GUARD" --rm "$LOCK" "$CN" >/dev/null 2>&1
[ "$(calls)" = "rm -f $CN" ] && ok "(d1) --rm: docker rm -f" || bad "(d1) calls=[$(calls)]"
rm -f "$S/docker.calls"
flock "$LOCK" "$GUARD" --check "$LOCK" "$CN" >/dev/null 2>&1; rc=$?
[ $rc -eq 0 ] && [ -z "$(calls)" ] && ok "(d2) --check holding: rc=0, docker not called" || bad "(d2) rc=$rc calls=[$(calls)]"
"$GUARD" --check "$LOCK" "$CN" >/dev/null 2>&1; rc=$?
[ $rc -eq 3 ] && [ -z "$(calls)" ] && ok "(d3) --check not holding: rc=3" || bad "(d3) rc=$rc"

# (e) missing lock file
"$GUARD" "$S/nope.lock" "$CN" >/dev/null 2>&1; rc=$?
[ $rc -eq 3 ] && [ -z "$(calls)" ] && ok "(e) missing lock file: refused" || bad "(e) rc=$rc"

[ $fail -eq 0 ] && echo "ALL PASS" || echo "FAILED"
exit $fail
