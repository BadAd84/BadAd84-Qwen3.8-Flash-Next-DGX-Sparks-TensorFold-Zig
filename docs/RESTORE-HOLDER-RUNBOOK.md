# Restore holder RUNBOOK: gpu.lock must outlive the window driver (OTS-374)

A window driver that restores production on spark6 must arm its `gpu.lock` holder **detached
from its own process tree**. Twice now (OTS-295, and OTS-57 on 2026-11-29, driver `3810140`)
the driver armed the holder inside its own tree or transient unit; when the driver died the
holder died with it, and the box was left without a `gpu.lock` holder while the production
container ran. OTS-57 stayed served only because an older holder (pid 216156) happened to
survive. The next window (OTS-79) cannot count on that.

## Rule: Dispatcher off Qwen before any spark6 window (OTS-652)

**Start every spark6 window only through `scripts/qwen38/tools/launch-spark6-window.sh <driver.sh> [args]`, run on
forge.** It first runs `require-dispatcher-off-qwen.sh`, which calls `multica agent get 775d25a9-... --output json`
and exits 3 unless the Dispatcher's model is `ds4.1-local` (a failed CLI call or a missing model also refuses). On
refusal the launcher exits before any `ssh`/`scp`, so the lock is not taken and production is not stopped. Only on
a pass does it copy the driver to a fresh `~/work/<stem>.launch-<utc>-<pid>.sh` on spark6 (never over a running driver) and start it detached (log `<that file>.nohup`).
The guard needs the multica CLI, which spark6 does not have: never call it inside a driver. There is no env
override. Deploy both scripts to forge `~/work/tools/`. Test (CPU only, stub CLI/ssh/scp):
`scripts/qwen38/tools/test-require-dispatcher-off-qwen.sh`. Already-running windows are not affected.

## Rule: lock first, stop second (OTS-542)

**Take `flock` on `gpu.lock` first; if it is held, wait; stop production only through the guard.**
On 2026-12-01 ~04:05Z an OTS-79 follow-up driver stopped spark6's production container while
OTS-537's window held the lock. Never call a bare `docker stop` / `docker rm` on the serving
container (`qwen38-flash-next-tf`) from a window driver. Use:

```
~/work/tools/stop-serving-guarded.sh [--rm] "$HOME/work/gpu.lock" qwen38-flash-next-tf
~/work/tools/stop-serving-guarded.sh --check "$HOME/work/gpu.lock" qwen38-flash-next-tf && ./stop.sh   # recipe stop scripts
```

It acts only if a process in the caller's tree (itself or an ancestor) holds a FLOCK on the lock file,
read from `/proc/PID/fdinfo/FD` (the kernel lists held locks there, never waiters). That accepts
`flock gpu.lock cmd`, `flock -o gpu.lock cmd`, `exec 9>gpu.lock; flock 9` and `( flock -n 9 ... ) 9>gpu.lock`.
Otherwise it exits 3, names the current holder's pid and cmdline, and touches nothing. Deploy it next to the arm helper (`~/work/tools/`) at a lock-free moment. Test (CPU only,
scratch lock, stub docker): `scripts/qwen38/tools/test-stop-serving-guarded.sh`. The restore holder
only keeps the lock; it does not make a stop safe, the guard does. Historical receipt drivers under
`docs/receipts/` are records and keep their original bare stops; new drivers must use the guard.

## The mechanism

Window drivers call the repo helper (copy it to the box once, e.g.
`~/work/tools/arm-gpu-lock-holder.sh`):

```
scripts/qwen38/tools/arm-gpu-lock-holder.sh [--after-pid DRIVER_PID] [LOCK] [CONTAINER]
```

The holder is DEFERRED: the driver arms it while it is still alive, but the holder takes the
lock only once the driver's pid is gone. That is what the check below demands - the flock
process is born after the driver's exit, so its start time is later than the exit. Pass the
driver's own pid explicitly (`--after-pid $$` in the driver); the helper defaults to its
caller. `--after-pid 0` (or an already-dead pid) holds NOW, for a manual restore after a
driver is already gone.

The helper prefers a `systemd-run --user --collect -p KillMode=mixed` unit whose one wrapper
waits for the driver's pid to die and then spawns the hold as a fresh child (systemd-run takes
no `ExecStartPre` via `-p`). The unit is outside the driver's tree, its unit and its ssh
session, and spark6 runs Linger=yes. The fallback is `setsid nohup` with fds on the log, which
does not survive a `KillMode=control-group` stop of the driver's own unit.
The mechanism chosen is printed and logged in `~/work/gpu-lock-holder-<lock>.log`, never
silently. Between the driver's death and the holder's acquisition there is a short gap in
which an earlier `flock` waiter wins the lock in FIFO order, which is correct.

**No inherited lock fds (OTS-392).** The helper closes every fd above 2 it inherits, before it
does anything else, so neither the waiter nor the holder carries the driver's `gpu.lock` fd.
Before this, a driver that held the lock on fd 3 left a ghost: the holder inherited fd 3 from
the dead driver, kept the lock alive, and then waited on the same lock through its own `flock`
(a self-wait). The fallback's holder is a `( )` subshell child, not the waiter's last command,
because bash exec-optimizes a trailing `bash -c` into the waiter's own pid, which is born at arm
time and fails the start-time check. The holder writes its own pid to
`~/work/gpu-lock-holder-<lock>.pid`, so that pidfile names the process that holds the lock.

Call it from the driver BEFORE the restore starts (an EXIT trap is fine, but the arm must
happen while the driver is still alive - a `SIGKILL`ed driver runs no trap, so the arm has to
precede the risky phase, not follow it).

The repo's own quality window driver calls it in its restore: `scripts/quality/quality_run_window.sh`.

## The check (run after the driver has exited)

Exact commands, on the box, with `$LOCK` the lock the window used and `$EXIT` the driver's
exit time (for a killed driver, the time the kill was issued):

```bash
LOCK=$HOME/work/gpu.lock
EXIT='2026-11-29T16:40:00+00:00'          # the driver's exit, `date -Is` at the kill

stat -c "lock inode=%i" "$LOCK"           # (1) remember the lock's inode
grep -w FLOCK /proc/locks                 # (2) holder pid is field 5; '->' lines are WAITERS (pid field 6)
ps -o pid,lstart,cmd -p <holder pid>      # (3) holder alive, and its start time is LATER than $EXIT
echo $(( $(date -d "$EXIT" +%s) - $(date -d '<holder lstart>' +%s) ))   # (4) must be negative
```

Only a line without `->` is the holder. A `->` line is a process blocked waiting for the
lock, never the holder, however old it is. If the holder pid on the plain line is not alive,
the lock is a ghost: the process that took it is gone, but a child that inherited the fd
still holds it, and every waiter queues behind it. If the expected holder (the pid passed in,
or the pid in `~/work/gpu-lock-holder-<lock>.pid`) appears as a `->` waiter, it is a self-wait
and the check FAILs.

Pass means: the `FLOCK` entry's `dev:inode` matches the `stat` inode of `$LOCK` (not a copy
of the file under another name - that is the ghost-lock case), the holder pid is alive, its
`lstart` is not before the driver's exit, and the expected holder is not blocked as a waiter.
Any other result means the restore holder died with the driver and the next `flock` waiter,
not the production serve, owns the lock.

Automated form (exit 0 pass, 1 fail, one line per failure):

```bash
scripts/qwen38/tools/check-gpu-lock-holder.sh "$LOCK" "$EXIT" [expected holder pid]
```

**The restore receipt carries the PASS line.** Every window restore records the output of this
check, which must contain `PASS: <lock> is held by a live holder started after the driver exit`.
Every window driver arms its holder through the helper (`--after-pid $$`). The one other holder
is the serve launcher's own (`LOCK_HOLDER=1` in `scripts/qwen38/zig/qwen6-start.sh`), which is not
deferred: it queues on the lock and takes it when the driver's fd is gone. It closes inherited fds
the same way the helper does. A driver that holds the lock must not hand its fd to either holder.

## Host regression tests (no GPU, no docker, no systemd)

- `scripts/qwen38/tools/test-arm-gpu-lock-holder.sh [HELPER] [CHECK]`: case A reproduces the
  ghost-lock case on a scratch lock under `$TMPDIR` (a driver holds fd 3, arms the holder, exits; the
  holder must take the lock; the check must PASS). Case B: with `--after-pid 0` the pidfile must name
  the lock's holder. The helper runs with a scratch `HOME` and a stub `systemctl` that forces the
  setsid fallback.
- `scripts/qwen38/tools/test-qwen6-launcher-holder.sh [LAUNCHER]`: the same driver runs the serve
  launcher with `LOCK_HOLDER=1`; docker and `start.sh` are stubs. It passes only when the launcher's
  holder holds the lock after the driver exits and is not its own waiter.

Run them on any Linux host (forge, paperclip) before a helper, check or launcher change ships:

```bash
scripts/qwen38/tools/test-arm-gpu-lock-holder.sh
scripts/qwen38/tools/test-qwen6-launcher-holder.sh
scripts/qwen38/tools/test-stop-serving-guarded.sh     # the guarded stop (OTS-542)
scripts/qwen38/tools/test-require-dispatcher-off-qwen.sh  # Dispatcher-off-Qwen guard (OTS-652)
```

Run each against the previous file to see the failure: the ghost holder and the self-waiter are
printed, and the test exits 1. The launcher test needs a box with no other `qwen6-gpu-lock-holder`
running: the launcher's `pgrep` guard skips the arm when one exists, and the test then FAILs with no holder.

## The dry-run proof (no GPU window, no production touch)

On the box, against a scratch lock, never `~/work/gpu.lock`:

```bash
cp arm-gpu-lock-holder.sh ~/work/tools/          # the helper, once
touch ~/work/gpu.lock.drytest
cat > /tmp/dry-driver.sh <<'EOF'
#!/usr/bin/env bash
sleep 300 &                                       # a child in the driver's tree
~/work/tools/arm-gpu-lock-holder.sh --after-pid $$ "$HOME/work/gpu.lock.drytest" ots374-drytest-nonexistent
sleep 300                                         # the "window"
EOF
chmod +x /tmp/dry-driver.sh
setsid /tmp/dry-driver.sh & echo "driver pgid $!"   # own session/pgid, like a real driver
# ... driver arms the holder, then:
DRIVER_PGID=<from the echo>
DRIVER_EXIT=$(date -Is); kill -- -$DRIVER_PGID   # kill the driver's WHOLE tree
sleep 2
scripts/qwen38/tools/check-gpu-lock-holder.sh "$HOME/work/gpu.lock.drytest" "$DRIVER_EXIT"
# cleanup:
rm -f ~/work/gpu.lock.drytest ~/work/gpu-lock-holder-gpu.lock.drytest.{pid,log}
systemctl --user stop gpu-lock-holder-gpu.lock.drytest.service 2>/dev/null || true
```

Expected transcript: the helper logs `armed via systemd-run --user`, the kill takes the
driver and its `sleep 300` child, and the check PASSes with the holder pid's `lstart` after
`$DRIVER_EXIT`.
