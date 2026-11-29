# Restore holder RUNBOOK: gpu.lock must outlive the window driver (OTS-374)

A window driver that restores production on spark6 must arm its `gpu.lock` holder **detached
from its own process tree**. Twice now (OTS-295, and OTS-57 on 2026-11-29, driver `3810140`)
the driver armed the holder inside its own tree or transient unit; when the driver died the
holder died with it, and the box was left without a `gpu.lock` holder while the production
container ran. OTS-57 stayed served only because an older holder (pid 216156) happened to
survive. The next window (OTS-79) cannot count on that.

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

The helper prefers `systemd-run --user ... -p KillMode=process` with the wait in
ExecStartPre and the hold in ExecStart (the unit is outside the driver's tree, its unit and
its ssh session, and spark6 runs Linger=yes), falling back to `setsid nohup` with fds closed.
The mechanism chosen is printed and logged in `~/work/gpu-lock-holder-<lock>.log`, never
silently. Between the driver's death and the holder's acquisition there is a short gap in
which an earlier `flock` waiter wins the lock in FIFO order, which is correct.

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
grep -w FLOCK /proc/locks                 # (2) holder pid is field 5 (field 6 on '->' lines)
ps -o pid,lstart,cmd -p <holder pid>      # (3) holder alive, and its start time is LATER than $EXIT
echo $(( $(date -d "$EXIT" +%s) - $(date -d '<holder lstart>' +%s) ))   # (4) must be negative
```

Pass means: the `FLOCK` entry's `dev:inode` matches the `stat` inode of `$LOCK` (not a copy
of the file under another name - that is the ghost-lock case), the holder pid is alive, and
its `lstart` is strictly after the driver's exit. Any other result means the restore holder
died with the driver and the next `flock` waiter, not the production serve, owns the lock.

Automated form (exit 0 pass, 1 fail, one line per failure):

```bash
scripts/qwen38/tools/check-gpu-lock-holder.sh "$LOCK" "$EXIT" [expected holder pid]
```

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
