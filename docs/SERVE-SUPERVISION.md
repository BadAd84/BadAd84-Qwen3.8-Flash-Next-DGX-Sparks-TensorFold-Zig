# GLM and Qwen serve supervision: auto-restart, persistent logs, memory alerts (OTS-733)

The OTS-725 pattern for the DeepSeek pair (DeepSeek-V4.1 repo, `scripts/serve/pair-*.sh`,
`docs/notes/serve-supervision-2026-12.md`), ported to the other two production serves. Both containers run with docker
`RestartPolicy=no`, so a crash left the pool down until someone noticed, and the container's log went with it when it
was re-created.

| Serve | Ranks | Recipe | Config | Scripts live in |
|---|---|---|---|---|
| `glm5.3-local` | spark1 (rank 0), spark2, spark3; container `glm53-flash-tf` | `~/mia110` via `~/glm-v110-start.sh` / `~/glm-v110-stop.sh` | `glm53.conf` | GLM repo `scripts/serve/` |
| `qwen3.8-local` | spark6; container `qwen38-flash-next-tf` | stock upstream via `~/upstream-serve/start.sh` / `... start.sh stop` (OTS-1111; the repo's `scripts/qwen38/upstream-serve/`); until the cutover installs it, production is `~/qwen-zig-prod` via `~/qwen6-start-prod.sh` | `qwen38.conf` | Qwen repo `scripts/qwen38/serve/` |

The four scripts are the same bytes in both repos; only the config differs. Change them in both, or not at all.

## What runs

| Unit (user systemd) | Where | What it does |
|---|---|---|
| `<name>-supervise.service` → `serve-supervise.sh` | head (spark1, spark6) | every 20 s reads every rank's container state and image, other containers, locks, scripts and `ARMED`; on DOWN for 2 ticks snapshots evidence to `~/<name>-logs/incident-<UTC>/` and runs the config's `RESTART_CMD`. Backoff 0/120/600 s, at most 3 restarts an hour, then one GAVE-UP alert |
| `<name>-evidence.service` → `serve-evidence.sh` | every rank host | the rank's log without probe lines to `~/<name>-logs/rank<N>-<day>.log`; one row a minute to `mem-<day>.tsv` (MemAvailable min/max, state, and on rank 0 `/metrics` running, waiting, generated tokens in flight, fullest KV pool, plus GLM's pool tokens free); an ALERT with the top RSS processes when MemAvailable < 4 GiB. Keeps 30 days |
| cron `serve-holdsync.sh` | forge, every minute | keeps `~/<name>-logs/AGENT-ARCHIVED` on the head while the pool's Multica agent is archived (`Engineer (GLM)`, `Junior Engineer`) |

**Restart, GLM:** `./glm-v110-stop.sh` (the recipe's `stop.sh`: all three ranks, each rank's log saved gzipped to
`~/.cache/tensorfold-glm53/logs` on its host), then `./glm-v110-start.sh` (`start-tp3.sh`: ranks 2 and 1, then rank 0;
returns when `/health` answers). Any rank exited, or some running and some gone, restarts all three.
**Restart, Qwen:** `flock -o -n -E 75 ~/work/gpu.lock` around the launcher's stop then
`LOCK_HOLDER=0 ~/upstream-serve/start.sh` (OTS-1111; until the cutover installs it:
`~/qwen-zig-prod/stop.sh` then `LOCK_HOLDER=0 ~/qwen6-start-prod.sh`). The
lock is held from before the stop until the serve answers, so a window can't start under it, and the deferred holder
takes the lock over afterwards. If a window already holds the lock, it exits 75 and nothing is stopped. The stop keeps
no log, so the incident dir also gets the last 20,000 lines, gzipped.

## When it holds off (does nothing)

A supervisor that restarts the serve in the middle of a GPU window is worse than none. It holds off, and writes why to
`~/<name>-logs/supervise.status` (shown by `spark-health`), while any of these hold:

- `~/<name>-logs/SUPERVISE-OFF` exists. **Before planned work on the serve, `touch` it; `rm` it after.**
- `~/<name>-logs/AGENT-ARCHIVED` exists (the pool's agent is archived: every window does that first).
- `~/poolreceipts/ARMED` exists on any rank host.
- `~/work/gpu.lock` (and on GLM `~/work/host.lock`) is held on any rank host by anything but production's own
  `qwen6-gpu-lock-holder`. Read from `/proc/locks`: the supervisor never takes a lock just to test it.
- A container other than the serve runs on any rank host (a window, bench or DeepSeek TP=2 leg's container), or a
  parked serve (`<container>.<anything>`) exists.
- The serve's container runs an image other than production's (read live from `~/v110.env` / `qwen6-start-prod.sh`).
- A window driver or production start/stop script is running: `*.launch-<utc>-<pid>.sh`, `~/work/<OTS-key>/...`,
  `window*.sh`, the bench harnesses, `glm-v110-*.sh`, `prod-stop.sh`, `qwen6-start*.sh`, or the recipe's
  `start.sh`/`stop.sh` in its own directory.
- A rank host booted less than 10 minutes ago.
- Every rank's container is gone (a deliberate `stop.sh` or `prod-stop.sh`).

A serve that runs but doesn't answer `/health` for 10 minutes raises one alert and is not restarted, because a long
prompt saturating it looks the same.

**If the pool's agent stays archived after a window** (a usage freeze, a forgotten restore), the supervisor stays held.
That is the safe side, and `spark-health` prints `glm5.3-local supervisor(spark1) ... paused: pool agent archived`.

## Alerts

Alerts go to `~/<name>-logs/ALERTS.log` on each host and the journal (`<name>-supervise`, `<name>-evidence` tags).
`spark-health` on forge prints the last 24 hours of them under each model, plus the supervisor's status when it is
not plainly watching. Neither spark1-3 nor spark6 runs a memguard (GLM's old `glm-watchdog` unit is retired), so the
floor is the kernel's OOM killer. MemAvailable while serving is about 19-21 GiB on spark1-3 and 10-14 GiB on spark6,
so the alert line sits at 4 GiB for both.

## Operate

From forge, in the directory holding the scripts (`~/.local/lib/serve-supervision/` is the deployed copy):

```
./serve-sidecars.sh glm53.conf status       # units, the supervisor's last status, the last alerts
./serve-sidecars.sh qwen38.conf stop        # stop the units (they stay enabled: back at the next boot)
./serve-sidecars.sh glm53.conf deploy       # copy scripts + config, (re)write and restart the units
./test-serve-supervision.sh                 # mock test on forge: every hold-off, restart, backoff, evidence
```

**Reboots:** spark1 to spark6 all run a user systemd manager with `Linger=yes`, so these units start at boot without
a login and need no sudo. spark4's manager stopped answering `systemctl --user` on 2026-12-04 and was restored without root;
the DeepSeek pair's sidecars now run there as user units too (OTS-737). The cause was `systemd-analyze --user verify`:
on systemd 255 it rebinds `$XDG_RUNTIME_DIR/systemd/private` and leaves a dead socket. Only ever verify a unit with a
scratch dir: `XDG_RUNTIME_DIR=$(mktemp -d) systemd-analyze --user verify <unit>`.

## Receipts

- Mock test on forge (`test-serve-supervision.sh`): 50 passed, 0 failed with both configs beside it; each repo's copy
  with only its own config: GLM 38/0 (the Qwen restart case skips), Qwen 40/0. Hold-off cases put
  the serve's container `exited` and expect zero restarts: `ARMED`, `gpu.lock` held by a window, pool agent archived, a
  bench container, a dev image under the serve's name, a launcher copy, the recipe's `start.sh` in its directory, every
  container gone, `SUPERVISE-OFF`, a parked serve, a fresh boot, `ARMED` on a worker, a TP=2 leg's container on a
  worker, and the issue's case (window armed with `ARMED` + `gpu.lock`, serve stopped, 12 ticks: no restart). The
  positive controls expect exactly one restart: no hold-off; `gpu.lock` held only by production's own holder; rank 2
  exited on a worker; a worker's container gone. Also: 3 failed restarts with 0/2/4 s gaps then exactly one GAVE-UP;
  a hung serve alerts and isn't restarted; the restart's `flock -n` finding the lock taken exits 75 and isn't counted;
  `qwen38.conf`'s real `RESTART_CMD` runs stop then start with `gpu.lock` held through the start and `LOCK_HOLDER=0`;
  the evidence logger drops all 9 probe lines and keeps the 4 real ones, writes 11-column rows, raises one rate-limited
  memory alert, and re-attaching from `.since` adds no duplicate line (a real bug the first run caught).
- Deployed 2026-12-04 16:03-16:04Z. Qwen's supervisor came up `watching: ranks running verdict=ok`. GLM's came up
  `paused: pool agent archived` (Engineer (GLM) archived since 13:19Z for W9), which is the hold-off working live.
- Forced restart tests: see OTS-733 (Qwen in a short MD-approved window; GLM after W9's restore).
