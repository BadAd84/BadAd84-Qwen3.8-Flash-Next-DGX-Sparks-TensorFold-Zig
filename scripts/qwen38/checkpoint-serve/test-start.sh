#!/usr/bin/env bash
# test-start.sh - host test of the production checkpoint launcher (OTS-1387) with a stub docker and a stub recipe.
# Proves: a clean boot passes the full-row env gate and names the disk flag; a container that drops, changes or
# adds-over a record row is refused (exit 3, container removed); checkpoint.env wins over dev.env; PROMPT_CACHE_GIB=0,
# a missing env file is refused before anything boots. OTS-1902: the API key comes from KEY_FILE (passed by name, never
# printed), a caller's own TENSORFOLD_API_KEY wins, no key file means no key, and the launcher adds no other row.
# OTS-2010: planned-restart on a live serve - the refusal before any stop, the holder wait, the RESTART_CMD pass-through
# and its rc, the DOWN message when a window takes the lock in the gap, and a negative control against unpatched main.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail=0; ok() { echo "ok   $1"; }; bad() { echo "FAIL $1"; fail=1; }
mkdir -p "$T/bin" "$T/home/qwen-zig" "$T/home/work" "$T/env" "$T/state"
cat > "$T/bin/docker" <<'D'
#!/usr/bin/env bash
case "$1" in
  image) exit 0 ;;
  ps) [ -f "$T/up" ] && echo qwen38-flash-next-tf; exit 0 ;;
  stop|rm) echo "$1" >> "$T/docker.calls"; rm -f "$T/up" "$T/cenv.json"
           # OTS-2010 case (v): the stop releases the lock, then a window takes it BEFORE the stop returns, so the
           # conf's `flock -n -E 75` RESTART_CMD must find it taken. Deterministic: wait out the holder, grab, verify.
           if [ -n "${GRAB:-}" ]; then
             while kill -0 "${HOLDER_PID:-0}" 2>/dev/null; do sleep 0.05; done
             setsid flock -o "$T/home/work/gpu.lock" sleep 60 >/dev/null 2>&1 < /dev/null &
             echo $! > "$T/grab.pid"
             ino=$(stat -L -c %i "$T/home/work/gpu.lock")
             for i in $(seq 1 100); do
               [ -n "$(awk -v ino="$ino" '{ for (j = 3; j <= NF; j++) if ($j ~ ":" ino "$") print $(j - 1) }' \
                     /proc/locks | sort -u)" ] && break
               sleep 0.1
             done
           fi
           exit 0 ;;
  inspect)
    [ -f "$T/cenv.json" ] || exit 1
    case "$*" in *--format*) cat "$T/cenv.json" ;; *) echo true ;; esac; exit 0 ;;
esac
D
cat > "$T/home/qwen-zig/start.sh" <<'R'
#!/usr/bin/env bash
# stub recipe: records argv and writes the container env (every forwarded TENSORFOLD_/TF_ row), optionally mutated
echo "$@" > "$T/recipe.args"; env | grep -E '^(IMAGE|PARALLEL|KV_DTYPE|VISION|CHECKPOINT)=' >> "$T/recipe.args"
[ -n "${LATE:-}" ] && sleep "$LATE"
[ -n "${NOCONTAINER:-}" ] && exit 0
python3 - "$T/cenv.json" "${MUTATE:-}" <<'P'
import json, os, re, sys
rows = sorted(f"{k}={v}" for k, v in os.environ.items() if re.match(r"^(TENSORFOLD|TF_)[A-Z0-9_]+$", k))
m = sys.argv[2]
if m.startswith("drop:"): rows = [r for r in rows if not r.startswith(m[5:] + "=")]
if m.startswith("add:"): rows.append(m[4:])
if m.startswith("alter:"): rows = [r + "x" if r.startswith(m[6:] + "=") else r for r in rows]
json.dump(rows, open(sys.argv[1], "w"))
P
touch "$T/up"; sleep 1
R
chmod +x "$T/bin/docker" "$T/home/qwen-zig/start.sh"
cat > "$T/env/dev.env" <<'E'
# comment
export TENSORFOLD_MEMORY_RESERVE_GIB=6
export TF_FLASHNEXT_HC_Q12=0
export TF_FLASHNEXT_MTP_WEIGHTS=mxfp8
export TF_CUDA_CARVEOUT=0
E
cat > "$T/env/checkpoint.env" <<'E'
export TF_FLASHNEXT_HC_Q12=1
export TF_FLASHNEXT_READOUT_FUSED=1
E
run() { # extra env assignments as args; sets RC and OUT
  rm -f "$T/cenv.json" "$T/up" "$T/docker.calls" "$T/recipe.args"
  OUT=$(env T="$T" PATH="$T/bin:$PATH" HOME="$T/home" STATE="$T/state" ENV_DIR="$T/env" LOCK_HOLDER=0 "$@" bash "$HERE/start.sh" start 2>&1); RC=$?
}
run; [ "$RC" = 0 ] && ok "clean boot passes" || { bad "clean boot rc=$RC: $OUT"; }
grep -q -- '--spill-gib 0 --prompt-cache-gib 4' "$T/recipe.args" && ok "disk flag named (spill 0, cache 4)" || bad "disk flag missing: $(cat "$T/recipe.args")"
grep -q 'PARALLEL=6' "$T/recipe.args" && grep -q 'KV_DTYPE=fp8' "$T/recipe.args" && grep -q 'VISION=1' "$T/recipe.args" && ok "shape defaults" || bad "shape"
python3 -c "import json,sys; r=json.load(open('$T/cenv.json')); sys.exit(0 if 'TF_FLASHNEXT_HC_Q12=1' in r and 'TF_FLASHNEXT_HC_Q12=0' not in r else 1)" && ok "checkpoint.env wins over dev.env" || bad "later file did not win"
echo "$OUT" | grep -q "gate: 5 rows expected, 0 unset names, 0 failures" && ok "gate counted 5 rows, 0 unset" || bad "gate line: $OUT"
for m in drop:TF_CUDA_CARVEOUT alter:TENSORFOLD_MEMORY_RESERVE_GIB drop:TF_FLASHNEXT_HC_Q12; do
  run MUTATE=$m
  [ "$RC" = 3 ] && grep -q '^rm' "$T/docker.calls" && echo "$OUT" | grep -q "env-of-record mismatch" && ok "refused: $m" || bad "not refused ($m) rc=$RC $OUT"
done
run NOCONTAINER=1; [ "$RC" = 3 ] && ! echo "$OUT" | grep -q "gate ran and passed" && echo "$OUT" | grep -q "no container" && ok "recipe exits 0 with no container: refused, no 'passed'" || bad "no-container rc=$RC $OUT"
run LATE=3 GATE_WAIT_S=1; [ "$RC" = 3 ] && ok "container created after the cap: refused" || bad "late container rc=$RC $OUT"
run LATE=2 GATE_WAIT_S=10; [ "$RC" = 0 ] && echo "$OUT" | grep -q "gate ran and passed" && ok "container created within the cap: gate runs and passes" || bad "within-cap rc=$RC $OUT"
run PROMPT_CACHE_GIB=0; [ "$RC" = 2 ] && [ ! -f "$T/recipe.args" ] && ok "cache 0 refused before boot" || bad "cache 0 rc=$RC"
run PROMPT_CACHE_GIB=1; [ "$RC" = 0 ] && grep -q -- '--prompt-cache-gib 1' "$T/recipe.args" && ok "cache 1 passes through" || bad "cache 1"
mv "$T/env/checkpoint.env" "$T/env/x"; run; [ "$RC" = 1 ] && [ ! -f "$T/recipe.args" ] && ok "missing env file refused" || bad "missing env rc=$RC"
mv "$T/env/x" "$T/env/checkpoint.env"
has() { python3 -c "import json,sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" "$T/cenv.json" "$1"; }
keys() { python3 -c "import json,sys; print(sum(r.startswith('TENSORFOLD_API_KEY=') for r in json.load(open(sys.argv[1]))))" "$T/cenv.json"; }
run; [ "$RC" = 0 ] && [ "$(keys)" = 0 ] && ok "no key file: no TENSORFOLD_API_KEY in the container" || bad "no-key rc=$RC keys=$(keys)"
python3 -c "import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if len(r)==5 else 1)" "$T/cenv.json" && ok "launcher adds no row beyond the record (5 of 5)" || bad "extra rows: $(cat "$T/cenv.json")"
printf ' s3cr3t-from-file \n' > "$T/key"; run KEY_FILE="$T/key"
[ "$RC" = 0 ] && has TENSORFOLD_API_KEY=s3cr3t-from-file && ! echo "$OUT" | grep -q s3cr3t && ok "KEY_FILE read (trimmed), passed to the recipe, value not printed" || bad "key file rc=$RC $OUT"
run KEY_FILE="$T/key" TENSORFOLD_API_KEY=caller-key; [ "$RC" = 0 ] && has TENSORFOLD_API_KEY=caller-key && ok "a caller's own key wins over KEY_FILE" || bad "caller key rc=$RC"
: > "$T/key"; run KEY_FILE="$T/key"; [ "$RC" = 0 ] && [ "$(keys)" = 0 ] && ok "empty key file: no key" || bad "empty key rc=$RC"
printf 'unset TF_QWEN_PDL\nunset TF_FLASHNEXT_DRAFT_HEAD\nexport TF_FLASHNEXT_BACK=1\nunset TF_FLASHNEXT_BACK\n' >> "$T/env/dev.env"
printf 'export TF_FLASHNEXT_DRAFT_HEAD=3\n' >> "$T/env/checkpoint.env"
run; [ "$RC" = 0 ] && echo "$OUT" | grep -q "gate: 6 rows expected, 2 unset names, 0 failures" && ok "unset rows: last statement wins (re-exported name expected, unset-after-export name not)" || bad "unset accounting rc=$RC $OUT"
run MUTATE=add:TF_QWEN_PDL=1; [ "$RC" = 3 ] && echo "$OUT" | grep -q "unset name present: TF_QWEN_PDL=1" && ok "container carrying an unset name refused" || bad "unset present rc=$RC $OUT"

# --- OTS-2010: planned-restart on a live serve -------------------------------------------------------------------
# Real flock on a real lock file under $T/home/work, the stub docker above, a stub curl, and fake
# qwen6-gpu-lock-holder processes whose argv starts with that name so PROD_HOLDER_RE recognises them. SCRIPT_RE is
# a name unique to this run, so no other process on the host can match it.
REPO=$(cd "$HERE/../../.." && pwd)
WIN_RE="ots2010-test-window-$$\.sh"     # the regex the conf carries
WIN_FN="ots2010-test-window-$$.sh"      # the file that regex must match
mkdir -p "$T/conf" "$T/home/work"
: > "$T/home/work/gpu.lock"
HPIDS=()
lock_holders() { # -> pids holding OR queued on the test lock, by inode, the way start.sh and serve-supervise.sh read it
  local ino; ino=$(stat -L -c %i "$T/home/work/gpu.lock")
  awk -v ino="$ino" '{ for (i = 3; i <= NF; i++) if ($i ~ ":" ino "$") print $(i - 1) }' /proc/locks | sort -u
}
kill_group() { # $1 pid -> kill its whole session group (each fixture runs under setsid, so this is safe)
  local pg; pg=$(ps -o pgid= -p "$1" 2>/dev/null | tr -d ' ')
  [ -n "$pg" ] && kill -TERM -"$pg" 2>/dev/null
  kill "$1" 2>/dev/null
  return 0
}
cleanup_pr() {
  local h i
  for h in $(lock_holders) "${HPIDS[@]:-}" $(pgrep -u "$(id -u)" -f "$WIN_RE" || true); do
    [ -n "$h" ] && kill_group "$h"
  done
  # wait for the lock and the window fixture to be gone before the next case starts, so no case inherits a
  # holder from the previous one (a lingering holder makes the next case's wait time out)
  for i in $(seq 1 50); do
    [ -z "$(lock_holders)" ] && [ -z "$(pgrep -u "$(id -u)" -f "$WIN_RE" || true)" ] && break
    sleep 0.1
  done
  HPIDS=()
  return 0
}
trap 'cleanup_pr; rm -rf "$T"' EXIT
cat > "$T/bin/curl" <<'CU'
#!/usr/bin/env bash
echo 200
CU
# The fixture paths are baked in: the fixtures run under `env T=... HOME=...`, and a heredoc that read $T at run
# time would see nothing. UP is the container marker the stub docker removes on stop.
UP="$T/up"
cat > "$T/holder-quit.sh" <<H
#!/usr/bin/env bash
# fake production holder: holds gpu.lock and exits once the container is stopped (the docker stub removes $UP)
exec -a qwen6-gpu-lock-holder flock -o "$T/home/work/gpu.lock" bash -c 'while [ -f "$UP" ]; do sleep 0.1; done'
H
cat > "$T/holder-stuck.sh" <<H
#!/usr/bin/env bash
# fake production holder that outlives the stop: nothing may be restarted over it
exec -a qwen6-gpu-lock-holder flock -o "$T/home/work/gpu.lock" bash -c 'sleep 300'
H
chmod +x "$T/bin/curl" "$T/holder-quit.sh" "$T/holder-stuck.sh"
start_holder() { # $1 script -> sets HPID to the pid that actually holds the lock, or "" after a 5 s wait
  setsid "$1" >/dev/null 2>&1 < /dev/null &
  HPID=""
  for i in $(seq 1 50); do HPID=$(lock_holders | head -1); [ -n "$HPID" ] && break; sleep 0.1; done
  HPIDS+=("${HPID:-$!}")
  [ -n "$HPID" ]
}
write_pr_conf() { # $1 RESTART_CMD text; $2 optional SCRIPT_RE (default: the test window only)
  { echo 'HOLD_LOCKS="work/gpu.lock"'
    echo "PROD_HOLDER_RE='^qwen6-gpu-lock-holder '"
    echo "SCRIPT_RE='${2:-$WIN_RE}'"
    printf "RESTART_CMD='%s'\n" "$1"; } > "$T/conf/qwen38.conf"
}
run_pr() { # extra env assignments as args; runs `start.sh planned-restart`; sets RC and OUT
  rm -f "$T/docker.calls" "$T/restart.calls"
  OUT=$(env T="$T" PATH="$T/bin:$PATH" HOME="$T/home" STATE="$T/state" ENV_DIR="$T/env" LOCK_HOLDER=0 \
        SUPERVISE_CONF="$T/conf/qwen38.conf" HOLDER_WAIT_S="${HOLDER_WAIT_S:-20}" "$@" \
        bash "$HERE/start.sh" planned-restart 2>&1); RC=$?
}
restarts() { [ -f "$T/restart.calls" ] && wc -l < "$T/restart.calls" | tr -d ' ' || echo 0; }
stopped() { [ -f "$T/docker.calls" ] && grep -qx stop "$T/docker.calls" && echo yes || echo no; }

# (i) only production's own holder holds the lock: stop runs, the holder exits, RESTART_CMD runs exactly once, rc 0
write_pr_conf 'echo RESTART-RAN >> "$T/restart.calls"'
touch "$UP"; start_holder "$T/holder-quit.sh" && ok "fixture: the fake holder holds gpu.lock" || bad "fixture: no lock holder"
run_pr
[ "$RC" = 0 ] && [ "$(stopped)" = yes ] && [ "$(restarts)" = 1 ] && ok "planned-restart: holder-only lock -> stop, holder exits, RESTART_CMD once, rc 0" || bad "case i rc=$RC stopped=$(stopped) restarts=$(restarts) $OUT"
[ -z "$(lock_holders)" ] && ok "planned-restart: the lock is free once the holder has gone" || bad "case i: a process still holds gpu.lock"
cleanup_pr

# (ii) a DIFFERENT process holds the lock: rc 75 and the stop never runs
write_pr_conf 'echo RESTART-RAN >> "$T/restart.calls"'
setsid flock -o "$T/home/work/gpu.lock" sleep 120 >/dev/null 2>&1 < /dev/null &
for i in $(seq 1 50); do [ -n "$(lock_holders)" ] && break; sleep 0.1; done
run_pr
[ "$RC" = 75 ] && [ "$(stopped)" = no ] && [ "$(restarts)" = 0 ] && echo "$OUT" | grep -q "planned-restart refused: a GPU window holds or waits" && ok "planned-restart: a window holds gpu.lock -> refused 75, nothing stopped" || bad "case ii rc=$RC stopped=$(stopped) $OUT"
cleanup_pr

# (iii) a window driver matching SCRIPT_RE is running: rc 75, no stop
write_pr_conf 'echo RESTART-RAN >> "$T/restart.calls"'
printf '#!/usr/bin/env bash\nsleep 120\n' > "$T/$WIN_FN"; chmod +x "$T/$WIN_FN"
setsid bash "$T/$WIN_FN" >/dev/null 2>&1 < /dev/null &
WPID=""
for i in $(seq 1 50); do WPID=$(pgrep -u "$(id -u)" -f "$WIN_RE" | head -1); [ -n "$WPID" ] && break; sleep 0.1; done
HPIDS+=("${WPID:-0}")
run_pr
[ "$RC" = 75 ] && [ "$(stopped)" = no ] && [ "$(restarts)" = 0 ] && echo "$OUT" | grep -q "planned-restart refused: a window script is running" && ok "planned-restart: a window script runs -> refused 75, nothing stopped" || bad "case iii rc=$RC stopped=$(stopped) $OUT"
cleanup_pr

# (iv) the holder never exits: rc 1, the RESTART_CMD never runs
write_pr_conf 'echo RESTART-RAN >> "$T/restart.calls"'
touch "$UP"; start_holder "$T/holder-stuck.sh"
run_pr HOLDER_WAIT_S=3
[ "$RC" = 1 ] && [ "$(stopped)" = yes ] && [ "$(restarts)" = 0 ] && echo "$OUT" | grep -q "holder did not exit; nothing restarted" && ok "planned-restart: the holder outlives the wait -> rc 1, nothing restarted" || bad "case iv rc=$RC stopped=$(stopped) restarts=$(restarts) $OUT"
cleanup_pr

# (v) a window grabs gpu.lock between the stop and the restart: rc 75 and the DOWN message.
# The docker stub's `stop` waits for the holder to go, then takes the lock itself and verifies it landed, so the
# conf's `flock -n -E 75` RESTART_CMD must find it taken - deterministic, not a race.
write_pr_conf 'flock -o -n -E 75 "$HOME/work/gpu.lock" true'
touch "$UP"; start_holder "$T/holder-quit.sh"
run_pr GRAB=1 HOLDER_PID="$HPID"
[ "$RC" = 75 ] && [ "$(stopped)" = yes ] && [ "$(restarts)" = 0 ] && echo "$OUT" | grep -q "serve is DOWN: a window took gpu.lock between stop and restart" && ok "planned-restart: a window takes the lock in the gap -> rc 75 and the DOWN message" || bad "case v rc=$RC stopped=$(stopped) $OUT"
cleanup_pr

# (vi) negative control: the same case (i) against the UNPATCHED launcher must fail - it has no planned-restart mode.
# Pinned to the OTS-2010 base commit, not origin/main: once this lands, main HAS the mode and the control would turn
# red on every later run (and a checkout whose remote is not named origin would have no such ref at all).
CONTROL_REV=6113d98f2a3311fa527c60c73121e389526729fe   # main before OTS-2010; byte-equal to the start.sh spark6 ran
BASE=$(git -C "$REPO" show "$CONTROL_REV:scripts/qwen38/checkpoint-serve/start.sh" 2>/dev/null || true)
if [ -z "$BASE" ]; then
  bad "case vi: could not read $CONTROL_REV's start.sh, so the negative control did not run"
else
  printf '%s\n' "$BASE" > "$T/base-start.sh"
  ! grep -q planned-restart "$T/base-start.sh" && ok "control: the pre-OTS-2010 start.sh names no planned-restart mode" || bad "control: the pinned start.sh already has planned-restart, so it is not a control"
  write_pr_conf 'echo RESTART-RAN >> "$T/restart.calls"'
  touch "$UP"; start_holder "$T/holder-quit.sh"
  rm -f "$T/docker.calls" "$T/restart.calls"
  OUT=$(env T="$T" PATH="$T/bin:$PATH" HOME="$T/home" STATE="$T/state" ENV_DIR="$T/env" LOCK_HOLDER=0 \
        SUPERVISE_CONF="$T/conf/qwen38.conf" HOLDER_WAIT_S=20 bash "$T/base-start.sh" planned-restart 2>&1); RC=$?
  [ "$RC" = 2 ] && [ "$(stopped)" = no ] && [ "$(restarts)" = 0 ] && echo "$OUT" | grep -q "usage:" && ok "control: the unpatched start.sh has no planned-restart mode (rc 2, usage, no stop)" || bad "control rc=$RC stopped=$(stopped) restarts=$(restarts) $OUT"
  cleanup_pr
fi

# (vii) the conf's REAL SCRIPT_RE also matches this launcher's own path (`checkpoint-serve/start\.sh`), so the mode
# must not refuse itself: without the invocation-chain exclusion every planned restart on spark6 would be refused 75.
write_pr_conf 'echo RESTART-RAN >> "$T/restart.calls"' 'checkpoint-serve/start\.sh|'"$WIN_RE"
touch "$UP"; start_holder "$T/holder-quit.sh"
run_pr
[ "$RC" = 0 ] && [ "$(stopped)" = yes ] && [ "$(restarts)" = 1 ] && ok "planned-restart: a SCRIPT_RE that matches this launcher does not refuse itself" || bad "case vii rc=$RC stopped=$(stopped) restarts=$(restarts) $OUT"
cleanup_pr
exit $fail
