#!/usr/bin/env bash
# Mock test of serve-supervise.sh and serve-evidence.sh, on forge (no Spark, no GPU, no real container).
# docker, ssh and curl are stubs reading per-host state files under a temp dir; locks are real flock locks on temp
# files, so /proc/locks is read for real; window scripts are real processes with the right command line.
# Each case starts the supervisor (TICK=1, CONFIRM=2), lets it run, stops it, and checks how many restarts it ran
# and what it logged. The hold-off cases put the serve DOWN (container exited) and expect zero restarts; the
# positive controls expect exactly one, so a supervisor that never restarts cannot pass.
# Usage: test-serve-supervision.sh        (exit 0 = every case passed)
set -u
HERE=$(dirname "$(readlink -f "$0")")
T=$(mktemp -d "${TMPDIR:-/tmp}/serve-sup-test.XXXXXX")
killpids() { [[ -s "$T/pids" ]] && kill $(cat "$T/pids") 2>/dev/null; : > "$T/pids"; }
trap 'killpids; rm -rf "$T"' EXIT
FB=$T/bin; mkdir -p "$FB"
pass=0 fail=0
ok() { echo "PASS $*"; pass=$((pass + 1)); }
bad() { echo "FAIL $*"; fail=$((fail + 1)); }

# ---- stubs --------------------------------------------------------------------------------------------------------
cat > "$FB/docker" <<'EOF'
#!/usr/bin/env bash
# state: $HOME/.fake/containers, lines "name status image"
db=$HOME/.fake/containers; touch "$db"
case $1 in
  inspect)
    if [[ $2 == -f ]]; then fmt=$3 name=$4; else fmt="" name=$2; fi
    line=$(awk -v n="$name" '$1 == n' "$db"); [[ -n $line ]] || exit 1
    read -r _ st img cmd <<<"$line"
    case $fmt in
      "") echo "[{}]" ;;
      *Config.Image*Entrypoint*) echo "$img|null [\"${cmd:-none}\"]" ;;
      *"json .State"*) echo "{\"Status\":\"$st\"}" ;;
      *Status*Image*) echo "$st $img" ;;
      *Status*) echo "$st" ;;
      *Running*) [[ $st == running ]] && echo true || echo false ;;
    esac ;;
  ps)
    if [[ $2 == -a ]]; then awk '{print $1}' "$db"; else awk '$2 == "running" {print $1}' "$db"; fi ;;
  stop)
    echo "stop $2" >> "$HOME/.fake/stops"; sed -i "s/^\($2\) [a-z]*/\1 exited/" "$db" ;;
  logs)
    since=""; prev=""; for a in "$@"; do [[ $prev == --since ]] && since=$a; prev=$a; done
    if [[ " $* " == *" -f "* ]]; then awk -v s="$since" 's == "" || $1 >= s' "$HOME/.fake/log" 2>/dev/null; exec sleep 600; fi
    tail -n 5 "$HOME/.fake/log" 2>/dev/null ;;
esac
EOF
cat > "$FB/ssh" <<'EOF'
#!/usr/bin/env bash
# ssh [-o x]... host cmd...  ->  run cmd locally with HOME=$T/home-<host>
while [[ $1 == -* ]]; do [[ $1 == -o ]] && shift; shift; done
h=${1#*@}; shift
exec env HOME="$FAKE_ROOT/home-$h" bash -c "$*"
EOF
cat > "$FB/curl" <<'EOF'
#!/usr/bin/env bash
# -w callers (qwen38.conf's RESTART_CMD health poll) want the status code; the supervisor's own poll wants the body
if [[ -e "$FAKE_ROOT/health_ok" ]]; then
  [[ " $* " == *" -w "* ]] && printf 200 || echo '{"ok": true}'
fi
exit 0
EOF
printf '#!/bin/sh\nexit 0\n' > "$FB/logger"
chmod +x "$FB"/*
export FAKE_ROOT=$T PATH="$FB:$PATH"

# ---- per-case setup -----------------------------------------------------------------------------------------------
H0=$T/home-head
setc() { # host, lines... (name status image)
  local d=$T/home-$1/.fake; mkdir -p "$d"; : > "$d/containers"
  shift; for l in "$@"; do echo "$l" >> "$d/containers"; done
}
# a restart that "works": record it, bring every rank's serve back up and healthy
cat > "$T/restart-ok.sh" <<EOF
#!/usr/bin/env bash
echo "\$(date +%s) restart" >> $T/restarts
for f in $T/home-*/.fake/containers; do sed -i 's/^\(srv\) [a-z]*/\1 running/' "\$f"; done
touch $T/health_ok
EOF
printf '#!/usr/bin/env bash\necho "$(date +%%s) restart" >> %s/restarts\nexit 1\n' "$T" > "$T/restart-fail.sh"
chmod +x "$T"/restart-*.sh

write_conf() { # extra lines...
  cat > "$T/test.conf" <<EOF
NAME=mock
C=srv
LOGDIR=\$HOME/mock-logs
RANK_HOSTS=("")
HEALTH_URL=http://127.0.0.1:1/health
prod_image() { echo prod:img; }
RESTART_CMD=$T/restart-ok.sh
RESTART_HINT=by-hand
HOLD_LOCKS="work/gpu.lock"
PROD_HOLDER_RE='^qwen6-gpu-lock-holder '
IGNORE_RE='^(samplers|pwcap)\$'
SCRIPT_RE='\.launch-[0-9TZ]+-[0-9]+\.sh'
RECIPE_RE='(^|/)(start|stop)\.sh( |$)'
RECIPE_DIRS="recipe"
STOP_STRAYS=1
EOF
  for l in "$@"; do echo "$l" >> "$T/test.conf"; done
}
reset() {
  killpids; sleep 0.2
  rm -rf "$T"/home-* "$T/restarts" "$T/health_ok"
  mkdir -p "$H0/work" "$H0/recipe"; touch "$H0/work/gpu.lock"
  setc head "srv exited prod:img"
  write_conf
}
run_sup() { # seconds, extra env...
  local secs=$1; shift
  ( cd "$T" && exec env HOME="$H0" TICK=1 CONFIRM=2 BOOT_HOLD_S=0 "$@" setsid bash "$HERE/serve-supervise.sh" "$T/test.conf" ) > "$T/sup.log" 2>&1 &
  local p=$!
  sleep "$secs"; kill -- "-$p" 2>/dev/null || kill "$p" 2>/dev/null; wait "$p" 2>/dev/null
}
nrest() { [[ -e "$T/restarts" ]] && wc -l < "$T/restarts" || echo 0; }
hold_lock() { # name-in-cmdline, lockfile: a real flock holder whose argv[0] is the given name
  mkdir -p "$T/lockers"
  ( exec -a "$1" flock -o "$2" sleep 600 ) & echo $! >> "$T/pids"; sleep 0.3
}
expect() { # case-name, expected restarts, log pattern
  local n; n=$(nrest)
  if [[ "$n" == "$2" ]] && grep -qE "$3" "$T/sup.log"; then ok "$1 (restarts=$n; log: $(grep -oE "$3" "$T/sup.log" | head -1))"
  else bad "$1 (restarts=$n, want $2; log pattern '$3')"; sed 's/^/    /' "$T/sup.log" | tail -8; fi
}

# ---- cases ---------------------------------------------------------------------------------------------------------
# guard against forge processes that would match the test's window pattern by accident
pgrep -u "$(id -u)" -f '\.launch-[0-9TZ]+-[0-9]+\.sh' >/dev/null && { echo "SKIP: a .launch- script runs on this host"; exit 2; }

reset; run_sup 6
expect "A  positive control: serve exited, no hold-off -> one restart" 1 "RESTORED after"

reset; mkdir -p "$H0/poolreceipts"; touch "$H0/poolreceipts/ARMED"; run_sup 8
expect "B  ~/poolreceipts/ARMED + serve exited -> nothing" 0 "paused: poolreceipts/ARMED"

reset; hold_lock mock-window-driver "$H0/work/gpu.lock"; run_sup 8
expect "C  gpu.lock held by a window + serve exited -> nothing" 0 "paused: lock held on rank 0 .*work/gpu.lock:pid[0-9]+:mock-window-driver"

reset; mkdir -p "$H0/mock-logs"; echo "Engineer (GLM) archived at X" > "$H0/mock-logs/AGENT-ARCHIVED"; run_sup 8
expect "D  pool agent archived + serve exited -> nothing" 0 "paused: pool agent archived"

reset; setc head "srv exited prod:img" "w9-arm running glm53-zig:w9ck"; run_sup 8
expect "E  a bench container runs + serve exited -> nothing" 0 "paused: other container running .*w9-arm"

reset; setc head "srv exited glm53-zig:dev" ; run_sup 8
expect "F  dev image under the serve's name, exited -> nothing" 0 "runs glm53-zig:dev, not production's prod:img"

reset; mkdir -p "$T/lockers"; printf '#!/usr/bin/env bash\nsleep 600\n' > "$T/lockers/w9.launch-20261204T1500Z-4242.sh"
( exec bash "$T/lockers/w9.launch-20261204T1500Z-4242.sh" ) & echo $! >> "$T/pids"; sleep 0.3; run_sup 8
expect "G  a window launcher runs + serve exited -> nothing" 0 "paused: window or recipe script running .*launch-20261204T1500Z-4242"

reset; ( cd "$H0/recipe" && exec -a ./start.sh bash -c 'sleep 600; :' ) & echo $! >> "$T/pids"; sleep 0.3; run_sup 8
expect "G2 the recipe's start.sh runs in its directory + serve exited -> nothing" 0 "paused: window or recipe script running .*start\.sh"

reset; setc head; run_sup 8
expect "H  every rank's container gone (deliberate stop) -> nothing" 0 "paused: every rank's srv is gone"

reset; mkdir -p "$H0/mock-logs"; touch "$H0/mock-logs/SUPERVISE-OFF"; run_sup 8
expect "I  SUPERVISE-OFF + serve exited -> nothing" 0 "paused: SUPERVISE-OFF present"

reset; setc head "srv exited prod:img" "srv.prod-ots42 exited prod:img"; run_sup 8
expect "J  production parked under another name -> nothing" 0 "paused: parked serve .*srv.prod-ots42"

reset; run_sup 8 BOOT_HOLD_S=999999999
expect "K  host just booted -> nothing" 0 "booted [0-9]+s ago"

reset; mkdir -p "$H0/poolreceipts"; touch "$H0/poolreceipts/ARMED"; hold_lock mock-window-driver "$H0/work/gpu.lock"
setc head "srv exited prod:img"; run_sup 12
expect "P  THE ISSUE'S CASE: window armed (ARMED + gpu.lock), serve stopped, 12 ticks -> nothing" 0 "paused: poolreceipts/ARMED"

reset; hold_lock qwen6-gpu-lock-holder "$H0/work/gpu.lock"; run_sup 6
expect "C2 gpu.lock held only by production's own holder: not a window -> one restart" 1 "RESTORED after"

# 3 ranks: head + two workers reached over (stub) ssh
reset; write_conf 'RANK_HOSTS=("" adam@w1 adam@w2)'
setc head "srv running prod:img"; setc w1 "srv running prod:img"; setc w2 "srv exited prod:img"; run_sup 6
expect "L  3 ranks, rank 2 exited on its worker -> one restart of every rank" 1 "DOWN \(ranks running running exited\)"
grep -q "srv running" "$T/home-w2/.fake/containers" && ok "L' rank 2 back up after the restart" || bad "L' rank 2 still down"

reset; write_conf 'RANK_HOSTS=("" adam@w1 adam@w2)'
setc head "srv running prod:img"; setc w1 "srv exited prod:img"; setc w2 "srv running prod:img"
mkdir -p "$T/home-w1/poolreceipts"; touch "$T/home-w1/poolreceipts/ARMED"; run_sup 8
expect "L2 3 ranks, ARMED on a worker, rank 1 exited -> nothing" 0 "paused: poolreceipts/ARMED on rank 1 \(adam@w1\)"

reset; write_conf 'RANK_HOSTS=("" adam@w1 adam@w2)'
setc head "srv running prod:img"; setc w1 "srv running prod:img"; setc w2 "srv exited prod:img" "dsv41-tp2-arm running ds:img"; run_sup 8
expect "L3 3 ranks, a DeepSeek TP=2 leg's container on a worker -> nothing" 0 "paused: other container running on rank 2 \(adam@w2\): dsv41-tp2-arm"

reset; setc head "srv running prod:img"; setc w1 "srv missing x"; write_conf 'RANK_HOSTS=("" adam@w1)'
setc w1; run_sup 6
expect "L4 2 ranks, head runs, worker's container gone -> one restart" 1 "DOWN \(ranks running missing\)"

reset; write_conf "RESTART_CMD=$T/restart-fail.sh"; run_sup 16 BACKOFF_S="0 2 4"
n_gu=$(grep -c "GAVE UP" "$T/sup.log")
expect "M  restart keeps failing: 3 restarts (backoff 0/2/4 s) then GAVE UP" 3 "GAVE UP"
[[ $n_gu == 1 ]] && ok "M' exactly one GAVE-UP alert ($n_gu)" || bad "M' GAVE-UP alerts: $n_gu, want 1"
t=($(awk '{print $1}' "$T/restarts")); (( t[1] - t[0] >= 2 && t[2] - t[1] >= 4 )) && ok "M'' gaps ${t[1]}-${t[0]}, ${t[2]}-${t[1]} respect the backoff" || bad "M'' gaps ${t[*]}"

reset; setc head "srv running prod:img"; run_sup 6 HUNG_ALERT_S=2
expect "N  serve up but /health silent -> alert, no restart" 0 "has not answered for 2s \(not restarting"

# rc 75: the restart takes gpu.lock with flock -n, as qwen38.conf does; production's holder still holds it
reset; hold_lock qwen6-gpu-lock-holder "$H0/work/gpu.lock"
write_conf "RESTART_CMD='flock -o -n -E 75 \"\$HOME/work/gpu.lock\" $T/restart-ok.sh'"; run_sup 6
expect "O  restart's flock -n finds the lock taken -> rc 75, nothing stopped, not counted" 0 "restart abandoned: .*rc 75"

# the real qwen38.conf RESTART_CMD against a stubbed upstream launcher (OTS-1152 shape): ONE "start.sh restart"
# (its default LOCK_HOLDER=1 spawns the deferred holder), gpu.lock held through the restart AND the /health wait,
# rc 0 only once health answers, and the launcher's holder holding the lock after the RESTART_CMD's flock lets go
# run the Q cases for BOTH the current production conf (stock upstream launcher) and the post-cutover conf (checkpoint launcher)
for pair in qwen38:upstream-serve qwen38-checkpoint:checkpoint-serve; do cf=${pair%%:*}; ld=${pair##*:}
if [[ -e "$HERE/$cf.conf" ]]; then
reset; mkdir -p "$H0/$ld"; setc head "qwen38-flash-next-tf exited prod:img"
cat > "$H0/$ld/start.sh" <<EOF
#!/usr/bin/env bash
flock -n "\$HOME/work/gpu.lock" true 2>/dev/null && echo "restart lock=FREE" >> "$T/calls" || echo "restart lock=HELD" >> "$T/calls"
echo "\$(date +%s) restart" >> "$T/restarts"
sed -i 's/^qwen38-flash-next-tf .*/qwen38-flash-next-tf running prod:img/' "\$HOME/.fake/containers"
touch "\$FAKE_ROOT/health_ok"    # the stub serve answers /health at once
setsid bash -c 'exec -a qwen6-gpu-lock-holder flock -o "\$HOME/work/gpu.lock" sleep 600' >/dev/null 2>&1 </dev/null &
echo \$! >> "$T/pids"
EOF
chmod +x "$H0/$ld/start.sh"
rc_line=$(grep '^RESTART_CMD=' "$HERE/$cf.conf")
write_conf "C=qwen38-flash-next-tf" "$rc_line"; rm -f "$T/calls"; run_sup 6
expect "Q  [$cf] $cf.conf's RESTART_CMD restarts and waits for /health inside the lock" 1 "RESTORED after"
[[ "$(cat "$T/calls" 2>/dev/null)" == "restart lock=HELD" ]] && ok "Q' [$cf] one start.sh restart, gpu.lock held through restart + health wait (calls: $(cat "$T/calls" 2>/dev/null))" || bad "Q' [$cf] calls: $(cat "$T/calls" 2>/dev/null)"
flock -n "$H0/work/gpu.lock" true 2>/dev/null && bad "Q'' [$cf] no deferred holder holds gpu.lock after the flock let go" || ok "Q'' [$cf] the launcher's deferred holder holds gpu.lock once the RESTART_CMD's flock is gone"
else echo "SKIP Q  ($cf.conf is not beside this script)"; fi

# the same RESTART_CMD with the container never coming up: the in-lock health wait exits 1 -> FAILED, one attempt
if [[ -e "$HERE/$cf.conf" ]]; then
reset; mkdir -p "$H0/$ld"; setc head "qwen38-flash-next-tf exited prod:img"
printf '#!/usr/bin/env bash\necho "$(date +%%s) restart" >> %s/restarts\n' "$T" > "$H0/$ld/start.sh"
chmod +x "$H0/$ld/start.sh"
rc_line=$(grep '^RESTART_CMD=' "$HERE/$cf.conf")
write_conf "C=qwen38-flash-next-tf" "$rc_line"; run_sup 6
n=$(nrest); [[ $n == 1 ]] && ok "Q2 [$cf] container never boots: exactly one restart attempt ($n)" || bad "Q2 [$cf] restart attempts: $n, want 1"
grep -q "FAILED (rc=1" "$T/sup.log" && ok "Q2' [$cf] the health wait exited 1 -> FAILED alert" || { bad "Q2' [$cf] no FAILED (rc=1) in the log"; sed 's/^/    /' "$T/sup.log" | tail -5; }
else echo "SKIP Q2 ($cf.conf is not beside this script)"; fi
done

# the real configs' window patterns against real command lines
for c in glm53 qwen38 qwen38-checkpoint; do
  [[ -e "$HERE/$c.conf" ]] || continue
  ( . "$HERE/$c.conf"
    for cmd in "bash /home/adam/work/w9.launch-20261204T150000Z-12345.sh" "bash /home/adam/work/OTS-704/leg1.sh" \
               "bash /home/adam/work/QRerun/window.sh" "bash /home/adam/work/parity2/window3.sh" "bash /home/adam/work/ots42/run.sh" \
               "bash /home/adam/upstream-serve/start.sh restart" "bash /home/adam/qwen6-start-legacy.sh" "bash /home/adam/qwen6-start-prod.sh"; do
      [[ "$cmd" =~ $SCRIPT_RE ]] && echo "PASS R  $c.conf SCRIPT_RE matches '$cmd'" || echo "FAIL R  $c.conf SCRIPT_RE misses '$cmd'"
    done
    if [[ $c == qwen38-checkpoint ]]; then cmd="bash /home/adam/checkpoint-serve/start.sh restart"
      [[ "$cmd" =~ $SCRIPT_RE ]] && echo "PASS R  $c.conf SCRIPT_RE matches '$cmd'" || echo "FAIL R  $c.conf SCRIPT_RE misses '$cmd'"; fi
    for cmd in "/bin/bash /home/adam/.local/lib/serve-supervision/serve-supervise.sh /home/adam/.local/lib/serve-supervision/$c.conf" \
               "/bin/bash /home/adam/.local/lib/serve-supervision/serve-evidence.sh /home/adam/.local/lib/serve-supervision/$c.conf 0" \
               "qwen6-gpu-lock-holder -o /home/adam/work/gpu.lock bash -c up" "/usr/bin/python3 /usr/local/bin/tensorfold serve x"; do
      [[ "$cmd" =~ $SCRIPT_RE ]] && echo "FAIL R  $c.conf SCRIPT_RE matches its own sidecar/serve '$cmd'" || echo "PASS R  $c.conf SCRIPT_RE leaves '${cmd:0:60}' alone"
    done ) > "$T/r.out"
  pass=$((pass + $(grep -c '^PASS' "$T/r.out"))); fail=$((fail + $(grep -c '^FAIL' "$T/r.out"))); cat "$T/r.out"
done
[[ -e "$HERE/glm53.conf" ]] && { ( . "$HERE/glm53.conf"; [[ "glm-v110-start.sh" =~ $SCRIPT_RE && "/home/adam/prod-stop.sh" =~ $SCRIPT_RE ]] ) && ok "R  glm53.conf SCRIPT_RE sees glm-v110-start.sh and prod-stop.sh" || bad "R  glm53.conf misses production's scripts"; }
for c in qwen38 qwen38-checkpoint; do [[ -e "$HERE/$c.conf" ]] && { ( . "$HERE/$c.conf"; [[ "bash /home/adam/qwen6-start-prod.sh" =~ $SCRIPT_RE && "bash zab_rm.sh x" =~ $SCRIPT_RE ]] ) && ok "R  $c.conf SCRIPT_RE sees qwen6-start-prod.sh and zab_rm.sh" || bad "R  $c.conf misses them"; }; done

# give-up is permanent: after 3 failed restarts, a window longer than WINDOW_S still down -> no more restarts, one alert
# (TICK 0.5 / CONFIRM 1: three restarts land within the 3 s window, so the window then empties under the give-up)
reset; write_conf "RESTART_CMD=$T/restart-fail.sh"; run_sup 12 TICK=0.5 CONFIRM=1 WINDOW_S=3 BACKOFF_S="0 0 0"
n_gu=$(grep -c "GAVE UP" "$T/sup.log")
expect "M2 give-up stays given up past WINDOW_S (3 s): 3 restarts, none after the window" 3 "GAVE UP"
[[ $n_gu == 1 ]] && ok "M2' one GAVE-UP alert after the window ($n_gu)" || bad "M2' GAVE-UP alerts: $n_gu, want 1"

# recovery: given up, then the serve is seen healthy (re-arms), then a later crash is restarted and restored
reset; rm -f "$T/restart-works"; write_conf "RESTART_CMD=$T/restart-flaky.sh"
cat > "$T/restart-flaky.sh" <<EOF
#!/usr/bin/env bash
echo "\$(date +%s) restart" >> $T/restarts
[[ -e $T/restart-works ]] || exit 1
sed -i 's/^srv [a-z]*/srv running/' $H0/.fake/containers
touch $T/health_ok
EOF
chmod +x "$T/restart-flaky.sh"
( sleep 10; touch "$T/restart-works"; echo "srv running prod:img" > "$H0/.fake/containers"; touch "$T/health_ok"
  sleep 2; echo "srv exited prod:img" > "$H0/.fake/containers"; rm -f "$T/health_ok" ) &
run_sup 18 WINDOW_S=3600 BACKOFF_S="0 0 0"
expect "M3 gave up, healthy again re-arms, a later crash is restarted (3 failed + 1 ok)" 4 "serve healthy again: restarts re-armed"

if [[ -e "$HERE/glm53.conf" ]]; then
# the real glm53.conf RESTART_CMD: stop then start, host.lock held through the start (stubs for the recipe's scripts)
GLM_RC=$(grep '^RESTART_CMD=' "$HERE/glm53.conf")
reset; printf '#!/usr/bin/env bash\necho stop >> %s/calls\n' "$T" > "$H0/glm-v110-stop.sh"
printf '#!/usr/bin/env bash\nflock -n "$HOME/work/host.lock" true && echo "start lock=FREE" >> %s/calls || echo "start lock=HELD" >> %s/calls\nexec %s/restart-ok.sh\n' "$T" "$T" "$T" > "$H0/glm-v110-start.sh"
chmod +x "$H0/glm-v110-stop.sh" "$H0/glm-v110-start.sh"; touch "$H0/work/host.lock"
write_conf "$GLM_RC"; rm -f "$T/calls"; run_sup 6
expect "Q3 glm53.conf's RESTART_CMD runs (stop, then start)" 1 "RESTORED after"
[[ "$(paste -sd' ' "$T/calls" 2>/dev/null)" == "stop start lock=HELD" ]] && ok "Q3' stop then start, host.lock held through the start (calls: $(paste -sd' ' "$T/calls"))" || bad "Q3' calls: $(cat "$T/calls" 2>/dev/null)"

# a window takes host.lock in the gap after the facts check (the facts do not see it here): flock -n -> rc 75, nothing stopped
reset; printf '#!/usr/bin/env bash\necho stop >> %s/calls\n' "$T" > "$H0/glm-v110-stop.sh"; chmod +x "$H0/glm-v110-stop.sh"
touch "$H0/work/host.lock"; hold_lock mock-window-driver "$H0/work/host.lock"; : > "$T/no-locks"
write_conf "$GLM_RC"; rm -f "$T/calls"; run_sup 6 PROC_LOCKS="$T/no-locks"
expect "O2 glm53 restart finds host.lock taken -> rc 75, not counted" 0 "restart abandoned: .*rc 75"
[[ ! -e "$T/calls" ]] && ok "O2' nothing stopped while the window holds host.lock" || bad "O2' stop ran: $(cat "$T/calls")"
else echo "SKIP Q3/O2 (glm53.conf is not beside this script)"; fi

# serve-holdsync.sh: archived -> marker set; active (null) -> removed; no archived_at key or unparseable -> unchanged
cat > "$T/multica" <<'EOF'
#!/usr/bin/env bash
cat "$FAKE_ROOT/agent.json" 2>/dev/null || exit 1
EOF
chmod +x "$T/multica"
cat > "$T/hs.conf" <<'EOF'
NAME=mock
LOGDIR=$HOME/mock-logs
POOL_AGENT_ID=abc
FORGE_HOSTS=(spark1)
EOF
hs_case() { # name, agent json, marker before (0/1), want after (set|removed|unchanged)
  local name=$1 json=$2 before=$3 want=$4 m="$T/home-spark1/mock-logs/AGENT-ARCHIVED" st
  rm -rf "$T/home-spark1" "$T/hs-state"; mkdir -p "$T/home-spark1/mock-logs" "$T/forge-home"
  printf '%s' "$json" > "$T/agent.json"
  (( before )) && echo "Engineer (GLM) archived at 2026-12-01" > "$m"
  HOME="$T/forge-home" STATE="$T/hs-state" MULTICA="$T/multica" FAKE_ROOT="$T" PATH="$FB:$PATH" \
    bash "$HERE/serve-holdsync.sh" "$T/hs.conf" > "$T/hs.log" 2>&1
  if [[ -e $m ]]; then st=set; else st=removed; fi
  if (( before )) && [[ -e $m ]] && grep -q "archived at 2026-12-01" "$m"; then st=unchanged; fi
  if [[ "$st" == "$want" ]]; then ok "$name (marker $st)"; else bad "$name: marker $st, want $want"; fi
}
hs_case "H1 holdsync: archived agent sets the marker" '{"id":"abc","name":"Engineer (GLM)","archived_at":"2026-12-04T10:00:00Z"}' 0 set
hs_case "H2 holdsync: active agent (archived_at null) removes it" '{"id":"abc","name":"Engineer (GLM)","archived_at":null}' 1 removed
hs_case "H3 holdsync: agent get ok but no archived_at key leaves the marker" '{"id":"abc","name":"Engineer (GLM)"}' 1 unchanged
hs_case "H4 holdsync: unparseable agent output leaves the marker" 'not json' 1 unchanged
hs_case "H5 holdsync: agent get fails (no output) leaves the marker" '' 1 unchanged

# ---- the evidence logger ------------------------------------------------------------------------------------------
reset; mkdir -p "$H0/.fake"; d=$(date -u +%Y-%m-%d)
{ for i in 1 2 3; do
    echo "${d}T10:00:0${i}.000000001Z [tensorfold] 192.168.99.111 \"GET /health HTTP/1.1\" 200 -"
    echo "${d}T10:00:0${i}.000000002Z [tensorfold] 192.168.99.111 \"GET /metrics HTTP/1.1\" 200 -"
    echo "${d}T10:00:0${i}.000000003Z [tensorfold] 192.168.99.111 \"GET /v1/models HTTP/1.1\" 200 -"
    echo "${d}T10:00:0${i}.000000004Z info: prompt cache: 8351$i tokens, resumed"
  done
  echo "${d}T10:00:09.000000005Z [tensorfold] 192.168.99.111 \"POST /v1/chat/completions HTTP/1.1\" 200 -"; } > "$H0/.fake/log"
setc head "srv running prod:img"
printf 'MemTotal: 129732608 kB\nMemAvailable: 3145728 kB\n' > "$T/meminfo"
( exec env HOME="$H0" ROW_S=2 SAMPLE_S=1 PROC_MEMINFO="$T/meminfo" setsid bash "$HERE/serve-evidence.sh" "$T/test.conf" 0 ) > "$T/ev.log" 2>&1 &
p=$!; sleep 5.5; kill -- "-$p" 2>/dev/null; wait "$p" 2>/dev/null
rl="$H0/mock-logs/rank0-${d//-/}.log"; mt="$H0/mock-logs/mem-$(date -u +%Y%m%d).tsv"
[[ -s "$rl" ]] && ! grep -q 'GET /' "$rl" && [[ $(grep -c 'prompt cache' "$rl") == 3 ]] && grep -q 'POST /v1/chat' "$rl" &&
  ok "E1 rank log keeps the 4 real lines and drops all 9 probe lines" || { bad "E1 rank log"; cat "$rl" 2>/dev/null | head; }
rows=$(tail -n +2 "$mt" 2>/dev/null | wc -l); cols=$(tail -1 "$mt" 2>/dev/null | awk -F'\t' '{print NF}')
(( rows >= 1 )) && [[ "$(head -1 "$mt" | awk -F'\t' '{print NF}')" == 11 && "$cols" == 11 ]] && tail -1 "$mt" | grep -qP '\t3072\t3072\trunning\t' &&
  ok "E2 mem tsv: $rows row(s) of 11 columns, MemAvailable 3072 MiB, state running ($(tail -1 "$mt" | tr '\t' ' '))" || { bad "E2 mem tsv"; cat "$mt" 2>/dev/null; }
grep -q "ALERT MemAvailable 3072 MiB < 4 GiB" "$H0/mock-logs/ALERTS.log" 2>/dev/null && [[ $(grep -c ' ALERT ' "$H0/mock-logs/ALERTS.log") == 1 ]] &&
  ok "E3 one low-memory ALERT with the top RSS list (rate-limited to 1 per 5 min)" || { bad "E3 alert"; cat "$H0/mock-logs/ALERTS.log" 2>/dev/null; }
# a re-attach (new container, same log) must not duplicate lines: run it again from the saved --since point
( exec env HOME="$H0" ROW_S=2 SAMPLE_S=1 PROC_MEMINFO="$T/meminfo" setsid bash "$HERE/serve-evidence.sh" "$T/test.conf" 0 ) > "$T/ev.log" 2>&1 &
p=$!; sleep 2.5; kill -- "-$p" 2>/dev/null; wait "$p" 2>/dev/null
[[ $(grep -c 'prompt cache' "$rl") == 3 && $(grep -c 'POST' "$rl") == 1 ]] && ok "E4 re-attach from .since adds no duplicate lines" || bad "E4 duplicates: $(wc -l < "$rl") lines"

# OTS-1902: metrics_curl sends the key from METRICS_KEY_FILE as a header file (never argv), plain curl without one
mkdir -p "$T/kb"; cat > "$T/kb/curl" <<'EOF'
#!/usr/bin/env bash
a=NOAUTH; argv="$*"; while (($#)); do [[ $1 == -H && $2 == @* ]] && a="AUTH[$(cat "${2#@}")]"; shift; done; echo "$a ARGV[$argv]"
EOF
chmod +x "$T/kb/curl"; printf ' k3y-value \n' > "$T/kb/key"
mc() { env PATH="$T/kb:$PATH" METRICS_URL=http://x/metrics "$@" bash -c "$(sed -n '/^metrics_curl() {/,/^}/p' "$HERE/serve-evidence.sh"); metrics_curl"; }
o1=$(mc METRICS_KEY_FILE="$T/kb/key"); o2=$(mc); o3=$(mc METRICS_KEY_FILE="$T/kb/missing")
[[ "$o1" == "AUTH[Authorization: Bearer k3y-value]"* && "$o1" != *"ARGV["*k3y* ]] && [[ "$o2" == NOAUTH* && "$o3" == NOAUTH* ]] &&
  ok "E5 /metrics sends the key from METRICS_KEY_FILE as a header file (not argv); no key file -> plain curl" || bad "E5 metrics key: [$o1] [$o2] [$o3]"

# ---- OTS-1458: stray-container guard ---------------------------------------------------------------------------------
nstops() { [[ -s "$H0/.fake/stops" ]] && wc -l < "$H0/.fake/stops" || echo 0; }
stray_expect() { # case, want stops, log pattern
  local n; n=$(nstops)
  if [[ "$n" == "$2" ]] && grep -qE "$3" "$T/sup.log"; then ok "$1 (stops=$n; log: $(grep -oE "$3" "$T/sup.log" | head -1))"
  else bad "$1 (stops=$n, want $2; log pattern '$3')"; sed 's/^/    /' "$T/sup.log" | tail -8; fi
}
reset; setc head "srv running prod:img" "stagebuild running nvcc:13.3 nvcc-build"; touch "$T/health_ok"; run_sup 6
stray_expect "S1 serve up on production image, no window marker, a build container -> stopped" 1 "ALERT stray container stagebuild \(image nvcc:13.3\)"
grep -q "stopped stray container name=stagebuild image=nvcc:13.3 cmd=null \[\"nvcc-build\"\]" "$H0/mock-logs/stray-containers.log" 2>/dev/null &&
  grep -q '^srv running' "$H0/.fake/containers" && [[ $(nrest) == 0 ]] && ok "S1b name, image and command logged; production still running; no restart" || { bad "S1b log/production"; cat "$H0/mock-logs/stray-containers.log" 2>/dev/null; cat "$H0/.fake/containers"; }
reset; setc head "srv running prod:img" "window-bench running bench:1"; touch "$T/health_ok"
mkdir -p "$H0/poolreceipts"; touch "$H0/poolreceipts/ARMED"; run_sup 6
stray_expect "S2 same container but ~/poolreceipts/ARMED -> never stopped" 0 "paused: poolreceipts/ARMED"
reset; setc head "srv running prod:img" "window-bench running bench:1"; touch "$T/health_ok"; hold_lock mock-window-driver "$H0/work/gpu.lock"; run_sup 6
stray_expect "S3 same container but a window holds gpu.lock -> never stopped" 0 "paused: lock held"
reset; setc head "srv running prod:img" "window-bench running bench:1"; touch "$T/health_ok"
cp /bin/sleep "$T/drv"; ( cd "$T" && exec -a "bash ./w.launch-20261212T000000Z-1.sh" sleep 600 ) & echo $! >> "$T/pids"; sleep 0.3; run_sup 6
stray_expect "S4 same container but a launcher-started driver runs -> never stopped" 0 "paused: window or recipe script running"
reset; setc head "srv exited prod:img" "stagebuild running nvcc:13.3 nvcc-build"; run_sup 6
stray_expect "S5 serve DOWN with a stray container -> old pause, nothing stopped" 0 "paused: other container running"

echo; echo "$pass passed, $fail failed"
(( fail == 0 ))
