#!/usr/bin/env bash
# Supervise one production serve (all of its ranks) and restore it through the recipe's own scripts when it goes down.
# The OTS-725 pair supervisor (DeepSeek-V4.1 repo, scripts/serve/pair-supervise.sh), generalised to N ranks and a
# per-serve config file (glm53.conf: GLM on spark1-3, qwen38.conf: Qwen on spark6). Runs on the serve's head host
# (rank 0) as a user systemd unit (serve-sidecars.sh install); reads the other ranks over ssh.
#
# Every TICK (20 s) it collects, per rank host: the serve container's state and image, any other running container, a
# parked copy of the serve (<container>.<anything>), ~/poolreceipts/ARMED, the holders of HOLD_LOCKS (from /proc/locks:
# it never takes a lock itself), running window or recipe scripts, and the host's uptime. The serve is DOWN when a
# rank's container exists but is not running (exited/dead), or some ranks run and others are gone. DOWN on CONFIRM (2)
# ticks in a row starts an incident:
#   1. snapshot into $LOGDIR/incident-<UTC>/: every rank's docker state and last 400 log lines (SAVE_LOG_LINES of the
#      head's log, gzipped, where the recipe's stop.sh does not save it), free, top RSS, kernel log tail, /health;
#   2. RESTART_CMD from the config (the recipe's own stop, then its own start, which waits for the serve to answer);
#   3. an ALERT line in $LOGDIR/ALERTS.log and the journal when it fires, and again with the outcome.
# Backoff: the 2nd restart within WINDOW_S (3600) waits 120 s after the 1st, the 3rd 600 s; after MAX_RESTARTS (3) in
# the window it gives up (one GAVE-UP alert) until the serve is seen healthy again.
#
# It does NOTHING (and says why once, in its log and $LOGDIR/supervise.status) while any of these hold, so it never
# fights a person or a GPU window:
#   - $LOGDIR/SUPERVISE-OFF exists (touch it before planned work on the serve; rm it after)
#   - $LOGDIR/AGENT-ARCHIVED exists (forge's serve-holdsync.sh keeps it while the pool's Multica agent is archived)
#   - ~/poolreceipts/ARMED exists on any rank host
#   - a lock in HOLD_LOCKS (e.g. ~/work/gpu.lock) is held on any rank host by anything but the serve's own holder
#   - a container other than the serve runs on any rank host (a window or bench container), or a parked serve exists
#   - the serve's container runs an image other than production's (a dev arm under the serve's name)
#   - a window driver or a recipe start/stop script is running (SCRIPT_RE, RECIPE_RE in the recipe's directory)
#   - a rank host booted less than BOOT_HOLD_S (600 s) ago
#   - every rank's container is gone (a deliberate stop)
# A serve that runs but does not answer HEALTH_URL is NOT restarted (a long prompt saturating it looks the same); no
# answer for HUNG_ALERT_S (600) raises an alert only.
# OPTIONAL stray-container guard (STOP_STRAYS=1 in the config; qwen38*.conf only, OTS-1458): when the serve RUNS the
# production image and nothing at all marks a window (no ARMED, no held HOLD_LOCKS lock, no window/recipe script, no
# parked serve, past the boot hold) but another container runs, that is a build or bench started by hand beside
# production (OTS-790: `ssh spark6 docker run ...` for a STAGING build, which held ~5 GB more host memory than the
# old serve and took production down at the 2026-12-12 10:08Z reboot). The same stray list is seen on CONFIRM ticks in a
# row, the facts are gathered again, and only then each stray is `docker stop`ped (never rm), its name, image and
# command logged to $LOGDIR/stray-containers.log and an ALERT raised. A container a real window starts always
# comes with ARMED, the lock or its driver script first, so the pause above wins and it is never touched.
# Usage: serve-supervise.sh <config>          DRY_RUN=1: decides as above but only logs what it would do
# Env overrides: TICK, CONFIRM, MAX_RESTARTS, WINDOW_S, BACKOFF_S, HUNG_ALERT_S, BOOT_HOLD_S. See
# docs/notes/serve-supervision-glm-qwen-2026-12.md.
set -u
CONF=${1:?usage: serve-supervise.sh <config>}
# shellcheck source=/dev/null
. "$CONF"
: "${NAME:?} ${C:?} ${LOGDIR:?} ${HEALTH_URL:?} ${RESTART_CMD:?}"
RANK_HOSTS=("${RANK_HOSTS[@]:-}")       # rank i runs on RANK_HOSTS[i]; "" is this host
TICK=${TICK:-20}
CONFIRM=${CONFIRM:-2}
MAX_RESTARTS=${MAX_RESTARTS:-3}
WINDOW_S=${WINDOW_S:-3600}
HUNG_ALERT_S=${HUNG_ALERT_S:-600}
BOOT_HOLD_S=${BOOT_HOLD_S:-600}
RESTART_TIMEOUT=${RESTART_TIMEOUT:-2400}
read -ra DELAYS <<<"${BACKOFF_S:-0 120 600}"   # wait before restart 1, 2, 3 within the window
mkdir -p "$LOGDIR"

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(utc) $*"; }
status() { echo "$(utc) $*" > "$LOGDIR/supervise.status"; }
alert() {
  echo "$(utc) $(hostname) $NAME-supervise ALERT $*" >> "$LOGDIR/ALERTS.log"
  logger -t "$NAME-supervise" "ALERT $*" 2>/dev/null || true
  say "ALERT $*"
}
rssh() { ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "$@"; }

# Everything one rank host can tell about itself, as key=value lines. Runs here, or on a worker through `bash -s`
# (its command line there is just `bash -s`, so the pgrep patterns cannot match the probe itself).
cmdtail() { local c; c=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null); c=${c% }; (( ${#c} > 70 )) && c="...${c:${#c}-67}"; echo "${c// /_}"; }
facts() {
  local s others parked held f ino p cmd scripts d
  s=$(docker inspect -f '{{.State.Status}} {{.Config.Image}}' "$C" 2>/dev/null)
  if [[ -n "$s" ]]; then echo "state=${s%% *}"; echo "image=${s#* }"; else echo "state=missing"; echo "image=-"; fi
  others=$(docker ps --format '{{.Names}}' 2>/dev/null | grep -vxF "$C" | grep -Ev "${IGNORE_RE:-^$}" | paste -sd, -)
  echo "others=${others:--}"
  parked=$(docker ps -a --format '{{.Names}}' 2>/dev/null | awk -v c="$C." 'index($0, c) == 1' | paste -sd, -)
  echo "parked=${parked:--}"
  if [[ -e "$HOME/poolreceipts/ARMED" ]]; then echo armed=1; else echo armed=0; fi
  echo "uptime=$(cut -d. -f1 /proc/uptime)"
  held=""
  for f in ${HOLD_LOCKS:-}; do
    f="$HOME/$f"; [[ -e "$f" ]] || continue
    ino=$(stat -L -c %i "$f")
    for p in $(awk -v ino="$ino" '$2 != "->" { for (i = 3; i <= NF; i++) if ($i ~ ":" ino "$") print $(i - 1) }' \
               "${PROC_LOCKS:-/proc/locks}" | sort -u); do
      cmd=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-100)
      [[ -n "${PROD_HOLDER_RE:-}" && "$cmd" =~ $PROD_HOLDER_RE ]] && continue
      held+="${held:+;}${f#"$HOME"/}:pid$p:${cmd// /_}"
    done
  done
  echo "lockheld=${held:--}"
  scripts=""
  if [[ -n "${SCRIPT_RE:-}" ]]; then
    for p in $(pgrep -u "$(id -u)" -f "$SCRIPT_RE"); do
      [[ "$p" == "$$" || "$p" == "$BASHPID" ]] && continue
      scripts+="${scripts:+,}$p:$(cmdtail "$p")"
    done
  fi
  if [[ -n "${RECIPE_RE:-}" ]]; then
    for p in $(pgrep -u "$(id -u)" -f "$RECIPE_RE"); do
      for d in ${RECIPE_DIRS:-}; do
        [[ "$(readlink "/proc/$p/cwd" 2>/dev/null)" == "$(readlink -f "$HOME/$d")" ]] &&
          scripts+="${scripts:+,}$p:$(cmdtail "$p")"
      done
    done
  fi
  echo "scripts=${scripts:--}"
}
FACT_VARS=(C PROD_IMAGE IGNORE_RE HOLD_LOCKS PROD_HOLDER_RE SCRIPT_RE RECIPE_RE RECIPE_DIRS PROC_LOCKS)
gather() { # rank -> facts on stdout; "state=unknown" when the host cannot be reached
  local h=${RANK_HOSTS[$1]:-} out
  if [[ -z "$h" ]]; then ( facts ); return; fi
  out=$(rssh "$h" bash -s <<<"$(declare -p "${FACT_VARS[@]}" 2>/dev/null); $(declare -f cmdtail facts); facts" 2>/dev/null)
  if grep -q '^state=' <<<"$out"; then echo "$out"; else echo "state=unknown"; fi
}
fact() { sed -n "s/^$2=//p" <<<"$1" | head -1; }   # facts, key
on_rank() { local h=${RANK_HOSTS[$1]:-}; shift; if [[ -z "$h" ]]; then bash -c "$*"; else rssh "$h" "$*"; fi; }

snapshot() { # dir
  local d=$1 r host_cmd='free -m; echo; ps -eo rss,pid,user,etime,args --sort=-rss | head -12 | cut -c1-200; echo; journalctl -k -n 60 --no-pager 2>&1 | tail -60'
  mkdir -p "$d"
  for r in "${!RANK_HOSTS[@]}"; do
    { echo "== rank $r ${RANK_HOSTS[$r]:-$(hostname)}"; on_rank "$r" "docker inspect -f '{{json .State}}' $C"; } >> "$d/state.txt" 2>&1
    on_rank "$r" "docker logs --timestamps --tail 400 $C" > "$d/rank$r-tail.log" 2>&1
    on_rank "$r" "$host_cmd" > "$d/host-rank$r.txt" 2>&1
    [[ -n "${MEMGUARD_LOG:-}" ]] && on_rank "$r" "tail -40 $MEMGUARD_LOG" > "$d/memguard-rank$r.log" 2>&1
  done
  # where the recipe's stop.sh does not keep the log, keep the head's last SAVE_LOG_LINES lines before it is removed
  (( ${SAVE_LOG_LINES:-0} > 0 )) && docker logs --timestamps --tail "$SAVE_LOG_LINES" "$C" 2>&1 | gzip > "$d/rank0-log.gz"
  curl -s -m 5 "$HEALTH_URL" > "$d/health.json" 2>&1
}

# Stop every stray container, after one more look at every rank: still serving the production image and still no
# window marker, no script, no lock, and the same stray list. DRY_RUN only logs.
stop_strays() {
  local r f names n info img cmd at
  for r in "${!strays[@]}"; do
    f=$(gather "$r"); at="rank $r (${RANK_HOSTS[$r]:-$(hostname)})"
    if [[ "$(fact "$f" state)" != running || "$(fact "$f" image)" != "$PROD_IMAGE" || "$(fact "$f" armed)" != 0 || "$(fact "$f" lockheld)" != - \
          || "$(fact "$f" scripts)" != - || "$(fact "$f" parked)" != - || "$(fact "$f" others)" != "${strays[r]}" ]]; then
      say "stray stop on $at called off: the facts changed on the re-check"; continue
    fi
    names=${strays[r]}
    for n in ${names//,/ }; do
      info=$(on_rank "$r" "docker inspect -f '{{.Config.Image}}|{{json .Config.Entrypoint}} {{json .Config.Cmd}}' $n" 2>&1 | head -c 600)
      img=${info%%|*}; cmd=${info#*|}
      echo "$(utc) $(hostname) $at stopped stray container name=$n image=$img cmd=$cmd" >> "$LOGDIR/stray-containers.log"
      alert "stray container $n (image $img) beside the running $NAME serve on $at: ${DRY_RUN:+DRY_RUN, would }stop it; details in $LOGDIR/stray-containers.log"
      [[ -n "${DRY_RUN:-}" ]] || on_rank "$r" "docker stop $n" > /dev/null 2>&1
    done
  done
}

restarts=()      # epoch seconds of the restarts within WINDOW_S
stray_n=0 stray_seen="" bad=0 gave_up=0 last_note="" hung_since=0 hung_alerted=0
say "supervising $NAME ($C) on ${#RANK_HOSTS[@]} rank(s): ${RANK_HOSTS[*]:-here}; tick ${TICK}s, confirm ${CONFIRM}, max $MAX_RESTARTS restarts in ${WINDOW_S}s${DRY_RUN:+ (DRY_RUN)}"
trap 'say "stopping"; exit 0' TERM INT
note() { [[ "$1" == "$last_note" ]] || { say "$1"; status "$1"; last_note=$1; }; }
while :; do
  sleep "$TICK" & wait $!
  PROD_IMAGE=$(prod_image 2>/dev/null)
  why=""
  [[ -e "$LOGDIR/SUPERVISE-OFF" ]] && why="SUPERVISE-OFF present"
  [[ -z "$why" && -e "$LOGDIR/AGENT-ARCHIVED" ]] && why="pool agent archived ($(head -c 80 "$LOGDIR/AGENT-ARCHIVED"))"
  [[ -z "$why" && -z "$PROD_IMAGE" ]] && why="cannot read production's image (prod_image in $CONF)"
  states=() unknown=0 strays=()
  if [[ -z "$why" ]]; then
    for r in "${!RANK_HOSTS[@]}"; do
      f=$(gather "$r"); s=$(fact "$f" state); states[r]=$s
      [[ "$s" == unknown ]] && { unknown=1; continue; }
      at="rank $r (${RANK_HOSTS[$r]:-$(hostname)})"
      [[ "$(fact "$f" armed)" == 1 ]] && { why="poolreceipts/ARMED on $at"; break; }
      [[ "$(fact "$f" lockheld)" != - ]] && { why="lock held on $at: $(fact "$f" lockheld)"; break; }
      if [[ "$(fact "$f" others)" != - ]]; then
        if [[ "${STOP_STRAYS:-0}" == 1 && "$s" == running ]]; then strays[r]=$(fact "$f" others)   # judged below, with the rest of the facts
        else why="other container running on $at: $(fact "$f" others)"; break; fi
      fi
      [[ "$(fact "$f" parked)" != - ]] && { why="parked serve on $at: $(fact "$f" parked)"; break; }
      [[ "$s" != missing && "$(fact "$f" image)" != "$PROD_IMAGE" ]] && { why="$C on $at runs $(fact "$f" image), not production's $PROD_IMAGE"; break; }
      [[ "$(fact "$f" scripts)" != - ]] && { why="window or recipe script running on $at: $(fact "$f" scripts)"; break; }
      (( $(fact "$f" uptime) < BOOT_HOLD_S )) && { why="$at booted $(fact "$f" uptime)s ago (hold ${BOOT_HOLD_S}s)"; break; }
    done
  fi
  if [[ -n "$why" ]]; then note "paused: $why"; bad=0; hung_since=0; stray_n=0; stray_seen=""; continue; fi
  if (( ${#strays[@]} )); then
    stray_now=$(declare -p strays)
    if [[ "$stray_now" == "$stray_seen" ]]; then ((stray_n++)); else stray_n=1 stray_seen=$stray_now; fi
    note "stray container beside production: ${strays[*]} (seen $stray_n/$CONFIRM ticks)"
    if (( stray_n >= CONFIRM )); then stop_strays; stray_n=0 stray_seen=""; fi
    bad=0; continue
  fi
  stray_n=0 stray_seen=""

  # every rank's facts are in, and nothing holds the serve
  n_run=0 n_miss=0 n_dead=0
  for s in "${states[@]}"; do
    case $s in running) ((n_run++)) ;; missing) ((n_miss++)) ;; exited|dead) ((n_dead++)) ;; esac
  done
  verdict=transient
  if (( unknown )); then verdict=unknown
  elif (( n_miss == ${#RANK_HOSTS[@]} )); then verdict=off
  elif (( n_dead > 0 )); then verdict=down
  elif (( n_run > 0 && n_miss > 0 )); then verdict=down
  elif (( n_run == ${#RANK_HOSTS[@]} )); then verdict=ok
  fi
  if [[ "$verdict" == off ]]; then note "paused: every rank's $C is gone (a deliberate stop)"; bad=0; continue; fi
  h=""; [[ "$verdict" == ok ]] && h=$(curl -s -m 5 "$HEALTH_URL" 2>/dev/null)
  note "watching: ranks ${states[*]} verdict=$verdict"

  # an up serve that does not answer: alert only
  if [[ "$verdict" == ok && -z "$h" ]]; then
    (( hung_since )) || hung_since=$(date +%s)
    if (( ! hung_alerted && $(date +%s) - hung_since >= HUNG_ALERT_S )); then
      alert "every rank runs but $HEALTH_URL has not answered for ${HUNG_ALERT_S}s (not restarting: could be saturation)"
      hung_alerted=1
    fi
  else hung_since=0; hung_alerted=0; fi

  if [[ "$verdict" != down ]]; then
    bad=0
    if [[ "$verdict" == ok && -n "$h" ]] && (( gave_up )); then say "serve healthy again: restarts re-armed"; gave_up=0; restarts=(); fi
    continue
  fi
  (( ++bad < CONFIRM )) && continue
  # given up: stay down with no more restarts (and no more alerts) until a healthy tick re-arms us (see above)
  (( gave_up )) && continue

  now=$(date +%s)
  kept=(); for t in "${restarts[@]}"; do (( now - t < WINDOW_S )) && kept+=("$t"); done; restarts=("${kept[@]}")
  n=${#restarts[@]}
  if (( n >= MAX_RESTARTS )); then
    alert "$NAME DOWN (ranks ${states[*]}) and $n restarts in the last ${WINDOW_S}s: GAVE UP; restore by hand ($RESTART_HINT) and read $LOGDIR/incident-*"
    gave_up=1; status "GAVE UP after $n restarts in ${WINDOW_S}s"; continue
  fi
  if (( n > 0 )); then
    wait_s=${DELAYS[n]:-600}
    (( now - restarts[n-1] >= wait_s )) || continue
  fi

  inc="$LOGDIR/incident-$(date -u +%Y%m%dT%H%M%SZ)"
  alert "$NAME DOWN (ranks ${states[*]}): restart $((n + 1))/$MAX_RESTARTS of every rank; evidence in $inc"
  snapshot "$inc"
  restarts+=("$now")
  if [[ -n "${DRY_RUN:-}" ]]; then say "DRY_RUN: would run: $RESTART_CMD"; bad=0; continue; fi
  t0=$(date +%s)
  status "restarting (restart $((n + 1))/$MAX_RESTARTS)"
  # its own session, so a restart of this unit (KillMode=process) never cuts the recipe's start short
  timeout "$RESTART_TIMEOUT" setsid -w bash -c "$RESTART_CMD" > "$inc/restart.log" 2>&1 < /dev/null
  rc=$?
  if (( rc == 0 )); then alert "$NAME RESTORED after $(( $(date +%s) - t0 ))s (restart $((n + 1))/$MAX_RESTARTS); health: $(curl -s -m 5 "$HEALTH_URL" 2>/dev/null | head -c 80)"
  elif (( rc == 75 )); then
    unset 'restarts[-1]'
    alert "$NAME restart abandoned: a GPU window took the lock first (rc 75); see $inc/restart.log"
  else alert "restart $((n + 1))/$MAX_RESTARTS FAILED (rc=$rc after $(( $(date +%s) - t0 ))s); see $inc/restart.log"; fi
  bad=0; last_note=""
done
