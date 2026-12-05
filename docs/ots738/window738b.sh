#!/usr/bin/env bash
# window738.sh - OTS-738 (from the OTS-565/674 window.sh) spark6 window, self-closing: open (capture production's identity, flock ~/work/gpu.lock, stop
# production, hold), run leg.sh, then ALWAYS restore production (~/qwen6-start-prod.sh on ots295-head-45cf3f8c) with
# its qwen6-gpu-lock-holder, verify /health on loopback and the box IP, prod.env against the live container with the
# production image pin, the holder's ordering, write WINDOW738-DONE. A hard end (HARD_END_S, default 7500 s from the
# production stop) kills the leg and the window still restores. Nothing merges from this leg.
set -u
B=$HOME/work/ots738b
LOG=$B/window738.log
LOCK=$HOME/work/gpu.lock
CN=qwen38-flash-next-tf
PROD_IMG=$(docker inspect qwen38-flash-next-tf --format "{{.Config.Image}}" 2>/dev/null || echo tensorfold-qwen38:ots295-head-45cf3f8c)
BOX_IP=192.168.99.16
HARD_END_S=${HARD_END_S:-9300}
LEG_BUDGET_S=${LEG_BUDGET_S:-8200}
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
lockpid() { awk -v ino=":$1 " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks; }
rm -f "$B/WINDOW738-DONE" "$B/leg738b.rc"

# ---- open
log "OPEN start"
INODE=$(stat -c %i "$LOCK")
if pgrep -f "[q]wen-zig-prod/start.sh|[.]/start.sh restart|[q]wen6-start" >/dev/null; then
  log "OPEN FAILED: launcher running"; echo fail-open > "$B/WINDOW738-DONE"; exit 1
fi
# The lock may be held by production's own holder (expected while production serves) and by nothing else. A window
# holder or any other process means spark6 is not ours: abort rather than stop someone else's arm.
CUR=$(lockpid "$INODE")
if [ -n "${CUR:-}" ]; then
  case "$(ps -o args= -p "$CUR" 2>/dev/null)" in
    *qwen6-gpu-lock-holder*) log "OPEN lock held by production's holder $CUR (expected)" ;;
    *) log "OPEN FAILED: gpu.lock held by $CUR [$(ps -o args= -p "$CUR" 2>/dev/null | cut -c1-100)]"
       echo lock-held > "$B/WINDOW738-DONE"; exit 1 ;;
  esac
fi
others=$(docker ps --format '{{.Names}}' | grep -vx "$CN" | tr '\n' ' ')
if [ -n "$others" ]; then
  log "OPEN FAILED: other containers running: $others"; echo other-containers > "$B/WINDOW738-DONE"; exit 1
fi
mkdir -p "$B/out/phase0" "$B/in"
docker inspect "$CN" --format '{{.Config.Image}} {{.Image}}' > "$B/out/phase0/live-image.txt" 2>/dev/null
docker inspect "$CN" --format '{{json .Config.Cmd}}' > "$B/out/phase0/live-cmd.json" 2>/dev/null
docker inspect "$CN" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null \
  | grep -E '^(TF_|TENSORFOLD_)' | sort > "$B/out/phase0/live-env.txt"
curl -s --max-time 10 http://127.0.0.1:8888/health > "$B/out/phase0/live-health.json" 2>/dev/null
docker ps --format '{{.Names}} {{.Image}} {{.Status}}' > "$B/out/phase0/live-ps.txt" 2>/dev/null
log "OPEN live [$(cat "$B/out/phase0/live-image.txt" 2>/dev/null)] health $(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8888/health) env_names $(wc -l < "$B/out/phase0/live-env.txt")"

timeout 180 bash -c "cd $HOME/qwen-zig-prod && ./stop.sh" >> "$LOG" 2>&1
log "OPEN production stop rc $?"
STOP_EPOCH=$(date +%s)
for i in $(seq 1 90); do docker inspect -f '{{.State.Running}}' "$CN" >/dev/null 2>&1 || break; sleep 2; done
INODE=$(stat -c %i "$LOCK")
for i in $(seq 1 120); do [ -z "$(lockpid "$INODE")" ] && break; sleep 1; done
setsid nohup bash -c "exec -a qwen6-ots738b-window-lock flock -o /home/adam/work/gpu.lock sleep $((HARD_END_S + 600))" \
  >/dev/null 2>&1 < /dev/null &
sleep 2
HP=$(lockpid "$INODE")
log "OPEN holder ${HP:-none} [$(ps -o args= -p "${HP:-0}" 2>/dev/null | cut -c1-90)] lock [$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks | tr '\n' ';')]"

# ---- leg
log "LEG start (budget ${LEG_BUDGET_S}s, hard end ${HARD_END_S}s)"
LEG_BUDGET_S=$LEG_BUDGET_S bash "$B/leg738b.sh" > "$B/leg738b.nohup" 2>&1 &
LEGPID=$!
while kill -0 "$LEGPID" 2>/dev/null; do
  if [ $(( $(date +%s) - STOP_EPOCH )) -ge "$HARD_END_S" ]; then
    log "HARD-END reached (${HARD_END_S}s); killing leg $LEGPID"
    kill -TERM "$LEGPID" 2>/dev/null; sleep 5; kill -KILL "$LEGPID" 2>/dev/null
    echo hard-end > "$B/leg738b.rc"; break
  fi
  sleep 30
done
wait "$LEGPID" 2>/dev/null; rc=$?
[ -f "$B/leg738b.rc" ] || echo "$rc" > "$B/leg738b.rc"
log "LEG finished rc $(cat "$B/leg738b.rc") done-line $(grep -c OTS738B-LEG-DONE "$B/out/leg.log" 2>/dev/null || echo 0)"

# ---- restore (OTS-537/OTS-551 shape, with the holder ordering proved rather than re-armed)
log "RESTORE start"
docker ps --format '{{.Names}} {{.Image}} {{.Status}}' >> "$LOG" 2>&1 || true
if docker ps -a --format '{{.Names}}' | grep -qx "$CN"; then
  timeout 120 bash -c "cd $HOME/qwen-zig-prod && ./stop.sh" >> "$LOG" 2>&1 || true
  docker rm -f "$CN" >> "$LOG" 2>&1 || true
fi
# Every qwen6-gpu-lock-holder alive now (holder or waiter) is stale: the window still holds the lock, so none of them
# can be production's. Kill them while it is still held, so the launcher's own holder below is the only one and its
# start time is unambiguously after the release (a queued waiter that grabs the lock in the release's own second
# makes check-gpu-lock-holder.sh's ordering test read backwards; OTS-551's restore tripped exactly that).
for p in $(pgrep -f '[q]wen6-gpu-lock-holder'); do
  kill -TERM "$p" 2>/dev/null && log "RESTORE cleared holder/waiter $p [$(ps -o args= -p "$p" 2>/dev/null | cut -c1-70)]"
done
HP=$(lockpid "$INODE")
if [ -n "${HP:-}" ]; then
  case "$(ps -o args= -p "$HP" 2>/dev/null)" in
    *ots738b-window-lock*|*flock*sleep*)
      PGID=$(ps -o pgid= -p "$HP" | tr -d ' ')
      if [ -n "$PGID" ] && [ "$PGID" != "$(ps -o pgid= -p $$ | tr -d ' ')" ]; then kill -TERM "-$PGID" 2>/dev/null
      else kill -TERM "$HP" 2>/dev/null; fi
      log "RESTORE released window holder $HP pgid ${PGID:-none}" ;;
    *) log "RESTORE holder $HP is not the window flock; leaving it" ;;
  esac
fi
EXIT_T=$(date -Is)
for i in $(seq 1 60); do [ -z "$(awk -v ino=":$INODE " 'index($0,ino)' /proc/locks)" ] && break; sleep 1; done
log "RESTORE lock after release: [$(awk -v ino=":$INODE " 'index($0,ino)' /proc/locks | tr '\n' ';')] driver exit $EXIT_T"
sleep 2   # the launcher's holder must start strictly after $EXIT_T
timeout 1800 bash "$HOME/qwen6-start-prod.sh" > "$B/restore738-launcher.log" 2>&1
log "RESTORE launcher rc $?"
sleep 10
log "RESTORE health local $(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8888/health) own-ip $(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://$BOX_IP:8888/health) image [$(docker inspect -f '{{.Image}}' "$CN" 2>/dev/null)]"
mkdir -p "$B/out/restored"
docker inspect "$CN" > "$B/out/restored/prod-inspect.json" 2>/dev/null || true
docker inspect "$CN" --format '{{.Config.Image}} {{.Image}}' > "$B/out/restored/image.txt" 2>/dev/null || true
curl -s --max-time 10 http://127.0.0.1:8888/health > "$B/out/restored/health.json" 2>/dev/null || true
python3 "$B/in/check-prod-env.py" --prod "$B/in/prod.env" --inspect "$B/out/restored/prod-inspect.json" \
  --expect-image "$PROD_IMG" > "$B/out/restored/envcheck.txt" 2>&1
log "RESTORED envcheck rc $? :: $(tail -1 "$B/out/restored/envcheck.txt" 2>/dev/null)"
bash "$HOME/work/tools/check-gpu-lock-holder.sh" "$LOCK" "$EXIT_T" >> "$LOG" 2>&1
hcheck=$?
log "RESTORE holder check rc $hcheck: $(grep -E 'PASS:|FAIL:' "$LOG" | tail -1) holder [$(lockpid "$INODE")] lstart [$(ps -o lstart= -p "$(lockpid "$INODE")" 2>/dev/null)] raw [$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks | tr '\n' ';')]"
log "RESTORE-DONE"
echo done > "$B/WINDOW738-DONE"
