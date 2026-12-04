#!/usr/bin/env bash
# ots632l4-restore.sh - OTS-632 window close on spark6: release the window flock (holder and its sleep
# child by exact pid/process group), restore production on tensorfold-qwen38:ots295-head-45cf3f8c
# (sha256:876322c4e871...), verify /health locally, then re-arm the production lock holder deferred on
# this script's own pid (`--after-pid $$`) so the RUNBOOK ordering check can prove the holder was born
# after the driver exited. The holder check itself is run from forge once this script has exited.
set -u
B=$HOME/work/ots632l4
LOG=$B/restore.log
LOCK=$HOME/work/gpu.lock
CN=qwen38-flash-next-tf
PROD_IMG=tensorfold-qwen38:ots295-head-45cf3f8c
PROD_SHA=sha256:876322c4e871fd300fbca8968e69e8c40a7e24c4760f6f1e057e15412b6aa1f3
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
healthcode() { curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8888/health; }

log "RESTORE start (OTS-632)"
docker ps --format '{{.Names}} {{.Image}} {{.Status}}' >> "$LOG" 2>&1 || true

# ---- 1. release the window lock by exact pid and process group
INODE=$(stat -c %i "$LOCK")
HP=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)
EXIT_T=$(date -Is)
if [ -n "${HP:-}" ]; then
  CMD=$(ps -o args= -p "$HP" 2>/dev/null)
  PGID=$(ps -o pgid= -p "$HP" 2>/dev/null | tr -d ' ')
  case "$CMD" in
    *ots632l4-window-lock*|*flock*sleep*)
      log "RESTORE releasing window holder pid $HP pgid ${PGID:-none} ($CMD)"
      if [ -n "${PGID:-}" ] && [ "$PGID" != "$(ps -o pgid= -p $$ | tr -d ' ')" ]; then
        kill -TERM "-$PGID" 2>/dev/null || kill -TERM "$HP" 2>/dev/null
      else
        kill -TERM "$HP" 2>/dev/null
      fi ;;
    *) log "RESTORE holder $HP is not the window flock ($CMD); leaving it" ;;
  esac
fi
for i in $(seq 1 60); do
  awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) {found=1} END{exit !found}' /proc/locks || break
  sleep 1
done
log "RESTORE lock after release: '$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks | tr '\n' ';')'"

# ---- 2. remove any leftover arm container and clear the dev KV stores
if docker ps -a --format '{{.Names}}' | grep -qx "$CN"; then
  IMG=$(docker inspect -f '{{.Config.Image}}' "$CN" 2>/dev/null)
  log "RESTORE removing leftover container $CN image $IMG"
  docker stop -t 60 "$CN" >> "$LOG" 2>&1 || true
  docker logs "$CN" > "$B/out/final-container.log" 2>&1 || true
  docker rm -f "$CN" >> "$LOG" 2>&1 || true
fi
docker run --rm -v "$HOME/.cache/tensorfold-qwen38:/cache-root" --entrypoint sh "$PROD_IMG" \
  -c 'for d in /cache-root/*/; do rm -rf "$d/kv" "$d/kvtier"; done' >> "$LOG" 2>&1 || true

# ---- 3. restore production
timeout 1800 bash "$HOME/qwen6-start-prod.sh" > "$B/restore-launcher.log" 2>&1
rc=$?
log "RESTORE launcher rc $rc health $(healthcode)"
docker inspect -f '{{.Config.Image}} {{.Image}} {{.State.Running}} {{.State.StartedAt}}' "$CN" >> "$LOG" 2>&1 || true
for i in $(seq 1 60); do [ "$(healthcode)" = 200 ] && break; sleep 5; done
log "RESTORE health local $(healthcode)"
IMG=$(docker inspect -f '{{.Image}}' "$CN" 2>/dev/null)
log "RESTORE image $IMG expected $PROD_SHA $([ "$IMG" = "$PROD_SHA" ] && echo MATCH || echo MISMATCH)"

# ---- 4. hand off or re-arm
OLD=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)
OLDCMD=$(ps -o args= -p "${OLD:-0}" 2>/dev/null | cut -c1-120)
log "RESTORE holder before handoff: '${OLD:-none}' ($OLDCMD)"
case "$OLDCMD" in
  *qwen6-*-window-lock*)
    log "RESTORE handed to another window at $(date -Is) holder $OLD ($OLDCMD); no re-arm against it"
    echo "handed $OLD $(date -Is) $OLDCMD" > "$B/handoff.txt" ;;
  *)
    if [ -n "${OLD:-}" ]; then
      case "$OLDCMD" in
        *qwen6-gpu-lock-holder*) kill -TERM "$OLD" 2>/dev/null && log "RESTORE released launcher holder $OLD" ;;
        *) log "RESTORE holder $OLD is not a lock holder; leaving it" ;;
      esac
    fi
    for i in $(seq 1 60); do
      awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) {found=1} END{exit !found}' /proc/locks || break
      sleep 1
    done
    bash "$HOME/work/tools/arm-gpu-lock-holder.sh" --after-pid $$ "$LOCK" "$CN" >> "$LOG" 2>&1
    log "RESTORE arm rc $? :: $(tail -3 "$LOG" | tr '\n' '|' | cut -c1-400)" ;;
esac

date -Is > "$B/restore-exit-time"
log "RESTORE-DONE driver_exit $(cat "$B/restore-exit-time") health $(healthcode)"
