#!/usr/bin/env bash
# ots632l4-open.sh - OTS-632 leg4 window open on spark6: stop production, wait for its lock holder to exit,
# take ~/work/gpu.lock with one pid (`flock -o`, no child inherits the fd), and record the holder pid
# and process group so the restore can kill the holder *and* its `sleep` child by exact pid.
set -u
B=$HOME/work/ots632l4
LOG=$B/window.log
LOCK=$HOME/work/gpu.lock
CN=qwen38-flash-next-tf
mkdir -p "$B"
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

log "OPEN start"
if pgrep -f "[q]wen-zig-prod/start.sh|[.]/start.sh restart|[q]wen6-start" >/dev/null; then
  log "OPEN FAILED: a start.sh or launcher is running: $(pgrep -af '[q]wen-zig-prod/start.sh|[.]/start.sh restart|[q]wen6-start' | tr '\n' '|')"
  exit 1
fi
if pgrep -f "[o]ts549/window.sh|[o]ts610-(driver|chain|restore)|[o]ts609-(driver|chain|restore)" >/dev/null; then
  log "OPEN FAILED: another window/leg/driver process is running: $(pgrep -af '[o]ts549/window.sh|[o]ts610-(driver|chain|restore)|[o]ts609-(driver|chain|restore)' | tr '\n' '|')"
  exit 1
fi
INODE=$(stat -c %i "$LOCK")
log "OPEN lock before: '$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks | tr '\n' ';')'"
HOLDERS=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)
WAITERS=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 == "->" {print $6}' /proc/locks)
[ -z "$WAITERS" ] || { log "OPEN FAILED: gpu.lock has waiters '$WAITERS'"; exit 1; }
for H in $HOLDERS; do
  case "$(ps -o args= -p "$H" 2>/dev/null)" in
    *qwen6-gpu-lock-holder*) log "OPEN production holder $H (holding) - stopping production first" ;;
    *) log "OPEN FAILED: foreign lock holder $H ($(ps -o args= -p "$H" 2>/dev/null))"; exit 1 ;;
  esac
done

timeout 180 bash -c "cd $HOME/qwen-zig-prod && ./stop.sh" >> "$LOG" 2>&1
log "OPEN production stop rc $?"
for i in $(seq 1 90); do docker inspect -f '{{.State.Running}}' "$CN" >/dev/null 2>&1 || break; sleep 2; done
for i in $(seq 1 120); do
  held=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)
  [ -z "$held" ] && break; sleep 1
done
log "OPEN lock free: '$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks | tr '\n' ';')'"
if [ -n "$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks)" ]; then
  log "OPEN FAILED: gpu.lock still held after the production holder should have exited"
  exit 1
fi

setsid nohup bash -c 'exec -a qwen6-ots632l4-window-lock flock -o /home/adam/work/gpu.lock sleep 14400' >/dev/null 2>&1 < /dev/null &
sleep 2
HP=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)
W=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 == "->" {print $6}' /proc/locks)
PGID=$(ps -o pgid= -p "${HP:-0}" 2>/dev/null | tr -d ' ')
echo "${HP:-}" > "$B/window-lock.pid"
echo "${PGID:-}" > "$B/window-lock.pgid"
log "OPEN window lock holder pid ${HP:-none} pgid ${PGID:-none} waiters '${W:-none}' cmd $(ps -o args= -p "${HP:-0}" 2>/dev/null)"
log "OPEN health after stop $(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8888/health)"
log "OPEN compute apps '$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')'"
log "OPEN mem $(free -g | awk '/Mem:/{print "total="$2" used="$3" avail="$7}')"
date -u +%FT%TZ > "$B/window-start"
log "OPEN-DONE"
