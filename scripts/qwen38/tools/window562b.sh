#!/usr/bin/env bash
# window.sh - spark6 window for OTS-562: fp8-KV task-level quality eval arms (docs/FP8-KV-QUALITY-EVAL.md), ONE restore at the end.
# Lock order: read the gpu.lock holder first and refuse anything that is not the production holder; stop
# production only then, and take flock on gpu.lock (fd 3, the OTS-392 driver shape) immediately as it frees.
# Restore: kill every qwen6-gpu-lock-holder this window's boots armed, release the lock, start production on the
# production image, health 200 + a chat completion, arm the deferred holder with --after-pid $$, write WINDOW-EXIT.
set -u
B=$HOME/work/ots562; LOG=$B/window.log; LOCK=$HOME/work/gpu.lock; CN=qwen38-flash-next-tf
IMG_SVC=tensorfold-qwen38:ots295-head-45cf3f8c
CACHE=$HOME/.cache/tensorfold-qwen38/4144696f21e3
URL=http://127.0.0.1:8888
HARD_END_S=${HARD_END_S:-13000}
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
mkdir -p "$B/out"; rm -f "$B/WINDOW-DONE" "$B/WINDOW-EXIT"
log "OPEN start $(date -Is)"
if pgrep -f "[q]wen-zig-prod/start.sh|[.]/start.sh restart|[q]wen6-start" >/dev/null; then
  log "OPEN FAILED: a launcher is running"; echo fail-open > "$B/WINDOW-DONE"; exit 1
fi
INODE0=$(stat -c %i "$LOCK")
H0=$(awk -v ino=":$INODE0 " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)
W0=$(awk -v ino=":$INODE0 " '/FLOCK/ && index($0,ino) && $2 == "->" {print $6}' /proc/locks)
log "OPEN gpu.lock inode $INODE0 holder '${H0:-none}' waiters '${W0:-none}'"
if [ -n "${W0:-}" ]; then log "OPEN REFUSED: a waiter is already queued on gpu.lock"; echo refused > "$B/WINDOW-DONE"; exit 1; fi
if [ -n "${H0:-}" ]; then
  case "$(ps -o args= -p "$H0" 2>/dev/null)" in
    *qwen6-gpu-lock-holder*) log "OPEN holder $H0 is the production holder (ours to stop)" ;;
    *window-lock*) log "OPEN REFUSED: another window holds gpu.lock (pid $H0)"; echo refused > "$B/WINDOW-DONE"; exit 1 ;;
    *) log "OPEN REFUSED: unknown gpu.lock holder pid $H0"; echo refused > "$B/WINDOW-DONE"; exit 1 ;;
  esac
fi
if docker ps -a --format '{{.Names}}' | grep -qx "$CN"; then
  IMGNOW=$(docker inspect -f '{{.Config.Image}}' "$CN" 2>/dev/null)
  if [ "$IMGNOW" != "$IMG_SVC" ]; then
    log "OPEN REFUSED: $CN runs $IMGNOW, not the production image $IMG_SVC"; echo refused > "$B/WINDOW-DONE"; exit 1
  fi
fi
timeout 180 bash -c "cd $HOME/qwen-zig-prod && ./stop.sh" >> "$LOG" 2>&1
log "OPEN production stop rc $?"
STOP_EPOCH=$(date +%s)
for i in $(seq 1 90); do docker inspect -f '{{.State.Running}}' "$CN" >/dev/null 2>&1 || break; sleep 2; done
INODE=$(stat -c %i "$LOCK")
for i in $(seq 1 180); do [ -z "$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)" ] && break; sleep 1; done
exec 3>"$LOCK"
flock -w 180 -o 3 || { log "OPEN FAILED: gpu.lock not free within 180s after stopping production"; echo fail-lock > "$B/WINDOW-DONE"; exit 1; }
HP=$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks)
log "OPEN window lock held by pid ${HP:-none} (driver $$) inode $INODE"
log "OPEN compute apps '$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')' mem $(free -g | awk '/Mem:/{print "avail="$7}')"
log "OPEN-DONE"

# ---- arms (spec order: M8, P8, Mb, then Pb only if 1-3 finished within 2 h 30 min of taking the lock) --------
LOCK_EPOCH=$(date +%s)
IMG_CTL=tensorfold-qwen38:ots79-ctl
MAN=$B/fp8kv_eval/manifest.jsonl
imgfor() { case "$1" in P8|Pb) echo "$IMG_SVC";; *) echo "$IMG_CTL";; esac; }
kvfor() { case "$1" in Mb|Pb) echo bf16;; *) echo fp8;; esac; }
launcherfor() { case "$1" in P8|Pb) echo "$HOME/qwen6-start-prod.sh";; *) echo "$HOME/work/ots79b/prodtier-new.sh";; esac; }
boxfor() { case "$1" in M8) echo 3900;; *) echo 3600;; esac; }   # hard timebox, seconds, boot included
stop_serve() {
  ( cd "$HOME/qwen-zig-prod" && timeout 180 ./stop.sh ) >> "$LOG" 2>&1 || true
  for i in $(seq 1 90); do docker inspect -f '{{.State.Running}}' "$CN" >/dev/null 2>&1 || break; sleep 2; done
}
preboot_wait() { # other agents' zig/nvcc builds on this box shrank the CUDA memory budget under three boots (OTS-562 windows 1-2): wait for quiet
  local i av
  for i in $(seq 1 60); do
    av=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if ! pgrep -f '[z]ig build|[c]icc|[n]vcc' >/dev/null && [ "$av" -ge 70 ]; then log "PREBOOT quiet: MemAvailable ${av} GiB, no zig/nvcc build"; return 0; fi
    [ $((i % 6)) = 1 ] && log "PREBOOT waiting: MemAvailable ${av} GiB, builds: $(pgrep -fc '[z]ig build|[c]icc|[n]vcc')"
    sleep 10
  done
  log "PREBOOT gave up after 10 min: MemAvailable ${av} GiB, builds: $(pgrep -fc '[z]ig build|[c]icc|[n]vcc')"
}
run_arm() { # $1 arm ; $2 PARALLEL
  local arm=$1 par=$2 img kv launch d t0 hc box
  img=$(imgfor "$arm"); kv=$(kvfor "$arm"); launch=$(launcherfor "$arm"); box=$(boxfor "$arm")
  d=$B/out/$arm; rm -rf "$d"; mkdir -p "$d"; t0=$(date +%s)
  log "ARM $arm image $img kv $kv parallel $par launcher $launch"
  docker run --rm -v "$CACHE":/cache --entrypoint sh "$IMG_SVC" -c 'rm -rf /cache/kv /cache/kvtier' >> "$LOG" 2>&1 || true
  preboot_wait
  ( export IMAGE="$img" HOST=127.0.0.1 VISION=0 PARALLEL=$par KV_DTYPE="$kv" LOCK_HOLDER=0; [ -n "${CTX:-}" ] && export CONTEXT="$CTX"; timeout 2400 bash "$launch" ) > "$d/boot.log" 2>&1
  local rc=$?
  hc=000; for i in $(seq 1 60); do hc=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/health"); [ "$hc" = 200 ] && break; sleep 3; done
  grep -aE 'streams at once|fp8 KV|bf16 KV|kv-cache|kv-dtype|Loaded in|error|refus' "$d/boot.log" | cut -c1-300 > "$d/plan.txt" 2>/dev/null || true
  if [ "$rc" != 0 ] || [ "$hc" != 200 ]; then log "ARM $arm BOOT FAILED rc $rc health $hc [$(tail -3 "$d/boot.log" | tr '\n' ' ' | cut -c1-300)]"; stop_serve; echo boot-failed > "$d/FAILED"; return 1; fi
  if [ "$(docker inspect -f '{{.Config.Image}}' "$CN")" != "$img" ]; then log "ARM $arm CONTAMINATED"; stop_serve; echo contaminated > "$d/FAILED"; return 1; fi
  if [ -n "${CTX:-}" ] && ! grep -aq "${CTX}-token window" "$d/plan.txt"; then log "ARM $arm PLAN LINE does not show ${CTX}-token window"; stop_serve; echo ctx-mismatch > "$d/FAILED"; return 1; fi
  if ! grep -aq "$kv KV" "$d/plan.txt"; then log "ARM $arm PLAN LINE does not show $kv KV cache"; stop_serve; echo kv-mismatch > "$d/FAILED"; return 1; fi
  docker inspect "$CN" --format '{{.Config.Image}} {{.Image}}' > "$d/image.txt"
  docker inspect "$CN" --format '{{json .Config.Cmd}} {{json .Config.Env}}' > "$d/cmd-env.json" 2>/dev/null || true
  docker exec "$CN" sha256sum /opt/tensorfold/native/bin/tensorfold-native > "$d/binary.txt" 2>&1 || true
  log "ARM $arm up, boot wall $(( $(date +%s)-t0 ))s; plan [$(tr '\n' '|' < "$d/plan.txt" | cut -c1-300)]"
  local left=$(( box - ($(date +%s)-t0) ))
  timeout -k 30 "$left" python3 "$B/fp8kv_eval/run_arm.py" --manifest "$MAN" --out "$d/raw.jsonl" --probe30k > "$d/run.log" 2>&1
  log "ARM $arm main pass rc $? [$(tail -1 "$d/run.log")] rows $(wc -l < "$d/raw.jsonl" 2>/dev/null)"
  if [ "$arm" = M8 ]; then  # determinism re-run: first 100 manifest items, same arm, same boot
    left=$(( box - ($(date +%s)-t0) ))
    if [ "$left" -gt 120 ]; then
      timeout -k 30 "$left" python3 "$B/fp8kv_eval/run_arm.py" --manifest "$MAN" --out "$d/rerun.jsonl" --first 100 > "$d/rerun.log" 2>&1
      log "ARM M8 rerun rc $? rows $(wc -l < "$d/rerun.jsonl" 2>/dev/null)"
    else log "ARM M8 rerun skipped: timebox"; fi
  fi
  stop_serve
  log "ARM $arm done wall $(( $(date +%s)-t0 ))s"
  return 0
}
log "PREFLIGHT manifest sha256 $(sha256sum "$MAN" | cut -d' ' -f1)"
ARMS=${1:-"M8 P8 Mb"}; CTX=${2:-}   # arg 2: --context override (MD 08:0xZ: Mb alone at 196608 so --parallel 4 fits)   # arg 1 re-runs named arms only (a second window after a failed boot)
for arm in $ARMS; do
  if [ $(( $(date +%s) - LOCK_EPOCH )) -ge "$HARD_END_S" ]; then log "HARD END before $arm; skipped"; continue; fi
  par=6; [ "$arm" = Mb ] && par=4   # ctl bf16 KV needs 47.36 GiB at --parallel 6 and does not fit (window 1, OTS-543): 4, named in the receipt
  run_arm "$arm" "$par"
  if [ "$arm" = Mb ] && [ -f "$B/out/Mb/FAILED" ]; then   # OTS-543: ctl bf16 KV did not boot at --parallel 6; retry once at 4 and say so
    log "ARM Mb retry at --parallel 4 (OTS-543 Cb-p4 precedent); this is a shape deviation to be named in the receipt"
    mv "$B/out/Mb" "$B/out/Mb.p6-failed"; run_arm Mb 4
  fi
done
if [ -z "${1:-}" ] && [ $(( $(date +%s) - LOCK_EPOCH )) -le 9000 ] && [ $(( $(date +%s) - LOCK_EPOCH )) -lt "$HARD_END_S" ]; then run_arm Pb 6; else log "Pb skipped: arms 1-3 took $(( $(date +%s) - LOCK_EPOCH ))s > 9000s"; fi
log "ARMS-DONE"
echo "$(date -Is)" > "$B/ARMS-DONE"

# ---- restore (once) ----------------------------------------------------------------------------------------
log "RESTORE start"
docker ps --format '{{.Names}} {{.Image}} {{.Status}}' >> "$LOG" 2>&1 || true
if docker ps -a --format '{{.Names}}' | grep -qx "$CN"; then
  timeout 120 bash -c "cd $HOME/qwen-zig-prod && ./stop.sh" >> "$LOG" 2>&1 || true
  docker rm -f "$CN" >> "$LOG" 2>&1 || true
fi
docker run --rm -v "$CACHE":/cache --entrypoint sh "$IMG_SVC" -c 'rm -rf /cache/kv /cache/kvtier' >> "$LOG" 2>&1 || true
# every boot with LOCK_HOLDER=0 armed a deferred holder; kill them all before the lock is released so none
# can become the holder by accident. Kill by exact pid, never by pattern.
for p in $(pgrep -f 'qwen6-gpu-lock-holder'); do
  [ "$p" = "$$" ] && continue
  log "RESTORE kill boot-armed holder pid $p [$(ps -o args= -p "$p" 2>/dev/null | cut -c1-100)]"
  kill -TERM "$p" 2>/dev/null || true
done
sleep 3
for p in $(pgrep -f 'qwen6-gpu-lock-holder'); do log "RESTORE holder still alive pid $p, killing"; kill -KILL "$p" 2>/dev/null || true; done
rm -f "$HOME/work/gpu-lock-holder-gpu.lock.pid"
flock -u 3; exec 3>&-
for i in $(seq 1 60); do [ -z "$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks)" ] && break; sleep 1; done
log "RESTORE window lock released; lock lines '$(awk -v ino=":$INODE " '/FLOCK/ && index($0,ino)' /proc/locks | tr '\n' ';')'"
timeout 1800 env LOCK_HOLDER=0 bash "$HOME/qwen6-start-prod.sh" > "$B/restore-launcher.log" 2>&1
log "RESTORE launcher rc $?"
HC=000
for i in $(seq 1 180); do HC=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/health"); [ "$HC" = 200 ] && break; sleep 5; done
log "RESTORE health $HC image $(docker inspect -f '{{.Config.Image}}' "$CN" 2>/dev/null) running $(docker inspect -f '{{.State.Running}}' "$CN" 2>/dev/null)"
curl -s -m 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","stream":false,"max_tokens":16,"messages":[{"role":"user","content":"Reply with the single word ready."}]}' \
  > "$B/restore-chat.json" 2>> "$LOG"
log "RESTORE chat $(head -c 200 "$B/restore-chat.json")"
# the launcher arms its own deferred holder (LOCK_HOLDER=0); kill it, then arm the real one born after this driver
for p in $(pgrep -f 'qwen6-gpu-lock-holder'); do
  [ "$p" = "$$" ] && continue
  log "RESTORE kill launcher-armed holder pid $p [$(ps -o args= -p "$p" 2>/dev/null | cut -c1-100)]"
  kill -TERM "$p" 2>/dev/null || true
done
sleep 3
rm -f "$HOME/work/gpu-lock-holder-gpu.lock.pid"
bash "$HOME/work/tools/arm-gpu-lock-holder.sh" --after-pid $$ "$LOCK" "$CN" >> "$B/restore.log" 2>&1
log "RESTORE arm-holder rc $? [$(tail -2 "$B/restore.log" | tr '\n' ' ' | cut -c1-300)]"
log "RESTORE-DONE"
date -Is > "$B/WINDOW-EXIT"
sleep 3
echo done > "$B/WINDOW-DONE"
