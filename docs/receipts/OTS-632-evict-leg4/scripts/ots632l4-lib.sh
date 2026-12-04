#!/usr/bin/env bash
# ots632l4-lib.sh - helpers for the OTS-632 window (shape from ots610-lib.sh).
set -u
B=${B:-$HOME/work/ots632l4}
CN=qwen38-flash-next-tf
PROD_IMG=tensorfold-qwen38:ots295-head-45cf3f8c
IMG=tensorfold-qwen38:ots632l4-evict
URL=http://127.0.0.1:8080
OUT=$B/out
LOG=${LOG:-$B/window.log}
LOCK=$HOME/work/gpu.lock
GUARD=$B/in/knob_env_guard.py
mkdir -p "$OUT"
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
healthcode() { curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/health"; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
compute_apps() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ' '; }
memavail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
gpu() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' '; }
lock_holder() { awk -v ino=":$(stat -c %i "$LOCK") " '/FLOCK/ && index($0,ino) && $2 != "->" {print $5}' /proc/locks; }
lock_ok() {
  local want pid; want=$(cat "$B/window-lock.pid" 2>/dev/null); pid=$(lock_holder)
  [ -n "$want" ] && [ "$pid" = "$want" ] && return 0
  log "LOCK-FAILED: holder '${pid:-none}' expected '${want:-unknown}'"; return 1
}
clear_dstore() {
  docker run --rm -v "$HOME/.cache/tensorfold-qwen38:/cache-root" --entrypoint sh "$IMG" \
    -c 'for d in /cache-root/*/; do rm -rf "$d/kv" "$d/kvtier"; done' >> "$LOG" 2>&1 || true
}
stop_serve_logged() { # dir
  local d=$1 _ img
  running "$CN" && docker stop -t 90 "$CN" >> "$LOG" 2>&1
  for _ in $(seq 1 60); do running "$CN" || break; sleep 2; done
  docker logs "$CN" > "$d/server.log" 2>&1 || true
  if docker ps -a --format '{{.Names}}' | grep -qx "$CN"; then
    img=$(docker inspect -f '{{.Config.Image}}' "$CN" 2>/dev/null)
    if [ "$img" = "$PROD_IMG" ]; then log "STOP left the production container in place"; else docker rm -f "$CN" >> "$LOG" 2>&1; fi
  fi
}
# boot LABEL "ARM_ENV" [serve args...]: returns 0 only for rc 0, health 200 and an env that carries every override
boot() {
  local label=$1 armenv=$2 rc=0 d t0 t1 code; shift 2
  d=$OUT/$label; rm -rf "$d"; mkdir -p "$d"
  clear_dstore
  t0=$(date +%s.%N)
  ( set +u; export IMAGE="$IMG" ARM_ENV="$armenv"; exec "$B/ots632l4-start.sh" "$@" ) > "$d/boot.log" 2>&1 || rc=$?
  t1=$(date +%s.%N)
  awk -v a="$t0" -v b="$t1" 'BEGIN{printf "boot_s %.1f\n", b-a}' > "$d/boot_time.txt"
  code=$(healthcode)
  docker inspect "$CN" --format '{{.Config.Image}} {{.Image}}' > "$d/image-id.txt" 2>/dev/null || true
  docker inspect "$CN" --format '{{json .Config.Cmd}}' > "$d/cmd.json" 2>/dev/null || true
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$CN" 2>/dev/null | grep -E '^(TF_|TENSORFOLD_)' | sort > "$d/env.txt"
  echo "arm_env ${armenv:-none}" > "$d/arm.txt"
  log "BOOT $label rc $rc health $code $(cat "$d/boot_time.txt") arm_env '${armenv:-none}' gpu $(gpu) mem_avail $(memavail)"
  if [ -n "$armenv" ] && ! python3 "$GUARD" --env-file "$d/env.txt" --overrides "$armenv" >> "$LOG" 2>&1; then
    log "ENV-DROPPED $label: override never reached the container; failing"; return 1
  fi
  [ "$rc" = 0 ] && [ "$code" = 200 ] && return 0
  log "BOOT-FAILED $label :: $(tail -8 "$d/boot.log" | tr '\n' ' ' | cut -c1-1000)"; return 1
}
