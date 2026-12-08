#!/usr/bin/env bash
# start.sh - start (or stop) the Qwen3.8 Flash Next serve on spark6 from STOCK UPSTREAM TensorFold
# (box copy: ~/upstream-serve/start.sh; source: scripts/qwen38/upstream-serve/start.sh, synced from here).
#
# Image: tensorfold-qwen38:up-1bf3aca1-p4 = upstream main 1bf3aca19f8ede14d901bffb9c42db0032e6accc plus the two
# items stock upstream needs to serve production's checkpoint at production's shape (OTS-1111, branch
# port/ots-1111-int4-load-kv8): the INT4-AutoRound (AutoGPTQ v1) load path and fp8 attention caches. No other
# patch: no speed levers. Built by the recipe's own scripts/prepare.sh with an empty patch set on spark6
# (~/work/ots1111-recipe, its patches/ emptied; nothing of ~/qwen-zig or ~/qwen-zig-prod was touched).
#
# argv is upstream's own at production's shape: INT4-AutoRound checkpoint (the snapshot already in spark6's HF
# cache), --context 262144 --parallel 6 --kv-cache fp8, vision on with --vision-image-tokens 16384 (the p4 head raises checkLimits and the tower's max_patches to a 16384-token image), MTP drafts
# on (upstream's own defaults: TF_FLASHNEXT_DRAFTS 6, no --no-drafts), the served model name, container name
# and port production answers on, so the router's qwen3.8-local and sparkDash need no change. The environment
# is upstream.env: only the two TENSORFOLD_ names upstream reads at production's values (upstream's table,
# zig/src/platform/environment.zig); every TF_FLASHNEXT_* name production's launcher set is dropped - upstream
# does not read them - and the engine's own defaults stand instead.
#
# fp8 KV is lossy by design (the codes widen to bf16 exactly inside attention, so replies differ from a bf16
# cache's); production ran fp8 KV too, so this is the same served format, not a new one.
#
# Stop: ./start.sh stop (docker stop + rm by name; the recipe's own stop.sh does the same for its container
# name, which is this one). Restart: ./start.sh restart stops, boots and returns only once the serve answers
# /health (so a caller never layers a second docker run on top of a boot still in progress). The GPU lock
# holder mirrors qwen6-start-prod.sh's: it takes ~/work/gpu.lock, waits up to 10 minutes for the container,
# holds the lock while it runs. A caller that already holds the lock boots with LOCK_HOLDER=0, which arms a
# deferred holder that takes the lock over the moment the caller's own flock lets go.
set -euo pipefail
IMAGE=${IMAGE:-tensorfold-qwen38:up-1bf3aca1-p4}
PARALLEL=${PARALLEL:-6}  # the switch runs 6 (Adam's OTS-1111 decision B: >=6 streams); the p4 head's fp8 draft-head cache takes ~0.5 GiB a stream off the old 5.01, and a window steps down from here if the planner refuses
CONTEXT=${CONTEXT:-262144}
STATE=$HOME/.local/state/qwen38-flash-next-tf
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
C=qwen38-flash-next-tf
CKPT=/root/.cache/huggingface/hub/models--azampatti--Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound/snapshots/1464274120d36a4d8fcaa934552334a7d83ce0fd

MODE=${1:-start}
case "$MODE" in
  stop)
    docker stop "$C" >/dev/null 2>&1 || true
    docker rm "$C" >/dev/null 2>&1 || true
    exit 0
    ;;
  restart|start) ;;
  *) echo "usage: $0 [start|stop|restart]" >&2; exit 2 ;;
esac

if [ -f "$STATE/start.lock" ] && ! docker ps --format '{{.Names}}' | grep -qx "$C"; then
  echo "removing stale $STATE/start.lock (no $C container)"; rm -f "$STATE/start.lock"
fi
docker image inspect "$IMAGE" >/dev/null || { echo "image $IMAGE is not on this box"; exit 1; }
[ -d "$HERE" ] && [ -f "$HERE/upstream.env" ] || { echo "upstream.env missing beside $0"; exit 1; }
[ -d "$HOME/.cache/huggingface/hub/models--azampatti--Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound" ] || {
  echo "the INT4-AutoRound checkpoint is not in the HF cache"; exit 1; }

# The GPU lock holder: takes the lock, waits up to 10 minutes for the serve container to appear, then holds the lock
# while it runs and exits (releasing the lock) as soon as it is gone or stopped. Started before the boot so no other
# job slips in between. LOCK_HOLDER=0 (a benchmark driver that already holds the lock boots the serve as one of its
# arms) arms a DEFERRED holder instead of none: it waits for that driver's lock and takes it over the moment the
# driver lets go, so a serve a driver's EXIT trap restored is never left running with nobody holding the lock
# (OTS-295). Its grace is 0: the container is already up when the lock is taken (restart waits for /health,
# and a bare start returns once docker run -d has started it), and a boot that failed leaves no holder behind
# to block the next window.
holder() { # $1: 10-second waits for the container to appear (0: it must already run when the lock is taken)
  # OTS-392/OTS-395: the holder closes every fd above 2 it inherited first (a driver's gpu.lock on fd 3 would be
  # handed to the holder and outlive the driver). fd 255 is bash's script fd and is skipped.
  setsid nohup bash -c 'for d in /proc/$BASHPID/fd/*; do n=${d##*/}; if [ "$n" -gt 2 ] && [ "$n" -ne 255 ]; then eval "exec $n>&-"; fi; done
    exec -a qwen6-gpu-lock-holder flock -o "$HOME/work/gpu.lock" bash -c "
    up() { [ \"\$(docker inspect -f {{.State.Running}} qwen38-flash-next-tf 2>/dev/null)\" = true ]; }
    for i in \$(seq 1 '"$1"'); do up && break; sleep 10; done
    while up; do sleep 10; done"' \
    >/dev/null 2>&1 < /dev/null &
  echo "gpu lock holder started (pid $!)${2:-}"
}
if ! pgrep -f "[q]wen6-gpu-lock-holder" >/dev/null; then
  if [ "${LOCK_HOLDER:-1}" = 1 ]; then holder 60; else holder 0 " (deferred: it takes the lock when this script's caller lets go)"; fi
fi

mkdir -p "$STATE" "$HOME/.cache/tensorfold-qwen38/logs"
exec 8>"$STATE/start.lock"
flock -n 8 || { echo "another start is running"; exit 1; }

# Upstream's own defaults and env only (upstream.env); no TENSORFOLD_CUDA_KERNELS: the kernel set is embedded.
set -a; . "$HERE/upstream.env"; set +a
# OTS-395: the boot must not inherit any fd the caller holds (a driver's gpu.lock on fd 3 would outlive the
# driver). Close every fd above 2 except 255 (bash's script fd) and 8 (this script's own start.lock above).
for d in /proc/$BASHPID/fd/*; do n=${d##*/}; if [ "$n" -gt 2 ] && [ "$n" -ne 255 ] && [ "$n" -ne 8 ]; then eval "exec $n>&-"; fi; done
docker run -d --name "$C" \
  --gpus all --ipc=host --network host --env-file "$HERE/upstream.env" \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface:ro \
  -v "$HOME/.cache/tensorfold-qwen38":/cache \
  "$IMAGE" \
  tensorfold-native serve "$CKPT" \
    --name Qwen3.8-Flash-Next --host 0.0.0.0 --port 8888 \
    --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens 32768 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --thinking \
    --kv-cache fp8 \
    --vision --vision-max-images 50 --vision-image-tokens 16384 \
    --no-update-check
echo "started $C on :8888 (model Qwen3.8-Flash-Next); /health when the weights are up"
if [ "$MODE" = restart ]; then
  # restart returns only once the serve answers /health, like the recipe's start.sh does (WAIT_TIMEOUT 3600,
  # which fits the supervisor's RESTART_TIMEOUT=3900).
  boot_start=$(date +%s)
  until curl -sf --max-time 5 http://127.0.0.1:8888/health >/dev/null 2>&1; do
    if [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" != true ]; then
      echo "$C is not running; the boot failed: docker logs -f $C" >&2
      exit 1
    fi
    [ $(( $(date +%s) - boot_start )) -lt 3600 ] || { echo "not ready after 3600s; it is still running: docker logs -f $C" >&2; exit 1; }
    sleep 5
  done
  echo "$C answers /health on :8888"
fi
