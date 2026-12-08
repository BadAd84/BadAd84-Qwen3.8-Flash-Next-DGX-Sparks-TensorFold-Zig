#!/usr/bin/env bash
# start.sh - start (or stop) the Qwen3.8 Flash Next serve on spark6 from STOCK UPSTREAM TensorFold
# (box copy: ~/upstream-serve/start.sh; source: scripts/qwen38/upstream-serve/start.sh, synced from here).
#
# Image: tensorfold-qwen38:up-1bf3aca1-p4 = upstream main 1bf3aca19f8ede14d901bffb9c42db0032e6accc plus the four
# items stock upstream needs to serve production's checkpoint at production's shape (OTS-1111, branch
# port/ots-1111-int4-load-kv8): the INT4-AutoRound (AutoGPTQ v1) load path, fp8 attention caches (with the
# kept-state copy fix), the MTP draft head's cache in the engine's format, and 16384-token images (checkLimits
# raised and the tower's max_patches to 65536). No speed levers. Built by the recipe's own scripts/prepare.sh with
# the branch's patch set on spark6 (~/work/ots1111-recipe; nothing of ~/qwen-zig or ~/qwen-zig-prod was touched).
#
# argv is upstream's own at production's shape: INT4-AutoRound checkpoint (the snapshot already in spark6's HF
# cache), --context 262144 --parallel 6 --kv-cache fp8, vision on with --vision-image-tokens 16384 (the p4 head raises checkLimits and the tower's max_patches to a 16384-token image), MTP drafts
# on (upstream's own defaults: TF_FLASHNEXT_DRAFTS 6, no --no-drafts), the served model name, container name
# and port production answers on, so the router's qwen3.8-local and sparkDash need no change. The environment
# is upstream.env: only the two TENSORFOLD_ names upstream reads at production's values (upstream's table,
# zig/src/platform/environment.zig); every TF_FLASHNEXT_* name production's launcher set is dropped - upstream
# does not read them - and the engine's own defaults stand instead.
#
# PARALLEL defaults to 6, the largest --parallel that boots (OTS-1111 p4 window receipt, 2026-12-08): at
# TENSORFOLD_MEMORY_RESERVE_GIB=6 the budget leaves 32.7 GiB for streams after the model's 71.87 GiB, and a
# 262144-token fp8 stream costs 4.83 GiB, so 6 streams (28.98 GiB) fit and 7 (33.8 GiB) are refused at boot; at
# reserve 10 even 8 is refused (needs 38.62 GiB against 26.22, the engine's own max there being 5). The default
# has to pass admission on its own: the supervisor's RESTART_CMD and any plain start.sh / start.sh restart run
# without PARALLEL set. (The engine still steps the window down from here if the planner refuses anyway.)
#
# fp8 KV is lossy by design (the codes widen to bf16 exactly inside attention, so replies differ from a bf16
# cache's); production ran fp8 KV too, so this is the same served format, not a new one.
#
# Stop: ./start.sh stop (docker stop + rm by name; the legacy recipe's stop.sh does the same for its container
# name, which is this one). Restart: ./start.sh restart. The GPU lock holder mirrors the legacy launcher's
# (~/qwen6-start-legacy.sh): it takes ~/work/gpu.lock, waits up to 10 minutes for the container, holds the lock
# while it runs. A caller that already holds the lock boots with LOCK_HOLDER=0.
set -euo pipefail
IMAGE=${IMAGE:-tensorfold-qwen38:up-1bf3aca1-p4}
PARALLEL=${PARALLEL:-6}  # the max that boots at reserve 6: 6 x 4.83 GiB streams fit the 32.7 GiB left, 7 needs 33.8 and is refused (OTS-1111 receipt) - see the header
CONTEXT=${CONTEXT:-262144}
STATE=$HOME/.local/state/qwen38-flash-next-tf
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
C=qwen38-flash-next-tf
CKPT=/root/.cache/huggingface/hub/models--azampatti--Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound/snapshots/1464274120d36a4d8fcaa934552334a7d83ce0fd

case "${1:-start}" in
  stop)
    docker stop "$C" >/dev/null 2>&1 || true
    docker rm "$C" >/dev/null 2>&1 || true
    exit 0
    ;;
  restart) "$0" stop ;;
  start) ;;
  *) echo "usage: $0 [start|stop|restart]" >&2; exit 2 ;;
esac

if [ -f "$STATE/start.lock" ] && ! docker ps --format '{{.Names}}' | grep -qx "$C"; then
  echo "removing stale $STATE/start.lock (no $C container)"; rm -f "$STATE/start.lock"
fi
docker image inspect "$IMAGE" >/dev/null || { echo "image $IMAGE is not on this box"; exit 1; }
[ -d "$HERE" ] && [ -f "$HERE/upstream.env" ] || { echo "upstream.env missing beside $0"; exit 1; }
[ -d "$HOME/.cache/huggingface/hub/models--azampatti--Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound" ] || {
  echo "the INT4-AutoRound checkpoint is not in the HF cache"; exit 1; }

# The GPU lock holder: takes the lock, waits up to 10 minutes for the serve container to appear, then holds
# the lock while it runs and exits (releasing the lock) as soon as it is gone or stopped. LOCK_HOLDER=0 skips
# it (a driver that already holds the lock boots the serve as one of its arms).
if [ "${LOCK_HOLDER:-1}" = 1 ] && ! pgrep -f "[q]wen6-gpu-lock-holder" >/dev/null; then
  setsid nohup bash -c 'exec -a qwen6-gpu-lock-holder flock -o "$HOME/work/gpu.lock" bash -c "
    up() { [ \"\$(docker inspect -f {{.State.Running}} qwen38-flash-next-tf 2>/dev/null)\" = true ]; }
    for i in \$(seq 1 60); do up && break; sleep 10; done
    while up; do sleep 10; done"' \
    >/dev/null 2>&1 < /dev/null &
  echo "gpu lock holder started (pid $!)"
fi

mkdir -p "$STATE" "$HOME/.cache/tensorfold-qwen38/logs"
exec 8>"$STATE/start.lock"
flock -n 8 || { echo "another start is running"; exit 1; }

# Upstream's own defaults and env only (upstream.env); no TENSORFOLD_CUDA_KERNELS: the kernel set is embedded.
set -a; . "$HERE/upstream.env"; set +a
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
