#!/usr/bin/env bash
# ots632l4-start.sh - the knob receipt's w3 boot line (docs/knob-receipt-2026-11-20/scripts/run_knobs.sh boot()):
# base env = prod-env.txt (production's own env block), one stream, window 131072, bf16 KV, prompt cache on at its
# default pool, loopback :8080, through the widened-filter launcher ~/qwen-zig (^(TENSORFOLD|TF_)). The caller's
# ARM_ENV (space separated K=V) is applied on top; extra args go to `tensorfold-native serve`.
set -euo pipefail
IMAGE=${IMAGE:?} ; B=$HOME/work/ots632l4
RECIPE=${RECIPE_DIR:-$HOME/qwen-zig}
mapfile -t BASE < <(grep -v '^$' "$B/in/prod-env.txt")
read -r -a ARM <<< "${ARM_ENV:-}"
docker image inspect "$IMAGE" >/dev/null
cd "$RECIPE"
for d in /proc/$BASHPID/fd/*; do n=${d##*/}; if [ "$n" -gt 2 ] && [ "$n" -ne 255 ]; then eval "exec $n>&-"; fi; done
exec timeout 1800 env "${BASE[@]}" "${ARM[@]}" PREPARE=0 IMAGE="$IMAGE" CHECKPOINT=nvfp4 VISION=0 \
  TENSORFOLD_CUDA_KERNELS=native KV_DTYPE=bf16 PARALLEL=1 CONTEXT=131072 HOST=127.0.0.1 PORT=8080 MEM_CHECK=0 \
  ./start.sh restart "$@"
