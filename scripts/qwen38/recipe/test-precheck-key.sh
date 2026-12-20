#!/usr/bin/env bash
# test-precheck-key.sh - OTS-1912: the recipe launcher's step-2 argument pre-check must receive TENSORFOLD_API_KEY.
# Runs ON spark6 (needs docker and the images). Touches nothing live: DRY_RUN=1 runs only `docker run --rm --network none` for the
# pre-check. Usage: test-precheck-key.sh <patched-recipe-dir> <original-recipe-dir>
# (each dir = a copy/symlink farm of ~/qwen-zig whose start.sh is the patched / the pre-fix file).
set -u
P=${1:?patched dir}; O=${2:?original dir}
R2=${R2:-tensorfold-qwen38:ckpt-r2-qwen-b366fa83}; PR=${PR:-tensorfold-qwen38:checkpoint-2026-12-11}
rc=0
t() { # name dir image host key expect-rejects
  local out n; out=$(cd "$2" && env IMAGE="$3" PREPARE=0 PARALLEL=6 CHECKPOINT=int4 VISION=1 KV_DTYPE=fp8 ${4:+HOST=$4} ${5:+TENSORFOLD_API_KEY=$5} DRY_RUN=1 ./start.sh restart --spill-gib 0 --prompt-cache-gib 4 2>&1 | sed -E 's/\x1b\[[0-9;]*m//g')
  n=$(echo "$out" | grep -c 'rejects these arguments')
  if [ "$n" = "$6" ]; then echo "PASS $1 (rejects=$n)"; else echo "FAIL $1 (rejects=$n, expected $6)"; rc=1; fi
}
t "patched: key set + 0.0.0.0 passes the pre-check"            "$P" "$R2" 0.0.0.0 testkey 0
t "patched: key unset + 0.0.0.0 is still refused"              "$P" "$R2" 0.0.0.0 ""      1
t "patched: production's own argument set, key unset, unchanged" "$P" "$PR" ""      ""      0
t "ORIGINAL (the bug): key set + 0.0.0.0 is wrongly refused"    "$O" "$R2" 0.0.0.0 testkey 1
t "ORIGINAL: production's own argument set unchanged"          "$O" "$PR" ""      ""      0
# the DRY_RUN plan for production's argument set must be byte-identical between the two launchers (timings stripped)
h() { (cd "$1" && env IMAGE="$PR" PREPARE=0 PARALLEL=6 CHECKPOINT=int4 VISION=1 KV_DTYPE=fp8 DRY_RUN=1 ./start.sh restart --spill-gib 0 --prompt-cache-gib 4 2>&1 | sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^\[' | sed -E 's/[0-9]+\.[0-9]+s//g' | md5sum | cut -c1-12); }
if [ "$(h "$P")" = "$(h "$O")" ]; then echo "PASS production DRY_RUN plan identical patched vs original"; else echo "FAIL production DRY_RUN plan differs"; rc=1; fi
exit $rc
