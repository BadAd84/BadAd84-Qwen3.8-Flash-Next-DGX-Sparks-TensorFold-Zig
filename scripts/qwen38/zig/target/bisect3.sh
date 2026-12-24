#!/usr/bin/env bash
# bisect3.sh - the single-patch skips that still apply, built and booted to read the window self-check: 0024
# (split lanes, batch and tiles), 0025 (batch and glue), 0026 (the 12-bit read-out), then production restored.
set -u
cd ~/work/target || exit 1
for skip in 0024 0025; do
  rm -rf "patches126/s$skip" && mkdir -p "patches126/s$skip"
  for p in patches126/*.patch; do
    case "$(basename "$p")" in "$skip"-*) continue ;; esac
    cp "$p" "patches126/s$skip/"
  done
  echo "--- skip-$skip: $(ls "patches126/s$skip"/*.patch | wc -l) patches $(date -Is)"
  bash ./build_patches.sh "stack126s$skip" git://192.168.99.16/up-pr/tf 6e9af930261a88bb28ac0bfb157ce8e57e9eea07 \
    "patches126/s$skip" > "build-s$skip.log" 2>&1
  rc=$?
  echo "build s$skip rc=$rc errors=$(grep -ac 'error:' "build-s$skip.log")"
  grep -aE 'error:' "build-s$skip.log" | head -3
  [ "$rc" = 0 ] || continue
  bash ~/work/lanes/fp4port/relabel.sh "tensorfold-qwen38:stack126s$skip" embedded > /dev/null 2>&1
  cd ~/work/lanes/rpr/recipe || exit 1
  ( PREPARE=0 IMAGE="tensorfold-qwen38:stack126s$skip" CHECKPOINT=nvfp4 VISION=0 TENSORFOLD_CUDA_KERNELS=native \
    KV_DTYPE=fp8 PARALLEL=1 CONTEXT=131072 HOST=127.0.0.1 ./start.sh restart </dev/null ) > "/tmp/s$skip-boot.log" 2>&1
  echo "skip-$skip self-check: $(docker logs qwen38-flash-next-tf 2>&1 | grep -a 'self-check\|copy windows' | head -2 | tr '\n' ' ' | cut -c1-160)"
  ( ./stop.sh ) > /dev/null 2>&1
  cd ~/work/target || exit 1
done
( cd "$HOME/work/lanes/rpr/recipe" && ./stop.sh ) > /dev/null 2>&1
( env LOCK_HOLDER=0 ~/qwen6-start-prod.sh </dev/null ) 2>&1 | grep -a "answered\|rror" | head -2
echo "=== production $(date -Is)"
touch "$HOME/work/target/BISECT3-DONE"
