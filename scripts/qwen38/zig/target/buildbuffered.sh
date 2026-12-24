#!/usr/bin/env bash
# buildbuffered.sh - after the drafter measurement: build the 31-patch series (0031 adds TF_FLASHNEXT_GATHER_DIRECT)
# and measure the row cache through the page cache against the plain reader and the O_DIRECT path, then restore.
set -u
cd ~/work/target || exit 1
for i in $(seq 1 120); do [ -f DRAFTSOFF-DONE ] && break; sleep 45; done
echo "=== drafter arm done, building the 31-patch image $(date -Is)"
bash ./build_patches.sh stack126v2 git://192.168.99.16/up-pr/tf 6e9af930261a88bb28ac0bfb157ce8e57e9eea07 patches126 > build-v2.log 2>&1
echo "build rc=$? $(grep -aE '^BUILT|error:' build-v2.log | head -2)"
bash ~/work/lanes/fp4port/relabel.sh tensorfold-qwen38:stack126v2 embedded > /dev/null 2>&1
IMG=tensorfold-qwen38:stack126v2 bash ./patcheval.sh \
  "v2base:" \
  "v2buffered:TF_FLASHNEXT_GATHER_DIRECT=0" \
  "v2plain:TF_FLASHNEXT_GATHER_READ=0" > buffered.log 2>&1
touch BUFFERED-DONE
