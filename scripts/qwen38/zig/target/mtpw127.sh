#!/usr/bin/env bash
# mtpw127.sh - patch 0014 with the format word TF_FLASHNEXT_MTP_WEIGHTS, as one image (v17 = all 14 patches, built from
# rungs127/v14.patch cut by work/mkrungs127.sh style prefixes) and the arms that show the word does what the old switch did:
# unset and `bf16` are the checkpoint rows (round counts equal to patch 0013's tree), `mxfp8` re-codes the drafter
# (fewer rounds, same replies), an unknown word refuses to start. 1 and 4 streams, golden against stock. Takes the GPU
# lock before building or timing anything, restores production.
set -u
cd ~/work/target || exit 1
exec 9>~/work/gpu.lock
flock -w 14400 9 || { echo "mtpw127: the GPU lock is held"; exit 1; }
: > mtpw127.log
BASE=93a2e93ecebff8aa52b88e58c5dd222516e69c5f bash ./build_rung.sh v17 rungs127/v14.patch >> mtpw127.log 2>&1
export KV_DTYPE=bf16 CONTEXT=131072 NORESTORE=1 HOLD_FILE=none
IMG=tensorfold-qwen38:v17 bash ./patcheval.sh "w127unset:" "w127bf16:TF_FLASHNEXT_MTP_WEIGHTS=bf16" "w127mx:TF_FLASHNEXT_MTP_WEIGHTS=mxfp8" "w127unsetb:" >> mtpw127.log 2>&1
for n in w127unset w127bf16 w127mx w127unsetb; do for C in 1 4; do
  echo "GOLD $n c$C $(python3 ~/work/zgold_cmp.py bench/pe-s3stock/c1/zgold.json bench/pe-$n/c$C/zgold.json 2>&1 | tail -1 | grep -o '[0-9]/6 [a-z]*')" >> mtpw127.log
done; done
# an unknown word must refuse to start, by name
( cd ~/work/lanes/rpr/recipe && env TF_FLASHNEXT_MTP_WEIGHTS=affine4 PREPARE=0 IMAGE=tensorfold-qwen38:v17 CHECKPOINT=nvfp4 VISION=0 \
    TENSORFOLD_CUDA_KERNELS=native KV_DTYPE=bf16 PARALLEL=1 CONTEXT=131072 HOST=127.0.0.1 MEM_CHECK=0 ./start.sh restart </dev/null ) > mtpw127.bad.log 2>&1
echo "BADWORD $(grep -ac 'BadMtpWeights' mtpw127.bad.log) lines name BadMtpWeights: $(grep -a 'BadMtpWeights' mtpw127.bad.log | head -1 | cut -c1-140)" >> mtpw127.log
( cd "$HOME/work/lanes/rpr/recipe" && ./stop.sh ) > /dev/null 2>&1
( env LOCK_HOLDER=0 ~/qwen6-start-prod.sh </dev/null ) 2>&1 | grep -a answered | head -1 >> mtpw127.log
touch MTPW127-DONE
