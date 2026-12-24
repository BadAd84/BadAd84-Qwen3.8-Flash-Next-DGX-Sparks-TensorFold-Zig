#!/usr/bin/env bash
# receiptrf2.sh MAIN_SHA BRANCH_SHA [full|rerun] - the TF_FLASHNEXT_READOUT_FUSED receipt on upstream main. Both images
# come from their own commits through rf2build.sh (rf2m-<main>, rf2b-<branch>). A discarded warm-up boot, then arms
# M1 U1 F1 M2 F2 U2 (U = unset, U2 = set blank, F = 1), one fresh boot each, --prompt-cache-gib 0. Each arm: ttft.py's
# cold 2k/8k/32k/64k prompts (3 salted reps), tools/bench_cache.py --require-cold, tools/bench_openai.py greedy (3
# reps), tools/bench_concurrent.py --alone --serial greedy and at temperature 1.0 with --seed 1234 (1/2/4 streams, 256
# tokens, 3 reps), /metrics around each, docker stats and the pool line. Then tf-cuda-test kernel-contract fn_hcn and
# flashnext-readout-fused in the branch image, a malformed value, the exactness arms of exact0014.sh (main, unset, 1;
# prompt cache on and off) with three long prompts at 1 and 4 streams, and both images at prompt passes of 1000, 2048
# and 3072 rows. `rerun` boots M3 U3 F3 M4 F4 U4 for the invocations in rerun.txt (the noise rule's one rerun).
# NVFP4, bf16 KV, 131,072 window, --parallel 4. Takes the GPU lock in the shared queue; production restored on exit.
set -u
SELF=$(readlink -f "$0")
cd ~/work/target || exit 1
if [ "${RRF2_LOCKED:-}" != 1 ]; then
  mkdir -p bench
  flock -o -w 43200 ~/work/gpu.lock env RRF2_LOCKED=1 bash "$SELF" "$@"
  echo "receiptrf2 $* exit $? $(date -Is)" >> bench/receiptrf2.exit
  exit
fi
MAINSHA=${1:?main sha}; BRSHA=${2:?branch sha}; MODE=${3:-full}
MAIN=rf2m-${MAINSHA:0:10}; BR=rf2b-${BRSHA:0:10}
OUT=bench/receiptrf2; mkdir -p "$OUT"; LOG=$OUT/run-$MODE.log; : > "$LOG"; rm -f "$OUT/DONE-$MODE"
UP=up-toolsrf2
X=exactrf2
URL=http://127.0.0.1:8080
MODEL=
log() { echo "$*" >> "$LOG"; }
gpu() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader | tr -d ' '; }
restore() {
  ( cd ~/work/lanes/rpr/recipe && ./stop.sh ) > /dev/null 2>&1
  ( env LOCK_HOLDER=0 ~/qwen6-start-prod.sh </dev/null ) > "$OUT/prod-$MODE.out" 2>&1
  log "RESTORE prod /health $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8888/health) $(date -Is)"
  touch "$OUT/DONE-$MODE"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
log "START $MODE $(date -Is) main $MAINSHA branch $BRSHA"
T=~/work/lanes/up-pr/tf
if [ "$MODE" = full ]; then
  for sha in "$MAINSHA" "$BRSHA"; do git -C $T cat-file -e "$sha^{commit}" || { log "commit $sha missing"; exit 1; }; done
  rm -rf $UP && mkdir -p $UP && git -C $T archive "$MAINSHA" tools | tar -x --strip-components=1 -C $UP
  echo "$MAINSHA" > $UP/BASE_SHA
  rm -rf $X && cp -r exact $X && git -C $T show "$MAINSHA:zig/tests/qwen35/serve_check.py" > $X/serve_check.py
  git -C $T show "$MAINSHA:CHANGELOG.md" > $X/text.md && python3 mklong.py $X/text.md > $X/long.json
  sed "s/pr-mxfp8/pr-fused/g; s/PR, mxfp8/branch, fused/; s/PR, unset/branch, unset/" exact/exact0014_sum.py > $X/exactrf_sum.py
  while read -r tag sha; do
    if ! docker image inspect "tensorfold-qwen38:$tag" > /dev/null 2>&1; then
      bash ./rf2build.sh "$tag" "$sha" > "build-$tag.log" 2>&1
      log "BUILD $tag rc $? $(grep -a '^BUILT' "build-$tag.log" | head -1)"
    fi
  done <<< "$MAIN $MAINSHA
$BR $BRSHA"
fi
for f in $UP/bench_concurrent.py $UP/bench_openai.py $UP/bench_cache.py $X/serve_check.py $X/long.json rf2build.sh "$SELF"; do
  log "SHA256 $(sha256sum "$f" | cut -c1-16) $f"
done
for im in $MAIN $BR; do
  docker image inspect tensorfold-qwen38:$im > /dev/null 2>&1 || { log "image $im missing"; exit 1; }
  log "IMAGE $im $(docker image inspect -f '{{.Id}}' tensorfold-qwen38:$im | cut -c8-19)"
done
boot() { # dir image on|off [env...]
  local d=$1 img=$2 cache=$3; shift 3
  local extra=(); [ "$cache" = off ] && extra=(--prompt-cache-gib 0)
  mkdir -p "$d"
  ( cd ~/work/lanes/rpr/recipe && timeout 900 env "$@" PREPARE=0 IMAGE="tensorfold-qwen38:$img" CHECKPOINT=nvfp4 VISION=0 \
      TENSORFOLD_CUDA_KERNELS=native KV_DTYPE=bf16 PARALLEL=4 CONTEXT=131072 HOST=127.0.0.1 PORT=8080 MEM_CHECK=0 \
      ./start.sh restart "${extra[@]}" </dev/null ) > "$d/boot.log" 2>&1
  local rc=$?
  log "=== $d $(date -Is) boot rc $rc gpu $(gpu)"
  log "ENV $(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen38-flash-next-tf 2>/dev/null | grep -E '^TF_FLASHNEXT_(READOUT|CHUNK)' | sed 's/$/|/' | tr '\n' ' ')"
  [ "$rc" = 0 ] || return 1
  MODEL=$(curl -s $URL/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  [ -n "$MODEL" ]
}
down() { # dir
  docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' qwen38-flash-next-tf > "$1/mem.txt" 2>&1
  docker logs qwen38-flash-next-tf > "$1/server.log" 2>&1
  grep -a -m1 'streams at once' "$1/server.log" | cut -c1-300 | sed 's/^/LOG /' >> "$LOG"
  log "MEM $(cat "$1/mem.txt")"
  ( cd ~/work/lanes/rpr/recipe && ./stop.sh ) > /dev/null 2>&1
}
metrics() { curl -s $URL/metrics | grep -aE '^[a-z:_]*mtp_(drafted|accepted)_total' | tr '\n' ' '; }
run() { # dir name command...
  local d=$1 name=$2; shift 2
  echo "$name before $(metrics)" >> "$d/metrics.txt"
  "$@" > "$d/$name.out" 2>&1
  local rc=$?
  echo "$name after $(metrics)" >> "$d/metrics.txt"
  log "RC $d $name $rc $(date -Is) gpu $(gpu)"
}
wanted() { [ "$MODE" = full ] || grep -qx "$1" "$OUT/rerun.txt"; }
warm() { # a discarded boot of main: the weights paged in before the first measured arm
  local d=$OUT/warm-$MODE
  if boot "$d" $MAIN off; then
    run "$d" warm python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 64 --reps 1 --levels 1 --temperatures 0 --label warm --output "$d/warm.json"
  fi
  down "$d"
}
speed() { # name image [env...]
  local name=$1 img=$2; shift 2
  local d=$OUT/$name
  local c=(--tokens 256 --reps 3 --levels 1,2,4 --alone --serial)
  if boot "$d" "$img" off "$@"; then
    wanted ttft && run "$d" ttft python3 ~/work/bench/ttft.py 8080 --sizes 2k,8k,32k,64k --thinking off --warm-add 0 --loads idle --reps 3
    wanted cache && run "$d" cache python3 $UP/bench_cache.py $URL "$MODEL" --tokens 64 --repeats 2 --streams 1 --require-cold --output "$d/cache.json"
    wanted openai_t0 && run "$d" openai_t0 python3 $UP/bench_openai.py $URL "$MODEL" --tokens 256 --reps 3 --temperatures 0 --label "$name" --output "$d/openai_t0.json"
    wanted conc_t0 && run "$d" conc_t0 python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 0 --label "$name" --output "$d/conc_t0.json"
    wanted conc_t1_s1234 && run "$d" conc_t1_s1234 python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 1.0 --seed 1234 --label "$name" --output "$d/conc_t1_s1234.json"
  fi
  down "$d"
}
long() { # dir name levels
  run "$1" "$2" python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 128 --reps 1 --temperatures 0 --levels "$3" \
      --prompts $X/long.json --alone --serial --label "$2" --output "$1/$2.json"
}
exact() { # name image [env...]
  local name=$1 img=$2; shift 2
  local d=$OUT/exact/$name
  if boot "$d/on" "$img" on "$@"; then
    run "$d/on" concurrent python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 256 --reps 3 \
        --temperatures 1.0,0 --levels 1,2,4 --alone --serial --label "$name" --output "$d/on/concurrent.json"
    run "$d/on" golden python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 256 --reps 1 --temperatures 0 \
        --levels 1,2,4,6 --prompts $X/golden.json --alone --serial --label "$name-golden" --output "$d/on/golden.json"
    long "$d/on" long 1,4
    run "$d/on" drafts python3 $X/served_exactness.py drafts $URL "$MODEL" $X/prompts.json "$d/on/drafts.json"
    run "$d/on" turns python3 $X/served_exactness.py turns $URL "$MODEL" $X/turns.json "$d/on/turns.json"
    run "$d/on" cache python3 $UP/bench_cache.py $URL "$MODEL" --tokens 256 --repeats 2 --streams 2 --output "$d/on/cache.json"
  fi
  down "$d/on"
  if boot "$d/off" "$img" off "$@"; then
    run "$d/off" fresh python3 $X/served_exactness.py fresh $URL "$MODEL" "$d/on/turns.json" "$d/off/fresh.json"
    long "$d/off" long 1,4
    run "$d/off" drafts python3 $X/served_exactness.py drafts $URL "$MODEL" $X/prompts.json "$d/off/drafts.json"
    run "$d/off" serve_check python3 $X/serve_check.py $URL "$MODEL" 256
  fi
  down "$d/off"
}
chunk() { # name image rows [env...]
  local d=$OUT/exact/$1 img=$2 rows=$3; shift 3
  if boot "$d" "$img" off TF_FLASHNEXT_CHUNK="$rows" "$@"; then long "$d" long 1,4; fi
  down "$d"
}
if [ "$MODE" = full ]; then
  ( cd ~/work/lanes/rpr/recipe && ./stop.sh ) > /dev/null 2>&1
  for cmd in "kernel-contract fn_hcn" "flashnext-readout-fused"; do
    name=${cmd%% *}
    docker run --rm --gpus all --ipc=host --entrypoint sh tensorfold-qwen38:$BR -c \
      "b=\$(command -v tf-cuda-test || find / -xdev -name tf-cuda-test -type f 2>/dev/null | head -1); \"\$b\" $cmd; echo \"exit \$?\"" \
      > "$OUT/$name.txt" 2>&1
    log "RAN $cmd: $(grep -a -m1 'SUMMARY' "$OUT/$name.txt" | cut -c1-300) | $(tail -1 "$OUT/$name.txt")"
  done
  warm
  speed M1 $MAIN
  speed U1 $BR
  speed F1 $BR TF_FLASHNEXT_READOUT_FUSED=1
  speed M2 $MAIN
  speed F2 $BR TF_FLASHNEXT_READOUT_FUSED=1
  speed U2 $BR TF_FLASHNEXT_READOUT_FUSED=
  boot "$OUT/malformed" $BR off TF_FLASHNEXT_READOUT_FUSED=2
  log "MALFORMED boot rc $? $(grep -a -m1 'TF_FLASHNEXT_READOUT_FUSED' "$OUT/malformed/boot.log" | cut -c1-240)"
  down "$OUT/malformed"
  exact main $MAIN
  exact pr-default $BR
  exact pr-fused $BR TF_FLASHNEXT_READOUT_FUSED=1
  for rows in 1000 2048 3072; do
    chunk main-chunk$rows $MAIN $rows
    chunk fused-chunk$rows $BR $rows TF_FLASHNEXT_READOUT_FUSED=1
  done
  python3 $X/exactrf_sum.py "$OUT/exact" > "$OUT/exact/summary.md" 2>&1
  log "EXACT SUMMARY rc $? $(date -Is)"
else
  warm
  speed M3 $MAIN
  speed U3 $BR
  speed F3 $BR TF_FLASHNEXT_READOUT_FUSED=1
  speed M4 $MAIN
  speed F4 $BR TF_FLASHNEXT_READOUT_FUSED=1
  speed U4 $BR
fi
python3 sumrf2.py "$OUT" >> "$LOG" 2>&1
log "SUM rc $? $(date -Is)"
