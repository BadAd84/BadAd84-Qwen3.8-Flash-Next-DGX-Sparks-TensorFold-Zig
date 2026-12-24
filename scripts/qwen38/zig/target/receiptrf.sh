#!/usr/bin/env bash
# receiptrf.sh BASE [full|rerun] - the TF_FLASHNEXT_READOUT_FUSED receipt on upstream main at BASE: main (image
# umd6c4cce6) against the branch on BASE (urf, from rungsrf/prf.patch), alternating M1 U1 F1 M2 F2 U2, one fresh boot
# an arm (U = unset, U2 = set blank, F = 1), every speed arm with --prompt-cache-gib 0. Each speed arm: ttft.py's
# cold 2k/8k/32k/64k prompts (3 reps, salted), tools/bench_cache.py --require-cold (its 2,570-token prompt), then
# tools/bench_concurrent.py --alone --serial greedy at 1/2/4 streams, /metrics around it, docker stats and the pool
# line for memory. Then the branch's tf-cuda-test flashnext-readout-fused, a malformed value, the exactness arms
# (main, unset, fused; prompt cache on and off; long prompts at 1 and 4 streams) and the fused arm at prompt chunks
# of 768 and 3,072 rows. `rerun` boots M3 U3 F3 M4 F4 U4 for the noise rule. NVFP4, bf16 KV, 131,072 window,
# --parallel 4. GPU lock held throughout; production restored on every exit.
set -u
SELF=$(readlink -f "$0")
cd ~/work/target || exit 1
if [ "${RRF_LOCKED:-}" != 1 ]; then
  mkdir -p bench
  flock -o -w 43200 ~/work/gpu.lock env RRF_LOCKED=1 bash "$SELF" "$@"
  echo "receiptrf $* exit $? $(date -Is)" >> bench/receiptrf.exit
  exit
fi
BASE=${1:?upstream main sha}
MODE=${2:-full}
MAIN=umd6c4cce6
BR=urf
OUT=bench/receiptrf; mkdir -p "$OUT"; LOG=$OUT/run-$MODE.log; : > "$LOG"; rm -f "$OUT/DONE-$MODE"
UP=up-toolsrf
X=exactrf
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
log "START $MODE $(date -Is) base $BASE"
T=~/work/lanes/up-pr/tf
if [ "$MODE" = full ]; then
  git -C $T cat-file -e "$BASE^{commit}" || { log "base $BASE not fetched"; exit 1; }
  rm -rf $UP && mkdir -p $UP && git -C $T archive "$BASE" tools | tar -x --strip-components=1 -C $UP && echo "$BASE" > $UP/BASE_SHA
  rm -rf $X && cp -r exact $X && git -C $T show "$BASE:zig/tests/qwen35/serve_check.py" > $X/serve_check.py
  git -C $T show "$BASE:CHANGELOG.md" > $X/text.md && python3 mklong.py $X/text.md > $X/long.json
  BASE=$BASE bash ./build_rung.sh $BR rungsrf/prf.patch >> "$LOG" 2>&1 || { log "BUILD $BR failed"; exit 1; }
  docker run --rm --gpus all --ipc=host --entrypoint sh tensorfold-qwen38:$BR -c \
    'b=$(command -v tf-cuda-test || find / -xdev -name tf-cuda-test -type f 2>/dev/null | head -1); echo "runner: ${b:-none}"; "$b" flashnext-readout-fused; echo "exit $?"' \
    > "$OUT/cuda-test.txt" 2>&1
  log "CUDATEST $(grep -ac 'PASS\|pass' "$OUT/cuda-test.txt") lines, $(tail -1 "$OUT/cuda-test.txt")"
fi
for f in $UP/bench_concurrent.py $UP/bench_cache.py $X/serve_check.py $X/long.json rungsrf/prf.patch "$SELF"; do log "SHA256 $(sha256sum "$f" | cut -c1-16) $f"; done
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
  grep -a -m1 'READOUT_FUSED' "$1/server.log" | cut -c1-240 | sed 's/^/LOG /' >> "$LOG"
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
speed() { # name image [env...]
  local name=$1 img=$2; shift 2
  local d=$OUT/$name
  if boot "$d" "$img" off "$@"; then
    run "$d" ttft python3 ~/work/bench/ttft.py 8080 --sizes 2k,8k,32k,64k --thinking off --warm-add 0 --loads idle --reps 3
    run "$d" cache python3 $UP/bench_cache.py $URL "$MODEL" --tokens 64 --repeats 2 --streams 1 --require-cold --output "$d/cache.json"
    run "$d" conc_t0 python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 256 --reps 3 --levels 1,2,4 --alone --serial \
        --temperatures 0 --label "$name" --output "$d/conc_t0.json"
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
  if boot "$d" "$img" off TF_FLASHNEXT_CHUNK="$rows" "$@"; then long "$d" long 1; fi
  down "$d"
}
if [ "$MODE" = full ]; then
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
  chunk main-chunk768 $MAIN 768
  chunk fused-chunk768 $BR 768 TF_FLASHNEXT_READOUT_FUSED=1
  chunk main-chunk3072 $MAIN 3072
  chunk fused-chunk3072 $BR 3072 TF_FLASHNEXT_READOUT_FUSED=1
else
  speed M3 $MAIN
  speed U3 $BR
  speed F3 $BR TF_FLASHNEXT_READOUT_FUSED=1
  speed M4 $MAIN
  speed F4 $BR TF_FLASHNEXT_READOUT_FUSED=1
  speed U4 $BR
fi
log "END $(date -Is)"
