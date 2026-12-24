#!/usr/bin/env bash
# receiptro18.sh BASE - TF_FLASHNEXT_READOUT_FUSE (image uro18, from rungs127/uro18.patch, built inside the lock and
# refused if the tag already exists) against upstream main at BASE (image um<sha8>), alternating M1 R1 M2 R2, one fresh
# boot an arm, the same invocations as receiptro.sh (bench_openai greedy; bench_concurrent 1/2/4/6/8 streams greedy and
# temperature 1.0 seed 1234; ttft.py cold 8k and 16k), the noise rule's one rerun (M3 R3 M4 R4), a malformed value,
# and exactness for the switch on. NVFP4, bf16 KV, 32,768 window, --parallel 8. Production restored on every exit.
set -u
SELF=$(readlink -f "$0")
cd ~/work/target || exit 1
if [ "${RRO18_LOCKED:-}" != 1 ]; then
  mkdir -p bench
  flock -o -w 43200 ~/work/gpu.lock env RRO18_LOCKED=1 bash "$SELF" "$@"
  echo "receiptro18 $* exit $? $(date -Is)" >> bench/receiptro18.exit
  exit
fi
BASE=${1:?upstream main sha}
MAIN=um${BASE:0:8}
TAG=uro18
OUT=bench/receiptro18; mkdir -p "$OUT"; LOG=$OUT/run.log; : > "$LOG"; rm -f "$OUT/DONE"
UP=up-toolsro
X=exactro
URL=http://127.0.0.1:8080
MODEL=
log() { echo "$*" >> "$LOG"; }
gpu() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader | tr -d ' '; }
restore() {
  ( cd ~/work/lanes/rpr/recipe && ./stop.sh ) > /dev/null 2>&1
  ( env LOCK_HOLDER=0 ~/qwen6-start-prod.sh </dev/null ) > "$OUT/prod.out" 2>&1
  log "RESTORE prod /health $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8888/health) $(date -Is)"
  touch "$OUT/DONE"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
log "START $(date -Is) base $BASE"
[ "$(cat $UP/BASE_SHA 2>/dev/null)" = "$BASE" ] || { log "tools in $UP are not from $BASE"; exit 1; }
docker image inspect tensorfold-qwen38:$MAIN > /dev/null 2>&1 || { log "image $MAIN missing"; exit 1; }
docker image inspect tensorfold-qwen38:$TAG > /dev/null 2>&1 && { log "image $TAG exists before this window: refusing to reuse it"; exit 1; }
BASE=$BASE bash ./build_rung.sh $TAG rungs127/uro18.patch >> "$LOG" 2>&1
grep -q "^BUILT tensorfold-qwen38:$TAG" build-$TAG.log || { log "build $TAG did not run"; exit 1; }
cmp -s patches126/$TAG/0001-$TAG.patch rungs127/uro18.patch || { log "patches126/$TAG differs from rungs127/uro18.patch"; exit 1; }
for f in $UP/bench_concurrent.py $UP/bench_openai.py rungs127/uro18.patch "$SELF" readout/sumro.py; do
  log "SHA256 $(sha256sum "$f" | cut -c1-16) $f"
done
for im in $MAIN $TAG; do log "IMAGE $im $(docker image inspect -f '{{.Id}} {{.Created}}' tensorfold-qwen38:$im | cut -c8-19,72-90)"; done
boot() { # dir image on|off [env...]
  local d=$1 img=$2 cache=$3; shift 3
  local extra=(); [ "$cache" = off ] && extra=(--prompt-cache-gib 0)
  mkdir -p "$d"
  ( cd ~/work/lanes/rpr/recipe && timeout 900 env "$@" PREPARE=0 IMAGE="tensorfold-qwen38:$img" CHECKPOINT=nvfp4 VISION=0 \
      TENSORFOLD_CUDA_KERNELS=native KV_DTYPE=bf16 PARALLEL=8 CONTEXT=32768 HOST=127.0.0.1 PORT=8080 MEM_CHECK=0 \
      ./start.sh restart "${extra[@]}" </dev/null ) > "$d/boot.log" 2>&1
  local rc=$?
  log "=== $d $(date -Is) boot rc $rc gpu $(gpu)"
  log "ENV $(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen38-flash-next-tf 2>/dev/null | grep -E '^TF_FLASHNEXT_READOUT' | tr '\n' ' ')"
  [ "$rc" = 0 ] || return 1
  MODEL=$(curl -s $URL/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  [ -n "$MODEL" ]
}
down() { # dir
  docker logs qwen38-flash-next-tf > "$1/server.log" 2>&1
  grep -a -m2 'READOUT_FUSE' "$1/server.log" | cut -c1-220 | sed 's/^/LOG /' >> "$LOG"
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
PASS=first
wanted() { [ "$PASS" = first ] || grep -qx "$1" "$OUT/rerun.txt"; }
speed() { # name image [env...]
  local name=$1 img=$2; shift 2
  local d=$OUT/$name
  local c=(--tokens 256 --reps 3 --levels 1,2,4,6,8 --alone --serial)
  if boot "$d" "$img" on "$@"; then
    [ "$name" = M1 ] && run "$d" soak python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 0 --label soak --output "$d/soak.json"
    wanted openai_t0 && run "$d" openai_t0 python3 $UP/bench_openai.py $URL "$MODEL" --tokens 256 --reps 3 --temperatures 0 --label "$name" --output "$d/openai_t0.json"
    wanted conc_t0 && run "$d" conc_t0 python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 0 --label "$name" --output "$d/conc_t0.json"
    wanted conc_t1_s1234 && run "$d" conc_t1_s1234 python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 1.0 --seed 1234 --label "$name" --output "$d/conc_t1_s1234.json"
    [ "$PASS" = first ] && run "$d" ttft python3 ~/work/bench/ttft.py 8080 --sizes 8k,16k --thinking off --warm-add 0 --loads idle --reps 3
  fi
  down "$d"
}
exact() { # name image [env...]
  local name=$1 img=$2; shift 2
  local d=$OUT/exact/$name
  if boot "$d/on" "$img" on "$@"; then
    run "$d/on" concurrent python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 256 --reps 3 \
        --temperatures 1.0,0 --levels 1,2,4,8 --alone --serial --label "$name" --output "$d/on/concurrent.json"
    run "$d/on" golden python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 256 --reps 1 --temperatures 0 \
        --levels 1,2,4,6,8 --prompts $X/golden.json --alone --serial --label "$name-golden" --output "$d/on/golden.json"
    run "$d/on" drafts python3 $X/served_exactness.py drafts $URL "$MODEL" $X/prompts.json "$d/on/drafts.json"
    run "$d/on" turns python3 $X/served_exactness.py turns $URL "$MODEL" $X/turns.json "$d/on/turns.json"
    run "$d/on" cache python3 $UP/bench_cache.py $URL "$MODEL" --tokens 256 --repeats 2 --streams 2 --output "$d/on/cache.json"
  fi
  down "$d/on"
  if boot "$d/off" "$img" off "$@"; then
    run "$d/off" fresh python3 $X/served_exactness.py fresh $URL "$MODEL" "$d/on/turns.json" "$d/off/fresh.json"
    run "$d/off" drafts python3 $X/served_exactness.py drafts $URL "$MODEL" $X/prompts.json "$d/off/drafts.json"
    run "$d/off" serve_check python3 $X/serve_check.py $URL "$MODEL" 256
  fi
  down "$d/off"
}
speed M1 $MAIN
speed R1 $TAG TF_FLASHNEXT_READOUT_FUSE=1
speed M2 $MAIN
speed R2 $TAG TF_FLASHNEXT_READOUT_FUSE=1
python3 readout/sumro.py "$OUT" >> "$LOG" 2>&1
log "SUM first rc $? $(date -Is)"
if [ -s "$OUT/rerun.txt" ]; then
  PASS=rerun
  speed M3 $MAIN
  speed R3 $TAG TF_FLASHNEXT_READOUT_FUSE=1
  speed M4 $MAIN
  speed R4 $TAG TF_FLASHNEXT_READOUT_FUSE=1
  python3 readout/sumro.py "$OUT" >> "$LOG" 2>&1
  log "SUM rerun rc $? $(date -Is)"
fi
boot "$OUT/malformed" $TAG off TF_FLASHNEXT_READOUT_FUSE=yes
log "MALFORMED TF_FLASHNEXT_READOUT_FUSE=yes boot rc $? $(grep -a -m1 'TF_FLASHNEXT_READOUT_FUSE' "$OUT/malformed/boot.log" | cut -c1-240)"
down "$OUT/malformed"
exact rf-on $TAG TF_FLASHNEXT_READOUT_FUSE=1
log "EXACT done $(date -Is)"
