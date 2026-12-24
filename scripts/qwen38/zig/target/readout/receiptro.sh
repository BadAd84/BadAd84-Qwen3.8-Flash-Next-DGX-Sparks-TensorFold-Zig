#!/usr/bin/env bash
# receiptro.sh BASE - TF_FLASHNEXT_FUSED_SPLIT (image ufs) and TF_FLASHNEXT_READOUT_FUSE (image urf) against upstream
# main at BASE (image um<sha8>), alternating M1 F1 R1 M2 R2 F2, one fresh boot an arm; each arm: bench_openai greedy
# (3 reps), bench_concurrent --alone --serial greedy and at temperature 1.0 seed 1234 (1/2/4/6/8 streams, 256 tokens,
# 3 reps), /metrics around each, ttft.py's cold 8k and 32k. The noise rule's one rerun (M3 F3 R3 M4 R4 F4) runs the
# invocations sumro.py lists. Then malformed values, the fused form's kernel contract, and exactness (main, each
# switch on, the fused split unset and blank; prompt cache on and off). NVFP4, bf16 KV, 32,768 window, --parallel 8.
# Images build inside the lock. GPU lock held throughout; production restored on every exit.
set -u
SELF=$(readlink -f "$0")
cd ~/work/target || exit 1
if [ "${RRO_LOCKED:-}" != 1 ]; then
  mkdir -p bench
  flock -o -w 43200 ~/work/gpu.lock env RRO_LOCKED=1 bash "$SELF" "$@"
  echo "receiptro $* exit $? $(date -Is)" >> bench/receiptro.exit
  exit
fi
BASE=${1:?upstream main sha}
MAIN=um${BASE:0:8}
OUT=bench/receiptro; mkdir -p "$OUT"; LOG=$OUT/run.log; : > "$LOG"; rm -f "$OUT/DONE"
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
T=~/work/lanes/up-pr/tf
git -C $T fetch -q https://github.com/ashhart/TensorFold.git main
git -C $T cat-file -e "$BASE^{commit}" || { log "base $BASE not fetched"; exit 1; }
rm -rf $UP && mkdir -p $UP && git -C $T archive "$BASE" tools | tar -x --strip-components=1 -C $UP && echo "$BASE" > $UP/BASE_SHA
rm -rf $X && cp -r exact $X && git -C $T show "$BASE:zig/tests/qwen35/serve_check.py" > $X/serve_check.py
if ! docker image inspect tensorfold-qwen38:$MAIN > /dev/null 2>&1; then
  bash ~/work/merge/build-br.sh $MAIN git://192.168.99.16/up-pr/tf "$BASE" > build-$MAIN.out 2>&1
  log "BUILD $MAIN rc $? $(grep -aE '^BUILT' build-$MAIN.out | head -1)"
fi
BASE=$BASE bash ./build_rung.sh ufs rungs127/ufs.patch >> "$LOG" 2>&1
BASE=$BASE bash ./build_rung.sh urf rungs127/urf.patch >> "$LOG" 2>&1
for f in $UP/bench_concurrent.py $UP/bench_openai.py $X/serve_check.py rungs127/ufs.patch rungs127/urf.patch "$SELF" readout/sumro.py; do
  log "SHA256 $(sha256sum "$f" | cut -c1-16) $f"
done
for im in $MAIN ufs urf; do
  docker image inspect tensorfold-qwen38:$im > /dev/null 2>&1 || { log "image $im missing"; exit 1; }
  log "IMAGE $im $(docker image inspect -f '{{.Id}}' tensorfold-qwen38:$im | cut -c8-19)"
done
boot() { # dir image on|off [env...]
  local d=$1 img=$2 cache=$3; shift 3
  local extra=(); [ "$cache" = off ] && extra=(--prompt-cache-gib 0)
  mkdir -p "$d"
  ( cd ~/work/lanes/rpr/recipe && timeout 900 env "$@" PREPARE=0 IMAGE="tensorfold-qwen38:$img" CHECKPOINT=nvfp4 VISION=0 \
      TENSORFOLD_CUDA_KERNELS=native KV_DTYPE=bf16 PARALLEL=8 CONTEXT=32768 HOST=127.0.0.1 PORT=8080 MEM_CHECK=0 \
      ./start.sh restart "${extra[@]}" </dev/null ) > "$d/boot.log" 2>&1
  local rc=$?
  log "=== $d $(date -Is) boot rc $rc gpu $(gpu)"
  log "ENV $(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen38-flash-next-tf 2>/dev/null | grep -E '^TF_FLASHNEXT_' | sed 's/$/|/' | tr '\n' ' ')"
  [ "$rc" = 0 ] || return 1
  MODEL=$(curl -s $URL/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  [ -n "$MODEL" ]
}
down() { # dir
  docker logs qwen38-flash-next-tf > "$1/server.log" 2>&1
  grep -a -m2 'FUSED_SPLIT\|READOUT_FUSE' "$1/server.log" | cut -c1-220 | sed 's/^/LOG /' >> "$LOG"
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
speed F1 ufs TF_FLASHNEXT_FUSED_SPLIT=1
speed R1 urf TF_FLASHNEXT_READOUT_FUSE=1
speed M2 $MAIN
speed R2 urf TF_FLASHNEXT_READOUT_FUSE=1
speed F2 ufs TF_FLASHNEXT_FUSED_SPLIT=1
python3 readout/sumro.py "$OUT" >> "$LOG" 2>&1
log "SUM first rc $? $(date -Is)"
if [ -s "$OUT/rerun.txt" ]; then
  PASS=rerun
  speed M3 $MAIN
  speed F3 ufs TF_FLASHNEXT_FUSED_SPLIT=1
  speed R3 urf TF_FLASHNEXT_READOUT_FUSE=1
  speed M4 $MAIN
  speed R4 urf TF_FLASHNEXT_READOUT_FUSE=1
  speed F4 ufs TF_FLASHNEXT_FUSED_SPLIT=1
  python3 readout/sumro.py "$OUT" >> "$LOG" 2>&1
  log "SUM rerun rc $? $(date -Is)"
fi
for v in "ufs TF_FLASHNEXT_FUSED_SPLIT=2" "urf TF_FLASHNEXT_READOUT_FUSE=yes"; do
  set -- $v
  boot "$OUT/malformed-$1" "$1" off "$2"
  log "MALFORMED $2 boot rc $? $(grep -a -m1 "${2%%=*}" "$OUT/malformed-$1/boot.log" | cut -c1-240)"
  down "$OUT/malformed-$1"
done
docker run --rm --gpus all --ipc=host --entrypoint sh tensorfold-qwen38:ufs -c \
  'b=$(command -v tf-cuda-test || find / -xdev -name tf-cuda-test -type f 2>/dev/null | head -1); echo "runner: ${b:-none}"; [ -n "$b" ] || exit 3; cd "$(dirname "$b")/.." 2>/dev/null; "$b" kernel-contract "fused form" "half tiles"; echo "exit $?"' \
  > "$OUT/contract.out" 2>&1
log "CONTRACT $(grep -a -E 'SUMMARY|^exit' "$OUT/contract.out" | tr '\n' ' ' | cut -c1-400)"
exact main $MAIN
exact fs-on ufs TF_FLASHNEXT_FUSED_SPLIT=1
exact fs-unset ufs
exact fs-blank ufs TF_FLASHNEXT_FUSED_SPLIT=
exact rf-on urf TF_FLASHNEXT_READOUT_FUSE=1
log "EXACT done $(date -Is)"
