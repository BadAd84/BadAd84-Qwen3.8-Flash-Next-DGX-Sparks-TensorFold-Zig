#!/usr/bin/env bash
# receiptfs.sh BASE BRANCH - TF_FLASHNEXT_FUSED_SPLIT: upstream main at BASE against the branch commit BRANCH (BASE plus
# the change), both built by fusedsplit/buildref.sh from their own commits in this window (images upfsm-<base8> and
# upfsb-<branch8>, removed at its end). Arms alternate M1 F1 U1 M2 U2 F2 (M main, F the branch with
# TF_FLASHNEXT_FUSED_SPLIT=1, U the branch with it unset), one fresh boot an arm: --parallel 8, 32,768 window, bf16 KV,
# prompt cache on: bench_openai greedy (3 reps), bench_concurrent --alone --serial greedy and temperature 1.0 seed 1234
# (1/2/4/6/8 streams, 256 tokens, 3 reps), ttft.py's cold 8k and 16k, drafted against "draft": false at one stream;
# then a second boot of the same image with --prompt-cache-gib 0, --parallel 1 and a 131,072 window for bench_cache.py
# --require-cold at 2,048, 8,192, 32,768 and 65,536 tokens. The noise rule's one rerun (M3 F3 U3 M4 U4 F4) runs the
# invocations sumfs.py lists. Then a malformed value, the fused form's kernel contract on the branch image, exactness
# (main, the branch with the setting 1, unset and blank; prompt cache on and off) and kernel-contract-limits over a
# five-SM fatbin set of the branch. Waits for the lanes already queued on the GPU lock, holds it throughout and
# restores production on every exit.
set -u
SELF=$(readlink -f "$0")
cd ~/work/target || exit 1
if [ "${RFS_LOCKED:-}" != 1 ]; then
  mkdir -p bench
  AHEAD=$(pgrep -f "flock .*gpu.lock|[u]ntil .*DONE" | grep -vw $$ | tr '\n' ' ')
  echo "$(date -Is) waiting for lanes ahead: ${AHEAD:-none}" >> bench/receiptfs.exit
  for p in $AHEAD; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
  echo "$(date -Is) lanes ahead done, taking the lock" >> bench/receiptfs.exit
  flock -o -w 43200 ~/work/gpu.lock env RFS_LOCKED=1 bash "$SELF" "$@"
  echo "receiptfs $* exit $? $(date -Is)" >> bench/receiptfs.exit
  exit
fi
BASE=${1:?upstream main sha}
BR=${2:?branch commit}
MAIN=upfsm-${BASE:0:8}
BRI=upfsb-${BR:0:8}
OUT=bench/receiptfs; mkdir -p "$OUT"; LOG=$OUT/run.log; : > "$LOG"; rm -f "$OUT/DONE"
UP=up-toolsfs
X=exactfs
S=fusedsplit
URL=http://127.0.0.1:8080
MODEL=
log() { echo "$*" >> "$LOG"; }
gpu() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader | tr -d ' '; }
mem() { # dir label
  echo "$2 $(date -Is) used_mib=$(free -m | awk '/^Mem:/{print $3}') docker=$(docker stats --no-stream --format '{{.MemUsage}}' qwen38-flash-next-tf 2>/dev/null | tr -d ' ')" >> "$1/mem.txt"
}
restore() {
  ( cd ~/work/lanes/rpr/recipe && ./stop.sh ) > /dev/null 2>&1
  ( env LOCK_HOLDER=0 ~/qwen6-start-prod.sh </dev/null ) > "$OUT/prod.out" 2>&1
  log "RESTORE prod /health $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8888/health) $(date -Is)"
  for im in $MAIN $BRI; do docker image rm "tensorfold-qwen38:$im" > /dev/null 2>&1 && log "REMOVED image $im"; done
  rm -rf "$UP" "$X"
  touch "$OUT/DONE"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
log "START $(date -Is) base $BASE branch $BR images $MAIN $BRI"
T=~/work/lanes/up-pr/tf
git -C $T cat-file -e "$BASE^{commit}" 2>/dev/null || git -C $T fetch -q https://github.com/ashhart/TensorFold.git main
git -C $T cat-file -e "$BASE^{commit}" || { log "base $BASE not fetched"; exit 1; }
git -C $T cat-file -e "$BR^{commit}" || { log "branch $BR not in $T"; exit 1; }
git -C $T merge-base --is-ancestor "$BASE" "$BR" || { log "base $BASE is not an ancestor of $BR"; exit 1; }
log "RELATION $(git -C $T rev-list --count "$BASE..$BR") commits from base to branch: $(git -C $T log --format='%h %s' "$BASE..$BR" | tr '\n' '|')"
rm -rf $UP && mkdir -p $UP && git -C $T archive "$BASE" tools | tar -x --strip-components=1 -C $UP && echo "$BASE" > $UP/BASE_SHA
rm -rf $X && cp -r exact $X && git -C $T show "$BASE:zig/tests/qwen35/serve_check.py" > $X/serve_check.py
mkdir -p "$OUT/prompts" && git -C $T show "$BASE:zig/tests/cuda/flashnext/lr7/long12k.ids" > "$OUT/prompts/long12k.ids"
python3 $S/mkprompts.py "$OUT/prompts/long12k.ids" "$OUT/prompts" | sed 's/^/PROMPTS /' >> "$LOG" 2>&1
for spec in "$MAIN $BASE" "$BRI $BR"; do
  set -- $spec
  bash $S/buildref.sh "$1" "$2"
  log "BUILD $1 rc $? $(grep -aoE '(SOURCE|NVCC|ZIG) [^"]*$' "build-$1.log" | sort -u | tr '\n' ' ') $(grep -a -m1 '^BUILT' "build-$1.log")"
done
for im in $MAIN $BRI; do
  docker image inspect "tensorfold-qwen38:$im" > /dev/null 2>&1 || { log "image $im missing"; exit 1; }
  log "IMAGE $im $(docker image inspect -f '{{.Id}} {{.Created}} kernels={{index .Config.Labels "tf.kernels"}}' "tensorfold-qwen38:$im" | cut -c8-19,72-200)"
done
for f in $UP/bench_concurrent.py $UP/bench_openai.py $UP/bench_cache.py $X/serve_check.py $X/served_exactness.py \
    "$SELF" $S/*.py $S/*.sh ~/work/bench/ttft.py; do
  log "SHA256 $(sha256sum "$f" | cut -c1-16) $f"
done
log "HOST kernel $(uname -r); $(. /etc/os-release; echo "$PRETTY_NAME"); driver $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader); RAM $(free -g | awk '/^Mem:/{print $2}') GiB"
boot() { # dir image cache parallel context [env...]
  local d=$1 img=$2 cache=$3 par=$4 ctx=$5; shift 5
  local extra=(); [ "$cache" = off ] && extra=(--prompt-cache-gib 0)
  mkdir -p "$d"
  ( cd ~/work/lanes/rpr/recipe && timeout 900 env "$@" PREPARE=0 IMAGE="tensorfold-qwen38:$img" CHECKPOINT=nvfp4 VISION=0 \
      TENSORFOLD_CUDA_KERNELS=native KV_DTYPE=bf16 PARALLEL="$par" CONTEXT="$ctx" HOST=127.0.0.1 PORT=8080 MEM_CHECK=0 \
      ./start.sh restart "${extra[@]}" </dev/null ) > "$d/boot.log" 2>&1
  local rc=$?
  log "=== $d $(date -Is) boot rc $rc parallel $par context $ctx cache $cache gpu $(gpu)"
  log "ENV $(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen38-flash-next-tf 2>/dev/null | grep -E '^(TF_|TENSORFOLD_)' | sort | sed 's/$/|/' | tr '\n' ' ')"
  log "ARGS $(docker inspect -f '{{join .Config.Entrypoint " "}} | {{join .Config.Cmd " "}}' qwen38-flash-next-tf 2>/dev/null | cut -c1-400)"
  [ "$rc" = 0 ] || return 1
  MODEL=$(curl -s $URL/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  [ -n "$MODEL" ]
}
down() { # dir
  docker logs qwen38-flash-next-tf > "$1/server.log" 2>&1
  grep -a -m2 'FUSED_SPLIT' "$1/server.log" | cut -c1-220 | sed 's/^/LOG /' >> "$LOG"
  grep -a -m1 -oE 'model [0-9.]+ GiB;.{0,200}' "$1/server.log" | sed 's/^/MEMLINE /' >> "$LOG"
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
  local d=$OUT/$name p=$OUT/${name}p
  local c=(--tokens 256 --reps 3 --levels 1,2,4,6,8 --alone --serial)
  if boot "$d" "$img" on 8 32768 "$@"; then
    mem "$d" boot
    [ "$name" = M1 ] && run "$d" soak python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 0 --label soak --output "$d/soak.json"
    wanted openai_t0 && run "$d" openai_t0 python3 $UP/bench_openai.py $URL "$MODEL" --tokens 256 --reps 3 --temperatures 0 --label "$name" --output "$d/openai_t0.json"
    wanted conc_t0 && run "$d" conc_t0 python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 0 --label "$name" --output "$d/conc_t0.json"
    wanted conc_t1_s1234 && run "$d" conc_t1_s1234 python3 $UP/bench_concurrent.py $URL "$MODEL" "${c[@]}" --temperatures 1.0 --seed 1234 --label "$name" --output "$d/conc_t1_s1234.json"
    if [ "$PASS" = first ]; then
      run "$d" ttft python3 ~/work/bench/ttft.py 8080 --sizes 8k,16k --thinking off --warm-add 0 --loads idle --reps 3
      run "$d" draft python3 $S/draftfs.py $UP $URL "$MODEL" "$d/draft.json"
    fi
    mem "$d" benched
  fi
  down "$d"
  [ "$PASS" = first ] || return 0
  if boot "$p" "$img" off 1 131072 "$@"; then
    mem "$p" boot
    run "$p" warm python3 $UP/bench_cache.py $URL "$MODEL" --tokens 16 --repeats 1 --streams 1 --prompt-file "$OUT/prompts/cold2048.json" --output "$p/warm.json"
    for n in 2048 8192 32768 65536; do
      run "$p" "cold$n" python3 $UP/bench_cache.py $URL "$MODEL" --tokens 16 --repeats 1 --streams 1 --require-cold \
        --prompt-file "$OUT/prompts/cold$n.json" --expected-prompt-tokens "$n" --output "$p/cold$n.json"
    done
    mem "$p" benched
  fi
  down "$p"
}
exact() { # name image [env...]
  local name=$1 img=$2; shift 2
  local d=$OUT/exact/$name
  if boot "$d/on" "$img" on 8 32768 "$@"; then
    run "$d/on" concurrent python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 256 --reps 3 \
        --temperatures 1.0,0 --levels 1,2,4,8 --alone --serial --label "$name" --output "$d/on/concurrent.json"
    run "$d/on" golden python3 $UP/bench_concurrent.py $URL "$MODEL" --tokens 256 --reps 1 --temperatures 0 \
        --levels 1,2,4,6,8 --prompts $X/golden.json --alone --serial --label "$name-golden" --output "$d/on/golden.json"
    run "$d/on" drafts python3 $X/served_exactness.py drafts $URL "$MODEL" $X/prompts.json "$d/on/drafts.json"
    run "$d/on" turns python3 $X/served_exactness.py turns $URL "$MODEL" $X/turns.json "$d/on/turns.json"
    run "$d/on" cache python3 $UP/bench_cache.py $URL "$MODEL" --tokens 256 --repeats 2 --streams 2 --output "$d/on/cache.json"
  fi
  down "$d/on"
  if boot "$d/off" "$img" off 8 32768 "$@"; then
    run "$d/off" fresh python3 $X/served_exactness.py fresh $URL "$MODEL" "$d/on/turns.json" "$d/off/fresh.json"
    run "$d/off" drafts python3 $X/served_exactness.py drafts $URL "$MODEL" $X/prompts.json "$d/off/drafts.json"
    run "$d/off" serve_check python3 $X/serve_check.py $URL "$MODEL" 256
  fi
  down "$d/off"
}
speed M1 "$MAIN"
speed F1 "$BRI" TF_FLASHNEXT_FUSED_SPLIT=1
speed U1 "$BRI"
speed M2 "$MAIN"
speed U2 "$BRI"
speed F2 "$BRI" TF_FLASHNEXT_FUSED_SPLIT=1
python3 $S/sumfs.py "$OUT" >> "$LOG" 2>&1
log "SUM first rc $? $(date -Is)"
python3 $S/psum.py "$OUT" > "$OUT/psum.out" 2>&1
log "PSUM rc $? $(date -Is)"
if [ -s "$OUT/rerun.txt" ]; then
  PASS=rerun
  speed M3 "$MAIN"
  speed F3 "$BRI" TF_FLASHNEXT_FUSED_SPLIT=1
  speed U3 "$BRI"
  speed M4 "$MAIN"
  speed U4 "$BRI"
  speed F4 "$BRI" TF_FLASHNEXT_FUSED_SPLIT=1
  python3 $S/sumfs.py "$OUT" >> "$LOG" 2>&1
  log "SUM rerun rc $? $(date -Is)"
fi
boot "$OUT/malformed" "$BRI" off 8 32768 TF_FLASHNEXT_FUSED_SPLIT=2
log "MALFORMED TF_FLASHNEXT_FUSED_SPLIT=2 boot rc $? $(grep -a -m1 'TF_FLASHNEXT_FUSED_SPLIT' "$OUT/malformed/boot.log" | cut -c1-240)"
down "$OUT/malformed"
docker run --rm --gpus all --ipc=host --entrypoint sh "tensorfold-qwen38:$BRI" -c \
  'b=$(command -v tf-cuda-test || find / -xdev -name tf-cuda-test -type f 2>/dev/null | head -1); echo "runner: ${b:-none}"; [ -n "$b" ] || exit 3; cd "$(dirname "$b")/.." 2>/dev/null; "$b" kernel-contract "fused form" "half tiles"; echo "exit $?"' \
  > "$OUT/contract.out" 2>&1
log "CONTRACT $(grep -a -E 'SUMMARY|^exit' "$OUT/contract.out" | tr '\n' ' ' | cut -c1-400)"
exact main "$MAIN"
exact fs-on "$BRI" TF_FLASHNEXT_FUSED_SPLIT=1
exact fs-unset "$BRI"
exact fs-blank "$BRI" TF_FLASHNEXT_FUSED_SPLIT=
python3 $S/exactro_sum.py "$OUT/exact" main,fs-on,fs-unset,fs-blank > "$OUT/exactness.md" 2>&1
log "EXACT done rc $? $(date -Is)"
bash $S/limitsfs.sh "fs${BR:0:8}" "$BR" "$OUT/limits"
log "LIMITS rc $? $(grep -a -E 'SUMMARY|^exit|BUILD rc' "$OUT/limits/limits.out" | tr '\n' ' ' | cut -c1-600) $(grep -aoE 'NVCC [^"]*$' "$OUT/limits/limits-build.log" | head -1) $(date -Is)"
