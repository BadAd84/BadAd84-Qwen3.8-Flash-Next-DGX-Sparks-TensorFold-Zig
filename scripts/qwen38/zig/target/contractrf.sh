#!/usr/bin/env bash
# contractrf.sh BASE - the fused read-out's kernel contract run on spark6: waits for the fp4stack chain to finish, takes
# the GPU lock, builds urf2 (upstream BASE plus rungsrf/prf2.patch, the branch head's diff against it), stops the serve,
# runs tf-cuda-test kernel-contract fn_hcn (the four kernels and their two planted controls) and
# flashnext-readout-fused in that image, and restores production on every exit.
set -u
SELF=$(readlink -f "$0")
cd ~/work/target || exit 1
if [ "${CRF_LOCKED:-}" != 1 ]; then
  mkdir -p bench
  until grep -q "chain done" ~/work/fp4stack/chain.out 2>/dev/null; do sleep 60; done
  flock -o -w 43200 ~/work/gpu.lock env CRF_LOCKED=1 bash "$SELF" "$@"
  echo "contractrf $* exit $? $(date -Is)" >> bench/contractrf.exit
  exit
fi
BASE=${1:?upstream main sha}
TAG=${2:-urf2}
OUT=bench/contractrf; mkdir -p "$OUT"; LOG=$OUT/run.log; : > "$LOG"; rm -f "$OUT/DONE"
log() { echo "$*" >> "$LOG"; }
restore() {
  ( cd ~/work/lanes/rpr/recipe && ./stop.sh ) > /dev/null 2>&1
  ( env LOCK_HOLDER=0 ~/qwen6-start-prod.sh </dev/null ) > "$OUT/prod.out" 2>&1
  log "RESTORE prod /health $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8888/health) $(date -Is)"
  touch "$OUT/DONE"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
log "START $(date -Is) base $BASE tag $TAG patch $(sha256sum rungsrf/prf2.patch | cut -c1-16)"
T=~/work/lanes/up-pr/tf
git -C $T fetch -q https://github.com/ashhart/TensorFold.git main
git -C $T cat-file -e "$BASE^{commit}" || { log "base $BASE not fetched"; exit 1; }
BASE=$BASE bash ./build_rung.sh $TAG rungsrf/prf2.patch >> "$LOG" 2>&1 || { log "BUILD $TAG failed"; exit 1; }
log "IMAGE $TAG $(docker image inspect -f '{{.Id}}' tensorfold-qwen38:$TAG | cut -c8-19)"
( cd ~/work/lanes/rpr/recipe && ./stop.sh ) > /dev/null 2>&1
for cmd in "kernel-contract fn_hcn" "flashnext-readout-fused"; do
  name=${cmd%% *}
  docker run --rm --gpus all --ipc=host --entrypoint sh tensorfold-qwen38:$TAG -c \
    "b=\$(command -v tf-cuda-test || find / -xdev -name tf-cuda-test -type f 2>/dev/null | head -1); \"\$b\" $cmd; echo \"exit \$?\"" \
    > "$OUT/$name.txt" 2>&1
  log "RAN $cmd: $(grep -a -m1 'SUMMARY' "$OUT/$name.txt" | cut -c1-300) | $(tail -1 "$OUT/$name.txt")"
done
log "END $(date -Is)"
