#!/usr/bin/env bash
# ckpt-r2-s5.sh - Checkpoint r2 Qwen S5 (OTS-1912): production ABBA, A = live production exactly as deployed,
# B = the S4 dev image + main dev.env (envdirs/stack of the S3 kit == scripts/qwen38/zig/target/env/{dev,checkpoint}.env @ 340b6fe3, diffed 0 rows).
# Cells are the production receipt's own (Window B', OTS-1227): leg_cells.py decode C=1,2,4,6,8 prose+code 1k/512 + golden 6/6,
# bprime_cells.py cold 8k/32k C=1/6, plus short, warm-turn and resume (fresh then resumed). One fresh boot per arm, ABBA: A1 B1 B2 A2.
#   ./ckpt-r2-s5.sh plan   preflight only (no lock, no docker, no stop)
#   ./ckpt-r2-s5.sh        real run on spark6 (launched via launch-spark6-window.sh through a stub wrapper)
set -uo pipefail
SELF=$(readlink -f "$0"); K=$(cd "$(dirname "$SELF")" && pwd); cd "$K" || exit 5
S3KIT=${S3KIT:-$HOME/work/ckpt-r2-qwen}
STAGE=${STAGE:-$HOME/work/ots-1227}
CKSERVE=$HOME/checkpoint-serve
OUT=${OUT:-$K/out}
C=qwen38-flash-next-tf; PORT=8888; URL=http://127.0.0.1:$PORT; LOCK=$HOME/work/gpu.lock
PROD_IMG=tensorfold-qwen38:checkpoint-2026-12-11
PROD_ID=sha256:a2de39b9ad74a5bf1e2ec3721117bfedf24540dbe4d94c3fc4b4d32581515180
R2_IMG=tensorfold-qwen38:ckpt-r2-qwen-b366fa83
R2_ID=sha256:178b93c97d9a0926d6ef300d1c329700d99c4e32be4b9f89b86b3cf251514be0
ARMS=${ARMS_OVERRIDE-"A1|prod|fresh B1|r2|fresh B2|r2|resumed A2|prod|resumed"}   # ARMS_OVERRIDE="" = K-only row
K_RECIPE=${K_RECIPE:-}   # staged patched recipe dir for the K boot only (OTS-1912: the live ~/qwen-zig/start.sh is not edited in place)
K_WAIT_MIN=${K_WAIT_MIN:-12}   # K boot: how long to hold the key-bound serve up for the CT105 router completion (flag file K-CT105-DONE ends it early)
HARD_END_MIN=${HARD_END_MIN:-300}
START_EPOCH=$(date +%s)
log() { echo "[$(date -Is)] $*" | tee -a "$OUT/run.log"; }
code_at() { curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/health"; }

need=(ckpt-r2-s5.sh s5_summarize.py "$STAGE/drivers/leg_cells.py" "$STAGE/drivers/leg_http.py" "$STAGE/drivers/bprime_cells.py" "$STAGE/prompts/manifest.json"
      "$S3KIT/envdirs/stack/dev.env" "$S3KIT/envdirs/stack/checkpoint.env" "$CKSERVE/start.sh" "$CKSERVE/env/dev.env" "$CKSERVE/env/checkpoint.env")
if [ "${1:-}" = plan ] || [ "${PLAN:-0}" = 1 ]; then
  rc=0; mkdir -p "$OUT"
  for f in "${need[@]}"; do [ -s "$f" ] && echo "OK   $f" || { echo "MISS $f"; rc=1; }; done
  [ -f "$K/S5.sha256" ] && { (cd "$K" && sha256sum -c S5.sha256) || rc=1; }
  [ -f "$STAGE/stage.sums" ] && (cd "$STAGE" && sha256sum -c --quiet stage.sums) && echo "OK   stage.sums" || { echo "MISS stage.sums verify"; rc=1; }
  python3 -c "import ast,sys;ast.parse(open('$K/s5_summarize.py').read())" && echo "OK   summarizer parses" || rc=1
  if [ "$(hostname)" = spark6 ]; then
    docker image inspect -f '{{.Id}}' "$PROD_IMG" | grep -qx "$PROD_ID" && echo "OK   prod image id" || { echo "MISS prod image id"; rc=1; }
    docker image inspect -f '{{.Id}}' "$R2_IMG" | grep -qx "$R2_ID" && echo "OK   r2 image id" || { echo "MISS r2 image id"; rc=1; }
    grep -q '^IMAGE=${IMAGE:-tensorfold-qwen38:checkpoint-2026-12-11}' "$CKSERVE/start.sh" && echo "OK   launcher default image = production" || { echo "MISS launcher default image"; rc=1; }
  fi
  echo "arms: $ARMS"; echo "PREFLIGHT_RC=$rc"; exit $rc
fi

[ "$(hostname)" = spark6 ] || { echo "refusing: spark6 only" >&2; exit 5; }
mkdir -p "$OUT"; exec 9>"$LOCK"
flock -n 9 || { echo "refusing: $LOCK held - book the window first" >&2; exit 5; }
rm -f "$OUT/WINDOW-DONE"
for f in "${need[@]}"; do [ -s "$f" ] || { log "REFUSED: $f missing"; exit 5; }; done
(cd "$STAGE" && sha256sum -c --quiet stage.sums) || { log "REFUSED: stage.sums mismatch"; exit 5; }
[ -f "$K/S5.sha256" ] && { (cd "$K" && sha256sum -c --quiet S5.sha256) || { log "REFUSED: S5.sha256 mismatch"; exit 5; }; }
docker image inspect -f '{{.Id}}' "$PROD_IMG" | grep -qx "$PROD_ID" || { log "REFUSED: production image id differs"; exit 5; }
docker image inspect -f '{{.Id}}' "$R2_IMG" | grep -qx "$R2_ID" || { log "REFUSED: r2 image id differs"; exit 5; }
CUR=-
LEG_RC=0
stop_arm() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$C"; then docker logs "$C" > "$OUT/engine-$CUR.log" 2>&1 || true; fi
  "$CKSERVE/start.sh" stop >> "$OUT/run.log" 2>&1 9>&- || true
  for _ in $(seq 1 60); do docker inspect "$C" >/dev/null 2>&1 || break; sleep 2; done
  CUR=-
}
restore_prod() {
  log "RESTORE begin"
  "$CKSERVE/start.sh" stop >> "$OUT/restore.log" 2>&1 9>&- || true
  for _ in $(seq 1 60); do docker inspect "$C" >/dev/null 2>&1 || break; sleep 2; done
  "$CKSERVE/start.sh" >> "$OUT/restore.log" 2>&1 9>&-
  for _ in $(seq 1 90); do [ "$(code_at)" = 200 ] && break; sleep 5; done
  if [ "$(code_at)" = 200 ] && docker inspect "$C" --format '{{.Image}}' | grep -q "$PROD_ID"; then log "RESTORE verified ($PROD_IMG) health 200"; return 0; fi
  log "RESTORE FAILED"; return 9
}
on_exit() { rc=$?; trap '' EXIT INT TERM
  if [ ! -f "$OUT/RESTORED" ]; then docker inspect "$C" >/dev/null 2>&1 && stop_arm; restore_prod && touch "$OUT/RESTORED"; fi; exit $rc; }
trap on_exit EXIT INT TERM
run_arm() { # label kind(prod|r2) resume-mode(fresh|resumed)
  local label=$1 kind=$2 rmode=${3:-fresh} d t0 rc; d=$OUT/$label-$kind; rm -rf "$d"; mkdir -p "$d"; t0=$(date +%s); CUR=$label-$kind
  log "ARM $label ($kind) start"
  "$CKSERVE/start.sh" stop >> "$OUT/run.log" 2>&1 9>&- || true
  for _ in $(seq 1 60); do docker inspect "$C" >/dev/null 2>&1 || break; sleep 2; done
  for _ in $(seq 1 60); do av=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); [ "$av" -ge 70 ] && break; sleep 10; done   # bounded: 10 min, then the engine's own memory check decides
  if [ "$kind" = prod ]; then
    LOCK_HOLDER=0 "$CKSERVE/start.sh" > "$d/boot.log" 2>&1 9>&-; rc=$?
    exp=$PROD_ID
  else
    HOST=127.0.0.1 LOCK_HOLDER=0 IMAGE="$R2_IMG" ENV_DIR="$S3KIT/envdirs/stack" PARALLEL=6 "$CKSERVE/start.sh" > "$d/boot.log" 2>&1 9>&-; rc=$?
    exp=$R2_ID
  fi
  for _ in $(seq 1 60); do [ "$(code_at)" = 200 ] && break; sleep 5; done
  if [ "$rc" != 0 ] || [ "$(code_at)" != 200 ]; then
    docker logs "$C" > "$d/container.log" 2>&1 || true; echo "boot-failed rc=$rc" > "$d/FAILED"; log "ARM $label BOOT FAILED rc=$rc [$(tail -2 "$d/boot.log" | tr '\n' ' ' | cut -c1-300)]"; stop_arm; LEG_RC=3; return 1
  fi
  docker inspect "$C" --format '{{json .Config.Env}}' > "$d/env.json"; docker inspect "$C" --format '{{.Image}}' > "$d/image.txt"
  docker inspect "$C" --format '{{json .Args}}' > "$d/args.json" 2>/dev/null || true
  curl -s --max-time 10 "$URL/health" > "$d/health.json" || true
  grep -q 'env gate ran and passed' "$d/boot.log" && echo gate-passed > "$d/gate.txt" || echo gate-NOT-seen > "$d/gate.txt"
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader > "$d/gpu-start.txt" 2>/dev/null || true
  if ! grep -qx "$exp" "$d/image.txt"; then log "ARM $label WRONG IMAGE $(cat "$d/image.txt")"; echo wrong-image > "$d/FAILED"; stop_arm; LEG_RC=3; return 1; fi
  { grep -ao '"--kv-cache","[a-z0-9]*"' "$d/args.json" | head -1; grep -ao '"--vision-image-tokens","[0-9]*"' "$d/args.json" | head -1; grep -ao '"--parallel","[0-9]*"' "$d/args.json" | head -1
    grep -ao '"--prompt-cache-gib","[0-9]*"' "$d/args.json" | head -1; grep -ao '"--spill-gib","[0-9]*"' "$d/args.json" | head -1; } | tr '\n' ' ' > "$d/shape.txt"
  log "ARM $label booted: image $(cat "$d/image.txt" | cut -c1-19) gate $(cat "$d/gate.txt") shape [$(cat "$d/shape.txt")]"
  left=$(( HARD_END_MIN*60 - ($(date +%s)-START_EPOCH) )); [ "$left" -gt 300 ] || left=300
  run() { local nm=$1 to=$2; shift 2; timeout -k 30 "$to" "$@" >> "$d/$nm.log" 2>&1 9>&-; local r=$?; log "ARM $label $nm rc $r [$(tail -1 "$d/$nm.log" | cut -c1-110)]"; [ "$r" = 0 ] || { echo "$nm-failed rc=$r" >> "$d/FAILED"; LEG_RC=1; }; }
  run cells "$left" python3 "$STAGE/drivers/leg_cells.py" --out "$d/cells.jsonl" --stage "$STAGE" --arm "$kind" --boot "$label" --cell 4 --level 1,2,4,6,8 --max-tokens 512 --kinds prose,code --url "$URL"
  run cold 3000 python3 "$STAGE/drivers/bprime_cells.py" cold --out "$d/cold.jsonl" --arm "$kind" --boot "$label" --url "$URL"
  run short 1200 python3 "$STAGE/drivers/bprime_cells.py" short --out "$d/short.jsonl" --arm "$kind" --boot "$label" --url "$URL"
  run warm 2400 python3 "$STAGE/drivers/bprime_cells.py" warm --out "$d/warm.jsonl" --arm "$kind" --boot "$label" --url "$URL"
  run resume 1200 python3 "$STAGE/drivers/bprime_cells.py" resume --mode-kind "$rmode" --out "$d/resume.jsonl" --arm "$kind" --boot "$label" --url "$URL"
  nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader > "$d/gpu-end.txt" 2>/dev/null || true
  stop_arm; log "ARM $label done wall $(( $(date +%s)-t0 ))s"; return 0
}

# ---- K boot (Senior item 3): the API-key serving proof, in this window because production is down anyway. B image, TENSORFOLD_API_KEY, default (non-loopback) bind.
k_boot() {
  local d=$OUT/K-key IP code0 code1 rc; rm -rf "$d"; mkdir -p "$d"; CUR=K-key
  [ -s "$K/k.key" ] || { log "K boot skipped: $K/k.key missing"; echo no-key > "$d/FAILED"; return 1; }
  KEY=$(cat "$K/k.key"); IP=$(hostname -I | awk '{print $1}')
  "$CKSERVE/start.sh" stop >> "$OUT/run.log" 2>&1 9>&- || true
  for _ in $(seq 1 60); do docker inspect "$C" >/dev/null 2>&1 || break; sleep 2; done
  log "K boot: B image, TENSORFOLD_API_KEY set, default bind, own IP $IP"
  TENSORFOLD_API_KEY="$KEY" RECIPE="${K_RECIPE:-$HOME/qwen-zig}" LOCK_HOLDER=0 IMAGE="$R2_IMG" ENV_DIR="$S3KIT/envdirs/stack" PARALLEL=6 "$CKSERVE/start.sh" > "$d/boot.log" 2>&1 9>&-; rc=$?
  for _ in $(seq 1 60); do [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://$IP:$PORT/health")" = 200 ] && break; sleep 5; done
  docker inspect "$C" --format '{{.Image}}' > "$d/image.txt" 2>/dev/null || echo none > "$d/image.txt"
  docker inspect "$C" --format '{{json .Config.Env}}' 2>/dev/null | python3 -c 'import json,sys;print(" ".join(sorted(e.split("=",1)[0] for e in json.load(sys.stdin))))' > "$d/env-names.txt" 2>/dev/null || true
  code0=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://$IP:$PORT/health")
  code1=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://$IP:$PORT/v1/models")
  curl -s --max-time 120 -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' "http://$IP:$PORT/v1/chat/completions" \
    -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"temperature":0}' > "$d/completion-key.json" 2>&1
  code2=$(curl -s -o "$d/completion-nokey.json" -w '%{http_code}' --max-time 30 -H 'Content-Type: application/json' "http://$IP:$PORT/v1/chat/completions" -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8}')
  { echo "launcher rc=$rc"; echo "image = $(cat "$d/image.txt") (expect $R2_ID)"; echo "key name in container env = $(grep -qw TENSORFOLD_API_KEY "$d/env-names.txt" && echo yes || echo no)"; echo "own-IP /health without key = $code0 (recorded; 200 or 401 are both informative)"; echo "own-IP /health with key = $(curl -s -o /dev/null -w "%{http_code}" --max-time 5 -H "Authorization: Bearer $KEY" "http://$IP:$PORT/health")"; echo "own-IP /v1/models without key = $code1 (expect 401/403)"; echo "completion without key = $code2 (expect 401/403)"
    echo "completion with key: $(python3 -c "import json;d=json.load(open('$d/completion-key.json'));print(repr(d['choices'][0]['message']['content']), d['choices'][0]['finish_reason'])" 2>&1)"; } | tee "$d/proof.txt" | sed 's/^/[K] /' | tee -a "$OUT/run.log"
  hk=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 -H "Authorization: Bearer $KEY" "http://$IP:$PORT/health")
  if [ "$hk" != 200 ]; then log "K boot: key-bound own-IP /health = $hk, not 200; READY NOT touched (the router leg must not edit CT105 for a dead serve)"; echo "CT105 router step = NOT reported (serve not healthy)" >> "$d/proof.txt"; stop_arm; return 1; fi
  touch "$d/READY"   # only after the key-bound own-IP /health is 200: signals forge, s5-router.sh then edits CT105, runs one completion, rolls back, touches K-CT105-DONE
  if [ "${K_WAIT_MIN:-0}" -gt 0 ]; then
    log "K boot HOLD up to ${K_WAIT_MIN} min for the CT105 router completion (touch $OUT/K-CT105-DONE to end early; router entry must send the key from $K/k.key)"
    for _ in $(seq 1 $((K_WAIT_MIN*12))); do [ -f "$OUT/K-CT105-DONE" ] && break; sleep 5; done
    [ -f "$OUT/K-CT105-DONE" ] && log "K boot: CT105 router step reported done" || log "K boot: CT105 router step NOT reported (timeout); needs its own short row"
    [ -f "$OUT/K-CT105-DONE" ] && echo "CT105 router step = reported" >> "$d/proof.txt" || echo "CT105 router step = NOT reported" >> "$d/proof.txt"
  fi
  stop_arm
}
FAILN=0
for a in $ARMS; do
  IFS='|' read -r lbl kind rmode <<< "$a"
  [ $(( $(date +%s)-START_EPOCH )) -lt $(( HARD_END_MIN*60 )) ] || { log "HARD END before $lbl"; LEG_RC=2; break; }
  run_arm "$lbl" "$kind" "$rmode" || { FAILN=$((FAILN+1)); [ "$FAILN" -ge 2 ] && { log "ABORT: two arm boots failed"; break; }; [ "$lbl" = A1 ] || [ "$lbl" = B1 ] && [ -f "$OUT/B1-r2/FAILED" ] && { log "ABORT: first B boot failed; no production boots spent"; break; }; }
done
grep -qsE "^(boot-failed|wrong-image)" "$OUT/B1-r2/FAILED" || k_boot || LEG_RC=1   # K skipped only if B1 failed to BOOT (a cell failure on B1 must not cost the in-window API-key proof)
python3 "$K/s5_summarize.py" "$OUT" > "$OUT/final.txt" 2>&1; SRC=$?; sed 's/^/[final] /' "$OUT/final.txt" | tee -a "$OUT/run.log"
[ "$SRC" = 0 ] || [ "$LEG_RC" != 0 ] || LEG_RC=$SRC
restore_prod && touch "$OUT/RESTORED" || { log "RESTORE FAILED - page the EM"; exit 9; }
echo "$LEG_RC" > "$OUT/WINDOW-DONE"; log "window closed rc=$LEG_RC; receipts in $OUT"
exit "$LEG_RC"
