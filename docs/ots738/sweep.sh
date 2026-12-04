#!/usr/bin/env bash
# OTS-738 Stage-2 driver skeleton: the N=8->64 concurrency sweep on spark6 (docs/ots738/RUNBOOK.md).
#
# Runs ON spark6, staged there by forge's ~/work/tools/launch-spark6-window.sh <this-file> (OTS-652 guard:
# never start a window by hand-ssh). It holds ~/work/gpu.lock for the whole window (LOCK_HOLDER=0 arms the
# launcher's deferred holder). DRY-RUN FIRST (tensorfold-benchmarking -> dry-run-a-driver-without-a-gpu):
# mock docker/curl with known truths, prove every failure path and each done marker, bash -n every stage.
#
# Legs: 8 12 16 24 32 8' (+ 48 64 probes, gated). One fresh boot per leg; the only lever is PARALLEL.
# Cells per leg (RUNBOOK section 4): mix-cold, mix-resume, short decode, draft acceptance, memory.
# Receipts: $LEG_DIR/<leg>/ ... overall marker with reason on every path.
set -euo pipefail

LEG_DIR=${LEG_DIR:-$HOME/work/ots738}
PROD=qwen38-flash-next-tf
PARKED=qwen38-flash-next-tf.prod-ots738
LOCK=$HOME/work/gpu.lock
HEALTH=http://127.0.0.1:8888/health
LEGS=${LEGS:-"08 12 16 24 32 08"}
PROBES=${PROBES:-"48 64"}          # run only if the N=32 leg passed the gate (zero drops, MemAvail min >= 2 GiB)
VARIANT_DIR=${VARIANT_DIR:-$HOME/work/ots738/env}
TOOLS=${TOOLS:-$HOME/qwen-zig-prod/tools}   # the recipe checkout's tools/ (bench_concurrent, shared_prefix_*)
PROMPTS=${PROMPTS:-$LEG_DIR/prompts.json}   # built once (leg 08) by shared_prefix_prompts.py
MODEL=${MODEL:-azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound}

log() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LEG_DIR/driver.log"; }
done_marker() { printf '%s\n' "$1" > "$LEG_DIR/$2.done"; }

fail() { log "FAIL: $*"; done_marker "failed: $*" overall; exit 1; }

# -- lock: hold it for the whole window (the launcher's LOCK_HOLDER=0 arms the deferred takeover holder) --
mkdir -p "$LEG_DIR"
exec 9>"$LOCK"
flock -n 9 || fail "gpu.lock is held; another window or a serve is up"
log "gpu.lock held (fd 9, pid $$)"
# the exit marker records the last phase and rc; the success path writes the overall "complete" marker itself
trap 'done_marker "$(cat "$LEG_DIR/.phase" 2>/dev/null || echo interrupted) rc=$?" exit' EXIT

# -- park production (rename, never remove; spark6-per-pr-queue-pitfalls) --
docker inspect "$PROD" >/dev/null 2>&1 || log "no production container to park (already parked?)"
if docker inspect "$PROD" >/dev/null 2>&1; then
  docker rename "$PROD" "$PARKED" && docker stop "$PARKED" || fail "could not park production"
fi
log "production parked as $PARKED"

health() { curl -fsS "$HEALTH" >/dev/null 2>&1; }
boot() { # $1 leg name, $2 variant file
  log "boot $1 from $2"
  echo "boot $1" > "$LEG_DIR/.phase"
  # shellcheck disable=SC1090
  source "$2"
  "$HOME/qwen6-start-prod.sh" >> "$LEG_DIR/$1/boot.log" 2>&1 || fail "launcher failed for $1"
  for i in $(seq 1 120); do health && break; sleep 5; [ "$i" = 120 ] && fail "no health 10 min after boot $1"; done
  docker logs "$PROD" > "$LEG_DIR/$1/serve.log" 2>&1 || true
  grep -E "sequence memory:|graphs:|caches in reserved address space|greedy draws|vision:|IDENTITY" \
    "$LEG_DIR/$1/serve.log" > "$LEG_DIR/$1/boot-lines.txt" || log "WARN: no boot lines matched for $1"
  grep -q "sequence memory:" "$LEG_DIR/$1/boot-lines.txt" || fail "leg $1: no sequence-memory line (pool P is unread)"
  free -g > "$LEG_DIR/$1/free-boot.txt"
}
stop_serve() { "$HOME/qwen-zig-prod/stop.sh" >> "$LEG_DIR/$1/stop.log" 2>&1 || log "WARN: stop.sh rc!=0 at $1"; }

cell_metrics() { # $1 leg, $2 cell label
  curl -fsS http://127.0.0.1:8888/metrics > "$LEG_DIR/$1/metrics-$2-$(date -u +%H%M%S).txt" 2>/dev/null || true
}

leg() { # $1 leg name (08|12|...), $2 variant file
  local L=$1 N10=$((10#$1))
  mkdir -p "$LEG_DIR/$L"
  boot "$L" "$2"
  # prompts.json is built once at leg 08 with the serve's own tokenizer (docker exec), reused after
  if [ ! -f "$PROMPTS" ]; then
    docker exec "$PROD" python3 "$TOOLS/shared_prefix_prompts.py" /model --items 64 --system-tokens 12000 \
      --seed 38 --output /tmp/prompts.json || fail "prompt build failed"
    docker cp "$PROD":/tmp/prompts.json "$PROMPTS" || fail "prompt copy failed"
  fi
  echo "mix-cold $L" > "$LEG_DIR/.phase"
  python3 "$TOOLS/shared_prefix_load.py" http://127.0.0.1:8888 "$MODEL" "$PROMPTS" \
    --concurrency "$N10" --max-tokens 512 --temperature 0 --seed 7 --mem \
    --label "mix-cold-$L" --output "$LEG_DIR/$L/mix-cold.json" || fail "mix-cold cell failed at $L"
  echo "mix-resume $L" > "$LEG_DIR/.phase"
  python3 "$TOOLS/shared_prefix_load.py" http://127.0.0.1:8888 "$MODEL" "$PROMPTS" \
    --concurrency "$N10" --max-tokens 512 --temperature 0 --seed 7 --mem \
    --label "mix-resume-$L" --output "$LEG_DIR/$L/mix-resume.json" || fail "mix-resume cell failed at $L"
  echo "short $L" > "$LEG_DIR/.phase"
  python3 "$TOOLS/bench_concurrent.py" http://127.0.0.1:8888 "$MODEL" --levels "$N10" \
    --tokens 256 --reps 3 --temperatures 0 --alone --label "short-$L" \
    --output "$LEG_DIR/$L/short.json" || fail "short cell failed at $L"
  cell_metrics "$L" after
  stop_serve "$L"
  done_marker "$L" "leg-$L"
  log "leg $L done"
}

for L in $LEGS; do
  case "$L" in
    08) v="$VARIANT_DIR/n08.env" ;;
    *)  v="$VARIANT_DIR/n$L.env" ;;
  esac
  [ -f "$v" ] || fail "missing variant $v"
  leg "$L" "$v"
done

# probe gate: N=32 leg must have zero dropped requests and MemAvailable min >= 2 GiB.
# NOTE: the receipt schema is shared_prefix_load.py's own - verify the field names in the dry run
# (dry-run-a-driver-without-a-gpu) and adjust this gate, never the running chain.
if python3 - "$LEG_DIR/32/mix-cold.json" <<'EOF' 2>/dev/null; then
import json, sys
r = json.load(open(sys.argv[1]))
items = r.get("requests") or r.get("streams") or []
drops = sum(1 for x in items if "memory" in (x.get("error") or ""))
mem = r.get("mem_available_min_gib", r.get("mem_min_gib", 99))
sys.exit(0 if drops == 0 and mem >= 2.0 else 1)
EOF
  for L in $PROBES; do [ -f "$VARIANT_DIR/n$L.env" ] && leg "$L" "$VARIANT_DIR/n$L.env"; done
else
  log "probe gate not met at N=32: skipping $PROBES (the memory wall is the result)"
fi

# -- restore production through the launcher, prove it, then release the lock --
echo "restore" > "$LEG_DIR/.phase"
docker start "$PARKED" 2>/dev/null || true
docker rename "$PARKED" "$PROD" 2>/dev/null || true
IMAGE=tensorfold-qwen38:ots295-head-45cf3f8c PARALLEL=8 LOCK_HOLDER=1 "$HOME/qwen6-start-prod.sh" \
  >> "$LEG_DIR/restore.log" 2>&1 || fail "restore boot failed"
for i in $(seq 1 120); do health && break; sleep 5; [ "$i" = 120 ] && fail "no health after restore"; done
docker logs "$PROD" > "$LEG_DIR/restore-serve.log" 2>&1 || true
grep -E "sequence memory:|graphs:" "$LEG_DIR/restore-serve.log" || log "WARN: no boot lines in restore log"
curl -fsS "$HEALTH" > "$LEG_DIR/restore-health.json"
# the serve supervisor (OTS-725) re-arms itself once SUPERVISE-OFF is absent and no window marker shows;
# confirm its log tail shows it watching the restored container
tail -5 "$HOME/qwen38-logs/supervisor.log" > "$LEG_DIR/restore-supervisor.txt" 2>/dev/null || true
log "restore verified: health 200, container $PROD up"
done_marker "complete" overall
log "SWEEP COMPLETE"
