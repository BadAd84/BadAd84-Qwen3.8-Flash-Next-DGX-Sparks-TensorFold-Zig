#!/usr/bin/env bash
# ots632l4-driver.sh - OTS-632 leg: TF_CACHE_EVICT main vs decayed_resume, boots A B B A (A = main, B = decayed_resume),
# each boot: warm-up conversation, then evict_oversubscribe.py --runs 3; then a cache-off cold reference boot.
set -uo pipefail
B=$HOME/work/ots632l4
source "$B/ots632l4-lib.sh"
LOG=$B/driver.log
START_EPOCH=$(date +%s)
HARD_MIN=${HARD_MIN:-170}
elapsed_min() { echo $(( ( $(date +%s) - START_EPOCH ) / 60 )); }
fail() { log "DRIVER-FAILED $*"; echo "FAILED $*" > "$B/STATUS"; exit 1; }
EXP_IMG=$(cat "$B/image-id.expected")
log "DRIVER start pid $$ driver_sha $(sha256sum "$0" | cut -d' ' -f1)"
lock_ok || fail "window lock not held"
[ -z "$(compute_apps)" ] || fail "GPU has compute apps: $(compute_apps)"
[ "$(docker image inspect "$IMG" -f '{{.Id}}')" = "$EXP_IMG" ] || fail "image id mismatch"
log "IMAGE $IMG $EXP_IMG; in/ $(cd "$B/in" && sha256sum evict_oversubscribe.py knob_env_guard.py prod-env.txt | cut -c1-16 | tr '\n' ' ')"
cd "$B/in"
oneboot() { # label armenv
  local label=$1 armenv=$2 d model rc
  d=$OUT/$label
  lock_ok || return 1
  boot "$label" "$armenv" --dashboard --prompt-cache-gib 4 || { stop_serve_logged "$d"; return 1; }
  model=$(curl -s --max-time 10 "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  echo "$model" > "$d/model.txt"
  python3 -I -c "
import sys; sys.path.insert(0,'$B/in'); import evict_oversubscribe as e; from random import Random
r=e.stream('$URL','$model',e.filler(9000,Random(1)),16); print('warmup',r['prompt_tokens'],r['cached_tokens'],r['ttft_s'])" > "$d/warmup.txt" 2>&1
  curl -s "$URL/stats" > "$d/stats-before.json"
  timeout 3300 python3 -I "$B/in/evict_oversubscribe.py" "$URL" "$model" --runs 3 --output "$d/result.json" > "$d/workload.log" 2>&1; rc=$?
  echo "$rc" > "$d/workload.rc"
  curl -s "$URL/stats" > "$d/stats-after.json"
  log "WORKLOAD $label rc $rc :: $(head -1 "$d/workload.log" | cut -c1-300) :: $(grep SUMMARY "$d/workload.log" | cut -c1-600)"
  stop_serve_logged "$d"
  grep -aiE 'evict|prompt cache' "$d/server.log" | tail -20 > "$d/evict-lines.txt" 2>/dev/null
  return 0
}
i=0
for spec in "A|TF_CACHE_EVICT=main" "B|TF_CACHE_EVICT=decayed_resume" "B|TF_CACHE_EVICT=decayed_resume" "A|TF_CACHE_EVICT=main"; do
  i=$((i+1)); arm=${spec%%|*}; ae=${spec#*|}
  if [ "$(elapsed_min)" -ge "$HARD_MIN" ]; then log "TIMECUT before boot $i elapsed $(elapsed_min)"; echo "TIMECUT before $i" >> "$B/STATUS"; break; fi
  oneboot "$(printf '%02d-%s' $i $arm)" "$ae" || log "BOOT-SEQ $i FAILED (continuing to the next boot)"
done
# cold reference: same image, cache off, run 0's conversation A
if [ "$(elapsed_min)" -lt "$((HARD_MIN+5))" ]; then
  if boot "99-COLD" "" --prompt-cache-gib 0; then
    model=$(cat "$OUT/99-COLD/boot.log" >/dev/null; curl -s --max-time 10 "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    python3 -I "$B/in/cold_ref.py" "$URL" "$model" "$OUT/99-COLD/cold.json" "$B/in" 3 > "$OUT/99-COLD/cold.log" 2>&1
    log "COLD rc $? :: $(tail -1 "$OUT/99-COLD/cold.log" | cut -c1-300)"
  fi
  stop_serve_logged "$OUT/99-COLD"
fi
log "DRIVER-DONE elapsed $(elapsed_min) min"
echo "DONE elapsed=$(elapsed_min) min" >> "$B/STATUS"
