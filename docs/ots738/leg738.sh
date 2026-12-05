#!/usr/bin/env bash
# leg738.sh - OTS-738 spark6 sweep: PARALLEL=N aggregate-throughput knee. Runs inside window738.sh (holds gpu.lock,
# restores production). The only lever per boot is PARALLEL; everything else is production's own launcher
# (~/qwen6-start-prod.sh, image ots295-head-45cf3f8c). Legs: 8 12 16 24 32 8 (+48 64 if the N=32 gate passes).
set -u
B=$HOME/work/ots738; IN=$B/in; OUT=$B/out; mkdir -p "$OUT"; LOG=$OUT/leg.log
CN=qwen38-flash-next-tf; URL=http://127.0.0.1:8888
MODEL=Qwen3.8-Flash-Next
IMG=${IMAGE:-tensorfold-qwen38:ots295-head-45cf3f8c}
LEGS=${LEGS:-"8 12 16 24 32 8"}; PROBES=${PROBES:-"48 64"}
BUDGET_S=${LEG_BUDGET_S:-11500}; START=$(date +%s)
say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
left() { echo $(( BUDGET_S - ($(date +%s) - START) )); }
health_code() { curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/health"; }
memavail() { awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo; }
counters() { curl -s --max-time 5 "$URL/metrics" | awk '/^tensorfold:(mtp_drafted_total|mtp_accepted_total|generation_tokens_total|prompt_tokens_total) /{printf "%s=%s ", $1, $2}'; echo; }
stop_serve() {
  ( cd "$HOME/qwen-zig-prod" && timeout 120 ./stop.sh ) >> "$LOG" 2>&1 || true
  local i
  for i in $(seq 1 90); do [ "$(docker inspect -f '{{.State.Running}}' "$CN" 2>/dev/null)" != true ] && return 0; sleep 2; done
  docker stop "$CN" >> "$LOG" 2>&1 || true
}
boot() { # N dir
  local N=$1 d=$2 rc=0
  mkdir -p "$d"
  echo "mem_avail_before_boot_gib=$(memavail)" > "$d/mem-boot.txt"
  ( export IMAGE=$IMG LOCK_HOLDER=0 PARALLEL=$N
    exec timeout "${BOOT_TIMEOUT:-1800}" "$HOME/qwen6-start-prod.sh" ) > "$d/boot.log" 2>&1 || rc=$?
  local code; code=$(health_code)
  echo "mem_avail_after_boot_gib=$(memavail)" >> "$d/mem-boot.txt"
  docker logs "$CN" > "$d/server.log" 2>&1 || true
  grep -aE "sequence memory:|graphs:|caches in reserved address space|greedy draws|vision|serving .*context" "$d/server.log" | head -20 > "$d/boot-lines.txt"
  docker inspect "$CN" --format '{{.Config.Image}} {{.Image}}' > "$d/image-id.txt" 2>/dev/null || true
  docker inspect "$CN" --format '{{json .Config.Cmd}}' > "$d/cmd.json" 2>/dev/null || true
  docker inspect "$CN" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null | grep -E '^(TF_|TENSORFOLD_)' | sort > "$d/env.txt" || true
  say "BOOT N=$N rc $rc health $code mem_avail $(memavail) :: $(grep -a 'sequence memory' "$d/boot-lines.txt" | head -1 | cut -c1-160)"
  [ "$rc" = 0 ] && [ "$code" = 200 ] && grep -aq "sequence memory:" "$d/server.log"
}
cell_mix() { # N dir label
  local N=$1 d=$2 lab=$3
  local c0 c1; c0=$(counters)
  python3 "$IN/shared_prefix_load.py" "$URL" "$MODEL" "$B/prompts.json" --concurrency "$N" --max-tokens 512 \
    --temperature 0 --seed 7 --mem --ignore "" --label "$lab-$N" --output "$d/$lab.json" > "$d/$lab.summary" 2>"$d/$lab.err"
  c1=$(counters)
  printf 'before %s\nafter  %s\n' "$c0" "$c1" > "$d/$lab.counters"
  say "CELL $lab N=$N $(tail -1 "$d/$lab.summary" | cut -c1-330) free_after=$(memavail)"
}
leg() { # N tag
  local N=$1 tag=$2 d="$OUT/$2"
  if [ "$(left)" -lt 1500 ]; then say "BUDGET low ($(left)s) before leg $tag: stopped"; echo budget > "$OUT/cut-at-$tag"; return 2; fi
  say "LEG $tag N=$N start ($(left)s left)"
  if ! boot "$N" "$d"; then say "LEG $tag boot FAILED :: $(tail -3 "$d/boot.log" | tr '\n' ' ' | cut -c1-300)"; stop_serve; echo bootfail > "$d/FAILED"; return 1; fi
  free -g > "$d/free-boot.txt"
  cell_mix "$N" "$d" mix-cold
  cell_mix "$N" "$d" mix-resume
  local c0 c1; c0=$(counters)
  python3 "$IN/bench_concurrent.py" "$URL" "$MODEL" --levels "$N" --tokens 256 --reps 3 --temperatures 0 \
    --label "short-$N" --output "$d/short.json" > "$d/short.out" 2>&1 || say "short cell rc $?"
  c1=$(counters); printf 'before %s\nafter  %s\n' "$c0" "$c1" > "$d/short.counters"
  say "CELL short N=$N $(python3 "$B/score738.py" short "$d/short.json" 2>&1 | tail -1 | cut -c1-250)"
  docker logs "$CN" > "$d/server.log" 2>&1 || true
  grep -ac "out of memory\|NoRoom" "$d/server.log" > "$d/oom-count.txt" || true
  stop_serve
  echo "$tag" > "$d/LEG-DONE"
  say "LEG $tag done"
}
trap 'stop_serve; say "EXIT serves stopped (the window restores production)"' EXIT
say "START ots738 leg $(sha256sum "$0" | cut -d' ' -f1) budget ${BUDGET_S}s legs [$LEGS] probes [$PROBES]"
[ "$(docker ps -q | wc -l)" = 0 ] || { say "a container is still running; stop it first"; exit 1; }
[ -f "$B/prompts.json" ] || { say "no prompts.json"; exit 1; }
i=0
for N in $LEGS; do
  i=$((i+1)); leg "$N" "$(printf '%02d' "$N")-$i" || true
done
if python3 "$B/score738.py" gate "$OUT/32-5/mix-cold.json" >> "$LOG" 2>&1; then
  for N in $PROBES; do leg "$N" "$(printf '%02d' "$N")-p" || true; done
else
  say "PROBE-GATE not met at N=32 (or no 32 leg): skipping probes [$PROBES]"
fi
say "OTS738-LEG-DONE elapsed $(( ($(date +%s) - START) / 60 )) min"
