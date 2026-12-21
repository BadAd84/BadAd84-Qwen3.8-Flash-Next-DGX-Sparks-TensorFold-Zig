#!/usr/bin/env bash
# Keep the evidence for a serve's next drop-out on the host one of its ranks runs on. The OTS-725 pair-evidence.sh
# (DeepSeek-V4.1 repo) with a per-serve config. Read-only towards the serve: it never stops, starts or signals a container.
#   - follows the rank's container log into $LOGDIR/rank<N>-<YYYYMMDD>.log (UTC day, docker timestamps), re-attaching
#     when the container is re-created; probe lines (GET /health, /metrics, /v1/models: the router's 3 a second) are
#     dropped. Docker keeps a container's log only until it is removed, and the recipes' stop.sh keep 10 or none.
#   - samples MemAvailable every 5 s and appends one row a minute to $LOGDIR/mem-<YYYYMMDD>.tsv: minute, min and max
#     MemAvailable (MiB), the container's state, and on rank 0 the engine's /metrics figures (requests running and
#     waiting, generated tokens in flight, the fullest KV pool's usage) and, where /health has them, its pool tokens free.
#   - when MemAvailable falls under ALERT_GIB, appends an ALERT line with the top processes by RSS to $LOGDIR/ALERTS.log
#     (at most one per 5 minutes) and the journal. The RSS list is what names a co-tenant (a build, a big grep).
#   - deletes its own files and incident dirs older than KEEP_DAYS (default 30).
# Usage: serve-evidence.sh <config> <rank>      Env overrides: ALERT_GIB, KEEP_DAYS, SAMPLE_S, ROW_S
set -u
CONF=${1:?usage: serve-evidence.sh <config> <rank>}
RANK=${2:?usage: serve-evidence.sh <config> <rank>}
# shellcheck source=/dev/null
. "$CONF"
: "${NAME:?} ${C:?} ${LOGDIR:?}"
ALERT_GIB=${ALERT_GIB:-4}
KEEP_DAYS=${KEEP_DAYS:-30}
SAMPLE_S=${SAMPLE_S:-5}
ROW_S=${ROW_S:-60}
mkdir -p "$LOGDIR"
alert_kb=$(awk -v g="$ALERT_GIB" 'BEGIN {printf "%d", g * 1048576}')

avail_kb() { awk '$1 == "MemAvailable:" {print $2; exit}' "${PROC_MEMINFO:-/proc/meminfo}"; }
state() { local s; s=$(docker inspect -f '{{.State.Status}}' "$C" 2>/dev/null); echo "${s:-missing}"; }

# ---- the log follower (a background loop): docker logs -f, from the last timestamp written, into the day's file
follow_logs() {
  local since_file="$LOGDIR/.rank$RANK.since" since
  while :; do
    if docker inspect "$C" >/dev/null 2>&1; then
      since=$(cat "$since_file" 2>/dev/null)
      docker logs -f --timestamps ${since:+--since "$since"} "$C" 2>&1 |
        python3 -I -u -c '
import re, sys
logdir, rank, since_file = sys.argv[1:4]
probe = re.compile(r"\"GET /(health|metrics|v1/models)[ ?]")
stamp = re.compile(r"\d{4}-\d\d-\d\dT\S+")
cur, fh = None, None
try:
    last = open(since_file).read().strip() or None   # docker logs --since repeats the line at that stamp
except OSError:
    last = None
for line in sys.stdin:
    m = stamp.match(line)
    if m and m.group(0) == last:
        continue          # already written: the line --since starts from
    if probe.search(line):
        if m: last = m.group(0)
        continue
    day = line[:10].replace("-", "") if m else (cur or "undated")
    if day != cur:
        if fh: fh.close()
        cur, fh = day, open(f"{logdir}/rank{rank}-{day}.log", "a")
    fh.write(line); fh.flush()
    if m:
        last = m.group(0)
        with open(since_file, "w") as s: s.write(last)
if last:
    with open(since_file, "w") as s: s.write(last)
' "$LOGDIR" "$RANK" "$since_file"
    fi
    sleep 5
  done
}

# OTS-1902: a key-bound engine answers /metrics 401 without its API key. METRICS_KEY_FILE (config) names the key file; the
# key goes in a header read from a process substitution, never on a command line. Unset or unreadable: a plain curl.
metrics_curl() {
  if [[ -n "${METRICS_KEY_FILE:-}" && -r "$METRICS_KEY_FILE" ]]; then
    curl -s -m 3 -H @<(printf 'Authorization: Bearer %s\n' "$(tr -d '[:space:]' < "$METRICS_KEY_FILE")") "$METRICS_URL" 2>/dev/null
  else
    curl -s -m 3 "$METRICS_URL" 2>/dev/null
  fi
}
engine() { # rank 0 only: running, waiting, gen tokens running, max KV usage, pool free %
  [[ "$RANK" == 0 && -n "${METRICS_URL:-}" ]] || { printf -- '-\t-\t-\t-\t-'; return; }
  { metrics_curl; echo "@@HEALTH@@"; curl -s -m 3 "${HEALTH_URL:-}" 2>/dev/null; } | python3 -I -c '
import json, re, sys
text = sys.stdin.read()
metrics, _, health = text.partition("@@HEALTH@@")
def one(name):
    m = re.search(r"^tensorfold:" + name + r"(?:\{[^}]*\})? (\S+)$", metrics, re.M)
    return m.group(1) if m else "-"
kv = [float(v) for v in re.findall(r"^tensorfold:kv_cache_usage_ratio\{[^}]*\} (\S+)$", metrics, re.M)]
free = "-"
try:
    h = json.loads(health)
    if h.get("pool_tokens"):
        free = "%.1f" % (100.0 * h.get("pool_free_tokens", 0) / h["pool_tokens"])
except Exception:
    pass
if not metrics.strip():
    print("\t".join(["no-metrics", "-", "-", "-", free])); sys.exit()
print("\t".join([one("requests_running"), one("requests_waiting"), one("generation_tokens_running"),
                 "%.3f" % max(kv) if kv else "-", free]))' 2>/dev/null || printf -- '-\t-\t-\t-\t-'
}

follow_logs &
follower=$!
trap 'kill $follower 2>/dev/null; exit 0' TERM INT

last_alert=0
lo=0 hi=0 bucket=$(( $(date +%s) / ROW_S ))
while :; do
  a=$(avail_kb); a=${a:-0}
  if (( lo == 0 || a < lo )); then lo=$a; fi
  (( a > hi )) && hi=$a
  now=$(date +%s)
  if (( a < alert_kb && now - last_alert >= 300 )); then
    last_alert=$now
    {
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $(hostname) $NAME rank$RANK ALERT MemAvailable $(( a / 1024 )) MiB < ${ALERT_GIB} GiB (${FLOOR_NOTE:-}); top RSS:"
      ps -eo rss,pid,user,etime,args --sort=-rss | head -7 | cut -c1-200 | sed 's/^/    /'
    } >> "$LOGDIR/ALERTS.log"
    logger -t "$NAME-evidence" "rank$RANK MemAvailable $(( a / 1024 )) MiB under ${ALERT_GIB} GiB" 2>/dev/null || true
  fi
  b=$(( now / ROW_S ))
  if (( b != bucket )); then
    f="$LOGDIR/mem-$(date -u +%Y%m%d).tsv"
    [[ -s "$f" ]] || printf 'minute\thost\trank\tavail_min_mib\tavail_max_mib\tstate\trunning\twaiting\tgen_tokens_running\tkv_max\tpool_free_pct\n' > "$f"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u -d "@$(( bucket * ROW_S ))" +%Y-%m-%dT%H:%MZ)" "$(hostname)" "$RANK" \
      $(( lo / 1024 )) $(( hi / 1024 )) "$(state)" "$(engine)" >> "$f"
    bucket=$b; lo=0; hi=0
    if [[ "$(date -u +%H:%M)" == 00:00 || ! -e "$LOGDIR/.pruned-$(date -u +%Y%m%d)" ]]; then
      rm -f "$LOGDIR"/.pruned-*; touch "$LOGDIR/.pruned-$(date -u +%Y%m%d)"
      find "$LOGDIR" -maxdepth 1 -type f \( -name 'rank*-*.log' -o -name 'mem-*.tsv' \) -mtime +"$KEEP_DAYS" -delete 2>/dev/null
      find "$LOGDIR" -maxdepth 1 -type d -name 'incident-*' -mtime +"$KEEP_DAYS" -exec rm -rf {} + 2>/dev/null
    fi
  fi
  sleep "$SAMPLE_S"
done
