#!/usr/bin/env bash
# OTS-763 canary readout: the 24 h figures for the Qwen production serve on spark6, as one markdown block.
#   NoRoom           log lines and requests that ended with reason=error (NoRoom), from the rank logs
#   MemAvailable     minimum of the per-minute rows serve-evidence.sh writes to mem-<day>.tsv (host-wide, MiB)
#   failed requests  non-2xx HTTP responses in the rank logs, and requests the engine ended with reason=error
#   ALERT lines      ALERT lines in ALERTS.log and supervise.log, each alert counted once
# Read-only: it reads the log files on the host over ssh and changes nothing there.
#
# Usage: qwen-canary-readout.sh --since <RFC3339 UTC> [--host <ssh-host>]
#   --since  window start, e.g. 2026-12-05T09:30:00Z (required); the window runs to the time of the readout
#   --host   ssh host that runs the serve (default spark6); "local" reads this machine instead
#   QWEN_LOGDIR overrides the log directory (default /home/adam/qwen38-logs)
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: qwen-canary-readout.sh --since <RFC3339 UTC> [--host <ssh-host>]
  --since  window start, e.g. 2026-12-05T09:30:00Z (required)
  --host   ssh host running the serve (default spark6); "local" reads this machine
EOF
  exit 2
}

# readout <since> <logdir> prints the markdown block. It runs where the logs are: over ssh it is sent as code.
readout() {
  local since=$1 logdir=$2 key minkey day now f d
  # shellcheck disable=SC2016  # awk program text: $0 is awk's, not the shell's
  local P='function inwin() { return substr($0, 1, 4) ~ /^[0-9][0-9][0-9][0-9]$/ && substr($0, 5, 1) == "-" && substr($0, 1, 19) >= key }'
  local logs=() mems=() alerts=()
  local noroom=0 noroom_req=0 err_req=0 http="" http_bad=0 http_codes="" first="" mem="" alert_n=0 alert_lines=""

  [[ -d "$logdir" ]] || { echo "no log directory $logdir on $(hostname)" >&2; exit 1; }
  key=${since:0:19}                    # second resolution, the same shape as the log stamps
  minkey="${key:0:16}Z"                # minute rows read YYYY-MM-DDTHH:MMZ
  day=${key:0:4}${key:5:2}${key:8:2}   # UTC day of the window start, YYYYMMDD
  now=$(date -u +%Y-%m-%dT%H:%M:%SZ)

  shopt -s nullglob
  for f in "$logdir"/rank*-*.log; do
    d=${f##*-}; d=${d%.log}
    [[ "$d" < "$day" ]] || logs+=("$f")
  done
  for f in "$logdir"/mem-*.tsv; do
    d=${f##*mem-}; d=${d%.tsv}
    [[ "$d" < "$day" ]] || mems+=("$f")
  done
  for f in "$logdir/ALERTS.log" "$logdir/supervise.log"; do
    [[ -f "$f" ]] && alerts+=("$f")
  done
  shopt -u nullglob

  if ((${#logs[@]})); then
    noroom=$(awk -v key="$key" "$P"' inwin() && /NoRoom/ { n++ } END { print n + 0 }' "${logs[@]}")
    noroom_req=$(awk -v key="$key" "$P"' inwin() && /ended .*reason=error \(NoRoom\)/ { n++ } END { print n + 0 }' "${logs[@]}")
    err_req=$(awk -v key="$key" "$P"' inwin() && /ended .*reason=error/ { n++ } END { print n + 0 }' "${logs[@]}")
    first=$(awk -v key="$key" "$P"' inwin() && /NoRoom/ { print; if (++n == 3) exit }' "${logs[@]}" | cut -c1-200)
    http=$(awk -v key="$key" "$P"'
      inwin() && match($0, /HTTP\/1\.[01]" [0-9][0-9][0-9] /) {
        code = substr($0, RSTART + RLENGTH - 4, 3)
        if (code !~ /^2/) { n++; by[code]++ }
      }
      END {
        s = ""
        for (c in by) s = s (s == "" ? "" : ", ") c " x" by[c]
        print (n + 0) "\t" s
      }' "${logs[@]}")
    IFS=$'\t' read -r http_bad http_codes <<<"$http"
  fi

  if ((${#mems[@]})); then
    # serve-evidence.sh writes host MemAvailable (not per container) every minute, whatever the container's state
    mem=$(awk -v minkey="$minkey" 'FNR > 1 && $1 >= minkey && $4 + 0 > 0 {
        rows++
        if (min == "" || $4 + 0 < min) { min = $4 + 0; at = $1; st = $6 }
      }
      END {
        if (rows == 0) print "no rows in window"
        else printf "%.2f GiB at %s (container state %s), %d minute rows\n", min / 1024, at, st, rows
      }' "${mems[@]}")
  else
    mem="no mem-*.tsv for the window"
  fi

  if ((${#alerts[@]})); then
    # supervise.log repeats every ALERTS.log line (without the host/tag prefix): count each alert once,
    # keyed on its timestamp and the text from ALERT on
    # shellcheck disable=SC2016  # awk program text
    local D='inwin() && /ALERT/ { k = $1 SUBSEP substr($0, index($0, "ALERT")); if (k in seen) next; seen[k] = 1'
    alert_n=$(awk -v key="$key" "$P $D"'; n++ } END { print n + 0 }' "${alerts[@]}")
    alert_lines=$(awk -v key="$key" "$P $D"'; print; if (++n == 5) exit }' "${alerts[@]}" | cut -c1-220)
  fi

  printf '### Qwen production canary readout (%s)\n\n' "$(hostname)"
  printf -- '- Window: %sZ to %s (UTC; runs to the readout)\n' "$key" "$now"
  printf -- '- Source: %s (rank*-*.log, mem-*.tsv, ALERTS.log, supervise.log)\n' "$logdir"
  printf -- '- NoRoom: %s log lines; %s requests ended with reason=error (NoRoom)\n' "$noroom" "$noroom_req"
  if [[ -n "$first" ]]; then
    # shellcheck disable=SC2016  # the backticks are markdown fence characters, not command substitution
    printf '\n  First 3 NoRoom lines:\n\n```\n%s\n```\n\n' "$first"
  fi
  printf -- '- MemAvailable minimum: %s\n' "$mem"
  printf -- '- Failed requests: %s non-2xx HTTP responses%s; %s requests ended with reason=error\n' \
    "$http_bad" "${http_codes:+ ($http_codes)}" "$err_req"
  printf -- '- Supervisor ALERT lines: %s\n' "$alert_n"
  if [[ -n "$alert_lines" ]]; then
    # shellcheck disable=SC2016  # the backticks are markdown fence characters, not command substitution
    printf '\n```\n%s\n```\n' "$alert_lines"
  fi
}

SINCE=""
HOST="spark6"
LOGDIR="${QWEN_LOGDIR:-/home/adam/qwen38-logs}"
while (($#)); do
  case "$1" in
    --since) [[ $# -ge 2 ]] || usage; SINCE=$2; shift 2 ;;
    --host) [[ $# -ge 2 ]] || usage; HOST=$2; shift 2 ;;
    -h | --help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done

[[ -n "$SINCE" ]] || { echo "--since is required" >&2; usage; }
re='^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?Z$'
[[ $SINCE =~ $re ]] || { echo "--since must be RFC3339 UTC, e.g. 2026-12-05T09:30:00Z" >&2; exit 2; }
[[ -n "$HOST" && "$HOST" != -* ]] || usage

if [[ "$HOST" == local ]]; then
  readout "$SINCE" "$LOGDIR"
else
  {
    printf 'set -euo pipefail\n'
    declare -f readout
    printf 'readout %q %q\n' "$SINCE" "$LOGDIR"
  } | ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" bash -s
fi
