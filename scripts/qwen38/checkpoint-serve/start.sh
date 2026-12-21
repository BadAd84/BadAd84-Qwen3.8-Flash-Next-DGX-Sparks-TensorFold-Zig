#!/usr/bin/env bash
# start.sh - the PRODUCTION launcher for the Qwen3.8 Flash Next checkpoint on spark6 (OTS-1387, OTS-488 option 1:
# the Window D cutover shape). Box copy: ~/checkpoint-serve/start.sh (+ env/dev.env, env/checkpoint.env beside it);
# source: scripts/qwen38/checkpoint-serve/, deployed from Gitea `main` only, never from a feature branch.
#
# What it serves (OTS-1902, checkpoint round 2, owner-approved 2026-12-21): image tensorfold-qwen38:ckpt-r2-qwen-b366fa83
# (sha256:178b93c97d9a...), upstream 57554ff216 + 44 patches, engine source b366fa83, env of record = main's
# scripts/qwen38/zig/target/env/{dev,checkpoint}.env (OTS-1911/OTS-1912). Previous production: checkpoint-2026-12-11
# (a2de39b9ad74, upstream 5db64b793e + 45 patches, main 1ea97c8a). Shape =
# Window D's K'': PARALLEL=6, --context 262144, fp8 KV, INT4-AutoRound, vision on at 16384 image tokens, MTP drafts on,
# TENSORFOLD_MEMORY_RESERVE_GIB=6, HC_Q12=1, mxfp8 MTP weights, TF_CUDA_CARVEOUT=0, a 4 GiB RAM prompt cache and the
# disk tier OFF (--spill-gib 0 --prompt-cache-gib 4). It boots through the same recipe launcher (~/qwen-zig/start.sh,
# PREPARE=0) the windows used, so the argv is the one Window D recorded.
#
# Must-hold rows (OTS-488 packet section 4):
#   1. a disk flag is ALWAYS named: --spill-gib 0 with --prompt-cache-gib $PROMPT_CACHE_GIB (default 4). With no disk flag
#      the engine (#3619) writes --learn-conversations for the serve and the first PARALLEL=6 boot can refuse.
#      PROMPT_CACHE_GIB must be a positive integer: 0 would put cache_salt back to HTTP 400.
#   2. the env of record is the whole environment: env/dev.env then env/checkpoint.env (checkpoint rows win, as in the
#      windows) are exported and nothing here restates a value of theirs. After the container is created EVERY export
#      row of both files must be byte-equal in `docker inspect .Config.Env`, otherwise the container is removed and the
#      boot is refused (exit 3). This file adds no rows of its own. (The 26 Window D EXTRA_ROWS were removed in OTS-1902:
#      none of the names occurs in the r2 tensorfold-native binary, so they were inert.) The one name it adds is
#      TENSORFOLD_API_KEY, read from KEY_FILE below and passed by name.
#   3. shape: see above; every one is a default of this file, overridable only for a window (PARALLEL, KV_DTYPE...).
#
# Rollback (OTS-1902): put back the previous ~/checkpoint-serve (start.sh + env/, saved on the box as
# ~/checkpoint-serve.bak-ots1902) and restart: image checkpoint-2026-12-11 with its own env of record. The older stock
# serve, ~/upstream-serve/start.sh (tensorfold-qwen38:up-1bf3aca1-p4), still owns the same container name and lock holder.
#
# Stop: ./start.sh stop. Restart: ./start.sh restart (what the supervisor's RESTART_CMD runs). A caller that already
# holds ~/work/gpu.lock boots with LOCK_HOLDER=0. Modes: start (default) | stop | restart | planned-restart.
#
# PLANNED restart on a live serve: ./start.sh planned-restart (OTS-2010). The supervisor's RESTART_CMD takes
# ~/work/gpu.lock with `flock -n`, and while production runs its own qwen6-gpu-lock-holder holds that lock, so on a
# live serve RESTART_CMD exits 75 and changes nothing. planned-restart refuses while a GPU window owns the lock or a
# window script runs, then stops, waits for the holder to exit (60 s), and runs the conf's RESTART_CMD unchanged.
set -euo pipefail
IMAGE=${IMAGE:-tensorfold-qwen38:ckpt-r2-qwen-b366fa83}
PARALLEL=${PARALLEL:-6}
KV_DTYPE=${KV_DTYPE:-fp8}
VISION=${VISION:-1}
CHECKPOINT=${CHECKPOINT:-int4}
PROMPT_CACHE_GIB=${PROMPT_CACHE_GIB:-4}
RECIPE=${RECIPE:-$HOME/qwen-zig}
STATE=${STATE:-$HOME/.local/state/qwen38-flash-next-tf}
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
ENV_DIR=${ENV_DIR:-$HERE/env}
C=qwen38-flash-next-tf
URL=http://127.0.0.1:8888

# OTS-1902: the r2 engine refuses a non-loopback bind without TENSORFOLD_API_KEY, so production reads it from KEY_FILE
# (box copy ~/checkpoint-serve/api.key, mode 0600, never in git) and the recipe passes it to the container by name. A
# caller that already exports TENSORFOLD_API_KEY (a window kit) keeps its own value. A missing or empty KEY_FILE is not an
# error here: the recipe's step-2 pre-check then refuses the non-loopback bind loudly, and a loopback window boots keyless.
KEY_FILE=${KEY_FILE:-$HERE/api.key}

# OTS-2010: planned restart. The supervisor's RESTART_CMD takes ~/work/gpu.lock with `flock -n`, and while production
# runs its own qwen6-gpu-lock-holder holds it, so on a live serve RESTART_CMD exits 75 and changes nothing (the OTS-1902
# cutover had to stop by hand first). planned-restart makes that order code: refuse while a window owns the box, stop,
# wait for the holder to exit, then run the conf's RESTART_CMD unchanged. The crash path is untouched.
SUPERVISE_CONF=${SUPERVISE_CONF:-$HOME/.local/lib/serve-supervision/qwen38.conf}
HOLDER_WAIT_S=${HOLDER_WAIT_S:-60}   # how long the lock holder gets to exit after the stop (test override)
PROC_LOCKS=${PROC_LOCKS:-/proc/locks}

conf_var() { # $1 name -> the installed conf's value, empty when the conf is absent or unreadable
  [ -r "$SUPERVISE_CONF" ] || return 0
  ( set +u; . "$SUPERVISE_CONF" >/dev/null 2>&1; printf '%s' "${!1-}" )
}

ppid_of() { # $1 pid -> its parent pid; empty when the process is gone. comm may hold spaces and ')', so cut after the last ')'
  awk '{ sub(/^.*\) /, ""); print $2 }' "/proc/$1/stat" 2>/dev/null
}

cmdline_of() { { tr '\0' ' ' < "/proc/$1/cmdline"; } 2>/dev/null; }   # full argv: a truncated one breaks the match below

own_tree() { # $1 pid -> 0 when it is this script, something it forked, or a wrapper carrying this script's argv
  # All of those match SCRIPT_RE without this: the $(...) subshells that call these functions, the `bash -c` a
  # `timeout` runs, and the shell wrapper around an `ssh spark6 '~/checkpoint-serve/start.sh planned-restart'`.
  # A wrapper is skipped only while its own command line NAMES this script, and only while it is contiguous with
  # us, so a window driver that merely calls planned-restart (`bash window3.sh` -> start.sh) is still reported.
  local p=$1
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do      # this script and everything it forked
    [ "$p" = "$$" ] && return 0
    p=$(ppid_of "$p"); [ -n "$p" ] || break
  done
  p=$PPID
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do      # the contiguous chain of wrappers above this script
    case "$(cmdline_of "$p")" in
      *"$HERE/start.sh"*|*"checkpoint-serve/start.sh"*) [ "$p" = "$1" ] && return 0 ;;
      *) return 1 ;;
    esac
    p=$(ppid_of "$p"); [ -n "$p" ] || break
  done
  return 1
}

lock_intruders() { # -> "pid:lock:cmd" for every process holding OR waiting on a HOLD_LOCKS file, minus production's holder
  # serve-supervise.sh cannot be sourced for its facts() (sourcing it runs the supervisor loop), so this repeats its
  # /proc/locks expression, minus its `$2 != "->"` filter: a QUEUED window owns the box just as a holding one does.
  local f ino p cmd out=""
  for f in ${HOLD_LOCKS:-work/gpu.lock}; do
    f="$HOME/$f"; [ -e "$f" ] || continue
    ino=$(stat -L -c %i "$f") || continue
    for p in $(awk -v ino="$ino" '{ for (i = 3; i <= NF; i++) if ($i ~ ":" ino "$") print $(i - 1) }' "$PROC_LOCKS" | sort -u); do
      cmd=$(cmdline_of "$p" | cut -c1-100)
      [ -n "$cmd" ] || continue
      [[ -n "${PROD_HOLDER_RE:-}" && "$cmd" =~ $PROD_HOLDER_RE ]] && continue
      out+="${out:+;}pid$p:${f#"$HOME"/}:${cmd// /_}"
    done
  done
  printf '%s' "$out"
}

holder_pids() { # -> the pids of qwen6-gpu-lock-holder processes that are not part of this script's own invocation
  local p out=""
  for p in $(pgrep -f '[q]wen6-gpu-lock-holder' || true); do
    own_tree "$p" && continue
    out+="${out:+ }$p"
  done
  printf '%s' "$out"
}

window_scripts() { # -> "pid:cmd" for every process of this user matching SCRIPT_RE, minus this script's own tree
  local p cmd out=""
  [ -n "${SCRIPT_RE:-}" ] || return 0
  for p in $(pgrep -u "$(id -u)" -f "$SCRIPT_RE" || true); do
    cmd=$(cmdline_of "$p")
    [ -n "$cmd" ] || continue          # exited between pgrep and this read: an empty argv is not a running window
    own_tree "$p" && continue
    out+="${out:+,}$p:$(cut -c1-100 <<<"$cmd")"
  done
  printf '%s' "$out"
}

planned_restart() {
  local held scripts restart_cmd waited=0 rc=0
  if [ ! -r "$SUPERVISE_CONF" ]; then
    echo "planned-restart: no supervision conf at $SUPERVISE_CONF, so there is no RESTART_CMD to run after the stop; nothing stopped or started" >&2
    exit 1
  fi
  HOLD_LOCKS=$(conf_var HOLD_LOCKS);           HOLD_LOCKS=${HOLD_LOCKS:-work/gpu.lock}
  PROD_HOLDER_RE=$(conf_var PROD_HOLDER_RE);   PROD_HOLDER_RE=${PROD_HOLDER_RE:-^qwen6-gpu-lock-holder }
  SCRIPT_RE=$(conf_var SCRIPT_RE)
  restart_cmd=$(conf_var RESTART_CMD)
  if [ -z "$restart_cmd" ]; then
    echo "planned-restart: $SUPERVISE_CONF states no RESTART_CMD; nothing stopped or started" >&2
    exit 1
  fi
  # a. Refuse before stopping anything: a window owns the box, or a window driver is mid-run.
  held=$(lock_intruders)
  if [ -n "$held" ]; then
    echo "planned-restart refused: a GPU window holds or waits on ~/work/gpu.lock ($held); it owns the box, and the supervisor restores the serve when the window ends" >&2
    exit 75
  fi
  scripts=$(window_scripts)
  if [ -n "$scripts" ]; then
    echo "planned-restart refused: a window script is running ($scripts)" >&2
    exit 75
  fi
  # b. Stop, c. wait for production's own lock holder to exit, d. run the conf's RESTART_CMD unchanged.
  "$0" stop || { echo "planned-restart: the stop failed; nothing restarted" >&2; exit 1; }
  while [ -n "$(holder_pids)" ]; do
    if [ "$waited" -ge "$HOLDER_WAIT_S" ]; then
      echo "holder did not exit; nothing restarted" >&2
      exit 1
    fi
    sleep 1; waited=$((waited + 1))
  done
  bash -c "$restart_cmd" || rc=$?
  if [ "$rc" = 75 ]; then
    echo "serve is DOWN: a window took gpu.lock between stop and restart; the supervisor resumes after the window" >&2
    exit 75
  fi
  exit "$rc"
}

case "${1:-start}" in
  stop)
    docker stop "$C" >/dev/null 2>&1 || true
    docker rm "$C" >/dev/null 2>&1 || true
    exit 0
    ;;
  restart) "$0" stop ;;
  planned-restart) planned_restart ;;
  start) ;;
  *) echo "usage: $0 [start|stop|restart|planned-restart]" >&2; exit 2 ;;
esac

case "$PROMPT_CACHE_GIB" in ''|*[!0-9]*|0) echo "PROMPT_CACHE_GIB must be a positive integer (0 puts the cache_salt 400 back), got '$PROMPT_CACHE_GIB'" >&2; exit 2 ;; esac
for f in dev.env checkpoint.env; do
  [ -f "$ENV_DIR/$f" ] || { echo "env of record $ENV_DIR/$f is missing: refusing to boot on launcher defaults" >&2; exit 1; }
done
docker image inspect "$IMAGE" >/dev/null || { echo "image $IMAGE is not on this box"; exit 1; }
[ -x "$RECIPE/start.sh" ] || { echo "recipe launcher $RECIPE/start.sh is missing"; exit 1; }

# The env of record, last statement wins per name across dev.env then checkpoint.env: an `export NAME=value` sets the
# expected row, an `unset NAME` removes it and makes NAME a name the container must NOT carry. EXPECTED holds the
# rows, UNSET_NAMES the names. (The windows' "235" counted both HC_Q12 rows, dev.env's 0 and checkpoint.env's 1;
# the record is 234 distinct names, and the gate line below prints the count it checked.)
EXPECTED=$(mktemp); UNSET_NAMES=$(mktemp); trap 'rm -f "$EXPECTED" "$UNSET_NAMES"' EXIT
cat "$ENV_DIR/dev.env" "$ENV_DIR/checkpoint.env" | awk -v ef="$EXPECTED" -v uf="$UNSET_NAMES" '
  /^export [A-Z0-9_]+=/ { l=$0; sub(/^export /,"",l); n=l; sub(/=.*/,"",n); v=l; sub(/^[^=]*=/,"",v)
                          if (v ~ /^".*"$/) v=substr(v,2,length(v)-2)
                          if (!(n in o)) { o[n]=++c; k[c]=n }; val[n]=n "=" v; gone[n]=0; next }
  /^unset [A-Z0-9_]+[ \t]*$/ { n=$2; gone[n]=1; if (!(n in o)) { o[n]=++c; k[c]=n }; next }
  END { for (i=1;i<=c;i++) { n=k[i]; if (gone[n]) print n > uf; else print val[n] > ef } }'
[ -s "$EXPECTED" ] || { echo "env of record exports no rows" >&2; exit 1; }

if [ -f "$STATE/start.lock" ] && ! docker ps --format '{{.Names}}' | grep -qx "$C"; then
  echo "removing stale $STATE/start.lock (no $C container)"; rm -f "$STATE/start.lock"
fi

# The GPU lock holder (same as upstream-serve/start.sh): holds ~/work/gpu.lock while the container runs.
if [ "${LOCK_HOLDER:-1}" = 1 ] && ! pgrep -f "[q]wen6-gpu-lock-holder" >/dev/null; then
  setsid nohup bash -c 'for d in /proc/$BASHPID/fd/*; do n=${d##*/}; if [ "$n" -gt 2 ] && [ "$n" -ne 255 ]; then eval "exec $n>&-"; fi; done
    exec -a qwen6-gpu-lock-holder flock -o "$HOME/work/gpu.lock" bash -c "
    up() { [ \"\$(docker inspect -f {{.State.Running}} qwen38-flash-next-tf 2>/dev/null)\" = true ]; }
    for i in \$(seq 1 60); do up && break; sleep 10; done
    while up; do sleep 10; done"' \
    >/dev/null 2>&1 < /dev/null &
  echo "gpu lock holder started (pid $!)"
fi

mkdir -p "$STATE"
exec 8>"$STATE/start.lock"
flock -n 8 || { echo "another start is running"; exit 1; }

# The env of record, then the API key; the recipe forwards every TENSORFOLD_*/TF_* name it finds (the key by name only).
set -a
set +u; . "$ENV_DIR/dev.env"; . "$ENV_DIR/checkpoint.env"; set -u
if [ -z "${TENSORFOLD_API_KEY:-}" ] && [ -s "$KEY_FILE" ]; then
  TENSORFOLD_API_KEY=$(tr -d '[:space:]' < "$KEY_FILE"); echo "API key read from $KEY_FILE (value not shown)"
fi
set +a

cd "$RECIPE"
# NB: the loop below closes every fd above 2 including fd 8, so this launcher's start.lock only covers the checks above.
# Boots are serialized by the recipe's own lock and by the gpu.lock flock in the supervisor's RESTART_CMD, not by fd 8.
for d in /proc/$BASHPID/fd/*; do n=${d##*/}; if [ "$n" -gt 2 ] && [ "$n" -ne 255 ]; then eval "exec $n>&-"; fi; done
env IMAGE="$IMAGE" PREPARE=0 PARALLEL="$PARALLEL" WAIT_TIMEOUT=3600 \
    CHECKPOINT="$CHECKPOINT" VISION="$VISION" KV_DTYPE="$KV_DTYPE" \
    ./start.sh restart --spill-gib 0 --prompt-cache-gib "$PROMPT_CACHE_GIB" &
RECIPE_PID=$!

# Full-row env gate as soon as the container exists (before the weights load): every record row byte-equal and no
# unset name present, else refuse. It FAILS CLOSED: if the container does not exist once the recipe has exited, or
# within GATE_WAIT_S while the recipe is still alive (it may be waiting on a slow stop), the boot is refused.
gate() {
  docker inspect "$C" --format '{{json .Config.Env}}' | python3 -c '
import json, sys
env = set(json.load(sys.stdin))
exp = [l.rstrip("\n") for l in open(sys.argv[1])]
uns = [l.rstrip("\n") for l in open(sys.argv[2])]
bad = ["env-of-record mismatch: " + l for l in exp if l not in env]
bad += ["env-of-record unset name present: " + e for e in sorted(env) if e.split("=", 1)[0] in set(uns)]
for b in bad: print(b)
print("env-of-record gate: %d rows expected, %d unset names, %d failures" % (len(exp), len(uns), len(bad)))
sys.exit(1 if bad else 0)' "$EXPECTED" "$UNSET_NAMES"
}
refuse() { # $1 reason
  echo "REFUSING the boot: $1" >&2
  kill "$RECIPE_PID" 2>/dev/null || true
  docker stop "$C" >/dev/null 2>&1 || true; docker rm "$C" >/dev/null 2>&1 || true
  exit 3
}
GATE_WAIT_S=${GATE_WAIT_S:-600}
waited=0
while ! docker inspect "$C" >/dev/null 2>&1; do
  kill -0 "$RECIPE_PID" 2>/dev/null || break
  [ "$waited" -lt "$GATE_WAIT_S" ] || break
  sleep 1; waited=$((waited + 1))
done
docker inspect "$C" >/dev/null 2>&1 || refuse "no container $C after ${waited}s (recipe $(kill -0 "$RECIPE_PID" 2>/dev/null && echo alive || echo exited)); the env of record was not checked"
gate || refuse "the container env is not the env of record"
wait "$RECIPE_PID"
echo "started $C on :8888 (checkpoint $IMAGE, --spill-gib 0 --prompt-cache-gib $PROMPT_CACHE_GIB); env gate ran and passed"
