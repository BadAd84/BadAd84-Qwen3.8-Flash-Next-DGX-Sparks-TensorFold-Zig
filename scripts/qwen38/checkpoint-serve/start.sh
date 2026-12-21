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
# holds ~/work/gpu.lock boots with LOCK_HOLDER=0.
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

case "${1:-start}" in
  stop)
    docker stop "$C" >/dev/null 2>&1 || true
    docker rm "$C" >/dev/null 2>&1 || true
    exit 0
    ;;
  restart) "$0" stop ;;
  start) ;;
  *) echo "usage: $0 [start|stop|restart]" >&2; exit 2 ;;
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
