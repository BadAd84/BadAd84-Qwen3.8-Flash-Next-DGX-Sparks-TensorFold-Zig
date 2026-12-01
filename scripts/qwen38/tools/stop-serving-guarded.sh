#!/usr/bin/env bash
# stop-serving-guarded.sh - stop (or remove) the serving container ONLY if the calling process
# tree holds the gpu.lock (OTS-542). On 2026-12-01 ~04:05Z an OTS-79 follow-up driver stopped
# spark6's production container while OTS-537's window held ~/work/gpu.lock. The rule is
# lock first, stop second; nothing enforced it. This is the enforcement for the stop step.
#
# usage: stop-serving-guarded.sh [--rm] [--check] LOCK CONTAINER
#   LOCK       lock file (the real one is ~/work/gpu.lock; tests pass a scratch file)
#   CONTAINER  container to stop
#   --rm       `docker rm -f` instead of `docker stop`
#   --check    only verify that the caller holds LOCK (exit 0/1); never call docker. For
#              drivers whose stop goes through a recipe's own stop.sh.
#   TIMEOUT_SECS (env)  passed to `docker stop -t` when set
#
# "Holds" means /proc/locks shows a HOLDING FLOCK (a line without `->`) on the lock file's
# dev:inode whose owner pid is this process or one of its ancestors. A `->` line is a WAITER and
# never counts. Exit codes: 0 stopped (or --check passed), 2 usage, 3 refused (nothing touched),
# else docker's own status.
set -u

mode=stop check=0
while [ $# -gt 0 ]; do
  case "$1" in
    --rm) mode=rm; shift ;;
    --check) check=1; shift ;;
    --) shift; break ;;
    -*) echo "stop-serving-guarded: unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -eq 2 ] || { echo "usage: stop-serving-guarded.sh [--rm] [--check] LOCK CONTAINER" >&2; exit 2; }
LOCK=$1 CN=$2
[ -e "$LOCK" ] || { echo "REFUSED: lock file $LOCK does not exist, so nobody holds it; $CN not touched" >&2; exit 3; }

ino=$(stat -L -c %i "$LOCK") || exit 3
# /proc/locks prints dev:ino as %02x:%02x:%ld. Match the inode only: on btrfs/overlay stat's
# st_dev differs from the superblock dev /proc/locks shows (measured 55 vs 00:31), so a dev match
# would never hit. A same-inode lock on another filesystem owned by our own ancestor is not a
# realistic false positive for a purpose-made gpu.lock.
key=":$ino"

# holding FLOCK owner pids on this lock (waiters, marked `->`, are excluded)
holders=$(awk -v k="$key" '$2 == "FLOCK" && substr($6, length($6) - length(k) + 1) == k { print $5 }' /proc/locks 2>/dev/null)

ppid_of() { # pid -> parent pid (comm may contain spaces/parens: cut at the last ')')
  local s; s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  s=${s##*) }; set -- $s; echo "$2"
}
mine=" "
p=$$
while [ -n "$p" ] && [ "$p" -gt 0 ] 2>/dev/null; do
  mine="$mine$p "
  p=$(ppid_of "$p") || break
done

for h in $holders; do
  case "$mine" in *" $h "*)
    if [ "$check" = 1 ]; then echo "OK: caller tree holds $LOCK (pid $h)"; exit 0; fi
    if [ "$mode" = rm ]; then exec docker rm -f "$CN"; fi
    if [ -n "${TIMEOUT_SECS:-}" ]; then exec docker stop -t "$TIMEOUT_SECS" "$CN"; fi
    exec docker stop "$CN" ;;
  esac
done

if [ -n "$holders" ]; then
  who=
  for h in $holders; do
    who="$who holder pid $h: $(tr '\0' ' ' < "/proc/$h/cmdline" 2>/dev/null)
"
  done
  echo "REFUSED: $LOCK is held by another process, not by this caller or its ancestors; $CN not touched." >&2
  printf '%s' "$who" >&2
else
  waiters=$(awk -v k="$key" '$2 == "->" && $3 == "FLOCK" && substr($7, length($7) - length(k) + 1) == k { print $6 }' /proc/locks 2>/dev/null | tr '\n' ' ')
  echo "REFUSED: nobody holds $LOCK${waiters:+ (only waiters: $waiters)}; take flock on it first. $CN not touched." >&2
fi
exit 3
