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
#   --check    only verify that the caller holds LOCK (exit 0, or 3 when refused); never call docker. For
#              drivers whose stop goes through a recipe's own stop.sh.
#   TIMEOUT_SECS (env)  passed to `docker stop -t` when set
#
# "Holds" means: some process in the caller's tree (this process and its ancestors) has an open fd
# on the lock file (same dev:inode) whose /proc/PID/fdinfo/FD shows a `lock:` FLOCK line. The
# kernel lists in fdinfo only locks HELD on that open file description, never waiters (`->`), so
# this separates holding from waiting. It covers `flock LOCK cmd` / `flock -o` (the fd sits in the
# flock parent) and the fd pattern `exec 9>LOCK; flock 9` / `( flock -n 9 ...) 9>LOCK`, where the
# pid in /proc/locks is the short-lived flock binary, already gone. /proc/locks is used only to
# name the current holder in the refusal. Ancestors we cannot read (root's sshd/systemd) are skipped.
# Exit codes: 0 stopped (or --check passed), 2 usage, 3 refused (nothing touched), else docker's own.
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

want=$(stat -L -c %d:%i "$LOCK") || exit 3
ino=${want#*:}
key=":$ino"   # /proc/locks prints dev:ino as %02x:%02x:%ld with a dev that differs from stat's, so naming only

ppid_of() { # pid -> parent pid (comm may contain spaces/parens: cut at the last ')')
  local s; s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  s=${s##*) }; set -- $s; echo "$2"
}
# print "pid fd" of the first fd in the caller tree that holds a FLOCK on the lock file
tree_holds() {
  local p=$$ fd n
  while [ -n "$p" ] && [ "$p" -gt 0 ] 2>/dev/null; do
    for fd in /proc/$p/fd/*; do
      n=${fd##*/}
      [ "$(stat -L -c %d:%i "$fd" 2>/dev/null)" = "$want" ] || continue
      if grep -qE '^lock:[[:space:]]+[0-9]+: FLOCK ' "/proc/$p/fdinfo/$n" 2>/dev/null; then
        echo "$p $n"; return 0
      fi
    done
    p=$(ppid_of "$p") || break
  done
  return 1
}

if hit=$(tree_holds); then
  if [ "$check" = 1 ]; then echo "OK: caller tree holds $LOCK (pid ${hit% *} fd ${hit#* })"; exit 0; fi
  if [ "$mode" = rm ]; then exec docker rm -f "$CN"; fi
  if [ -n "${TIMEOUT_SECS:-}" ]; then exec docker stop -t "$TIMEOUT_SECS" "$CN"; fi
  exec docker stop "$CN"
fi

# refused: name the current holder from /proc/locks (waiters, marked `->`, are not holders)
holders=$(awk -v k="$key" '$2 == "FLOCK" && substr($6, length($6) - length(k) + 1) == k { print $5 }' /proc/locks 2>/dev/null)
if [ -n "$holders" ]; then
  who=
  for h in $holders; do
    if [ -r "/proc/$h/cmdline" ]; then who="$who holder pid $h: $(tr '\0' ' ' < "/proc/$h/cmdline")
"
    else who="$who holder pid $h (exited; lock held via an inherited fd by some other process)
"; fi
  done
  echo "REFUSED: $LOCK is held by another process, not by this caller or its ancestors (no fd in the caller tree holds it); $CN not touched." >&2
  printf '%s' "$who" >&2
else
  waiters=$(awk -v k="$key" '$2 == "->" && $3 == "FLOCK" && substr($7, length($7) - length(k) + 1) == k { print $6 }' /proc/locks 2>/dev/null | tr '\n' ' ')
  echo "REFUSED: nobody holds $LOCK${waiters:+ (only waiters: $waiters)}; take flock on it first. $CN not touched." >&2
fi
exit 3
