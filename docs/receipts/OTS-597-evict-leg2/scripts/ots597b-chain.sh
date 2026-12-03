#!/usr/bin/env bash
# ots597b-chain.sh - detached chain: build (serving stays up) -> open window -> driver -> restore (always). Writes CHAIN-DONE.
B=$HOME/work/ots597b
REASON=unknown
cd "$B" || exit 1
echo "chain pid $$ start $(date -Is)" > "$B/CHAIN-PID"
trap 'echo "reason=$REASON exit=$? at $(date -Is)" > "$B/CHAIN-DONE"' EXIT
for f in ots597b-open.sh ots597b-driver.sh ots597b-restore.sh ots597b-lib.sh ots597b-start.sh ots597b-build.sh; do bash -n "$B/$f" || { REASON="syntax-$f"; exit 2; }; done
if ! docker image inspect tensorfold-qwen38:ots597b-evict >/dev/null 2>&1; then
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 14 ]; do sleep 10; done
  bash "$B/ots597b-build.sh"; BRC=$?
  [ "$BRC" = 0 ] || { REASON="build-failed-rc$BRC-production-untouched"; exit 3; }
fi
docker image inspect tensorfold-qwen38:ots597b-evict -f '{{.Id}}' > "$B/image-id.expected"
echo "BUILD-READY $(date -Is)" > "$B/BUILD-READY"
# platform steps (archive Junior, move the Dispatcher) happen before GO is written
for i in $(seq 1 1080); do [ -f "$B/GO" ] && break; sleep 10; done
[ -f "$B/GO" ] || { REASON="no-GO-in-3h-production-untouched"; exit 4; }
bash "$B/ots597b-open.sh" > "$B/open.nohup" 2>&1; ORC=$?
if [ "$ORC" != 0 ]; then
  H=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8888/health)
  if [ "$H" = 200 ]; then REASON="open-failed-rc$ORC-production-still-healthy"; exit 1; fi
  REASON="open-failed-rc$ORC-restoring"; bash "$B/ots597b-restore.sh" > "$B/restore.nohup" 2>&1; exit 1
fi
HARD_MIN=150 bash "$B/ots597b-driver.sh" > "$B/driver.nohup" 2>&1; DRC=$?
bash "$B/ots597b-restore.sh" > "$B/restore.nohup" 2>&1; RRC=$?
REASON="driver-rc$DRC restore-rc$RRC status=$(cat "$B/STATUS" 2>/dev/null)"
exit $((DRC+RRC))
