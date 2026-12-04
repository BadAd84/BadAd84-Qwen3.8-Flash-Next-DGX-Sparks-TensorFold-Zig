#!/usr/bin/env bash
# On forge, from cron every minute: keep $LOGDIR/AGENT-ARCHIVED on a serve's head host while the pool's Multica agent
# (POOL_AGENT_ID in the config) is archived, and remove it when the agent is restored. serve-supervise.sh holds off
# while the file exists: every GPU window archives the pool's agent first (tensorfold-benchmarking: "Per window"), and
# the Sparks have no Multica identity to ask themselves.
# It writes only on a change, and re-asserts the current state every 10 minutes (a host that rebooted, a file someone
# removed). If Multica cannot be read it changes nothing. If this job stops, the marker stays as it last was: an
# archived pool keeps its supervisor held, which is the safe side; spark-health shows the supervisor's paused reason.
# Usage: serve-holdsync.sh <config>...      cron: * * * * * $HOME/.local/lib/serve-supervision/serve-holdsync.sh <conf>...
set -u
MULTICA=${MULTICA:-/usr/local/bin/multica}
STATE=${STATE:-$HOME/.local/state/serve-holdsync}
mkdir -p "$STATE"
cd "$HOME" || exit 1          # the CLI refuses agent task workdirs; cron starts in $HOME anyway
for conf in "$@"; do
  (
    # shellcheck source=/dev/null
    . "$conf"
    : "${NAME:?} ${LOGDIR:?} ${POOL_AGENT_ID:?}"
    js=$("$MULTICA" agent get "$POOL_AGENT_ID" --output json 2>/dev/null) || exit 0
    # fail closed: no archived_at key (or unparseable output) means "unknown": leave the marker as it is. An explicit
    # null is the active state.
    line=$(python3 -I -c 'import json,sys; d=json.load(sys.stdin)
if "archived_at" not in d: sys.exit(1)
a=d["archived_at"]; print(("1 %s archived at %s" % (d.get("name"), a)) if a else "0 -")' <<<"$js" 2>/dev/null) || exit 0
    want=${line%% *} what=${line#* }
    have=$(cat "$STATE/$NAME" 2>/dev/null)
    age=$(( $(date +%s) - $(stat -c %Y "$STATE/$NAME" 2>/dev/null || echo 0) ))
    [[ "$want" == "$have" ]] && (( age < 600 )) && exit 0
    logrel=${LOGDIR#"$HOME"/}
    if [[ "$want" == 1 ]]; then cmd="mkdir -p ~/$logrel && echo '$what (serve-holdsync on forge, $(date -u +%FT%TZ))' > ~/$logrel/AGENT-ARCHIVED"
    else cmd="rm -f ~/$logrel/AGENT-ARCHIVED"; fi
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "${FORGE_HOSTS[0]}" "$cmd"; then
      echo "$want" > "$STATE/$NAME"
      [[ "$want" == "$have" ]] || echo "$(date -u +%FT%TZ) $NAME: AGENT-ARCHIVED $([[ $want == 1 ]] && echo "set ($what)" || echo removed) on ${FORGE_HOSTS[0]}"
    fi
  )
done
