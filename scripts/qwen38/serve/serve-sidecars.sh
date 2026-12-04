#!/usr/bin/env bash
# Install, start, stop or show one serve's sidecars, from forge: serve-supervise.sh on the head host (rank 0) and
# serve-evidence.sh on every rank host, each a user systemd unit (Restart=always). spark1-3 and spark6 run a user
# systemd manager with Linger=yes, so the units start at boot without a login and come back 30 s after they end;
# no sudo and no cron needed. spark4 runs one too since OTS-737 (it hosts the DeepSeek pair's units, not these).
# Never run `systemd-analyze --user verify` against the live runtime dir: systemd 255 rebinds
# $XDG_RUNTIME_DIR/systemd/private and leaves a dead socket, cutting off `systemctl --user` (OTS-737). To verify a
# unit, give it a scratch dir: XDG_RUNTIME_DIR=$(mktemp -d) systemd-analyze --user verify <unit>.
#   deploy     copy serve-supervise.sh, serve-evidence.sh and the config to ~/.local/lib/serve-supervision/ on every
#              rank host, write the units, enable and (re)start them; prints the deployed sha256s
#   start|stop start or stop every unit (stop leaves them enabled: they come back at the next boot)
#   status     each unit's state, the supervisor's last status line and the last alerts
#   uninstall  disable and remove the units (the logs in LOGDIR stay)
# Usage (on forge, from the directory holding the scripts): serve-sidecars.sh <config> deploy|start|stop|status|uninstall
# Units: <NAME>-supervise.service (rank 0 host), <NAME>-evidence.service (each rank host, for its own rank).
set -u
CONF=${1:?usage: serve-sidecars.sh <config> deploy|start|stop|status|uninstall}
ACTION=${2:-status}
BIN=$(dirname "$(readlink -f "$0")")
# shellcheck source=/dev/null
. "$CONF"
: "${NAME:?} ${LOGDIR:?}"
FORGE_HOSTS=("${FORGE_HOSTS[@]:?config sets FORGE_HOSTS}")
CONF_BASE=$(basename "$CONF")
LIB='$HOME/.local/lib/serve-supervision'
LOGNAME_DIR=${LOGDIR#"$HOME"/}
rssh() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$@"; }
units_for() { (( $1 == 0 )) && echo "$NAME-supervise.service $NAME-evidence.service" || echo "$NAME-evidence.service"; }

unit() { # kind (supervise|evidence), rank
  local exec kill=control-group
  if [[ $1 == supervise ]]; then exec="serve-supervise.sh %h/.local/lib/serve-supervision/$CONF_BASE"; kill=process
  else exec="serve-evidence.sh %h/.local/lib/serve-supervision/$CONF_BASE $2"; fi
  cat <<EOF
# Installed by serve-sidecars.sh ($NAME, OTS-733). Remove with: serve-sidecars.sh $CONF_BASE uninstall (on forge)
[Unit]
Description=$NAME serve $1 (rank $2)

[Service]
Type=simple
ExecStart=/bin/bash %h/.local/lib/serve-supervision/$exec
Restart=always
RestartSec=30
# supervise: a restart of this unit must not kill a recipe start it is waiting on
KillMode=$kill
StandardOutput=append:%h/$LOGNAME_DIR/$1.log
StandardError=inherit

[Install]
WantedBy=default.target
EOF
}

case "$ACTION" in
  deploy)
    for r in "${!FORGE_HOSTS[@]}"; do
      h=${FORGE_HOSTS[$r]}
      rssh "$h" "mkdir -p $LIB \$HOME/.config/systemd/user \$HOME/$LOGNAME_DIR" || { echo "[$h] unreachable"; exit 1; }
      scp -q -o BatchMode=yes "$BIN/serve-supervise.sh" "$BIN/serve-evidence.sh" "$CONF" "$h:.local/lib/serve-supervision/" || exit 1
      { unit evidence "$r" | rssh "$h" "cat > \$HOME/.config/systemd/user/$NAME-evidence.service"; } || exit 1
      if (( r == 0 )); then { unit supervise 0 | rssh "$h" "cat > \$HOME/.config/systemd/user/$NAME-supervise.service"; } || exit 1; fi
      rssh "$h" "chmod +x $LIB/*.sh && systemctl --user daemon-reload && systemctl --user enable $(units_for "$r") 2>&1 | grep -v Created; systemctl --user restart $(units_for "$r") && cd $LIB && sha256sum serve-supervise.sh serve-evidence.sh $CONF_BASE && systemctl --user is-active $(units_for "$r")" |
        sed "s/^/[$h] /"
    done ;;
  start|stop)
    for r in "${!FORGE_HOSTS[@]}"; do
      rssh "${FORGE_HOSTS[$r]}" "systemctl --user $ACTION $(units_for "$r"); systemctl --user is-active $(units_for "$r")" | sed "s/^/[${FORGE_HOSTS[$r]}] /"
    done ;;
  status)
    for r in "${!FORGE_HOSTS[@]}"; do
      rssh "${FORGE_HOSTS[$r]}" "for u in $(units_for "$r"); do echo \"\$u: \$(systemctl --user is-active \$u) since \$(systemctl --user show -p ActiveEnterTimestamp --value \$u)\"; done
        [ -e \$HOME/$LOGNAME_DIR/supervise.status ] && echo \"supervisor: \$(cat \$HOME/$LOGNAME_DIR/supervise.status)\"
        grep -h ' ALERT ' \$HOME/$LOGNAME_DIR/ALERTS.log 2>/dev/null | tail -3" | sed "s/^/[${FORGE_HOSTS[$r]}] /"
    done ;;
  uninstall)
    for r in "${!FORGE_HOSTS[@]}"; do
      rssh "${FORGE_HOSTS[$r]}" "systemctl --user disable --now $(units_for "$r") 2>&1; cd \$HOME/.config/systemd/user && rm -f $(units_for "$r"); systemctl --user daemon-reload; echo removed" | sed "s/^/[${FORGE_HOSTS[$r]}] /"
    done ;;
  *) echo "usage: serve-sidecars.sh <config> deploy|start|stop|status|uninstall" >&2; exit 2 ;;
esac
