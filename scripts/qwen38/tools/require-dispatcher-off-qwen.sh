#!/usr/bin/env bash
# require-dispatcher-off-qwen.sh - refuse a spark6 Qwen window unless the Dispatcher agent is on ds4.1-local (OTS-652).
# On 2026-12-03 two spark6 windows (OTS-597, OTS-565 B'') stopped production Qwen while the Dispatcher
# (775d25a9-...) was still on qwen3.8-local; its runs failed with `Connection error` (OTS-650). The rule was written
# down in tensorfold-benchmarking and still skipped, so the launcher enforces it.
#
# Runs on FORGE (where the multica CLI is), called by launch-spark6-window.sh before any ssh/scp to spark6. Do NOT
# call it inside a window driver: spark6 has no multica CLI, so it would refuse every window there.
# Exit codes: 0 Dispatcher model is ds4.1-local; 3 refused (wrong model, CLI failed, model missing/unparseable).
# Fails closed. Touches nothing: no lock, no docker.
#
# Env: MULTICA_CLI_PATH  CLI to call (the daemon sets it; falls back to `multica`). No model override and no
#      configurable wanted model: a stray env var cannot turn the guard into a pass.
set -u
ID=775d25a9-a763-45d0-9475-f1414b52df2f
WANT=ds4.1-local
refuse() {
  echo "REFUSED: $1" >&2
  echo "REFUSED: move the Dispatcher ($ID) to $WANT first, then re-run. gpu.lock not taken, production not stopped." >&2
  exit 3
}

cli=${MULTICA_CLI_PATH:-multica}
json=$("$cli" agent get "$ID" --output json 2>/dev/null) || refuse "'agent get $ID' failed (cannot read the Dispatcher's model)"
model=$(printf '%s' "$json" | python3 -c 'import json,sys
m=json.load(sys.stdin).get("model")
print(m if isinstance(m,str) else "")' 2>/dev/null) || refuse "'agent get $ID' output was not parseable JSON"
[ -n "$model" ] || refuse "the Dispatcher's model field is missing or empty"
[ "$model" = "$WANT" ] || refuse "the Dispatcher is on '$model', not '$WANT'"
echo "dispatcher-guard: Dispatcher $ID is on $model; window may proceed"
