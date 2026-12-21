#!/usr/bin/env bash
# OTS-2044 bench entry point. Same cells for any OpenAI-compatible endpoint.
#   bench.sh --endpoint URL --api-key K --model NAME --out DIR [--quick] [--estimate] [--cells a,b] ...
# Full list of options: bench.sh --help.  Writes DIR/results.json and DIR/results.md.
set -euo pipefail
exec python3 -I "$(dirname "$(readlink -f "$0")")/ots2044_bench.py" "$@"
