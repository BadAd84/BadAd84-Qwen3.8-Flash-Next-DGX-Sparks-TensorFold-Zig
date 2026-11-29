#!/usr/bin/env bash
# check-knob-cites-selftest.sh: prove check-knob-cites.py passes the real files and fails a cite moved three rows.
#
# The real dev.env and register.env must pass. Then one docs/KNOB-COVERAGE.md:N cite in a copy of each file is
# moved to N+3 (the drift a three-line insert above the row causes); the gate must fail that copy and name the
# moved cite. Prints one line a case and SELFTEST-OK, or SELFTEST-BAD n and exit 1.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
GATE=$HERE/check-knob-cites.py
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
FAIL=0

proof() { # name expected actual
  if [ "$2" = "$3" ]; then
    echo "CITE-SELFTEST $1 ok [$3]"
  else
    echo "CITE-SELFTEST $1 FAILED want [$2] got [$3]"
    FAIL=$((FAIL + 1))
  fi
}

shift_first_cite() { # src dst file-kind: writes dst with the first cite moved three rows, prints its new line
  python3 - "$1" "$2" <<'PY'
import re
import sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
m = re.search(r"docs/KNOB-COVERAGE\.md:(\d+)", text)
moved = int(m.group(1)) + 3
text = text[:m.start(1)] + str(moved) + text[m.end(1):]
open(dst, "w", encoding="utf-8").write(text)
print(moved)
PY
}

ENV_DIR=$HERE

python3 "$GATE" > "$T/real.out" 2>&1
proof real-files-pass 0 "$?"

N=$(shift_first_cite "$ENV_DIR/register.env" "$T/register.env")
python3 "$GATE" --register "$T/register.env" > "$T/reg.out" 2>&1
proof register-cite-off-by-three-fails 1 "$?"
proof register-names-the-cite 1 "$(grep -c "KNOB-COVERAGE.md:$N but row $N is " "$T/reg.out" || true)"

N=$(shift_first_cite "$ENV_DIR/dev.env" "$T/dev.env")
python3 "$GATE" --dev "$T/dev.env" > "$T/dev.out" 2>&1
proof dev-cite-off-by-three-fails 1 "$?"
proof dev-names-the-cite 1 "$(grep -c "KNOB-COVERAGE.md:$N but row $N is " "$T/dev.out" || true)"

if [ "$FAIL" = 0 ]; then
  echo "SELFTEST-OK 5"
  exit 0
fi
echo "SELFTEST-BAD $FAIL"
exit 1
