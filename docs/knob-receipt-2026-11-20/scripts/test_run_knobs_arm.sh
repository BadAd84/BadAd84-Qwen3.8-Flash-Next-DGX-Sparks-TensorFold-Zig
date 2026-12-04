#!/usr/bin/env bash
# The arm verdict must never accept a boot whose guard failed (OTS-597 0b; OTS-632 rework): a successful start
# writes boot_rc 0, the guard then rewrites it to 4 (boot()), and arm_ok reads the last boot_rc line.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=run_knobs_arm.sh
. "$HERE/run_knobs_arm.sh"

fail=0
ok() { printf 'ok   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1"; fail=1; }
expect() { # name want got
  if [ "$3" = "$2" ]; then ok "$1"; else bad "$1 (want $2, got $3)"; fi
}

OUT=$(mktemp -d)
LOG=$OUT/test.log
MI=img
log() { echo "$*" >> "$LOG"; }
foreign() { echo 0; }
down() { :; }
pass_a() { return 0; }

# arm_ok reads the last boot_rc: the pre-fix artifact shape (start 0, guard 4) is a failed boot.
d=$OUT/a1; mkdir -p "$d"; printf 'boot_rc 0\nboot_rc 4\n' > "$d/boot_time.txt"
arm_ok "$d" 0; expect "arm_ok: boot_rc 0 then 4 is a failed boot" 1 $?
d=$OUT/a2; mkdir -p "$d"; printf 'boot_rc 4\n' > "$d/boot_time.txt"
arm_ok "$d" 0; expect "arm_ok: boot_rc 4 alone fails" 1 $?
d=$OUT/a3; mkdir -p "$d"; printf 'boot_rc 0\n' > "$d/boot_time.txt"
arm_ok "$d" 0; expect "arm_ok: boot_rc 0 passes" 0 $?
arm_ok "$d" 1; expect "arm_ok: a failed probe is status 3" 3 $?
( foreign() { echo 2; }; arm_ok "$d" 0; exit $? ); expect "arm_ok: foreign requests are status 2" 2 $?
d=$OUT/a4; mkdir -p "$d"
arm_ok "$d" 0; expect "arm_ok: no boot_time.txt fails" 1 $?

# run_arm: a successful start plus a failed guard must end ARM-FAILED, never ARM-OK.
boot() { local d=$1; mkdir -p "$d"; printf 'boot_rc 0\nboot_rc 4\n' > "$d/boot_time.txt"; return 1; }
run_arm guardfail A 1 131072 ""; expect "run_arm: a failed guard fails the arm" 1 $?
if grep -q '^ARM-OK guardfail' "$LOG"; then bad "run_arm: logged ARM-OK for a failed guard"; else ok "run_arm: no ARM-OK for a failed guard"; fi
if grep -q '^ARM-FAILED guardfail after 2 attempts' "$LOG"; then ok "run_arm: ARM-FAILED recorded"; else bad "run_arm: no ARM-FAILED line"; fi

# control: a clean boot and probe is ARM-OK.
boot() { local d=$1; mkdir -p "$d"; printf 'boot_rc 0\n' > "$d/boot_time.txt"; return 0; }
run_arm clean A 1 131072 ""; expect "run_arm: a clean arm passes" 0 $?
if grep -q '^ARM-OK clean' "$LOG"; then ok "run_arm: ARM-OK logged for a clean arm"; else bad "run_arm: no ARM-OK for a clean arm"; fi

rm -rf "$OUT"
if [ "$fail" = 0 ]; then echo "SELFTEST-OK 11"; exit 0; fi
echo "SELFTEST-FAILED"; exit 1
