#!/usr/bin/env bash
# test-start.sh - host test of the production checkpoint launcher (OTS-1387) with a stub docker and a stub recipe.
# Proves: a clean boot passes the full-row env gate and names the disk flag; a container that drops, changes or
# adds-over a record row is refused (exit 3, container removed); checkpoint.env wins over dev.env; PROMPT_CACHE_GIB=0,
# a missing env file and an EXTRA_ROWS/record collision are refused before anything boots.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail=0; ok() { echo "ok   $1"; }; bad() { echo "FAIL $1"; fail=1; }
mkdir -p "$T/bin" "$T/home/qwen-zig" "$T/home/work" "$T/env" "$T/state"
cat > "$T/bin/docker" <<'D'
#!/usr/bin/env bash
case "$1" in
  image) exit 0 ;;
  ps) [ -f "$T/up" ] && echo qwen38-flash-next-tf; exit 0 ;;
  stop|rm) echo "$1" >> "$T/docker.calls"; rm -f "$T/up" "$T/cenv.json"; exit 0 ;;
  inspect)
    [ -f "$T/cenv.json" ] || exit 1
    case "$*" in *--format*) cat "$T/cenv.json" ;; *) echo true ;; esac; exit 0 ;;
esac
D
cat > "$T/home/qwen-zig/start.sh" <<'R'
#!/usr/bin/env bash
# stub recipe: records argv and writes the container env (every forwarded TENSORFOLD_/TF_ row), optionally mutated
echo "$@" > "$T/recipe.args"; env | grep -E '^(IMAGE|PARALLEL|KV_DTYPE|VISION|CHECKPOINT)=' >> "$T/recipe.args"
[ -n "${LATE:-}" ] && sleep "$LATE"
[ -n "${NOCONTAINER:-}" ] && exit 0
python3 - "$T/cenv.json" "${MUTATE:-}" <<'P'
import json, os, re, sys
rows = sorted(f"{k}={v}" for k, v in os.environ.items() if re.match(r"^(TENSORFOLD|TF_)[A-Z0-9_]+$", k))
m = sys.argv[2]
if m.startswith("drop:"): rows = [r for r in rows if not r.startswith(m[5:] + "=")]
if m.startswith("add:"): rows.append(m[4:])
if m.startswith("alter:"): rows = [r + "x" if r.startswith(m[6:] + "=") else r for r in rows]
json.dump(rows, open(sys.argv[1], "w"))
P
touch "$T/up"; sleep 1
R
chmod +x "$T/bin/docker" "$T/home/qwen-zig/start.sh"
cat > "$T/env/dev.env" <<'E'
# comment
export TENSORFOLD_MEMORY_RESERVE_GIB=6
export TF_FLASHNEXT_HC_Q12=0
export TF_FLASHNEXT_MTP_WEIGHTS=mxfp8
export TF_CUDA_CARVEOUT=0
E
cat > "$T/env/checkpoint.env" <<'E'
export TF_FLASHNEXT_HC_Q12=1
export TF_FLASHNEXT_READOUT_FUSED=1
E
run() { # extra env assignments as args; sets RC and OUT
  rm -f "$T/cenv.json" "$T/up" "$T/docker.calls" "$T/recipe.args"
  OUT=$(env T="$T" PATH="$T/bin:$PATH" HOME="$T/home" STATE="$T/state" ENV_DIR="$T/env" LOCK_HOLDER=0 "$@" bash "$HERE/start.sh" start 2>&1); RC=$?
}
run; [ "$RC" = 0 ] && ok "clean boot passes" || { bad "clean boot rc=$RC: $OUT"; }
grep -q -- '--spill-gib 0 --prompt-cache-gib 4' "$T/recipe.args" && ok "disk flag named (spill 0, cache 4)" || bad "disk flag missing: $(cat "$T/recipe.args")"
grep -q 'PARALLEL=6' "$T/recipe.args" && grep -q 'KV_DTYPE=fp8' "$T/recipe.args" && grep -q 'VISION=1' "$T/recipe.args" && ok "shape defaults" || bad "shape"
python3 -c "import json,sys; r=json.load(open('$T/cenv.json')); sys.exit(0 if 'TF_FLASHNEXT_HC_Q12=1' in r and 'TF_FLASHNEXT_HC_Q12=0' not in r else 1)" && ok "checkpoint.env wins over dev.env" || bad "later file did not win"
echo "$OUT" | grep -q "gate: 5 rows expected, 0 unset names, 0 failures" && ok "gate counted 5 rows, 0 unset" || bad "gate line: $OUT"
for m in drop:TF_CUDA_CARVEOUT alter:TENSORFOLD_MEMORY_RESERVE_GIB drop:TF_FLASHNEXT_HC_Q12; do
  run MUTATE=$m
  [ "$RC" = 3 ] && grep -q '^rm' "$T/docker.calls" && echo "$OUT" | grep -q "env-of-record mismatch" && ok "refused: $m" || bad "not refused ($m) rc=$RC $OUT"
done
run NOCONTAINER=1; [ "$RC" = 3 ] && ! echo "$OUT" | grep -q "gate ran and passed" && echo "$OUT" | grep -q "no container" && ok "recipe exits 0 with no container: refused, no 'passed'" || bad "no-container rc=$RC $OUT"
run LATE=3 GATE_WAIT_S=1; [ "$RC" = 3 ] && ok "container created after the cap: refused" || bad "late container rc=$RC $OUT"
run LATE=2 GATE_WAIT_S=10; [ "$RC" = 0 ] && echo "$OUT" | grep -q "gate ran and passed" && ok "container created within the cap: gate runs and passes" || bad "within-cap rc=$RC $OUT"
run PROMPT_CACHE_GIB=0; [ "$RC" = 2 ] && [ ! -f "$T/recipe.args" ] && ok "cache 0 refused before boot" || bad "cache 0 rc=$RC"
run PROMPT_CACHE_GIB=1; [ "$RC" = 0 ] && grep -q -- '--prompt-cache-gib 1' "$T/recipe.args" && ok "cache 1 passes through" || bad "cache 1"
mv "$T/env/checkpoint.env" "$T/env/x"; run; [ "$RC" = 1 ] && [ ! -f "$T/recipe.args" ] && ok "missing env file refused" || bad "missing env rc=$RC"
mv "$T/env/x" "$T/env/checkpoint.env"
echo 'export TF_FLASHNEXT_WARM_POOL=9' >> "$T/env/checkpoint.env"; run
[ "$RC" = 1 ] && echo "$OUT" | grep -q "also a row of the env of record" && ok "EXTRA_ROWS collision refused" || bad "collision rc=$RC $OUT"
printf 'unset TF_QWEN_PDL\nunset TF_FLASHNEXT_DRAFT_HEAD\nexport TF_FLASHNEXT_BACK=1\nunset TF_FLASHNEXT_BACK\n' >> "$T/env/dev.env"
printf 'export TF_FLASHNEXT_DRAFT_HEAD=3\n' >> "$T/env/checkpoint.env"
sed -i '/WARM_POOL=9/d' "$T/env/checkpoint.env"
run; [ "$RC" = 0 ] && echo "$OUT" | grep -q "gate: 6 rows expected, 2 unset names, 0 failures" && ok "unset rows: last statement wins (re-exported name expected, unset-after-export name not)" || bad "unset accounting rc=$RC $OUT"
run MUTATE=add:TF_QWEN_PDL=1; [ "$RC" = 3 ] && echo "$OUT" | grep -q "unset name present: TF_QWEN_PDL=1" && ok "container carrying an unset name refused" || bad "unset present rc=$RC $OUT"
exit $fail
