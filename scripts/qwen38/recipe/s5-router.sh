#!/usr/bin/env bash
# s5-router.sh - OTS-1912 S5 K-hold router leg (runs on FORGE, in parallel with the spark6 driver).
# Waits for spark6:out/K-key/READY, then: back up CT105 /etc/litellm/config.yaml, set ONLY the qwen3.8-local api_key line to the K key
# (read on spark6, piped into CT105, never printed), restart litellm, one real completion through the router, ROLL BACK (trap, any exit), restart,
# verify sha256 == pre-edit sha, then touch spark6:out/K-CT105-DONE (only after a verified rollback AND a good completion).
set -uo pipefail
S6=${S6:-spark6}; KD=${KD:-work/ckpt-r2-s5/k2}; OUT=$KD/out; CFG=${CFG:-/etc/litellm/config.yaml}
P() { ssh -o BatchMode=yes proxmox "pct exec 105 -- $*"; }
log() { echo "[$(date -Is)] router: $*"; }
wait_guard() { local n=0 i; for i in $(seq 1 18); do n=$(guard "$1"); [ "${n:-0}" -ge 1 ] && break; sleep 5; done; echo "${n:-0}"; }  # poll up to 90 s (OTS-1912: a fixed 15 s wait read 0 while the guard line landed later)
note() { printf '%s\n' "$*" | ssh -o BatchMode=yes "$S6" "cat >> $OUT/K-key/proof.txt"; }   # via stdin: reply text never reaches a remote shell
guard() { P "journalctl -u litellm --no-pager --since '$1 UTC' | grep -c 'local_fallback_guard.*installed on Router'"; }
TS=$(date -u +%Y%m%dT%H%M%SZ); BK=$CFG.ots1912.$TS; EDITED=0; GOOD=0
rollback() {
  [ "$EDITED" = 1 ] || return 0
  trap - EXIT INT TERM
  log "rollback"; P "cp -p $BK $CFG" ; post=$(P "sha256sum $CFG" | cut -c1-64)
  if [ "$post" = "$PRE" ]; then log "rollback sha matches pre-edit sha"; else log "ROLLBACK SHA MISMATCH $post vs $PRE"; note "router rollback sha MISMATCH"; fi
  t=$(date -u '+%Y-%m-%d %H:%M:%S'); P "systemctl restart litellm"
  g=$(wait_guard "$t"); log "guard lines after rollback restart: $g"; note "router rollback: sha $([ "$post" = "$PRE" ] && echo matches || echo MISMATCH), guard line after restart = $g"
  EDITED=0
  if [ "$post" = "$PRE" ] && [ "${GOOD:-0}" = 1 ] && [ "${g:-0}" -ge 1 ]; then ssh -o BatchMode=yes "$S6" "touch $OUT/K-CT105-DONE"; log "K-CT105-DONE touched"; fi
}
ssh -o BatchMode=yes "$S6" "test ! -e $OUT/K-key/READY && test ! -e $OUT/WINDOW-DONE && test -s $KD/k.key" || { log "refusing: stale READY/WINDOW-DONE in $S6:$OUT, or no $KD/k.key; start me BEFORE the driver, on a fresh out/"; exit 1; }   # OTS-1912: a stale READY would make me edit CT105 before the K boot
log "waiting for $S6:$OUT/K-key/READY"
for _ in $(seq 1 3000); do
  ssh -o BatchMode=yes "$S6" "test -f $OUT/K-key/READY" && break
  ssh -o BatchMode=yes "$S6" "test -f $OUT/WINDOW-DONE" && { log "window done without a K boot; nothing edited"; exit 0; }
  sleep 20
done
ssh -o BatchMode=yes "$S6" "test -f $OUT/K-key/READY" || { log "timeout, nothing edited"; exit 1; }
trap rollback EXIT INT TERM
PRE=$(P "sha256sum $CFG" | cut -c1-64); P "cp -p $CFG $BK"; log "backup $BK pre-sha ${PRE:0:12}"
# edit ONLY the qwen3.8-local api_key line; the key comes from spark6 over stdin and is never printed
ssh -o BatchMode=yes "$S6" "cat $KD/k.key" | ssh -o BatchMode=yes proxmox "pct exec 105 -- python3 -c \"
import sys,re
key=sys.stdin.read().strip()
L=open('$CFG').read().split('\n'); i=[n for n,l in enumerate(L) if l.strip()=='- model_name: qwen3.8-local'][0]
j=next(n for n in range(i+1,len(L)) if L[n].strip().startswith('api_key:'))
assert not any(l.strip().startswith('- model_name') for l in L[i+1:j])
L[j]=re.sub(r'api_key:.*','api_key: '+key,L[j]); open('$CFG.new','w').write('\n'.join(L))\"" || { log "edit failed"; exit 1; }
nd=$(P "sh -c 'diff $CFG $CFG.new | grep -c \"^<\"'"); [ "$nd" = 1 ] || { log "diff is $nd changed lines, expected 1; aborting"; P "rm -f $CFG.new"; exit 1; }
EDITED=1; P "mv $CFG.new $CFG"; log "edited exactly 1 line (value redacted)"
t=$(date -u '+%Y-%m-%d %H:%M:%S'); P "systemctl restart litellm"
g=$(wait_guard "$t"); log "guard line after edit restart: $g"; [ "${g:-0}" -ge 1 ] || { note "router: guard line NOT seen after edit restart"; exit 1; }
# completion through the router, master key read inside the container, never printed
res=$(P "sh -c 'MK=\$(V=\$(awk \"/master_key:/ {print \\\$2; exit}\" $CFG); V=\${V#os.environ/}; set -a; . /etc/litellm/.env; set +a; eval echo \\\$\$V); curl -s -m 120 -w \"\\n%{http_code}\" -H \"Authorization: Bearer \$MK\" -H \"Content-Type: application/json\" http://127.0.0.1:4000/v1/chat/completions -d \"{\\\"model\\\":\\\"qwen3.8-local\\\",\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"Say OK.\\\"}],\\\"max_tokens\\\":8,\\\"temperature\\\":0}\"'")
code=$(echo "$res" | tail -1); body=$(echo "$res" | sed '$d'); bytes=${#body}
model=$(echo "$body" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('model'),'|',repr(d['choices'][0]['message']['content'])[:40])" 2>&1 | head -1)
qwen=no; echo "$model" | grep -qi qwen && ! echo "$model" | grep -qi 'ds4' && qwen=yes
log "router completion http $code bytes $bytes model/reply: $model qwen=$qwen"
note "router completion via CT105 qwen3.8-local: http $code, reply bytes $bytes, model|reply $model, qwen-not-fallback = $qwen"
[ "$code" = 200 ] && [ "$qwen" = yes ] && GOOD=1
exit 0
