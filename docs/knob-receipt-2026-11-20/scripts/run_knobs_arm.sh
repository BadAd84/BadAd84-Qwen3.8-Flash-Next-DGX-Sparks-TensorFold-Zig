#!/usr/bin/env bash
# run_knobs.sh's arm verdict, sourced by the window driver and by test_run_knobs_arm.sh.
#
# The caller supplies log, boot, pass_a/pass_b/pass_p/pass_d, down, foreign, OUT and MI. The boot's verdict is the
# last `boot_rc` line in its boot_time.txt: a guard failure after a successful start rewrites the start's rc 0
# (boot() does), so a dropped override can never leave an artifact that arm_ok accepts (OTS-597 0b, OTS-632 rework).

arm_ok() { # dir probe_rc -> 0 ok, 1 boot, 2 foreign requests, 3 probe rc
  local d=$1 prc=${2:-0}
  [ "$prc" = 0 ] || return 3
  [ "$(grep '^boot_rc ' "$d/boot_time.txt" 2>/dev/null | tail -1)" = "boot_rc 0" ] || return 1
  [ "$(foreign "$d")" = 0 ] || return 2
  return 0
}

run_arm() { # arm passes parA ctxA overrides
  local arm=$1 passes=$2 parA=$3 ctxA=$4 ovs=$5 d=$OUT/$1
  local st prc attempt sub
  for attempt in 1 2; do
    rm -rf "$d"
    prc=0
    st=0
    case "$passes" in
    *A*)
      if boot "$d/a" "$MI" "$parA" "$ctxA" "$ovs"; then pass_a "$d/a" "$parA" "$ctxA" || prc=$?; else st=1; fi
      down "$d/a"
      arm_ok "$d/a" "$prc"; st=$?
      ;;
    esac
    if [ "$st" = 0 ] && [[ "$passes" == *B* ]]; then
      prc=0
      if boot "$d/b" "$MI" 4 131072 "$ovs" --prompt-cache-gib 0; then pass_b "$d/b" "$d/a" || prc=$?; else st=1; fi
      down "$d/b"
      arm_ok "$d/b" "$prc"; st=$?
    fi
    if [ "$st" = 0 ] && [[ "$passes" == *P* ]]; then
      prc=0
      if boot "$d/p" "$MI" 1 131072 "$ovs" --prompt-cache-gib 0; then pass_p "$d/p" || prc=$?; else st=1; fi
      down "$d/p"
      arm_ok "$d/p" "$prc"; st=$?
    fi
    if [ "$st" = 0 ] && [[ "$passes" == *D* ]]; then
      prc=0
      if boot "$d/d" "$MI" 2 131072 "$ovs"; then pass_d "$d/d" || prc=$?; else st=1; fi
      down "$d/d"
      arm_ok "$d/d" "$prc"; st=$?
    fi
    [ "$st" = 0 ] && { log "ARM-OK $arm $(date -Is)"; return 0; }
    log "ARM-RETRY $arm attempt $attempt status $st (1 boot, 2 foreign, 3 probe); rerunning on fresh boots"
    mv "$d" "$d.rejected$attempt"
  done
  log "ARM-FAILED $arm after 2 attempts"
  return 1
}
