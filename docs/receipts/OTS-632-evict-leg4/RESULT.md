# OTS-632 leg 4: `decayed_resume` on the renumbered tree (0052 qmmf-ldo + 0053/0054/0055 eviction stack), spark6, 2026-12-04 01:15-02:07Z

Image `tensorfold-qwen38:ots632l4-evict` (`sha256:7223109e31395bc8ebc34b9d8c6cd4b37e594471130282eedb35dd7733cf05f0`): pristine `b25ea98de` +
`patches/main-b25ea98de-r5-dev` (43 patches), branch `agent/engineer-claude-sonnet-adam/ots-632-renumber` @ `ff4c5d33ea6642e7794b70af959077f48061b36b`
(the OTS-632 stack renumbered onto main `6302eeffeb`), `apply.sh` tree `e7effa8091a357e78c215c9e1b6c83796d2c1aad` (checked before the build), binary sha256
`210250b23c0d6c69a31bdb6a635ced3c6af8faa2259d2b588753d0f689ed8fae`. Same drivers as leg 3 (`scripts/`, renamed ots632l4), same recipe: boots A B B A
(A `TF_CACHE_EVICT=main`, B `decayed_resume`), 4 GiB pool, `--runs 3`, seeded prompts, cache-off cold boot `99-COLD`. `TF_QMMF_LDO` (0052) is in the tree
but absent from production's base env, so every boot including the cold one runs its engine default: equal on both arms.

## Verdict: pass on every part of the rule

| arm (boot) | A3 TTFT, median of 3 | A3 cached_tokens | evictions/run | boot policy counter | boot `credited_victims` | A1 == A3 == cold |
|---|---|---|---|---|---|---|
| main 01-A | 3.634 s | 2, 2, 2 | 26 | main 178, decayed_resume 0 | 0 | 3/3 |
| decayed_resume 02-B | 0.075 s | 8666, 8658, 8623 | 25 | decayed_resume 173, main 0 | 2 | 3/3 |
| decayed_resume 03-B | 0.074 s | 8666, 8658, 8623 | 25 | decayed_resume 173, main 0 | 3 | 3/3 |
| main 04-A | 3.641 s | 2, 2, 2 | 26 | main 176, decayed_resume 0 | 0 | 3/3 |

1. Env diff: the four boots' `env.txt` differ only in `TF_CACHE_EVICT`; guard passed on every boot, workload rc 0 and every row of every run complete.
2. Evictions > 0 on both arms, each under its own policy only.
3. Boot `credited_victims`: B 2 and 3, A 0 and 0.
4. A3 `cached_tokens` about 8.6k on B against 2 on A.
5. Exactness: A3 == A1 == cold `token_sha256` (`031d2805d141`, `4c2f78d3fd1a`, `a8faa0281100`, cold `cached_tokens` 0) for all three runs on all four boots.

Matches legs 2 and 3 within noise. Scope: one lever, one pool size, one synthetic workload; no real-traffic speed claim. This workload does not exercise a
disk recall (0055 is covered by its unit test).
Window: production stopped about 01:15Z, restored 02:07:48Z. Restore: digest MATCH `sha256:876322c4…aa1f3`, `/health` 200 local, own IP and forge,
`check-gpu-lock-holder` PASS, `spark-health` ds4.1-local and qwen3.8-local OK (glm5.3-local BUSY, unrelated), Junior Engineer unarchived at 6, Dispatcher back on `qwen3.8-local`.
