# OTS-597 re-run: `decayed_resume` with the 0053 carry fix, spark6, 2026-12-03 11:10-12:02Z

Image `tensorfold-qwen38:ots597b-evict` (`sha256:735260231e86bdd0764445866b57ef9012a3cd17027be9dcf3909441df8173eb`): pristine `b25ea98de` +
`patches/main-b25ea98de-r5-dev` (41 patches, 0052 + 0053), branch `agent/engineer-deepseek/6aad7e4c321d` @ `7e4f662d539a14057d019be5881f1a29af4d298e`,
tree `bb89b5398e3b4cf892160af0f5495281d557dce9`, binary sha256 `7aebeb67947ebf8e1c74f671b17ea7cc25e704a1886c83b556540c35f3c5ce56`.
Boots A B B A (A `TF_CACHE_EVICT=main` explicit, B `decayed_resume`), w3 line, `--dashboard --prompt-cache-gib 4` both arms, `--runs 3`
(C=9, K=8, M=16, 27 conversations, 2.39x), seeded prompts, cache-off cold boot `99-COLD` replaying A of each run.

## Verdict: the lever now separates the victims. Pass on all four parts (see the note on part 3).

| arm (boot) | A3 TTFT, median of 3 | A3 cached_tokens | evictions/run | policy counter (boot total) | boot `credited_victims` | A3 sha == A1 sha |
|---|---|---|---|---|---|---|
| main 01-A | 3.600 s | 2, 2, 2 | 26 | main 176 | 0 | 3/3 |
| main 04-A | 3.626 s | 2, 2, 2 | 26 | main 176 | 0 | 3/3 |
| decayed_resume 02-B | 0.073 s | 8666, 8658, 8623 | 25 | decayed_resume 175 | 3 | 3/3 |
| decayed_resume 03-B | 0.076 s | 8666, 8658, 8623 | 25 | decayed_resume 173 | 2 | 3/3 |

1. env diff: `01-A` vs `02-B` differ only in `TF_CACHE_EVICT=main` -> `decayed_resume`; A boots identical, B boots identical; guard passed on every boot.
2. evictions > 0 on both arms, each under its own policy (A: main only, B: decayed_resume only).
3. `credited_victims` > 0 on B, 0 on A: from `/stats` at the end of each boot (B 3 and 2, A 0). Per-run deltas in `result.json` are 0
   by construction: the recipe snapshots the counter after the flush and A, the only credited state, is never a victim inside the window. Read the boot total.
4. different victims: B keeps A (A3 cached ~8.6k, 0.073 s), A evicts it (cached 2, 3.6 s); A2a hit on both arms before the pressure.
5. exactness: A3 == A1 == cold `token_sha256` for all three runs on all four boots (cold = cache-off boot, `cached_tokens` 0, same seeded prompts:
   `031d2805d141`, `4c2f78d3fd1a`, `a8faa0281100`).
Per-entry `/stats` credit on B shows 2 only on the conversation states and 0 on the 2-token template entry, as 0053 intends.

Scope: one lever, one pool size (4 GiB), one workload (A resumed twice, then 16 fillers). It shows the policy orders victims differently and keeps a
resumed conversation; it does not measure a speed gain on real traffic.
