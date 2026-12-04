# OTS-597: `TF_CACHE_EVICT=decayed_resume` fair re-test, spark6, 2026-12-03

Image `tensorfold-qwen38:ots597-evict` (id `sha256:61ac716751c8579a6e286408525ff254869d3faab6bcf0873a6decdfb13ecc9e`): pristine
`b25ea98de` + `patches/main-b25ea98de-r5-dev` (40 patches, this branch's 0052 only), branch head `ee7ddd279265553e8c712c49bd7d3baaee0c44ad`,
tree `47438991b7bf`, binary sha256 `90f16ac8cbce931d1ded938dda4bb15ade094685d1a6e5eeb36a459135d971a0`. Window 08:07:48Z-09:25:15Z.
Boots A B B A (A = `TF_CACHE_EVICT=main` stated explicitly, B = `decayed_resume`), w3 line (par 1, ctx 131072, bf16 KV),
`--dashboard --prompt-cache-gib 4` on both arms, `evict_oversubscribe.py --runs 3`.

## Verdict: engaged, did NOT discriminate. Not a pass, not a refutation.

| check | result |
|---|---|
| 1. env diff | PASS. `diff 01-A/env.txt 02-B/env.txt` is exactly `TF_CACHE_EVICT=main` -> `decayed_resume`; A boots identical, B boots identical; guard exit 0 on every boot |
| 2. evictions > 0 with the arm's own counter | PASS. 176 evictions / 3 runs on every boot; A: `{main:176, decayed_resume:0}`, B: `{main:0, decayed_resume:176}` |
| 3. different victims | FAIL. A3 `cached_tokens` = 2 on BOTH arms in all 12 runs: A was evicted under `decayed_resume` as well |

| arm (boot) | A3 TTFT median of 3 | A3 cached_tokens | evictions/run | A2a cached (resume before pressure) | exact |
|---|---|---|---|---|---|
| main 01-A | 3.588 s | 2,2,2 | 26 | 8596, 8593, 8629 | A1==A2a==A3 sha, 3/3 |
| main 04-A | 3.598 s | 2,2,2 | 26 | 8598, 8596, 8629 | 3/3 |
| decayed 02-B | 3.598 s | 2,2,2 | 26 | 8597, 8594, 8629 | 3/3 |
| decayed 03-B | 3.584 s | 2,2,2 | 26 | 8595, 8594, 8627 | 3/3 |

A resumed fine before the pressure (~0.074 s TTFT, cached 8.6k) and was a full-cost miss after it (3.6 s), on both arms.

## Why (source reading, not yet tested directly)
Every request resumes the shared 2-token template-prefix entry (`resumed at 2` in every log line; `/stats` shows it `hits 296`).
`prompt_cache_decay.resumed()` then sets `resume_carry` keyed on that entry's 2 tokens (`n=2, at=2, resumes=2`, the entry is not `shared`),
and `kept()` (`prompt_cache_keep.zig:98`) gives credit 2 to every new state whose prompt starts with the same 2 tokens. All conversation
states carry the credit, so the decayed age order equals main's order and A has no edge. `/stats` does not expose `resume_credit`, so the leak
is inferred from the code and the identical outcome, not observed.

## Deviations from the booked spec (each stated, none hidden)
- **Pool `--prompt-cache-gib 4` on both arms, not the 16 GiB default.** At 16 GiB the recipe sized 177 conversations x 3.6 s = ~50 min a boot.
  The recipe sizes itself from `/stats`, so it ran as designed at 4 GiB (C=9, K=8, M=16, 27 conversations, 2.39x oversubscribed).
- **Recipe sizing bug found and fixed (`evict_oversubscribe.py` `size_pool`, test `test_evict_oversubscribe_sizing.py`).** `/stats` bytes/states
  was 194.6 MiB because of two tiny resident entries (2 and 9 tokens); real states are ~363 MiB. The first sizing (C=21) overflowed the pool and
  evicted A before its resume on both arms (attempt 3, `out.attempt3-capacity-misestimate`, not scored). Fixed copy ran on all four scored boots.
- The resumed-A warning used `cached >= prompt-2`; the engine reports ~7 fewer, so the warning and the `a2_resumed`/`a3_kept` booleans in
  `result.json` are false alarms (rc 1 on every boot). Fixed in the repo copy (0.9 x prompt); the box ran the unfixed copy, so read the raw rows.
- **Cold-run exactness NOT established.** `filler()` embeds a `uuid4`, so run-0's conversation differs per boot and `cold_ref.py`
  (`99-COLD`, cache off) compared a different prompt (sha `c4e39c99...`). What holds: within each boot A1 (cold prefill) == A2a/A2b (resumed) ==
  A3, token_sha256, 12/12 runs. A seeded-uuid recipe is needed for a cross-boot cold reference.
- Three aborted attempts before the scored four (no `--dashboard` so `/stats` 404; 16 GiB too long; C misestimate): kept under `out.attempt*` on the box.
- `check-launcher-sync --check-box --host spark6`: the recipe filter lines are EQUAL (`~/qwen-zig/start.sh:172` is `^(TENSORFOLD|TF_)`), the two
  `qwen6-start*.sh` copies DRIFT from the repo; the leg boots through `~/qwen-zig`, not those copies.
