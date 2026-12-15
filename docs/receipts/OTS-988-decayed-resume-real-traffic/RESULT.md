# OTS-988: `TF_CACHE_EVICT=decayed_resume` real-traffic replay ABBA, spark6, 2026-12-15 18:24-19:26Z

Spec: `docs/DECAYED-RESUME-REAL-TRAFFIC-LEG.md` (OTS-905). Issue: OTS-988 (the leg) and OTS-407 / OTS-905
(the campaign that rescued the lever). Receipt on `main`; the opt-in knob (0053/0054/0055) stays on `main`,
off by default.

## Provenance

| item | value |
|---|---|
| head | `c7d8780229f28e56731464f7bcd4762587f147e4` (`main`) |
| tree | `3742cf5eb4ee390360f7b7db2233276f258b8913` |
| image | `tensorfold-qwen38:ots988-main-c7d87802` (`sha256:b11110e41cf78d5d558f6328b85a49541716bc8dd8bb4d7cbe41894b6d52f40b`), reused from the earlier rev-2 build |
| trace | `scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json`, sha256 `c3cbb03deaa93fa86421d9a0b4eefb76cb016dbb5c0d9e58dcdbc0ff080e5a02` |
| shape | `CACHE_GIB=13`, `MIN_POOL_GIB=6.0`, `REPLY_TOKENS=16`, `--parallel 8 --context 262144 --kv-cache fp8`, production `TF_FLASHNEXT_*` block (see `out/01-A/env.txt` and `effective-shape.txt`) |
| arms | A = `TF_CACHE_EVICT=main`, B = `TF_CACHE_EVICT=decayed_resume`; ABBA order `01-A`, `02-B`, `03-B`, `04-A`, then `99-COLD` (`--prompt-cache-gib 0`); a fresh boot per arm, `knob_env_guard.py` and `evict_replay.py check-env` PASS on every boot |

The trace is 130 requests over 11 minutes (14 conversations, 116 resumed turns), `--time-scale 0.0`,
seed `905` on every boot. Wall time per boot: 731.7 s (`01-A`), 852.7 s (`02-B`), 825.6 s (`03-B`), 739.9 s
(`04-A`). `env-diff-audit.txt` is the one-variable check: `01-A` versus `02-B` and versus `03-B` differ only
in `TF_CACHE_EVICT`; `01-A` versus `04-A` is empty.

## Result: FAIL on a valid run

`verdict.json` (the bytes `compare.log` repeats; the two files are identical) has `invalid_reasons: []` and
three `fail_reasons`, so the run counted and the lever lost. `compare.rc` was 10.

Resumed turns only (116 per boot, `prompt_tokens` 4,564,875 on every boot, so the arms differ only in what
the cache kept):

| arm | policy | resumed TTFT p50 | resumed TTFT p95 | resumed hit rate | resumed cached-token ratio | evictions (own policy) | boot `credited_victims` |
|---|---|---|---|---|---|---|---|
| `01-A` | `main` | 8.00 s | 48.28 s | 0.836 | 0.736 | 229 (`main`) | 0 |
| `02-B` | `decayed_resume` | 8.41 s | 54.92 s | 0.707 | 0.667 | 211 (`decayed_resume`) | 143 |
| `03-B` | `decayed_resume` | 7.72 s | 40.39 s | 0.750 | 0.678 | 223 (`decayed_resume`) | 150 |
| `04-A` | `main` | 7.46 s | 49.93 s | 0.836 | 0.738 | 230 (`main`) | 0 |

| metric (A mean vs B mean) | A (`main`) | B (`decayed_resume`) | B - A | A floor |
|---|---|---|---|---|
| resumed p50 | 7.727 s | 8.065 s | +0.338 s | 0.537 s |
| resumed p95 | 49.106 s | 47.657 s | -1.449 s | 1.649 s |
| resumed hit rate | 0.8362 | 0.7284 | **-0.1078** | 0.0 |
| resumed cached-token ratio | 0.7371 | 0.6723 | **-0.0647** | 0.0025 |

The two failures that decide it:

- **Resumed hit rate -10.8 points.** 97 of 116 resumed turns hit on each A boot; 82 and 87 on the two B
  boots, 169 against 194 out of 232. The pre-registered floor is 0, so any drop fails, and losing 25 of those
  turns across two boots is not boot noise: the two A boots agreed to the turn (97 and 97 hits) and within
  0.0025 on the ratio.
- **Cached-token ratio -0.0647** against a 0.0025 floor. Same prompt volume every boot (4,564,875 resumed-turn
  tokens), so B cached 316,086 and 274,761 fewer tokens per boot than its A neighbours - 590,847 across the
  pair - and both B boots landed under both A boots (0.667 and 0.678 against 0.736 and 0.738).

The third fail reason is a per-cell latency one, `16k_48k` p50 B 9.357 s against A 7.741 s + a 0.046 s floor.
Per-cell p50 B-A: `lt16k` -0.164 s, `16k_48k` +1.616 s, `48k_80k` +0.702 s, `ge80k` +0.049 s. The p50 and p95
arms sit inside their own floors and are mixed in sign, so there is no latency win to trade against the
hit-rate loss; one cell out of four moving against the others is the shape a cache-bound workload makes, not
a speed result.

- **Engagement: the arm was live.** `evictions_by_policy_delta` moved only under each arm's own policy
  (`01-A` `{main: 229, decayed_resume: 0}`, `04-A` `{main: 230, decayed_resume: 0}`, `02-B`
  `{main: 0, decayed_resume: 211}`, `03-B` `{main: 0, decayed_resume: 223}`), and boot `credited_victims` was
  **143** and **150** on B against **0** on both A boots. The policy picked victims and picked different ones;
  this is not the 2026-11-20 control-vs-control read, so OTS-407's "a null is not a retirement" rule does not
  reopen the verdict. Note that the eviction *count* is not the lever's fault (434 evictions on B against 459
  on A) - what the policy chose to evict is what cost.
- **Exactness: clean.** 8/8 serial probes per boot (`01-A`, `02-B`, `03-B`, `04-A`), 0 direct mismatches on
  all four, and `99-COLD` (`--prompt-cache-gib 0`) returned `cached_tokens` 0 on all 8 sampled items with
  `complete_all: true`, so the cold reference is real.
- **Not run:** the optional `--reply-tokens 0` sensitivity leg. The Senior ruled it unnecessary: it was the
  upgrade path for a PASS, and a hit-rate FAIL leaves nothing for it to rescue (OTS-1743).

**Verdict: DROP as a default candidate. `TF_CACHE_EVICT=main` stays the default** (`dev.env:132`,
`checkpoint.env:87`, `register.env:91`). 0053/0054/0055 remain on `main` as an opt-in knob, off; the 0053
eviction counters stay useful either way. The mechanism proof from OTS-597 leg 2 is not contradicted - the
policy does protect a resumed conversation on a synthetic oversubscribed store - but on real traffic at the
production shape that protection arrives by keeping idle states and evicting live ones. Senior Engineer
(Claude) posted the verdict on OTS-988 at 2026-12-15 19:52Z; no code change, no hotfix port into the frozen
`origin/production`.

## Files in this receipt

Byte copies of `spark6:~/work/OTS-988/out/`, taken with `scp` on 2026-12-15 and verified by `sha256sum` at
copy time. The window's raw per-boot logs (`boot.log`, `server.log`, `evict-lines.txt`, `workload.log`,
`stats-*.json`) and the kit scripts stayed on spark6 and the staging directory was deleted after this commit:
they are large, regenerated by the driver, and no number here depends on them.

| file | sha256 | source |
|---|---|---|
| `verdict.json` | `1cdd86ba41aabae36c10d0086dd7ca5b0eb5307b8a87b3696b9aa74df739fe12` | `out/verdict.json` |
| `compare.log` | `1cdd86ba41aabae36c10d0086dd7ca5b0eb5307b8a87b3696b9aa74df739fe12` | `out/compare.log` (same bytes) |
| `env-diff-audit.txt` | `9908573d764d167c6790179c799152cfdc5c0b790f55e857a936045dde4b8fb9` | `out/env-diff-audit.txt` |
| `effective-shape.txt` | `5d175c902c097538dcf0f68c11d9174b42427988f2107785a83b85c24b22454c` | `out/effective-shape.txt` |
| `out/01-A/result.json` | `106f84e9b94f7f3bcbe08fe5c437afc28ed61b878e4b059495a1a429befb21be` | `out/01-A/result.json` |
| `out/02-B/result.json` | `399b0a55102e991cc7de5d100489c2f884854223fad0e10298b67d689f1b1bff` | `out/02-B/result.json` |
| `out/03-B/result.json` | `a5a2412180aa91e6e5b8a8b9a6e7a25ac12a8b24b1dcc96bb5a9ed71b102fa53` | `out/03-B/result.json` |
| `out/04-A/result.json` | `77667e1e1c0ab84f45024470a1f42ae47bd0ab36ab1324d61a4d3f75c6985fd3` | `out/04-A/result.json` |
| `out/99-COLD/cold.json` | `e02b11246ccd1afaba68b0b7e93ad698605de352a88234e4038a5c5b4934d563` | `out/99-COLD/cold.json` |

Each arm's `result.json` carries the full 130-row per-turn table, the trace's shape metadata (`trace_meta`:
130 requests, 14 conversations, 116 resumed turns, `prod_budget_mib` 6723, `prod_evictions_delta` 267 - no
prompt text, no secrets), the `metrics` block whose `resumed_turns` numbers the table above reads, the
`serial_exact_probes`, and the `stats_delta` policy counters that back the engagement claim.
