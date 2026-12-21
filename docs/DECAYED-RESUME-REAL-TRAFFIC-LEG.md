# Real-traffic replay measurement leg for `TF_CACHE_EVICT=decayed_resume` (OTS-905)

Status: RUN and CLOSED (OTS-988, spark6 2026-12-15 18:24-19:26Z). Verdict **FAIL on a valid run**, Senior verdict
DROP: `decayed_resume` is retired as a default candidate and kept as an opt-in knob off; `TF_CACHE_EVICT=main`
stays the default. Receipt `docs/receipts/OTS-988-decayed-resume-real-traffic/RESULT.md`. Everything below stays
as the pre-registered method (the harness, the trace and the pass rules are what the window followed).
Harness: `scripts/qwen38/zig/bench/evict_replay.py` (stdlib-only, unit-tested in `scripts/qwen38/zig/bench/tests/test_evict_replay.py`).
Frozen trace: `scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json` (`sha256: c3cbb03deaa93fa86421d9a0b4eefb76cb016dbb5c0d9e58dcdbc0ff080e5a02`).

## Why this leg exists

`TF_CACHE_EVICT=decayed_resume` (OTS-597/OTS-632) is merged on `main` at `1ffecbaadc` with the default kept at `main`.
It is proven on a synthetic single-stream 4 GiB oversubscription workload (`evict_oversubscribe.py`, `docs/receipts/OTS-632-evict-leg4/RESULT.md`: A3 TTFT 0.075 s vs 3.634 s, cached tokens ~8.6k vs 2, exact against cold), which confirms the eviction-order mechanism and counters (`0053`/`0054`/`0055`), not real-traffic performance.
On real multi-conversation traffic, protecting credited conversations could either prevent costly evictions of long-running agent threads (saving 17-34 s cold prefills observed in live spark6 traffic) or pin large idle states and crowd out active smaller conversations.
This leg measures the real-traffic trade-off at the production serving shape and pool size before flipping the default.

## Critical prerequisite: why the frozen `origin/production` image cannot run this leg

Read-only inspection of `origin/production` (`45cf3f8c66beee17a9b86bf555558760b216470f`, currently serving on spark6 as `tensorfold-qwen38:ots295-head-45cf3f8c` via `~/qwen-zig-prod/start.sh`) confirmed three hard facts:

1. `origin/production` does **not** contain `zig/src/core/prompt_cache_decay.zig`, `TF_CACHE_EVICT`, `evictions_by_policy`, or `credited_victims`. Its only prompt-cache implementation is the pre-decay `zig/src/core/prompt_cache.zig`.
2. Production's launcher (`~/qwen-zig-prod/start.sh`) forwards only `^(TENSORFOLD|TF_FLASHNEXT)_` environment variables (`docs/ENV-REGISTER.md`), silently dropping bare `TF_CACHE_EVICT`.
3. Running Arm A and Arm B against `tensorfold-qwen38:ots295-head-45cf3f8c` would therefore silently reproduce the 2026-11-20 control-vs-control null.

**Consequence for this leg and promotion:**
- Both arms MUST run on the **`main` composition image** (`patches/main-b25ea98de-r5-dev/` at current `main` head, which carries `TF_CACHE_EVICT=decayed_resume` and patches `0053`/`0054`/`0055`, booted via the widened-filter launcher `~/qwen-zig/start.sh` with `knob_env_guard.py` and `evict_replay.py check-env`) configured in the **production serving shape** (`--parallel 8 --context 262144 --kv-cache fp8`, full production prompt-cache and `TF_FLASHNEXT_*` env block, production-matched prompt-cache pool size).
- A `PASS` verdict promotes `TF_CACHE_EVICT=decayed_resume` as the default in `scripts/qwen38/zig/target/env/dev.env` and `scripts/qwen38/zig/qwen6-start.sh` (which takes effect in production when `main` retires `production` per `AGENTS.md`). Turning `decayed_resume` on inside the frozen `origin/production` branch earlier would require a separate, owner-approved hotfix port of `prompt_cache_decay.zig`, `0053`/`0054`/`0055`, and the widened launcher filter.

## 1. Traffic source audit (host-only, zero prompts or secrets copied)

Two production data sources were inspected read-only on 2026-12-06:

| source | coverage | fields available | limitations | prompts / secrets present? |
|---|---|---|---|---|
| CT105 (`litellm-router`) PostgreSQL `litellm."LiteLLM_SpendLogs"` (`model_group='qwen3.8-local'`) | 16,261 requests (`2026-10-10` to `2026-12-06`); 4,358 in Dec 4-6 | `startTime`, `completionStartTime`, `endTime`, `request_duration_ms`, `prompt_tokens` (p50 45,646, p95 116,339, max 145,861), `completion_tokens` (p50 605, p95 4,246), `cached_tokens` via `metadata->'usage_object'` (4,223/4,358 rows), real client TTFT (p50 0.99 s, p95 50.89 s), real concurrency (1-16 in-flight, commonly 1-9) | `session_id` is unique per request (4,358/4,358 distinct), `end_user` has 1 distinct value, `agent_id` is null on all rows: LiteLLM alone cannot group turns into conversations or prefix trees | `messages` column is empty/null on 0/16,261 rows; `api_key` never queried or copied |
| spark6 serve logs (`~/qwen38-logs/rank0-2026120{4,5,6}.log`) | 15,428 completed requests across Dec 4-6 | RFC3339 timestamps, `prompt`, `cached` (`resumed at`), `kept`, `states`, `used/budget MiB` (live production budget 5,747-6,858 MiB, typically ~6,500-6,723 MiB), cumulative `hits/misses/evicted`, `thinking`, `tokens` (completion length) | Does not log client arrival time separately from completion time; evicted resumes appear as `cached=0` misses and are reconstructed as branch-leaf continuations | Zero prompt text and zero secrets exist in `rank0-*.log` |

### Real-traffic eviction evidence observed on spark6 + CT105

Cross-referencing CT105 `SpendLogs` against spark6 `rank0-20261204.log` in the peak production window `2026-12-04T18:00:00Z..18:30:00Z` (budget `6,723 MiB`, 267 real evictions) shows live multi-turn conversations being evicted while decoding and immediately paying 17-34 s cold prefills on their very next turn (<1 s later):

- `18:01:42.4Z` turn finished (`prompt=41,321`, `cached=40,881`, `out=4,481`) -> `18:01:43.1Z` next turn (`prompt=43,936`, `cached=0`) paid **17.51 s TTFT**.
- `18:02:38.2Z` turn finished (`prompt=84,664`, `cached=82,423`, `out=5,377`) -> `18:02:39.0Z` next turn (`prompt=85,626`, `cached=0`) paid **33.56 s TTFT**.
- `18:03:47.2Z` turn finished (`prompt=53,869`, `cached=53,088`, `out=7,616`) -> `18:03:47.8Z` next turn (`prompt=54,094`, `cached=0`) paid **22.63 s TTFT**.

Meanwhile, warm resumed turns in the same window paid **0.36-1.96 s TTFT**.

### Frozen shape-faithful trace (schema v2, CT105 timing-joined + tree-preserving)

Because raw prompts are neither stored in LiteLLM nor allowed off their host, `evict_replay.py extract --ct105-timing` built `scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json` strictly from numeric/structural metadata of `2026-12-04T18:00:00Z..18:30:00Z` (spark6 `rank0-20261204.log` numeric done/cache lines joined 1-to-1 with CT105 `LiteLLM_SpendLogs` `startTime`/`completionStartTime`/`endTime` on exact `(prompt_tokens, completion_tokens)` and `|ct_end - rank0_done| <= 2.0 s`; observed max diff `0.705 s`, **130/130 joined**):

- Requests: **130** (tiny 13-token health probes filtered out, ordered by real CT105 arrival `start_offset_s`; **116** resumed turns across 4 prompt-size cells: `lt16k` = 14, `16k_48k` = 59, `48k_80k` = 36, `ge80k` = 7).
- Tree & link provenance (recorded per turn and summarized in `meta.link_methods` and `meta.evicted_resume_links_detail`):
  - **83** `cache_hit` links (exact `parent.prompt - prod_cached` in `[0, 64]` with `parent.end <= child.start + 0.5 s`; observed `child.start - parent.end` min `0.016 s`, p50 `0.067 s`, p90 `1.310 s`, p95 `5.283 s`).
  - **33** `timing_evict_resume` links via global best-first shortest `child.start - leaf.end` within `[0.0, 6.0] s` (6.0 s derived from verified cache-hit p95 `5.283 s`): **32 of 33** have exactly **1 candidate** (`link_candidates = 1`), including all three CT105-verified examples (`seq 2: 41,321 -> seq 17: 43,936` gap `0.164 s`; `seq 3: 84,664 -> seq 18: 85,626` gap `0.319 s`; `seq 0: 53,869 -> seq 22: 54,094` gap `0.046 s`); **1 of 33** (`seq 124: 89,780 -> seq 129: 90,145`, gap `0.040 s`) had 2 candidates and selected the closest end-to-start match (`0.040 s` vs `0.337 s`).
  - **14** root conversations (**15** branches, **1** fork node, **12** multi-turn conversations, **0** shrinking parent->child turns).
  - **0** `ambiguous_unlinked_roots` (when CT105 timing is absent, `build_trace_tree` leaves any `>1`-candidate cold miss as a root rather than guessing); **7** `unlinked_big_cold_roots` (`prompt >= 12,000`, `cached = 0`) had no unlinked leaf ending within `[0.0, 6.0] s` before start and are kept as roots rather than spliced.
- Prompt sizes: p50 **41,116**, p95 **85,193**, max **90,145** tokens (total 5,115,881 prompt tokens; 2,060,786 uncached prefill tokens under production `main`).
- Reply sizes: sum **143,803**, p50 **407**, p95 **4,285**, max **8,516** tokens.
- Turn gaps (real parent-end to child-start): p50 **0.06 s**, p90 **1.33 s**.
- Production reference pressure: **267 evictions** in 30 min at **6,723 MiB** budget.
- Prompt synthesis: `PromptSynthesizer(seed=905, turns)` builds every child turn directly from its exact `resume_parent_seq`'s lines plus a delta keyed by `(branch_id, seq)`. Sibling branches share byte-identical text up to their common ancestor and diverge immediately on the first appended line, so evicting one branch can never spuriously recover from a sibling branch's state, and `RESUMED_HIT_FRACTION` is computed strictly against the parent turn's tokens.

## 2. Arms, exact launch command, and pool sizing

| arm | image | launcher | `TF_CACHE_EVICT` | serving shape |
|---|---|---|---|---|
| A (control) | `main` composition image built from `patches/main-b25ea98de-r5-dev/` (includes `0053`/`0054`/`0055`; e.g. fresh build of `main` head or `tensorfold-qwen38:ots632l4-evict` `sha256:7223109e3139...`) | `~/qwen-zig/start.sh` (`^(TENSORFOLD\|TF_)` filter) | `main` (explicit, equal to unset engine default per `dev.env`) | Full production env block below + `CHECKPOINT=int4 VISION=0 KV_DTYPE=fp8 PARALLEL=8 CONTEXT=262144` + `--dashboard --prompt-cache-gib 13` (no disk tier) |
| B (treatment) | identical image ID as Arm A | identical | `decayed_resume` | identical to Arm A |
| `99-COLD` | identical image ID as Arm A | identical | `main` | identical to Arm A with `--prompt-cache-gib 0` (serial exactness reference) |

### Exact launch command (full production env block, no disk tier)

To prevent production-drift (omitting `TENSORFOLD_WARM_TURNS=0` or other production settings from
`scripts/qwen38/zig/target/env/prod.env`'s `export` rows — the r2 record has no section 1 (OTS-2013): it states 274
of them (`docs/receipts/ProdEnvR2/RESULT.md`: "record exports 274 rows") and all 274 are carried, byte-equal, by the
container that record describes (`docs/receipts/ProdEnvR2/live-env.txt`); it does not carry
`TENSORFOLD_PROMPT_CACHE_WHOLE`, `TENSORFOLD_PROMPT_CACHE_WHOLE_MIN` or `TF_FLASHNEXT_MULTI_LRU`, which the r2
engine has no reader for (`docs/receipts/ProdEnvR2/RESULT.md` section 7) — and from
`scripts/qwen38/zig/qwen6-start.sh:96-115`), every ABBA boot
MUST launch with this exact command (differing ONLY in `ARM_EVICT=main|decayed_resume`, plus `--prompt-cache-gib 0` on `99-COLD`):

```bash
cd "$HOME/qwen-zig"
exec env \
  IMAGE="$IMG" PREPARE=0 PARALLEL=8 CONTEXT=262144 WAIT_TIMEOUT=3600 \
  CHECKPOINT=int4 VISION=0 KV_DTYPE=fp8 HOST=127.0.0.1 PORT=8080 MEM_CHECK=0 \
  TENSORFOLD_CUDA_KERNELS=native \
  TF_FLASHNEXT_KV_PAGES=4096 \
  TF_FLASHNEXT_MTP_WEIGHTS=mxfp8 \
  TF_FLASHNEXT_HC_Q12=0 \
  TF_CACHE_EVICT="$ARM_EVICT" \
  TENSORFOLD_IMAGE_TOKENS=16384 TENSORFOLD_MAX_IMAGES=50 TENSORFOLD_MEMORY_RESERVE_GIB=10 \
  TENSORFOLD_NO_UPDATE_CHECK=1 TENSORFOLD_PROMPT_CACHE_WHOLE=1 TENSORFOLD_PROMPT_CACHE_WHOLE_MIN=1024 \
  TENSORFOLD_VIDEO_TOKENS=16384 TENSORFOLD_VISION_WORKSPACE_MIB=2048 TENSORFOLD_WARM_TURNS=0 \
  TF_FLASHNEXT_BATCH_DRAWS=1 TF_FLASHNEXT_BATCH_WINDOWS=1 TF_FLASHNEXT_CONFIDENCE=-0.15 \
  TF_FLASHNEXT_COPY_MISS=keep TF_FLASHNEXT_COPY_RAMP=jump TF_FLASHNEXT_COPY_RESYNC=1 TF_FLASHNEXT_COPY_SHARED=1 \
  TF_FLASHNEXT_COST_RETIME=4 TF_FLASHNEXT_DEPTH=15 TF_FLASHNEXT_DRAFT_CONTINUE=0.20 \
  TF_FLASHNEXT_DRAFT_DEPTH_SHARED=7 TF_FLASHNEXT_DRAFT_INT4=1 TF_FLASHNEXT_DRAFT_PROPOSE=0.05 \
  TF_FLASHNEXT_EARLY_DRAW=1 TF_FLASHNEXT_FP8_FUSED_SPLIT=4 TF_FLASHNEXT_FP8_PROMPT_TILES=1 \
  TF_FLASHNEXT_HEAD_ROW_TILES=2 TF_FLASHNEXT_INT4_PROMPT_GATE_UP=1 TF_FLASHNEXT_MULTI_LRU=1 \
  TF_FLASHNEXT_MULTI_MAX=192 TF_FLASHNEXT_MULTI_VERIFY=1 TF_FLASHNEXT_NGRAM_LATE=1 \
  TF_FLASHNEXT_NGRAM_PREFETCH=1 TF_FLASHNEXT_NGRAM_RANDOM=1 TF_FLASHNEXT_NGRAM_THREADS=32 \
  TF_FLASHNEXT_PREFILL_ROWS=4096 TF_FLASHNEXT_PREFILL_TAIL=512 TF_FLASHNEXT_PRODUCT_STREAMS=8 \
  TF_FLASHNEXT_PROMPT_HEAD_SKIP=1 TF_FLASHNEXT_QSA_SELECT=1 TF_FLASHNEXT_QSA_TILE=4 \
  TF_FLASHNEXT_REDUCE_ACT=1 TF_FLASHNEXT_SEQ_POOL=8 TF_FLASHNEXT_SHARED_COST_LEVELS=0 \
  TF_FLASHNEXT_SHARED_EARLY_ROWS=6 TF_FLASHNEXT_SHARED_SLOT_LD=1 TF_FLASHNEXT_SOLO_MAX=1024 \
  TF_FLASHNEXT_UPMIX_DECODE=1 TF_FLASHNEXT_WARM_POOL=8 TF_FLASHNEXT_WINDOW=64 TF_FLASHNEXT_YARN=0 \
  ./start.sh restart --dashboard --prompt-cache-gib "$CACHE_GIB"
```

The block and the differences below were written against the **zmerge8** record, whose section 1 carried the
launcher's 54 values (`docs/receipts/ProdEnvAudit/prod.env.zmerge8`, the `export` rows above its
`# --- explicit defaults` line), and the leg ran under that record (`env.txt` compared equal across the ABBA boots —
`docs/receipts/OTS-988-decayed-resume-real-traffic/env-diff-audit.txt`). Under the r2 record the same comparison is
wider and the block is a partial restatement of the environment of record, so what a re-run reads is part of
describing the record (OTS-2013).

The carried set comes from the record's form — an `export` row is carried, an `unset` row is not — and the verdict
kind is provenance only. `check-prod-env.py` reads the record that way against the live container (`check-prod-env.py
--inspect docs/receipts/ProdEnvR2/inspect.json`: `317 rows compared (274 carried, 43 unset; 322 in the file, 5
skipped), 274 in the container, 274 equal, 0 problem(s)`). `evict_replay.py check-env` now reads **every** `export`
row of that record rather than section 1's 54, and compares the ones in its scope (`evict_replay.py:122-129`: the
`TF_FLASHNEXT_*` and `TENSORFOLD_PROMPT_CACHE_*` prefixes plus `TENSORFOLD_WARM_TURNS` and
`TENSORFOLD_MEMORY_RESERVE_GIB`) — 103 of the record's 274 rows (`scripts/qwen38/zig/target/env/prod.env`: 100
`TF_FLASHNEXT_`, 1 `TENSORFOLD_PROMPT_CACHE_`, plus those two). Its exemptions are `MAIN_ENV_REQUIRED`
(`evict_replay.py:135-139` — all three equal the record's own exports: `prod.env:66`, `:594`, `:626`), the
`TF_CACHE_EVICT` arm value, and `MAIN_ENV_PROD_EXCEPTIONS` (`evict_replay.py:143-147`). A boot carrying the record's
274 exports passes it clean, so a re-run boots the record, not this block. Of the block's 55 setting names (its
other 11 words are the launcher's own `exec env` settings, which are not env rows), 18 carry the record's value and
the 19th is `TF_CACHE_EVICT` — the record's row `main` on Arm A (`prod.env:230`, `live-env.txt:35`), `decayed_resume`
on Arm B: the variable under test. The remaining 36 are these:
- Six rows whose value the block states differently from the record. Five differ as leftovers of the older record:
  `TENSORFOLD_MEMORY_RESERVE_GIB` (block 10, record 6, `prod.env:114` and `live-env.txt:12`),
  `TF_FLASHNEXT_DRAFT_DEPTH_SHARED` (7 against 0, `:454`, `live-env.txt:83`), `TF_FLASHNEXT_FP8_PROMPT_TILES` (1
  against 0, `:478`, `live-env.txt:88`), `TF_FLASHNEXT_PRODUCT_STREAMS` (8 against 16, `:650`, `live-env.txt:129`) and
  `TF_FLASHNEXT_SHARED_EARLY_ROWS` (6 against 0, `:746`, `live-env.txt:152`). Those five equal the zmerge8 section-1
  rows (`prod.env.zmerge8:36`, `:90`, `:105`, `:147`, `:168`); `dev.env` states the r2 value for all five
  (`dev.env:17`, `:505`, `:509`, `:45`, `:227`), so a re-run boots the record's. The sixth is the one difference
  check-env exempts: `TF_FLASHNEXT_HC_Q12=0` (the `dev.env:333` value the launcher states, `qwen6-start.sh:42-44`;
  the record exports `1` at `prod.env:546`, `live-env.txt:105`, so check-env accepts either arm value).
- 30 names the r2 record states no row for, because the served engine reads none of them: the block's
  `TENSORFOLD_PROMPT_CACHE_WHOLE`, `TENSORFOLD_PROMPT_CACHE_WHOLE_MIN`, `TF_FLASHNEXT_MULTI_LRU`,
  `TF_FLASHNEXT_MULTI_MAX`, `TF_FLASHNEXT_MULTI_VERIFY`, the `TF_FLASHNEXT_COPY_*` four, `TF_FLASHNEXT_BATCH_WINDOWS`,
  `TF_FLASHNEXT_COST_RETIME`, `TF_FLASHNEXT_DRAFT_INT4`, `TF_FLASHNEXT_EARLY_DRAW`, `TF_FLASHNEXT_FP8_FUSED_SPLIT`,
  the `TF_FLASHNEXT_NGRAM_*` four, `TF_FLASHNEXT_PREFILL_ROWS`, `TF_FLASHNEXT_PROMPT_HEAD_SKIP`,
  `TF_FLASHNEXT_QSA_SELECT`, `TF_FLASHNEXT_QSA_TILE`, `TF_FLASHNEXT_REDUCE_ACT`, `TF_FLASHNEXT_SEQ_POOL`,
  `TF_FLASHNEXT_SHARED_COST_LEVELS`, `TF_FLASHNEXT_SHARED_SLOT_LD`, `TF_FLASHNEXT_SOLO_MAX`,
  `TF_FLASHNEXT_UPMIX_DECODE`, `TF_FLASHNEXT_WARM_POOL` and `TF_FLASHNEXT_YARN`. Each carries a `retired` verdict in
  `register.env`, and none of them is a row of `prod.env` or appears in the capture
  (`docs/receipts/ProdEnvR2/live-env.txt`). A boot that carries them fails check-env on each as
  `unexpected extra knob`, not as drift, and a boot of the record's own env carries none of them. The dev launcher's
  `exec env` states 26 of the 30 (`qwen6-start.sh:100-114`), which is why the block reads like production's env and
  is still not it.

`evict_replay.py`'s main-only exception entry `TF_FLASHNEXT_MTP_FP8: None` is vestigial since r2 (OTS-2013): the
record has no such row (`docs/receipts/ProdEnvR2/live-env.txt` does not carry it), so it is out of check-env's scope
and that branch is never reached. It is left in place so the "overlay path, expected absent" fact stays stated.

### Production pool size arithmetic (`docs/receipts/KvTierShip/SHAPES.md`)

Live production on spark6 (`ots295-head-45cf3f8c`, `--parallel 8 --context 262144 --kv-dtype fp8`) gets **6,361-6,723 MiB (6.21-6.57 GiB)** of in-RAM prompt cache (`SHAPES.md` shape (d) and `rank0-20261204..06.log`; the trace window `2026-12-04T18:00Z..18:30Z` ran at **6,723 MiB**).

On `main` with `TF_FLASHNEXT_KV_PAGES=4096`, `kv_pool.split` allocates `slots = min(64, floor(ask / 2 / snap_bytes))` with `snap_bytes = 115,642,400 B` and hands `store = ask - slots * snap_bytes` to the prompt cache (`SHAPES.md` lines 35-45):
- **Primary ask (`CACHE_GIB=13`):** `ask = 13,958,643,712 B`, `slots = 60`, `store = 7,020,099,712 B` = **6,695 MiB (6.54 GiB)** (-0.4% vs the trace window's 6,723 MiB). From `SHAPES.md` lines 32-34 (361 pages of `77,332,480 B` = `26.0 GiB` with no cache ask; `kv_pool.plan` clamps asks at `~25 GiB`), a 13 GiB ask takes ~180 pages (~13.0 GiB), leaving ~181 pages (~13.0 GiB, ~741k rows across the 7 non-engine streams). Enforce `--min-pool-gib 6.0` on both `run` and `compare`.
- **Fallback ask (`CACHE_GIB=12`, only if preflight shows `CACHE_GIB=13` cannot admit all 8 concurrent streams):** `ask = 12,884,901,888 B`, `slots = 55`, `store = 6,524,569,888 B` = **6,222 MiB (6.08 GiB)**, which is **2.2-7.4% below** live production's 6,361-6,723 MiB range (explicitly recorded in the receipt if used, with `--min-pool-gib 5.5` on both `run` and `compare`).
- Do **not** pass `--prompt-cache-disk`: disk recall (`0055`) is unit-tested separately and would confound in-RAM eviction ordering. Clear any leftover `/cache/kv` before every boot (`clear_dstore`).
- **Preflight boot check:** before `01-A` runs the replay, record the boot `PLAN` line and `/stats` `prompt_cache.budget_bytes`, confirming `CACHE_GIB=13` boots cleanly at `--parallel 8 --context 262144 --kv-cache fp8` and grants >= 6.0 GiB.

## 3. Window protocol (ABBA, fresh boot per arm)

1. **Isolation (AGENTS.md benchmark rules):**
   - Acquire `~/work/gpu.lock` via the window driver (never under a plain outer `flock` if self-locking).
   - Stop `sparkDash`: `ssh root@proxmox.ots-int.net "pct exec 111 -- systemctl stop sparkdash"` (restarted in an `EXIT` trap).
   - Firewall `:8888` (`~/fw8888.sh on`, lifted in `EXIT` trap) and bind the benchmark serve to `HOST=127.0.0.1 PORT=8080`.
   - Record `/health` request counts before and after every arm; any outside request invalidates that boot.
   - Record `nvidia-smi` GPU temperature, SM clock, power draw, and `/proc/meminfo` `MemAvailable` before every boot.
2. **Boot order:** `01-A` (`main`), `02-B` (`decayed_resume`), `03-B` (`decayed_resume`), `04-A` (`main`), then `99-COLD` (`--prompt-cache-gib 0`).
3. **Per-boot steps (`01-A`..`04-A`):**
   - Clear disk store (`clear_dstore`), boot fresh container via the exact launch command in section 2, wait for `/health` 200.
   - Save `image-id.txt`, `cmd.json`, `env.txt`, `boot.log`, `stats-before.json`.
   - Run BOTH env preflights (hard fail on either):
     ```bash
     python3 docs/knob-receipt-2026-11-20/scripts/knob_env_guard.py \
       --env-file "$d/env.txt" --overrides "TF_CACHE_EVICT=$ARM_EVICT"
     python3 scripts/qwen38/zig/bench/evict_replay.py check-env \
       --env-file "$d/env.txt" \
       --prod-env scripts/qwen38/zig/target/env/prod.env \
       --arm "$ARM_EVICT"
     ```
   - Run replay at production concurrency (`--parallel 8`):
     ```bash
     python3 scripts/qwen38/zig/bench/evict_replay.py run \
       http://127.0.0.1:8080 "$MODEL" \
       scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json \
       --concurrency 8 --time-scale 0.0 --reply-tokens 16 --thinking off \
       --seed 905 --min-pool-gib 6.0 --exact-sample 8 \
       --output "$d/result.json"
     ```
   - Save `stats-after.json` and `server.log`, stop and remove the arm container.
4. **Cold exactness boot (`99-COLD`):**
   - Boot identical image and env with `CACHE_GIB=0` (`--prompt-cache-gib 0`).
   - Run:
     ```bash
     python3 scripts/qwen38/zig/bench/evict_replay.py cold-ref \
       http://127.0.0.1:8080 "$MODEL" \
       scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json \
       --reply-tokens 16 --thinking off --seed 905 --exact-sample 8 \
       --output "$OUT/99-COLD/cold.json"
     ```
   - The 8 deterministic stratified sampled turns (`select_exact_sample(..., 8)`) are seqs `40, 43, 94, 102, 113, 120, 121, 129` (2 per stratum across `lt16k`, `16k_48k`, `48k_80k`, `ge80k`: 6 timing-verified evicted-resume turns in `16k_48k`/`48k_80k`/`ge80k` plus 2 `cache_hit` resumed turns in `lt16k`, totaling `396,735` cold prompt tokens).
5. **Verdict scoring (off-GPU):**
   ```bash
   python3 scripts/qwen38/zig/bench/evict_replay.py compare \
     --arm-a "$OUT/01-A/result.json" "$OUT/04-A/result.json" \
     --arm-b "$OUT/02-B/result.json" "$OUT/03-B/result.json" \
     --cold "$OUT/99-COLD/cold.json" \
     --min-pool-gib 6.0 \
     --output "$OUT/verdict.json"
   ```
6. **Exit / restore:** follow the window's restore policy (stop arm container, lift `:8888` firewall, restart `sparkDash`; restore `~/qwen6-start-prod.sh` with `check-prod-env.py` + `check-gpu-lock-holder` if booked as a restoring production window).

## 4. Pre-registered pass rule (enforced by `evict_replay.py compare`)

Exit codes: `0` = `PASS`, `10` = `FAIL`, `2` = `INVALID`.

1. **Delivery, config, pool, and engagement (`INVALID` on any failure):**
   - `knob_env_guard.py` and `evict_replay.py check-env` pass on every boot; `env.txt` across `01-A..04-A` differs only in `TF_CACHE_EVICT`.
   - `complete_all == true` (zero errors or truncated streams) on all 4 ABBA boots and `99-COLD`.
   - `trace_sha256` and every config key (`concurrency`, `seed`, `reply_tokens`, `time_scale`, `thinking_mode`, `exact_sample`) match identically across all 4 ABBA boots (and `trace_sha256` matches `99-COLD`).
   - `pool_budget_bytes` is non-zero on every boot, `>= --min-pool-gib` (`6.0 GiB` for `CACHE_GIB=13`, or `5.5 GiB` for `CACHE_GIB=12` fallback), and varies by <= 5% across all 4 ABBA boots.
   - Arm A boots (`01-A`, `04-A`): `evictions_by_policy_delta["main"] > 0`, `evictions_by_policy_delta["decayed_resume"] == 0`, `credited_victims_boot_total == 0`.
   - Arm B boots (`02-B`, `03-B`): `evictions_by_policy_delta["decayed_resume"] > 0`, `evictions_by_policy_delta["main"] == 0`, `credited_victims_boot_total > 0`.
2. **Exactness (`FAIL` on any mismatch):**
   - All 8 sampled resumed turns match `99-COLD` `token_sha256` on every arm.
   - Because `KV_DTYPE=fp8` at `--parallel 8` can flip near-tie tokens under concurrent batching (`docs/FP8-KV-QUALITY-EVAL.md`), `evict_replay.py run` runs a post-replay serial (`C=1`) re-query of the 8 sampled turns on the same warm boot (captured after `/stats` deltas so counters stay unpolluted). Any turn that differs during C=8 batching MUST match `99-COLD` byte-for-byte on its serial re-query; any remaining mismatch fails the leg.
   - **Direct C=8 mismatch audit:** `verdict.json` records `direct_mismatch_count` and `direct_mismatches` per arm (`A1`, `A2`, `B1`, `B2`) and emits an explicit warning in `warnings` whenever total direct C=8 mismatches on B exceed A, so the serial fallback cannot silently hide a resume-path difference.
3. **Resumed-turn TTFT (`FAIL` on regression beyond floor):**
   - Let `floor(metric) = |01-A - 04-A|` (the measured within-arm A-vs-A spread).
   - B mean `resumed_turns.ttft_p50_s <= A mean + floor(p50)`.
   - B mean `resumed_turns.ttft_p95_s <= A mean + floor(p95)`.
4. **Hit rate (`FAIL` on loss beyond floor):**
   - B mean `resumed_hit_rate >= A mean - floor(resumed_hit_rate)` (fraction of resumed turns with `cached_tokens >= 0.50 * prev_prompt_tokens`, where `prev_prompt_tokens` is the exact `resume_parent_seq`'s tokens).
   - B mean `resumed_cached_token_ratio >= A mean - floor(resumed_cached_token_ratio)` (`sum(cached_tokens) / sum(prompt_tokens)` over resumed turns).
5. **Per-cell non-regression (`FAIL` on any slower cell):**
   - Across all 4 prompt-size cells (`lt16k`, `16k_48k`, `48k_80k`, `ge80k`), B mean resumed-turn `ttft_p50_s <= A mean + floor(cell_p50)`.

## 5. Reduced scope and limitations

- **Short fixed replies (`--reply-tokens 16`) in the primary leg:** the trace's recorded completion lengths have p50 **407**, p95 **4,285**, max **8,516**, and sum **143,803** tokens. Capping replies to 16 tokens keeps the primary ABBA leg under 90 minutes, but streams hold their active slots far shorter than in production. Consequently, the **mid-decode eviction timing** that motivated this leg (where a conversation decoding 2,000-7,600 tokens over 2-5 minutes loses its prompt cache state while active and pays 17-34 s on its next turn) is **not** faithfully reproduced in the primary 16-token leg; the primary leg measures arrival-order oversubscription and multi-turn resume-credit retention only.
- **`--time-scale 0.0`:** eviction age is `s.clock - e.used - 8*credit` on an integer store-operation clock (verified in `0054` tests), not wall-clock seconds, so compressing inter-arrival idle gaps does not alter the eviction score while preserving arrival order and `--parallel 8` concurrency.
- **Full-reply sensitivity leg (`--reply-tokens 0`, recommended follow-up or direct promotion upgrade):** replaces `--reply-tokens 16` with `--reply-tokens 0` on both `run` and `cold-ref` so every turn decodes its trace-recorded `reply_tokens` (143,803 tokens total across 130 turns), reproducing production slot-hold overlap and mid-decode eviction pressure.

## 6. Spark6 wall-time estimates

Derived from the frozen trace's token volumes (`5,115,881` total prompt tokens; `2,060,786` uncached prefill tokens under production `main`; `143,803` recorded completion tokens), GB10 prefill throughput (`~3,300 tok/s`, `docs/FP8-KV-QUALITY-EVAL.md`), GB10 aggregate decode throughput (`~200 tok/s` at C=6 in `docs/FP8-KV-QUALITY-EVAL.md`, used conservatively as ~180-200 tok/s at C=8), and `OTS-632-evict-leg4` boot times (`~3.5-4.5 min` per fresh boot):

### Primary leg (`--reply-tokens 16`, `--time-scale 0.0`)

| step | work per boot | est. wall | hard timebox |
|---|---|---:|---:|
| Open + preflight | acquire `gpu.lock`, stop `sparkDash`, firewall `:8888`, verify image digest, check `CACHE_GIB=13` plan line | 2 min | 5 min |
| `01-A` (`main`) | ~4 min fresh boot + ~10.5 min prefill (`~2.06M tok / 3.3k tok/s`) + ~0.5 min decode (`130 x 16 = 2,080 tok`) + ~2 min serial exactness sample (8 turns, `396,735 tok`) | ~17 min | 25 min |
| `02-B` (`decayed_resume`) | same trace (equal or faster if hit rate rises) | ~17 min | 25 min |
| `03-B` (`decayed_resume`) | same | ~17 min | 25 min |
| `04-A` (`main`) | same | ~17 min | 25 min |
| `99-COLD` (`--prompt-cache-gib 0`) | ~4 min boot + ~2 min cold prefill (`396,735 tok` across 8 sampled turns) | ~6.5 min | 12 min |
| Close / restore | stop container, lift firewall, restart `sparkDash`, restore production + verify (`check-prod-env.py`, `check-gpu-lock-holder`) | ~8 min | 15 min |
| **Total (primary)** | **4 ABBA boots + 1 cold boot + open/restore** | **~85 min (~1 h 25 min)** | **120 min (2 h)** |

### Sensitivity leg (`--reply-tokens 0`, trace completion lengths, `--time-scale 0.0`)

Identical commands as section 3 with `--reply-tokens 0` on both `run` and `cold-ref` (all other flags identical):

| step | work per boot | est. wall | hard timebox |
|---|---|---:|---:|
| Open + preflight | same | 2 min | 5 min |
| `01-A`..`04-A` (each, 4 boots) | ~4 min boot + ~10.5 min prefill + ~12-13 min decode (`143,803 tok` at ~180-200 tok/s aggregate) + ~2.5 min serial exactness sample | ~29.5 min x 4 (~118 min) | 40 min/arm |
| `99-COLD` (`--prompt-cache-gib 0`) | ~4 min boot + ~2 min cold prefill + ~1.5 min decode across 8 sampled turns | ~8 min | 15 min |
| Close / restore | same | ~8 min | 15 min |
| **Total (sensitivity, `--reply-tokens 0`)** | **4 ABBA boots + 1 cold boot + open/restore** | **~136 min (~2 h 16 min)** | **180 min (3 h)** |

## 7. Result as run (2026-12-15, OTS-988)

The primary leg ran on spark6 18:24-19:26Z, on the `main` composition image at `c7d87802` (tree `3742cf5e`),
production shape (`--parallel 8 --context 262144 --kv-cache fp8`, `CACHE_GIB=13`), with the frozen trace at
`--reply-tokens 16 --time-scale 0.0` (130 requests, 116 resumed turns, seed 905): ABBA with a fresh boot per
arm (`01-A`, `02-B`, `03-B`, `04-A`) and one `99-COLD` reference (`--prompt-cache-gib 0`).

**The leg was valid**, so its verdict counts: the env audit showed `TF_CACHE_EVICT` as the only difference
between arms (`01-A` against `04-A` is empty), each boot's evictions were counted under its own policy, and
8/8 exactness probes per arm came back with 0 mismatches.

**The verdict is FAIL.** The resumed turns lost **10.8 points of hit rate** (A 0.8362 against B 0.7284; the
pre-registered floor is 0, so any drop fails) and **6.5 points of cached-token ratio** (A 0.7371 against
B 0.6723). The arm engaged and then cost: boot `credited_victims` 143 and 150 on B against 0 on A, while the
eviction totals are close (A 459, B 434) - the loss is in which states the policy chose to keep, not how many
were dropped. p50 and p95 sat inside their floors and mixed in sign, so there is no latency win to trade
against the hit-rate loss. The sensitivity leg (`--reply-tokens 0`) was not run and is not queued: it was the
upgrade path for a PASS, and a hit-rate FAIL leaves nothing for it to rescue.

`TF_CACHE_EVICT=main` stays the default; the lever is retired as a default candidate and kept opt-in, off.
Receipt: `docs/receipts/OTS-988-decayed-resume-real-traffic/RESULT.md`.
