# Real-traffic replay measurement leg for `TF_CACHE_EVICT=decayed_resume` (OTS-905)

Status: SPEC, pre-registered (host-only prep; do not run without a booked spark6 window on OTS-391).
Harness: `scripts/qwen38/zig/bench/evict_replay.py` (stdlib-only, unit-tested in `scripts/qwen38/zig/bench/tests/test_evict_replay.py`).
Frozen trace: `scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json` (`sha256: d564361efc67e5f92108a5d3f37882af1bc27a184b1e85c46d9ee43077bd95a8`).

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
- Both arms MUST run on the **`main` composition image** (`patches/main-b25ea98de-r5-dev/` at current `main` head, which carries `TF_CACHE_EVICT=decayed_resume` and patches `0053`/`0054`/`0055`, booted via the widened-filter launcher `~/qwen-zig/start.sh` with `knob_env_guard.py`) configured in the **production serving shape** (`--parallel 8 --context 262144 --kv-cache fp8`, production-matched prompt-cache pool size).
- A `PASS` verdict promotes `TF_CACHE_EVICT=decayed_resume` as the default in `scripts/qwen38/zig/target/env/dev.env` and `scripts/qwen38/zig/qwen6-start.sh` (which takes effect in production when `main` retires `production` per `AGENTS.md`). Turning `decayed_resume` on inside the frozen `origin/production` branch earlier would require a separate, owner-approved hotfix port of `prompt_cache_decay.zig`, `0053`/`0054`/`0055`, and the widened launcher filter.

## 1. Traffic source audit (host-only, zero prompts or secrets copied)

Two production data sources were inspected read-only on 2026-12-06:

| source | coverage | fields available | limitations | prompts / secrets present? |
|---|---|---|---|---|
| CT105 (`litellm-router`) PostgreSQL `litellm."LiteLLM_SpendLogs"` (`model_group='qwen3.8-local'`) | 16,261 requests (`2026-10-10` to `2026-12-06`); 4,358 in Dec 4-6 | `startTime`, `completionStartTime`, `endTime`, `request_duration_ms`, `prompt_tokens` (p50 45,646, p95 116,339, max 145,861), `completion_tokens` (p50 605, p95 4,246), `cached_tokens` via `metadata->'usage_object'` (4,223/4,358 rows), real client TTFT (p50 0.99 s, p95 50.89 s), real concurrency (1-16 in-flight, commonly 1-9) | `session_id` is unique per request (4,358/4,358 distinct), `end_user` has 1 distinct value, `agent_id` is null on all rows: LiteLLM alone cannot group turns into conversations or prefix trees | `messages` column is empty/null on 0/16,261 rows; `api_key` never queried or copied |
| spark6 serve logs (`~/qwen38-logs/rank0-2026120{4,5,6}.log`) | 15,428 completed requests across Dec 4-6 | RFC3339 timestamps, `prompt`, `cached` (`resumed at`), `kept`, `states`, `used/budget MiB` (live production budget 5,747-6,858 MiB, typically ~6,500-6,723 MiB), cumulative `hits/misses/evicted`, `thinking`, `tokens` (completion length) | Does not log client arrival time separately from completion time; evicted resumes appear as `cached=0` misses and are reconstructed from monotonic prompt growth | Zero prompt text and zero secrets exist in `rank0-*.log` |

### Real-traffic eviction evidence observed on spark6 + CT105

Cross-referencing CT105 `SpendLogs` against spark6 `rank0-20261204.log` in the peak production window `2026-12-04T18:00:00Z..18:30:00Z` (budget `6,723 MiB`, 267 real evictions) shows live multi-turn conversations being evicted while decoding and immediately paying 17-34 s cold prefills on their very next turn (<1 s later):

- `18:01:42.4Z` turn finished (`prompt=41,321`, `cached=40,881`, `out=4,481`) -> `18:01:43.1Z` next turn (`prompt=43,936`, `cached=0`) paid **17.51 s TTFT**.
- `18:02:38.2Z` turn finished (`prompt=84,664`, `cached=82,423`, `out=5,377`) -> `18:02:39.0Z` next turn (`prompt=85,626`, `cached=0`) paid **33.56 s TTFT**.
- `18:03:47.2Z` turn finished (`prompt=53,869`, `cached=53,088`, `out=7,616`) -> `18:03:47.8Z` next turn (`prompt=54,094`, `cached=0`) paid **22.63 s TTFT**.

Meanwhile, warm resumed turns in the same window paid **0.36-1.96 s TTFT**.

### Frozen shape-faithful trace

Because raw prompts are neither stored in LiteLLM nor allowed off their host, `evict_replay.py extract` was run directly on spark6 against `~/qwen38-logs/rank0-20261204.log` (`2026-12-04T18:00:00Z..18:30:00Z`), returning only pure numeric/structural metadata into `scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json`:

- Requests: **130** (tiny 13-token health probes filtered out; 104 resumed turns across 4 prompt-size cells: `lt16k` = 16, `16k_48k` = 54, `48k_80k` = 29, `ge80k` = 5).
- Conversations: **26** (**22** multi-turn, **4** single-turn; 1 to 22 turns per conversation; 21 reconstructed evicted-resume links).
- Prompt sizes: p50 **41,116**, p95 **85,193**, max **90,145** tokens (total 5,115,881 prompt tokens; 2,060,786 uncached prefill tokens under production `main`).
- Turn gaps: p50 **37.43 s**, p90 **200.53 s**.
- Production reference pressure: **267 evictions** in 30 min at **6,723 MiB** budget.
- Prompt synthesis: `PromptSynthesizer(seed=905)` builds deterministic synthetic text per `(seed, conv_id, prompt_tokens)` where turn `k >= 1` strictly extends turn `k-1`'s exact prefix string, preserving multi-turn prefix reuse and allowing byte-identical cold-boot exactness checks without any real prompt content.

## 2. Arms and boot shape

| arm | image | launcher | `TF_CACHE_EVICT` | serving shape |
|---|---|---|---|---|
| A (control) | `main` composition image built from `patches/main-b25ea98de-r5-dev/` (includes `0053`/`0054`/`0055`; e.g. fresh build of `main` head or `tensorfold-qwen38:ots632l4-evict` `sha256:7223109e3139...`) | `~/qwen-zig/start.sh` (`^(TENSORFOLD\|TF_)` filter) | `main` (explicit, equal to unset engine default per `dev.env`) | `CHECKPOINT=int4 VISION=0 KV_DTYPE=fp8 PARALLEL=8 CONTEXT=262144 TENSORFOLD_CUDA_KERNELS=native TENSORFOLD_MEMORY_RESERVE_GIB=10 TF_FLASHNEXT_KV_PAGES=4096 TF_FLASHNEXT_MTP_WEIGHTS=mxfp8 HOST=127.0.0.1 PORT=8080 --dashboard --prompt-cache-gib 12` |
| B (treatment) | identical image ID as Arm A | identical | `decayed_resume` | identical to Arm A |
| `99-COLD` | identical image ID as Arm A | identical | `main` | identical shape with `--prompt-cache-gib 0` (serial exactness reference) |

### Production pool size notes

- Live production on spark6 (`ots295-head-45cf3f8c`, `--parallel 8 --context 262144 --kv-dtype fp8`) gets **6,361-6,723 MiB (~6.2-6.6 GiB)** of in-RAM prompt cache (`docs/receipts/KvTierShip/SHAPES.md` shape (d) and `rank0-20261204..06.log`).
- On `main` with `TF_FLASHNEXT_KV_PAGES=4096`, `kv_pool.split` grants roughly half of `--prompt-cache-gib` as store budget (`ask - floor(ask / 2 / 110.28 MiB) * 110.28 MiB`, `docs/receipts/KvTierShip/SHAPES.md` section 1):
  - `--prompt-cache-gib 12` yields **~6.2 GiB** of store budget (matching live production's 6.2-6.6 GiB pool) while leaving ~19 GiB of KV pages for 8 streams. Pass `--min-pool-gib 5.5` to `evict_replay.py run` so a mis-sized boot fails immediately.
  - Do **not** pass `--prompt-cache-disk` in this leg: disk recall (`0055`) is unit-tested separately and would confound in-RAM eviction ordering. Clear any leftover `/cache/kv` before every boot (`clear_dstore`).
  - If the operator also wants a secondary sensitivity read at `dev.env`'s current `--prompt-cache-gib 6` ask (3,166 MiB store budget, ~half of production's pool), book it as a separate follow-up leg with `--min-pool-gib 2.8`; never mix pool sizes inside one ABBA comparison (`evict_replay.py compare` marks >5% cross-boot pool drift `INVALID`).
- **Preflight boot check:** before arm `01-A` starts the replay, record the boot `PLAN` line and `/stats` `prompt_cache.budget_bytes` to verify `--parallel 8 --context 262144 --kv-cache fp8 --prompt-cache-gib 12` boots cleanly and grants >= 5.5 GiB. If memory headroom on `main` clamps the store below 5.5 GiB, halt before the leg and adjust the ask in a pre-registered spec revision rather than silently running a smaller pool.

## 3. Window protocol (ABBA, fresh boot per arm)

1. **Isolation (AGENTS.md benchmark rules):**
   - Acquire `~/work/gpu.lock` via the window driver (never under a plain outer `flock` if self-locking).
   - Stop `sparkDash`: `ssh root@proxmox.ots-int.net "pct exec 111 -- systemctl stop sparkdash"` (restarted in an `EXIT` trap).
   - Firewall `:8888` (`~/fw8888.sh on`, lifted in `EXIT` trap) and bind the benchmark serve to `HOST=127.0.0.1 PORT=8080`.
   - Record `/health` request counts before and after every arm; any outside request invalidates that boot.
   - Record `nvidia-smi` GPU temperature, SM clock, power draw, and `/proc/meminfo` `MemAvailable` before every boot.
2. **Boot order:** `01-A` (`main`), `02-B` (`decayed_resume`), `03-B` (`decayed_resume`), `04-A` (`main`), then `99-COLD` (`--prompt-cache-gib 0`).
3. **Per-boot steps (`01-A`..`04-A`):**
   - Clear disk store (`clear_dstore`), boot fresh container, wait for `/health` 200.
   - Save `image-id.txt`, `cmd.json`, `env.txt`, `boot.log`, `stats-before.json`.
   - Run override delivery guard: `python3 docs/knob-receipt-2026-11-20/scripts/knob_env_guard.py --env-file "$d/env.txt" --overrides "TF_CACHE_EVICT=<arm>"` (hard fail if dropped).
   - Run replay at production concurrency (`--parallel 8`):
     ```bash
     python3 scripts/qwen38/zig/bench/evict_replay.py run \
       http://127.0.0.1:8080 "$MODEL" \
       scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json \
       --concurrency 8 --time-scale 0.0 --reply-tokens 16 --thinking off \
       --seed 905 --min-pool-gib 5.5 --exact-sample 8 \
       --output "$d/result.json"
     ```
   - Save `stats-after.json` and `server.log`, stop and remove the arm container.
4. **Cold exactness boot (`99-COLD`):**
   - Boot identical image with `--prompt-cache-gib 0`.
   - Run:
     ```bash
     python3 scripts/qwen38/zig/bench/evict_replay.py cold-ref \
       http://127.0.0.1:8080 "$MODEL" \
       scripts/qwen38/zig/bench/traces/qwen38-real-20261204T1800Z.json \
       --reply-tokens 16 --thinking off --seed 905 --exact-sample 8 \
       --output "$OUT/99-COLD/cold.json"
     ```
   - The 8 deterministic stratified sampled turns (`select_exact_sample(..., 8)`) are seqs `27, 36, 50, 52, 60, 89, 118, 128` (2 per stratum across `lt16k`, `16k_48k`, `48k_80k`, `ge80k`, all reconstructed evicted-resume turns).
5. **Verdict scoring (off-GPU):**
   ```bash
   python3 scripts/qwen38/zig/bench/evict_replay.py compare \
     --arm-a "$OUT/01-A/result.json" "$OUT/04-A/result.json" \
     --arm-b "$OUT/02-B/result.json" "$OUT/03-B/result.json" \
     --cold "$OUT/99-COLD/cold.json" \
     --output "$OUT/verdict.json"
   ```
6. **Exit / restore:** follow the window's restore policy (stop arm container, lift `:8888` firewall, restart `sparkDash`; restore `~/qwen6-start-prod.sh` with `check-prod-env.py` + `check-gpu-lock-holder` if booked as a restoring production window).

## 4. Pre-registered pass rule (enforced by `evict_replay.py compare`)

Exit codes: `0` = `PASS`, `10` = `FAIL`, `2` = `INVALID`.

1. **Delivery & engagement (`INVALID` on any failure):**
   - `knob_env_guard.py` passes on every boot; `env.txt` across `01-A..04-A` differs only in `TF_CACHE_EVICT`.
   - `complete_all == true` (zero errors or truncated streams) on all 4 ABBA boots and `99-COLD`.
   - `pool_budget_bytes` varies by <= 5% across all 4 ABBA boots and exceeds `--min-pool-gib 5.5`.
   - Arm A boots (`01-A`, `04-A`): `evictions_by_policy_delta["main"] > 0`, `evictions_by_policy_delta["decayed_resume"] == 0`, `credited_victims_boot_total == 0`.
   - Arm B boots (`02-B`, `03-B`): `evictions_by_policy_delta["decayed_resume"] > 0`, `evictions_by_policy_delta["main"] == 0`, `credited_victims_boot_total > 0`.
2. **Exactness (`FAIL` on any mismatch):**
   - All 8 sampled resumed turns match `99-COLD` `token_sha256` on every arm.
   - Because `KV_DTYPE=fp8` at `--parallel 8` can flip near-tie tokens under concurrent batching (`docs/FP8-KV-QUALITY-EVAL.md`), `evict_replay.py run` automatically runs a post-replay serial (`C=1`) re-query of the 8 sampled turns on the same warm boot (captured after `/stats` deltas so counters stay unpolluted). Any turn that differs during C=8 batching MUST match `99-COLD` byte-for-byte on its serial re-query; any remaining mismatch fails the leg.
3. **Resumed-turn TTFT (`FAIL` on regression beyond floor):**
   - Let `floor(metric) = |01-A - 04-A|` (the measured within-arm A-vs-A spread).
   - B mean `resumed_turns.ttft_p50_s <= A mean + floor(p50)`.
   - B mean `resumed_turns.ttft_p95_s <= A mean + floor(p95)`.
4. **Hit rate (`FAIL` on loss beyond floor):**
   - B mean `resumed_hit_rate >= A mean - floor(resumed_hit_rate)` (fraction of resumed turns with `cached_tokens >= 0.50 * prev_prompt_tokens`).
   - B mean `resumed_cached_token_ratio >= A mean - floor(resumed_cached_token_ratio)` (`sum(cached_tokens) / sum(prompt_tokens)` over resumed turns).
5. **Per-cell non-regression (`FAIL` on any slower cell):**
   - Across all 4 prompt-size cells (`lt16k`, `16k_48k`, `48k_80k`, `ge80k`), B mean resumed-turn `ttft_p50_s <= A mean + floor(cell_p50)`.

## 5. Spark6 wall-time estimate

Derived from the frozen trace's measured token volumes (`5,115,881` total prompt tokens; `2,060,786` uncached prefill tokens under production `main`), GB10 prefill throughput (`~3,300 tok/s`, `docs/FP8-KV-QUALITY-EVAL.md`), and `OTS-632-evict-leg4` boot times (`~3.5-4.5 min` per fresh boot):

| step | work per boot | est. wall | hard timebox |
|---|---|---:|---:|
| Open + preflight | acquire `gpu.lock`, stop `sparkDash`, firewall `:8888`, verify image digest | 2 min | 5 min |
| `01-A` (`main`) | ~4 min fresh boot + ~10.5 min prefill (`~2.06M tok / 3.3k tok/s`) + ~0.5 min decode (`130 x 16 = 2,080 tok`) + ~1.5 min serial exactness sample (8 turns) | ~16.5 min | 25 min |
| `02-B` (`decayed_resume`) | same trace (equal or faster if hit rate rises) | ~16.5 min | 25 min |
| `03-B` (`decayed_resume`) | same | ~16.5 min | 25 min |
| `04-A` (`main`) | same | ~16.5 min | 25 min |
| `99-COLD` (`--prompt-cache-gib 0`) | ~4 min boot + ~2 min cold prefill (`362,868 tok` across 8 sampled turns) | ~6.5 min | 12 min |
| Close / restore | stop container, lift firewall, restart `sparkDash`, restore production + verify (`check-prod-env.py`, `check-gpu-lock-holder`) | ~8 min | 15 min |
| **Total (primary, `--time-scale 0.0`)** | **4 ABBA boots + 1 cold boot + open/restore** | **~83 min (~1 h 25 min)** | **120 min (2 h)** |

*Real-time pacing option:* running with `--time-scale 1.0` (exact 30-min real-time inter-arrival spacing instead of `--time-scale 0.0`) adds ~15 min/arm (~145-160 min total, hard timebox 180 min). `--time-scale 0.0` is recommended for the primary leg because `TF_CACHE_EVICT`'s age clock is driven by store-operation counts (`evict_oversubscribe.py` / `prompt_cache_decay.zig`), not wall-clock seconds, so preserving arrival order and `--parallel 8` concurrency exercises the exact same eviction sequence in half the spark6 time.
