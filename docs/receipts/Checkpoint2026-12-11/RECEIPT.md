# Qwen3.8 Flash Next Checkpoint Receipt (OTS-488 / OTS-1227 / OTS-1368, 2026-12-11)

## Provenance

- **Gitea `main` merge head:** `1ea97c8ad87ccb22b2c40794abfa753afb9f94f7` (fast-forward from `578016b9`, `production` untouched).
- **Checkpoint tag:** `checkpoint-2026-12-11` (Docker image on spark6: `tensorfold-qwen38:checkpoint-2026-12-11`, image ID `a2de39b9ad74`, alias of `tensorfold-qwen38:ots1227-repin-6c1544b6`).
- **Upstream base:** `ashhart/TensorFold` `5db64b793e9f31a7f2e9b28a057bda76ea2aee82`.
- **Patch series:** `patches/main-5db64b793e-r5-dev` (45 patches; retired upstream-merged `0001`, `0014` #3218, `0024` #5738, `0042-single-slice` #5704, `0043-round-prof` #5704; kept `0042-part-rows-test.patch`).
- **Composed tree:** `6c1544b6e382758d6ef42401170af8a54416c833` (records-only re-pin over qualification tree `f4b79dca261800f5142d1a09b708edaac3178cec` / image `fb9378a5fca4`, proven functionally equivalent in Window E/E2).
- **Production arm:** `tensorfold-qwen38:up-1bf3aca1-p4` (`5f1e0e6f7c29`), launched through `upstream-serve/start.sh` (`PARALLEL=6`, fp8 KV, vision on at `--vision-image-tokens 16384`, 6 GiB reserve, 4.0 GiB RAM prompt cache).
- **Deployment status:** Not deployed to production. Production cutover is awaiting owner decision on OTS-488 (`awaiting_owner`), with the separate production launcher change and pre-cutover 128k long-context decode cell staged in OTS-1387.

## Stage 3 Window Summary (spark6, 2026-12-11)

1. **Window A (OTS-1063 display carveout):** `TF_CUDA_CARVEOUT=1` is not available on spark6 (`nvidia_drm modeset=0` via `/etc/modprobe.d/zz-nvidia-drm-override.conf`, no `/dev/dri/card0` in container; clean refusal `DumbBufferRefused` at `cuda/carveout.zig:247`). `dev.env` and `checkpoint.env` set `TF_CUDA_CARVEOUT=0` (inert `_MIB=1792` kept).
2. **Window B (withdrawn for speed):** The checkpoint arm ran a stale box launcher whose inline `exec env` rows overrode 4 `dev.env` rows (`DRAFT_DEPTH_SHARED`, `FP8_PROMPT_TILES`, `PRODUCT_STREAMS`, `SHARED_EARLY_ROWS`) and `HC_Q12`. Window B speed numbers are withdrawn and superseded by Window B'. Window B stands only for golden 6/6 exactness and tier-flag plumbing. Every subsequent window enforced a 235/235 byte-equal container env-of-record gate.
3. **Window B' (PROMOTE accepted by Senior Engineer (Claude), `ots1227-Bp-final.txt`):** Five fresh boots (`Ka Pa Pb Kb` + `KT`), production served shape (`PARALLEL=6`, fp8 KV, vision 16384, tier off via `--spill-gib 0`, reserve 10, no RAM prompt cache, 235/235 env rows byte-equal).
4. **Window C (`MTP_WEIGHTS` A/B + `#3218` control + R6 reserve-6 boot, `ots1227-C-final.txt`, `ots1227-R6-final.txt`):** `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` kept (`MEASURED-KEEP`: +2.6% C=1 code, +2.4% C=1 prose outside 0.6-1.8% within-arm spread; +1.0% C=8 code and +1.9% C=8 prose inside spread; golden equal; TTFT equal; -0.07 GiB resident). `#3218` `bf16` control refused cleanly in 24 s. Reserve-6 boot without prompt cache planned 298 pages (1,482,752 KV tokens, -5.7% vs production), but without a RAM prompt cache the engine refused RigMark `cache_salt` with HTTP 400.
5. **OTS-1368 Window G (`TF_FLASHNEXT_WINDOW_GRAPH=0`, `ots1227-G-final.txt`):** Verdict **DROP**. Eight fresh boots (`ABBA ABBA`, 4 per arm) at the K' shape (prose 1k / code short, 512-token replies). Graphs-off ranged -0.6% to +0.9% against graphs-on, with 0 of the C=4/6/8 cells above A's boot-median band and 5 cells below it; golden and all 42 decode reply shas identical across all 8 boots. `TF_FLASHNEXT_WINDOW_GRAPH` stays `1`.
6. **Window D (cutover shape K'' = K' + `TENSORFOLD_MEMORY_RESERVE_GIB=6` + `--prompt-cache-gib 4` + `--spill-gib 0`, `ots1227-D-final.txt`):** Four fresh boots (`Ka Pa Pb Kb`), 235/235 env rows byte-equal. Passed all four staged gates (golden 6/6 equal, decode K''/P 1.188-1.394, RigMark rc 0 on both K'' boots with `cache_salt` accepted and `cold_verified: true`, 4.0 GiB prompt cache present). Under Senior's stricter 14:36Z booking thresholds (KV tokens >= 0.94 and warm-turn TTFT <= 1.05), K'' failed capacity (0.80) and C=1 warm-turn (1.10); both are carried plainly as costs below.
7. **Baseline audit, records-only re-pin, and Window E/E2 (`ots1227-E-final.txt`, `ots1227-E2-final.txt`):** Offline `sm_121` audit against pristine `5db64b793e` plus audit tooling attributed 599 of 607 stale records to upstream drift and 8 to our package (`flashnext_kv8_pending.zig`, refreshed in `0060`, commit `147303b3`, tree `6c1544b6`, 0 FAIL / 2 RED / 0 MISSED / 599 upstream-stale). Because `nvcc` output is non-reproducible across 4 fatbins across no-cache builds, Window E/E2 ran a same-window functional control against D's image (`fb9378a5`): golden 6/6 byte-equal to Window D, identical plan line (260 pages / 28.5 GiB left on both images), and C=1 decode within 0.5% (candidate 140.96 / 139.75 prose and 104.39 / 103.95 code vs D-image control 140.90 prose and 104.46 code).

## Window B' Results: Production vs Checkpoint (K', no RAM cache, reserve 10)

### Decode (median tok/s across both boots per arm; 1k prose / short code prompts, 512-token replies; higher is better)

| cell | production (P) | checkpoint (K') | change | K'/P | drift (P / K') |
| --- | ---: | ---: | ---: | ---: | --- |
| C=1 prose | 100.80 | 138.30 | +37.2% | 1.372 | 0.7% / 0.2% |
| C=1 code | 88.95 | 102.57 | +15.3% | 1.153 | 0.2% / 0.6% |
| C=2 prose | 81.94 | 110.78 | +35.2% | 1.352 | 0.1% / 0.2% |
| C=2 code | 79.83 | 94.85 | +18.8% | 1.188 | 0.0% / 0.6% |
| C=4 prose | 63.53 | 81.18 | +27.8% | 1.278 | 0.0% / 0.5% |
| C=4 code | 68.74 | 80.65 | +17.3% | 1.173 | 0.4% / 0.2% |
| C=6 prose | 53.37 | 60.66 | +13.7% | 1.137 | 0.3% / 0.2% |
| C=6 code | 58.92 | 69.77 | +18.4% | 1.184 | 0.5% / 0.4% |
| C=8 prose | 52.65 | 57.73 | +9.6% | 1.096 | 0.2% / 0.3% |
| C=8 code | 59.31 | 70.30 | +18.5% | 1.185 | 0.3% / 0.2% |

### Cold First-Token Time (unique prompts, max_tokens 16; lower is better)

| cell | production (P) | checkpoint (K') | change | K'/P |
| --- | ---: | ---: | ---: | ---: |
| 8k C=1 | 3.671 s | 3.308 s | -9.9% | 0.901 |
| 8k C=6 | 16.462 s | 12.144 s | -26.2% | 0.738 |
| 32k C=1 | 15.312 s | 13.942 s | -8.9% | 0.911 |
| 32k C=6 | 70.428 s | 63.987 s | -9.1% | 0.909 |

### Exactness (B')

- Golden 6/6 on all 4 tier-off boots; `Ka == Kb`, `Pa == Pb`, and `K' == P`.
- Resumed == fresh (`KT` with tier on): reply sha `30efa5344244` equal to fresh boots at 9,658 prompt tokens; resumed TTFT 0.127 s vs 3.367 s fresh.

## Window D Results: Production vs Checkpoint Cutover Shape (K'', reserve 6 + 4.0 GiB RAM prompt cache)

### Decode (median tok/s across both boots per arm; higher is better)

| cell | production (P) | checkpoint (K'') | change | K''/P | boot medians (P / K'') |
| --- | ---: | ---: | ---: | ---: | --- |
| C=1 prose | 98.88 | 137.85 | +39.4% | 1.394 | 96.68, 101.08 / 139.12, 136.59 |
| C=1 code | 86.69 | 103.21 | +19.1% | 1.191 | 84.51, 88.87 / 103.87, 102.54 |
| C=6 prose | 53.30 | 68.22 | +28.0% | 1.280 | 53.17, 53.42 / 68.32, 68.09 |
| C=6 code | 59.11 | 70.20 | +18.8% | 1.188 | 59.04, 59.19 / 70.45, 69.94 |

### First-Token Times (reported, not gated; lower is better; bold = regression)

| cell | production (P) | checkpoint (K'') | change | K''/P |
| --- | ---: | ---: | ---: | ---: |
| short prompt (1k, C=1) | 0.478 s | 0.480 s | +0.4% (level) | 1.004 |
| warm turn (~8k prefix, C=1) | 0.108 s | 0.119 s | **+10.1% slower** | 1.101 |
| warm turn (~8k prefix, C=6) | 0.535 s | 0.542 s | +1.3% (level) | 1.013 |

### RigMark Full Suite (rc 0 on all 4 boots; `cache_salt` accepted, `cold_verified: true`)

| metric | production (Pa / Pb) | checkpoint K'' (Ka / Kb) | change (mean) |
| --- | --- | --- | ---: |
| decode code (tok/s) | 92.03 / 91.72 | 111.81 / 112.16 | +21.9% |
| decode prose (tok/s) | 47.37 / 49.04 | 51.01 / 50.92 | +5.7% |
| decode structured (tok/s) | 121.51 / 122.59 | 132.00 / 131.67 | +8.0% |
| concurrency C1 agg (tok/s) | 61.21 / 61.03 | 69.68 / 70.14 | +14.4% |
| concurrency C2 agg (tok/s) | 97.78 / 97.81 | 104.24 / 104.90 | +6.9% |
| concurrency C4 agg (tok/s) | 154.19 / 155.16 | 168.45 / 169.30 | +9.2% |
| cold prefill 8k (s, Ka vs Pa) | 3.00 s (2733 tok/s) | 2.79 s (2936 tok/s) | -7.0% |
| cold prefill 32k (s, Ka vs Pa) | 12.27 s (2671 tok/s) | 11.33 s (2892 tok/s) | -7.7% |
| cold prefill 64k (s, Ka vs Pa) | 25.34 s (2586 tok/s) | 23.48 s (2792 tok/s) | -7.3% |

### Capacity Arithmetic (Window D Plan Lines)

| metric | production (`up-1bf3aca1-p4`) | checkpoint K'' (D shape) | delta |
| --- | --- | --- | --- |
| resident model | 71.87 GiB | 77.07 GiB | **+5.20 GiB (+7.2%)** |
| memory reserve | 6.0 GiB | 6.0 GiB | 0 |
| left for KV and cache | 32.9 GiB | 27.3 GiB | -5.6 GiB |
| RAM prompt cache | 4.0 GiB | 4.0 GiB | 0 (costs 55 KV pages) |
| 6-stream KV capacity | 6 x 262,144 = 1,572,864 tokens | 262,144 + 243 x 4,096 = 1,257,472 tokens | **-20.1%** |

Note: KV capacity scales with free host RAM at boot (Window E/E2 observed 260 pages / 28.5 GiB left on both `repin-6c1544b6` and `ckpt-f4b79dca` when 115.39 GiB was free). Because pages are pooled across the 5 non-primary streams, the -20.1% limit bites only when 6 concurrent streams together exceed ~1.26M tokens (~210k average each). Arithmetic cache-size estimates (about 14 pages/GiB): 2 GiB ~ 270 pages (~1.37M, ~-13%); 1 GiB ~ 284 pages (~1.43M, ~-9%); 0 GiB measured at 298 pages (1,482,752, -5.7%) but breaks `cache_salt`.

## Open Items and Named Differences (for Owner Cutover Decision)

1. **KV capacity (-20.1% at 6 full-window streams) and C=1 warm-turn TTFT (+10.1%, 0.119 vs 0.108 s; level at C=6):** Documented in the Senior-reviewed cutover packet on OTS-488 (`01a265d6-599a-7a88-a2da-d329cb50c41e`), awaiting Adam's reply ("1" 4 GiB D shape, "2" 1 GiB cache option with confirmation boot, or "3" stay on production).
2. **Vision max videos (`--vision-max-videos 4` vs production engine default 2):** Served-capability difference to set deliberately in the production launcher change (OTS-1387).
3. **Unmeasured scope:** No long-context decode cell (pre-cutover condition in OTS-1387: ~128k history decode 512 tokens at C=1 and C=6, K''/P >= 0.98, golden equal), no 6-full-window concurrent load test, and whole-config comparison (individual levers not separately attributed apart from `mxfp8` and `WINDOW_GRAPH`).
4. **Cutover operational notes:** Launcher must name a disk flag (`--spill-gib 0 --prompt-cache-gib 4`, because upstream #3619 defaults to SSD spill), enforce the full-row container env gate, and read post-cutover smoke decode from a warmed boot. Rollback is `tensorfold-qwen38:up-1bf3aca1-p4` via `upstream-serve/start.sh`.

## Tracked Raw Tables

- `docs/receipts/Checkpoint2026-12-11/ots1227-Bp-final.txt`
- `docs/receipts/Checkpoint2026-12-11/ots1227-C-final.txt`
- `docs/receipts/Checkpoint2026-12-11/ots1227-R6-final.txt`
- `docs/receipts/Checkpoint2026-12-11/ots1227-D-final.txt`
- `docs/receipts/Checkpoint2026-12-11/ots1227-E-final.txt`
- `docs/receipts/Checkpoint2026-12-11/ots1227-E2-final.txt`
- `docs/receipts/Checkpoint2026-12-11/ots1227-G-final.txt`
