# Production inventory: Qwen3.8 Flash Next

| | |
|---|---|
| Date | 2026-12-08 (OTS-1111 switch + the phase-3 rename; the 2026-12-03 OTS-565 inventory below) |
| Production (live) | stock-upstream TensorFold `1bf3aca1` + the OTS-1111 13-patch series (`port/ots-1111-int4-load-kv8` @ `75f6d3a60`), image `tensorfold-qwen38:up-1bf3aca1-p4` `sha256:5f1e0e6f7c29…`, served by `~/upstream-serve/start.sh` (argv: fp8 KV, `--parallel 6`, context 262144, vision 16384/50, drafts on; `TENSORFOLD_MEMORY_RESERVE_GIB=6` in `~/upstream-serve/upstream.env`) |
| Legacy (reference) | the recipe serve, frozen: branch `legacy` (= the old `production` head `45cf3f8c66beee17a9b86bf555558760b216470f`; that ref was deleted in the rename), image `tensorfold-qwen38:legacy` = `sha256:876322c4e871fd300fbca8968e69e8c40a7e24c4760f6f1e057e15412b6aa1f3` (also tagged `ots295-head-45cf3f8c`), launcher `~/qwen6-start-legacy.sh` (a rollback replaces the live serve and keeps its container name `qwen38-flash-next-tf`). Cross-reference A/B legs only, under the GPU lock, never next to the live serve |
| Rollback (to legacy) | `~/upstream-serve/start.sh stop && sleep 12 && flock -o -n -E 75 ~/work/gpu.lock bash -c 'LOCK_HOLDER=0 ~/qwen6-start-legacy.sh'`: the stop ends the serve and its GPU-lock holder (the holder's 10 s poll is what the sleep covers), the flock refuses with 75 while a GPU window holds the lock, and `LOCK_HOLDER=0` arms the legacy launcher's deferred holder, which takes the lock the moment the flock lets go (the legacy launcher returns once the legacy serve answers). The legacy serve keeps the container name `qwen38-flash-next-tf`, so the supervisor, router and sidecars need no change; `qwen38.conf.pre-p4` is the pre-switch conf |
| Source | OTS-565 §3, posted on OTS-488 |
| Production | `origin/production` `45cf3f8c66beee17a9b86bf555558760b216470f`, image `tensorfold-qwen38:ots295-head-45cf3f8c` |
| Series | `checkpoint-resync-qwen` `b05b09e52b3bdf8825c77826d0998ddc9d94ea99` |

## OTS-565 §3 finished from `origin/production` (`45cf3f8c66…`). Host-only, nothing run on a GPU

Method: every one of the 54 names in `in/prod.env` against `git grep` on `origin/production:zig/src`, and against the checkpoint tree on spark6 (`~/work/ots559/ctx-checkpoint/tree`, read-only grep). "Absent" means no literal reader in the checkpoint's `zig/src`. It does not prove the checkpoint lacks the behaviour. Where I name a possible equivalent, that equivalence is unproven.

**Result:** 53 of the 54 rows have a reader in production (`TENSORFOLD_VIDEO_TOKENS` is the exception). By a quoted-literal source grep, 49 have no reader in the checkpoint's `zig/src`: 42 TF_FLASHNEXT and 7 TENSORFOLD. Three of those 42 (`CONFIDENCE`, `SHARED_EARLY_ROWS`, `PREFILL_TAIL`) are read through a helper and do exist, so the true count is 46. That differs from the audit's 37, which counted names carried in the binary, so doc and log strings count there. Production's readers are in a lineage the series never carried. Nothing here is a retirement error.

### Copy policy (the B′1 finding, now with production's side)
| Row | Production | Checkpoint |
|---|---|---|
| `COPY_MISS` / `COPY_RAMP` / `COPY_SHARED` / `COPY_RESYNC` | `zig/src/native/cuda.zig:289 / 290 / 292 / 297` | present, **under another name**: `TENSORFOLD_COPY_*`, `cuda_startup_phase.zig:22-32`. This is the mismatch B′1 tests |

### Levers with no same-name reader in the checkpoint
| Row (production value) | Production file:line | Checkpoint equivalent |
|---|---|---|
| `FP8_FUSED_SPLIT` (4) | `cuda_fp8.zig:81` (`modeFromEnv`) | **different knob, see below** |
| `FP8_PROMPT_TILES` (1) | `cuda_fp8.zig:86` | absent. Sets `wide` and `pfuse` prompt tiles: 128×128 for one-slice shapes of 8192+ columns from 256 rows, and the fused prompt form in 2 stages. The source comment cites +13-16% / +12-18% on GB10 |
| `MTP_FP8` (dir) | `cuda_engine.zig:590` | `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` (`cuda_mtp_mxfp8.zig`) re-codes at load; production reads a precomputed overlay dir. Equivalence unproven |
| `DRAFT_INT4` (1) | `cuda_weights.zig:1477` | `TF_FLASHNEXT_DRAFT_HEAD` (`bf16` / `affine4` / `int4`). `int4` is the nearest match; B′ runs the default. Unproven |
| `NGRAM_LATE` | `cuda_engine.zig:724` | absent |
| `NGRAM_PREFETCH` / `RANDOM` / `THREADS` (32) | `cuda_ngram_host.zig:35-42`, `:353` | absent (the whole n-gram host drafter) |
| `MULTI_VERIFY` / `MAX` (192) / `LRU` | `cuda_engine.zig:676 / 677 / 678` | absent |
| `SEQ_POOL` (8) / `SOLO_MAX` (1024) | `cuda_engine.zig:680 / 679` | absent |
| `WARM_POOL` (8) | `cuda_native.zig:172` | absent |
| `EARLY_DRAW` / `PROMPT_HEAD_SKIP` | `cuda_engine.zig:722 / 723` (`cuda_native.zig:408`) | absent |
| `UPMIX_DECODE` (1) | `cuda_engine.zig:729` | absent. Production default is on when `up_mix` is; the row only matters if its default there is off for this config, which I did not trace |
| `REDUCE_ACT` | `cuda_engine.zig:736` | absent |
| `QSA_SELECT` / `QSA_TILE` (4) | `cuda_engine.zig:755`, `cuda_prompt.zig:396` | absent |
| `BATCH_DRAWS` / `BATCH_WINDOWS` | `cuda_engine.zig:653 / 654` | absent |
| `COST_RETIME` (4) / `SHARED_COST_LEVELS` (0) | `cuda_native.zig:98`, `:407` / `:100` | absent |
| `SHARED_SLOT_LD` (1) | `cuda_engine.zig:665` | absent. `SHARED_EARLY_ROWS` is present in both |
| `DRAFT_CONTINUE` (0.20) / `DRAFT_PROPOSE` (0.05) | `cuda_engine.zig:657` | absent |
| `DRAFT_DEPTH_SHARED` (7) | `cuda_lanes.zig:201` | absent |
| `DEPTH` (15) | `cuda_native.zig:88` (default 15, max `max_drafts`) | `TF_FLASHNEXT_DRAFTS` is the likely counterpart. Unproven |
| `WINDOW` (64) | `cuda_engine.zig:102`, `cuda_native.zig:94` | checkpoint has `_WINDOW_ROWS`, `_WINDOW_GRAPH`, `_WINDOW_CHECK`, none by this name. Unproven |
| `PREFILL_ROWS` (4096) | `cuda_engine.zig:423` | absent. `PREFILL_TAIL` has a reader in both |
| `YARN` (0) | `cuda_rope.zig:126` (+ `_YARN_RAMP_POSITIONS`) | absent. Value 0 may be a no-op |
| `HEAD_ROW_TILES` (2) | `cuda_int4.zig:303` | absent by literal name (a test in the checkpoint's version of the file may carry it; I found no reader) |
| `INT4_PROMPT_GATE_UP` (1) | `cuda_int4.zig:299` | absent |
| `CONFIDENCE` (−0.15) | `cuda_engine.zig:94` | **present**, `cuda_mtp.zig:52`, same sign convention. Name read via a helper, so it doesn't match a quoted-literal grep |
| `HC_Q12` (1) | `cuda_engine.zig:793` | present, `cuda_hc_q12.zig:17` |
| `PRODUCT_STREAMS` (8) | `cuda_engine.zig:57` | absent, dead in B′ (as in the audit) |

### Server and vision rows (no TF_FLASHNEXT reader in the checkpoint's `zig/src`)
`TENSORFOLD_IMAGE_TOKENS` (`server/main.zig:59`), `MAX_IMAGES` (`:57`), `PROMPT_CACHE_WHOLE` and `_MIN` (`native/cuda.zig:308`), `WARM_TURNS` (`:315`), `VISION_PYTHONPATH` (`server/vision.zig:108`), `VISION_WORKSPACE_MIB` (`cuda_native.zig:46`). The checkpoint has no literal reader for these under `zig/src`; they may be handled outside it (CLI or Python vision side, as the audit said). **`PROMPT_CACHE_WHOLE` and `WARM_TURNS` are the two I'd check next.** They affect multi-turn latency and nothing in B′ sets them to anything that provably reaches an engine reader. Rows present in both: `CUDA_KERNELS`, `MEMORY_RESERVE_GIB` (checkpoint reader is in `hip/admission.zig`, so check it applies on CUDA), `NO_UPDATE_CHECK`. `TENSORFOLD_VIDEO_TOKENS` has a checkpoint reader only.

### `FP8_FUSED_SPLIT=4`: what 4 means, and why it is not the checkpoint's flag
- **Production** (`cuda_fp8.zig:60-90`): accepts **0, 4 or 8**, anything else refused. It is a **pipeline depth** for the block-FP8 split-K kernel. `0` = the cluster kernel (one block per K slice, slices added in the cluster). `4`/`8` = the fused form: one block walks a 64-column tile's K slices in slice order, at that pipeline depth, for row tiles 16 and 32. It applies to shapes of at least `FP8_FUSED_SPLIT_N` (default 2048) columns, below `fused_rows` rows. Production's own comment states the bits equal the cluster kernel's (checked by `fp8-fused-check`) and that a narrow shape was measured 0.51 → 1.16 ms a round, hence the column floor.
- **Checkpoint** (`fused_split.zig`): `TF_FLASHNEXT_FUSED_SPLIT` is a **bool flag** (default off) that moves wide split-K *lane calls* to the fused form at **≥2048 columns**, "CUDA only". The checkpoint's name is a different knob (no `FP8_` in it, flag not depth) with no depth control.
- **Reading:** they share the idea (fused split-K, cluster bits, 2048-column floor) but not the knob or the depth, and the checkpoint cannot select depth 4 vs 8. Whether `FUSED_SPLIT=1` reproduces production's depth-4 behaviour on the FP8 path is **not established by reading**. It needs a boot log or a kernel-symbol check. It is a candidate for the missing gain only if B′0 → B′2 does not close it.

### What this means for the decision
- Env-only fixes can reach the copy policy (B′1), the six dev-only rows (B′2), and possibly `CONFIDENCE`, `HC_Q12`, `SHARED_EARLY_ROWS`, `PREFILL_TAIL`, which already read in both.
- The rest are **features that exist only in production's lineage**: the n-gram and multi-stream drafters, `UPMIX_DECODE`, `EARLY_DRAW` / `PROMPT_HEAD_SKIP` / `NGRAM_LATE`, `QSA_SELECT`, the fp8 prompt tiles, the sequence and warm pools, and the draft-chain tuning (`DRAFT_CONTINUE`, `DRAFT_PROPOSE`, `DRAFT_DEPTH_SHARED`). Setting their names on the checkpoint does nothing. That is the port-or-accept scope decision in the packet. If useful, I can next rank them by size and risk, and attach the production commit for each one (host-only).
- Limits: the checkpoint column is a by-name grep of one tree on spark6. I did not run a build or a GPU. Equivalents marked "unproven" are guesses from names.

---
Re-run this inventory whenever production's SHA or image changes. The header SHAs show which pair this table is for.
