# main-5db64b793e-r5-dev - unified r5-dev composition re-seated on upstream 5db64b793e

This is the OTS-488 unified resync candidate combining `origin/main` (`patches/main-b25ea98de-r5-dev`) and `origin/checkpoint-resync-qwen` (`patches/main-7753c9be08-r5-dev`) onto current upstream `ashhart/TensorFold` `main`.

- **Repository:** `ashhart/TensorFold`
- **Base:** `5db64b793e9f31a7f2e9b28a057bda76ea2aee82` (2026-12-09 23:51:50Z; includes `8ff4ed4f3` `NS(S)` shape wrapper, `#2763` `a0d87da4a1` Flash Next KV in display carveout, `#5738` `6a8c1742d9` KV-tier dedup, `#5704` `2f0fadfd81` single-slice + round profiler, and `#3218` `27fe30acaf` `TF_FLASHNEXT_MTP_WEIGHTS` with `bf16` -> `checkpoint` rename)
- **Patch count:** 48 numbered `.patch` files (`0002`..`0064`)
- **Result tree SHA:** `3742cf5eb4ee390360f7b7db2233276f258b8913` (OTS-1620: 0057's kernel-contract fp8-tiles registration on its own `loadPrompt`ed lane, on top of OTS-730's 0064; was `3e2b4c388c937ecbb8427511bd5d778fb59b17ee`, 0064 joined, header not bumped then; was `f72c9faa59786bdd023d08fa155ebee4992c9704`, OTS-1398: 0062 + 0063 ported onto this package; was `6c1544b6e382758d6ef42401170af8a54416c833`, 45 patches) (reproduced cleanly from pristine `5db64b793e9f` by `apply.sh`)
- **Edited locally:** yes (re-seated via tree-level 3-way merge with `-X ignore-all-space`, adapted new/ported Flash Next files to upstream `NS(S)` parameterization, extended `cuda_carve.zig` for fp8 KV compatibility, and folded host compile/test fixes into their owning patches)

## Unified patch map

| patch | origin | notes |
|---|---|---|
| `0002-copy-resync.patch` | r5 (`775`) | Copy proposer resync |
| `0003-kv8.patch` | r5 (`775`) | FP8 KV cache + `NS(S)` wrapping + fp8 KV sizing in `cuda_carve.zig` / `cuda_seq_parts.zig` + `e.kv = .bf16` in upstream tests (`cuda_seq_parts_test.zig`, `cuda_share_test.zig`, `cuda_sequence_completion_test.zig`, `cuda_loop_snap_test.zig`, `cuda_paging_snap_test.zig`) |
| `0004-ngram-row-cache.patch` | `b25` (`main`) | Includes OTS-735 Windows `mapSlots`/`unmapSlots` fix + `NS(S)` wrapping on `cuda_ple_cache*.zig` |
| `0005-prompt-sync-mx128.patch` | r5 (`775`) | Dropped `zs.lane` (zero-slice retired by `#5704`), preserved `reduced_ok` + `prompt` in `cuda_tiles.zig` |
| `0006-prompt-gemm2.patch` | r5 (`775`) | Two-stage MXFP8 prompt tile |
| `0007-draft-head-4bit.patch` | r5 (`775`) | Pin `default_mode == .affine4` (`.NS(S).default_mode`) |
| `0008-shared-direct-head-piece.patch` | r5 (`775`) | Updated `flashnext_hc_norm.cuh` with upstream `WORLD == 0`, `FLASHNEXT_HC_NC`/`FLASHNEXT_STREAMS`, `flashnext_pdl::enter()`; `g.go(...)` calls in `cuda_glue.zig` |
| `0009-readout-q12.patch` | r5 (`775`) | Lossless 12-bit readout copies + `FakeK.nativeMatmulQ12` |
| `0010-round-cost.patch` | r5 (`775`) | Preserved upstream `lane_costs` + `token_rate` + `observeOverheadAt` beside `round_costs` |
| `0012-gather-direct.patch` | r5 (`775`) | Direct/buffered IO toggle for n-gram row cache |
| `0013-check-log.patch` | r5 (`775`) | Boot check log |
| `0015-kv8-pages.patch` | r5 (`775`) | Paged FP8 KV caches + `pages.layout(.bf16, ...)` in `cuda_share_test.zig` |
| `0016-readout-q12-ahead.patch` | r5 (`775`) | Q12 warp load/decode read-ahead split |
| `0018-readout-fuse.patch` | r5 (`775`) | Preserved upstream split-parts NVFP4 + `projectionMatmul` beside `readout_fuse`, `FakeK.nativeHcAct`/`nativeUpMix`, `NS(flashnext).head_piece_max`; OTS-1227 re-pin: `cuda_prompt.zig` reaches `readout_fuse` through `NS(S)` (it is a member of the generic `cuda_batch_hc` struct, not the module) |
| `0020-serving-pins.patch` | recomputed | `gradient-serving.tsv` pins |
| `0021-int4-autoround.patch` | r5 (`775`) | INT4-AutoRound loader (`cuda_int4_load.zig` in `NS(S)`), `fp8g` beside upstream `MtpWindow`, `mtp_weights.zig` `projection.dense(` count 3 -> 4 |
| `0022-int4-serving-pins.patch` | recomputed | `gradient-serving.tsv` pins |
| `0023-kv-tier-fp8.patch` | r5 (`775`) | FP8 disk-tier image format (upstream `context()` dropped) |
| `0025-kv-tier-pool.patch` | r5 (`775`) | Learning refusal when pool leaves cache zero bytes |
| `0026-kv-tier-full-ask.patch` | r5 (`775`) | Full cache ask for families without snapshot slots |
| `0027-draft-head-format.patch` | r5 (`775`) | `storedRows` + `DraftHeadFormat` guard + `cuda_mtp_head_format_test.zig` in `NS(S)` (manual recode block dropped for upstream `#3218` `MtpWindow`) |
| `0028-draft-head-format-pins.patch` | recomputed | `gradient-serving.tsv` pins |
| `0034-cache-slots-asked.patch` | r5 (`775`) | Cache slots accounting fix |
| `0036-int4-test-fixtures.patch` | r5 (`775`) | INT4 test fixtures |
| `0038-int4-lane-fixture-optionals.patch` | r5 (`775`) | `cuda_paging_batch_test.zig` optionals beside `affine8 = null` |
| `0040-serving-pins.patch` | recomputed | `gradient-serving.tsv` pins |
| `0041-prompt-ks-tile.patch` | r5 (`775`) | 64-column fused BF16 prompt tile (`qmmf_prompt.zig` load + `qmmf.zig` dispatch beside `prompt_quant`/`fp4_wide`); OTS-1227 re-pin: the two `readout_fuse` context lines follow 0018 to `NS(S).readout_fuse` |
| `0042-part-rows-test.patch` | extracted from `775:0042` | Retains `cuda_part_rows_test.zig` + `cuda_batch.zig` test import (zero-slice removal retired by `#5704`) |
| `0044-env-prompt-ks-cases.patch` | r5 (`775`) | Valid env cases for `TF_FLASHNEXT_PROMPT_KS_*` |
| `0045-serving-pins.patch` | recomputed | `gradient-serving.tsv` pins |
| `0046-draft-head-int4.patch` | `b25` (`main`) | Includes OTS-552 `packers_max = 16` + OTS-471 `cpuCount` warning + `cuda_int4_pad_lane_test.zig` updated to `NS(flashnext)` and `usize` `lane()` return |
| `0047-draft-head-int4-pins.patch` | recomputed | `gradient-serving.tsv` pins |
| `0048-shared-gu-fork.patch` | r5 (`775`) | Stitched `[gate; up]` shared expert + early side-stream fork (`cuda_batch_seq_state.zig` in `NS(S)`, `projectionMatmul`, `g.go(...)`, `r.k.bf16 = null` in mock rig) |
| `0050-qmmf-limit-records-133.patch` | `775` | QMMF prompt/shared 13.3 receipts in `pending_133.zig` |
| `0051-gather-plain-note.patch` | `b25` (`main`) | Plain-reader boot note |
| `0052-qmmf-ldo.patch` | `b25` (`main`) | Strided mixed-projection `TF_QMMF_LDO` (updated to `usize` `lane()` return) |
| `0053-evict-counter.patch` | `b25` (`main`) | Eviction policy counter + OTS-809 adapter fix |
| `0054-resume-carry-min-prefix.patch` | `b25` (`main`) | Resume carry min-prefix credit (preserved `rows_pin.zig` + `lookup_failed`) |
| `0055-disk-recall-credit.patch` | `b25` (`main`) | Disk recall credit (preserved `pin.victimOthers`) |
| `0056-image-budget-16384.patch` | `775` | 16,384-token image budget (subsumes `b25`'s `0050-vision-image-tokens`, preserves upstream video fields in `Limits` and `images.maxRows`) |
| `0057-fp8-prompt-tiles.patch` | `775` (`0051`) | Block-FP8 (`FP8G`) prompt tiles behind `TF_FLASHNEXT_FP8_PROMPT_TILES` (beside upstream FP4/MXFP8 `qmmf_quant.zig`) |
| `0058-draft-stop-lines.patch` | `775` (`0060`) | Split running-product stop lines, shared depth cap, and width switch |
| `0059-warm-turns-off-switch.patch` | `775` | `TENSORFOLD_WARM_TURNS` wired into upstream `cuda_host_store.zig` |
| `0060-contract-sm121-records.patch` | `b25` (`main`) | Narrowed to `contract_limits.zig` `SMS`/`ABSENT` filtering (preserving `volta`), `build/cuda.zig` fatbin installs, and `qmmf_ld_records` 13.3 receipts |
| `0061-serving-pins.patch` | recomputed | Final `gradient-serving.tsv` pins (0 stale rows) |
| `0062-serve-stop-closes-idle-connections.patch` | OTS-1369 | A stop closes idle keep-alive connections (`Shed.closing`, set after the drain) so `closeIdle` succeeds and the engine closes through its normal path; before, `serve.zig` took `process.exit(0)` ahead of `Engine.deinit` (lost deinit-time reports such as `TF_FLASHNEXT_GRAPH_STATS`). Test: `drain_test.zig` + `http_limits_test.zig`, step `test-server-idle-stop-host`. Upstream `main` `797a27fbb5` has the same early exit (upstream candidate, no PR opened) |
| `0063-serve-stop-sheds-polling-connections.patch` | OTS-1388 | 0062 follow-up (Gemini Neon review, Finding 1): a client that keeps sending non-generating requests (`/metrics`, `/v1/models`; `/health` already answers 503 + close while draining) on a keep-alive connection was never shed, so `open_connections > 0` outlived the 2 s wait and `serve.zig` still took `process.exit(0)`. Now `Server.connection` stops after `dispatch` once `closing` is set, `Server.dispatch` sets `conn.close` while `draining`/`closing` (reply carries `Connection: close`), `awaitInput` checks `shed.due(0)` before its first `poll`, and the fallback log reports open and generating counts. `Status.metrics` writes `Connection: close` when `conn.close` is set (the text reply built its own headers and never did; found by the new assertion). Test: `drain_test.zig` (`/metrics` poller every 300 ms across SIGTERM, asserting a reply sent during the stop carries `Connection: close`; EOF checks on `fresh` and `reused`), step `test-server-idle-stop-host`. Upstream candidate with 0062, no PR opened |

## Retirements

See `RETIRED.md` in this directory for the full retirement table (`0001`, `0014`, `0024`, `0042-single-slice`, `0043-round-prof`, `0050-vision-image-tokens`, and upstream-covered pieces of `0023`, `0027`, `0060`).

## Host gates (tree `6af02489d7fd9064d039fa211a0e7797023f4788`, superseded by the OTS-1227 re-pin below)

- `patches/main-5db64b793e-r5-dev/apply.sh --check`: 45 patches apply cleanly on `5db64b793e9f`.
- `scripts/check-patch-reverts.py patches/main-5db64b793e-r5-dev`: 45 patches, 181 findings, 181 allowed, 0 open, 0 stale (`REVERTS.allow` written from scratch for `5db64b793e`).
- `zig fmt --check` across every modified `.zig` file in `6af02489d7fd`: 0 diffs.
- Zig host test gates on pristine-applied `6af02489d7fd` (`zig 0.17.0`, `-Dfixed-cpu`, `forge-build`): `test-gradient-serving` (1/1 pass), `test-environment-host` (pass), `test-flashnext-train-readout-host` (554 pass, 2 skip), `test-flashnext-carveout-host` (52 + 22 = 74 pass), `test-flashnext-part-rows-host` (48 pass), `test-flashnext-int4-host` (56 pass, 1 skip), `test-flashnext-draft-head-host` (48 pass), `test-flashnext-shared-gu-host` (48 pass), `test-flashnext-readout-fused-host` (48 pass), `test-flashnext-int4-prompt-host` (35 pass), `test-qmmf-stride-host` (pass), `test-qmmf-fp8-tiles-contract-host` (pass), `test-cache-replay-host` (pass), `test-cache-confirm-host` (pass), `test-cache-agent-host` (pass).
- `check-native-cuda-host` and `compile-cuda-tests`: passed (exit 0) on the pre-replay working tree (`work-tf`, same non-test sources; re-run on `replay-tf` queued behind concurrent OTS-957/OTS-618 jobs filling `forge-build.slice` at 9472M/9216M). Full `test-cuda-host` sweep timed out at 900s on `work-tf` after exposing the `cuda_int4_pad_lane_test.zig`, `cuda_lanes_vision_test.zig`, and `cuda_seq_parts_test.zig` fixes (all three folded into `0046`, `0056`, `0003` and re-verified on `replay-tf`).
- Not GPU-qualified yet: Stage 3 spark6 GPU legs (production vs checkpoint ABBA, `TF_CUDA_CARVEOUT=1` capacity boot, `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` vs `checkpoint` on INT4) are proposed on OTS-488 and required before `main` merge.

## OTS-1227 re-pin (2026-12-11): native compile fix

Head `197a1599` did not compile: `cuda_prompt.zig:133` read `@import("cuda_batch_hc.zig").readout_fuse`, but `readout_fuse` is a member of the generic `NS(S)` struct since upstream `8ff4ed4f3`. `0018` and the matching context lines in `0041` now read `.NS(S).readout_fuse`; no other edits. The earlier gates ran `apply.sh --check` and a tree-hash match, not a native compile, so they never saw it.

- Result tree: `f4b79dca261800f5142d1a09b708edaac3178cec` (`apply.sh` real apply on a fresh `5db64b793e`, 45 patches; `SHA256SUMS` re-derived).
- Native compile (forge, zig 0.17.0, `-Dfixed-cpu`): `check-native-cuda-host compile-cuda-tests`, 25/25 steps succeeded. This is now a required receipt for any re-pin of this package.
- `zig fmt --check` on `cuda_prompt.zig` and `cuda_batch_hc.zig`: 0 diffs. `check-patch-reverts.py`: 45 patches, 181 findings, 181 allowed, 0 open, 0 stale. `check-patch-packages.sh`: CLEAN.
- Grep of the flashnext tree for module-level reach into any `NS(S)` file (`@import("<ns file>").<name>` without `.NS(`): one hit, `cuda_stitch.zig` `names_capacity`, which is a top-level `pub const`, so valid. No other hits.

## OTS-1227 records-only re-pin (2026-12-11): the sm_121 kv8 attention records

The `kernel-contract-limits` audit on the checkpoint image (`fb9378a5`, nvcc 13.3, `sm_121`) printed 607 `(record stale)` lines and no limit failure. Against a pristine `5db64b793e` image built with only the audit tooling of `0060` (no kernel or record changes), **599 of the 607 are stale upstream too** (pre-existing drift, not fixed here), 8 are ours, and 12 records stale on the pristine image are current on ours (0060's `pending_133` and `qmmf_ld` records). The 8 are the `--kv-cache fp8` attention launches from `0003`/`0015` (`flashnext_kv8_pending.zig`): the `sm_121` row's static shared bytes were recorded as 1152/1664/2048 and measure 128/640/1024. `0060` now refreshes that row for `fn_attn_{prep,prep_media,chunks,fused}_kv8` and their `_paged` forms (registers and bounds unchanged; the `sm_120` row is left alone because the audit measured `sm_121` only). `REVERTS.allow` lists the 8 lines. Records only: no `.cu`, so the fatbins are expected to be sha-identical to `fb9378a5`'s.

**The other 599 stale `sm_121` records are upstream drift** (also stale on a pristine `5db64b793e` image built with only the audit tooling of `0060`), noted here and deliberately not fixed in this package. Audit on the re-pinned image: 599 stale, 0 FAIL, 2 RED controls (right reasons), 0 MISSED.

**nvcc output is not bit-reproducible for these 4 images across no-cache builds of the same package (OTS-1227):** `inkling2_ops`, `qmm`, `qmm_group`, `train` differ between two builds of the identical `147303b3` package; the other 225 fatbins are byte-identical across all three builds compared. So "the rebuilt fatbin set is sha-identical" is **not** a usable carry-over criterion; a functional check on the merge-candidate head (K″ boot, golden 6/6 equal to Window D's, plan line, offline audit) replaces it.

## OTS-1398 (2026-12-12): 0062 + 0063 ported from `checkpoint-resync-qwen-5db64b793e`

0062 (OTS-1369) and 0063 (OTS-1388) were repaired against this package's re-pinned `0060`: neither touches `0060`'s files, so both apply unchanged except 0063, which gains the changes below. Result tree `f72c9faa59786bdd023d08fa155ebee4992c9704` (47 patches on `5db64b793e9f`).

- **New assertion (Senior note 1):** the `/metrics` poller case in `drain_test.zig` asserts a reply sent while the server stops carries `Connection: close`. It failed on the first port: `Status.metrics` builds its own headers and never wrote the header, though `dispatch` set `conn.close` (the connection still ended, so a poller saw EOF; the header was missing from the wire). 0063 now adds `if (conn.close) addHeader("Connection", "close")` there. Controls (each with only the one line removed, the rest of the package intact): `dispatch`'s `conn.close = true` removed: the assertion fails; the `Status.metrics` header line removed: the assertion fails. Both lines are needed.
- **Gate labels (Senior note 3):** `test-server-security` is the 76-test step; `test-server-cpu` is the ~2.7k-test sharded suite (8 shards, `--tf-shard=i/8`). The OTS-1388 gate lines in the checkpoint record had the two names swapped.
- **For the future upstream text (Senior note 2):** fix 2 (`awaitInput` checks `shed.due(0)` before its first `poll`) sheds before `poll`, so a request already buffered when `closing` is set gets a reset, not an answer.
- Gates (forge, zig 0.17.0, `-Dfixed-cpu`): `apply.sh --check` on pristine `5db64b793e9f` (47 apply); `SHA256SUMS` ok; `check-patch-reverts.py` 47 patches, 196 findings, 196 allowed, 0 open, 0 stale (7 new `0063` rows); `check-patch-packages.sh` clean; `zig fmt --check` on the 8 touched `.zig` files, 0 diffs; `test-server-idle-stop-host` 52/52, plus 10 direct reruns of the test binary, all exit 0; `test-server-security` 76/76; `test-server-cpu` 8 shards run one at a time (2784 tests in all): all passed except `ollama_e2e_test` "GET /api/show with a body drops it once" in shard 3, which failed once and passed on 3 reruns of that shard (unrelated to the stop path; it failed in several shards when the 8 ran in parallel under `-j1`, which does not serialize them).

## OTS-730 (2026-12-12): 0064 FP8G joins the fused split-K form (`TF_FLASHNEXT_FUSED_SPLIT`)

- **What it does:** `TF_FLASHNEXT_FUSED_SPLIT=1` also runs block-FP8 (`Mode.fp8g`) split-K cluster calls of 2,048 or
  more output columns on the fused form, the way upstream #5263 added FP4: a separate `fuse_s_fp8g`
  (`qmmf_quant.loadFuseFp8g`, the four `FUSE_DECODE(FP8G, 16|32, bf16|fp32)` instances) beside `fuse_s_fp4`.
  `fuse_s` and its `halfModeIndex` indexing, the `fuse_s_fp4`/`fp4_wide` admission, and 0041/0057's prompt-tile
  branches are untouched. `matmulOut` admits `hm != null or fp4 or fp8g`; `stridedForm` refuses a fused-split FP8G call
  (no strided entry), as it does MXFP8/BF16's. With the switch off (`fuse_split_n == 0`) every dispatch is the base's.
- **Source:** the b25 package `upstream/tensorfold-qmmf-fp8g-fix-b25/0001` on `feat/ots730-fp8g-fix-b25` @
  `534cea45c2b650f4f16d9f6fd7e605152aa6922b` (OTS-730). Re-cut by hand for this base (that cut re-indexed `fuse_s` by
  a `fuseIndex`, which predates #5263's FP4 fused path); we wrote the text, nothing copied. Carried as cut: the
  `lane_fused_records.zig` FP8G rows (seven-int symbols), `contract_lane_half.zig`'s FP8G kind and FP8G control with
  the `(k + 127) / 128` block-scale fixture fix (`056a6b04`), and `contract_tests.zig`'s four-kind registration.
  `qmmf_fused_split_host.zig` covers FP8G (handle 23). `gradient-serving.tsv` re-pins `qmmf.cu` and `qmmf.zig` with
  a note each (`test-gradient-serving`). The b25 package's 0002 (FP8G prompt tiles) is retired, not carried.
- **Arm A exactness (forge, nvcc 13.3, `sm_121a`, `-O3`):** `qmmf.cu` from the 47-patch tree `f72c9faa` and from this
  tree: all **190** base functions have byte-identical SASS (addresses stripped) and identical `-res-usage`; 4 new
  functions (FP8G fused 16/32 x bf16/fp32, 62/79 registers, equal to the records' sm_121 column).
- **Receipts (earned on the b25 composition, not this one):** OTS-765 (spark6, 12 boots an arm, B = switch +
  0002's tiles) and OTS-817 (C = this switch alone, 7 boots an arm): engagement proven (FP8G FUSE=1 launches 57,024 on
  the arm, 0 on A), goldens 6/6 and 0 of 84 reply slots differ, decode faster on every cell, C=6/C=8 code +1.7% beyond
  A's band, nothing slower. `kernel-contract` passed all four gates for both FP8G fused entries, and the 8 new records
  were `record current`. `docs/receipts/OTS730/RESULT.md`. A 5db confirmation leg is owed before this joins `main`.
- **Tree:** `apply.sh` on pristine `5db64b793e` gives `3e2b4c388c937ecbb8427511bd5d778fb59b17ee` (48 patches).
- **Gates on `3e2b4c38`** (forge-build offloaded to unraid, zig 0.17.0, `-Dfixed-cpu`, `TMPDIR` and zig caches under
  scratch): `test-cuda-host check-native-cuda-host compile-cuda-tests test-kernel-contract test-gradient-serving`
  rc 1, `837/843 steps succeeded (3 failed)`. `check-native-cuda-host`, `compile-cuda-tests` and `test-kernel-contract`
  pass. The 3 failures all reproduce on the 47-patch base `f72c9faa` without 0064, so they are not this patch's:
  `tools/test_flashnext_pdl.py` (`flashnext_hc.cu`) and `contract_q35_launch_args_host` (`qmmf.zig: unknown attributed
  launch handle f (l.pdl)`, `matmulInto`'s launch, unchanged by 0064) fail in the base's own `test-cuda-host` run
  (`762/766`, rc 1); `test-gradient-serving` stops on `zig/src/families/flashnext/cuda_prompt.zig`, whose pin is stale on
  the base too (OTS-1227 changed 0018's bytes without re-pinning). 0064's two pins match. `apply.sh` (48 apply),
  `SHA256SUMS`, `check-patch-reverts.py` (48 patches, 200 findings, 200 allowed, 0 open, 0 stale),
  `check-patch-packages.sh` CLEAN, `check-python.sh` CLEAN, `check-env-coverage.py` (266 set, 0 missing),
  `check-register-evidence.py` 0, `check-dev-env.py` 0, `check-knob-cites.py` 0, `check-launcher-sync.py` 0 drifted,
  `check-launcher-contract.py` 0, `check-receipt-index.py` 0.

## OTS-1620 (2026-12-13): 0057's kernel-contract fp8-tiles registration runs on its own prompted lane

The full `tf-cuda-test kernel-contract` suite registered `contract_qmmf_fp8_tiles` on `&half_lane` — a copy of
`lane` that never ran `loadPrompt` — and never set `cuda.qmmf.fp8_prompt_tiles`. On every sm_12x box all 16
block-FP8 prompt rows died at `PromptTileNotLoaded`, both planted controls reported `CONTROL MISSED` (they
error at the same site, so they prove nothing), and `kernel-contract` exited rc=1 on a correct tree. Found by
OTS-1508 attempt 2 on spark6 (tree `3e2b4c388c937ecbb8427511bd5d778fb59b17ee`, raw log sha256
`757eecf1235fc7eab1b623238b112cfacdfb79d9a784cdca2dbea0d4c0f04892`); the standalone `tf-cuda-test fp8-tiles`
run does both things, which is why 0057 qualified there and not in the suite. Not caused by 0064.

- 0057's `contract_tests.zig` registration now builds its own `fp8_lane = lane` and runs `loadPrompt` on it
  (the loader refuses non-sm_12x capabilities itself, and `Registrations.append` registers nothing there
  either); `half_lane` keeps serving the `halves` array untouched.
- `contract_qmmf_fp8_tiles.zig`'s `Product.prepare`/`Product.run` set `cuda.qmmf.fp8_prompt_tiles = true` for
  the product's own calls with save/restore (mirroring `replaced`, which pins it off for the stock side), so
  no other registration in the shared suite process sees the flag; a suite-wide setting was rejected because
  `matmulOut` silently falls back to the stock kernel when the flag is on but the lane has no tiles, which
  would turn any other fp8g-weighted registration's comparison into a vacuous stock-vs-stock match.
- The comment line 0064's `contract_tests.zig` hunk ends on is kept byte-identical, so 0064 applies unchanged on
  top of the fixed 0057. Rebased onto `main` `5237366332` (0064 landed): 48 patches give `3742cf5e`, whose `zig/`
  differs from `3e2b4c38` only by the two hunks above.
- GPU receipt (spark6 GB10, OTS-1508 attempt-5 window, 2026-12-14T04:00:58Z, runner built from `cd0eabf0`, sha256
  `32877442e5ace90a39cd3badb467ff959b60865955379c0607aaea20823a4b53`): `kernel-contract "block FP8 prompt"` rc 0,
  `SUMMARY 4 kernels: 4 pass gates 1-4, 0 fail, 0 known findings; 2 controls: 2 red as planted, 0 missed`, raw
  log sha256 `7b9667e9fc69253e6e8f0695429d80cf3a708a3e7cb10b5c4a4e354de59d97ac`. Red side: OTS-1508 attempt 2.
