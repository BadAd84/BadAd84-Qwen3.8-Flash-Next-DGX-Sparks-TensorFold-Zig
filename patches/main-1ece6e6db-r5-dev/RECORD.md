# `main-1ece6e6db-r5-dev`: provenance, per-patch benefit, the collisions and the tolerance port

## What this is

Upstream TensorFold `main` at `1ece6e6dbbc073582d50738ce8e73e3c3261a73b`, then 48 patches in filename order: the r5
core levers (0001-0020), the INT4 and KV-tier six (0021-0026), the bf16 draft-head pair (0027-0028), the int4
contract suite with the tolerance branch's three commits (0029-0032), the merged serving pins (0033), the composed-gate
corrections (0034-0039), the pin rows those corrections moved (0040), the prefill-gap prompt tile (0041), the OTS-34
levers with 0041's gate finding (0042-0044) and their pins (0045), the direct int4 draft head with the loader's
packers and its pins (0046-0047), and the shared-expert stitch with its early fork (0048). It is the dev
engine: the one directory a device build applies, and the one stack whose gates decide whether the dev arm is good.

Every row of the table below names the source, whether this package edited the text, the measured benefit and the
evidence file. The source packages and branches are **not deleted**; they stay as provenance and alternatives. Once
this package is accepted, deleting any of them loses nothing that is not here: the text is carried (0001-0026, with the comment condensing and pin rows `CHANGES.md` section 8 lists, and
0027-0032 with the edits `CHANGES.md` names), and the benefit/evidence record is this file.

## Per-patch record

| # | source | text edited here | measured benefit | evidence |
|---|---|---|---|---|
| 0001 | `patches/main-1ece6e6db-r5/0001-rows.patch` | no, byte-identical | a lone stream's copy window is the boot check's largest row-exact width (48 rows on GB10 against the 32-row base); a failed or unrun check stays at 32 | `patches/main-1ece6e6db-r5/README.md` (lever table), `work/SeriesR3/REPORT.md` |
| 0002 | `patches/main-1ece6e6db-r5/0002-copy-resync.patch` | no | copy re-sync past an edit; proposals only, replies identical | `work/upsubmit/Triage/rest.md` (0002 items) |
| 0003 | `patches/main-1ece6e6db-r5/0003-kv8.patch` | yes: two comment blocks condensed (`CHANGES.md` section 8) | fp8 KV: 1,056 bytes a position and layer against 2,048 | `patches/main-1ece6e6db-r5/README.md`, `patches/1.2.7/README.md:246` |
| 0004 | `patches/main-1ece6e6db-r5/0004-ngram-row-cache.patch` | no | with 0012, its absence costs about 7.8 GiB of 4-stream headroom (20.15 GiB needed against 17.79 left, 25.6 left with it); `GATHER_EARLY=0` costs 4.5 percent on code and 4.3 on prose at four streams | `work/upsubmit/Triage/ngram.md:17,229-243,252` |
| 0005 | `patches/main-1ece6e6db-r5/0005-prompt-sync-mx128.patch` | yes: one comment block condensed (section 8) | the drain alone is -7.8 percent cold 64k at C>=2 in one receipt and flat in two; the MX128 tile is the kept half | `work/upsubmit/Triage/prompt.md:14-15` |
| 0006 | `patches/main-1ece6e6db-r5/0006-prompt-gemm2.patch` | no | the MX128 tile in two stages, two blocks an SM; acts only with 0005 | `patches/1.2.7/README.md` (0001-0007 arms, lines 24-35) |
| 0007 | `patches/main-1ece6e6db-r5/0007-draft-head-4bit.patch` | no | the draft head's 4-bit rows are the group's last lever: the 0001-0007 bundle reads 60.5/80.0 prose/code at one stream against stock 54.2/74.0 | `patches/1.2.7/README.md:24,30` |
| 0008 | `patches/main-1ece6e6db-r5/0008-shared-direct-head-piece.patch` | yes: three comment blocks condensed (section 8) | the head-piece bound fixes the 8,607-token resume (`cuMemsetD8Async ... bytes=62914560` on the pre-fix series); cold prompts read 3.40/13.74 s at 8k/32k against 3.51/14.24 | `patches/main-1ece6e6db-r2/CHANGES.md:5-40`, `work/SeriesFix/RESULT.md`, `patches/1.2.7/README.md:31` |
| 0009 | `patches/main-1ece6e6db-r5/0009-readout-q12.patch` | no | read-out down 43.6 to 40.2 ms, up 36.5 to 34.2 ms, kernels a round 69.92 to 69.45 ms | `patches/1.2.7/README.md:324-328` |
| 0010 | `patches/main-1ece6e6db-r5/0010-round-cost.patch` | no | a shared round priced from the environment; no isolated cell in the records | `work/SpeedAudit/REPORT-verify.md` (A-row on the pricing campaign) |
| 0011 | `patches/main-1ece6e6db-r5/0011-vision.patch` | no | vision linears decoded at load, image rows to 16,384; not a speed lever (vision off in the speed arms) | `work/SpeedAudit/REPORT-verify.md:141` |
| 0012 | `patches/main-1ece6e6db-r5/0012-gather-direct.patch` | no | the row cache's page-cache path; the 0004/0012 bundle's capacity term is the measured one | `work/upsubmit/Triage/ngram.md:229-268` |
| 0013 | `patches/main-1ece6e6db-r5/0013-check-log.patch` | yes: one comment block condensed (section 8) | the self-check logs its first differing row; a diagnostic | `work/SeriesR3/REPORT.md` |
| 0014 | `patches/main-1ece6e6db-r5/0014-mtp-mxfp8.patch` | yes: one comment block condensed (section 8) | the drafter's BF16 linears re-coded to MXFP8 at load; the arm is the INT4 package's `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` | `patches/main-1ece6e6db-r5-int4/README.md` (serve settings), `patches/1.2.7/README.md` (MTP section) |
| 0015 | `patches/main-1ece6e6db-r5/0015-kv8-pages.patch` | yes: seven comment blocks condensed (section 8) | pages admit 6 and 8 streams at 262,144: 144.2/204.8 and 160.5/234.3 against refused (30.23 GiB against 27.26, and 40.31 GiB); 18,880 against 30,784 bytes a token | `patches/1.2.7/README.md:246,270-276,288-300` |
| 0016 | `patches/main-1ece6e6db-r5/0016-readout-q12-ahead.patch` | no | 0009's tile loads two groups ahead; the Q12 pair is the 0.47 ms row, the fused form 0.45 ms more | `patches/1.2.7/README.md:317,349-352` |
| 0017 | `patches/main-1ece6e6db-r5/0017-fused-split.patch` | yes: three comment blocks condensed (section 8) | split over K at 2,048 columns or more below 256 rows; 0.45 ms a round, +0.4 to +1.3 percent at eight | `patches/1.2.7/README.md:317,349-352` (`work/SpeedAudit/REPORT-verify.md` A29) |
| 0018 | `patches/main-1ece6e6db-r5/0018-readout-fuse.patch` | yes: twelve comment blocks condensed (section 8) | launches 1,649.5 to 1,420.0 a round, read-out kernels 9.938 to 9.130 ms, +1.8 percent at eight | `patches/1.2.7/README.md:374-402`, `work/Fuse0018Fix/RESULT.md:356` |
| 0019 | `patches/main-1ece6e6db-r5/0019-fused-split-contract.patch` | yes: one added header line dropped (section 8) | the fused split's kernel contract (gates 1-4) | `patches/1.2.7/README.md` (contract section) |
| 0020 | `patches/main-1ece6e6db-r5/0020-serving-pins.patch` | yes: five rows regenerated after the comment fixes (section 8) | the r5 series' 28 serving-pin rows; `pincheck` failing 0 | `patches/main-1ece6e6db-r5/RECORD.md` |
| 0021 | `patches/main-1ece6e6db-r5-int4/0021-int4-autoround.patch` | yes: one quoted comment line follows 0018 (section 8), and the routed prompt dispatch wired with its host test (`CHANGES.md` section 9) | the INT4 checkpoint served: decode 0.79 of production on prose and 0.95 on code at eight streams, level on code at one, two and four; internal exactness 20 of 20 | `work/DevVsProd/RESULT.md`, `work/QInt4/RESULT.md`, `work/R5Int4Fix/RESULT.md`; quality not measured: `work/Int4Window/QUALITY-DEFECT.md`; the prompt dispatch's host test and fail-closed arms: `CHANGES.md` section 9 |
| 0022 | `patches/main-1ece6e6db-r5-int4/0022-int4-serving-pins.patch` | yes: two quoted pin rows follow 0020 (section 8) | the INT4 port's 17 serving-pin rows | `patches/main-1ece6e6db-r5-int4/RECORD.md` |
| 0023 | `patches/main-1ece6e6db-r5-kvtier/0021-kv-tier-fp8.patch` | no | the fp8 state image, on the NVFP4 arm: first state 6,813 tokens, 232 MiB, 294 ms write, 76 ms read; a resumed prefill 0.113 s against 2.947 s cold | `patches/main-1ece6e6db-r5-kvtier/README.md`, `work/KvTierShip/RESULT.md` |
| 0024 | `patches/main-1ece6e6db-r5-kvtier/0022-kv-tier-dedup.patch` | no | on the same arm: an append turn 115.1 MiB against 228.1; a 60 GiB budget 508 append turns against 257 | `patches/main-1ece6e6db-r5-kvtier/README.md`, `work/KvTierDedup/` |
| 0025 | `patches/main-1ece6e6db-r5-kvtier-pool/0023-kv-tier-pool.patch` | no | a plan that leaves the prompt cache no bytes refuses by name (at the INT4 shape: `no prompt cache` beside `389 pages of 4096 rows`) | `patches/main-1ece6e6db-r5-kvtier-pool/README.md`, `work/KvTierShip/STATUS.md` |
| 0026 | `patches/main-1ece6e6db-r5-kvtier-pool/0024-kv-tier-full-ask.patch` | no | the store's budget at the served shape: 6,442,450,944 B with the whole ask against 3,320,107,008 B on the five-patch head | `docs/receipts/KvTierShip/SHAPES.md`, `work/TierFollowup/RESULT.md` |
| 0027 | `patches/main-1ece6e6db-r5-drafthead-bf16/0026-draft-head-format.patch` | yes: one hunk's context line, to sit after the INT4 test step (`CHANGES.md` section 2) | `TF_FLASHNEXT_DRAFT_HEAD=bf16` with `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` serves; the unfixed image refuses every request (`FormatMismatch`, HTTP 500); 28 comparison lines all `EQ`, 12 of 12 drafted replies equal to their plain twins | `patches/main-1ece6e6db-r5-drafthead-bf16/RECORD.md`, `receipt/device.tgz` |
| 0028 | `patches/main-1ece6e6db-r5-drafthead-bf16/0027-draft-head-format-pins.patch` | yes: the row value, regenerated from the merged bytes (`CHANGES.md` section 3), and one quoted row follows section 8 | the `cuda_mtp.zig` pin row: `304a8cfc153fb4cd30743d1c996e8f54501f219a0718bcf9b896ca4c5916bf2a` | `zig/tests/fixtures/gradient-serving.tsv:145`, `test-gradient-serving` |
| 0029 | PR #4183 contract slice at `d1d763ca0c13413f96aad99f9570f9c5ea983ba3` (carrier for 0030-0032) | yes: three context adaptations and one notice sentence, listed in `CHANGES.md` section 4 | the int4 experts and head through gates 1-4 and float64 at the checkpoint's widths, with two planted controls; the branch's device receipt reads 8 kernels, 8 pass, 5 controls 5 red | `work/Int4Tolerance/RESULT.md` (device summary at `3afd83b555`); host suite here: `test-kernel-contract` |
| 0030 | branch `int4-tolerance` commit `34274bd49225904960d7a4c5de92b17e83f927c1` | no (hunks apply as written; offsets only) | the `int4-contract` verb runs the suite on a built runner; the usage lists it (`USAGE 145: int4-contract`) | `work/Int4Tolerance/RESULT.md` |
| 0031 | commit `33f6110dc5494f82c6e6293d6de9adf7434ab1c6` | no | the sums' second count removed: the allowance is a median 11 percent tighter at the served width, 2 percent at k 640, under 1 percent at k 256; a stated gate lands at 2.15 times the generic bound and 0.66 of the derived allowance | `work/Int4Tolerance/DERIVATION.md`, `work/Int4Tolerance/RESULT.md` |
| 0032 | commit `3afd83b5558e57bc341eb069c4bf1af041662d48` | no | the epilogue's scalar model passes gates 1-4; three planted controls on the gate/up form are red at gate 3 (two) and gate 4 (one); gate 4's bf16 ceiling is `1 / (4.039307 u) = 63.38`, so the registration states 60 | `docs/int4-contract-allowances.md`, `work/Int4Tolerance/RESULT.md`, `work/Int4Tolerance/DERIVATION.md` |
| 0033 | this package (the INT4 package's pin convention, regenerated) | yes: generated from the merged bytes; one quoted row follows section 8 | the `root.zig` pin row after the contract export: `167d76c511f03e5ce78747066a1243dd187ecd6c6731fdd62f406f0f60c4d93b` | `zig/tests/fixtures/gradient-serving.tsv:109`, `test-gradient-serving` |
| 0034 | this package (the composed gate's finding) | yes: the test's last arm, and its comment condensed (section 8) | the pool's `named8` arm now pins the #2987 behaviour: an asked cache beside TF_KV_SHARE keeps the remainder as pages (`kept = 6 GiB - 8 slots`), copied 0; before, the test expected the remainder as copies and failed (`21 pass, 1 fail (22 total)`); after, `22/22 tests passed` | `zig/src/native/cuda_cache_capacity_test.zig:79-84`, `cuda_cache_capacity_test`, gate log |
| 0035 | this package (the composed gate's finding) | yes: the test's fixture value | the int4 port splits the shared expert's width from the routed experts' (1,280 against 640); the wider-shared fixture now starts from `wt.shared_w + 64`, the value `mismatch` compares, instead of `wt.moe_w + 64` | `zig/src/families/flashnext/cuda_config.zig:349`, gate log |
| 0036 | this package (the composed gate's finding) | yes: one dispatch guard and one fixture field | the int4 dense dispatch now applies only to the 64/128 groups `fn_int4.cu` builds, so a fixture with no group keeps the normal lane (the paged-prompt test); the split-lane fixture sets `shared_width = wt.moe_w`, the field the port reads (before, `Owned` was `undefined` there and the run overflowed at `cuda_split_lane_test.zig:289`) | `zig/src/families/flashnext/cuda_batch.zig:135`, `zig/src/families/flashnext/cuda_split_lane_test.zig:284`, gate log |
| 0037 | this package (the 39-patch gate's finding) | yes: the second fixture's field | the split-lane test builds `Owned` from `undefined` twice; 0036 set `shared_width` in the loop's fixture only, so the trailing strided-ineligible arm still read a garbage width and aborted in `matmulOut`'s stride cast (`integer does not fit in destination type`, `qmmf.zig:368` from `cuda_split_lane_test.zig:341`); the field is the default `wt.moe_w` there, as in the loop's non-split arm | `zig/src/families/flashnext/cuda_split_lane_test.zig:337`, `~/work/DevCompDebug/run39.log` |
| 0038 | this package (the 39-patch gate's finding) | yes: the fixture's two optionals | the paged-prompt fixture sets every optional `cuda_batch.lane` reads: before, `int4` was an undefined tag so the lane entered `cuda_int4.dense` with an unsupported group (35-patch run, `cuda_paging_batch_test.zig:176`), and after 0036's group guard the same garbage sent the tail branch to `nativeMatmul` with `part == 0` (`MissingLanePart`); `proj` and `out` now read `int4 = null`, `tail = null` | `zig/src/families/flashnext/cuda_paging_batch_test.zig:132-145`, `~/work/DevCompDebug/run39.log` |
| 0039 | this package (the 39-patch gate's finding) | yes: the fixture's mode | the serve-config test wrote its config files with `writeFile` and relied on the umask: on a host whose umask is 002 the file lands 0664 and `cli_config.expand`'s group-write guard refuses it, so the test failed before reaching the behaviour it tests; the fixture now chmods `serve.toml` and `big.toml` to 0644 itself, the guard untouched | `zig/src/server/cli_config_test.zig:265,322`, `~/work/DevCompDebug/run39.log` |
| 0040 | this package (regenerated from the merged bytes) | yes: two pin rows | 0035 and 0036 edit two pinned serving files, so the composition's pin check failed after them (`files 170 failing 2`) and `test-gradient-serving` named the rows; both are regenerated with `work/DevComposition/repin.py` (mode `raw`, the file's bytes): `cuda_batch.zig` `6e8e7a16...` -> `a1b14b6c...`, `cuda_config.zig` `598d1276...` -> `b512b6cc...`; after it, `files 170 failing 0` and the pin test passes | `zig/tests/fixtures/gradient-serving.tsv:119,123`, `~/work/DevCompDebug/run40.log`, `test-gradient-serving` |
| 0041 | this package (the prefill-gap port) | new file content, the lever is this package's own | the cold-prefill gap ParityGap attributed to the prompt matmul; the captured form's 64-column block on the fused K-slice prompt tile (`prompt_mm.py`'s `_b16mm_ks` `BLOCK_N=64`) behind `TF_FLASHNEXT_PROMPT_KS_N`, default off; the same sums and bits as the engine's 128-column tile (a column block changes no output element's MMA chain, per `_b16mm_ks`'s own docstring), so the lever is output-neutral and its value is speed at cold prefill | `docs/receipts/PrefillKernelPort/MECHANISM.md`, `docs/receipts/ParityGap/RESULTS.md` ("A2"), `docs/receipts/PrefillKernelPort/AB-PLAN.md`, `work/PrefillKernelPort/gates/`; the A/B ran 2026-11-25T17:13Z to 18:39Z (spark6, `ks41n`): REFUTED, both settings stay 0 (`docs/receipts/PrefillKernelPort/RESULTS.md`) |
| 0042 | this package (OTS-34, the plan's Rank 5) | new engine lines, the lever is this package's own | a native lane's reduced fp32 slice is read alone: `tiles.Result` replaces the count, and the dummy second slice and its `cuMemsetD8Async` are gone. At 32k prefill the removed traffic is about 30 GiB (48 layers x 32,768 rows x 2,560 columns x 4 B, written then read back); the plan's estimate is +2.0-3.5% cold prefill and +0.8-1.5% decode, unmeasured until the next GPU window. Bits are unchanged except a negative zero, which the single slice keeps as `-0` where the old `x + 0.0` made it `+0` | `cuda_single_slice_test.zig` (host), `docs/SpeedParityActionPlan` (Rank 5), this package's gate (`RECORD.md`, Checks) |
| 0043 | this package (OTS-34, the plan's Rank 5) | new file content, the profiler is this package's own | per-part stream-clock attribution (input, attn, readout, moe, head) per pass, behind `TF_FLASHNEXT_PROFILE`, default off; it unlocks symmetric D-vs-P decode and prompt attribution for the next GPU window | `cuda_round_prof_test.zig` (host), this package's gate |
| 0044 | this package (0041's gate finding) | the test's `valid` cases | 0041 added two `.cuda` rules without a `valid` case, so `test-environment-host` failed on the rule that had none (`environment_test.zig:231`); four cases added, the engine untouched | this package's gate |
| 0045 | this package (regenerated from the merged bytes) | yes: three pin rows | 0042 and 0043 edit `cuda_batch.zig`, `cuda_batch_state.zig` and `cuda_prompt.zig`, so `pincheck.py` read `files 170 failing 3`; after `work/DevComp/repin.py` (mode `raw`), `files 170 failing 0` and `test-gradient-serving` passes | `zig/tests/fixtures/gradient-serving.tsv`, this package's gate |
| 0046 | this package (the direct int4 draft head and the loader's packers) | new file content, the lever is this package's own | not measured on a box yet: the draft head's rows are the checkpoint's own GPTQ codes gathered by id list (`TF_FLASHNEXT_DRAFT_HEAD=int4`, default `affine4`, `bf16` exact), padded to whole n8 tiles over a staging buffer so the 79,591 draft rows keep their logical stride, and drafted on `fn_int4.cu`'s dense kernels; the INT4 experts pack on a worker pool a staged chunk at a time with the same bytes; the host gates are green (`~/work/Ots38/out/gate44.log`) and the device A/B is the next window, against the action plan's `+1.5-3.0%` decode at 4-8 streams and `150 s -> ~85 s` boot | `README.md` ("0046"), `work/Ots38/gate44.sh`, `work/Ots38/out/gate44.log` |
| 0047 | this package (regenerated from the merged bytes) | yes: five pin rows | 0046 edits five pinned serving files (`cuda_batch.zig`, `cuda_projection.zig`, `cuda_mtp.zig`, `cuda_mtp_load.zig`, `cuda_mtp_draft.zig`), so the pin check named them until all five rows were regenerated from the merged bytes; `pincheck.py` then reads `files 170 failing 0` | `README.md` (Gates), `work/Ots38/out/gate44.log` |
| 0048 | this package (OTS-39, the shared-expert stitch and early fork) | new file content, the lever is this package's own | the shared expert's `[gate; up]` stitched into one `2W×2560` weight at load (unconditional, output-neutral): 48 `qmmf<3>` launches and half the `s.mixed` reads a round fewer, double the N-tiles; the same K slices and per-element sums as the two weights (`splitK(2W,2560) == splitK(W,2560)` host test) and the device `flashnext-shared` arm holds the act rows and y slot byte-equal at the MXFP8 stage shapes (a layout proof, not the FP8G receipt — the fused N ≥ 2048's further eligibility is OTS-35's qmmf work, not credited here); `TF_FLASHNEXT_SHARED_EARLY_ROWS` (default 0, follows 0041's promotion rule) forks the shared expert onto its side stream in moeBlock's native prefix BEFORE the router in decode windows of at most N rows on one GPU, proven by the host call-order test (0 and 6 orderings launch-for-launch) | the rework run's gates (host, no GPU): `zig fmt --check`, `pincheck files 170 failing 0`, `test-gradient-serving`, `test-environment-host`, `test-cuda-host 440/440 steps`, `test-kernel-contract`, `test-flashnext-shared-gu-host` (incl. the call-order test), `compile-config-server`/`compile-cuda-tests -Dtarget=aarch64-linux-gnu`, lean `0 new`; `git diff --check origin/main...HEAD` clean; the device receipt (fatbin rebuild, kernel-contract-limits for the pending `fn_shared_swiglu_gu` record, golden 6/6, the A/B) is box work | `zig/tests/cuda/flashnext_shared_tests.zig` (the stitched arm), `zig/src/families/flashnext/cuda_split_lane_test.zig` (the call-order test), `zig/src/families/flashnext/cuda_mixed_experts.zig` (the splitK test), `zig/src/core/contract/flashnext_shared_pending.zig` (the pending record), `docs/receipts/SharedGuFork/README.md`, OTS-39 |
| 0049 | this package (OTS-32's follow-on: the stream gate Adam asked for after OTS-42's qualification) | new engine lines and one registry row, the lever is this package's own | `TF_FLASHNEXT_INT4_PROMPT_MAX_STREAMS` (default 6, `0` = no limit) refuses the int4 prompt forms above that many admitted streams (every lane the batch holds, filling or decoding), so 0021's lever is bounded to the regime OTS-42 measured clean (cold TTFT 8k +4.72%/32k +4.28%, prefill +4.9%/+4.6%) while C=8 prose decode read −1.9% ungated. The gate is on the batch's admitted streams (`Hooks.admitted_streams` → `Pass.admitted_streams`), counted once in `cuda_lanes`' prompt step and carried into every branch including the drafted `prefillChunk` (the production path), never the MoE pass's `slots` constant (6 = top-5 + shared, a disguised global off switch); a zero is refused rather than read as unlimited. It does not claim the C=8 regression: the prompt kernels run only in prefill, so the cause stays open and the C=7-8 re-measure decides the value. Unmeasured on a box (OTS-42 ran ungated), so the live launcher does not set it | this package's gate (host, no GPU): `test-flashnext-int4-prompt-host` 31/31, five mutants killed (`expected .decode, found .prompt`; the six/seven arm; the `0` arm; the chunk hooks dropping the count, `expected 7, found 0`; the pass builder ignoring a round's lanes), the graph-key gate tests in `cuda_round_graph.zig`/`cuda_window_graph_test.zig`, `check-register-evidence.py` 0 problems, full `zig build test` green, `compile-config-server -Dtarget=aarch64-linux-gnu` rc 0, `zig fmt --check`, `git diff --check` clean, 0049 applying on a fresh `1ece6e6d` + the 48 patches with all 15 files byte-identical to the tested tree (the six `gradient-serving.tsv` serving-pin rows 0049 moved regenerate in the patch, and round 2 fixed `Engine.forward` to state 1 lane to its non-prompt single-sequence callers); the device re-measure is OTS-42's next window | `zig/src/families/flashnext/cuda_int4.zig` (the gate and its test), `docs/environment.md`, `dev.env`/`register.env`, OTS-32, OTS-42 |

## The tolerance port's outcome

Ported in full: all three commits, every hunk, no piece stopped. The branch is `int4-tolerance` in the fork clone
`work/upmain`, head `3afd83b5558e57bc341eb069c4bf1af041662d48`, cut on the PR's live head
`d1d763ca0c13413f96aad99f9570f9c5ea983ba3`; the three shas are in the table above (0030-0032). Nothing was pushed and
nothing was posted.

The one thing the branch could not supply itself is its carrier: those commits edit a suite this composition did not
carry (`contract_int4.zig`, `int4_ref.zig`, the controls image and the verb's wiring), because our INT4 route is
production's lifted `fn_int4.cu` and `cuda/int4.zig` is not part of it. So 0029 imports PR #4183's contract slice at
the branch's parent `d1d763ca`, and the three commits apply on top as their own patches. The kernel the suite tests is
the one here: the same groups-of-128 mangled symbols, with the composition's extra groups-of-64 instantiations and one
local load the only differences in `fn_int4.cu` (`CHANGES.md` section 4).

The three commits' text was not edited. The context offsets (`zig/build/kernel_contract.zig` hunk at 206, `main.zig`
at 337, `main_usage.zig` at 141) are this base's line numbers; the hunks' content is the branch's.

## The two collisions, resolved

1. **`zig/build/cuda.zig`**: the draft-head package's step and the INT4 step share one block. One block, both
   registrations, at lines 277-280 (`part-rows`, `int4`, `draft-head`, `living`). 0027's hunk context is re-cut for
   it; its inserted line is byte-identical to the source.
2. **`zig/tests/fixtures/gradient-serving.tsv`**: both pin patches re-pin `cuda_mtp.zig` from different trees. The
   merged rows were regenerated once from the merged bytes with `work/DevComposition/repin.py` (every row is mode
   `raw`: sha256 of the file's bytes, the pin test's own rule), never hand-edited. 0028 carries the `cuda_mtp.zig`
   row (`304a8cfc...`, line 145), 0033 the `root.zig` row (`167d76c5...`, line 109); the INT4 package's 17 rows at
   0022 stand unchanged. The lean pass's five regenerated rows are `CHANGES.md` section 8's; 0028, 0022 and 0033
   quote them as context and follow the new values.

## Source branches and packages, and deletion

| source | what it supplied here | safe to delete once this package is accepted? |
|---|---|---|
| `patches/main-1ece6e6db-r5` | 0001-0020 | yes: copies, with the comment condensing and 0020's five regenerated pin rows `CHANGES.md` section 8 lists; its RECORD/README are also summarised in this file |
| `patches/main-1ece6e6db-r5-int4` | 0021-0022 | yes: copies, with 0021's one quoted comment line and 0022's two quoted pin rows (section 8) |
| `patches/main-1ece6e6db-r5-kvtier` | 0023-0024 | yes: byte-identical copies |
| `patches/main-1ece6e6db-r5-kvtier-pool` | 0025-0026 | yes: byte-identical copies |
| `patches/main-1ece6e6db-r5-int4-kvtier` | nothing unique (its six are 0021-0026 here) | yes: composed wholly into this package |
| `patches/main-1ece6e6db-r5-drafthead-bf16` | 0027-0028 | yes: text carried with the two edits above; its `receipt/device.tgz` is the evidence and stays with the package |
| branch `int4-tolerance` (`work/upmain`) | 0030-0032 | yes: every hunk is carried; the three shas above are the record |
| PR #4183 head `d1d763ca` (`BadAd84/TensorFold` `cuda-int4-kernel-m`, also `refs/int4tolerance/prhead`) | 0029 (the contract suite) | not ours to delete; the suite text is carried in 0029 |

No branch or package was deleted by this work.

## Checks

Four gate runs are recorded here: the 43-patch run that is this package's current verdict
(`~/work/Ots38/out/gate45.log`, script `~/work/Ots38/gate45.sh`, worktree `~/work/Ots38/gate`), the lean pass's
(`~/work/LeanDebt/out/gate40.log`, script `~/work/LeanDebt/gate.sh`, worktree `~/work/LeanDebt/mixhead`), the 40-patch
run that preceded it (`~/work/DevCompDebug/run40.log`, script `~/work/DevCompDebug/run40.sh`, worktree
`~/work/DevCompDebug/t40`), and the 34-patch run whose findings forced 0034-0040 (`~/work/DevComp/gate2.log`, script
`~/work/DevComp/gate2.sh`, worktree `~/work/DevComp/gated`). All ran on Paperclip (x86-64, 16 threads, Zig 0.17.0,
nvcc 13.3.73) under `flock ~/work/host.lock`, each on a pristine checkout at the base. Every line is the run's own.

### The 43-patch run: 0042-0043's verdict

| step | rc | line |
|---|---|---|
| the worktree's HEAD and cleanliness | 0 | `tree HEAD 1ece6e6dbbc073582d50738ce8e73e3c3261a73b clean=yes` |
| `apply.sh --check .` | 0 | `apply.sh: 43 patches apply on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` |
| `apply.sh .` | 0 | `apply.sh: 43 patches applied on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b`; 161 entries in `git status --porcelain` |
| `git diff --check` | 0 | no output |
| `zig fmt --check build.zig zig` | 0 | no output |
| `tools/zig/cuda_common_check.py` | 0 | `cuda common: 55 local copies, 0 violations` |
| `tools/zig/cuda_fragment_check.py` | 0 | `cuda fragments: 2 fragments, 16 includes, 0 misses` |
| `pincheck.py` | 0 | `files 170 failing 0` |
| `lean_new.py` base against head | 1 (findings) | `lean: 192 problems, 168 on the base, 24 new`; the 24 are the composition's own and 0042 adds none |
| `test-environment-host` | 0 | the step the 41-patch tree failed on 0041's two `cuda` rows; green with 0042's two entries |
| `test-gradient-serving` | 0 | the pin test; it read `serving source changed: zig/src/families/flashnext/cuda_mtp_draft.zig` until 0043 carried the regenerated row |
| the padding pair (`padCols` returning the raw list) | 1 | `57/60` with the three production-shaped cases failing on `error.BadSlice`; the patch's own steps read `60/60` |
| the other host suites (the lean pass's list) | 0 | every `GATE ... rc=0` line in the log |
| `compile-config-server -Dtarget=aarch64-linux-gnu` | 0 | no output |
| `compile-cuda-tests`, native and `-Dtarget=aarch64-linux-gnu` | 0 | no output |
| `scripts/check-patch-reverts.py` | 0 | `43 patches, 152 findings, 152 allowed, 0 open, 0 stale` |
| `scripts/check-patch-packages.sh` | 0 | `CLEAN (18 package dirs checked, 1 grandfathered)` |

### The lean pass's gate: this package's current verdict

The package with the comment condensing and the five regenerated pin rows (`CHANGES.md` section 8), on a pristine
worktree at `1ece6e6d`, each lean side with its own copy of the tree and of `tools/zig/lean_check.py`:

| step | rc | line |
|---|---|---|
| the worktree's HEAD and cleanliness | 0 | `tree HEAD 1ece6e6dbbc073582d50738ce8e73e3c3261a73b clean=yes` |
| `apply.sh --check .` | 0 | `apply.sh: 41 patches apply on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` (re-run 2026-11-26; the 40-patch reading predates 0041) |
| `apply.sh .` | 0 | `apply.sh: 40 patches applied on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b` |
| `git diff --check` | 0 | no output |
| the applied tree's manifest | 0 | `9e3c2276cbf297d71e3d5b072f801ae18b2309f8b213e9754b8cac3aa1c359e4` (`find` + `LC_ALL=C sort -z` + `sha256sum` over the tree); 160 entries in `git status --porcelain`, the same set the 40-patch run read |
| `zig fmt --check build.zig zig` | 0 | no output |
| `tools/zig/cuda_common_check.py` | 0 | `cuda common: 55 local copies, 0 violations` |
| `tools/zig/cuda_fragment_check.py` | 0 | `cuda fragments: 2 fragments, 16 includes, 0 misses` |
| `pincheck.py` | 0 | `files 170 failing 0` |
| lean, pristine base (its own copy of the checker) | 1 (its own findings) | `6993 files, 168 problems` |
| lean, composition (its own copy of the checker) | 1 (its own findings) | `7026 files, 187 problems` |
| `lean_new.py`, pristine base against head | 1 | `lean: 187 problems, 168 on the base, 19 new`; the 19 are the thirteen over-600 files and the six raw getenv sites `CHANGES.md` section 8 lists, with no comment finding left |
| `test-environment-host` | 0 | |
| `test-gradient-serving` | 0 | |
| `test-qwen-serving-host` | 0 | |
| `test-flashnext-int4-host` | 0 | |
| `test-int4-host` | 0 | |
| `test-flashnext-draft-head-host` | 0 | |
| `test-cuda-cache-budget-host` | 0 | |
| `test-prompt-cache-host` | 0 | |
| `test-cache-store-host` | 0 | |
| `test-learn-recovery` | 0 | |
| `test-cuda-kept-host test-disk-identity-host test-cuda-disk-open-host` | 0 | |
| `test-kernel-contract` | 0 | `GATE test_kernel_contract rc=0 wall=313s` |
| `test-cuda-host` | 0 | `GATE test_cuda_host rc=0 wall=808s`, no `error:` line in the run's log |
| `compile-config-server -Dtarget=aarch64-linux-gnu` | 0 | `GATE config_aarch64 rc=0 wall=237s` |
| `compile-cuda-tests` | 0 | `GATE cuda_tests_native rc=0 wall=234s` |
| `compile-cuda-tests -Dtarget=aarch64-linux-gnu` | 0 | `GATE cuda_tests_aarch64 rc=0 wall=297s` |

One text difference separates the package the gate applied from this one, and it has no effect on the tree: 0040's
text was regenerated during the pass and its body is unchanged (`CHANGES.md` section 8). The shipped package was
applied to its own pristine worktree (`~/work/LeanDebt/mixhead15`): `apply.sh: 40 patches apply on
1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` and `apply.sh: 40 patches applied on ...`, then
`diff -r --exclude=.git` against the gate's tree read nothing, and `pincheck.py` read `files 170 failing 0`. The rows
above therefore ran on the bytes this package produces.

### The OTS-34 gate: this package's current verdict

Run 2026-11-26 on this host (forge; x86-64, Zig 0.17.0, no nvcc) under `flock ~/work/host.lock`, on a pristine worktree
at `1ece6e6d` with `apply.sh` applied (45 patches), compared file for file against the series worktree the patches
were cut from. Every line is the run's own.

| step | rc | line |
|---|---|---|
| the worktree's HEAD and cleanliness | 0 | `tree HEAD 1ece6e6dbbc073582d50738ce8e73e3c3261a73b clean=yes` |
| `apply.sh --check .` | 0 | `apply.sh: 45 patches apply on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` |
| `apply.sh .` | 0 | `apply.sh: 45 patches applied on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b` |
| the applied tree against the series worktree | 0 | `diff -r --exclude=.git` reads nothing |
| `git diff --check` | 0 | no output |
| `zig fmt --check build.zig zig` | 0 | no output |
| `pincheck.py` | 0 | `files 170 failing 0` (before 0045: `files 170 failing 3`) |
| `test-environment-host` | 0 | `29/29 tests passed` (before 0044: `28 pass, 1 fail (29 total)`) |
| `test-gradient-serving` | 0 | `1/1 tests passed` |
| `test-cuda-host` | 0 | `Build Summary: 440/440 steps succeeded; 7809/7853 tests passed (44 skipped)` |
| `compile-config-server -Dtarget=aarch64-linux-gnu` | 0 | `Build Summary: 8/8 steps succeeded` |
| `compile-cuda-tests` | 0 | `Build Summary: 10/10 steps succeeded` |
| `compile-cuda-tests -Dtarget=aarch64-linux-gnu` | 0 | `Build Summary: 10/10 steps succeeded` |
| `scripts/check-patch-reverts.py` | 0 | `45 patches, 209 findings, 209 allowed, 0 open, 0 stale` |
| `scripts/check-patch-packages.sh` | 0 | `CLEAN (18 package dirs checked, 1 grandfathered)` |
| env coverage against the served tree | 0 | `coverage: 101 settings in scope, set 101, missing 0, absent 2, annotations 101, worklist markers 0, passage-lost off` |

The nvcc legs (`compile-cuda-tests -Dnvcc=...`) were not run here: this host has no nvcc, and the OTS-34 patches change
no `.cu` file, so those legs are the composition's own. `check-register-evidence.py` reads 142 `MISSING-PATH` rows
citing `work/DevTree/...`: the cited worktrees are not in this checkout and the debt predates this work (the register
is untouched).

### The 40-patch run before the lean pass

This run's manifest is the pre-pass tree: the same 40 patches before the comment condensing and the pin regeneration
(`dd655181...`); the lean pass's manifest above is `9e3c2276...`. Its `test-cuda-host` row is the run that proved the
composed suite green.

| step | rc | line |
|---|---|---|
| the worktree's HEAD and cleanliness | 0 | `tree HEAD 1ece6e6dbbc073582d50738ce8e73e3c3261a73b clean=yes` |
| `apply.sh --check .` | 0 | `apply.sh: 41 patches apply on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` (re-run 2026-11-26; the 40-patch reading predates 0041) |
| `apply.sh .` | 0 | `apply.sh: 40 patches applied on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b` |
| `git diff --check` | 0 | no output |
| the applied tree's manifest | 0 | `dd655181afd5494ea78711c96f2240a5bf1d787cbcea207c17f971f2c6d31d19` (`find` + `LC_ALL=C sort -z` + `sha256sum` over the tree), equal to the same command on the local 40-patch tree, so the box tree is this package's tree file for file |
| entries the series changes | 0 | 160 in `git status --porcelain` (159 files the 0001-0036 series touches, plus `zig/src/server/cli_config_test.zig`, which no earlier patch edits) |
| `zig fmt --check build.zig zig` | 0 | no output |
| `pincheck.py` | 0 | `files 170 failing 0` |
| `test-gradient-serving` | 0 | `Build Summary: 4/4 steps succeeded; 1/1 tests passed`; `+- run test 1 pass (1 total)` |
| `test-cuda-host` | 0 | `Build Summary: 440/440 steps succeeded; 3862/3894 tests passed (32 skipped)`, 784 s, no `error:` line in the log. The server binary ran `+- run test 1668 pass, 15 skip (1683 total) 2m`; the failing run read `1667 pass, 15 skip, 1 fail (1683 total)`, its one failure being the serve-config case 0039 fixes. The long suite ran `240 pass, 1 skip (241 total) 12m`. The family binary that carries 0037's and 0038's tests is not among the log's fresh runs (every fresh run prints its pass counts, and no fresh step in this log reads 335 total), so its verdict is the cached result of that binary's uncached run in the 39-patch gate, whose aggregate exited 0 (`~/work/DevCompDebug/run39.log`: `STAGE test_cuda_host rc=0 wall=796s`); the split-lane crash and the paged-prompt failure are gone from the summary, which reads 0 failed and 0 crashed |

### The 34-patch gate, and the 36-patch full-suite run it forced

The apply, fmt, pin, lean and compile rows below are the 34-patch gate's (`gate2.log`). Its `test-cuda-host` row is
the follow-up 36-patch full-suite run (`~/work/DevComp/full36b.log`) that named the failures 0037-0039 fix; the
39-patch run that then proved 0034-0036 compile and run is `~/work/DevCompDebug/run39.log`.

| step | rc | line |
|---|---|---|
| the staged archive against `git ls-tree` (`verify_lstree.py`) | 0 | `LSTREE .../pristine entries 12601 blobs 12601 others 0 missing 0 mismatch 0 extra 0 mode_bad 0` |
| `apply.sh --check .` | 0 | `apply.sh: 34 patches apply on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` |
| `apply.sh .` | 0 | `apply.sh: 34 patches applied on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b` |
| `git diff --check` | 0 | no output |
| the applied tree's manifest | 0 | 12,635 files (base 12,601 + 34); `LC_ALL=C` recomputation `31ce29368af1ae9ffef4304bc4c789e60a2ea1602aec3c4a883542aaf3ef4c7b`, equal to the local replay's manifest, so the box tree is the composition's tree file for file |
| `zig fmt --check build.zig zig` | 0 | no output |
| `tools/zig/cuda_common_check.py` | 0 | `cuda common: 55 local copies, 0 violations` |
| `tools/zig/cuda_fragment_check.py` | 0 | `cuda fragments: 2 fragments, 16 includes, 0 misses` |
| `pincheck.py` | 0 | `files 170 failing 0` |
| lean, pristine base (its own checker) | 1 (its own findings) | `6993 files, 168 problems` |
| lean, composition (its own checker) | 1 (its own findings) | `7026 files, 230 problems` |
| `lean_new.py`, pristine base against head | 1 | `lean: 230 problems, 168 on the base, 62 new` |
| lean, series tree (0001-0028) | 1 (its own findings) | `7018 files, 230 problems` |
| `lean_new.py`, series against head | 0 | `lean: 230 problems, 230 on the base, 0 new`; the draft-head and contract layers add no finding |
| `test-environment-host` | 0 | |
| `test-gradient-serving` | 0 | |
| `test-qwen-serving-host` | 0 | |
| `test-flashnext-int4-host` | 0 | |
| `test-int4-host` | 0 | |
| `test-flashnext-draft-head-host` | 0 | |
| `test-cuda-cache-budget-host` | 0 | before 0034: `21 pass, 1 fail (22 total)` at `cuda_cache_capacity_test.zig:82` (`expected 5517312000, found 0`); after: the step passes |
| `test-prompt-cache-host` | 0 | |
| `test-cache-store-host` | 0 | |
| `test-learn-recovery` | 0 | |
| `test-cuda-kept-host test-disk-identity-host test-cuda-disk-open-host` | 0 | |
| `test-kernel-contract` | 0 | |
| `compile-config-server -Dtarget=aarch64-linux-gnu` | 0 | 315 s |
| `compile-cuda-tests` | 0 | 262 s |
| `compile-cuda-tests -Dtarget=aarch64-linux-gnu` | 0 | 294 s |
| `compile-cuda-tests -Dnvcc=<13.3>` | 0 | 969 s |
| `compile-cuda-tests -Dnvcc=<13.3> -Dtarget=aarch64-linux-gnu` | 0 | 945 s |
| `test-cuda-host` | 1 | with 0034-0036 applied: `4179/4215 tests passed (33 skipped, 2 failed, 1 crashed)`. 0034's cache-budget step reads `22/22 tests passed`; 0035's config test and the int4 fixture changes of 0036 compile and run (`test-flashnext-int4-host` `26/26`), but the split-lane panic (`cuda_split_lane_test.zig:289`) and the paged-prompt failure (`cuda_paging_batch_test.zig:176`, still entering `cuda_int4.dense` from a call site the group guard does not cover) persist, and a new `cli_config_test.test.serve --config: expand reads the file, passes other commands through and names what it cannot read` failure appears. The earlier 35-patch run read `7666/7715 (44 skipped, 4 failed, 1 crashed)`; the smaller total is the two failing modules aborting their runs early |

The 62-new row is the CI comparison (pristine base against the composition). The `series against head` row compares
the 28-patch series tree with the 34-patch head, both already carrying the findings, so its 0 new is not that
comparison. The lean pass (`CHANGES.md` section 8) cleared 44 of the 62 comment findings and leaves 19 with their
reasons; the composition then reads `lean: 187 problems, 168 on the base, 19 new` (the section above).

The package's own gates: `scripts/check-patch-packages.sh` reads `check-patch-packages: CLEAN (19 package dirs
checked, 1 grandfathered)`; `scripts/check-patch-reverts.py` reads `40 patches, 125 findings, 125 allowed, 0 open,
0 stale` on this package's final text (re-run after the lean pass); `scripts/check-python.sh` reads
`check-python: CLEAN`. One allow row was removed with the correction
patches: 0036's `cuda_batch.zig` row for `if (w.int4) |m4| {` matched no finding against 0036's final text, and the
checker fails a row that outlives its finding (it read `1 stale` before the removal). `CHANGES.md` section 1 carries
the corrected count and the split by patch range.

The env coverage gate against this tree is **green**: `coverage: 99 settings in scope, set 99, missing 0, absent 2,
annotations 6, worklist markers 0, passage-lost off`, with 0021's four settings now `dev.env` rows and their read
sites in the register (`README.md`, "The serve shape, and the env and launcher that carry it").
`check-dev-env.py` reads `dev-env: 0 setting(s) without a citation`.

What the gate does not prove: no device run of this composition. The contract suite's device receipt is the tolerance
branch's head (`work/Int4Tolerance/RESULT.md`); here the suite is exercised on the host and by the nvcc compile legs.
`test-cuda-host` is green on the host at 40 patches (the section above), and nothing in this record claims a device run
of the composed engine.

