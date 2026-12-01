# main-b25ea98de-r5-dev - the r5-dev composition re-seated on upstream b25ea98de

This is the dev engine: the one directory a device build applies (`build_patches.sh`, `reseat.py`'s default series). The source series stays at `patches/main-1ece6e6db-r5-dev` as the input of the next re-seat.

Repository: ashhart/TensorFold. Base: `b25ea98de72b708746501b2082a0c77d6932c1eb` (main after #4183; contains `71bc049d2f8989ab73956e5e1a0183909e89fc32`, #5265, which deleted `shared_stop`, `sharedRule()` and `busy()` from `cuda_lanes_draft.zig`; none of the three appears in this package).
Source series: `origin/main`'s `patches/main-1ece6e6db-r5-dev` (47 patches incl. the repaired 0046/0047, base `1ece6e6dbbc073582d50738ce8e73e3c3261a73b`), with 0048 IN at `origin/main`'s bytes (`14eb3cf92`, OTS-57/OTS-39, landed 11:38Z while this re-cut ran; the EM rule for 0046/0047 applies: the spark6 control is `main` as served, so the only difference between the arms is the base) and 0049 out (its own stacked package with its own receipt). Re-seated by `scripts/qwen38/zig/target/reseat-5265/` (`run.sh`; tree-level three-way merges; the numbered directories hold the hand resolutions, `post_NNNN.py` the fixes that are not conflict resolutions). Result tree `ade28a9801004fe76fa83719427f4c3fd47218c5`; `apply.sh` on a pristine base reproduces it (37 patches). The text of every patch that conflicted was edited; none is upstream's verbatim.

## Not carried (do not re-add)
| old patch | why | source |
|---|---|---|
| 0011 vision | upstream decodes ModelOpt MXFP8 and NVFP4 vision tower linears at load | `174cfff34` |
| 0017 fused-split | `TF_FLASHNEXT_FUSED_SPLIT`, `fused_split.zig`, lane field `fuse_split_n` are on the base | base |
| 0019 fused-split-contract | the contract rows and `keep_fuse` are on the base | base |
| 0029 int4-contract-suite | int4 kernel module, tests, contract entries, `int4_ref.zig` | #4183 |
| 0030 int4-contract-verb | | `59c8eead1a` |
| 0031 int4-gateup-allowance | | `09abf041bd`, `535f3f8ff8` |
| 0032 int4-controls-allowances | allowances doc comes from upstream's copy | `ed39d049d7` |
| 0037 int4-split-fixture-width | the one line is upstream's | `dfb333e43` (#3523), RETIRED.md of the source series |
| 0039 cli-config-fixture-mode | upstream `cli_config_test.zig` writes `serve.toml`/`big.toml` with `owner_only` | `d5263b9a` (OTS-193), RETIRED.md |
| 0008, the `part`-sizing piece only | the MTP head's `fc_h` lane sized for its own `part` rows, with its test | `1dfcfc6df`, PR merge `cb440a086` (#4801), RETIRED.md; the guards in `cuda_mtp_pieces.zig` are dropped. The new-file `cuda_part_rows_test.zig` that 0042 creates stays and is IMPORTED by the test block of `cuda_batch.zig`: it is the only test of the `head_piece_max` sizing, and a mutant (`head_piece_max` 1536 -> 1024) fails it (`/srv/ssd/scratch/OTS-106/mutant-headpiece/`). 0008's shared-direct write-back and `TF_FLASHNEXT_HEAD_PIECE` stay |
| 0049 | not in this package: `main` removed it until it re-lands through its own gate (OTS-128); 0048 re-landed on `main` (`14eb3cf92`) and is IN here | its own stacked package (OTS-32), after this one is approved |

Empty after the re-seat, so not in the package: **0033** (a serving-pin patch: at its seat the recomputed rows equal the previous seat's, nothing left to carry) and **0035** (its one change, the taught-folder test's off-width probe, is undone by the seat's post hook: upstream pairs the default routing with a 640-wide shared expert and top-5 with 1280 in `cuda_widths.zig`, so the probe stays `moe_w + 64`; the hook is `post_0035.py`), plus 0037 (upstream's, see the table above). The serving-pin patches carried are 0020, 0022, 0028, 0040, 0045, 0047 and 0048's rows: their rows are RECOMPUTED for the files this series changed (`pins.py`, a post hook of each seat): upstream passes `test-gradient-serving` on the base (0 stale rows) and this tree passes it too. Pins at intermediate seats are those of that seat; only the final tree is gated.

## Partly absorbed
- 0004: upstream `80261151d` already has `TF_FLASHNEXT_GATHER_EARLY` and `cuda_ple_gather_lanes.zig`; upstream's file wins, ours adds `GATHER_LOG` and `GATHER_LOCK_SCALES`.
- 0007: upstream already defaults the draft head to affine4.
- 0001: `TF_FLASHNEXT_WINDOW_CHECK` is upstream's row (default 0; `dev.env` sets 1); our duplicate row is dropped.
- 0021: the kernel half (`fn_int4.cu`, its registration rows) is upstream's; our family caller (`cuda_int4.zig`, `cuda_int4_load.zig`) and four settings (`INT4_TILE`, `INT4_PROMPT_GATE_UP`, `INT4_PROMPT_DOWN`, `HEAD_ROW_TILES`) stay.
- 0046: `TF_FLASHNEXT_DRAFT_HEAD` gains `int4` beside upstream's `bf16`/`affine4`; the repaired 0046 (OTS-127: `chunkLen` fix, host packer tests) is in, 0047's pins with it.

## Decisions and their evidence
- **`TF_FLASHNEXT_HEAD_PIECE` bound.** `head_piece_max = 1536` in `cuda_scratch_sizes.zig`, introduced by 0008. Source: the served value (`dev.env`: "the recipe supplies 1536", receipt `docs/receipts/ProseDraft/out.fetched/out/B0a/env.txt`), and half of the engine's 3,072-row prompt chunk. The 8,607-token resume it fixes is `work/SeriesFix/RESULT.md`. A value above it is refused at read (`cuda_knobs.zig`, `error.InvalidEnvironment`, naming the bound), not clamped.
- **int4 group-of-64 kernels are not carried.** Upstream's `fn_int4.cu` has `static_assert(GS == 128)`; compiling our caller's 35 requested symbols against it (nvcc 13.3, `sm_121`) found 14 missing, all groups of 64. The loader gives every matrix groups of 128 (`gs_down` and the head's `gs` are `checkpoint_group`), so those kernels were never selected; the caller no longer loads them and a group of 64 is refused by name at every entry: the slice readers (`cuda_int4.zig` `checkSlice`, `cuda_int4_gather.zig` `check`) return `error.UnsupportedGroup`, `cuda_batch.zig`'s int4 head branch returns `error.UnsupportedGroup` instead of falling through to the non-int4 matmul, and a host test pins the refusal. This option was taken without an EM answer (the question went unanswered); Senior accepted it. The 21 symbols the caller loads are all present (`cuobjdump -symbols`). Loss: int4 at `--tp` above 1 (not served). If it is needed, the kernel's group-of-64 generalization comes back as a patch to `fn_int4.cu`.
- **0042 removes upstream's zero-slice module** (`cuda_zero_slice.zig`, `part_zero`, `zero_slices`). Upstream's module lets a one-rank native out projection add one cap-stride zero slice instead of clearing `sk-1` slices. 0042 makes the lane itself write one reduced slice (`tiles.Result`), so nothing is left to clear: no caller references the module or its fields on this tree, upstream's invariance test goes with the module (no orphan), and 0042's `cuda_single_slice_test.zig` pins the one slice against the slice-plus-zero bits, with the one known exception a negative zero. `clearsY` moves to `cuda_moe_native.zig` unchanged.
- **`wt.slots` / widths** are upstream's runtime shape selection (`cuda_widths.zig`: the default, and top-5 with a 1280-wide shared expert); the port's fixed top-5 build constants are not carried.

## Debt, stated plainly
- Every compile and test fix sits in the patch whose seat broke it (post hooks 0001 0003 0004 0008 0015 0018 0021 0035 0036 0042 0046 0048 and the pin seats); each prefix builds (table below). 0048 is resolved BY RULE on the 0047 prefix tree (`resolve_0048.py`), with no whole-file copies: a copy built before a later hook silently reverted 0036's group-of-128 refusal, 0046's pad branch and 0046's `int4` env test (found by Senior, 2nd re-review).
- **Revert audit** (`scripts/qwen38/zig/target/reseat-5265/revert_audit.py OUT SERIES`, allow-list `revert_audit.allow` with a reason per line): for every patch N, a line N removes that an earlier member added must also be removed by N's own source patch. It prints nothing for this package; run on the previous package it prints the three reverts. Standing check for every re-seat.
- **`scripts/check-patch-reverts.py`** (the repo's standing gate, AGENTS.md): `check-patch-reverts: 37 patches, 213 findings, 213 allowed, 0 open, 0 stale`. `REVERTS.allow` is written from scratch for this base by `scripts/qwen38/zig/target/reseat-5265/make_reverts_allow.py` (213 lines, none copied from another package); each line's reason names the hunk of this series that explains it (0042's zero-slice removal 80, 0015's page-table argument 54, 0046's chunked loader and draft head 23, and the rest by hunk). No finding was a real revert, so no patch changed.
- **Pad lane test**: `cuda_int4_pad_lane_test.zig` (0046) drives `Pass.lane` with a padded int4 `Mat` (kernel into the staging at the padded width, `copyCols` to the logical width) and the refusal of groups other than 128; a mutant that removes the `m4.pad` branch fails it (`/srv/ssd/scratch/OTS-106/mutant-padlane/`).
- `head_piece_max` is a sizing choice of ours, not an upstream constant; a re-cut that sizes `part` separately would remove it.
- `gradient-serving.tsv`: see above; the pin-only patches 0028 and 0045 and 0047 change no compiled source, so their prefixes build as their predecessor does (not rebuilt separately).
- Packages stacked after r5-dev: the old per-lever packages (`main-1ece6e6db-r5-drafthead-bf16`, `-r5-int4`, `-r5-int4-kvtier`, `-r5-kvtier`, `-r5-kvtier-pool`, `main-964174ea05-int4`, `1.2.7-int4`) target the old `r5` numbering on the old base; `git apply --check` fails for all of them on this tree, and their content is members 0021-0028 of this composition. Nothing to re-cut unless one of them is still served as its own package; owner: Engineering Manager.
- Not GPU-qualified: exactness and PROMOTE on spark6 follow Senior's approval and precede the merge.

## Prefix table (each patch applied on the previous one on `b25ea98de`; logs in `/srv/ssd/scratch/OTS-106/sweep3|4|5|6|9|10|11/` and `gates-final9/`)
Rows marked "before OTS-259" were built on trees that lack only OTS-259's comment/row/guard text (cut before it landed on `main`); the rows that carry OTS-259's code or text (0002, 0003, 0004, 0008, 0012, 0046) were rebuilt, and the final tree is fully gated.

| patch | check-native-cuda-host | compile-cuda-tests | from |
|---|---|---|---|
| 0001-rows.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0002-copy-resync.patch | rc 0 | rc 0 | sweep10 (carries OTS-259 text) |
| 0003-kv8.patch | rc 0 | rc 0 | sweep10 (carries OTS-259 text) |
| 0004-ngram-row-cache.patch | rc 0 | rc 0 | sweep11 (carries OTS-259 text) |
| 0005-prompt-sync-mx128.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0006-prompt-gemm2.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0007-draft-head-4bit.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0008-shared-direct-head-piece.patch | rc 0 | rc 0 | sweep11 (carries OTS-259 text) |
| 0009-readout-q12.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0010-round-cost.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0012-gather-direct.patch | rc 0 | rc 0 | sweep11 (carries OTS-259 text) |
| 0013-check-log.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0014-mtp-mxfp8.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0015-kv8-pages.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0016-readout-q12-ahead.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0018-readout-fuse.patch | rc 0 | rc 0 | sweep3 (before OTS-259) |
| 0020-serving-pins.patch | rc 0 | rc 0 | sweep4 (before OTS-259) |
| 0021-int4-autoround.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0022-int4-serving-pins.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0023-kv-tier-fp8.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0024-kv-tier-dedup.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0025-kv-tier-pool.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0026-kv-tier-full-ask.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0027-draft-head-format.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0028-draft-head-format-pins.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0034-cache-slots-asked.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0036-int4-test-fixtures.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0038-int4-lane-fixture-optionals.patch | rc 0 | rc 0 | sweep5 (before OTS-259) |
| 0040-serving-pins.patch | as 0038-int4-lane-fixture-optionals.patch | as 0038-int4-lane-fixture-optionals.patch | pin-only: no compiled source changes |
| 0041-prompt-ks-tile.patch | rc 0 | rc 0 | sweep6 (before OTS-259) |
| 0042-single-slice.patch | rc 0 | rc 0 | sweep6 (before OTS-259) |
| 0043-round-prof.patch | rc 0 | rc 0 | sweep6 (before OTS-259) |
| 0044-env-prompt-ks-cases.patch | rc 0 | rc 0 | sweep6 (before OTS-259) |
| 0045-serving-pins.patch | rc 0 | rc 0 | sweep6 (before OTS-259) |
| 0046-draft-head-int4.patch | rc 0 | rc 0 | sweep11 (carries OTS-259 text) |
| 0047-draft-head-int4-pins.patch | rc 0 | rc 0 | sweep9 (before OTS-259) |
| 0048-shared-gu-fork.patch | rc 0 | rc 0 | gates-final9 (the final tree) |

## Whole-tree gates (exact tree `5e10b25574f7e12300d0aef5fba5c17e33d8fd7d`, `/srv/ssd/scratch/OTS-106/gates-final9/gates.log`)
`zig build test-cuda-host` rc 0; `compile-cuda-tests` rc 0; `check-native-cuda-host` rc 0; `test-gradient-serving` rc 0 (0 stale pin rows, as on the base); `zig fmt --check` on every touched file rc 0.
Mutants (each fails exactly the test named, proven on the previous tree; both tests are unchanged since): `head_piece_max` 1536 -> 1024 fails `cuda_part_rows_test`; removing the `m4.pad` branch of `Pass.lane` fails `cuda_int4_pad_lane_test`.
Standing checks (`scripts/qwen38/zig/target/reseat-5265/`): `revert_audit.py` prints nothing for this package (allow-list rules match the removed line); `carry_audit.py` adds no line to its baseline (OTS-259's lines are carried); `freshness.sh` prints FRESH (the source series the package was cut from equals `origin/main`'s 48 patches byte for byte).
int4 kernel check: nvcc 13.3 `-arch=sm_121` on upstream's `fn_int4.cu`; 21 of 21 symbols the caller loads are present.
env coverage: 87 findings against the pristine base table, including every setting this series adds; 41 against this tree, none of them this series'.

## OTS-459 refresh: 0042 r3 (OTS-176) carried
0042, 0045, 0047 and 0048 are re-seated from `origin/main`'s source series at `43f15836f` (0042 r3: the one-slice readers apply `__fadd_rn(acc, 0.0f)`, so the negative-zero difference recorded above is gone; 0045/0047/0048 carry the new `flashnext_batch.cu` / `flashnext_hc.cu` pin rows). `reseat-5265/run.sh` re-run on `b25ea98de`; `apply.sh` reproduces tree `ae27306d7137dab7497f7add353e96924cfd1779` (37 patches). `REVERTS.allow` regenerated: `37 patches, 201 findings, 201 allowed, 0 open, 0 stale`. `revert_audit.py` prints nothing; `carry_audit.py` output identical to the previous package's.
Whole-tree gates on that tree (`/srv/ssd/scratch/OTS-459/g/`): `test-cuda-host` rc 0 (524/524 steps, 2466/2484 tests passed, 18 skipped), `compile-cuda-tests` rc 0, `check-native-cuda-host` rc 0, `test-gradient-serving` rc 0, `zig fmt --check` rc 0.
Mutant (0042 r3 bit-identity): in `cuda_single_slice_test.zig`'s Rig sum, `if (count == 0) acc += zero;` -> `if (count == 1 << 30) acc += zero;` fails two tests: `single slice: a native lane at sk > 1 writes one slice, clears nothing, and its +0 read gives the old zero slice's bits` and `single slice: x + 0.0f over -0, +0, NaN payloads, infinities, denormals and normals is the old slice-plus-zero, bit for bit` (both in `cuda_single_slice_test.zig`, the 0042 patch). Qualified on spark6 as W9 leg 5 (`fd8bd7e1e8c5`, tree `ae27306d`, PASS) and merged to `main` at `fd8bd7e1e8c5`.

## Retired: `TF_FLASHNEXT_SHARED_DRAFTS` (OTS-105 Stage 2)

Absorbed by upstream `71bc049d2f8989ab73956e5e1a0183909e89fc32` (ashhart/TensorFold #5265, merged 2026-11-27): `shared_stop`, `sharedRule()`, `busy()` and the `TF_FLASHNEXT_SHARED_DRAFTS` switch are deleted from `zig/src/families/flashnext/cuda_lanes_draft.zig` and `environment.zig`. This package is on `b25ea98de`, which contains `71bc049d`, so the setting has no reader in this tree and no patch here may re-add it. Do not re-add `export TF_FLASHNEXT_SHARED_DRAFTS=0` to `dev.env` or `register.env`.

Removed from the current docs and env files in the same change: `scripts/qwen38/zig/target/env/dev.env` (export and evidence block), `register.env` (verdict line), `docs/KNOB-COVERAGE.md` (row and the `SHARED_DRAFTS=1` clause), `scripts/qwen38/README.md` (table row and the prose-gap table). Host gates on the removed tree: `check-dev-env.py` 0 uncited settings; `check-launcher-contract.py` 0 problems; `check-env-coverage-selftest.sh` `SELFTEST-OK 4`; `check-knob-cites.py` 0 cites off their setting's row (106 line cites checked against `docs/KNOB-COVERAGE.md`) and `check-knob-cites-selftest.sh` `SELFTEST-OK 5`. The row removal in `docs/KNOB-COVERAGE.md` shifted later rows, so every line cite past it in `dev.env` and `register.env` moved to its setting's real row. `check-env-coverage.py --strict-carried` no longer reports `UNREAD`/`STALE TF_FLASHNEXT_SHARED_DRAFTS` and adds no finding (the setting's two findings are removed, nothing added); its exit status is still non-zero from findings that predate this change and are not this series'.

GPU spot check (greedy decode at 1 and 4 streams on the image with the line removed, token-identical to the previous dev image, 4-stream prose and code tok/s at or above the ProseDraft S0 baseline 229.0 / 300.1): pending, needs an MD-scheduled Spark window.

Historical receipts under `docs/receipts/` and the frozen per-base package READMEs (`patches/*/README.md` for bases before `b25ea98de`) still describe the setting for the bases they were measured on; they are evidence of record and are not edited.

## OTS-460: the int4 dispatch as one pure helper (PR #14, OTS-37) re-seated onto this package
PR #14 (`agent/engineer-glm/cee01d0b818c`, last head `c8c112836559af76a20f54cffa474380a1c2dc10` on the old `1ece6e6db` package) is ported onto `origin/main` at `fd8bd7e1e8` (after OTS-459). Only 0021 and the pins that follow its bytes change; the other 33 patches are byte for byte `main`'s.

- **0021** gains `cuda_moe_native.dispatch(pairs, pgu_ready, pgu_fits, pdn_on, pdn_fits, want)` with `Step` and `Dispatch`: the route at the plan tile, the gate/up's form, a prompt down's re-plan route (only after a decode gate/up) and the down's form. `run` executes exactly those steps in order. The order test ("the int4 dispatch's steps are the launch order: ...") pins it; `test-flashnext-int4-prompt-host` carries it (filter added in `zig/build/cuda.zig`). `cuda_launch.zig`'s test block now references `moe_native`, so the file's tests are collected (before, `cuda_moe_native.zig` contributed no tests anywhere).
- **Already absorbed by this base, so dropped:** the one-piece 0021 regeneration (OTS-106 cut it in one piece: one `diff` section per file), and the decision helpers `wantedTile`, `tileForWanted`, `planTile`, `downReplan`, `promptDownOn`, `downForm`, `downPromptFits`, `gateUpForm` with their two tests, which are in this package's 0021 already. Group-of-64 refusal (`error.UnsupportedGroup`) is untouched.
- **Pins:** `cuda_launch.zig` changes by one line, so its serving-identity row moves `8af07fb2...` -> `03bae63e7c6c92667275ab3135cff08efb3e915b15ad9dac24d11c944bbc3325` in 0022, 0041 and 0045 (the three patches that carry it); `SHA256SUMS` regenerated. The file's bytes are the same from 0021 on, so that is the only value.
- Applied tree on pristine `b25ea98de`: `2ca8a02243c849500ffc1f802223e037ad38a1a6` (37 patches). Gate results are on the Multica issue OTS-460.
Whole-tree gates on the applied tree `2ca8a02243c849500ffc1f802223e037ad38a1a6` (`/srv/ssd`-less workdir logs, OTS-460 issue comment carries the output): `test-flashnext-int4-prompt-host` rc 0 (33/33); `test-gradient-serving` rc 0; `test-cuda-host` rc 0 (524/524 steps, 10089/10136 tests, 47 skipped); `compile-cuda-tests` rc 0; `check-native-cuda-host` rc 0; `-Dfixed-cpu test test-golden` rc 0 (925/925 steps, 14431/14540 tests, 109 skipped); `compile-config-server -Dtarget=aarch64-linux-gnu` rc 0 (10/10); `zig fmt --check` and `git diff --check` clean. Not GPU-qualified: the spark6 golden 6/6 smoke is OTS-79.
Mutants of the order test (each fails exactly `the int4 dispatch's steps are the launch order: the route, the gate/up, a re-plan route, the down`, 32/33 pass): dropping `if (int4.downReplan(tile)) d.push(.{ .route = int4.prompt_down_tile })` from `dispatch`; moving `d.push(.{ .route = tile })` after the gate/up push.
Qualified on spark6 as OTS-79 round 2 (PASS, 2026-12-01, receipt on OTS-79 and OTS-460) at `3fdf9e4b9df5ad3c3a169a143f3cf2ecaafdedd1`, applied tree `2ca8a022`, control `main`'s tree `ae27306d`: golden 6/6 `tgt` == `ctl` unpadded (round 1) and at `--pad 3k` (2048+ routed pairs, the prompt forms); the planted semantic control `mut2` (decode `down` never pushed) fails all six prompts. Round 1's gate/up-swap control was blind (both forms agree numerically) and is not a valid control for this path. Merged to `main` by Senior Engineer (Claude).

## OTS-537: 0050-vision-image-tokens (ours, cut on `b25ea98de`)
Upstream's shared Qwen-VL media plan (`zig/src/vision/qwen_cuda_media.zig`, unchanged by the 37 patches before it) refused a request image-token budget above 4,096 (`checkLimits`, `error.BadImageLimits`), which Flash Next calls at load (`families/flashnext/cuda_lanes_load.zig:12`). `dev.env` and production both pass `TENSORFOLD_IMAGE_TOKENS=16384`, so the dev engine with vision on refused to boot at that value (OTS-476 window 1). 0050 raises the request-wide cap to `max_image_tokens = 16384`. One image is still one tower call of at most 4,096 tokens: `qwen_cuda.max_patches = 16384` patches bounds every `Run` in `Plan.init` and the tower's scratch, and is unchanged. Each admitted stream's image rows grow from 20 to 80 MiB at 16,384 (`cuda_lanes_load.zig` `visionStreamBytes`: tokens x 2,560 x 2 bytes), about 0.5 GiB more over 8 streams, inside the boot plan.
- Test: `a request may hold 16,384 image tokens over its images, each image still one tower call's 4,096` (four 64x64-token images fill 16,384 rows; a 128x130-patch image is still `BadImageGrid`), and the existing limits test now refuses 16,385. Neither `qwen_cuda.zig`'s test block nor the media tests were reached by any host step, so 0050 adds `test-qwen-vision-media-host` (in `zig/build/qwen_vision_weights_host.zig`, wired into `test-cuda-host`).
- Failing first on the 37-patch tree `ae27306d` with only the tests and step applied: `test-qwen-vision-media-host` rc 1, `2 pass, 1 fail`, the failure being the new test. With 0050 whole: rc 0, `3 pass`.
- Tree: `apply.sh` reproduces `3aa7b23ea0ef65c61fcb1f6b6f29f6ebfd4970c8` (38 patches) on a pristine `b25ea98de`.
- The source series `patches/main-1ece6e6db-r5-dev` does not carry 0050: the file differs on that base, and the next re-seat takes 0050 from this package.
- Whole-tree gates on `3aa7b23e` (forge, `/srv/ssd/scratch/OTS-537/`): `test-cuda-host` + `check-native-cuda-host` rc 0 (532/532 steps); `compile-cuda-tests` + `test-gradient-serving` rc 0; `zig fmt --check` on the three touched files rc 0; `scripts/check-patch-packages.sh` CLEAN; `scripts/check-patch-reverts.py`: `38 patches, 201 findings, 201 allowed, 0 open, 0 stale`. Prefixes: 0050 is the last patch, so the only new prefix is the whole tree.
- Not GPU-qualified here: the spark6 vision, parity and resume receipt is OTS-537 step 2.
- Re-seated after OTS-460 (OTS-551 review: both records appended at the same line of this file). 0050's bytes, `SHA256SUMS` row and patch order are unchanged; only the 37-patch base moved to `main`'s `2ca8a02243c849500ffc1f802223e037ad38a1a6` (OTS-460's 0021 dispatch helper plus its pins in 0022/0041/0045). 0050 touches none of those files. `apply.sh` on a pristine `b25ea98de` now gives `5970801917f15cc6e97fad8134fa007b139cbb1e` (38 patches). Failing first again on `2ca8a022` with only the tests and step applied: `test-qwen-vision-media-host` rc 1, `2 pass, 1 fail` (the new test); with 0050 whole, rc 0 and `3 pass`. `check-patch-reverts.py`: `38 patches, 201 findings, 201 allowed, 0 open, 0 stale`; `check-patch-packages.sh` CLEAN; `zig fmt --check` on the three touched files and `git diff --check` are clean. Whole-tree `forge-build zig build -Dfixed-cpu test-cuda-host check-native-cuda-host` on `59708019` (`/srv/ssd/scratch/OTS-551/`): rc 0. The spark6 receipt above was taken on `3aa7b23e`. Exact-tree qualification of `59708019` is pending.

## OTS-553: the gather row-cache knobs on a non-NVFP4 table now say so at boot (0051)
The served INT4-AutoRound checkpoint loads an FP8 n-gram table. The row cache opens only for NVFP4 (`0004`, `if (g.format == .nvfp4 and knobs.gatherRead() ...) g.openCache`; `cuda_ple_cache.row()` returns false off `.nvfp4`), so `TF_FLASHNEXT_GATHER_READ=pread`, `_GATHER_THREADS` and `_GATHER_CACHE_MIB` in `dev.env` were silent no-ops on FP8 (the FP8 table reads through `TF_FLASHNEXT_PLE_IO`). Option (a) of OTS-553, chosen because the engine family still carries the NVFP4 path (`.nvfp4` branches in `cuda_ple.zig`, `cuda_ple_nvfp4_test.zig`), so the three rows stay meaningful for an NVFP4 checkpoint and `dev.env` is not edited.
- **0051** adds `cuda_ple_cache.plainReaderNote(nvfp4, read_on)` and one `std.debug.print` in `Ngram.init` after the cache attempt: when `GATHER_READ=pread` and the table is not NVFP4 it prints `warning: flashnext: n-gram rows stay on the plain reader: the row cache needs an NVFP4 table, so TF_FLASHNEXT_GATHER_READ, _GATHER_THREADS and _GATHER_CACHE_MIB have no effect on this table`. Log only, no behavior change; the only runtime path touched is that print. Test: `the plain-reader boot line prints exactly when the gather read is asked for on a table that is not NVFP4` (`cuda_ple_cache_test.zig`, reached through `cuda_ple.zig`'s test block). `cuda_ple.zig` serving-identity row in `gradient-serving.tsv` moves `762426b5...` -> `c1f21996fb4995ade050060873083bc255df77ab1d9b7367c87b1d1a6091c9ac`.
- Branch `agent/engineer-claude-sonnet-contact/6028924108a0` at `257378695b58325e8ebb5fc42ebc109a656f54f4` carried this as `0050` on `main` `8f0f833d`, applied tree `89ebdd70afd894a647bbeed6a3d21890a7baa257` (38 patches). OTS-537's `0050-vision-image-tokens` reached `main` first, so it was re-seated as `0051`, byte for byte (same `SHA256SUMS` hash). The two patches touch disjoint files. `apply.sh` on a pristine `b25ea98de` now gives `ec4c9dc338be507521478991dc7f199bbc7d2033` (39 patches).
- Whole-tree gates on `ec4c9dc3` (forge, `/srv/ssd/scratch/OTS-553-review/`): `compile-cuda-tests` + `test-gradient-serving` rc 0; `-Dfixed-cpu test-cuda-host check-native-cuda-host` rc 0 (532/532 steps, 10127/10174 tests, 47 skipped); `zig fmt --check` on the three touched files and `git diff --check` clean; `check-patch-packages.sh` CLEAN; `check-patch-reverts.py`: `39 patches, 201 findings, 201 allowed, 0 open, 0 stale`.
- Mutant: `plainReaderNote`'s `nvfp4 or !read_on` changed to `nvfp4 and !read_on` makes `test-cuda-host` fail exactly the new test (1606/1611, 1 failed), so the step reaches it.
- spark6 (OTS-555, 2026-12-01 15:40-15:53Z) on `89ebdd70`, image `tensorfold-qwen38:ots555-dev` `sha256:8fa6c0b7...`: INT4-AutoRound with its FP8 n-gram table, served `dev.env`. The line printed once per boot (`grep -c` = 1), golden 6/6 identical to `main`'s reference and to the OTS-551 control, restore clean. The receipt is from the 38-patch tree. Exact-tree qualification of `ec4c9dc3` is pending.

## OTS-575: 0046 carries OTS-552's D2 (`packers_max` 8 -> 16) and OTS-471's `cpuCount` warning
The live dev engine's `0046` still had `packers_max = 8` and the silent `catch 1`. This takes the code hunk of `cuda_int4_load.zig` verbatim from `main-1ece6e6db-r5-dev`'s `0046` (OTS-471 `335feccd9`, OTS-552 `375c5b1e6`, merged `a70b6abab9`): `packers_max` 16 with the W13 receipt cited at the constant (OTS-539: int4 load 168.6 s at 1, 116.2 s at 4, 90.5 s at 8, 78.1 s at 16, golden 6/6), `packers()` through `packersFor`, which logs `int4 loader: the core count is unreadable (<error>); packing on one thread` once, and the host test `packers: an unreadable core count packs on one thread, a readable one caps at packers_max`. The hunk headers moved by +18 lines and the file's `index` after-blob is `b45eec11`; no other patch, no kernel and no pin row changes. W15 (OTS-554) qualified the change on spark6: load 76.9 / 77.9 s against 89.1 / 88.0 s, golden 6/6, no RAM cost.
- `0046`'s `SHA256SUMS` row moved; `apply.sh` on a pristine `b25ea98de` gives staged tree `7b472994795b404e287d2a7b4bf90874dcd110a5` (39 patches, zero rejects). Host-only: spark6 was not touched.
