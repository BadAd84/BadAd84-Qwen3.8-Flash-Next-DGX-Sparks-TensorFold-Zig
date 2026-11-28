# Qwen3.8 Flash Next on one DGX Spark - upstream watchlist

Current state of the upstream recipe and engine against what production runs (spark6 `:8888`, the `production`
branch). Live config: `scripts/qwen38/README.md`.

## 2026-11-23: four merged levers, and where our base stands

Upstream `main` at `7bd4b6815` contains all four changes our series still delivers as its own patches. None of the
four is in the r5 base `1ece6e6d` (checked with `git merge-base --is-ancestor` per sha), so until the next re-seat the
patches remain the delivery mechanism and each retires the moment the stack moves onto a main that has them.

| change | upstream commit | our patch | retirement at the next re-seat |
|---|---|---|---|
| the draft head's rows are affine4 unless `TF_FLASHNEXT_DRAFT_HEAD=bf16` | `230837886` (#3477) | 0007 | retire whole |
| the int4 contract's own entry point and its accompanying change | `308d5e1fd` (#3475) | 0017 with its contract 0019 | retire both |
| the Qwen CUDA vision tower's ModelOpt MXFP8 and NVFP4 linears at load | `174cfff34` (#3727) | 0011 | retire |
| the gather-early half of the n-gram row cache | `69e4d0f04` (#4009) | 0004 | retire that half only |

The re-seat re-tests the remaining stack on the new base rather than assuming any gain survives; the retiring
patches are recorded with their absorbing commit in the package `RETIRED.md` when it happens.

## 2026-11-24: two more merged, with their retirement candidates

Upstream merged #4799 (`TF_FLASHNEXT_READOUT_FUSED` defaults on) as `9edf2f89d45b3620c9b65195e802530250a6f09e`
and #4801 (the MTP head's `fc_h` lane is sized for its own `part` rows) as
`cb440a086f42590d4e22190fc1dabe1e0d7f3890`. Both are in `up/main` at `9a38b1f7b` and neither is in the r5 base
`1ece6e6d` (`git merge-base --is-ancestor` per sha: yes and no), so the patches remain the delivery until the
next re-seat.

| change | upstream commit | our candidate patch | note |
|---|---|---|---|
| `TF_FLASHNEXT_READOUT_FUSED` defaults on | `9edf2f89` (#4799) | none | **does not retire 0018** (corrected 2026-11-27, OTS-185): #4799 only flipped #3413's prompt read-out default; 0018's `TF_FLASHNEXT_READOUT_FUSE` (decode read-out reduce and mix in its products) is in no upstream commit |
| the MTP head's `fc_h` lane sized for its own `part` rows | `cb440a08` (#4801) | 0008-shared-direct-head-piece | 0008's own text states the `part` sizing and carries its part-rows test; retire that piece if the merged code is the same |

## 2026-11-26: #4075 and #3523 landed

Both merged after this watchlist's 2026-11-24T18:37Z read, with upstream main read again on 2026-11-26:
#4075 (`flashnext-copy-window-up`) landed as `1b3798b4f` and #3523 (`flashnext-config-widths`) as `6811c379d`.
Neither is in the r5 base `1ece6e6d`, so both fixes still arrive through patches until the re-seat — and two of
our own patches carry the same fixes, so they retire with it:

| change | upstream commit | our candidate patch | note |
|---|---|---|---|
| a lone stream's copy window takes the width the boot check proves | `1b3798b4f` (#4075) | 0001-rows | confirmed: `patches/main-1ece6e6db-r5/README.md:30-31` records 0001 carrying PR #4075's own shape; the name check stands |
| config-driven top-k and shared expert width | `6811c379d` (#3523) | 0035-int4-config-shared-width | by name only: 0035 is the composition's shared-width fix; the name check at the re-seat decides whether its text retires |

With #4799/#4801 above, the re-seat retires seven units in all (0007, 0011, 0017+0019, 0004's gather-early half,
0008's part piece, 0001, 0035; 0018 is not among them); `patches/main-1ece6e6db-r5/RETIRED.md` carries the records.

## 2026-11-27: retirements recorded, and ours-only classifications (OTS-211)

Retirements are recorded in `patches/main-1ece6e6db-r5-dev/RETIRED.md`: patch 0039 (upstream `cli_config_test.zig`
already sets owner-only permissions) and the part-sizing piece of 0008 (#4801, code `1dfcfc6df`, merge `cb440a086`).
Both drop at the next re-seat.

Ours only, no upstream path (from the OTS-193 classification, checked on upstream main `edb66d7e`):

| patch | why it stays ours |
|---|---|
| 0023 kv-tier-fp8 | Upstream has no Flash Next fp8 KV (`cuda_lanes.zig` has no `kv8` option; `cuda_refusal.zig:147` refuses `--kv-cache fp8`), and `CONTRIBUTING.md:130-133` rejects lower-precision caches. Nothing upstream to fix. Revisit only if the format lands upstream. (Senior-confirmed.) |
| 0046 draft-head-int4 | Upstream draft-head modes are `affine4` (default) and `bf16`; our `int4` keeps the checkpoint's GPTQ codes. No device receipt, so not upstream-ready. |

0036-0038 (INT4 test fixtures), checked on upstream main `51fee3ca7` (2026-11-28):

| patch | verdict | why |
|---|---|---|
| 0036 int4-test-fixtures | Ours | Its `cuda_batch.zig` hunk guards our `w.int4` dispatch by group size; upstream's `lane()` (`zig/src/families/flashnext/cuda_batch.zig:127`) has no `int4` or `tail` field on `Q4`, and nothing under `zig/src/families/flashnext/` imports `int4.zig`. Its `cuda_split_lane_test.zig` line (`native.shared_width = wt.moe_w`) is already upstream at the same site, as 0037's is. |
| 0037 int4-split-fixture-width | Superseded | Its one line is upstream: `dfb333e43` (#3523, 2026-11-25) added `native.shared_width = wt.moe_w` to both `Owned = undefined` fixtures of `cuda_split_lane_test.zig` (lines 285 and 338 on `51fee3ca7`), the second being 0037's hunk. Drop at the re-seat; recorded in `RETIRED.md`. |
| 0038 int4-lane-fixture-optionals | Ours | It nulls `proj.int4` and `out.int4`, fields only our 0021 adds. |

#4183 (`b25ea98de`, 2026-11-27) merged the kernel `zig/src/cuda/int4.zig` with its contract tests, but no family
caller: `int4_test.zig` and `cuda/root.zig` are its only importers, and `TF_FLASHNEXT_DRAFT_HEAD` still takes
`bf16` or `affine4` only. It retires 0029-0032 (`patches/main-1ece6e6db-r5/RETIRED.md` carries those rows) and
touches none of 0036-0038's premise.

## 2026-10-25

- Upstream re-tested #34 (`TF_FLASHNEXT_CONFIDENCE=-0.15`) on current main `656879f` / the NVFP4 checkpoint: no
  gain at 1 client, 1-3% slower at 2/4 (plotarmordev, PR comment). Our re-run of their exact protocol (spark6,
  stock main, the DGX OS 4K fallback, ABBA, both checkpoints): on NVFP4 we agree (prose 1c -2%, code 2c -16%);
  on INT4 the setting is a code win, +8% at 1/2/4 clients with every -0.15 boot above every default boot, prose
  +1.5%. The original +10% prose figure (measured on the INT4-era config: PRODUCT_STREAMS 2, no DEPTH cap, our
  patch stack) does not survive main's config either. Replied with the 2x2 and proposed closing #34 or scoping
  the export to `CHECKPOINT=int4` (comment 6396852666). Lesson: CONFIDENCE's optimum is jointly checkpoint- and
  config-dependent.
- Side findings from the re-run: upstream stock main does NOT boot on kindling (64K pages: the engine stalls at
  ~2.8 GiB load; our OTS 64K loader fix is what our images carry) - upstream-artifact testing must use the DGX OS
  4K GRUB fallback; and on a cold kernel cache the vision helper's first-boot work outlasts the engine's
  VisionTimeout, looping failed boots (VISION=0 avoids it).

## 2026-10-08

- Served on spark4 at this date: the MiaAI-Lab recipe `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold` @ `4c0dea8` (TensorFold's Python
  engine v0.6.1, the MLX 4-bit checkpoint `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP`) + seven OTS layers, image
  `tensorfold-qwen38:v061-ots` (`scripts/qwen38/`).
- The recipe moved to TensorFold's Zig engine on 2026-10-08 (release 1.0.0, main @ `364f21a`: TensorFold `db281878`
  + 9 patches, image `zig-db28187-4144696f21e3`; the INT4-AutoRound checkpoint
  `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound`, FP8 KV, the n-gram table in memory). Our seven packages
  (`upstream/qwen-pr-*/`, `upstream/BATCH-2026-10.md`) patch the Python recipe it replaced and no longer apply to
  main; they are PARKED (owner 2026-10-08).
- Checkpoint formats, from the source (2026-10-08): the Python engine (v0.6.1 to the last Python release v0.6.6) reads
  this model as MLX 4-bit, EXL3 or NVIDIA ModelOpt NVFP4, and has no GPTQ / AutoRound code at all; the Zig engine on
  CUDA reads GPTQ 4-bit (symmetric, groups of 128, no act order) or the ModelOpt NVFP4 "MIXED_PRECISION" export, and
  refuses MLX (recipe `patches/0003-config-weights.patch`, `checkGptq` and the `.modelopt` check). The one checkpoint
  both read is `nvidia/Qwen3.8-Flash-Next-NVFP4` (123.6 GiB); MiaAI-Lab's `nvfp4-v066` branch measured it on the
  Python engine v0.6.6: prose / code 35.2 / 52.1 tok/s at one request, prefill 1,479-1,616 tok/s, against 2,180-2,468
  for the MLX checkpoint (its 47.7 GiB FP8 n-gram table pages from disk).
- The Zig release was staged on spark6 for the two-box comparison against spark4 (`scripts/qwen38/zig2_ab.sh`; it was
  also staged, not serving, in spark4's `~/qwen-zig`). Measured 2026-10-08 against that date's `scripts/qwen38/README.md`:
  code decode
  1.14-1.30x production at 1-4 clients, prose 0.82x at one client and 1.13x at four; fresh prefill 1.07-1.08x, which
  spark6's ~8% compute lead accounts for.
- TensorFold's Python engine is frozen at v0.6.6 (`python-0.6` branch); TensorFold's own 1.0.x release builds serve
  only Nemotron 3.5 on a GB10 (`capabilities --json`), so this recipe's Zig build is TensorFold's `zig-flashnext` line
  plus the recipe's patches.
- Automated: Hermes cron `Upstream watch` (every 6 h, ots-infra `scripts/ct106/upstream_watch.py`) messages the
  Telegram status topic when this recipe's main moves or a TensorFold release appears.
