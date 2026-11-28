# SharedGuFork — the stitched [gate; up] shared expert and its early fork (OTS-39, composition patch 0048)

## The lever

Two changes to the Flash Next dev engine, authored as
`patches/main-1ece6e6db-r5-dev/0048-shared-gu-fork.patch`:

1. **The stitch (unconditional, output-neutral).** `mixed.load` loads `shared_expert.gate_proj` and
   `.shared_expert.up_proj` as ONE row-concatenated weight of `2 * width` rows (`projections.loadStitched`, which
   keeps the checkpoint's codes and scales verbatim), so each MoE layer's shared expert is one `qmmf<3>` GEMM
   instead of two: 48 launches and half the `s.mixed` reads a round fewer, double the N-tiles on the 48 SMs. A
   rank's row cut (`--tp`) keeps the two weights. (The fused N ≥ 2048's further eligibility — `TF_FLASHNEXT_FUSED_SPLIT`'s
   fused form and the prompt tiles — is the qmmf Mode.fp8g work under OTS-35, not this patch; do not credit it here.)
   The new `fn_shared_swiglu_gu` (flashnext_hc.cu) reads the fused row
   stride with `fn_shared_swiglu`'s exact bf16 steps in its exact order; the fused weight's K slices are the two
   weights' (`splitK(2W, 2560) == splitK(W, 2560)` at both served widths — host test in
   `zig/src/families/flashnext/cuda_mixed_experts.zig`), so every act row and y-slot byte is unchanged. The device
   arm added to `flashnext-shared` (`zig/tests/cuda/flashnext_shared_tests.zig`) holds the stitched weight's
   activation rows and y slot byte-equal to the two weights' at the MXFP8 stage shapes (w = 640) — a proof of the
   stitch's layout, not the FP8G device receipt; the block-FP8 forms are the box's `flashnext-fp8-experts` run.
2. **`TF_FLASHNEXT_SHARED_EARLY_ROWS` (default 0: never).** One GPU on rank 0, a decode window of at most this many
   rows forks its shared expert onto the side stream BEFORE the router (moeBlock's native prefix: the y-clear and
   the fork run before `routerMany`), so gate|up overlaps the router, top-k and plan. `cuda_batch_side.earlyRows`
   refuses a value past a decode window's 16 rows, or above 0 with `TF_FLASHNEXT_SHARED_SIDE=0`, by name at boot.
   The routed path is untouched; the forked side is threaded through `moeRunPromptAware` into `moe_native.run`,
   which skips its own fork and waits the join as before. The host call-order test
   (`cuda_split_lane_test.zig`, "moeBlockKeep: the early fork's side stream launches before the router at 6 and
   after it at 0") drives moeBlockKeep with a recording Tri and driver and asserts both orderings launch-for-launch.
   Arm-not-null proof: the boot log line `shared expert: forked before the router in decode windows of at most N rows` and the side stream's launches in a kernel trace.

## State

- Composition patch 0048 on `1ece6e6d + 0001-0047`, the repaired 0046/0047 (OTS-127) under it. The patch was cut
  as `0042` on a base without 0046/0047 and renumbered and re-seated when it joined `main`; OTS-128 took it off
  with the broken 0046, and this is the re-seat onto the repaired base: the same 19-file delta, applied in order,
  with the resulting tree differing from the pre-revert composition in the OTS-127 repair alone.
- dev.env: `TF_FLASHNEXT_SHARED_EARLY_ROWS=0` (explicit default; the value is a hard stop at a re-seat, not a note).
- register.env: `debt` — default off, carried by 0048, unmeasured until the A/B window. The launcher does not carry
  the row; the engine's own default applies, and the A/B sets it via the env (`PROMOTION-RULES.md`).
- The new kernel's gate-5 record is the composition's pending pattern
  (`zig/src/core/contract/flashnext_shared_pending.zig`, joined in `registry_joins.zig`'s `cuda_pending`): visible
  to device limits. Its compiled usage is filled (OTS-57): `cuobjdump -res-usage` of `flashnext_hc` built with nvcc 13.3
  and the `flashnext_hc` fatbin flags for sm_80/86/89/120/121 gives 22/23/23/20/20 regs, 0 static, 0 bound (the same
  build gives `fn_shared_swiglu` 17/18/18/18/18, equal to its measured record); sm_121's 20 is the spark6 receipt. The
  box-side `tf-cuda-test kernel-contract-limits` rerun on the exact head is still the device receipt.

## Host gates run for 0048 (forge, x86-64, Zig 0.17.0, no GPU/nvcc)

Cold tree, no `.zig-cache`: `zig fmt --check build.zig zig` clean; `test-gradient-serving` green;
`test-environment-host` green; `test-kernel-contract` green; `test-flashnext-shared-gu-host` **32/32** (the
stitch's K-slice equality, the early fork's cap and gates, and the call-order test);
`test-cuda-host` **442/442 steps succeeded, 7858/7903 tests passed, 45 skipped, 0 failed**, the OTS-127
chunked==serial packing tests among them; `compile-config-server` and `compile-cuda-tests` clean native and
`-Dtarget=aarch64-linux-gnu`; env coverage `102 settings in scope, set 102, missing 0`; `check-dev-env` 0
uncited rows; `check-register-evidence` 0 problems; `check-launcher-contract` and `check-launcher-sync
--check-local` clean; `check-patch-packages` CLEAN; `check-patch-reverts` `48 patches, 241 findings, 241
allowed, 0 open, 0 stale`; `check-python` CLEAN; lean pair against the 47-patch tree `205 vs 205, 0 new`. The
composition applies in order on a pristine `1ece6e6d` checkout (48 patches, `apply.sh --check` and `apply.sh`)
and the applied tree equals the re-seat's worked tree file for file.

## What is still owed (box work)

The fatbin rebuild with the new kernel; the kernel-contract-limits receipt that moves
`fn_shared_swiglu_gu` beside the measured records; golden 6/6 (`~/work/qf_harness.py golden`) for the stitch;
`flashnext-shared` and `slot-ld` device runs; and the control-first interleaved A/B — decode at 1, 2, 4, 6 and 8
streams with `TF_FLASHNEXT_SHARED_EARLY_ROWS` 0 against 6 (the production arm's value), TTFT at cold 1k/8k/32k,
fresh boot per arm per level, sparkDash stopped and `:8888` firewalled per the house rules. These are OTS-57's
GPU window; no merge happens before that receipt on the reviewed head (Verify Before Merge).
