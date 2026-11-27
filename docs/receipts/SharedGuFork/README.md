# SharedGuFork — the stitched [gate; up] shared expert and its early fork (OTS-39, composition patch 0042)

## The lever

Two changes to the Flash Next dev engine, authored as
`patches/main-1ece6e6db-r5-dev/0042-shared-gu-fork.patch`:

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

- dev.env: `TF_FLASHNEXT_SHARED_EARLY_ROWS=0` (explicit default; the value is a hard stop at a re-seat, not a note).
- register.env: `debt` — default off, carried by 0042, unmeasured until the A/B window. The launcher gains the row
  only with its measured win (`PROMOTION-RULES.md`); the A/B sets it via the env, not the launcher.
- The new kernel's gate-5 record is the composition's pending pattern
  (`zig/src/core/contract/flashnext_shared_pending.zig`, joined in `registry_joins.zig`'s `cuda_pending`): visible
  to device limits, compiled usage pending a box receipt via `tf-cuda-test kernel-contract-limits`.

## Host gates run for 0042 (forge, x86-64, Zig 0.17.0, no GPU/nvcc)

`zig fmt --check` clean; `pincheck files 170 failing 0`; `test-gradient-serving` green; `test-environment-host`
29/29; `test-cuda-host` 440/440 steps succeeded, 0 failed; `test-kernel-contract` green;
`test-flashnext-shared-gu-host` 30/30 (incl. the call-order test); `compile-config-server -Dtarget=aarch64-linux-gnu` and
`compile-cuda-tests -Dtarget=aarch64-linux-gnu` (and native) clean; `check-patch-packages` CLEAN;
`check-patch-reverts 42 patches, 135 findings, 135 allowed, 0 open, 0 stale`; `check-python` CLEAN; lean pair
`192 problems, 192 on the base, 0 new` (`cuda_batch_state.zig` is back under the 600-line cap: `SeqState` moved whole
to `zig/src/families/flashnext/cuda_batch_seq_state.zig` and is re-exported, so no reader changes). The composition
applies in order on a pristine `1ece6e6d` checkout and reproduces the worked tree file for file.

## What is still owed (box work)

The fatbin rebuild with the new kernel; the kernel-contract-limits receipt that moves
`fn_shared_swiglu_gu` beside the measured records; golden 6/6 (`~/work/qf_harness.py golden`) for the stitch;
`flashnext-shared` and `slot-ld` device runs; and the control-first interleaved A/B — decode at 1, 2, 4, 6 and 8
streams with `TF_FLASHNEXT_SHARED_EARLY_ROWS` 0 against 6 (the production arm's value), TTFT at cold 1k/8k/32k,
fresh boot per arm per level, sparkDash stopped and `:8888` firewalled per the house rules.
