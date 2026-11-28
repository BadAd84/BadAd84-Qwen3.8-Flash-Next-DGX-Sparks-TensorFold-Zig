# Patch 0026 `kv-tier-full-ask`: the upstream cut (OTS-207)

`0001-kv-tier-full-ask.patch` is one commit on `ashhart/TensorFold` main `edb66d7e6d86c5f9de3792d21e72681d8609fda7` (`git am`). It is not posted anywhere. Upstream commit author and signature are set at the Approval Packet step, not here.

Scope: a family that declares no `snap_slots` gets its whole prompt-cache ask as copied rows. One lever. For a family that declares slots, `split()` keeps its existing split only when at least one slot fits and the named count is positive (`snaps > 0`). When zero slots fit, or zero is named, `split()` now returns the whole cache as copied rows, so that case changes for slot-declaring families too. Sha256 of the patch: `c9c5834d60b5d9f444fb281e624cba28ff07463cf90a546962cae48218cb13cc`.

## Package
- `0001-kv-tier-full-ask.patch`: the patch.
- `SHA256SUMS`: `sha256sum` lines for the patch.
- `apply.sh [--check] TREE`: applies the patch to TREE at `edb66d7e6d86c5f9de3792d21e72681d8609fda7`. `--check` proves it applies and writes nothing to TREE (scratch index). Verifies `SHA256SUMS` first.

## What the patch changes
- `zig/src/core/kv_pool.zig`: `split()` returns the whole cache as copied rows when no slot fits or none is declared (it returned `copied = 0`). `Budget.snaps` doc comment.
- `zig/src/native/cuda_kv_pool.zig`: `budgetOf` uses zero slots when `F` has no `snap_slots`.
- Tests: `zig/src/core/kv_pool_test.zig` (new test: a zero-slot split and plan), `zig/src/native/cuda_cache_capacity_test.zig` (new test: families with and without `snap_slots`, and a named count).

## Hand-ported on the tip (not a clean apply)
- The `cuda_kv_pool.zig` hunk did not apply at `edb66d7e6d86`. The line now reads `budget.windowRows(F)`. The change is the `.snaps` field only; the port is `.snaps = if (comptime @hasDecl(F, "snap_slots")) slots orelse named(o) else 0`.
- The `cuda_cache_capacity_test.zig` hunk did not apply (file tail moved). The test is appended at end of file.
- The `kv_pool.zig` and `kv_pool_test.zig` hunks apply as written.

## One assertion changed from the 1ece6e6db patch
In the named-count check (`named8`), the patch expected `copied = 6 GiB - 8 slots`. On this tip `kv_pool.plan` with `slots_only` keeps the rest of the ask as pages (`Plan.kept`) and reports `copied = 0`. The test now asserts `copied == 0` and `kept == 6 GiB - 8 * 115_642_368`. Its `snaps == 8` assertion is unchanged.

## Gates (forge, Zig 0.17.0, sha256 `1cbe9df9…d088d4e2026` checked)
forge is the gate host here: `paperclip.ots-int.net` does not resolve from this agent, and the EM accepted forge for this cut.
- `zig fmt --check` on the four changed files: pass.
- `zig build test-kv-pool`: 127/127 pass, exit 0.
- `zig build test-cuda-host` on the fix, final run: 524/524 steps, 7289/7329 tests pass (40 skipped), exit 0.
- Flake, disclosed: one earlier run of the same fix tree failed `slide_metrics_off_test` ("Slide metrics: off matches…"). That test compares an event stream, and the failing line was a `writing` heartbeat where `initializing` was expected. The run was at load average ~172 on forge. The same tree then passed the full suite on rerun. It does not touch the changed code.
- `zig build compile-config-server -Dtarget=aarch64-linux-gnu`: 10/10 steps, exit 0 (at `-j1`). Two earlier attempts at `-j2`/`-j6` were SIGKILLed by the OOM killer while another agent's aarch64 `build-exe` held about 7 GB. The killed attempts are not receipts.

## Mutation proof (fix hunks reverted, tests kept)
Reverted `zig/src/core/kv_pool.zig` and `zig/src/native/cuda_kv_pool.zig` to the parent commit, leaving the test files:
- `test-kv-pool`: 126/127, fails `kv_pool_test: a cache whose family declares no slots reserves none: the whole ask is copies and the pages are unchanged` (`expected 6442450944, found 0`).
- `test-cuda-host`: 521/524 steps, 7287/7329 tests; fails `cuda_cache_capacity_test: CUDA cache default: a family without snapshot slots budgets its whole ask…` and the kv_pool test above.
- Restored the fix: `test-kv-pool` 127/127 and `test-cuda-host` 524/524 steps pass.

## Not done
- GB10 receipt on spark6 (exactness, arm-not-null, A/B). The EM batches this leg. Nothing has been run on a GPU.
- Upstream: no GitHub push, no upstream PR, no Approval Packet.
- The `ashhart/TensorFold` open-PR search found nothing covering this fix (nearest unrelated: #4420, prompt-cache cancel).
- Overlap check at `edb66d7e6d86`: the bug is still present upstream.
