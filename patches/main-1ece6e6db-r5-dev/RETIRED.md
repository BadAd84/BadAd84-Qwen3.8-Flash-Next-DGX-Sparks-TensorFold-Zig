# RETIRED - `main-1ece6e6db-r5-dev`

Retirements in this composition's 47 patches. Each is absorbed by an upstream commit; the patch stays in the stack
until the next re-seat onto a base that contains that commit, where it is dropped and not re-added. Upstream
evidence was read on 2026-11-27 (OTS-193, reviewed by Senior Engineer (Kimi) against `edb66d7e`).

| patch | what is retired | upstream commit | PR | instruction |
|---|---|---|---|---|
| `0039-cli-config-fixture-mode` | the whole patch: upstream `cli_config_test.zig` already writes `serve.toml` and `big.toml` with `.permissions = owner_only` (lines 265, 317) | upstream main `d5263b9a` (checked by OTS-193) | - | Drop at the re-seat. `key.toml` (line 287) has no permissions upstream; re-check only if the umask failure shows up there. |
| `0008-shared-direct-head-piece`, the `part`-sizing piece only | the MTP head's `fc_h` lane sized for its own `part` rows, with its part-rows test (`cuda_scratch_sizes.zig:21-29`, sweeps at `cuda_scratch_sizes_test.zig:100-143`) | code `1dfcfc6df81ed8bc22cfa53b7662cb74826e41f1`; PR merge `cb440a086f42590d4e22190fc1dabe1e0d7f3890` (2026-11-24T15:15Z) | #4801 | Drop that piece at the re-seat. **0008 is NOT retired whole:** the shared-direct write-back and `TF_FLASHNEXT_HEAD_PIECE` have no upstream commit and stay. Do not re-add the piece. The same piece is also listed in `patches/main-1ece6e6db-r5/RETIRED.md`. |
| `0037-int4-split-fixture-width` | the whole patch, one line: `native.shared_width = wt.moe_w;` in `cuda_split_lane_test.zig`'s second `Owned = undefined` fixture (the strided-ineligible arm). The same line in the first fixture is 0036's and is upstream by the same commit. | `dfb333e43` "Flash Next: config-driven top-k and shared expert width" (#3523, 2026-11-25T02:51Z); read on upstream main `51fee3ca7` at lines 285 and 338 | #3523 | Drop at the re-seat. Evidence read 2026-11-28 (OTS-211 Senior review). |

| `0042-single-slice` (the r3 text on main, with its `0045`/`0047`/`0048` pin hunks) | the whole lever: the native lane's reduced slice read as `x + 0.0f` in a register (`tiles.reduced`) instead of a memset zero slice, the zero-slice module's removal, the captured-writeback guard, the training span reading `p.out_slices`, and the host and device tests | upstream merge `2f0fadfd81783a317c09e3977426cfb76b92bffa` (2026-12-07), our commits kept verbatim by the maintainer's rebase; final PR head `3ca354d87b8dfc4f330d0748f616c5fc6d3b2d44` | ashhart/TensorFold#5704 | Drop at the re-seat onto a base that contains `2f0fadfd8`, and re-pin `gradient-serving.tsv` on that base. The speed claim stays "none" (neutral; -939 memsets / -4.68 GiB per cold 1k/8k/32k prompt on `023cbfd28`). |
| `0043-round-prof` | the per-part round profiler | the same merge `2f0fadfd8`, with the maintainer's own follow-ups (closing-event wait, dropped-segment reporting, event cleanup) | ashhart/TensorFold#5704 | Drop at the re-seat. **Name change:** upstream's switch is `TF_FLASHNEXT_ROUND_PROFILE`; ours reads `TF_FLASHNEXT_PROFILE`, so any env row or launcher option that turned round profiling on must move to the new name (an env-row change under `PROMOTION-RULES.md`). |

Not retired by this merge: **`0005-prompt-sync-mx128`**. The dummy zero-slice `cuMemsetD8Async` was upstream's own code in `cuda_tiles.zig`, never 0005's; 0005 only edits the adjacent prompt-path matmul selection line. Nothing of 0005 is absorbed by #5704.

Do not re-add any of these once it is dropped.
