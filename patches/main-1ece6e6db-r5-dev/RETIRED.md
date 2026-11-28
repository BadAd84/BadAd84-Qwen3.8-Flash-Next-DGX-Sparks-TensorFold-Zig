# RETIRED - `main-1ece6e6db-r5-dev`

Retirements in this composition's 47 patches. Each is absorbed by an upstream commit; the patch stays in the stack
until the next re-seat onto a base that contains that commit, where it is dropped and not re-added. Upstream
evidence was read on 2026-11-27 (OTS-193, reviewed by Senior Engineer (Kimi) against `edb66d7e`).

| patch | what is retired | upstream commit | PR | instruction |
|---|---|---|---|---|
| `0039-cli-config-fixture-mode` | the whole patch: upstream `cli_config_test.zig` already writes `serve.toml` and `big.toml` with `.permissions = owner_only` (lines 265, 317) | upstream main `d5263b9a` (checked by OTS-193) | - | Drop at the re-seat. `key.toml` (line 287) has no permissions upstream; re-check only if the umask failure shows up there. |
| `0008-shared-direct-head-piece`, the `part`-sizing piece only | the MTP head's `fc_h` lane sized for its own `part` rows, with its part-rows test (`cuda_scratch_sizes.zig:21-29`, sweeps at `cuda_scratch_sizes_test.zig:100-143`) | code `1dfcfc6df81ed8bc22cfa53b7662cb74826e41f1`; PR merge `cb440a086f42590d4e22190fc1dabe1e0d7f3890` (2026-11-24T15:15Z) | #4801 | Drop that piece at the re-seat. **0008 is NOT retired whole:** the shared-direct write-back and `TF_FLASHNEXT_HEAD_PIECE` have no upstream commit and stay. Do not re-add the piece. The same piece is also listed in `patches/main-1ece6e6db-r5/RETIRED.md`. |
| `0037-int4-split-fixture-width` | the whole patch, one line: `native.shared_width = wt.moe_w;` in `cuda_split_lane_test.zig`'s second `Owned = undefined` fixture (the strided-ineligible arm). The same line in the first fixture is 0036's and is upstream by the same commit. | `dfb333e43` "Flash Next: config-driven top-k and shared expert width" (#3523, 2026-11-25T02:51Z); read on upstream main `51fee3ca7` at lines 285 and 338 | #3523 | Drop at the re-seat. Evidence read 2026-11-28 (OTS-211 Senior review). |

Do not re-add any of these once it is dropped.
