# main-57554ff216-r5-dev - dev composition re-seated on upstream 57554ff216 (CHECKPOINT, OTS-1907)

- **Repository:** `ashhart/TensorFold`
- **Base:** `57554ff216c188e5b190cfdfc74ef567b3713209` (pinned 2026-12-19 01:11Z); old base `5db64b793e9f31a7f2e9b28a057bda76ea2aee82` (6,977 upstream commits between)
- **Edited locally:** yes. Re-seated with `scripts/qwen38/zig/target/reseat.py` and the hand resolvers in `scripts/qwen38/zig/target/resolvers-57554ff216/` (each edit asserted; `lib.py` helpers).
- **State:** PARTIAL (OTS-1907 checkpoint 2). 20 of 48 patches seated; the tree compiles (`zig build compile-config-server -Dtarget=aarch64-linux-gnu`, run on adams-wsl via `adams-run`, rc 0). No other gate run yet. Not a servable package.

## Seated (20)
0003, 0004, 0005, 0006, 0007, 0008, 0010, 0012, 0013, 0015, 0023, 0025, 0026, 0034, 0038, 0042, 0051, 0056, 0062, 0063.
0004's draft read-ahead is threaded through upstream's new `lanes_draft.single`/`keepSlice`; 0010 adds `Kind.text`; env rows and the `environment_valid_cases.zig` tail line are merged by the `env_rules`/`env_valid` resolvers.

## Left for S2 (mechanical re-seat failed; not forced in)
| patch | conflict / reason |
|---|---|
| 0002 copy-resync | `core/lane_stream.zig` proposer init, `core/lanes/windows.zig`: new `indexed_suffix`/`vote_below`/`prior_reply` init (`532eb0e70`, `a5bf1f900`, `b8fdfc345`) |
| 0009 readout-q12 | `cuda_batch_hc.zig`: upstream small-tile fused HC path (`40e8d3070`, `f56c55666`, `8daa2cf14`) |
| 0016, 0018 | need 0009 |
| 0021 int4-autoround | rejects in `cuda_batch_kernels/state`, `cuda_prompt`, `environment*`: context carries 0009/0016/0018 |
| 0027, 0036, 0041, 0044, 0046 | 0027 `zig/build/cuda.zig`; 0036 `cuda_batch.zig`; 0041 needs `qmmf.cu` context of 0018/0021 line; 0044 needs 0041's env cases; 0046 needs 0021 |
| 0048 shared-gu-fork | `cuda.zig`, `cuda_batch_state`, `cuda_mixed_experts`, `cuda_moe_native`, env tests (HC/MoE restructure) |
| 0050, 0052, 0057, 0060, 0064 | qmmf records/kernels: `pending_133.zig`, `qmmf.cu`, `qmmf_body.cuh`, `cuda_batch_kernels.zig` |
| 0053 evict-counter | `core/prompt_cache.zig` |
| 0054, 0055 | 0054 `engine_status.zig`; 0055 uses 0053's `noteVictimPick` (compile error without it) |
| 0058 draft-stop-lines | `cuda_lanes*.zig`, `cuda_mtp_ops.zig`, env tests: same area as 0004 |
| 0059 warm-turns-off-switch | `native/cuda_host_store.zig`, `environment_test.zig` |
| pins 0020, 0022, 0028, 0040, 0045, 0047, 0061 | `gradient-serving.tsv` hashes: recompute last |

Absorption: nothing retired. No patch has had its behaviour shown on the new base without it.
