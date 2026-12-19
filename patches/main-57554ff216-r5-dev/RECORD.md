# main-57554ff216-r5-dev - dev composition re-seated on upstream 57554ff216 (CHECKPOINT, OTS-1907)

- **Repository:** `ashhart/TensorFold`
- **Base:** `57554ff216c188e5b190cfdfc74ef567b3713209` (pinned 2026-12-19 01:11Z); old base `5db64b793e9f31a7f2e9b28a057bda76ea2aee82` (6,977 upstream commits between)
- **Edited locally:** yes. Re-seated with `scripts/qwen38/zig/target/reseat.py` and the hand resolvers in `scripts/qwen38/zig/target/resolvers-57554ff216/` (each edit asserted; `lib.py` helpers).
- **State:** PARTIAL. 10 of 48 patches seated; not compiled yet (the forge build queue was full), no gates run. Not a servable package.

## Seated (10)
0003 kv8, 0004 ngram-row-cache (draft read-ahead threaded through upstream's new `lanes_draft.single`/`keepSlice` split), 0005, 0006, 0007, 0008, 0010, 0012, 0013, 0015.
Env-table rows and `environment_valid_cases.zig` tail line are union-merged by the `env_rules`/`env_valid` resolvers.

## Left for S2 (not forced in; real redesign on the new layout)
| patch | conflict | upstream change that moved it |
|---|---|---|
| 0002 copy-resync | `core/lane_stream.zig` proposer init, `core/lanes/windows.zig` | new `indexed_suffix`/`vote_below`/`prior_reply` SuffixLookup init; `532eb0e70`, `a5bf1f900`, `b8fdfc345` (absorption NOT yet shown, see below) |
| 0009 readout-q12 | `cuda_batch_hc.zig` `hcDown` | small-tile fused HC path (`40e8d3070`, `f56c55666`, `8daa2cf14`) restructured the down/up projection; Q12 variant must be re-plumbed into it |
| 0016, 0018 | need 0009's `qmmf_q12.cuh` / readout state | depend on 0009 |
| 0021 int4-autoround and everything on it (0022 pins, 0027, 0036, 0038, 0041, 0046, 0048 ...) | hunks in `cuda_batch_kernels.zig`, `cuda_batch_state.zig`, `cuda_prompt.zig`, `environment*.zig` whose context carries 0009/0016/0018 | cascade of the above; re-attempt after 0009/0016/0018 are seated |
| pins 0020, 0022, 0028, 0040, 0045, 0047, 0061 | `gradient-serving.tsv` hashes | recompute once at the very end |
| Not yet attempted | 0023, 0025, 0026, 0034, 0042, 0044, 0050-0060, 0062-0064 | first-pass survey (`SURVEY-first-pass.txt`) |

Absorption: nothing retired. No patch has had its behaviour shown on the new base without it, so no `RETIRED.md` line is written.
