# main-57554ff216-r5-dev - dev composition re-seated on upstream 57554ff216 (OTS-1907 + OTS-1929)

- **Repository:** `ashhart/TensorFold`
- **Base:** `57554ff216c188e5b190cfdfc74ef567b3713209` (pinned 2026-12-19 01:11Z); old base `5db64b793e9f31a7f2e9b28a057bda76ea2aee82` (6,977 upstream commits between)
- **Edited locally:** yes. 20 patches mechanically re-seated with `scripts/qwen38/zig/target/reseat.py` and the resolvers in `scripts/qwen38/zig/target/resolvers-57554ff216/` (OTS-1907); 21 patches redesigned by hand on the new flashnext layout (OTS-1929); the seven serving-pin patches replaced by one recompute (0065).
- **State:** COMPLETE for the 48 patches of the old series: 41 patch files + the 0065 pins file = 42 files. Nothing retired, nothing left out. Host gates on the final head are in the OTS-1929 comment; no GPU qualification has run on this composition (S3).

## Seated by OTS-1907 (20, mechanical)
0003, 0004, 0005, 0006, 0007, 0008, 0010, 0012, 0013, 0015, 0023, 0025, 0026, 0034, 0038, 0042, 0051, 0056, 0062, 0063.
Three of them changed in OTS-1929 because the host gates (never run on them in OTS-1907) failed: 0003 (fixtures give the engine its `kv`; attention math digest in `tools/test_flashnext_pdl.py`), 0008 (the moved norm kernels join the PDL guard: `enter()` on the two new entries, header counted and hashed in `test_flashnext_pdl.py`; lean-prefill count test), 0012 (`openBuffered` sets `nocache`). The other 17 were regenerated against the numeric-order tree, so their context and index lines differ from the OTS-1907 files; their changed lines are the same.

## Seated by OTS-1929 (21 redesign seats + pins)
| patch | lever | upstream change adapted to | what was done | check that still covers it |
|---|---|---|---|---|
| 0002 | copy-resync | `532eb0e70`, `a5bf1f900`, `b8fdfc345` (indexed_suffix / vote_below / prior_reply in `SuffixLookup.init`) | `lane_stream.zig` keeps upstream's init fields and adds `resync`, the resync-aware `min_match` and `resync_source_end`; `windows.zig` keeps the ramp test and upstream's doc line. The five `TENSORFOLD_COPY_*` reads move from raw getenv to registry rows (the env-names and lean checks refuse a raw read) | test-lanes-host, test-indexed-suffix-flashnext-host, test-environment-host |
| 0009 | readout-q12 | `40e8d3070`, `f56c55666`, `8daa2cf14` (small-tile fused HC read-out) | `downMat`/`upMat` carry the 12-bit copy on every non-tile path, the MXFP8 small tiles keep their branch | test-flashnext-readout-fused-host, the multi-part NVFP4 fake in cuda_batch_hc |
| 0016 | readout-q12-ahead | none (clean on 0009) | applies as is on the seated base | test-qmmf-prompt-contract-host |
| 0018 | readout-fuse | the same three; `halfBelow(sm_count)` in qmmf `Lane.load` | `readoutNative` runs tile, then fused epilogue (`nativeHcAct`), then generic; fused up+mix after the small up tile; hcact/upmix functions load beside upstream's half_below | test-flashnext-readout-fused-host, test-flashnext-fused-split-host |
| 0021 | int4-autoround | upstream `want_screen` head path, `extraMoeRows`, `cuda_batch_state` layout | head sourcing branches on `headIsInt4`; `s.tail` ahead of the exchange pad row; four rows join the strict env table (counts 76) | test-flashnext-int4-host, test-int4-host, test-flashnext-int4-prompt-host |
| 0027 | draft-head-format | clean after 0021 | applies as is on the seated base | test-flashnext-draft-head-host |
| 0036 | int4-test-fixtures | clean after 0021 | applies as is on the seated base | test-flashnext-int4-host |
| 0041 | prompt-ks-tile | upstream `quarter` / `use_fused` / `use_cluster` select in qmmf `matmulOut` | `ks` arm joins the pick, columns, band and shared size; quarter and cluster logic untouched | test-qmmf-prompt-contract-host, test-qmmf-prompt-scratch-host |
| 0044 | env-prompt-ks-cases | env tail line | valid-case rows joined by the env_valid resolver | test-environment-host |
| 0046 | draft-head-int4 | clean after 0021 | applies as is on the seated base | test-flashnext-draft-head-host |
| 0048 | shared-gu-fork | upstream HC/MoE restructure (`extraMoeRows`) | env counts 77; the long-context and split-lane fakes gain `shared_fused`, `shared_direct`, `sharedSwiGLUGu` and a capture-status stub | test-flashnext-shared-gu-host, cuda_split_lane_test, cuda_long_context_test |
| 0050 | qmmf-limit-records-133 | contract records tail in `pending_133.zig` | 13 prompt/shared-down records appended after upstream's quarter and EXL3 rows; `registry_union` eval quota doubled for the longer list | test-cuda-host |
| 0052 | qmmf-ldo | clean | the strided `matmulInto` launch sets `.pdl = false`: the PDL launch scan admits only attributed launches, and on the old base these entries launched with PDL although they carry no PDL wait (a possible race with `TF_QMMF_LDO` and PDL both on; S3 should know) | test-qmmf-stride-host, test-cuda-host |
| 0053 | evict-counter | `f7f565635` (`Counts` gains `spliced`); `e92061bf6` and `475eb005f` touch no eviction counter | `evicted_by_policy` + `eviction_policy_names` added to upstream's Counts line | test-prompt-cache-host, test-prompt-cache-miss-host |
| 0054 | resume-carry-min-prefix | same Counts line | `credited_victims` joins the line | test-prompt-cache-host |
| 0055 | disk-recall-credit | clean after 0053 | applies as is on the seated base | test-prompt-cache-host, test-paged-prompt-cache-host |
| 0057 | fp8-prompt-tiles | qmmf quarter tile `static_assert` and dispatch | `BN==16` BF16 stays; FP8G joins the 128-wide packed tiles; `fp8_prompt` arms lead the pick, columns, grid, block, shared, pdl | test-qmmf-fp8-tiles-contract-host |
| 0058 | draft-stop-lines | `lanes_draft.single`/`batched` (keepSlice, `lanes_sel`), `mtp_ops.drawsManyReady`; `3220e9780` and `143b6b43e` (request stop sequences) do not touch the draft stop rule | stop rule is `mtp.Stop` end to end; `capFor` caps both the single and batched count; fixtures gain `draft_knobs`; the n-gram read-ahead resolves through `aheadFor` so fixtures with no table compile | test-flashnext-draft-rule-host, test-flashnext-lane-prices-host, test-flashnext-draft-closure-host |
| 0059 | warm-turns-off-switch | `raw_tail_switch` store rules in `cuda_host_store.zig` | `warmRules` wraps `storeRules`, the raw-tail block kept; forced-path table classifies the switch as a non-selector | test-flashnext-warm-host, test-forced-path-generator-host |
| 0060 | contract-sm121-records | clean | applies as is on the seated base | test-cuda-host |
| 0064 | qmmf-fp8g-fused-split | fused-split select (`fs`, `use_fused`) | fp8g enters `fs` and the `fuse_s_fp8g` arm; the strided/fp8 arms keep upstream's | qmmf_fused_split_host (test-flashnext-fused-split-host) |
| 0065 | serving-pins | `gradient-serving.tsv` | ONE recompute for the old 0020, 0022, 0028, 0040, 0045, 0047, 0061 and 0064's rows (every one was a hash-only change); 39 of 219 rows moved | test-gradient-serving, test-gradient-host |

## Pins
`zig/tests/fixtures/gradient-serving.tsv` is recomputed a single time, after the last code patch, in `0065-serving-pins.patch`. The old 0020, 0022, 0028, 0040, 0045, 0047 and 0061 changed only hashes (checked row by row: no row added, removed or re-worded), so they are consolidated into it rather than retired. This is not an upstream absorption; see RETIRED.md.

## Not seated
None.

## Absorption
Nothing retired. No patch has had its behaviour shown on the new base without it.
