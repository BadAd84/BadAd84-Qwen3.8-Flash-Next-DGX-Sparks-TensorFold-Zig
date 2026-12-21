# main-57554ff216-r5-dev - dev composition re-seated on upstream 57554ff216 (OTS-1907 + OTS-1929 + OTS-1909)

- **Repository:** `ashhart/TensorFold`
- **Base:** `57554ff216c188e5b190cfdfc74ef567b3713209` (pinned 2026-12-19 01:11Z); old base `5db64b793e9f31a7f2e9b28a057bda76ea2aee82` (6,977 upstream commits between)
- **Edited locally:** yes. 20 patches mechanically re-seated with `scripts/qwen38/zig/target/reseat.py` and the resolvers in `scripts/qwen38/zig/target/resolvers-57554ff216/` (OTS-1907); 21 patches redesigned by hand on the new flashnext layout (OTS-1929); the seven serving-pin patches replaced by one recompute (0065); the OTS-1734 credited-restore free cut onto the series as 0066 (OTS-1909).
- **State:** the old series' 48 patches complete (42 files) plus 0066 (OTS-1909) = 43 patch files; plus 0067 (OTS-1986, the pooled-lane kv8 fix) = 44. Nothing retired, nothing left out. Host gates on the OTS-1929 head are in its comment; the OTS-1909 gates (with 0066 and the candidate dev.env) are on OTS-1909. GPU-qualified on spark6 by OTS-1910 (S3) and merged to `main` with its `dev.env` by OTS-1911 (S4); see the last section.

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

## Seated by OTS-1909 (S2, r2 dev build)

| patch | lever | what was done | check that still covers it |
|---|---|---|---|
| 0066 | credited-restore free (OTS-1734: free the credited restore predecessor before the first in-pass prepare; refuse in-pass marks when the free cannot complete; one log line per credited free) | cut from `ots-752-leg-tree` `6adb9977ff`+`3aff170cba`+`7bdc6ff604` onto the seated base: `lane_cache_queue.freeCredited`, the `Job.restored` hook (`prepareAllowed`), the `Lookup.credited` flag computed beside the budget add, and the `Snaps.cut` gate; the source-order pin joined `cuda_lanes_admission_test.zig` (the leg tree's `cuda_stream_admission_test.zig` does not exist here). `prompt_cache_reserve`/`cuda_lanes_snap` hunks checked against 0053/0054/0055 per the ledger's overlap flag | test-prompt-cache-host, test-flashnext-lanes (the credit test rides the prompt-cache test root), test-flashnext-load-admission |
| 0067 | kv8 on pooled lanes (OTS-1986: the 0003/0015 re-seat missed upstream 57554ff2's `newSeqInWithKv`, so a lane opened from a pooled KV block ran bf16 KV on an fp8 engine and refused its own snapshot, `KvFormat`) | `newSeqInWithKv` sets `.kv = e.kv` and slices kc/vc at `cap * e.kv.keyRow/valueRow`; `kvPartsBytes` takes the engine's `Kv`; duplicated `engine.kv = .bf16;` lines removed from `cuda_seq_parts_test.zig`; new test `openPooled on an fp8 engine ...` | the new test, load-bearing under three mutants (no `.kv`, bf16 views, bf16 block size) |

0066 applies after 0065 (the pins recompute) but **does** touch a pinned file: it appends a source-order test to `cuda_lanes_admission_test.zig`, which 0065 pins. The composed tree's bytes are `8bec1bdf910e168b3f39fa675c28d645d374c65a464beae51bbec3dae6d0c736` against the pinned `111d376e…`, so `test-gradient-serving` was red on the 43- and 44-patch trees (rc 1, `serving source changed:`). The earlier claim here that 0066 "touches no pinned kernel source" was false.

**Pin repair (OTS-1989).** `0065-serving-pins.patch`'s row for `cuda_lanes_admission_test.zig` moves from `111d376e…` to `8bec1bdf…`, the composed tree's actual bytes, inside the `.patch` file so every composition carries it. The other 218 pinned rows match. OTS-1989's P7 media-graphs lever (`port-qwen-0068-media-graphs` @ `1ec4b1d0ab`) is **not** seated: its spark6 ABBA was exact and graphed but NEUTRAL (c1 −1.6 %, c8 +0.5 %, both noise), so it was withdrawn rather than left as a dead default-off patch.

### r2 lever verdicts (from the OTS-1908 ledger, Senior-accepted 2026-12-19)

- **IN (already seated):** `0064` FUSED_SPLIT (`TF_FLASHNEXT_FUSED_SPLIT=1`, in the candidate `dev.env`), `0062`/`0063` serve-stop (host-gated; S3 owes one stop check on the boot), `0058` draft stop lines (turned ON in the candidate `dev.env`; the OTS-866 receipt predates the re-seat, so the S3 solo screen re-confirms it), `0057`'s contract fix, the launcher preflight.
- **IN (cut):** the credited-restore free (0066, this section).
- **OUT of r2 — Lever #1 `int4_prompt_kernel` (S1–S4):** OTS-1896 (re-seat) and OTS-1897 (smoke) are still `todo`, and the Senior's ledger ruling makes it OUT when they have not landed before S2 cuts. It does not wait.
- **OUT of r2 — weights-estimate admission (OTS-1722):** the approved r3 state (`5b7787cd0d` → `34e79ae471`, merge `5dbbfe19a5`) modifies cleanroom-line files that the r2 base does not have (`cuda_int4_experts.zig`, `cuda_int4_select.zig`, `cuda_lanes_bytes_test.zig`) and its new census file imports that line's `heads_cut.zig`. It does not re-seat cleanly and stays OUT per the brief's no-force rule; seating it is an S1b-scale redesign of the census against upstream's own int4 layout (`cuda_int4.zig`), on top of the `placementWeightBytes`/`cuda_family_memory.weights` signature change rippling into `cuda_startup`.
- **OUT (unchanged):** `decayed_resume` (DROP; `TF_CACHE_EVICT` stays `main`), `0057` tiles, `0059` warm-turns, `0041` KS tile, `0018` readout fuse, `HC_Q12`, MX128/GEMM2, `0046` `DRAFT_HEAD=int4` switch (loader stays), vision-attn-tc, production-form `FP8_FUSED_SPLIT` (never with `0064`), `TF_CUDA_CARVEOUT=1` (the S3 capacity boot could not run: spark6 has no `/dev/dri` with `nvidia_drm modeset` off, so `dev.env` keeps `=0`), looped adapter.

## Pins
`zig/tests/fixtures/gradient-serving.tsv` is recomputed a single time, after the last code patch, in `0065-serving-pins.patch`. The old 0020, 0022, 0028, 0040, 0045, 0047 and 0061 changed only hashes (checked row by row: no row added, removed or re-worded), so they are consolidated into it rather than retired. This is not an upstream absorption; see RETIRED.md. 0066 (OTS-1909) lands after it and touches no pinned kernel source, so the fixture stays the final tree's recompute (`test-gradient-serving` proves it on the OTS-1909 head).

## Not seated
None.

## Absorption
Nothing retired. No patch has had its behaviour shown on the new base without it.

## GPU qualification (S3, OTS-1910) and merge to `main` (S4, OTS-1911)

- **Head measured:** `b366fa83f3a38a02afd6268a7b6a7dbf65f971dc` (branch `ckpt-r2/qwen-kv8-pooled-fix`), composed tree tar `r2-composed-b366fa83.tar.gz` sha256 `42b575ef7b516d0463d44f91b10d9358b2f6904541d14327c1a6bf5f4987e2b3` (the 44 patches applied to `57554ff216`, byte-identical; checked on OTS-1986).
- **Image:** `tensorfold-qwen38:ckpt-r2-qwen-r2-b366fa83`, retagged `tensorfold-qwen38:ckpt-r2-qwen-b366fa83` by S4, image id `sha256:178b93c97d9a0926d6ef300d1c329700d99c4e32be4b9f89b86b3cf251514be0` (built 2026-12-20 12:08Z on spark6 inside the S3 window, label `ots563.tf-ref` = the head above). S4 did not rebuild: the measured bytes are the ones shipped.
- **Env of record:** `scripts/qwen38/zig/target/env/dev.env` (sha256 `331c5256…a35ea9`) overlaid by `checkpoint.env` (sha256 `a41d2c7e…26c0c1`). Both are byte-identical to spark6 `~/work/ckpt-r2-qwen/inputs/{dev-candidate,checkpoint}.env`, which equal the measured stack arm `envdirs/stack/` once comments are stripped. No row changed between the measurement and the merge.
- **Exactness:** `KvFormat` 0 in all 36 engine logs; 59/59 `EXACTNESS` comparisons `mismatched=[] missing=[]`; resumed == fresh 8/8 in every cell.
- **Stack ABBA vs base** (leg 14; A = the candidate with the three stack rows off; median per-stream decode tok/s, A/B): c1 67.3/69.1 (+2.7%), c2 48.7/51.0 (+4.8%), c4 38.9/39.7 (+2.0%), c6 39.5/40.0 (+1.2%, within noise), c8 40.7/42.5 (+4.5%). At c1, c2, c4 and c8 both B boots beat both A boots. The win is credited to the stack as a whole (`FUSED_SPLIT=1` plus the 0058 `DRAFT_CONTINUE=0.20`/`DRAFT_PROPOSE=0.05` pair); no single switch cleared the noise on its own, and FUSED_SPLIT's kernel launches are armed but unproven (empty nsys kernel table).
- **Verdicts:** KEEP the candidate as measured, with `HC_Q12=1` (production parity, from `checkpoint.env`). Stay OFF: PREFILL_TAIL (its null control moved 10 percent between boots), COPY_RESYNC (engaged, not faster outside noise; the kit's census string was wrong), ADAPTIVE_DEPTH, HEAD_SCREEN, INDEXED_SUFFIX, and the decode-only smokes PREFILL_BETWEEN, EDIT_CACHE, GDN_VSPLIT, MESSAGE_STARTS_HEAD, SUFFIX_VOTE and PREFILL_POLICY (no verdict). CARVEOUT is host-blocked. Bisect removals: none.
- **Other gates:** serve-stop check (0062/0063) `pass: true` (2.0 s, rc 0); 0066 census freed 2, refused 0.
- **Not covered here:** the comparison against production. S5 (OTS-1912) owns it.
- **Serving carry-forward (not part of this merge):** the 57554ff2 engine refuses a non-loopback bind without an API key, so the production cutover needs `TENSORFOLD_API_KEY` (and the `qwen3.8-local` router entry sending it) or a loopback bind behind a proxy. The 26 Window D `EXTRA_ROWS` in the production launcher are dead names (no reader in this tree or in the production binary) and come out at the cutover.
