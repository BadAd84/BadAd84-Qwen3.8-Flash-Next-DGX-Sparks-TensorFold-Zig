# OTS-106 re-seat onto upstream b25ea98de (contains 71bc049d, #5265)

WORK IN PROGRESS (checkpoint). Base: `b25ea98de72b708746501b2082a0c77d6932c1eb` (upstream main after #4183).
Series: `patches/main-1ece6e6db-r5-dev` (49 patches, old base `1ece6e6db`).

- `run.sh TREE OUT` re-runs the whole re-seat on a clean checkout of the base in TREE (`../reseat_tree.py`), applying
  the saved resolutions; it stops at the first patch whose conflicts have no resolution yet.
- `reseat_tree.py` merges tree-to-tree (old chain N-1 -> N onto the new tree) instead of `git apply --3way`, because
  the package's later patches name pre-image blobs its own earlier patches do not produce.
- `save.sh TREE NNNN FILE...` stores hand-resolved files as `NNNN/<repo path>`, copied back by `resolve_NNNN.py`.

Status: 0001-0045 seated except skips (0011 0017 0019 0029-0032 0046 0047: skip.txt); 0021 int4 caller ported (kernel half upstream); 0042 removes upstream zero-slice machinery as the OTS-34 lever does. Earlier: 0001-0020 seated (0011, 0017, 0019 skipped: upstream absorbed them whole, see skip.txt; serving-pin TSV rows are taken from upstream and their hashes must be recomputed for the final tree)
Earlier notes: 0001-0008 seated (0004: upstream already carries GATHER_EARLY — #80261151d — its gather_lanes file wins, ours adds GATHER_LOG + LOCK_SCALES; 0007: upstream already defaults the draft head to affine4; 0008: shared_direct ported onto upstream slots; piece override threaded through upstream forwardHeadImpl). Resolution notes:
- 0001: upstream moved the valid-case table to `environment_valid_cases.zig` (our two WINDOW_CHECK rows go there);
  `cuda_mtp.zig` trailing test imports and the fault-host filter list: upstream's text wins.
- 0002: `lane_stream.zig` proposer block takes ours (resync) + upstream's `memory_active` recall guard.
- 0003: upstream moved the attention cache writes to `cuda_batch_cache.zig`; the fp8 branch is ported there and
  `cuda_batch.zig` keeps only `const fp8`.
Audit invariant (shared_stop / sharedRule() / busy() absent from cuda_lanes_draft.zig) is checked at the end.

## Hold: 0046 draft-head-int4 and 0047 draft-head-int4-pins are NOT carried (EM, from the OTS-114 REJECT receipt)
They break the native build (two zig 0.17.0 type defects) and exactness (0/6 on every draft-head arm; isolated to 0046's
chunked expert staging). Being dropped from `main` under OTS-128; a fixed 0046 returns later as a fresh package.
The re-seated series skips both; 0048/0049 must be checked for dependence on them when seated, and the drop is
recorded in the new composition's RECORD.md.

## Helpers
`envtest.py` (environment_test.zig conflict: upstream text; our rows go to environment_valid_cases.zig), `tsv.py`
(gradient-serving.tsv: upstream rows plus our new paths). Open at the end: recompute every serving-pin hash on the
final tree (0020/0022/0033/0040/0045 touch them), compile and run the gates, check 0021 (kernel half absorbed by #4183,
caller + 4 settings stay ours), skip 0029-0032 per RETIRED.md, skip 0046/0047 (hold).
