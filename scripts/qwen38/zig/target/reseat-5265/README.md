# OTS-106 re-seat onto upstream b25ea98de (contains 71bc049d, #5265)

WORK IN PROGRESS (checkpoint). Base: `b25ea98de72b708746501b2082a0c77d6932c1eb` (upstream main after #4183).
Series: `patches/main-1ece6e6db-r5-dev` (49 patches, old base `1ece6e6db`).

- `run.sh TREE OUT` re-runs the whole re-seat on a clean checkout of the base in TREE (`../reseat_tree.py`), applying
  the saved resolutions; it stops at the first patch whose conflicts have no resolution yet.
- `reseat_tree.py` merges tree-to-tree (old chain N-1 -> N onto the new tree) instead of `git apply --3way`, because
  the package's later patches name pre-image blobs its own earlier patches do not produce.
- `save.sh TREE NNNN FILE...` stores hand-resolved files as `NNNN/<repo path>`, copied back by `resolve_NNNN.py`.

Status: 0001-0003 seated. Resolution notes:
- 0001: upstream moved the valid-case table to `environment_valid_cases.zig` (our two WINDOW_CHECK rows go there);
  `cuda_mtp.zig` trailing test imports and the fault-host filter list: upstream's text wins.
- 0002: `lane_stream.zig` proposer block takes ours (resync) + upstream's `memory_active` recall guard.
- 0003: upstream moved the attention cache writes to `cuda_batch_cache.zig`; the fp8 branch is ported there and
  `cuda_batch.zig` keeps only `const fp8`.
Audit invariant (shared_stop / sharedRule() / busy() absent from cuda_lanes_draft.zig) is checked at the end.
