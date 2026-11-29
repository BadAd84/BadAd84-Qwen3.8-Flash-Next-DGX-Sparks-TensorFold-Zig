# main-b25ea98de-r5-dev - the r5-dev composition re-seated on upstream b25ea98de

Repository: ashhart/TensorFold. Base: `b25ea98de72b708746501b2082a0c77d6932c1eb` (main after #4183; contains `71bc049d2f8989ab73956e5e1a0183909e89fc32`, #5265, which deleted `shared_stop`, `sharedRule()` and `busy()` from `cuda_lanes_draft.zig`).
Source series: `patches/main-1ece6e6db-r5-dev` (49 patches, base `1ece6e6dbbc073582d50738ce8e73e3c3261a73b`). Re-seated by `scripts/qwen38/zig/target/reseat-5265/` (`run.sh`, tree-level three-way merges, the resolutions in the numbered directories). Result tree `cc46190bb0d747dc49a1dfe81e8821e5aa49a012`; `apply.sh` on a pristine base reproduces it (35 patches). We edited the text of every patch that conflicted; none is upstream's verbatim.

## Not carried (retirements; do not re-add)
| old patch | why | absorbing commit / source |
|---|---|---|
| 0011 vision | upstream decodes ModelOpt MXFP8 and NVFP4 vision tower linears at load | `174cfff34` |
| 0017 fused-split | `TF_FLASHNEXT_FUSED_SPLIT`, `fused_split.zig`, lane field `fuse_split_n` | on `b25ea98de` |
| 0019 fused-split-contract | contract rows and `keep_fuse` | on `b25ea98de` |
| 0029 int4-contract-suite | int4 kernel module, tests, contract entries, `int4_ref.zig` | #4183 |
| 0030 int4-contract-verb | | `59c8eead1a` |
| 0031 int4-gateup-allowance | | `09abf041bd`, `535f3f8ff8` |
| 0032 int4-controls-allowances | allowances doc comes from upstream's copy | `ed39d049d7` |
| 0046 draft-head-int4, 0047 pins | HOLD (OTS-114 REJECT: native build defects, exactness 0/6); dropped from main under OTS-128; a fixed 0046 returns as a fresh package | - |
Empty after the re-seat (taken from upstream, nothing left to carry): 0028, 0033, 0037, 0040, 0045 (serving pins and one fixture-width patch). 

## Partly absorbed
- 0004: upstream `80261151d` already has `TF_FLASHNEXT_GATHER_EARLY` and `cuda_ple_gather_lanes.zig`; upstream's file wins, ours adds `GATHER_LOG` and `GATHER_LOCK_SCALES`. The duplicate `GATHER_EARLY` row was removed.
- 0007: upstream already defaults the draft head to affine4.
- 0001: `TF_FLASHNEXT_WINDOW_CHECK` is upstream's (row kept as upstream's, default 0; `dev.env` sets 1).
- 0021: the kernel half (`fn_int4.cu`, its registration rows) is upstream's; the family caller `cuda_int4.zig`, `cuda_int4_load.zig` and the four settings (`INT4_TILE`, `INT4_PROMPT_GATE_UP`, `INT4_PROMPT_DOWN`, `HEAD_ROW_TILES`) stay ours.

## Debt, stated plainly
- The compile and test fixes (fake-tower stubs, `wt.slots` restored to upstream's 11, part-rows sizing, the bad-text case for the `.text` kind, the env-count test) are folded into the last patch's resolution. Prefix builds of 0001-0048 are NOT claimed; only the whole composition is gated.
- `wt.slots` and the shared width are upstream's runtime shape selection (`cuda_widths.zig`: the default, and top-5 with a 1280-wide shared expert).
- The `TF_FLASHNEXT_HEAD_PIECE` lever is clamped to 1536 rows by the part scratch (`cuda_scratch_sizes.zig` `head_piece_max`); a re-cut must size part separately to go wider.
- 0042 removes upstream's zero-slice machinery, as the OTS-34 lever did on the old base.
- Our caller's extra int4 kernel instantiations (group-64 slices, 32-row head tiles) are unproven against upstream's `fn_int4.cu` until a GPU window.
- `gradient-serving.tsv`: rows of files this series changed are recomputed; `test-gradient-serving` is red on upstream main already (#2031).
- Packages stacked after r5-dev (`-int4`, `-kvtier`, ... in the old numbering) were not re-measured here.

## Gates (host only; no GPU)
See the Multica issue OTS-106 for the exact head, commands, rc and log excerpts.
