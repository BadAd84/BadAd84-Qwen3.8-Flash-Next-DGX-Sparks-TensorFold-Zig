# Provenance of this package

- **What it is:** an experimental series, not for upstream and not part of the accepted stack: TensorFold `main` at
  `1ece6e6dbbc073582d50738ce8e73e3c3261a73b` with `patches/main-1ece6e6db-r2` applied first, built to serve
  production's checkpoint, `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound`. It is
  `patches/main-964174ea05-int4` re-seated, with main's GPTQ reader in place of the port's own, the port's tests
  collected and a host step that runs them.
- **Base it applies to:** upstream `1ece6e6dbbc073582d50738ce8e73e3c3261a73b`, with `patches/main-1ece6e6db-r2`
  0001 to 0020 first. `apply.sh` applies exactly those, checks both `SHA256SUMS` and refuses any other HEAD. Upstream's
  tip when this was cut, `5347f71fbb858c2ec008fc520cedfa5b25ab0ce0` (2026-11-21 08:15 UTC), refuses r2's 0001 in a
  scratch index (`patch failed: CHANGELOG.md:4`, `zig/src/platform/environment.zig:61`,
  `zig/src/platform/environment_test.zig:97`), so r2 and this package stay on `1ece6e6db`.
- **Where the text comes from:** `patches/main-964174ea05-int4/0016-int4-autoround.patch` (sha256
  `2888d1d2c34edfd9d89879ed45a6b12994c24e875e2ced4c93299d2a4527e589`). It was applied one file at a time with
  `git apply --3way` (`work/IntDev/apply_int4_3way.sh`) to a clone holding the base plus r2 as one scratch commit,
  with the old stack's tree (`964174ea05` plus `patches/main-964174ea05` 0001-0019, also one scratch commit) fetched
  in, so every file's pre-image blob was present for the merge. The two patches are the exact difference between
  that commit and the resolved tree (`work/IntDev/mkpkg.py`): 0021 every path but the serving fixture, 0022 the
  fixture. The lifted files keep their headers: `zig/kernels/cuda/fn_int4.cu` and
  `zig/src/families/flashnext/cuda_int4.zig` are the production branch's (our engine fork, zmerge8 tree `5c3e3e29`).
- **Whether we edited it:** yes: one conflict resolved by hand, one duplicate of main retired, and three additions,
  all below. Every other added line is the old patch's.

## Per-file resolution on `1ece6e6db` + r2

"Pre-image" is the file before the INT4 patch: the old stack's against the new stack's (`git diff --stat` between the
two scratch commits). 19 of the old patch's 26 files have byte-identical pre-images on both stacks. A plain
`git apply --cached --check` per file on the new stack applies 25 of 26 as written; the triage on bare upstream
(`work/upsubmit/Triage/int4.md`) failed five, four of them only because their context is r2's 0008 and 0014, which
this base carries.

| path | pre-image moved | applied | old `+` lines verbatim in the result |
|---|---|---|---|
| `zig/build/cuda_kernels.zig` | +9 / -1 (upstream kernels beside it) | as written | 1 of 1 |
| `zig/kernels/cuda/fn_int4.cu` (new) | - | as written | 499 of 499 |
| `zig/src/cuda/kernels.zig` | +8 (upstream blobs) | as written | 1 of 1 |
| `cuda_batch.zig` | +12 / -7 (r2's 0008, upstream) | as written | 16 of 16 |
| `cuda_batch_hc.zig` | +6 / -27 (#3413's fused read-out replaced the old 0008's) | as written; its three write-backs now sit at lines 41, 71 and 73 | 3 of 3 |
| `cuda_batch_kernels.zig` | +2 | as written | 5 of 5 |
| `cuda_batch_side.zig` | no | as written | 5 of 5 |
| `cuda_batch_state.zig` | no | as written; the old RECORD's decision (the shared expert at `wt.shared_w` plus the BF16 tail, upstream's extra slot row kept) carries over unchanged | 9 of 9 |
| `cuda_config.zig` | no | as written, then **edited**: the GPTQ admission retired onto main's reader (below) | 20 of 70 (43 retired, 7 re-expressed) |
| `cuda_fp8_experts_load.zig` | no | as written; the old RECORD's decision (the BF16-expert recode in front of upstream's shared `core.quant.fp8.read`) carries over unchanged | 40 of 40 |
| `cuda_int4.zig` (new) | - | as written | 505 of 505 |
| `cuda_int4_load.zig` (new) | - | as written | 127 of 127 |
| `cuda_mixed_experts.zig` | no | as written | 21 of 21 |
| `cuda_modelopt_experts.zig` | no | as written | 2 of 2 |
| `cuda_moe_native.zig` | no | as written | 8 of 8 |
| `cuda_mtp.zig` | no | as written | 1 of 1 |
| `cuda_mtp_load.zig` | no | as written | 7 of 7 |
| `cuda_ple.zig` | no | as written | 29 of 29 |
| `cuda_projection.zig` | no | as written | 47 of 47 |
| `cuda_projection_load.zig` | no | as written | 72 of 72 |
| `cuda_prompt.zig` | no | as written | 5 of 5 |
| `cuda_prompt_load.zig` | no | as written | 1 of 1 |
| `cuda_prompt_step.zig` | no | as written | 1 of 1 |
| `cuda_prompt_wt.zig` | +23 / -13 (upstream's shard page-cache rework, lines 79-303 and 521-599) | as written; `slots = 6`, `moe_w = 640`, `shared_w = 1280` untouched by the move | 4 of 4 |
| `cuda_rank_memory.zig` | no | as written | 2 of 2 |
| `cuda_shared_split.zig` | +3 / -2 (upstream's one-row guard) | **conflict, resolved by hand** (below) | 2 of 3 (1 re-expressed) |
| `cuda_launch.zig` | - | **added by this package** | the old patch had none |
| `zig/build/cuda.zig` | - | **added by this package** | the old patch had none |
| `zig/tests/fixtures/gradient-serving.tsv` | - | 0022: 17 rows re-hashed | the old package had no pins patch |

All flashnext paths above are under `zig/src/families/flashnext/`.

### The hand resolution: `cuda_shared_split.zig`

- **What conflicted:** since `964174ea05` main added a one-row path to the split shared expert: at one row the
  ranks' gathered blocks `[2, 1, width]` already are the row the down projection reads, so the column copy runs only
  `if (n > 1)` and `input = if (n == 1) s.rank_gather else s.rank_input`, the copy's row stride still `wt.moe_w`. The
  INT4 hunk changes that same copy's row stride from `wt.moe_w` to `native.shared_width` (1,280 on this checkpoint)
  and keeps `input = s.rank_input`.
- **What was kept, and why:** main's structure (the guard and the one-row `input`), because it is main's behaviour
  and holds at any width (`[2, 1, width]` is `[1, 2 * width]`, the whole split row); the INT4 hunk's stride
  (`native.shared_width`), because a 1,280-wide shared expert's row is not `moe_w`. The guard's comment says
  `[1, shared_width]` for the same reason.
- **Reach:** the path runs only with `split_shared`, a `--tp 2` serve. The INT4 loader refuses `world != 1`
  (`cuda_mixed_experts.zig`), so no serve of this image reaches it; the resolution keeps it correct, not exercised.
- **Lines:** of the hunk's 3 added lines, 2 are verbatim in the result (the `width` line and the down projection's
  `native.shared_width`); the copy line is the one re-expressed, its stride the hunk's, under main's guard.

### The retired duplicate: the GPTQ admission (`cuda_config.zig`, main's #3611)

- **What main provides:** `zig/src/core/quant/gptq.zig` (#3611: the reader `51a108030`, `fe3622b72`, `08540d797`;
  changelog line `0f8e35a1a`), with the GPTQ dialect checks, the `dynamic` rules and a matcher for their regex subset.
  The port carried its own copy, lifted from production's `cuda_config.regexMatch`.
- **Same behaviour, by test:** the matcher is the same algorithm (an atom, `*` and `+` after an atom, `\x` escapes,
  a final `$`; main names the subject `module` where the port said `text`). Main's admission refuses more, by name:
  `checkpoint_format` other than gptq, a rule outside its matcher, a rule asking for another width or group. It decides
  a module by the last rule that matches, where the port took any `-:` rule. On the published config both agree for
  every module the family probes. `INT4-AutoRound's published GPTQ config is admitted through core.quant.gptq; what
  the family cannot store is named` holds this with eight cases on the checkpoint's own `quantization_config` (copied
  verbatim from its `config.json`): admitted as published; admitted with `lm_head: false`, because its `+:` rule stores
  the head; refused naming the head when that rule goes too; `quantization_config.routed_experts` for a rule leaving
  the experts unquantized; `quantization_config.dynamic` when the shared expert, a hyper-connection or the router would
  be quantized; and main's `quantization_config.bits` refusal named in `why`. Its mutants `dynamic` and `routed`
  (`work/IntDev/box/mutate_int4.py`) must fail it.
- **The one observable difference:** a refusal by the reader now returns the field `quantization_config` and logs the
  reader's reason first (`flashnext: quantization_config.bits: 8, expected 4`), where the port returned
  `quantization_config.bits` itself; the load stops with `error.UnsupportedCheckpoint` either way.
- **Lines:** 43 of the port's lines retired (36 matcher, 7 dialect checks), 7 re-expressed on `gptq.Config.quantized`
  (the docblock's 2 lines, the signature, the two routed-expert probes, the six-module probe's test, the `mode()`
  dispatch); kept verbatim: the six probed module names, `return geometry(text);` and the `quant_method` dispatch.

### Duplicates kept, and how they differ

- `cuda_int4.zig`'s `code`, `scale`, `weight` and `zerosAreSymmetric` repeat main's `gptq.code`, `scale`, `weight`
  and `zerosOff` in arithmetic ((q - 8) x the fp16 scale; every qzeros nibble 7), but read raw `wt.Store` byte
  slices (`int4.Source`) where main's read a `core.checkpoint` `Host`, and `weight` is fp32 (exact here: a 4-bit
  integer times an fp16 scale fits fp32's mantissa) where main's is fp64. Retiring them moves the loader onto main's
  checkpoint types, which is upstream step 5's loader work, not a re-seat.
- `fn_int4.cu` and `cuda_int4.zig` against #4183 (`cuda-int4-kernel-m`, open): #4183 is the upstream-shaped kernel
  (`zig/src/cuda/int4.zig`, contract records, planted controls, the mma and copies from `common/`, no `getenv`), and it
  is not on main, so there is no main version to prefer. Ours stays as lifted, unchanged since the 1.2.7 measurement.

### What this package adds

- `cuda_launch.zig`: `_ = @import("cuda_int4.zig");` in the module's test block. No collected test block reached
  `cuda_int4.zig`, so its three packer tests had never run in any gate on either base (the trap
  `patches/main-1ece6e6db-r2/CHANGES.md` measured for `cuda_batch_state.zig`).
- `zig/build/cuda.zig`: `zig build test-flashnext-int4-host`, the three packer tests and the admission test by name,
  in the style of r2's `test-flashnext-part-rows-host`. It is not called `test-int4-host`, which is #4183's step for its
  own `zig/src/cuda/int4.zig` (`zig/build/cuda_int4_host.zig` on that branch).
- `0022-int4-serving-pins.patch`: the 17 serving-fixture rows of the pinned files 0021 changes (hash column only).

## Added lines retained (the RESEAT docs' count)

`work/IntDev/plus_lines.py` against the old patch, per file, as a multiset of exact lines: **1,484** old `+` lines,
**1,433** present verbatim in the applied result (1,422 among 0021's own `+` lines; the 11 between are
`cuda_config.zig` lines whose text the file already holds, such as a closing brace). The **51** others: 43 retired to
main's reader and 7 re-expressed on it (`cuda_config.zig`), 1 re-expressed under main's guard
(`cuda_shared_split.zig`). **No lever line is lost**: every behaviour the 51 carried is carried by main's reader or by
the re-expressed lines, and the test and the mutants above hold the reader's half. 64 `+` lines are this package's own:
the re-expressed admission, its test, the two new imports, the test-block import and the host step.

## The routing width, checked across the merge

The INT4 image's routing width is `slots = 6`. A three-way merge cannot see a new caller that fixes the old width, so
the merged tree was searched. The five hyper-connection write-backs that `docs/INT4-PORT.md` found fixed at top-10 and
11 slots all pass `slots - 1, slots`. The literal widths still in the family sit off the served path: the triton
`moe._topk_rows` fallback in `cuda_launch.zig` (`TOPK 10`, `SLOTS 11`, used only without the own glue),
`cuda_moe.zig` (`top_k = 10`, reached only from the `cuda_embed_main.zig` check program; the served MoE is
`cuda_batch.zig`'s `self.k.moe.run` on `slots`), the `flashnext-learn` trainer (`cuda_learn_main.zig`) and the replay
tools (`replay_expert_source.zig`, `grouped_fixture.zig`). None of them was added after `964174ea05`: no line upstream
added between `964174ea05` and `1ece6e6db` under `zig/src/families/flashnext/` names a routing width, and that base's
INT4 image (`pvz-int4`) served golden 6/6 identical to production with all of them present.

## Checks this package has passed

- `apply.sh --check` on a fresh clone at the base: `apply.sh: 20 patches apply on
  1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` and `apply.sh: the series and 2 INT4 patches
  apply on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)`, rc 0; afterwards 0 changed paths and
  no scratch index left. Then `apply.sh`: `apply.sh: the series and 2 INT4 patches applied on ...`, rc 0.
- The applied tree's manifest (`work/IntDev/head.manifest`, 12,624 entries, sha256 `40f4e3b570f5...`) equals the
  resolved re-seat tree's (0 changed, 0 added, 0 removed). Against r2's own applied-tree manifest
  (`work/SeriesFix/pkg/s2-series.manifest`, 12,621 entries, sha256 `3db7d1c7084b...`): 26 changed, 3 added
  (`fn_int4.cu`, `cuda_int4.zig`, `cuda_int4_load.zig`), 0 removed.
- `work/upsubmit/MergeMain2/box/pincheck.py`: `files 169 failing 0` on the applied tree.
