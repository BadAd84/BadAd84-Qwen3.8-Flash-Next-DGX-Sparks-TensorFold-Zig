# TensorFold main `1ece6e6db` + r5-dev: the single dev engine

The composition of every measured candidate on the r5 base: the twenty core levers, the INT4 port with its serving
pins, the persistent KV tier with the pool's cache refusal and the whole-ask budget, the bf16 draft-head fix, the
int4 contract suite with the tolerance branch's allowance, controls and gate-4 margin, and the asked-cache split the
composed gate forced. One directory, one series, unique numbers, and the tree a device build reads when it applies a
patch directory in glob order.

    ./apply.sh --check TREE     # all 40 apply in order, nothing written
    ./apply.sh TREE             # apply them on a pristine checkout at 1ece6e6d

Base: upstream TensorFold `main` `1ece6e6dbbc073582d50738ce8e73e3c3261a73b`. An image of this series serves
`azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound` only (the routing width is a build-time constant and the config
check refuses the FP4 checkpoint by name, as `patches/main-1ece6e6db-r5-int4/README.md` states).

## This is the dev stack; the granular packages are provenance

The dev engine is this composition, not any one of its sources. `patches/main-1ece6e6db-r5` (the twenty core levers),
`patches/main-1ece6e6db-r5-int4`, `patches/main-1ece6e6db-r5-kvtier`, `patches/main-1ece6e6db-r5-kvtier-pool`,
`patches/main-1ece6e6db-r5-int4-kvtier` and `patches/main-1ece6e6db-r5-drafthead-bf16` stay in the tree as
provenance and as alternatives an arm can choose; they are **not** the stack the dev engine builds from, and a new
beneficial patch lands by joining this composition (its own patch, its RECORD row, its pins) rather than by growing a
new side package. `RECORD.md` names, for every patch here, the package or branch it came from and whether its text was
edited in the port, so removing a source package or branch cannot lose the record of what it contributed.

## The patches

| # | patch | lever |
|---|---|---|
| 0001 | `rows` | a lone stream's copy window grows to the boot self-check's largest row-exact width; a verify window with a pending-row log takes the row-by-row DeltaNet |
| 0002 | `copy-resync` | copy re-sync past an edit, the copy ramp and the miss rules |
| 0003 | `kv8` | `--kv-cache fp8` for Flash Next: e4m3 keys and values, a power-of-two scale a row |
| 0004 | `ngram-row-cache` | the n-gram table's rows through a direct-mapped row cache; a drafted token's rows asked for while the head drafts; a chunk's rows while the chunk before it runs |
| 0005 | `prompt-sync-mx128` | prompt passes drain less on one rank; MXFP8 projections above N columns take the relaxed 128 x 128 prompt tile |
| 0006 | `prompt-gemm2` | the MX128 tile in two stages, two blocks an SM |
| 0007 | `draft-head-4bit` | the draft head's rows 4-bit by default (`TF_FLASHNEXT_DRAFT_HEAD=affine4`; `bf16` restores) |
| 0008 | `shared-direct-head-piece` | the prompt MoE write-back reads the shared expert's fp32 output in place; the head piece is bounded, with the pass scratch sized for it |
| 0009 | `readout-q12` | hyper-connection read-outs from a lossless 12-bit copy |
| 0010 | `round-cost` | a shared round priced from the environment |
| 0011 | `vision` | vision tower linears decoded at load; image rows up to 16,384 |
| 0012 | `gather-direct` | the row cache can read through the page cache |
| 0013 | `check-log` | the window self-check logs its first differing row |
| 0014 | `mtp-mxfp8` | the drafter's BF16 linears re-coded to MXFP8 at load |
| 0015 | `kv8-pages` | fp8 KV on every served stream and in the shared page pool |
| 0016 | `readout-q12-ahead` | 0009's 12-bit read-out tile loads its blocks two groups ahead |
| 0017 | `fused-split` | lane calls split over K on a cluster run on the fused form |
| 0018 | `readout-fuse` | the read-out's reduce and mix inside its products |
| 0019 | `fused-split-contract` | the fused split's kernel contract |
| 0020 | `serving-pins` | the r5 series' serving pins |
| 0021 | `int4-autoround` | the INT4 port: production's checkpoint admitted and served, its four settings read through the engine's table, its tests collected |
| 0022 | `int4-serving-pins` | the INT4 port's 17 serving-pin rows |
| 0023 | `kv-tier-fp8` | the persistent KV tier's fp8-capable state image and its conversation store |
| 0024 | `kv-tier-dedup` | an append keeps one state where the rewind applies, halving the write |
| 0025 | `kv-tier-pool` | a plan that leaves the prompt cache no bytes refuses the tier by name |
| 0026 | `kv-tier-full-ask` | a family that declares no snapshot slots is budgeted the whole prompt-cache ask |
| 0027 | `draft-head-format` | the drafter's recode window closes before the draft head loads; a projection in another coding stops the start by name (`DraftHeadFormat`) |
| 0028 | `draft-head-format-pins` | 0027's `cuda_mtp.zig` pin row, regenerated from the merged bytes |
| 0029 | `int4-contract-suite` | PR #4183's contract suite: the int4 experts and head through gates 1-4, the float64 reference, the allowance model and the two original controls |
| 0030 | `int4-contract-verb` | the `int4-contract` runner verb, its build step and its usage line |
| 0031 | `int4-gateup-allowance` | the tightened gate/up allowance (the sums' second count removed) and the arithmetic pinned on the host |
| 0032 | `int4-controls-allowances` | the epilogue's scalar model and three planted controls on the gate/up form, gate 4's derived margin, and `docs/int4-contract-allowances.md` |
| 0033 | `serving-pins` | the merged serving pins (`root.zig`) |
| 0034 | `cache-slots-asked` | the pool package's own named-slots test: its `named8` arm expected an asked cache beside TF_KV_SHARE as copies, contradicting the kept-pages behaviour #2987 pins; the test now pins copied 0 and the rest as kept pages, the engine untouched |
| 0035 | `int4-config-shared-width` | the int4 port splits the shared expert's width from the routed experts'; the config test's wider-shared fixture now starts from `wt.shared_w` (the value the check compares), not `wt.moe_w` |
| 0036 | `int4-test-fixtures` | the other two full-suite findings: the int4 dense dispatch is narrowed to the group sizes the kernel builds (64 or 128), and the split-lane fixture sets `shared_width`, the field the int4 port reads; both tests predate those fields |
| 0037 | `int4-split-fixture-width` | 0036's `shared_width` line lands in the split test's second fixture too: the same `Owned` built from `undefined` for the strided-ineligible arm left `shared_width` garbage and overflowed `matmulOut`'s stride cast at `cuda_split_lane_test.zig:341` |
| 0038 | `int4-lane-fixture-optionals` | the paged-prompt fixture sets `int4` and `tail` to null on both projections it builds from `Layer = undefined`; an undefined optional sent the lane into `cuda_int4.dense` (before 0036) and then the BF16-tail launch with no slice (after it) |
| 0039 | `cli-config-fixture-mode` | the serve-config test states its fixture files' mode (0644) instead of inheriting the umask: under a 002 umask `writeFile` leaves a group-writable file, and the guard correctly refuses it, failing the test before it tests anything |
| 0040 | `serving-pins` | the two rows 0035 and 0036 moved (`cuda_batch.zig`, `cuda_config.zig`), regenerated from the merged bytes with `work/DevComposition/repin.py`; the 34-patch gate's pincheck predated both |
| 0041 | `prompt-ks-tile` | the captured prompt matmul's 64-column block on the fused K-slice prompt tile (`TF_FLASHNEXT_PROMPT_KS_N=64`; `prompt_mm.py`'s `_b16mm_ks` `BLOCK_N`), banded by `TF_FLASHNEXT_PROMPT_KS_GROUP`; default off keeps the engine's 128-column tile, same sums and bits |
| 0042 | `single-slice` | a native lane's reduced fp32 slice is read alone: a tagged `tiles.Result` replaces the slice count, the dummy zero slice and its `cuMemsetD8Async` are gone, and the zero-slice module with them |
| 0043 | `round-prof` | a per-part stream-clock profiler (input, attn, readout, moe, head) per pass, behind `TF_FLASHNEXT_PROFILE`, default off |
| 0044 | `env-prompt-ks-cases` | 0041's two `.cuda` rules' `valid` cases in the environment test (0041's own gate finding) |
| 0045 | `serving-pins` | the three serving-pin rows 0042 and 0043 moved, regenerated from the merged bytes |

## The serve shape, and the env and launcher that carry it

Production's shape: `--parallel 8`, `--context 262144`, fp8 KV, the KV page pool (`TF_FLASHNEXT_KV_PAGES=4096`), the
KV tier on its own budget, and the INT4 drafter arm the int4 package measured (`TF_FLASHNEXT_MTP_WEIGHTS=mxfp8`,
`TF_FLASHNEXT_DRAFTS_GREEDY=15`, `TF_FLASHNEXT_SHARED_DRAFTS=0`, `TF_FLASHNEXT_GREEDY_WIDE=8`), with
`--prompt-cache-gib 6 --prompt-cache-disk <root> --learn-conversations --learn-gib 60 --learn-daily-gib 200
--learn-min-free-gib 20`.

The coverage gate against this tree is **green**: the four settings 0021 reads are `dev.env` rows now, each with its
read site in the register:

    python scripts/qwen38/zig/target/env/check-env-coverage.py --table <this tree>/zig/src/platform/environment.zig \
      --dev scripts/qwen38/zig/target/env/dev.env --register scripts/qwen38/zig/target/env/register.env \
      --scopes flashnext,cuda,common
    coverage: 101 settings in scope, set 101, missing 0, absent 2, annotations 101, worklist markers 0, passage-lost off

| setting | value | read site |
|---|---|---|
| `TF_FLASHNEXT_HEAD_ROW_TILES` | 2 (the engine's default is 1) | `cuda_int4.zig:274` |
| `TF_FLASHNEXT_INT4_PROMPT_GATE_UP` | 1 | `cuda_int4.zig:272` |
| `TF_FLASHNEXT_INT4_TILE` | 16 (`plan_tile`) | `cuda_int4.zig:151` |
| `TF_FLASHNEXT_INT4_PROMPT_DOWN` | 1 | `cuda_int4.zig:386` |

The register's two `retired` marks for `TF_FLASHNEXT_HEAD_ROW_TILES` and `TF_FLASHNEXT_INT4_PROMPT_GATE_UP` are gone,
and `dev.env`'s own citations pass (`dev-env: 0 setting(s) without a citation`).

`scripts/qwen38/zig/qwen6-start.sh` starts the composition's arms: `CHECKPOINT=int4`, `VISION=0` and `KV_DTYPE=fp8`
(lines 31-33), `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` (37), the KV tier's `LEARN=1` with `--learn-gib 60
--learn-daily-gib 200 --learn-min-free-gib 20 --prompt-cache-gib 6 --prompt-cache-disk /cache/kv` (42-51, forwarded at
76-81), and `PARALLEL=8`. So the INT4 route (0021), the tier (0023-0026) and the drafter's recode (0014) are live on
that boot.

What the launcher leaves at the engine's default: `TF_FLASHNEXT_DRAFT_HEAD`, which it does not set. 0027's fix is
inert at the default `affine4`; the arm that exercises it is `TF_FLASHNEXT_DRAFT_HEAD=bf16` beside
`TF_FLASHNEXT_MTP_WEIGHTS=mxfp8`, which the launcher now sets.

## Gates

Every row is the gate run's own line. The apply, fmt, pin, lean, host-suite and compile rows are the lean pass's gate
(`~/work/LeanDebt/out/gate40.log`, script `~/work/LeanDebt/gate.sh`, worktree `~/work/LeanDebt/mixhead`), run on this
package from a pristine worktree; `RECORD.md` also keeps the 34-patch gate (`~/work/DevComp/gate2.log`) and the
40-patch run (`~/work/DevCompDebug/run40.log`) that preceded it. The nvcc compile rows are that earlier gate's, since
the lean pass changes comments and pin rows only. The current verdict, at 45 patches with the OTS-34 levers, is
`RECORD.md`'s "The OTS-34 gate" table (that run was on forge, x86-64, Zig 0.17.0, no nvcc): `apply.sh: 45 patches
apply ... in order`, `pincheck.py files 170 failing 0`,
`test-cuda-host Build Summary: 440/440 steps succeeded; 7809/7853 tests passed (44 skipped)`, the aarch64
`compile-config-server` and both `compile-cuda-tests` legs rc 0, `check-patch-reverts: 45 patches, 209 findings, 209
allowed, 0 open, 0 stale`. Host: Paperclip (x86-64, 16 threads, Zig 0.17.0, nvcc 13.3.73),
under `flock ~/work/host.lock`, on a pristine `git archive` of `1ece6e6d` staged and blob-verified against
`git ls-tree`, then `apply.sh` applied. Host suites run: `test-environment-host`, `test-gradient-serving`,
`test-qwen-serving-host`, `test-flashnext-int4-host`, `test-int4-host`, `test-flashnext-draft-head-host`,
`test-prompt-cache-host`, `test-cache-store-host`, `test-learn-recovery`, `test-cuda-kept-host
test-disk-identity-host test-cuda-disk-open-host`, `test-kernel-contract`, `test-cuda-cache-budget-host`, and
`test-cuda-host`.

| step | result |
|---|---|
| staged tree against `git ls-tree` | see `RECORD.md`, Checks |
| `apply.sh --check` / `apply.sh` | see `RECORD.md` |
| `zig fmt --check build.zig zig` | rc 0 |
| lean, each tree's own checker; `lean_new.py` base against head | `168 on the base, 19 new`: every comment finding cleared; the 19 left are listed with their reasons in `CHANGES.md` section 8 (`RECORD.md` has the pair) |
| `pincheck.py` | `files 170 failing 0` |
| host suites (the list in `RECORD.md`) | rc 0 |
| `zig build compile-config-server -Dtarget=aarch64-linux-gnu` | rc 0 |
| `zig build compile-cuda-tests`, `-Dtarget=aarch64-linux-gnu` | rc 0 |
| `zig build -Dnvcc=... compile-cuda-tests` native | rc 0, 969 s |
| the same, `-Dtarget=aarch64-linux-gnu` | rc 0, 945 s |
| `zig build -Dfixed-cpu test-cuda-host` | **rc 0 at 40 patches**: `Build Summary: 440/440 steps succeeded; 3862/3894 tests passed (32 skipped)`, no `error:` line. The server binary ran `1668 pass, 15 skip (1683 total)` (the failing run read `1667 pass, 15 skip, 1 fail (1683 total)`, the one test being the serve-config case 0039 fixes). At 36 patches the same step read `4179/4215 tests passed (33 skipped, 2 failed, 1 crashed)`; those three failures are the ones 0037-0039 fix, with the stacks in `RECORD.md` |

## 0041: the prompt-matmul lever and its A/B plan

`TF_FLASHNEXT_PROMPT_KS_N` (default 0) turns the engine's prompt tile from its 128-column form to the captured prompt
matmul's geometry: one fused K-slice program a (128-row, 64-column) tile, the halves of a 128-column tile in separate
programs, with `TF_FLASHNEXT_PROMPT_KS_GROUP` (default 0: the engine's own sweep) pinning the band. The sums and bits
are unchanged (the same K16 MMA chain, an accumulator from zero per slice, the slice totals added in slice order), so
the lever is output-neutral and its value is speed at cold prefill. The mechanism map, the three tile constants that
differ from the captured kernel and the route decision are `docs/receipts/PrefillKernelPort/MECHANISM.md`.

The A/B plan for the next free GPU window is `docs/receipts/PrefillKernelPort/AB-PLAN.md`: cells at cold TTFT 8k and
32k, C=1 and C=8, plus decode at 1, 2, 4, 6 and 8 streams, the lever on against off inside the dev engine with
replies hashed, and the exact comparison that confirms or refutes the `+0.31 s` (8k) and `+1.31 s` (32k) expectation
from `docs/receipts/ParityGap/RESULTS.md` ("A2").

## 0042-0045: the single-slice lane and the per-part profiler (OTS-34)

0005's `matmul` returned a slice count, and for a native projection at `sk > 1` it wrote a dummy second fp32 slice of
zeros with `cuMemsetD8Async` and returned 2, so the caller's fp32 sum was `x + 0.0` and kept the old clears' bits
(`-0` to `+0`). At 32k prefill that is about 30 GiB of traffic (48 layers x 32,768 rows x 2,560 columns x 4 B, written
then read back). 0042 replaces the count with `tiles.Result` (`.rows`, `.reduced`, `.slices(n)`) and `tiles.count`;
the native `sk > 1` branch returns `.reduced` with no memset, and `hcWriteback`/`sumSlices` read the one slice.
`cuda_zero_slice.zig`, its test, `part_zero`, `zero_slices` and the `zs.*` calls go with it: the module existed only
to skip that memset by reading the pre-zeroed second slice, and there is nothing left to skip. `cuda_single_slice_test.zig`
states the contract, including the one bit-level difference (a negative zero stays `-0` instead of becoming `+0`).

0043 adds `cuda_round_prof.zig`: a `Part` enum (input, attn, readout, moe, head), a `Times` accumulator, and a `Prof`
that records timing events on the pass's stream and prints one line a round plus a totals line at release. It is behind
`TF_FLASHNEXT_PROFILE`, default off: with it off no event is created, no mark runs, and the pass is byte-identical. With
it on, `forwardGraph` and `round_graph` stand down so the marks land on the chunk's own launches. The tests pin the
part sums, the shares summing to 1, the totals across rounds and the silence of a round with no marks.

0044 is 0041's gate finding: 0041 added `TF_FLASHNEXT_PROMPT_KS_N` and `TF_FLASHNEXT_PROMPT_KS_GROUP` as `.cuda` rules
with no `valid` case, and `test-environment-host` failed on the rule that had none. 0045 regenerates the three serving
pin rows 0042 and 0043 moved (`cuda_batch.zig`, `cuda_batch_state.zig`, `cuda_prompt.zig`).

The A/B plan for the next GPU window: cold TTFT at 8k and 32k, C=1 and C=8, and decode at 1, 2, 4, 6 and 8 streams,
0042 on against off inside this engine with replies hashed (golden 6/6), interleaved arms and a fresh boot a level;
0043 is the instrument that reads the same window's per-part split, so the two run together. The plan's estimate is
+2.0-3.5% cold prefill and +0.8-1.5% decode; nothing is claimed until that window runs.

## What this package does not do

- It adds one engine line of its own (0001-0026), one new lever of its own (0041's prompt tile) and the OTS-34 pair
  (0042's single slice, 0043's profiler): 0001-0026 are
  their sources' lines, with only the comment condensing and the five pin rows `CHANGES.md` section 8 lists, 0027 and
  0028 are the
  draft-head pair with the one hunk re-cut and the one pin row regenerated, 0029-0032 are PR #4183's contract suite
  and the tolerance branch's three commits, ported with the adaptations `CHANGES.md` lists, 0033 is the merged pin row,
  0036 narrows the int4 dense dispatch to the group sizes `fn_int4.cu` builds, and 0034, 0035, 0037, 0038 and 0039
  correct the source tests the full-suite gate proved stale (the pool's named-slots expectation, the int4 shared-width
  fixture, the split test's second `Owned`, the paged-prompt fixture's optionals and the serve-config fixture's file
  modes); 0040 re-pins the two serving rows 0035 and 0036 moved, and 0045 the three 0042 and 0043 moved.
- No device result is claimed for this composition. The contract suite's device receipt belongs to the tolerance
  branch's head; the suite runs here on the host (`test-int4-host`, `test-kernel-contract`) and its kernels are the same
  groups-of-128 symbols the branch proved. 0042's speed and 0043's attribution are host-gated only; both wait for the
  next GPU window (`AB-PLAN.md` and the section above).
- It does not close the INT4 package's gap against the maintainer's steps on issue #3368, the tier's design items 8
  to 10 (staging ring, store pin, block-name lineage), or the env and launcher gaps above.
