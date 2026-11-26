# TensorFold main `1ece6e6db` + r5-dev: the single dev engine

The composition of every measured candidate on the r5 base: the twenty core levers, the INT4 port with its serving
pins, the persistent KV tier with the pool's cache refusal and the whole-ask budget, the bf16 draft-head fix, the
int4 contract suite with the tolerance branch's allowance, controls and gate-4 margin, the asked-cache split the
composed gate forced, the prompt K-slice tile, and the direct int4 draft head with the loader's packers. One directory,
one series, unique numbers, and the tree a device build reads when it applies a patch directory in glob order.

    ./apply.sh --check TREE     # all 43 apply in order, nothing written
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
| 0042 | `draft-head-int4` | the draft head's rows gathered straight from the checkpoint's GPTQ `lm_head` into one int4 matrix and drafted on `fn_int4.cu`'s dense kernels (`TF_FLASHNEXT_DRAFT_HEAD=int4`; `affine4` stays the default, `bf16` the exact rows), and the INT4 experts packed on a worker pool a staged chunk at a time |
| 0043 | `draft-head-int4-pins` | 0042's two `gradient-serving.tsv` rows (`cuda_mtp_load.zig`, `cuda_mtp_draft.zig`), regenerated from the merged bytes |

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
    coverage: 99 settings in scope, set 99, missing 0, absent 2, annotations 6, worklist markers 0, passage-lost off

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
inert at the default `affine4`; the arms that exercise it are `TF_FLASHNEXT_DRAFT_HEAD=bf16` beside
`TF_FLASHNEXT_MTP_WEIGHTS=mxfp8`, which the launcher now sets, and 0042's `int4`.

## Gates

Every row is the gate run's own line. The apply, fmt, pin, lean, host-suite and compile rows are the lean pass's gate
(`~/work/LeanDebt/out/gate40.log`, script `~/work/LeanDebt/gate.sh`, worktree `~/work/LeanDebt/mixhead`), run on this
package from a pristine worktree; `RECORD.md` also keeps the 34-patch gate (`~/work/DevComp/gate2.log`) and the
40-patch run (`~/work/DevCompDebug/run40.log`) that preceded it. The nvcc compile rows are that earlier gate's, since
the lean pass changes comments and pin rows only. Host: Paperclip (x86-64, 16 threads, Zig 0.17.0, nvcc 13.3.73),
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
| `scripts/check-patch-reverts.py` | `43 patches, 152 findings, 152 allowed, 0 open, 0 stale`; 0042's 25 are its rewrite of 0021's expert loop and matrix line, 0007's reader line and the two step registrations (`CHANGES.md` section 9) |
| 0042-0043's own gate | see "0042-0043's gate" below |

## 0042-0043's gate

Their own run, same host and lock (`~/work/Ots38/out/gate45.log`, script `~/work/Ots38/gate45.sh`, worktree
`~/work/Ots38/gate`), on a pristine worktree at `1ece6e6d` with `apply.sh` applied (43 patches, 161 files in
`git status --porcelain`):

| step | line |
|---|---|
| the worktree's HEAD and cleanliness | `tree HEAD 1ece6e6dbbc073582d50738ce8e73e3c3261a73b clean=yes` |
| `apply.sh --check .` | `apply.sh: 43 patches apply on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b in order (nothing written)` |
| `apply.sh .` | `apply.sh: 43 patches applied on 1ece6e6dbbc073582d50738ce8e73e3c3261a73b` |
| `git diff --check`, `zig fmt --check build.zig zig` | rc 0, no output |
| `cuda_common_check.py` / `cuda_fragment_check.py` | `cuda common: 55 local copies, 0 violations` / `cuda fragments: 2 fragments, 16 includes, 0 misses` |
| `pincheck.py` | `files 170 failing 0` |
| lean pair | `lean: 192 problems, 168 on the base, 24 new` |
| `test-gradient-serving` | rc 0 — the pin test, which read `serving source changed: cuda_mtp_draft.zig` until 0043 carried the row |
| the host suites (the list above) | every `GATE ... rc=0`; `test-environment-host` is the one the 41-patch tree failed |
| `compile-config-server -Dtarget=aarch64-linux-gnu` | rc 0 |
| `compile-cuda-tests`, native and `-Dtarget=aarch64-linux-gnu` | rc 0 |

The new tests were shown failing as planted on the working tree before this run (word shuffle dropped, tile predicate
forced to 1, `int4` removed from the parser: each `rc=1`), then green. The padding pair was shown failing the same way:
with `padCols` returning the raw list (the first cut's behaviour) the three production-shaped cases read
`error.BadSlice` and failed, `57/60`; with the padding in place the same steps read `60/60`.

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

## 0042: the direct int4 draft head, and the loader's packers

`TF_FLASHNEXT_DRAFT_HEAD=int4` makes the drafter's head the checkpoint's own rows: the 79,591 draft columns are
gathered straight out of `language_model.lm_head`'s GPTQ `qweight` and `scales` into one packed int4 matrix
(`cuda_int4_gather.zig`, the kernel's own `[n/8][k/gs][32][gs/32]` word order for an arbitrary column list) and
drafted through `fn_int4.cu`'s dense kernels, the path `TF_FLASHNEXT_HEAD_ROW_TILES=2` arms for calls past 16 rows.
The default stays `affine4` (dequantize the rows to bf16, re-quantize to group-32 affine) and `bf16` keeps the exact
rows, so one binary carries all three arms of the A/B. A checkpoint whose `lm_head` is not GPTQ refuses `int4` by name
(`DraftHeadNotInt4`).

79,591 is not whole n8 tiles (its remainder is 7), and `fn_int4.cu` reads and writes a tile of eight columns at a
time. So the gather pads the column list to 79,592 with the last id repeated: the packed words and scales cover the
padded tiles, and the matrix's own `n` stays the logical 79,591. A call runs the kernel over the padded tiles into a
staging buffer (`rows` of the load's window at most, 7.6 MiB at 48 rows) and copies the logical columns out, so the
output rows keep their 79,591 stride and the pad column's score never reaches a draft. `affine4` and `bf16` see none
of this: they gather the same ids by the same code as before, byte for byte.

The gather is what the old path approximates: a column's words and scales are the checkpoint's own, so a draft row's
scores are the GPTQ row's rather than a group-32 re-coding of its dequantized copy. A draft is a proposal the verify
forward checks, so the `int4` arm cannot change a reply's tokens; the rounds it takes are what the A/B measures.

`cuda_int4_load.zig`'s expert loader packs a layer on `packers()` workers (one a core, up to eight) a staged chunk of
16 experts at a time, and uploads four buffers a chunk instead of four an expert. The repacked bytes are the same
words and scales in the same order, so no kernel, no reply and no pin row moves; the load's wall time is the boot half
of the lever.

The host tests: `test-flashnext-int4-host` runs the four `draft head gather:` cases (a gathered column decodes to the
checkpoint's row at every input; a production-shaped 79,591-id list pads to 79,592 with its logical count kept; a
23-id list packs whole tiles and decodes to the checkpoint's rows with the pad column the last id repeated; a column
past the head's rows and a partial tile are refused by the packer) and the `head row tiles:` case, and
`test-flashnext-draft-head-host` runs `draft head rows:` for the three selectable codings and the refusal of another.
Each fails as planted (the word shuffle dropped, the padding dropped, the tile predicate forced to 1, the `int4` value
removed from the parser) and passes on the patch.

The A/B plan for the next free GPU window: the dev engine booted with `TF_FLASHNEXT_DRAFT_HEAD=affine4` against
`int4`, `bf16` as the exact control, decode at 1, 2, 4, 6 and 8 streams with replies hashed, the boot time from the
load's own log lines, and the drafter's acceptance rate per arm.

## What this package does not do

- It adds two engine lines of its own (0001-0026) and two new levers of its own (0041's prompt tile and 0042's draft
  head with the loader's packers): 0001-0026 are
  their sources' lines, with only the comment condensing and the five pin rows `CHANGES.md` section 8 lists, 0027 and
  0028 are the
  draft-head pair with the one hunk re-cut and the one pin row regenerated, 0029-0032 are PR #4183's contract suite
  and the tolerance branch's three commits, ported with the adaptations `CHANGES.md` lists, 0033 is the merged pin row,
  0036 narrows the int4 dense dispatch to the group sizes `fn_int4.cu` builds, and 0034, 0035, 0037, 0038 and 0039
  correct the source tests the full-suite gate proved stale (the pool's named-slots expectation, the int4 shared-width
  fixture, the split test's second `Owned`, the paged-prompt fixture's optionals and the serve-config fixture's file
  modes); 0040 re-pins the two serving rows 0035 and 0036 moved, and 0043 re-pins the two rows 0042 moved. 0042 also
  completes the environment test's valid list for 0041's two `cuda` rows, which the 41-patch gate proved missing.
- No device result is claimed for this composition. The contract suite's device receipt belongs to the tolerance
  branch's head; the suite runs here on the host (`test-int4-host`, `test-kernel-contract`) and its kernels are the same
  groups-of-128 symbols the branch proved.
- It does not close the INT4 package's gap against the maintainer's steps on issue #3368, the tier's design items 8
  to 10 (staging ring, store pin, block-name lineage), or the env and launcher gaps above.
