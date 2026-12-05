# OTS-777: kernel contract on sm_121-only images

`tf-cuda-test kernel-contract-limits /opt/tensorfold/fatbin` could not return rc 0 on a GB10 image from
current `main`. Four defects, all inherited (not caused by OTS-549). This receipt is the repair and its
evidence.

- **Engine base:** TensorFold `b25ea98de` (r5-dev composition, 46 patches), serving tree **`b0788e6f`**
  — reproduced byte-exactly here, so every record below is the one the leg 9 image measured.
- **Patch:** seated as `patches/main-b25ea98de-r5-dev/0060-contract-sm121-records.patch` (cut as `0056` on the
  OTS-549 tree; renumbered at review because OTS-549 already holds 0056/0057/0059). Byte-identical to the cut. On
  the OTS-549 composition it gives tree **`e7177442`**; on `main`'s 43-patch package it gives **`7f647fe3`**.
- **Compiler:** nvcc **13.3.73** (`/usr/local/cuda-13.3/bin/nvcc` on adams-wsl), the same release the
  leg 9 image was built with.

## 1. The 34 stale sm_121 records: measured, not carried forward

`registry.usageFor(r, 13.3)` had no 13.3 receipt for these launches, so it fell back to the 13.0 rows and
every one printed `(record stale)`. 25 reach `measurements/pending_133.zig` (13.2-and-later pending) and 9
are read through the 13.3 override set; both files now carry the measured rows.

Method, and why the numbers are trustworthy:

1. Each of the five images (`qmmf`, `nvfp4_experts_tile`, `flashnext_batch`, `flashnext_mtp`,
   `qwen_vision`) was rebuilt from tree `b0788e6f` with nvcc 13.3.73 and **that image's own flags** from
   `zig/build/cuda_kernels.zig` (qmmf `-O3`; `flashnext_batch`/`qwen_vision` `-O3 --fmad=false`), one
   `-gencode` per recorded target, and the plain `sm_120`/`sm_121` profile these units take (not `a`).
2. Registers, static shared bytes and `__launch_bounds__` were read with the repository's own reader
   (`zig/src/core/contract/cubin.zig`), so `static` carries the sm_120+ 1 KiB reserved-shared subtraction
   exactly as the tool does it.
3. **Validation:** the sm_121 column of this compile reproduces the leg 9 log's `RECORD` value on **34 of
   34** names. A method that reproduces the artifact it is repairing is the only reason to trust the other
   four columns.
4. `registry.usageFor(r, 13.3)` after the change returns the measured rows on **34 of 34** names (checked by
   running the registry itself, not by reading the patch).

Rows whose `min_sm` is above a target stay zero there, matching how every other record in these files is
written (e.g. the prompt tiles are sm_120+ only).

## 2. The `FileNotFound`: it was `h3`, not `contract_controls`

The thread blamed `contract_controls.fatbin`. The log says otherwise, and the difference matters.

- `registry.all_cuda` holds **1,966** records. The log processed exactly **243** (`243 PASS` + `243 RECORD`)
  and then ended in `FAIL kernel-contract-limits: FileNotFound`.
- `h3 h3_norm` is record **index 243** of `all_cuda` — the first record of `joins.cuda_after`.
- `h3.fatbin` is built as a separate image (`zig/build/cuda.zig`) and installed **only** by
  `kernel-contract-fatbins`. An image build runs `fatbins install native`, which never installed it. So
  `fatbins()` opened `DIR/h3.fatbin`, the read failed, and the error propagated out of the whole loop.

**That one absent file hid the remaining 1,723 records**, including every kv8 record (indices 1120–1313).

Of the 165 images the contract iterates, **36 are not installed by `fatbins`**: `h3`, `h3_image_decoder`,
`h3_image_prompt`, `contract_controls`, and the 32-image DeepSeek-V4.1 family.

Two changes, both in this patch:

- **`fatbins` now installs the four contract images** it builds (`zig/build/cuda.zig`), so an image build
  carries them. Verified: `fatbins` rc 0, **340/340 steps**, and all four land in `fatbin/`
  (`contract_controls.fatbin`, `h3.fatbin`, `h3_image_decoder.fatbin`, `h3_image_prompt.fatbin`).
- **An absent image is now that record's problem, not the run's end** (`contract_limits.zig`). It prints
  `FAIL … is absent` and keeps auditing, so one missing fatbin can never hide the rest again.

The 32 `dsv41` images are built by a separate opt-in step (`-Ddsv41-nvcc`), not by `fatbins`. Rather than
silently skipping them, the command takes an explicit third argument naming an out-of-scope family; each
skipped record prints `N/A … the caller declared the <family> family out of scope`, and the run ends with
`INFO limits: N records skipped, their images declared out of scope: <list>`. An image that is absent and
**not** declared still fails the cell.

## 3. The SM filter

`contract_limits.fatbins()` always iterated `limits.sms`, so an sm_121-only image reported **853**
`holds no sm_80/86/89/120 image` FAILs. It now takes an optional SMS argument
(`kernel-contract-limits DIR [SMS] [ABSENT]`): `121` or `120,121` narrows the audit to those targets.

- An unknown, duplicate or non-numeric target is refused (`error.UnknownSm`, `error.DuplicateSm`,
  `error.InvalidSm`) rather than dropped.
- **A narrowed run says so**: its summary line reads `… fits sm_121 only (narrowed audit: sms=121) …`, so a
  restricted audit can never read as a full one.
- With no argument the behaviour is unchanged: every recorded target, every control red.

## 4. Which pending record files were never checked

Answered by §2: the run aborted at `h3`, record 243, so **nothing after it was ever audited**. That is not
specific to one file — it is every record from 243 to 1,965. The `flashnext_kv8_pending.zig` records the
issue names (`fn_attn_chunks_kv8_paged`, `fn_attn_fused_kv8_paged`, `fn_attn_chunks_ahead_kv8` and its paged
twin) are indices **1304–1313**, i.e. 1,061 records past the abort point. `grep kv8 contract-limits-leg9.log`
returns 0 lines for exactly that reason, not because the registry omits them.

With the fix, no undeclared image is absent from the built `fatbin/` and the walk reaches all 1,966 records,
so the kv8 rows are audited. (This is a host-side proof over the built prefix; the GPU receipt is the leg
that re-runs the cell.)

## Gates (ran on adams-wsl, tree `b0788e6f` + this patch)

| gate | result |
|---|---|
| `zig build test-kernel-contract --summary all` | rc 0, **46/46 steps, 281/281 tests** |
| `zig build -Dnvcc=…/cuda-13.3 compile-cuda-tests --summary all` | rc 0, **210/210 steps** |
| `zig build -Dnvcc=…/cuda-13.3 fatbins --summary all` | rc 0, **340/340 steps**; 168 fatbins incl. all four contract images |
| `zig fmt --check` on all 9 touched files | clean |
| baseline (`b0788e6f` unpatched) for comparison | 46/46 steps, 281/281 tests |

`test-kernel-contract` passes 281/281 both before and after, so the five record tests that pinned the old
"later compilers pending" contract were updated in the same patch to assert the measured 13.3 rows.

## Controls (the "Done when" clause)

Three mutants, each killed:

| mutant | killed by |
|---|---|
| `scope("")` returns a single-SM scope | 2 of 3 new `contract_limits` tests fail |
| `Absent.allows` becomes a prefix match (declares more than it should) | `absent families:` test fails |
| a 13.3 receipt planted at 55 registers where the cubin says 56 | `usageFor(13.3)` returns 55, so the tool prints `(record stale)` and counts a problem |

The third is the "a planted stale record must still fail" clause: staleness detection is untouched, so a
wrong record still reddens the cell.

## Not done here

The GPU receipt for this cell belongs to the leg that re-runs it on a GB10 (`CELLS=exact` on
`a583f124` with `SKIP_BUILD=1`), which is the MD's booking, not this host task. Nothing here claims a
device run.
