# OTS-730: PR #9 FP8G prompt tiles (fix variant) re-seated on the dev composition, and the spark6 RETEST spec

Package: `upstream/tensorfold-qmmf-fp8g-fix-b25/` (its `RECORD.md` has the conflict resolutions). Tree: `apply.sh`
on pristine `b25ea98de` gives `4e87f534f06dacecdb59c52f1423f6ed941408a8` (composition tree `e7effa80` + 2 patches).
That tree differs from the spark6-qualified `26d0cb3a7a7ce879c8dfd1a0e5404ca1db4bfb7b` only in
`zig/tests/cuda/contract_lane_half.zig` (the contract crash fix below); the engine sources are identical.
Host only; nothing ran on spark6.

## Why a retest (OTS-726 Stage 4a)
OTS-341 W6 closed PR #9 NEUTRAL at 6 boots an arm: engagement proven (960 mode-3 instances on fix, 0 on control),
goldens 6/6, every point estimate positive (+7.5% prefill at 1k, +3.2% at 8k), p 0.24/0.33. Inside the noise band
that is *level*, not a refutation, and the test was underpowered for the effect it hinted at.

## Host gates (forge, 2026-12-04)
| gate | result |
|---|---|
| `apply.sh --check` on pristine `b25ea98de` | 43 + 2 patches apply; `apply.sh` reproduces tree `26d0cb3a` |
| `zig fmt --check` (touched `.zig`) | rc 0 |
| `zig build -Dfixed-cpu test-cuda-host check-native-cuda-host test-kernel-contract` | rc 0 on tree `26d0cb3a` (forge, 2026-12-05, zig 0.17.0, nvcc 13.3; `TMPDIR` and zig caches pinned under scratch). The first full run on `5d32de72` (578/584 steps) found two prompt-tile tests still on the eight-int layout; both fixed in `6c42c2051d` |
| nvcc 13.3 `qmmf.cu` sm_121a, composition vs package | 160/160 base functions byte-identical SASS and `-res-usage`; +8 new (FP8G fused 62/79 regs, wide 176, fused64 158) |
| `check-patch-reverts.py upstream/tensorfold-qmmf-fp8g-fix-b25` | 2 patches, 6 findings, 6 allowed, 0 open, 0 stale |
| `check-patch-packages.sh` | CLEAN |
| `check-python.sh` | CLEAN |
| `check-env-coverage.py --table <26d0cb3a>/zig/src/platform/environment.zig --scopes flashnext,cuda,common` | 130 in scope, set 130, missing 0 |
| `check-register-evidence.py` / `check-dev-env.py` / `check-knob-cites.py` | 0 problems / 0 uncited / 0 off-row |
| `check-launcher-sync.py --check-local` / `check-launcher-contract.py` | 0 drifted / 0 problems |

Arm A is untouched by construction: with both switches at 0 every dispatch is the composition's, and the base
kernels' SASS is identical.

## Leg spec (written before any row exists)
- **Box:** spark6, INT4-AutoRound (production checkpoint). Booked by the MD on OTS-391; takes Qwen production down.
- **Image:** one image built from tree `26d0cb3a` (both arms; the switches are env-only).
- **Arms:** A = `dev.env` as on this branch (`TF_FLASHNEXT_FUSED_SPLIT=0`, `TF_QMMF_FP8G_PROMPT=0`, `TF_QMMF_LDO=1`).
  B = A + `TF_FLASHNEXT_FUSED_SPLIT=1` + `TF_QMMF_FP8G_PROMPT=1` (PR #9's fix bundle, as OTS-341 W6 ran it).
- **Order:** 12 boots an arm in ABBA blocks (6 blocks, 24 boots).
- **Cells:** cold prefill TTFT at 1k/8k/32k (median of 3 a boot), decode at C = 1/2/4/6/8, golden 6/6 a boot.
- **Engagement (fail the leg if any is missing):**
  - nsys census on the first boot of each arm: on B, `qmmf_kernel<3,128,128,…>` (wide) + `qmmf_prompt64_fp8g_kernel`
    (fused64) + FP8G fused 16/32-row (`qmmf_kernel<3,16|32,64,…,FUSE=1>`) counts > 0; on A all three 0.
  - Boot log on B: no `TF_QMMF_FP8G_PROMPT=1: … keep the plain tiles` warning (a warning means a tile was refused).
  - `docker inspect` env diff between arms shows exactly the two switches (`rigmark_meta.py` records only
    `TF_FLASHNEXT_*` / `TENSORFOLD_*`, so read `TF_QMMF_FP8G_PROMPT` from the container env, not from meta).
  - **Expect fewer than W6's 960 mode-3 instances:** `dev.env` now sets `TF_QMMF_LDO=1`, so a mixed projection's
    block-FP8 head at SK 1 goes through `matmulInto`'s strided plain tile and never reaches the prompt tiles
    (by design: `docs/environment.md`). Report the B count beside W6's; a count of 0 is an engagement failure.
- **Pass rule:** KEEP if a prefill cell is faster beyond A's 12-boot band (max-min over mean), or a paired-boot interval
  excludes 0, with no cell slower beyond A's band and goldens exact on every boot. Otherwise the drop stands, now
  as a powered null.
- **Attribution if KEEP:** B carries two levers. Before the patch joins the composition, one more 4-boot ABBA with
  C = A + `TF_FLASHNEXT_FUSED_SPLIT=1` alone (or B − FUSED_SPLIT) decides which switch earns the win; a fused-split
  only win joins as 0001 alone.
- **Before the contract gates on device:** `tf-cuda-test kernel-contract-limits` re-derives the non-sm_121 columns of
  the eight new records (the sm_121 ones match this tree's nvcc 13.3 compile).

## Spark6 leg (OTS-765, 2026-12-05 14:11-17:13Z, tree `26d0cb3a`, image `tensorfold-qwen38:ots765-fp8g`)
24 boots, ABBA x6, 12 an arm. Engagement passed on B: wide 60, fused64 720, FP8G fused decode tiles 57,024; 0 on A;
no plain-tiles warnings; env diff is exactly the two switches. Goldens 6/6 on all 24 boots; 84 decode reply slots,
A-vs-B 0 differ.

| cell | A | B | B vs A | A band | paired, 6 blocks |
|---|---|---|---|---|---|
| 1k cold TTFT s | 0.5799 | 0.5702 | -1.7% | 18.9% | [-11.2%, +7.9%] |
| 8k cold TTFT s | 3.8816 | 3.7826 | -2.6% | 22.0% | [-8.9%, +3.8%] |
| 32k cold TTFT s | 17.350 | 17.280 | -0.4% | 9.9% | [-2.3%, +1.5%] |
| C=1 prose tok/s | 64.14 | 65.29 | +1.8% | 3.7% | excludes 0 |
| C=8 prose tok/s | 210.8 | 212.5 | +0.8% | 1.9% | excludes 0 |
| C=8 code tok/s | 333.8 | 339.9 | +1.8% | 1.2% | excludes 0 |

**Verdict (Senior, 2026-12-05).**
- **0002 prompt tiles: DROP stands.** No prefill cell beats A's band or has a paired interval clear of 0, and none is
  slower. 32k is a powered null (band 9.9%, paired [-2.3%, +1.5%]). 1k and 8k cannot resolve a 3% effect with this
  TTFT instrument (A's own spread is 19-22%); another boot count will not fix that, so no further prefill retest.
- **Decode: RETEST of 0001 alone.** B is faster on 12 of 18 decode cells by 0.7-1.8%, each with a paired interval
  clear of 0, exact. The prompt tiles do not run at decode; the FP8G fused decode tiles (0001, `FUSED_SPLIT=1`) do.
  Under "every exact win ships", that is worth attributing: arm C = A + `TF_FLASHNEXT_FUSED_SPLIT=1` alone, on the same
  image, 4 ABBA blocks (8 boots an arm), decode cells C=1/2/4/6/8 prose and code plus cold 32k and goldens.
  Pass: C's decode cells reproduce B's direction with paired intervals clear of 0 on at least the cells B won, no cell
  slower beyond A's band, goldens exact. Then 0001 joins the composition with `TF_FLASHNEXT_FUSED_SPLIT=1` promoted in
  `dev.env` (PROMOTION-RULES), and 0002 retires.
- **On-device `kernel-contract` SIGSEGV after `repeat cuda FP8G lane split-K calls on the fused form`: our test, fixed.**
  The next gate (`shapes`) steps k by 64 (64, 448, 576); the FP8G fixture sized and indexed its 128x128 block scales
  with `k / 128`, so k = 64 had no scales and the release build read past them. It now uses whole blocks
  (`(k + 127) / 128`, `fp8.packScales`' own `kb`). The kernel and the dispatch were not involved. Re-run the contract on
  the new tree's test binary in the arm-C window, plus `kernel-contract-limits` from a five-SM build for the non-sm_121
  columns.

## Arm C (OTS-817, 2026-12-06 12:39-15:56Z, tree `4e87f534`, same image)
14 of 16 boots (driver time cut): 3 full ABBA blocks + A C. C = A + `TF_FLASHNEXT_FUSED_SPLIT=1` alone.
Engagement: FP8G FUSE=1 launches 57,024 on C (54,576 at decode), 0 on A; wide and fused64 0 on both. Goldens 6/6
on all 14 boots; 84 reply slots, A-vs-C 0 differ. C is faster at the point estimate on all 10 decode cells
(+0.30% to +1.68%), none slower than A's band. Paired intervals (3 blocks) clear of 0 on C=2 prose, C=6 prose,
C=6 code (+1.66%, beyond A's 1.31% band) and C=8 code (+1.68%, beyond A's 1.03% band). Cold 32k level.

`kernel-contract` on the five-SM `tf-cuda-test` built from `4e87f534`: 1008 kernels, 1005 pass, 661/661 controls red.
The k = 64 SIGSEGV is gone. Both FP8G fused entries pass nonfinite, repeat, shapes (16 shapes bit-equal to the
cluster kernel) and sums, and both FP8G fused controls are red at shapes. The 3 gate failures are other families:
GLM wide expert fact down (`sums`, its test simulates no sums) and the inkling2 Router (`nonfinite`, `shapes`).
`kernel-contract-limits`: all 8 new records are `record current` on every column (FP8G fused 110/110/110/62/62 and
123/123/123/79/79; wide 176 and fused64 158 on sm_120/121, `below_minimum` on sm_80/86/89 by `min_sm`).

**Verdict (Senior, 2026-12-06): 0001 KEEP, 0002 RETIRED.** Two independent legs agree in direction on every decode cell
(B: 12 of 14 decode rows clear of 0; C: 10 of 10 faster, 4 clear of 0, 2 beyond A's band), both exact, nothing slower,
and the prompt tiles are not what earns it (C carries the gain without them). That is an exact decode win of about
1-1.7% at C >= 6, so under "every exact win ships" 0001 joins the composition with `TF_FLASHNEXT_FUSED_SPLIT=1`
promoted in `dev.env`. 0002 retires: prefill null at 32k, unresolvable at 1k/8k with this instrument.

**Joining steps (resume point; parked under OTS-984 until the Claude Max reset):**
1. Branch from current `main`. `0001-qmmf-fp8g-fused-split.patch` becomes the next free composition number on
   `patches/main-b25ea98de-r5-dev` (after 0055 unless something has landed), with SHA256SUMS, a RECORD section and
   REVERTS.allow rows (the three 0001 rows in this package's allow file).
2. Confirm the composition's changes since `e7effa80` (0004, 0053 on `main` at 2026-12-06) touch none of 0001's
   files, so the spark6 receipts carry over to the joined tree.
3. `dev.env`: `TF_FLASHNEXT_FUSED_SPLIT=1` with this receipt as evidence; `register.env` verdict `measured`; drop the
   `TF_QMMF_FP8G_PROMPT` rows (0002 retires). Check the launcher and forwarding drivers (PROMOTION-RULES).
4. Host gates on the exact joined tree: `-Dfixed-cpu test-cuda-host check-native-cuda-host test-kernel-contract`,
   with `TMPDIR` and the zig caches pinned under scratch; plus apply.sh, reverts, packages, env coverage, register,
   launcher sync and contract, and the receipt index.
5. Merge to `main`, then delete `feat/ots730-fp8g-fix-b25`, recording its SHA in the RECORD.

## Join onto the live composition (2026-12-12): 0064 on `patches/main-5db64b793e-r5-dev`
`main` serves the 5db package (OTS-488), not b25, so 0001 was re-cut there as `0064` (branch
`agent/senior/ots730-join-5db`). The re-cut follows upstream #5263's FP4 pattern (`fuse_s_fp8g` beside `fuse_s_fp4`)
rather than re-indexing `fuse_s`, so #5263's FP4 fused-split and 0041/0057's prompt tiles are untouched. Arm A on 5db:
190/190 base `qmmf` functions SASS-identical at sm_121a. Tree `3e2b4c38`. The b25 receipts above do not carry over
as-is (5 of 0001's 7 files differ on 5db); a confirmation leg on 5db (A = `main`, C = + 0064 with
`TF_FLASHNEXT_FUSED_SPLIT=1`, 4 ABBA blocks, decode cells, cold 32k, goldens, nsys FUSE=1 census) gates the merge.

## 5db confirmation, OTS-1508 attempt 2 (2026-12-13): FAIL at kernel-contract, no A/C measurement

**Tested source:** `agent/senior/ots730-join-5db` @ `63fd1980cfac37d921b50dde4ff06a7604a9602b`.
The 48-patch package on pristine `5db64b793e9f31a7f2e9b28a057bda76ea2aee82` produced tree
`3e2b4c388c937ecbb8427511bd5d778fb59b17ee`. One arm64/linux image served both intended arms:
`tensorfold-qwen38:ots1508-3e2b4c38`, config id
`sha256:ca3c671b1bfa0087c94ce45730bce1b4c211870d632132c76fd0d44b9878a009`.
Its 71 ordered diff_ids hash to `8fd21a69157192587629686f17ae91fc471916402ff7ad2ed79b69b8a2617458`.
The staged tar sha256 was `ea0525be400faebde5a20756a4d59c40b9665e656324ec7b8da7c3d04718c1d1`.
The pre-load config-blob and post-load config/diff_ids gates both passed on spark6.

Chain start was 12:48:33Z and the guarded window opened at 12:50:28Z. `tf-cuda-test kernel-contract`
started at 12:50:40Z and finished at 15:07:26Z with rc 1. The driver stopped before the nsys template
boots and all 16 measured boots, as required by the contract gate.

### Raw contract result

`out/step0/kernel-contract.log` sha256 `757eecf1235fc7eab1b623238b112cfacdfb79d9a784cdca2dbea0d4c0f04892`:

```text
SUMMARY 1578 kernels: 1574 pass gates 1-4, 4 fail, 18 known findings; 1083 controls: 1081 red as planted, 2 missed; 1241 limit problems
FAIL kernel-contract: 4 gate failures, 2 controls missed, 1241 limit problems
FAIL kernel-contract: TestFailed
```

The FP8G fused-split target itself passed: all eight FP8G gate rows passed, and both FP8G fused controls
were red at shapes as planted. The generalized checker also found all eight BF16 and all eight MXFP8
fused gates passing (`kinds=BF16,FP8G,MXFP8 fused_gates=24/24 fp8g_controls=2/2`).

The abort came from the block-FP8 prompt-tile cases. Both tile forms and both output types failed every
one of the four gates with `PromptTileNotLoaded` (16 gate rows total):

| case | nonfinite | repeat | shapes | sums |
|---|---|---|---|---|
| wide 128x128, bf16 out | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` |
| wide 128x128, fp32 out | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` |
| fused, 2 stages, bf16 out | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` |
| fused, 2 stages, fp32 out | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` | `PromptTileNotLoaded` |

The two missed planted controls were therefore not unrelated global noise:

```text
CONTROL ERROR control: block FP8 prompt wide tile at a 1.5x tensor scale against the stock 64x64 kernel: PromptTileNotLoaded at shapes, so it proves nothing
CONTROL MISSED control: block FP8 prompt wide tile at a 1.5x tensor scale against the stock 64x64 kernel: shapes did not go red
CONTROL ERROR control: block FP8 prompt fused form at a 1.5x tensor scale against the stock 64x64 kernel: PromptTileNotLoaded at shapes, so it proves nothing
CONTROL MISSED control: block FP8 prompt fused form at a 1.5x tensor scale against the stock 64x64 kernel: shapes did not go red
```

The checker correctly rejected the global control total (`1083 total, 1081 red, 2 missed`). Its `FAIL
FP8G kernel-contract check failed` status label is broader than the raw defect: the FP8G fused gates
passed, while the block-FP8 prompt tiles did not load. The earlier OTS-817 positive-control suite had
1008 kernels and no `block FP8 prompt` rows, so it cannot waive these 5db failures.

### Measurement cells

No template or measured arm boot ran. There are no A/C env diffs, nsys censuses, per-arm goldens, decode
replies, TTFT samples or performance estimates. Every pre-registered A/C cell is **NOT RUN**, not zero and
not a measured regression:

| cells | A | C |
|---|---|---|
| decode C=1/2/4/6/8, prose and code (10 cells) | NOT RUN | NOT RUN |
| cold 32k TTFT, median of 3 | NOT RUN | NOT RUN |
| per-arm golden 6/6 and 84 decode reply slots | NOT RUN | NOT RUN |
| nsys engagement census | NOT RUN | NOT RUN |

The post-restore scorer prints `VERDICT INCOMPLETE` because zero of 16 boots exists. That is the scorer's
required incomplete-boot behavior, not a PASS or a performance result. The leg-level outcome is **FAIL at
the kernel-contract gate**. `0064` must not merge on this evidence; the tile registration/loading failure
needs Senior investigation before another A/C window.

### Production and fleet restore

Production was restored through `~/checkpoint-serve/start.sh` and then independently proved after the
fleet returned: `checkpoint-2026-12-11`, image
`sha256:a2de39b9ad74a5bf1e2ec3721117bfedf24540dbe4d94c3fc4b4d32581515180`, health 200,
full env/argv identical to the pre-window capture, both supervisor units active and
`watching: ranks running verdict=ok`, and restored production golden **6/6 identical** to the pre-window
capture. `RESTORE-DONE` was written at 15:18:17Z and `window-guard.sh busy` returned free (rc 1).

Router completion probes passed for `qwen3.8-local`, `glm5.3-local` and `ds4.1-local`; the ds cap was
restored from 9 to 6. Junior was restored on `qwen3.8-local` at concurrency 4, Dispatcher at 2 and
Sweeper at 1 on `qwen3.8-local`; DeepSeek stayed at 4. There were no Junior issues to reroute in this
window. Per the EM's sequencing note, spark6 was left serving production rather than handed to another
window.

## 5db confirmation, OTS-1508 attempt 5 (2026-12-14): PASS

### Tested artifact and window

Source remained `agent/senior/ots730-join-5db` @ `63fd1980cfac37d921b50dde4ff06a7604a9602b`;
the 48-patch package on pristine `5db64b793e9f31a7f2e9b28a057bda76ea2aee82` produced tree
`3e2b4c388c937ecbb8427511bd5d778fb59b17ee`. Both arms used the same arm64/linux image,
`tensorfold-qwen38:ots1508-3e2b4c38-r2`. The r2 packaging adds exactly one layer,
`/usr/local/bin/tensorfold-native` -> `/opt/tensorfold/native/bin/tensorfold-native`, without changing
ENTRYPOINT or PATH. This fixed attempt 4's NVIDIA-entrypoint resolution failure without rebuilding the engine.

- Image tar sha256 `265c4f42882145603c256a9c92d84ec9aeca5779d19e97a6606b72e4d32c83e0`.
- Loaded config `sha256:8f54d47ca4436f21303ead20dcc15746e618746ea70abcf910f8310271e6e4d5`.
- 72 ordered diff_ids hash to `3c403250b818f7e2ea04da7cd33526c96e01d43b5e1e19300de3551cb482c369`;
  the first 71 match the attempt-2 list exactly.
- Native binary sha256 `d8e24553ef7117c792a8a64ed61ed0e1d26f60b31f806322e76a34d57c1403b6`;
  246-file fatbin aggregate `857a5ee00825ef74996b6c164d51f07c4a39135f9db5e5ee45902db174d80642`.
- Entrypoint, WorkingDir and PATH equal production; the only env difference from production is that the
  retired `TENSORFOLD_VISION_PYTHONPATH` is absent. `docker run --rm --network none <image>
  tensorfold-native --version` passed without an `--entrypoint` override and printed `tensorfold-native 1.4.2`.
- Driver manifest `d592b2817dd2afcda8ff93adf89c7e874330057b80a01db0e2f26f50fff23b2f`; two self-test
  runs passed 25 checks with 11 seeded failures.

The chain started at 02:05:21Z and the guarded window at 02:05:37Z. `TPL-A` booted with health 200 in
88.4 seconds. The driver completed at 04:00:58Z in **115 minutes, 16/16 boots, no time cut**, in this order:

```text
01-A 02-C 03-C 04-A 05-A 06-C 07-C 08-A 09-A 10-C 11-C 12-A 13-A 14-C 15-C 16-A
```

Arm A had `TF_FLASHNEXT_FUSED_SPLIT=0`; arm C inherited the branch value `=1`. The full env diff was
exactly that one switch. Every boot returned health 200 and passed its image/env identity check.

### Contract and engagement

Standalone `tf-cuda-test fp8-tiles` passed rc 0 with **16/16 gate rows PASS**, a **4-kernel** summary,
**2/2 controls red**, and 0 missed. Its log sha256 is
`75d9240e189423244ec6647ebc1d370db97865151751a560714a7b963acabc89`. The attempt-2 full-contract
receipt also passed the exact allow-list checker: generalized fused gates **24/24**, FP8G controls **2/2**,
only the 16 known `PromptTileNotLoaded` rows and two corresponding controls, with zero unexpected failures.

The first-profiled-boot nsys census contained both prefill and decode tables and proved the intended arm
difference:

| fused-split kind | A launches | C launches |
|---|---:|---:|
| FP8G | 0 | 52,848 |
| BF16 | 0 | 3,651 |
| MXFP8 | 0 | 1,556 |
| FP4 | 0 | 0 |
| FP8 | 0 | 0 |

`ENGAGEMENT-CHECK PASS` requires and found zero launches of every fused-split form on A and positive FP8G
engagement on C.

### Exactness and performance

`GOLDEN-CHECK PASS`: every boot was golden **6/6 identical** to the reference. `REPLY-CHECK PASS`: all
**84/84** decode reply slots were present, with A-A-diff 0 and A-C-diff 0. Raw `rows.jsonl` sha256 is
`2acd63846a15dd225c2890440b61131f8f8d175d38f8edfefabc205a2a2050f3`.

| cell | A | C | C gain | A band | paired gain 95% CI |
|---|---:|---:|---:|---:|---:|
| C=1 prose aggregate tok/s | 66.3079 | 67.0821 | +1.17% | 3.63% | [-0.21%, +2.55%] |
| C=1 code aggregate tok/s | 110.4454 | 111.6673 | +1.11% | 3.63% | [+0.29%, +1.92%] |
| C=2 prose aggregate tok/s | 104.2841 | 104.4003 | +0.11% | 1.67% | [-0.97%, +1.20%] |
| C=2 code aggregate tok/s | 170.5916 | 171.6312 | +0.61% | 1.47% | [-0.26%, +1.48%] |
| C=4 prose aggregate tok/s | 151.2560 | 152.5532 | +0.86% | 2.48% | [-0.48%, +2.19%] |
| C=4 code aggregate tok/s | 237.0554 | 240.4479 | +1.43% | 2.37% | [+0.03%, +2.83%] |
| C=6 prose aggregate tok/s | 185.8815 | 188.2352 | +1.27% | 1.24% | [+0.66%, +1.87%] |
| C=6 code aggregate tok/s | 293.1045 | 297.6679 | +1.56% | 1.17% | [+0.89%, +2.23%] |
| C=8 prose aggregate tok/s | 209.9644 | 211.9666 | +0.95% | 1.84% | [-0.91%, +2.81%] |
| C=8 code aggregate tok/s | 334.7027 | 338.9648 | +1.27% | 0.98% | [+0.62%, +1.93%] |
| cold 32k TTFT s, median of 3 | 16.0907 | 16.2263 | -0.84% | 7.10% | [-4.68%, +2.99%] |

All intervals use four complete paired blocks. Every decode point estimate is positive. The required
C=6 code interval **[+0.89%, +2.23%]** and C=8 code interval **[+0.62%, +1.93%]** both exclude zero.
The cold-TTFT difference is within A's band. The raw scorer reports `SLOWER-CELLS []`,
`DECODE-NOT-FASTER []`, `REQUIRED-INTERVAL-FAIL []`, and **`VERDICT PASS`**. Raw `analysis.txt` sha256 is
`519a90d81934d855572f10da1ce77313449501d94d03fa00246c97dbe76b7f73`.

### Independent OTS-1620 receipt

After all 16 boots and before production restore, the separately built OTS-1620 runner executed
`kernel-contract "block FP8 prompt"` and returned **PASS**, rc 0, with 16/16 gate rows, both planted
controls red and zero missed. Its raw summary is:

```text
SUMMARY 4 kernels: 4 pass gates 1-4, 0 fail, 0 known findings; 2 controls: 2 red as planted, 0 missed; 0 limit problems
```

The raw log sha256 is `7b9667e9fc69253e6e8f0695429d80cf3a708a3e7cb10b5c4a4e354de59d97ac`.
This is independent evidence for OTS-1620 and did not alter OTS-1508's pre-registered verdict.

### Production and fleet restore

The chain recorded `driver-rc0 analysis-rc0 restore-rc1`: the restore script checked the supervisor while
its own restore process was visible. After that process cleared, the independent final proof passed at
04:09:13Z: production `checkpoint-2026-12-11`, image
`sha256:a2de39b9ad74a5bf1e2ec3721117bfedf24540dbe4d94c3fc4b4d32581515180`, health 200,
full env/argv identical, both supervisor units active, `watching: ranks running verdict=ok`, and production
golden **6/6 identical**. Both restore markers were written and `window-guard.sh busy` returned free (rc 1).
The final-production-proof log sha256 is `912c049f52ef2940e719fca82ef4abd815394183edbce569cc16896934103a5a`.

Router completions passed for `qwen3.8-local`, `glm5.3-local` and `ds4.1-local`. Junior was restored on
`qwen3.8-local` at concurrency 4 and Dispatcher at concurrency 2; Sweeper stayed on its pre-window
`ds4.1-local` at concurrency 1. DeepSeek cap was already 7 at closeout and was verified there. OTS-1640
was returned to Junior because no Haiku run started; OTS-1623 remained `in_review` and was not rerun.
The router restore/probe log sha256 is `ad6aaeb76600e9e1569ab094a3ec179477d6b0b970845fe408efe477821fdb7e`.

The attached raw evidence archive (`ots1508-attempt5-raw.tar.gz`, sha256
`420ec43df83ca2612c9eb52364832115f465ade66f1d37151ffe8ac6bceab1a9`) contains 517 collected files:
all boot/cell/server logs, `rows.jsonl`, env and image checks, textual nsys censuses, standalone and
attempt-2 contract receipts, OTS-1620 output and driver/restore logs. Only the large profiler databases
were excluded.

**Leg verdict: PASS.** This satisfies the pre-registered 5db confirmation for `0064`: exact on every boot,
positive on every decode cell, no cell slower beyond A's band, and the required C=6/C=8 code intervals
clear of zero. Senior sign-off and merge remain separate gates; no merge is performed by this receipt.
