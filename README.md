# qwen3.8-flash-next-dev

Development of OTS's Qwen3.8 Flash Next serve on spark6 (`:8888`, one Spark): the MiaAI-Lab recipe, our levers as
patches on upstream TensorFold main, their tests and benchmarks, and the upstream PRs. Split out of ots-infra on
2026-10-08 (the history up to the split stays there: ots-infra `git log -- scripts/qwen38 upstream/qwen-pr-*`).

The hardware - the Sparks, provisioning, what runs where - is ots-infra's (`ots-infra/docs/INFRA-LAYOUT.md`,
`ots-infra/docs/NEW-SPARK-SETUP.md`). The GLM-5.3-Flash serve on spark1-3 is glm5.3-flash-dev.

## Now (2026-12-05)
- **Production (spark6 :8888):** stays. The serve is image `tensorfold-qwen38:zmerge8-kfix-e5139fcd8c6101c7`,
  INT4-AutoRound, fp8 KV, `PARALLEL=8` concurrent streams at 262,144, its own launcher `~/qwen6-start-prod.sh`.
  `TF_FLASHNEXT_PRODUCT_STREAMS=8` is a different knob, a stop-rule boundary, and stays at 8. `PARALLEL=24` (OTS-738)
  was rejected on 2026-12-05: its OTS-763 canary hit `NoRoom` on 30-70k-token agent prompts and was rolled back to 8.
  OTS-798 is sizing a middle value. The measured target is the
  `production` branch's `production/SPEED-TARGET.md`.
- **Our arm (`main`):** the in-dev mainline Zig engine, the 38-patch composition `patches/main-b25ea98de-r5-dev`
  on upstream main `b25ea98de`, which contains #5265 (INT4, KV tier, the draft-head fix, the int4 contract suite, the gate corrections,
  the OTS-34 single-slice/round-profiler pair and the re-landed int4 draft head with its pins and 0050's 16,384-token vision cap in one directory),
  env in `scripts/qwen38/zig/target/env/dev.env`.
  The parity figures were read against production 2026-11-24 on the forty-patch build `r5dev40` (arm D of
  `docs/receipts/ParityAB/`, `ParityGap/`, `ParityDivergence/`): 0.922 geometric mean decode, 11 to 18 percent worse
  cold prefill, 1.5 to 12.5 percent worse warm turn. The latest image is `tensorfold-qwen38:ks41n` (built from the
  composition's 41-patch state; the composition is 48 patches today), whose 2026-11-25 windows carry the gap
  attribution: the prefill part is production's captured Triton prompt-matmul staging, the decode part the per-round
  arrangement that spends 41.1 percent of the decode span in the `qmmf<3>` FP8G projections (`docs/receipts/DecodeProfile/`).
  The decision stands: production remains as the live serve while GPU work moves to the dedicated box and the
  composition's re-seat onto current upstream main carries the speed chase (`HANDOVER-2026-11-25.md`).
- **Quality, closed on r5:** the r2 build answered a few-shot example instead of the question (GSM8K 8.8 percent on FP4 and
  28.6 on INT4); the 0008 shared-direct write-back was the cause and its r4 fix is in. Measured 2026-11-23 on both r5 arms
  over all 1,664 items: GSM8K 484/500 on each, echo 1/500 on each, MMLU-Pro 75.2 and 75.1, HumanEval 87.2 and 82.3, and r5
  FP4 byte-identical to the 2026-11-19 build (`docs/INT4-PORT.md`, "Quality: the r2 defect does not reproduce on r5";
  `docs/receipts/EnvBoot/RESULT.md`; `docs/receipts/Int4Window/QUALITY-DEFECT.md` for the original defect).

## docs/
- **`ENV-REGISTER.md`** - the setting rule and its gate: every setting the served tree reads is set in `dev.env`.
- **`KNOB-COVERAGE.md`** - every setting the served tree reads, one verdict each (measured keep, level, negative,
  no speed effect, capacity, other-family, or unmeasured), the 16-setting worklist ranked, the 20 settings settled by
  reading the code, the never-sweep list, and the boots the worklist implies.
- **`KNOB-SCREEN.md`** - the knob screen: the control-candidate-control rule, the twelve arms, the instrument, and the
  window's state.
- **`OPEN-PR-COVERAGE.md`** - our pull requests, merged and open, the part fix, and each one's state.
- **`INT4-PORT.md`** - serving production's INT4-AutoRound checkpoint on our engine: the port, its speed cells, PR
  #4183's state and the quality window that closed the r2 defect on r5.
- **`SPEED-TARGET-1.2.6.md`** - the target: the `production` branch's own `SPEED-TARGET.md`, reproduced.
- **`RECIPE-PATCHES-VS-UPSTREAM.md`** - whether upstream covers the recipe's 17 patches (checked against 1.2.4).
- **`UPSTREAM-WATCHLIST.md`** - the upstream recipe and engine, sectioned by date.
- **`GB10-THERMAL-BENCHMARK-METHODOLOGY.md`** - the GB10 sustained clock/power/thermal envelope: clocks sag ~4% in
  50 s and settle ~2170-2200 MHz at 80-83 C with no throttle bits, so benchmarks interleave arms, record start temps
  and never compare differently-hot boxes; also why `nvidia-smi -lgc` is not a speed lever.

## scripts/qwen38/
The serve: the MiaAI-Lab recipe on spark6, our levers as numbered patches (`patches/main-1ece6e6db-r5*`), the
environment (`scripts/qwen38/zig/target/env/`), the build and boot tools (`scripts/qwen38/zig/target/build_patches.sh`,
`scripts/qwen38/zig/qwen6-start.sh`), the benchmarks (`scripts/qwen38/zig/bench/`), and the quality harness
(`scripts/quality/`). `scripts/qwen38/README.md` is the SSOT: the env, the series and each lever's measurements.

## patches/
`patches/main-1ece6e6db-r5/` is every change we own on upstream main `1ece6e6db`, one lever a patch, with
`main-1ece6e6db-r5-int4/` and `main-1ece6e6db-r5-kvtier/` on top; `patches/1.2.6/` and `patches/1.2.7/` carry the same
levers cut against v1.2.6 (`6e9af9302`) and v1.2.7 (`93a2e93ec`). Each package has `RECORD.md`, `SHA256SUMS` and
`apply.sh`.

## upstream/
The parked recipe PR packages (`qwen-pr-*`) and the Zig and TensorFold packages (`zig-pr-*`, `tensorfold-pr-*`), each
with its `RECORD.md` and `SHA256SUMS`; `BATCH-2026-10.md` and `compile_batch.py` write the batch texts.
