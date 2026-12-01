# Task-level fp8-KV quality eval for the production-retirement packet (OTS-561, Stage 1 spec, rev 2)

Status: SPEC, pre-registered. Stage 2 (the spark6 window) runs only after the Senior Engineer accepts this file.
Nothing here touches a GPU. Decision code: `scripts/qwen38/tools/fp8kv_eval_stats.py` (self-tested on the host).

## Why
`main` (`47e5d4cf44`, series `main-b25ea98de-r5-dev`) and production (`876322c4e871`) reduce fp8-KV decode
attention differently, so they flip near-tie tokens differently (OTS-541/543), even on a reply's first token.
Byte or hash parity therefore cannot show fp8-KV quality on the new engine. Task accuracy can: a near-tie flip
changes the text but not, on average, whether the answer is right. A real quality loss lowers accuracy.

## Hypotheses
- **H1 (primary):** `main` fp8 KV (M8) is non-inferior to production fp8 KV (P8) on task accuracy, margin 3.0 pp.
- **H2 (reference):** M8 is non-inferior to `main` bf16 KV (Mb), margin 3.0 pp.
- Margin: the engine's own claim is ~98.8% top-1 agreement for fp8; 3 pp is above the paired noise floor at this N and below any loss that matters to a user.

## Arms (OTS-543 shapes; images already on spark6, no builds)
| arm | image | KV | shape |
|---|---|---|---|
| P8 | svc `876322c4e871` | fp8 (production default) | `--parallel 6`, `VISION=0`, box production launcher env |
| M8 | ctl `4573681abad8` | `--kv-cache fp8` | same, `TENSORFOLD_CUDA_KERNELS=native` |
| Mb | ctl `4573681abad8` | `--kv-cache bf16` | same as M8 (reference) |
| Pb | svc `876322c4e871` | bf16 | informational only, see preflight |

Identical request bodies on every arm. One fresh boot each, KV cache cleared before every boot, `HOST=127.0.0.1`,
strictly serial under `~/work/gpu.lock` (OTS-543 window terms). Every boot's banner/PLAN line is saved
(KV dtype, streams, window, as in `docs/receipts/DevEnvBoot/SUMMARY.txt`) and must show the intended KV dtype.

## Item set (frozen before Stage 2)
Seed `random.Random(561)` over each source sorted by its original id. `manifest.jsonl` (id, stratum, source id,
the exact chat messages, gold) and its sha256 go into the Stage-2 receipt before any arm boots. **Manifest order is
a seeded shuffle across strata**, so any prefix is stratified.

| stratum | source | first pass | reserve | scoring |
|---|---|---:|---:|---|
| math | GSM8K test (1319) | 300 | 300 | see Scoring |
| code | HumanEval (164, all) + MBPP-sanitized, all splits except task ids 1-10, the few-shot `prompt` split (420 problems) | 164 + 136 = 300 | 284 (MBPP only) | see Scoring |
| chat | IFEval `input_data.jsonl` (541) | 200 | 200 | strict prompt-level, every checker passes (Google reference checkers, pinned commit) |
| long | synthetic key-value retrieval from the committed seed | 100 (50 at ~8k, 50 at ~30k tokens) | 100 (new seed 5610) | exact match on the value |

First pass N=900. Reserve N=884 (the code reserve is smaller because HumanEval has no spare items). Pooled after an
extension: N=1784. Sources are vendored at pinned commits (sha256 in the manifest).
**Long prompts** are sized with the checkpoint's own tokenizer after the chat template, with `max_tokens` (32) added:
8k items total 8192 +/- 2%, the long ones 30000 +/- 2% (margin under 32768 for the template and reply).
No item is tuned, dropped or re-scored after any arm's output is seen, except the error rule below.

### Context fit (checked, not assumed)
The dev engine plans the full 262144-token window for one stream and pages for the others (`DevEnvBoot/SUMMARY.txt`:
8 streams, 262144 window, 190 pages x 4096 rows = ~778k rows for the other 7 at fp8). Six concurrent 30k requests need ~180k rows,
which fits at fp8 and, with ~1.84x fewer rows at bf16 (the engine's own figure), ~423k rows still fits. That is the
dev engine's plan, not a receipt for `4573681abad8` or `876322c4e871` at `--parallel 6`, so it is **verified in the
window**, not assumed: before the first item each arm sends one 30000-token probe and the boot PLAN line is saved.
- A **non-200 reply, timeout or transport failure is never scored incorrect.** The item is marked `error`, and
  `fp8kv_eval_stats.py` drops it from every arm. More than 2% dropped => verdict INVALID.
- If either image rejects the 30k probe, the 50 long-30k items are not sent and not written to any arm's file (they run last in each arm
  so this costs nothing already measured) and the long stratum is the 50 8k items; the receipt records the served maximum.

## Protocol
- `POST /v1/chat/completions`, `temperature 0`, `top_p 1`, `seed 561`, thinking off (as `tools/exact.py`), no system prompt, same chat template.
  `max_tokens`: math 768, code 768, chat 1024, long 32. Client concurrency 6, manifest order, same on every arm.
- Saved per item: reply text, `finish_reason`, completion tokens, HTTP status. Scoring runs afterwards, off spark6.
- **Determinism control (M8 only):** re-run the first 100 manifest items after the main pass. Report byte-diff count and correctness-flip count.
  Bytes can legitimately differ with C=6 batching, so **only correctness flips gate**: the within-arm count of items whose correct/incorrect
  status changes must be <= the count of M8-vs-P8 correctness-discordant items on the same 100. Otherwise INCONCLUSIVE.

## Scoring (automatic; unscorable reply = incorrect)
- **math:** prompt `Solve the problem step by step. End with a final line: Answer: <number>`. Take the last `Answer:` match, else the last number in the reply; strip `$`, `,`, `%`; compare as `Decimal` (so `$18.00` == `18`).
- **code, prompts:** HumanEval: `Complete the following Python function. Reply with one ```python block containing the complete function (signature and body) and nothing else.` + the dataset prompt in a code fence. MBPP: `{text}` + `Your code must define the function `{name}` and pass this test:` + `test_list[0]` + the same reply instruction; `{name}` is the last top-level `def` of the gold `code` that appears in `test_list[0]`, fixed at manifest build.
- **code, assembly (one function, used by the gold dry run too):** extract the first ```python block (else the whole reply). HumanEval: if the block defines `entry_point`, program = (dataset prompt text before the first `def entry_point`, which carries imports and helpers) + block; else program = dataset prompt + block (body completion). Then append the dataset `test` and `check(entry_point)`. MBPP: `test_imports` + block + all `test_list` asserts.
- **code, sandbox:** every program runs in a throwaway container: `--network none --read-only --memory 2g --pids-limit 256`, tmpfs workdir, 10 s timeout, python image pinned by digest, on forge (this Unraid host has no Docker daemon). Never a bare host subprocess.
- **chat:** IFEval strict prompt-level. **long:** reply stripped, exact match to the value.

## Decision rule (pre-registered; implemented by `fp8kv_eval_stats.py`)
One call: `fp8kv_eval_stats.py --manifest manifest.jsonl --p8 P8.jsonl --m8 M8.jsonl --mb Mb.jsonl [--pb Pb.jsonl] [--m8-rerun R.jsonl]`.
Paired per item. One-sided paired Wald lower bounds at alpha 0.025. It prints the criteria and one verdict word, copied unedited into the receipt.
`--manifest` is the item order. Evaluation uses the manifest prefix every gated arm completed; an item absent from every arm was never sent and is skipped; the 2% INVALID rule counts only `error` rows inside that prefix; a prefix under 600 is INCONCLUSIVE.
Exit codes: PASS 0, FAIL 10, INCONCLUSIVE 20, INVALID 2.

**FAIL** (terminal, filed as a defect on `main`) if any of:
- H1 or H2 point estimate <= -3.0 pp;
- a stratum (M8 vs P8 only) has exact one-sided McNemar loss p < 0.0125 (Bonferroni over the 4 strata) **and** that stratum's point estimate <= -3.0 pp;
- degenerate output (M8 vs P8 only): M8's `length`-finish share exceeds P8's by more than 2 pp, or M8/P8 mean completion length is outside 0.90-1.10.

**INCONCLUSIVE** if no FAIL condition holds but: an H1/H2 lower bound <= -3.0 pp; a stratum has p < 0.0125 with point estimate > -3.0 pp; or the determinism control fails. Use the extension.

**PASS** only if none of the above: H1 and H2 lower bounds > -3.0 pp, strata clean, length guard clean, determinism control passes.
**INVALID**: more than 2% of items errored on some arm. Re-run the broken arm; this is a harness problem, not a quality result.
Pb is reported, not gated. The H2 bound is the only place Mb is used; strata and length are M8 vs P8.

## Power (the whole bar, from `--selftest`, 300 trials per row, seed 561, N=900)
Near-tie noise is modelled as 16% of items re-drawn per perturbed arm (pessimistic; it is the byte-flip rate of OTS-543). Per-stratum accuracies .90/.80/.75/.60.
| scenario | PASS | FAIL | INCONCLUSIVE |
|---|---:|---:|---:|
| no loss, only M8 perturbed | 0.82 | 0.02 | 0.16 |
| **no loss, both arms perturbed (the realistic case)** | **0.78** | 0.02 | 0.20 |
| no loss, N=180 | 0.17 | 0.11 | 0.72 |
| 25% of M8's correct long items lost (~15 pp in one stratum) | 0.06 | 0.78 | 0.16 |
| 8 pp loss in every stratum | 0.00 | 1.00 | 0.00 |
| M8 hits `length` 5 pp more often | 0.00 | 1.00 | 0.00 |

So with nothing wrong the first pass passes about 4 times in 5 and returns INCONCLUSIVE about 1 time in 5; that is the price of the
multiple criteria and is why the extension exists. At small N the false-FAIL rate (point estimate alone) is 11%, which is why N is not shrunk.

## Extension (at most one, decided before looking at arm output)
Only on INCONCLUSIVE: run the 884 reserve items on the same four images in a second window and re-test on the pooled N=1784, same alpha 0.025 per look.
Both looks use 0.025, **nothing is split**: the overall one-sided type-I error is about 0.04 with the extension (accepted for an internal retirement decision).
No other change to the spec once Stage 2 starts.

## Spark6 window plan (Stage 2)
Long-stratum prefill: 50 x 8k + 50 x 30k = ~1.9M tokens, ~10 min at ~3.3k tok/s. Decode ~330k generated tokens at ~200 tok/s aggregate (C=6) ~28 min. Boot ~5 min.

| order | arm | est. wall | hard timebox |
|---|---|---|---|
| 1 | M8 (+100 re-run, ~4 min) | ~50 min | 65 min |
| 2 | P8 | ~45 min | 60 min |
| 3 | Mb | ~45 min | 60 min |
| 4 | Pb | ~45 min | starts only if arms 1-3 finished within 2 h 30 min of taking the lock |
| restore | `~/qwen6-start-prod.sh` on `876322c4e871`, `/health` 200 local and from forge, holder re-armed, PASS from `check-gpu-lock-holder.sh`, `/proc/locks` one holder (OTS-543 restore terms) | ~10 min | |

Total ~2 h 30 min for the gated arms plus restore; ~3 h 15 min with Pb.
**Timebox skip action:** an arm that reaches its timebox is stopped and its outputs kept; pairing uses the manifest prefix completed on every arm
(stratified because of the shuffle). If that prefix is under 600 items the verdict is INCONCLUSIVE and the missing items run in the extension window.
Pb is simply skipped (no consequence for the verdict). Never extend a timebox without the Managing Director.

## Preflight and prep (host/forge, before booking)
1. Vendor sources at pinned commits; build `manifest.jsonl`; record its sha256 and the tokenizer revision used for sizing.
2. Gold dry run through the real scoring path: must score 100% (math, chat, long on the host; code on forge in the sandbox). Empty-reply dry run: 0%.
3. Confirm Pb's flag. The repo only documents `--kv-cache` on our images, and OTS-543 names `--kv-dtype bf16` for the svc image; read `876322c4e871`'s launcher or `--help` on spark6 (read-only). If it has no bf16 flag, Pb is dropped.
4. Confirm P8 really boots at fp8 KV (banner), not the recipe's older default.

## Receipt contract (Stage 2)
Per arm: image digest, boot command and env, banner/PLAN line, manifest sha256, replies, scored rows, accuracy by stratum.
Then the unedited `fp8kv_eval_stats.py` output for the full call, the determinism counts, and the verdict word.
