# OTS-2044 shared bench harness

One entry point, any OpenAI-compatible endpoint, same cells and same prompt text for every model (OTS-2044 Muse-Glimmer vs Qwen).

    bench.sh --endpoint http://HOST:PORT/v1 --api-key K --model NAME --out DIR [--mem-ssh spark6 --engine-match tensorfold-native]
    bench.sh ... --quick        # C1 decode + 4K prefill, < 2 min (plumbing check; never the full run on production)
    bench.sh ... --estimate     # per-cell wall-clock budget, no network

`BENCH_API_KEY` env works instead of `--api-key` (keeps the key out of `ps`). Writes `DIR/results.json` (all raw rows) and `DIR/results.md`.

| cell | what | est. wall (defaults) |
|---|---|---|
| decode | C1/C2/C4/C8, 3 reps, fixed prompt, max_tokens 512, per-stream and aggregate tok/s | <= 11 min (floor 10 tok/s), ~4 min at Qwen speed |
| prefill | cold ~4K/32K/128K (same text, model tokenizer decides tokens), 2 reps, TTFT + prompt_tokens/TTFT | <= 6 min |
| agent | `traces/qwen38-real-20261204T1800Z.json` (OTS-905/1054 shape, prompt p50 41k/max 90k, reply cap 4096), 6 workers, dependency-ordered, repeated with fresh seeds, 900 s | 18 min incl. drain |
| image | OTS-781 four 2048x2048 PNGs, 2 reps, each rep cold (own salt line, own four images); skips with a note on a 4xx | <= 3.5 min |
| startup | `--launch-cmd CMD --health-url URL`: launch to first 200 (else "not measured") | up to `--startup-timeout` (600 s) |

Total by `--estimate`: ~39 min + startup, well under the 90 min/model target. Settings that matter and are recorded in results.json: temperature (default 0), thinking (`--thinking off|on|default`; `default` sends no template kwarg), seed 2044, trace sha256, harness sha256, prompt_tokens as each server reports them.

Memory: MemAvailable min and engine RSS max per cell, sampled every 5 s (`--mem-ssh HOST` for the engine box; `--engine-match` is a `ps` args regex). On GB10 unified memory MemAvailable is the real headroom number.

Design notes: uses only `/v1/chat/completions` (no TensorFold `/stats`), so Muse runs unchanged; reuses `PromptSynthesizer`/trace loader from `evict_replay.py`. The agent cell does not verify exactness or cache hits; it reports server `cached_tokens` per row. `--thinking default` for Muse if the window wants its native thinking-on mode (record it in the receipt).

Reply cap (`--agent-reply-cap 4096`): a wall-clock budget, not a model limit. It cuts 7 of the trace's 130 turns (max 8516) and about 10% of its reply tokens (143,803 -> 129,105), so the agent cell slightly under-weights the longest replies; `reply_cap` is recorded in results.json. The 180 s drain in `--estimate` is not a ceiling: a 4096-token reply at agent-cell decode rates can take ~5 min after the deadline, so budget the agent cell at ~21 min.

Exit code: 1 if a cell raised, or if any request inside a cell failed (`meta.partial_failures`, also listed in results.md). A median built from fewer requests than asked is never a clean rc 0.
