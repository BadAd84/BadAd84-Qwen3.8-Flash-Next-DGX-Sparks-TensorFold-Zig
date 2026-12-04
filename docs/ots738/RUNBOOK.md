# OTS-738 sweep runbook: Qwen spark6 `--parallel` N=8→64

Stage 1 deliverable (host prep, no GPU). Tree: production `45cf3f8c66` (= image
`tensorfold-qwen38:ots295-head-45cf3f8c`). Every claim cites a reader in that tree. Stage 2 (the GPU
sweep) runs one MD-approved window on spark6 from a free pool; this document is its spec.

## 1. Every cap above 8, by reader

| Cap | Reader (tree 45cf3f8c66) | Value in production | Change to go past it |
|---|---|---|---|
| `--parallel` / server lanes | `zig/src/server/engines.zig:21`, `zig/src/server/cli.zig:232` | 8 | **env/argv only**: `--parallel N` (parses to 4096) |
| Hard engine ceiling on shared-round streams | `zig/src/families/flashnext/cuda_lanes.zig:1299` (`max_streams = 64`), applied at `cuda_native.zig:130` | 64 | code change only; N>64 clamps to 64 |
| `TF_FLASHNEXT_PRODUCT_STREAMS` | `zig/src/families/flashnext/cuda_engine.zig:57` | 8 | not a cap: a stop-rule boundary. ≤8 live streams use the running-product rule (−0.4); >8 switch to the per-draft rule at `wide_confidence` 0.5. Keep at 8 for the sweep (one lever: N) |
| Sequence pool | `cuda_engine.zig:680` (`SEQ_POOL=8`), refused at TP=2 | 8 | env only; a reuse pool, does not gate concurrency. `warmPool` is capped at 16 (`cuda_engine.zig:2431`, `seqs: [16]*Seq`) |
| Warm pool | `TF_FLASHNEXT_WARM_POOL=8` → 8 sequences + served one-stream graphs at load | 8 | env only; keep at 8 in the sweep |
| Shared verify rounds captured | `TF_FLASHNEXT_MULTI_VERIFY=1` (`production/qwen6-start-prod.sh:62`) → `cuda_engine.zig:676` | 1 stream | by design: wider verify rounds run eager (measured 2–27% faster eager, `cuda_engine.zig:166`) |
| Shared MTP steps captured | `TF_FLASHNEXT_MULTI_GRAPHS` unset → `multi_graphs_default = 4` (`cuda_engine.zig:169`) | 4 streams | wider MTP steps run eager; `MULTI_MAX=192` kept, `MULTI_LRU=1`; `SOLO_MAX=1024` |
| Batched multi-stream attention | `cuda_engine.zig:697-699` | off | the attn_multi kernels read bf16 caches only: an fp8 cache keeps one-stream kernels at every N — no new cap, no change possible without a kernel change |
| Verify window rows | `cuda_state.zig:11` `max_rows = 64`; `TF_FLASHNEXT_WINDOW=64` | 64 rows/stream | not N-dependent |
| Draft chain | `TF_FLASHNEXT_DEPTH=15` | 15 rows/stream | not N-dependent |
| Decode buffers (row-scaled scratch) | `cuda_engine.zig:606` `rows = max(8, streams×(depth+1), window)` = **16N** rows | 128 rows at N=8 | scales with N automatically; sized in §3 |
| Prompt chunk rows | `TF_FLASHNEXT_PREFILL_ROWS=4096` + tail 512 (`cuda_engine.zig:613`) | 4608 | not N-dependent |
| Prompt burst | `cuda_lanes.zig:25` `max_burst = 16` (`ends = 16`, `cuda_state.zig:14`) | 16 prompts per pass | bursts >16 prefill in groups; queueing, not refusal |
| Vision helper workspace | `cuda_native.zig:44` (`visionReserve`) | 2 GiB (`TENSORFOLD_VISION_WORKSPACE_MIB=2048`) kept out of the pool | env only |
| Vision helper admission floor | `zig/src/server/vision.zig:270` | refuses unless `MemAvailable ≥ 10 GiB + 4 MiB×sources` | **hardcoded 10 GiB** — image requests fail below it even at reserve 2 |
| Growth-step floor | `cuda_forward.zig:130` `Budget.leaves`: each 8192-row KV growth step needs `MemAvailable ≥ floor + bytes` | floor = min(reserve,10) = **10 GiB** | env only (`TENSORFOLD_MEMORY_RESERVE_GIB`); a refused step is `error.NoRoom` mid-reply |
| Admission (memory) | `cuda_lanes.zig:868` `preparePrefill`: reserve `seqBytes(prompt+max_new+64)+media` against the pool; refusal waits for a lane (`lane_host.zig:518`), drops only when even idle it cannot fit (`lane_host.zig:381` "out of memory") | pool = `MemAvailable@boot − 10 − 2` | env only |
| Prompt cache | `cuda_native.zig:299` `cacheBudget` = min(pool/4, 16 GiB) | ≤ pool/4, shares the pool | env only (`--prompt-cache-gib`) |
| `--context` / per-stream classes | `cuda_engine.zig:601` `max_len = context + window`; each request's own limit is `prompt+max_new+64` ≤ max_len | 262,144 | **no per-stream context classes**: the mix comes from the requests' sizes; a smaller global `--context` lowers every worst case |

**KV is a shared pool, not a per-stream reservation at `--context`** (`cuda_engine.zig:834-840`):
`budget.limit = MemAvailable@boot − reserve(10) − vision_reserve(2)`; sequences are charged for what they
actually allocate (8192-row growth steps, VMM 2 MiB granules, indexer keys as a 2 MiB ring per layer),
while admission reserves each request's worst case. So N streams cost N×(their own worst cases), not
N×262k — and the knee Adam asks for is a *throughput* knee first, a *memory* knee only when long
contexts crowd the pool.

## 2. Per-stream cost (fp8, one rank, 36+12+1 cache layers — `memmodel.py`, validated against `cuda_state.zig`'s own test vector)

| Item | Cost |
|---|---|
| KV + pooled per position | 13 × (1056 + 64) = **14.6 KiB per position** (indexer keys are a 2 MiB ring per layer, not per position) |
| Fixed per sequence | **0.108 GiB** (GDN states 36 layers + PLE tail) |
| Full 262,208-row stream | **3.76 GiB** worst case |
| 100k prompt + 32k reply | 2.06 GiB |
| 30k prompt + 32k reply | 1.02 GiB |
| 8k + 32k | 0.72 GiB |
| 1k + 4k (short cell) | 0.29 GiB |
| Engine row-scaled scratch (buf+mbuf+Round, allocated before the pool is read) | ~0.09 GiB/stream bottom-up; **0.33 GiB/stream measured** (SPEED-TARGET boot lines 26.43→24.14 GiB over C=1→8) — predict with both |
| Fixed engine scratch | pbuf 1.82 GiB + kernels/graphs/contexts (C-independent) |

## 3. Memory model: max N per pool

Pool P = the boot log's "sequence memory" line (read it, don't assume: the 2026-11-10 zmerge8-kfix
boots printed **24.14 GiB at C=8**; Adam's live 17.8 GiB is *free memory while serving*, not the pool).
P(N) = P(8) − Δscratch(N), Δscratch between 0.09 (bottom-up) and 0.33 GiB/stream (measured envelope).

Max N by admission (floor(P / per-stream worst case)):

| Every stream is… | P=17.8 | P=24.1 | P=25.8 (reserve 10→2) |
|---|---|---|---|
| full 262k | 4 | 6 | 6 |
| 100k + 32k | 8 | 11 | 12 |
| 30k + 32k | 17 | 23 | 25 |
| short 1k + 4k | 62 | 84 → engine cap 64 | — |
| mixed: (N−1)×30k+32k + one 262k | 14 | 20 | 22 |

With the pool shrinking as N grows (mixed row, conservative 0.33 GiB/stream): N12→19, N16→18, N24→15,
N32→13, N48→8, N64→2 admittable long turns. **Read:** at 262k full-length, the wall is memory (~5-6
streams); at the served agent mix (~30k+32k) the wall is ~N≈20 before the pool shrinkage; the aggregate
tok/s knee will be hit before either. The sweep measures both.

Counters (GB10 rule — name the counter): `MemAvailable` (the engine's own budget basis, `cuda_engine.zig:839`),
the boot "sequence memory:" line, `free -g` before boot/at peak, `shared_prefix_load.py --mem` (samples
MemAvailable at 0.5 s), and the n-gram table's reclaimable pages are *counted in* MemAvailable by design
(`cuda_engine.zig:837`) — note, not subtracted.

## 4. The sweep (Stage 2, one window)

Legs, one fresh boot each, served shape apart from N (variants in `variants.tsv`; the only lever is
`PARALLEL=N` through `~/qwen6-start-prod.sh`):

**8 → 12 → 16 → 24 → 32 → 8′ (drift bracket)**; then 48 and 64 as probe legs **only if** the N=32 leg
showed zero dropped requests and MemAvailable min ≥ 2 GiB at the mix cell. ABBA: the trailing 8′ must
sit inside the leading 8's boot-pair band, else the whole window is void and re-run.

Per leg (driver holds `~/work/gpu.lock` via `LOCK_HOLDER=0`; start only through the launcher; park
production as `qwen38-flash-next-tf.prod-ots738` first, restore last):

1. Boot `PARALLEL=N`; wait `/health`; capture boot lines: identity, `sequence memory:` (the pool P),
   `graphs: … sequence pool …`, `greedy draws:`, vision line, `caches in reserved address space (… granularity)`.
2. **Mix cell A (agent turns, shared long system prompt, cold):**
   `shared_prefix_prompts.py --system-tokens 12000 --items 64` (build once, reuse the file for every leg);
   `shared_prefix_load.py <base> <model> prompts.json --concurrency N --max-tokens 512 --temperature 0
   --seed 7 --mem --label mix-cold-N`. Greedy + seeds: per-item `token_sha` = golden digest.
3. **Mix cell B (long-context resumed turns):** re-run the same file unchanged — pass 2 resumes the kept
   whole-prompt states (`TENSORFOLD_PROMPT_CACHE_WHOLE=1`): label `mix-resume-N`. Turn-2 TTFT and decode
   are the resumed-turn numbers.
4. **Short-prompt decode cell:** `bench_concurrent.py <base> <model> --levels N --tokens 256 --reps 3
   --temperatures 0 --alone --label short-N` (aggregate, per-stream, TTFT, token_sha vs alone).
5. **Draft acceptance:** `/metrics` (or status JSON) Δ`mtp_accepted_total`/Δ`mtp_drafted_total` across
   cells A and B per leg.
6. **Memory:** `--mem` output (MemAvailable minimum), plus `free -g` at boot and at each cell's peak;
   count any `out of memory` drops and mid-reply errors from the receipts (the memory wall's signature),
   and the live status `running/waiting`.
7. Stop the serve (`~/qwen-zig-prod/stop.sh`), write the leg's done marker, next N.

Window arithmetic: ~90 s boot + ~25 min cells per leg × 7 legs ≈ 3 h, plus park/restore and the final
digest/health/supervisor re-arm (OTS-725). If the window cannot hold 7 legs, drop 48/64 first, then 24.

## 5. Pass rules (decide the knee)

- **Noise band:** per cell, the |8 − 8′| drift pair defines the band; a cell is up/down only outside it
  (`measure-ceilings-and-plateaus`: inside the band is level both ways).
- **Knee:** the smallest N whose mix-cold aggregate exceeds N−1's aggregate *outside the band* stops
  rising → the knee is the last N that cleared the band. Same rule on the short cell separately.
- **Golden digest:** every leg's per-item `token_sha` set must equal leg 8's (greedy, seeded). One
  mismatch voids that leg's speed numbers (exactness outranks speed).
- **Memory wall:** an arm with `out of memory` drops or MemAvailable min < 2 GiB is recorded as
  memory-limited at that N and shape — it is the wall data point, not a speed number.
- **Verdict:** report the knee N, per-stream floor at each N, memory headroom, and the recommended
  production N + matching agent concurrency; the MD applies it.
- Cell artifacts under `~/work/ots738/` (per-issue dir), receipts + boot lines in each leg's dir;
  nothing under a shared `~/work/wN/`.

## 6. Before booking — read off spark6 (no code change anywhere)

1. Fresh boot line at the current image: `sequence memory: X GiB (Y GiB free, 10.0 GiB kept free)` → P.
2. `caches in reserved address space (… KiB granularity)` → confirm 2 MiB granules.
3. The box launcher copy `~/qwen6-start-prod.sh` matches `production/qwen6-start-prod.sh` (it is the
   env source of truth; the driver only exports `PARALLEL`, `IMAGE`, `LOCK_HOLDER`).
4. Confirm the recipe's start.sh still passes `--context 262144 --kv-dtype fp8 --vision` and
   `--max-tokens 32768` defaults (identity line + `serving … context …`).

Env-only changes staged for after the sweep (no code change needed for any of them):
`--parallel N` (the lever); `TENSORFOLD_MEMORY_RESERVE_GIB=2` if Adam accepts a 2 GiB floor — note the
vision helper's hardcoded 10 GiB admission floor still applies, and `Budget.floor = min(reserve,10)`
drops to 2, which raises the mid-reply `NoRoom` risk the RUNBOOK warns about; `SEQ_POOL`/`WARM_POOL=N`
(capped 16) if burst reuse matters at the winning N; `--context` reduction is the global fallback if
long contexts crowd the pool.
