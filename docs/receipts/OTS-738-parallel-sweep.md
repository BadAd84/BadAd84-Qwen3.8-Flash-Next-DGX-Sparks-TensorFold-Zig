# OTS-738: production `PARALLEL` sweep (N = 8 to 64)

Durable copy of the OTS-738 result. The numbers come from the raw sweep outputs on spark6 (`~/work/ots738/out/` and `~/work/ots738b/out/`), not from the issue comments. Where a comment and a raw file disagreed, the raw file is used and the difference is listed under "Where the comments differ". Nothing was rerun to produce this receipt. The table was derived by reading the raw files with `~/work/ots738/score738.py table`, which only reads.

## Decision

Production goes to `PARALLEL=24`. The MD gave this decision on OTS-738 (order at 04:34Z, approval at 04:39Z). Applying it is OTS-763 and is not part of this receipt.

- On the Multica-shaped mix, aggregate decode is 165 to 176 tok/s at N=8 (the current setting), 225 at N=24 (+37% over N=8), and 239 at N=32 (+6% over N=24).
- Greedy output is exact. Every item's `token_sha` matches the N=8 control at N=8′, 8″, 12, 16, 24 and 32.
- N=48 and N=64 hit `NoRoom` failures and are not valid results.
- N=32 has zero failures but only 1.6 GiB of memory margin, and per-stream minimum falls to 4.3 tok/s. The MD chose 24 over 32 for that reason.

## Setup

- Image: `tensorfold-qwen38:ots295-head-45cf3f8c`, `sha256:876322c4e871fd300fbca8968e69e8c40a7e24c4760f6f1e057e15412b6aa1f3`. Every cell's `image-id.txt` records this digest.
- Only `--parallel` varied. `env.txt` is byte-identical across all nine cells that booted (the same md5 in nine cells). `cmd.json` differs only in the `--parallel` argument. Shared flags: `--context 262144 --max-tokens 32768 --temperature 1.0 --top-p 0.95 --top-k 20 --thinking --kv-dtype fp8 --vision --vision-max-images 50 --vision-max-videos 4 --vision-image-tokens 16384`.
- Workloads:
  - `mix-cold`: 128 items of 6.2k to 8.3k tokens with a shared 6.1k-token system prompt. `max_tokens` is 512. Greedy and seeded. All 128 are queued at t=0 with N in flight.
  - `mix-resume`: the same file run again.
  - `short`: `bench_concurrent.py` with N streams and 256 tokens, prompts `code` and `chat`.
- Windows:
  - W1 (`ots738`): leg start 2026-12-05 01:34:03Z, driver exit 02:29:33Z (rc 0). Production restored and healthy at 02:31Z.
  - W2 (`ots738b`): leg start 02:51:59Z, driver exit 03:36:30Z. Production restored at 03:38:10Z. The `gpu.lock` holder check passed (holder pid 3380895, started after the driver exit). Production ran `PARALLEL=8` again after both windows.

## Results

`mix-cold` and `mix-resume` are aggregate output tok/s over 128 items. Short decode is aggregate tok/s, code / chat. Per-stream is the `mix-cold` median and minimum. TTFT is the `mix-cold` p50 and p95 in seconds. Draft acceptance is the `mix-cold` ratio from the MTP counters. Memory min is `MemTotal − peak_used_gib` from each cell's summary. Boot pool is the `sequence memory` line from `boot-lines.txt`.

| N | cell (window) | mix-cold agg | mix-resume agg | short code / chat | per-stream median / min | TTFT p50 / p95 s | draft acc | mem min GiB | boot pool GiB | failed cold / resume | exact vs N=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 08-1 (W1) | 164.8 | 177.7 | 435.6 / 406.4 | 23.2 / 11.6 | 0.84 / 5.48 | 0.683 | 22.2 | 26.32 | 0 / 0 | control |
| 8′ | 08-6 (W1) | 137.6 | 153.5 | 439.3 / 401.4 | 23.4 / 7.1 | 2.67 / 6.81 | 0.677 | 20.8 | 27.01 | 0 / 0 | yes |
| 8″ | 08-3 (W2) | 176.0 | 177.5 | 440.6 / 401.7 | 23.6 / 17.8 | 0.80 / 5.42 | 0.688 | 22.5 | 26.43 | 0 / 0 | yes |
| 12 | 12-2 (W1) | 149.1 | 153.2 | 503.8 / 456.5 | 15.4 / 7.7 | 1.85 / 8.65 | 0.746 | 20.2 | 25.01 | 0 / 0 | yes |
| 16 | 16-3 (W1) | 151.3 | 178.3 | 381.6 / 341.8 | 12.3 / 5.5 | 2.78 / 11.47 | 0.747 | 18.0 | 24.76 | 0 / 0 | yes |
| **24** | 24-1 (W2) | **225.3** | 224.0 | 644.1 / 576.0 | 10.3 / 7.9 | 1.04 / 16.14 | 0.799 | 15.0 | 24.44 | 0 / 0 | yes |
| **32** | 32-2 (W2) | **238.8** | 236.7 | 720.9 / 619.3 | 8.4 / 4.3 | 1.18 / 21.51 | 0.800 | 11.6 | 23.17 | 0 / 0 | yes |
| 48 | 48-p (W2 probe) | 0 (128 of 128 failed) | 210.6 (90 failed) | 663.4 / 575.1 (19 and 24 failed) | n/a | n/a | 0.823 | 9.2 | 21.23 | 128 / 90 | not valid |
| 64 | 64-p (W2 probe) | 213.0 (94 failed, 34 ok) | 3.6 (127 failed) | 643.3 / 544.7 (80 and 81 failed) | 9.3 / 4.9 (34 ok items) | 14.31 / 25.59 (34 ok items) | 0.805 | 8.9 | 19.09 | 94 / 127 | not valid |

Notes on the table:

- The N=24 and N=32 cells in W1 (`24-4`, `32-5`) never booted. The launcher's range check rejected them with `[start.sh] ERROR: PARALLEL is 1 to 16, not 24` (and `not 32`). W2 ran those two cells after the range was widened to 1..64 by `docs/ots738/recipe/start-parallel-1-64.patch`. The table uses the W2 cells for 24 and 32.
- Memory min is not a sampled `MemAvailable` minimum. It is `MemTotal − peak_used_gib` from each cell's summary. The boot-time `MemAvailable` readings in `leg.log` are a different measure.
- TTFT p50 and p95 are computed from the per-request data in `mix-cold.json` by `score738.py` (index-rounded percentile). The summary files record p90 only.
- The 48 and 64 rows are probes. Their short-decode aggregate is reported as the raw figure even though the requests failed.
- The `NoRoom` line counts at N=48 and N=64 are 527 and 764. These match `oom-count.txt` and the `NoRoom` lines in `server.log`.

## Exactness

The per-item greedy `token_sha` is compared with the N=8 control (`08-1`) for all 128 items. Every item matches at N=8′, N=8″, 12, 16, 24 and 32. The N=48 and N=64 runs are void because their requests failed.

## The N=48 wall

- At N=48, `mix-cold` fails all 128 requests. `mix-resume` fails 90, and short decode fails 19 (code) and 24 (chat).
- At N=64, `mix-cold` fails 94 and `mix-resume` fails 127. Short decode fails 80 (code) and 81 (chat).
- The failures are `error.NoRoom`. The memory minimum at these N is 9.2 GiB (N=48) and 8.9 GiB (N=64). Both are below the engine's 10 GiB growth floor. The boot log reports `sequence memory ... 10.0 GiB kept free`.
- The boot pool shrinks by about 0.4 GiB per extra stream (26.32 GiB at N=8, 19.09 GiB at N=64).

## Conditions for the decision

- The sweep used about 7k-token prompts with 512-token replies. Long agent turns (30k tokens or more, with long replies) reserve more memory per stream. Real traffic can hit the floor at a lower N than this sweep showed.
- Production launcher range: the recipe `start.sh` must accept 24. The patch `docs/ots738/recipe/start-parallel-1-64.patch` changes the range check at line 35 from `1..16` to `1..64`. Without it, a `PARALLEL=24` launch fails with the error above.
- Canary and rollback (MD decision, OTS-763): watch for 24 hours. Any `NoRoom` in real traffic, or memory below 11 GiB, rolls back to N=16, with Junior Engineer at 12 concurrent tasks.

## Where the comments differ from the raw files

- The OTS-738 result comment gives 22.5 GiB as the N=8 memory minimum. That is the value for run 8″ only. The raw values are 22.2 (8), 20.8 (8′) and 22.5 (8″). The table lists all three.
- The result comment gives N=12 TTFT p95 as 8.7 s. The raw value is 8.65 s.
- The result comment's "boot pool" column is consistent with the raw `sequence memory` lines. Only the 8′ run (27.01 GiB) is missing from it.
- The result comment says N=24 and N=32 "never booted". That is true of W1 only. Their cause (the 1..16 range check) is in `leg.log` and is recorded above. W2 measured both.

## Raw sources (spark6)

- W1 cells: `~/work/ots738/out/<cell>/` (`08-1`, `12-2`, `08-6`, `16-3`, `24-4`, `32-5`). Driver log: `~/work/ots738/out/leg.log`. Window log: `~/work/ots738/window738.log`.
- W2 cells: `~/work/ots738b/out/<cell>/` (`08-3`, `24-1`, `32-2`, `48-p`, `64-p`). Window log: `~/work/ots738b/window738.log`. Restore and holder check: `~/work/ots738b/restore738-launcher.log`.
- Scorer (reads only): `~/work/ots738/score738.py table <out-dir>`.
- Driver scripts and launcher copies: `docs/ots738/` in this repo.
