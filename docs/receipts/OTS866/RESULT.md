# OTS-866: patch 0060, the production 0020 drafting group (PROPOSE / CONTINUE / DEPTH_SHARED / PRODUCT_STREAMS)

Spark6 leg of OTS-695 / OTS-179, one GPU-lock window on 2026-12-05 to 2026-12-06. Every figure below is
from this leg's own arm directories (`~/work/OTS-866/out/<arm>/<c>/<run>/`: boot logs, `env.txt`,
`lever-env.txt`, `zgold.json`, `dec.jsonl`, `ttft.out`, `resume.json`, `mt_b2b.jsonl`) or from the leg
log `out/leg.log` (tracked here as `leg.log`, with the window's scripts in `ots866-evidence.tgz`).

## Tested head and settings (read these first)

- Image: `tensorfold-qwen38:ots866-0060`, id
  `sha256:da66c54924e81bccaedf0943caa08e9ed950ee4ec4322aac5b9d11f7ef3f4307`, created
  `2026-12-05T22:54:01Z`, label `tf.patches 4144696f21e3` (the r5-kvtier series).
- One image, composed tree `5758061d` (head `67c7b8fe8a`); the ENV is the only A/B difference.
- Checkpoint and serve shape: production's served shape (`~/work/OTS-866/checkpoint.env` states the
  registered PROMOTE levers of the resynced head; the boot shape is production's own).
- Lever definitions, exactly as the arms' `lever-env.txt` proves them:

  | arm | `TF_FLASHNEXT_` settings |
  |---|---|
  | A = lever OFF | `DRAFT_PROPOSE` and `DRAFT_CONTINUE` unset, `DRAFT_DEPTH_SHARED=0`, `PRODUCT_STREAMS=16` |
  | B = lever ON | `DRAFT_PROPOSE=0.05`, `DRAFT_CONTINUE=0.20`, `DRAFT_DEPTH_SHARED=7`, `PRODUCT_STREAMS=8` |

- Order, one fresh boot per cell: a refusal boot (`PROPOSE` set, `CONTINUE` unset), then c1 `A B B A` and
  c8 `B A A B`. The refusal boot confirms the split stop lines are enforced at startup: the engine refuses
  `PROPOSE` without `CONTINUE` by name.
- Environment-as-difference proof: each cell's `ARM-PROOF` line shows only the four lever names differ, and
  the engage log carries the two draft-stop clauses on every B boot and nothing on every A boot.

## Headline

**Patch 0060's production drafting group is a measured win at the single-stream level and flat at eight,
with no regression at any level and byte-identical output.** At C=1 the lever is +4.3 percent per-stream
decode; at C=8 it is +0.31 percent (inside noise). TTFT is unchanged (1k a touch better, 8k within noise).

## The concurrency table (per-stream decode, ABBA-averaged over the two runs)

| C | A per-stream tok/s (mean of pass1,pass2, both runs) | B per-stream tok/s | B/A | verdict |
|---|---|---|---|---|
| 1 | 109.97 | 114.70 | **+4.30%** | win |
| 8 | 41.16 | 41.28 | +0.31% | flat (inside noise) |

Raw DEC cells behind the means (per-stream median, pass1 / pass2):

| cell | C | pass1 | pass2 |
|---|---|---|---|
| A c1 run1 | 1 | 109.72 | 109.69 |
| B c1 run1 | 1 | 114.38 | 112.24 |
| B c8 run1 | 8 | 41.21 | 41.54 |
| A c8 run1 | 8 | 41.65 | 40.63 |
| B c1 run2 | 1 | 117.17 | 115.01 |
| A c1 run2 | 1 | 110.12 | 110.34 |
| A c8 run2 | 8 | 41.53 | 40.82 |
| B c8 run2 | 8 | 40.97 | 41.42 |

Both B c1 runs exceed both A c1 runs (114.38/112.24 and 117.17/115.01 against 109.72/109.69 and
110.12/110.34), so the c1 win separates the arms rather than riding a pass. The c8 cells interleave
(A c8 run1 41.65/40.63 straddles B c8 run1 41.21/41.54), which is what "flat" reads as.

## TTFT (cold, idle)

| prompt | A med s | B med s | B/A |
|---|---|---|---|
| 1k | 0.487 | 0.468 | -3.90% |
| 8k | 2.819 | 2.840 | +0.76% |

The 8k difference is within the pass-to-pass spread; the lever does not move cold prefill.

## Exactness and replay

- Golden: every one of the eight cells reports `6/6 identical` to `in/zgold-base-c1.json`.
- Multi-turn replay: `MT` reports `replay_identical 8 of 8` on every cell; per-replay TTFTs are in each
  `mt_b2b.jsonl`. The turn order is identical across arms, so the lever changed no reply.
- Resume: `RESUME` lines present for c1 cells (fresh and resumed both measured); the two request ids and
  times are in the leg log.

## What this leg establishes, and what it does not

- Establishes: on production's own checkpoint and served shape, patch 0060's drafting group is a
  single-stream win (+4.3 percent) that costs nothing at eight streams and moves no token. The split-stop
  contract (PROPOSE requires CONTINUE) is enforced at startup.
- Does not establish: this leg covers c1 and c8 only, on one box (spark6, GB10, driver 580.178.04).
  Levels 2 and 4 are not in this leg. The eight-stream cell is inside noise, so 0060 carries no measured
  eight-stream gain here.
- Production was restored by the window after the leg (`out/restored/`, `restore807-launcher.log`); the
  leg's own `leg866.rc` is 0 and the window marker `WINDOW866-DONE` is written.

## Evidence map

- `leg.log` - the leg's full stdout (BOOT / ARM-PROOF / GOLD / DEC / RESUME / MT / TTFT / CELL-DONE
  lines and the two draft-stop clauses).
- `ots866-evidence.tgz` - `out/leg.log`, `leg866.sh`, `leg866.nohup`, `leg866.rc`, `image.id`,
  `checkpoint.env`, `Dockerfile.dev`, `build.sh`.
- On the box, uncollected: `~/work/OTS-866/out/<arm>/<c>/<run>/` (the raw cells), `leg866.sh`,
  `restore807-launcher.log`.
