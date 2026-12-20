# How the Qwen3.8 Flash Next repo works

Read this before any code. It records what the repo is, how the parts fit, what was decided and why, and what is in
flight. Keep it current: any change that makes a decision, changes the architecture or finishes a milestone updates
this file in the same commit (org-delivery-hygiene, "Every repo has docs/HOW-IT-WORKS.md").

## 1. What it is and who uses it

- **The live serve (`production` branch):** the Qwen3.8 Flash Next engine on spark6 at `:8888`, container
  `qwen38-flash-next-tf`, INT4-AutoRound checkpoint, fp8 KV, `--parallel 6` concurrent streams at a 262,144-token
  window (6 is the max that boots at reserve 6; OTS-1111/OTS-1152). The LiteLLM router (CT105) and agents send requests to it; sparkDash (CT111) polls it.
- **The chase (`main` branch):** the in-dev Zig engine, our levers carried as numbered `.patch` packages on upstream
  TensorFold main. When it matches or beats `production/SPEED-TARGET.md` at 1, 2, 4, 6 and 8 streams, the
  composition replaces production and the `production` branch retires. It does not yet: measured 2026-11-24 on the
  forty-patch build `r5dev40`, 0.922 geometric mean decode, 11-18 percent worse cold prefill, 1.5-12.5 percent
  worse warm turn (`docs/receipts/ParityAB/`, `ParityGap/`).
- **Users:** Adam and the Multica agents (via the router); the serve is `qwen3.8-local` in the fleet.
- This is not an engine fork: upstreamable work goes to `github.com/ashhart/TensorFold`; local-only patches are the
  exception that needs an argument (`PROMOTION-RULES.md`).

## 2. Map

| Path | What |
|---|---|
| `scripts/qwen38/README.md` | The SSOT for the serve: env of record, the series, each lever's measurements. Read after this file. |
| `scripts/qwen38/zig/target/env/` | The environment of record: `dev.env` (our arm), `prod.env` (production's complete record, 116 rows), `register.env` (the worklist), plus the gates (`check-dev-env.py`, `check-env-coverage.py`, `check-register-evidence.py`, `check-knob-cites.py`, `check-prod-env.py`, `check-launcher-sync.py`, `check-launcher-contract.py`). |
| `scripts/qwen38/zig/qwen6-start.sh` | The repo's dev launcher (box copy `~/qwen6-start.sh` on spark6). The production launcher `~/qwen6-start-prod.sh` lives only on the box. |
| `scripts/qwen38/zig/target/build_patches.sh` | Builds a patch package into an image (`build_patches.sh TAG git://192.168.99.16/up-pr/tf <base-sha> <package>`). |
| `scripts/qwen38/zig/bench/` | Benchmarks: `ttft.py` (first-class TTFT), `zab_rm.sh` (interleaved A/B + RigMark), `evict_replay.py`, `prefill_fresh.py` (in `scripts/qwen38/`). |
| `scripts/quality/` | The quality harness (GSM8K, MMLU-Pro, HumanEval, echo) that closed the r2 defect. |
| `scripts/ops/qwen-canary-readout.sh` | The OTS-763 24 h NoRoom canary readout (OTS-791). |
| `scripts/qwen38/serve/` | Serve supervision: `serve-supervise.sh`, `serve-evidence.sh`, `serve-holdsync.sh`, `qwen38.conf` (OTS-733). Same bytes live in the GLM repo; change in both or neither. |
| `patches/` | Every change we own, as numbered `.patch` files per package, each with `RECORD.md`, `SHA256SUMS`, `apply.sh`. `main-57554ff216-r5-dev` (the round-2 checkpoint resync on upstream `57554ff216`, 44 patch files, OTS-1907/1929/1909/1986, merged by OTS-1911) is the `main` dev composition; `main-5db64b793e-r5-dev` (the OTS-488 resync) is the source series it was re-seated from, and `main-b25ea98de-r5-dev` the one before that. Older packages (`main-1ece6e6db-r5*`, `1.2.6`, `1.2.7`) stay as provenance and alternatives. |
| `upstream/` | Parked recipe-PR packages and the Zig/TensorFold PR records; `compile_batch.py` writes batch texts. |
| `docs/` | The working docs: `ENV-REGISTER.md`, `KNOB-COVERAGE.md`, `KNOB-SCREEN.md`, `OPEN-PR-COVERAGE.md`, `INT4-PORT.md`, `SPEED-TARGET-1.2.6.md`, `PRODUCTION-INVENTORY.md`, `SERVE-SUPERVISION.md`, `PROMOTION-COMPLIANCE.md`, `PROVENANCE.md`, `WINDOW-MARKERS.md`, `RESTORE-HOLDER-RUNBOOK.md`, `GB10-THERMAL-BENCHMARK-METHODOLOGY.md`, `UPSTREAM-WATCHLIST.md`, `RECIPE-PATCHES-VS-UPSTREAM.md`, plus the pre-registered specs (`FP8-KV-QUALITY-EVAL.md`, `DECAYED-RESUME-REAL-TRAFFIC-LEG.md`, `LOOPED-ADAPTER-DESIGN.md`). |
| `docs/receipts/` | The tracked evidence: 1,010 tracked receipt files (1,011 including `INDEX.md` itself), the count `scripts/check-receipt-index.py` checks. A fresh clone cites this instead of the gitignored `work/`. |
| `archive/` | Retired forks kept as git bundles (`tensorfold-levers124`, retired 2026-11-12). |
| `PROMOTION-RULES.md` | How an env row or launcher option becomes a default (measured winner promoted in the commit that carries its cells). |
| `HANDOVER-2026-11-25.md` | The campaign handover: final state and the outstanding work order. |
| `production/` (in the `legacy` tree) | The image build, launcher, `SPEED-TARGET.md`, the FP8 drafter overlay tool. |

**Branches.** `legacy` (the renamed `production`, OTS-1111 phase 3) is frozen and its history is unrelated to
`main`'s: read it in its own worktree (`git worktree add work/legacy legacy`), never by switching this checkout. `main` is the integration
point. Work branches are temporary: the moment a lever measures beneficial it joins the composition, its env row and
launcher default promoted in the same commit.

Data flow: upstream TensorFold main + the recipe -> `patches/` composition -> image built by `build_patches.sh` ->
spark6 serve `:8888` -> benchmarks and receipts -> `docs/receipts/` -> `dev.env`/`prod.env` rows and the docs.

## 3. How it runs

- **Type-check first (no laptop compiles):** on `paperclip.ots-int.net` under `flock -w 14400 ~/work/host.lock`,
  `zig build compile-config-server -Dtarget=aarch64-linux-gnu` cross-compiles the real CUDA server with no nvcc and
  no GPU (about 3.5 min cold, about 10 s to a first error). A box build is 7.5 min and a failed one silently drops
  its arms from a queued run.
- **Image build:** `scripts/qwen38/zig/target/build_patches.sh TAG git://192.168.99.16/up-pr/tf <base-sha>
  <package>`; `scripts/qwen38/zig/build_zig_ots.sh` builds the serve. BuildKit serves a cached fetch keyed to the
  command string's ref, so build with a unique ref per attempt.
- **Boot / dev arm:** `scripts/qwen38/zig/qwen6-start.sh` (box copy `~/qwen6-start.sh`): same image and serve as
  production plus the dev defaults (`CHECKPOINT=int4`, `KV_DTYPE=bf16`, `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8`, the
  persistent KV tier). Boot 83-90 s at one to eight streams; holds the box's GPU lock while it runs.
- **Production restart:** on spark6, `flock -o -n -E 75 ~/work/gpu.lock` around the recipe's `stop.sh`, then
  `LOCK_HOLDER=0 qwen6-start-prod.sh` (`docs/SERVE-SUPERVISION.md`). The recipe's `stop.sh` STOPS AND REMOVES the
  container; starting again uses the launcher, never `docker start`.
- **Supervision:** user-systemd units `<name>-supervise.service` (auto-restart with backoff, at most 3 an hour) and
  `<name>-evidence.service` (logs + per-minute memory rows) on the box, a `serve-holdsync.sh` cron on forge;
  `docs/SERVE-SUPERVISION.md`. The container itself runs `RestartPolicy=no`.
- **GPU windows:** booked through the shared OTS-391 queue (all Spark legs back to back). Windows stop their arm
  container on exit and do NOT restore production (owner 2026-11-25); `scripts/ops/` and the drivers arm a detached
  `gpu.lock` holder (`docs/RESTORE-HOLDER-RUNBOOK.md`).
- **Benchmarks:** every comparison is an interleaved HTTP A/B on fixed prompts (3 passes an arm, alternating order)
  at 1, 2, 4, 6 and 8 parallel streams, one fresh boot per setting per level, TTFT and RigMark included
  (`PROMOTION-RULES.md`, `AGENTS.md`); a change ships only with replies byte-identical to the image it replaces
  (golden 6/6) and no measured regression. sparkDash is stopped and `:8888` firewalled for every window (owner
  2026-10-11); record GPU start temps (`docs/GB10-THERMAL-BENCHMARK-METHODOLOGY.md`).
- **Host gates (repo, no GPU):** `scripts/check-patch-packages.sh`, `scripts/check-python.sh`,
  `scripts/qwen38/zig/target/env/check-env-coverage.py --table <tree>/zig/src/platform/environment.zig --dev ...
  --register ... --scopes flashnext,cuda,common`, `scripts/qwen38/zig/target/env/check-dev-env.py`,
  `scripts/qwen38/zig/target/env/check-register-evidence.py`, `scripts/qwen38/zig/target/env/check-knob-cites.py`,
  `scripts/qwen38/zig/target/env/check-prod-env.py` (prod side), `scripts/check-receipt-index.py`,
  `scripts/qwen38/zig/target/env/check-launcher-sync.py` and `.../check-launcher-contract.py`,
  `scripts/check-patch-reverts.py SERIES_DIR`. All listed with their contracts in `AGENTS.md` ("Gate").
- **Secrets (paths only, never values):** the box-side launchers and env live under `~` on spark6
  (`~/upstream-serve/` - `start.sh` + `upstream.env` - is production's launcher; `~/qwen6-start-legacy.sh` and
  recipe `~/qwen-zig-prod` are the rollback; serve logs `~/qwen38-logs/` per `qwen38.conf`); the `:8888`
  firewall helper is spark1's `~/fw8888.sh`; the repo carries only the env of record and no credentials. The
  upstream identity is the owner's `BadAd84` GitHub noreply address (`AGENTS.md`, "Identity").

## 4. Decisions log (newest first)

- 2026-12-15 - `TF_CACHE_EVICT=decayed_resume` retired as a default candidate: the OTS-988 real-traffic replay
  ABBA on spark6 (`c7d87802`, tree `3742cf5e`, trace `c3cbb03d…`) FAILed a valid run on resumed hit rate
  -0.108 (0.8362 -> 0.7284, floor 0) and cached-token ratio -0.065, with the arm demonstrably engaged (boot
  `credited_victims` 143 and 150 on B against 0 on A, evictions counted only under each arm's own policy), exact
  8/8 per arm and 99-COLD clean. `TF_CACHE_EVICT=main` stays the default; 0053/0054/0055 stay on `main` as an
  opt-in knob, off, and the 0053 eviction counters stay useful. Senior verdict DROP, so OTS-407's "a null is not
  a retirement" rule does not reopen it - this is a measured negative. Receipt
  `docs/receipts/OTS-988-decayed-resume-real-traffic/`. No `production` change, no hotfix port - OTS-988, OTS-1743.
- 2026-12-10 - OTS-488 Stages 1-2 resync onto upstream `5db64b793e9f` (`patches/main-5db64b793e-r5-dev`, 45 patches, composed tree `6af02489d7fd`): unified `main` (`0004` Windows fix, `0046` `packers_max=16`, `0051`-`0055`, `0060` contract `SMS`/`ABSENT` + `qmmf_ld` 13.3 receipts) and `checkpoint-resync-qwen` (`0050`, `0056`, `0057`/`0051`, `0058`/`0060`, `0059`), retired upstream-merged `0001` (#4075), `0014` (#3218), `0024` (#5738), `0042-single-slice` + `0043-round-prof` (#5704, keeping `cuda_part_rows_test.zig` as `0042-part-rows-test.patch`), updated `dev.env`/`checkpoint.env`/`register.env`/`qwen6-start.sh`/`zprof.sh` for `TF_CUDA_CARVEOUT=1` (OTS-1063 + #2763), `TF_FLASHNEXT_ROUND_PROFILE=0`, `MTP_WEIGHTS=checkpoint`, and 136 new `5db64b793e` table rows (`docs/receipts/EnvDefaults488/sites.txt`); Stage 3 GPU legs queued before `main` merge - OTS-488.
- 2026-12-06 - The stale sm_121 contract records repaired as 0060 in the r5-dev composition - OTS-777.
- 2026-12-05 - `PARALLEL=24` rejected and rolled back to 8: the OTS-763 24 h canary hit `NoRoom` on real
  30-70k-token agent prompts (OTS-738's ~7k-token sweep prompts passed N=24/32 and missed that prompt-cache
  exhaustion); in the OTS-738 sweep N=48 and N=64 both hit `NoRoom`; OTS-798 is sizing a middle value (S1 memory
  model OTS-799 done, its S2 GPU leg OTS-800 parked in backlog per OTS-984) - OTS-738, OTS-763, OTS-792, OTS-798.
- 2026-12-03 - `TF_QMMF_LDO=1` promoted into `dev.env` on the spark6 leg's receipt (golden 6/6, 0/84 reply slots
  differ, engaged on B only); 0052 re-cut as its own strided kernel family, engine default off - OTS-601.
- 2026-12-03 - Production inventory recorded with a SHA-pair header (origin/production `45cf3f8c66`, image
  `tensorfold-qwen38:ots295-head-45cf3f8c`) - OTS-565 §3, OTS-719.
- 2026-12-01..03 - `TF_CACHE_EVICT=decayed_resume` merged on main as 0053/0054/0055; the real-traffic replay leg
  (OTS-988) must not run without a booked spark6 window - OTS-597, OTS-632, OTS-905.
- 2026-12-08 - Production serve fixed at `--parallel 6` / reserve 6 (the max that boots: 7 needs 33.8 GiB against
  the 32.7 left; at reserve 10 even 8 is refused) and the supervisor's restart rebuilt: one `start.sh restart`
  under `flock -o -n -E 75 ~/work/gpu.lock` with the /health wait inside the flock (rc 75 if a window holds the
  lock, exit 1 if the container dies or no 200 in ~3500 s). The old `restart && sleep 12 && LOCK_HOLDER=1
  start.sh` collided on the container name and failed under `set -e`, and the conf's `prod_image()` still read
  `~/qwen6-start-prod.sh`, so the supervisor sat `paused` from 11:19Z with production unsupervised - OTS-1152.
- 2026-12-08 - Production switched to the stock-upstream p4 serve (OTS-1111): upstream `1bf3aca1` + the 13-patch
  OTS-1111 series (INT4-AutoRound load, fp8 attention caches, the fp8 kept-state copy, the head's cache in the
  engine's format, 16384-token images, the fp8 KV_PAGES sizing), image `up-1bf3aca1-p4`, served by
  `~/upstream-serve/start.sh` at fp8/`--parallel 6`/262144/vision 16384/reserve 6 under Adam's B default
  (≥6 streams). Golden 6/6 identical to the recipe serve; decode ~44-51 tok/s, prefill ~4.9 s at 13.3k. The
  recipe's `ots295-head-45cf3f8c` (p8, MTP overlay) is the one-command rollback - OTS-1111.
- 2026-12-08 - Phase 3: the `production` branch and its names became `legacy` (the ref deleted, the head pushed as
  `legacy` at the same SHA `45cf3f8c66be`, the image tagged `tensorfold-qwen38:legacy`, the launcher copied to
  `~/qwen6-start-legacy.sh`, which keeps the container name `qwen38-flash-next-tf` so a rollback replaces the
  serve). "Production" now means the stock-upstream p4 serve
  above; `legacy` is the frozen reference for cross-reference A/B legs until `main` reaches parity with
  `production/SPEED-TARGET.md` in its tree at 1/2/4/6/8 streams, then it retires - OTS-1111.
- 2026-11-29 - Production hotfix: a state dropped mid-pass is left out of the pass note - OTS-295.
- 2026-11-27 - The int4 draft head re-landed (0046/0047 with the chunked loader and five pin rows) after the
  URGENT revert of the degenerate-logits build - OTS-127, OTS-128.
- 2026-11-26 - Campaign decision: production stays as the live serve; GPU work moves to the dedicated box and the
  re-seat onto current upstream main carries the speed chase - `HANDOVER-2026-11-25.md` (issue key unknown).
- 2026-11-24 - The dev arm defaults to `KV_DTYPE=bf16`: fp8 KV is lossy by design (about 98.8 percent top-1
  agreement) and was the one lever that moved the dev engine's replies; `KV_DTYPE=fp8` restores it - owner 2026-11-24,
  `scripts/qwen38/README.md`; fp8-KV divergence triaged on OTS-541, OTS-543, quality eval spec OTS-562.
- 2026-11-24 - One lever an arm, before any number leaves this repo: a published figure names the ONE setting it is
  attributed to - `PROMOTION-RULES.md`, born from upstream #4803's confounded arms (OTS-244).
- 2026-11-24 - No copying: no source file, kernel or substantial block is copied into this repo from another
  project; `docs/PROVENANCE.md` lists what already did - `AGENTS.md` (the rule exists because #4183's int4 kernel
  was another project's Apache-2.0 file; OTS-113).
- 2026-11-23 - The recipe-PR route is closed; `ashhart/TensorFold` main is the only upstream contribution target -
  owner 2026-11-23, `AGENTS.md`; issue key unknown.
- 2026-11-23 - Work branches are temporary; no measured win may live only on a branch - owner 2026-11-23,
  `AGENTS.md`; issue key unknown.
- 2026-11-12 - `production` is frozen (hotfixes only) and `main` is the in-dev line - owner 2026-11-12,
  `AGENTS.md`; issue key unknown.
- 2026-10-08 - Repo split out of ots-infra (the history up to the split stays there) - issue key unknown
  (pre-Multica).
- Rejected: `PARALLEL=48` (NoRoom in the OTS-738 sweep); the 0041 64-column prompt-tile port (refuted by the
  five-level A/B, `docs/receipts/PrefillKernelPort/RESULTS.md`, issue key unknown);
  `TF_FLASHNEXT_SHARED_DRAFTS` (retired, OTS-105); `DECODE_GRAPH=1` and `ATTN_LANES=1` (measured level at all five
  levels, not promoted, `HANDOVER-2026-11-25.md`, issue key unknown).

## 5. Work done

- 2026-10-08 - Split from ots-infra; the two-box comparison (recipe's Zig release on spark6 vs production spark4) -
  issue key unknown (pre-Multica).
- 2026-10/11 - The zmerge image series (zmerge2, zmerge3, ... zmerge8) culminating in production's
  `zmerge8-kfix-e5139fcd` (the 64K boot fix); the `production` branch carries the engine source its image was
  built from (TensorFold at `5c3e3e29`, file-for-file compared) - issue key unknown.
- 2026-10-24 - The GB10 thermal envelope measured: clocks sag ~4 percent in 50 s, settle 2170-2200 MHz at 80-83 C,
  `nvidia-smi -lgc` above the curve is a no-op - `docs/GB10-THERMAL-BENCHMARK-METHODOLOGY.md`; issue key unknown.
- 2026-11 - Speed levers #1-#7 receipted through the OTS-41 GPU queue: int4_prompt_kernel dispatch (OTS-32), the
  zero-slice memset drop + per-part round profiler (OTS-34), the qmmf FP8G trio (OTS-35), the INT4 MTP draft head
  (OTS-38), the shared-expert `[gate; up]` stitch (OTS-39).
- 2026-11-06..27 - The INT4-AutoRound port (OTS-103, OTS-121, OTS-123) and its re-qualification (OTS-341); upstream
  #4183 (int4 W4A16 kernel for GPTQ routed experts + LM head) merged 2026-11-27 (OTS-113).
- 2026-11-10 - Upstream #5265 absorbed: re-seat onto the new base, `TF_FLASHNEXT_SHARED_DRAFTS` retired - OTS-105,
  OTS-106.
- 2026-11-23 - The quality window closed the r2 defect (a few-shot example answered instead of the question, caused
  by 0008's shared-direct write-back, fixed in r4) on r5: GSM8K 484/500 on each arm, echo 1/500, MMLU-Pro 75.2/75.1,
  HumanEval 87.2/82.3 over all 1,664 items - `docs/INT4-PORT.md`, `docs/receipts/Int4Window/`; issue key unknown.
- 2026-11-23 - Docs audit, receipts index and its gates landed (OTS-17, OTS-19, OTS-20, OTS-23, OTS-33, OTS-36,
  OTS-402, OTS-404).
- 2026-11-24 - The parity A/B on `r5dev40` (arm D): 0.922 geometric mean decode, 11-18 percent worse cold prefill,
  1.5-12.5 percent worse warm turn - `docs/receipts/ParityAB/`, `ParityGap/` (OTS-24 umbrella).
- 2026-11-25 - The `ks41n` attribution windows: the prefill gap is production's captured Triton prompt-matmul
  staging; the decode gap is 41.1 percent of the decode span in the `qmmf<3>` FP8G projections -
  `docs/receipts/DecodeProfile/`; issue key unknown (narrative in `HANDOVER-2026-11-25.md`).
- 2026-11-26 - Upstream merges: #3523, #4075, #4799, #4801 (our commits, credited); #2762 merged (OTS-638);
  #5396, #5738 merged (OTS-237, OTS-540); #6471 quiesce test merged (OTS-837).
- 2026-11-27 - The int4 draft head re-landed on main - OTS-127.
- 2026-11-29..12-03 - The eviction stack (decayed_resume, 0053-0055) and the TF_QMMF_LDO promotion -
  OTS-597, OTS-632, OTS-601.
- 2026-12-05 - The PARALLEL sweep N=8..64 (OTS-738), the N=24 production switch + 24 h canary (OTS-763), the canary
  readout script (OTS-791), the docs refresh (OTS-792, OTS-793).
- 2026-12-06 - The 0060 sm_121 contract repair merged (OTS-777); the fp8-KV task-level quality eval's Stage 2
  spark6 window ran with VERDICT PASS and its driver merged (OTS-562, with the OTS-561 sandbox-time-limit prep);
  the decayed-resume real-traffic replay leg staged (OTS-905).

## 6. Current state and open work

- **Live:** production on spark6 `:8888` is the stock-upstream p4 serve (`tensorfold-qwen38:up-1bf3aca1-p4`,
  `~/upstream-serve/start.sh`, `--parallel 6` at reserve 6 - the max that boots; OTS-1111), supervised by the
  OTS-733 units (`qwen38.conf` fixed for the upstream stack by OTS-1152: its restart is one `start.sh restart`
  under the GPU lock with the /health wait inside it). The legacy image/rollback is recorded in
  `docs/PRODUCTION-INVENTORY.md`; read the box (`docker ps`) rather than trusting one doc.
- **Dev arm:** the composition `patches/main-57554ff216-r5-dev` (44 patch files on upstream `57554ff216`, the
  round-2 checkpoint resync; GPU-qualified on OTS-1910, merged with its `dev.env` by OTS-1911); `dev.env` has a cited verdict for all 142 rows; the parity figures on record are from the
  2026-11-24 `r5dev40` windows, and `HANDOVER-2026-11-25.md`'s sequence (re-measure after the re-seat, then target
  the `qmmf<3>` projections and the Triton staging) is the standing plan.
- **In flight (Multica project "Qwen3.8 Flash Next TensorFold"; snapshot as of 2026-12-07, run `multica issue list
  --project <project-id>` for live state):** the long-prompt PARALLEL sweep N=8/12/16 (OTS-798, in progress; S1
  memory model OTS-799 done, its S2 GPU leg OTS-800 parked in backlog with the other Claude-owned GPU legs per
  OTS-984); the decayed-resume real-traffic ABBA (OTS-988) is closed - FAIL on a valid run, the lever retired as
  a default candidate and kept opt-in off (receipt `docs/receipts/OTS-988-decayed-resume-real-traffic/`, OTS-1743);
  upstream PR rounds on #5704, #3218, #2763 and issue #6216 (OTS-626, OTS-254, OTS-627, OTS-684, in review;
  OTS-642 and OTS-176 blocked); the Lever #1 int4_prompt_kernel upstream candidate (OTS-172, in progress, with
  OTS-892 and OTS-175 in backlog); the logprobs upstream PR (OTS-790, in progress); the GLM port-multi-fill packet
  and its owed spark1-3 leg (OTS-212 in review, OTS-852 in backlog); the TP>1 rank-group receipt tooling
  (OTS-687, in review); the upstream-ledger reconcile (OTS-1063, in review); the per-request latency collapse at
  higher concurrency (OTS-1054, backlog).
- **Known gaps:** the parity gap above; the re-seat found most patches needing real conflict resolution at the last
  reading (4 of 41 applied cleanly, `HANDOVER-2026-11-25.md`); upstream `kind:perf` labels and receipt asks on our
  open PRs are tracked, not ours to change (OTS-1053, OTS-1020).

## 7. Gotchas (each cost real time)

- **A server that keeps prompts answers a repeated prompt from cache:** cold prefill needs prompts new to the
  server (`scripts/qwen38/prefill_fresh.py`); the Zig release once answered a repeated 128k prompt in 0.31 s.
- **The recipe's `config.sh` exports lever settings**, so a binary that knows a knob runs with it ON whatever the
  code default says: an "off" arm passes the explicit `=0`, and a table states the environment it ran in.
- **An old patch can silently revert base lines:** run `scripts/check-patch-reverts.py` when porting, and read the
  window self-check line in every boot log (1,176 of 1,176 when exact).
- **An upstream default in no env file once cost 7 to 11 percent for two days** (`docs/ENV-REGISTER.md`): the
  env-coverage gate is a hard stop at every re-seat and after any patch that adds a registry row.
- **The shared `gpu.lock` can ghost-lock** (a surviving child outlives the runner and holds the lock): scope the
  lock as `( flock 9; ... ) 9>lock`, and never wrap a driver that locks itself under an outer plain `flock`
  (root-caught 2026-11-09 and 2026-11-23); the restore holder must be detached from the driver's process tree
  (OTS-374, OTS-392); a window refuses to stop production unless it holds the lock (OTS-542); the Dispatcher is
  taken off Qwen before any spark6 window (OTS-652).
- **No outside traffic during a benchmark:** stop sparkDash (`ssh root@proxmox.ots-int.net "pct exec 111 --
  systemctl stop sparkdash"`), firewall `:8888` on the API box to localhost/fabric/docker (spark1's `~/fw8888.sh`,
  `ssh -A` for sudo), record `/health` request counts; an arm with requests it did not send is rerun (owner
  2026-10-11).
- **Thermal soak is a benchmark confound:** interleave arms, record the GPU temp at the start of every timed
  window, never compare differently-hot boxes; `nvidia-smi -lgc` is not a speed lever.
- **Benchmark windows do not restore production on exit** (owner 2026-11-25), and the recipe's `stop.sh` stops AND
  removes the container by name: restart production with the launcher, never `docker start`; no label/ancestor
  wildcard container cleanup and no `docker system prune` while any lane works.
- **spark6 is stock DGX OS on a 1 Gb/s LAN with no passwordless sudo:** arms bind to `127.0.0.1`; production
  restarts take about 2 min; the container runs `RestartPolicy=no` and `qwen38-supervise.service` restarts it
  (OTS-733).
- **Nesting heredocs inside `ssh '...'` breaks quoting:** write a script, `scp` it, run it (or base64 it).
- **BuildKit serves a cached fetch keyed to the command string's ref:** build with a unique ref per attempt or the
  tree starts from another lane's base (`scripts/qwen38/README.md`).
- **A watcher waits for the marker the DRIVER writes, never one a brief names** (`docs/WINDOW-MARKERS.md`).
- **`production` and `main` have unrelated histories:** read `production` in its own worktree; never push to `main`
  or `production` directly, and never open a Gitea PR (the Multica issue is the review record).

## 8. Where to find more

- `AGENTS.md` (rules, conventions, the gate list, the upstream contributing contract), `scripts/qwen38/README.md`
  (the serve SSOT), `PROMOTION-RULES.md`, `HANDOVER-2026-11-25.md`, `docs/PROMOTION-COMPLIANCE.md`.
- `docs/` (all working docs listed in the map), `docs/receipts/INDEX.md` (every receipt, sha256-indexed),
  `patches/*/RECORD.md` and `upstream/*/RECORD.md` (per-package provenance).
- The `production` branch (own worktree): `production/SPEED-TARGET.md` is the measured target,
  `production/qwen6-start-prod.sh` the launcher pattern.
- Hardware and provisioning: ots-infra (`ots-infra/docs/INFRA-LAYOUT.md`, `ots-infra/docs/NEW-SPARK-SETUP.md`); the
  GLM serve is the GLM-5.3-Flash repo, the TP2 DeepSeek serve its own repo.
- Decisions and GPU windows: the Multica project "Qwen3.8 Flash Next TensorFold" and the shared OTS-391 GPU queue
  (the decisions live in issue descriptions and comments).
- Upstream: `github.com/ashhart/TensorFold` (issues, PRs, `docs/UPSTREAM-WATCHLIST.md`,
  `docs/OPEN-PR-COVERAGE.md`).
