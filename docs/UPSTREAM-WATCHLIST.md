# Qwen3.8 Flash Next on one DGX Spark - upstream watchlist

Current state of the upstream recipe and engine against what production runs (spark6 `:8888`, the `production`
branch). Live config: `scripts/qwen38/README.md`.

## 2026-12-09: `TF_FLASHNEXT_MTP_WEIGHTS` lands upstream (#3218), with a value-name change

From the OTS-1178 watch tick, re-checked 2026-12-09 22:1xZ with read-only `gh` on upstream `main` `ee3be612b94d`:

- **#3218** ("Flash Next on CUDA: `TF_FLASHNEXT_MTP_WEIGHTS` selects how the drafter keeps its BF16 linears") **merged
  2026-12-09T20:07:53Z** as `27fe30acafaf73c0807f5e2b8ee811efe41d6e88`; the head that merged is
  `884b57b9c7c3ac2a9f7b60abb9b70058158e6ff4`; **not** the `220236f5a9` this ledger previously recorded, and **not**
  ashhart's 2026-12-09 rebase `653ac2acd111`. Eleven BadAd84 commits landed; the `Unreleased` changelog line on
  `ee3be612b94d` ends "(#3218, refs #3162). Thanks to @BadAd84."
- **Upstream renames the default value.** Upstream takes `checkpoint` (the default, and what unset or blank means)
  or `mxfp8`; any other value (**our 0014's default name `bf16`**) stops the start naming the setting, as does a
  drafter linear stored as anything but BF16 or `mxfp8` on Metal/HIP.
- **Neither is done here:** the patch retirement and the launcher's `bf16` → `checkpoint` change are the OTS-488
  re-seat's work (the 0014 row in `docs/UPSTREAM-QUEUE.md`'s D section records both). Until that re-seat, the dev
  composition carries 0014 unchanged; its env value is `mxfp8` (still valid), so the served boot is unaffected by
  the rename; the risk lands only at the re-seat, where `dev.env` must not carry `bf16` for this setting.
- Open by us after this merge: **#4449 only** (draft, needs a re-cut onto post-#3523 main).

## 2026-12-09: Lever #5 (OTS-34, OTS-176) merged upstream

| change | upstream commit | our patch | retirement at the next re-seat |
|---|---|---|---|
| the native lane's reduced slice takes its +0 in a register; the zero-slice module goes; the Living Weights trainer's span reads the reported slice count; `TF_FLASHNEXT_ROUND_PROFILE` per-part pass timer | series tip `2f0fadfd81783a317c09e3977426cfb76b92bffa` (ashhart/TensorFold#5704, rebase-merged 2026-12-07 17:07Z as `ba9aa43b2`, `5501c248a`, `bf753aaf5`, `4eff193ba` plus maintainer follow-ups; final PR head `5f172ee8ec6feb8693524b741d4fd56cf816a49d`, same tree as `2f0fadfd8`) | 0042 (with its pin hunks in 0045, 0047, 0048) and 0043 | retire both; 0005 is not affected (the memset was upstream's own code). Recorded in `patches/main-1ece6e6db-r5-dev/RETIRED.md` |

The maintainer rebased the PR three times after "ready to land" and landed it by rebase-merge with our commits under our contributor name. The rebase changed only conflict context: `Pass.lane`'s `tiles.matmul` call now sits in upstream's `isSplitParts` ternary, and the env-count test reads 58 settings / 37 switches; the zero-slice removal commit is line-identical. No Living Weights loss or nudge-hash result was ever posted (our trainer gate could not load either checkpoint we have); the PR merged without one. There is no `docs/UPSTREAM-LINKS.md` on `main`; this watchlist is where upstream links are kept.
## 2026-12-07: Flash Next KV in the display carveout lands upstream, and the kv knob decision

From the upstream watch tick (OTS-1086, checked 2026-12-07T07:41:28Z) and the EM's fold-in note on OTS-1063:

- Upstream **#2763** ("CUDA (GB10): Flash Next KV in the display carveout, opt-in") **merged 2026-12-07T07:41:00Z**
  as `a0d87da4a19bc917e8beed25fb225d389e31efb7` (head `d20032e03d`, branch `attic-carveout-kv`, 26 files +741/-105).
  Its sibling **#2762** ("CUDA (GB10): a lending-daemon source for the display carveout, opt-in") merged earlier,
  **2026-12-03T16:01:11Z**, at `eb3c129b80c8409f4e8bbd6d33aa9fcf2c8376e3`. Our part: BadAd84's client in #2762, plus
  the regression tests and the spark6 `tf-receipt-v1` from OTS-627/OTS-681 in #2763.
- **Neither is a carried patch of this repo**: `patches/main-b25ea98de-r5-dev` (44 patches) has no #2762/#2763 row
  and no ledger row, so the queue's A/B/C/D counts are unchanged and nothing drops at the re-seat (checked on
  `9bcb0405`).
- **Effect:** after the next re-seat past `a0d87da4a19b`, `TF_CUDA_CARVEOUT=1` also puts Flash Next KV into the
  carveout. `dev.env` pins `TF_CUDA_CARVEOUT=0` (and `TF_CUDA_CARVEOUT_MIB=1792`); the row's own comment says
  "enabling or resizing needs a capacity boot", and `docs/KNOB-COVERAGE.md:95-96` rates the pair
  capacity/admission; they change what fits, not how fast a pass runs.
- **Owner decision (adam, 2026-12-07, OTS-1063): the kv knob goes ON for the dev/wip recipe:
  `TF_CUDA_CARVEOUT=1`.** The flip is an env-of-record change under `PROMOTION-RULES.md` (a verdict row in the
  register, the launcher and every forwarding driver in the same commit, plus a capacity boot for the receipt), so
  it is recorded here and routed to the OTS-488 re-seat (stage 2, at or past upstream `a0d87da4a19b`), not done in this docs-only issue. For clarity, the
  fp8-KV knob (`KV_DTYPE=fp8`) is already on in the dev/wip recipe and stays on; the queue's C-row hold on the fp8
  family is only about the upstream submission path, not our recipe.
- **#5704 (our 0042 single-slice + 0043 round-prof) merged the same day**, 2026-12-07T17:07:24Z, as
  `2f0fadfd81783a317c09e3977426cfb76b92bffa` (head at merge `5f172ee8ec`, a 17:07:14Z force-push; **not** the
  `3ca354d87b8d` recorded on OTS-1095/OTS-1106). Our commits land under BadAd84:
  `ba9aa43b21a3`, `5501c248aa05`, `bf753aaf543b`, `4eff193ba2cf`; the `Unreleased` changelog line on `20d70ca8a5fc`
  ends "(#5704). Thanks @BadAd84." Both drop at the re-seat, and **0043's switch is `TF_FLASHNEXT_ROUND_PROFILE`
  upstream**; our local row keeps `TF_FLASHNEXT_PROFILE`, so the env-name change (register, launcher, drivers) is
  part of the OTS-488 re-seat, not a silent carry.

## 2026-12-06: reconciliation against live upstream, and the queue (OTS-1063)

Re-read 2026-12-06 with `gh pr view` / `gh search prs --repo ashhart/TensorFold --author BadAd84` and `git grep` on
upstream `main` `ae242b20fb` (2026-12-06 22:10Z). The per-patch queue with receipts, next actions and efforts is
**`docs/UPSTREAM-QUEUE.md`** (created this day); the stale cells in the 2026-11-29 table below are corrected in
place. What moved since that table was written:

- **0024 kv-tier-dedup: MERGED** as #5738 (2026-12-01), landing `6a8c1742d933f309d6b26e62e2fe88a8eecbd073`; drops
  at the next re-seat.
- **0026 kv-tier-full-ask: #5584 CLOSED unmerged** (2026-11-30, our call: "we are going to drop this PR rather than
  revise it"); upstream `97719b45` (#5502) gives the Flash Next paged layout no snapshot slots, so the served case
  is covered; the qwen3_5 variant #5906 also closed unmerged (qwen3_5 plans in host mode).
- **Lever #5 (0042 single-slice + 0043 round-prof): OPEN as #5704** (created 2026-11-30), maintainer
  "READY to land on this head" on 2026-12-06; nothing further requested from us.
- **#5395 ("glm cuda: refuse a pass the index ring cannot hold") MERGED 2026-11-30** as
  `93a3172b5d1c75f47608d1698e18dbe951df7026`; #5394 merged 2026-11-27 (`a5c6bb3309`), #5734 merged 2026-12-01
  (`bb38108a4e`). Any row still calling these "open, awaiting review" is stale.
- **0005's chunk-3072 half landed through our own #3726** (merged 2026-11-19: code `e172bcc29a`, receipt
  `76fb593b17` at `docs/receipts/flashnext-prompt-chunk3072/`, changelog `bc99bab7b4`); the drain-removal half is
  still ours and unsubmitted. (Corrected 2026-12-07, Second-Opinion fact-check: the receipt's `052e72a9` is
  #3726's pre-rebase head, not a landed upstream commit.)
- **The lossy-mode rule was relaxed upstream**: `CONTRIBUTING.md` (2026-12-06 read) now admits a lower-precision /
  lossy mode behind an explicit default-off opt-in with a bit-exact default-off test plus measured quality and
  speed receipts; where it previously banned lossy caches outright. The fp8-KV family (0003/0015/0023) is
  therefore *possible* again, blocked only on the OTS-561 Stage 2 quality window (spec only, not run) and an owner
  call.
- Still open by us (corrected 2026-12-09: **#5704 merged 12-07 and #3218 merged 12-09**; see those dated
  sections): **#4449 only** (draft, head `c2352167a6` as of 2026-12-10). Nothing else by `BadAd84` is open; 0009/0016/0018/0041/0048/0052
  and the gather knobs all still grep 0 on upstream `main`.

## 2026-11-29: Qwen candidate state (OTS-363, from the OTS-179 pipeline)

Read on 2026-11-29 (about 10:20Z) from the Multica issue records, the forge branch heads on this repo (`git ls-remote`),
and read-only `gh pr view 5584` and `gh pr list --author BadAd84` on `ashhart/TensorFold`. Our `main` is `a2dfb7172`;
upstream base for the cuts is `edb66d7e6` unless a row says otherwise. "Parked" means the cut is on the needs-credit
list (doc `3148c609`), so it is not an upstream candidate until Adam decides.

| patch | cut | issue (status) | forge branch @ head | review | receipt | upstream |
|---|---|---|---|---|---|---|
| 0026 kv-tier-full-ask | a family with no snapshot slots keeps its whole cache ask | OTS-207 done, OTS-244 done, OTS-252 done, OTS-274 in_review | `ots-207-kv-tier-full-ask` @ `367b4b89f` (on `main` as `77a31bc46`) | Kimi approved the code and package gates (OTS-207); Kimi pre-owner reviews v2/v3 on OTS-244 | spark6 OTS-233 at `367b4b89f`: PROMOTE for the affected config (paged warm-prefix TTFT 1.27 s to 0.066 s), decode NEUTRAL, golden 6/6, arm not null. OTS-252 on the outgoing head `5a5cf6d5c`: PROMOTE, decode NEUTRAL. OTS-274 checklist on `5a5cf6d5c`: no mismatch | **PR #5584 open** on `ashhart/TensorFold`, head `05bc59e6` (signed; tree `54e89ac7`, the same tree as receipted `5a5cf6d5c`). Posted after Adam's "approve to post on github" (OTS-244, 2026-11-28). **Corrected 2026-12-06 (OTS-1063): #5584 was CLOSED unmerged 2026-11-30 at our request; upstream `97719b45` (#5502) already gives the Flash Next paged layout no snapshot slots, so the served case is covered; 0026 drops at the next re-seat** |
| 0024 kv-tier-dedup | a disk-recalled state near the rewind is the rewind, with no second copy | OTS-208 in_review | `ots-208-kv-tier-rewind-dedup` @ `b7b45177b` (one commit on `edb66d7e6`) | Senior review requested; no verdict recorded | memory and TTFT receipt not run; waits for a batched spark6 window | **Corrected 2026-12-06 (OTS-1063): MERGED as #5738 on 2026-12-01, landing `6a8c1742d933f309d6b26e62e2fe88a8eecbd073`; 0024 drops at the next re-seat** |
| 0025 kv-tier-pool (generic guard only) | fail fast on `--learn-conversations` with a zero-cache plan | OTS-209 in_review | `ots-209-learn-refusal` @ `c82bfdd2e` (on `568f489a3`; the OTS-209 hand-off names `e775d29cc`, which is an ancestor) | Senior code review routed 08:36Z; no verdict recorded | no-regression and golden leg not run; batched Qwen window | none |
| 0027 draft-head-format | mxfp8 MTP with a bf16 draft head | OTS-210 cancelled | none | n/a | none | nothing to upstream: upstream has no path that reaches the mismatch (checked on `edb66d7e6`) |
| 0018 readout-fuse | `TF_FLASHNEXT_READOUT_FUSE`, the decode read-out reduce and mix in its products | OTS-185 cancelled | `ots-185-cut` @ `3f8f25953` (withdrawn, not merged) | Kimi confirmed from raw artifacts | OTS-218 NEUTRAL: 420/420 exact, speed -0.26% to +0.70% | none, withdrawn. #4799 does not retire it (see 2026-11-27) |
| Lever #5 (OTS-34) | removes the zero-slice memset and adds the round profiler | OTS-176 in_review | `ots-176/memset-single-slice` @ `6f184e16a`; `ots-176/flashnext-round-profiler` @ `4cd5d4560` | Senior review re-routed 08:18Z; the Kimi review run ended 17:06Z on 11-28 with no verdict | the OTS-43 receipt (NEUTRAL, -3.03 GiB memset traffic) is motivation only; fresh GB10 receipt not run | **Corrected 2026-12-06 (OTS-1063): OPEN as #5704** (created 2026-11-30, head `38dc931a0`), maintainer "READY to land on this head" 2026-12-06; no further author work requested. **Merged 2026-12-07 as `2f0fadfd8178`**, see the 2026-12-07 section |
| Lever #1 (OTS-32; `int4_prompt_kernel`) | wires the existing prompt dispatch | OTS-172 and OTS-173 backlog | `ots-173-int4-slice-r2` on the `tensorfold-fp4port` forge repo (not re-verified here) | none | OTS-174 leg moved to backlog | none. **parked: needs credit** (Qwen 0021 host path shares 153 of 307 non-trivial lines with MiaAI-Lab's `cuda_int4.zig`). Not a candidate |

Nothing in this table is retired by this refresh. `patches/main-1ece6e6db-r5-dev/RETIRED.md` and the r5 `RETIRED.md`
are unchanged. 0027 stays in the series until patch 0014's mxfp8 recode is gone, because dropping its fix while the
recode stays brings `FormatMismatch` back under `TF_FLASHNEXT_DRAFT_HEAD=bf16`.

## 2026-11-23: four merged levers, and where our base stands

Upstream `main` at `7bd4b6815` contains all four changes our series still delivers as its own patches. None of the
four is in the r5 base `1ece6e6d` (checked with `git merge-base --is-ancestor` per sha), so until the next re-seat the
patches remain the delivery mechanism and each retires the moment the stack moves onto a main that has them.

| change | upstream commit | our patch | retirement at the next re-seat |
|---|---|---|---|
| the draft head's rows are affine4 unless `TF_FLASHNEXT_DRAFT_HEAD=bf16` | `230837886` (#3477) | 0007 | retire whole |
| the int4 contract's own entry point and its accompanying change | `308d5e1fd` (#3475) | 0017 with its contract 0019 | retire both |
| the Qwen CUDA vision tower's ModelOpt MXFP8 and NVFP4 linears at load | `174cfff34` (#3727) | 0011 | retire |
| the gather-early half of the n-gram row cache | `69e4d0f04` (#4009) | 0004 | retire that half only |

The re-seat re-tests the remaining stack on the new base rather than assuming any gain survives; the retiring
patches are recorded with their absorbing commit in the package `RETIRED.md` when it happens.

## 2026-11-24: two more merged, with their retirement candidates

Upstream merged #4799 (`TF_FLASHNEXT_READOUT_FUSED` defaults on) as `9edf2f89d45b3620c9b65195e802530250a6f09e`
and #4801 (the MTP head's `fc_h` lane is sized for its own `part` rows) as
`cb440a086f42590d4e22190fc1dabe1e0d7f3890`. Both are in `up/main` at `9a38b1f7b` and neither is in the r5 base
`1ece6e6d` (`git merge-base --is-ancestor` per sha: yes and no), so the patches remain the delivery until the
next re-seat.

| change | upstream commit | our candidate patch | note |
|---|---|---|---|
| `TF_FLASHNEXT_READOUT_FUSED` defaults on | `9edf2f89` (#4799) | none | **does not retire 0018** (corrected 2026-11-27, OTS-185): #4799 only flipped #3413's prompt read-out default; 0018's `TF_FLASHNEXT_READOUT_FUSE` (decode read-out reduce and mix in its products) is in no upstream commit |
| the MTP head's `fc_h` lane sized for its own `part` rows | `cb440a08` (#4801) | 0008-shared-direct-head-piece | 0008's own text states the `part` sizing and carries its part-rows test; retire that piece if the merged code is the same |

## 2026-11-26: #4075 and #3523 landed

Both merged after this watchlist's 2026-11-24T18:37Z read, with upstream main read again on 2026-11-26:
#4075 (`flashnext-copy-window-up`) landed as `1b3798b4f` and #3523 (`flashnext-config-widths`) as `6811c379d`.
Neither is in the r5 base `1ece6e6d`, so both fixes still arrive through patches until the re-seat — and two of
our own patches carry the same fixes, so they retire with it:

| change | upstream commit | our candidate patch | note |
|---|---|---|---|
| a lone stream's copy window takes the width the boot check proves | `1b3798b4f` (#4075) | 0001-rows | confirmed: `patches/main-1ece6e6db-r5/README.md:30-31` records 0001 carrying PR #4075's own shape; the name check stands |
| config-driven top-k and shared expert width | `6811c379d` (#3523) | 0035-int4-config-shared-width | by name only: 0035 is the composition's shared-width fix; the name check at the re-seat decides whether its text retires |

With #4799/#4801 above, the re-seat retires seven units in all (0007, 0011, 0017+0019, 0004's gather-early half,
0008's part piece, 0001, 0035; 0018 is not among them); `patches/main-1ece6e6db-r5/RETIRED.md` carries the records.

## 2026-11-27: retirements recorded, and ours-only classifications (OTS-211)

Retirements are recorded in `patches/main-1ece6e6db-r5-dev/RETIRED.md`: patch 0039 (upstream `cli_config_test.zig`
already sets owner-only permissions) and the part-sizing piece of 0008 (#4801, code `1dfcfc6df`, merge `cb440a086`).
Both drop at the next re-seat.

Ours only, no upstream path (from the OTS-193 classification, checked on upstream main `edb66d7e`):

| patch | why it stays ours |
|---|---|
| 0023 kv-tier-fp8 | Upstream has no Flash Next fp8 KV (`cuda_lanes.zig` has no `kv8` option; `cuda_refusal.zig:147` refuses `--kv-cache fp8`), and `CONTRIBUTING.md:130-133` rejects lower-precision caches. Nothing upstream to fix. Revisit only if the format lands upstream. (Senior-confirmed.) |
| 0046 draft-head-int4 | Upstream draft-head modes are `affine4` (default) and `bf16`; our `int4` keeps the checkpoint's GPTQ codes. No device receipt, so not upstream-ready. |

0036-0038 (INT4 test fixtures), checked on upstream main `51fee3ca7` (2026-11-28):

| patch | verdict | why |
|---|---|---|
| 0036 int4-test-fixtures | Ours | Its `cuda_batch.zig` hunk guards our `w.int4` dispatch by group size; upstream's `lane()` (`zig/src/families/flashnext/cuda_batch.zig:127`) has no `int4` or `tail` field on `Q4`, and nothing under `zig/src/families/flashnext/` imports `int4.zig`. Its `cuda_split_lane_test.zig` line (`native.shared_width = wt.moe_w`) is already upstream at the same site, as 0037's is. |
| 0037 int4-split-fixture-width | Superseded | Its one line is upstream: `dfb333e43` (#3523, 2026-11-25) added `native.shared_width = wt.moe_w` to both `Owned = undefined` fixtures of `cuda_split_lane_test.zig` (lines 285 and 338 on `51fee3ca7`), the second being 0037's hunk. Drop at the re-seat; recorded in `RETIRED.md`. |
| 0038 int4-lane-fixture-optionals | Ours | It nulls `proj.int4` and `out.int4`, fields only our 0021 adds. |

#4183 (`b25ea98de`, 2026-11-27) merged the kernel `zig/src/cuda/int4.zig` with its contract tests, but no family
caller: `int4_test.zig` and `cuda/root.zig` are its only importers, and `TF_FLASHNEXT_DRAFT_HEAD` still takes
`bf16` or `affine4` only. It retires 0029-0032 (`patches/main-1ece6e6db-r5/RETIRED.md` carries those rows) and
touches none of 0036-0038's premise.

## 2026-10-25

- Upstream re-tested #34 (`TF_FLASHNEXT_CONFIDENCE=-0.15`) on current main `656879f` / the NVFP4 checkpoint: no
  gain at 1 client, 1-3% slower at 2/4 (plotarmordev, PR comment). Our re-run of their exact protocol (spark6,
  stock main, the DGX OS 4K fallback, ABBA, both checkpoints): on NVFP4 we agree (prose 1c -2%, code 2c -16%);
  on INT4 the setting is a code win, +8% at 1/2/4 clients with every -0.15 boot above every default boot, prose
  +1.5%. The original +10% prose figure (measured on the INT4-era config: PRODUCT_STREAMS 2, no DEPTH cap, our
  patch stack) does not survive main's config either. Replied with the 2x2 and proposed closing #34 or scoping
  the export to `CHECKPOINT=int4` (comment 6396852666). Lesson: CONFIDENCE's optimum is jointly checkpoint- and
  config-dependent.
- Side findings from the re-run: upstream stock main does NOT boot on kindling (64K pages: the engine stalls at
  ~2.8 GiB load; our OTS 64K loader fix is what our images carry) - upstream-artifact testing must use the DGX OS
  4K GRUB fallback; and on a cold kernel cache the vision helper's first-boot work outlasts the engine's
  VisionTimeout, looping failed boots (VISION=0 avoids it).

## 2026-10-08

- Served on spark4 at this date: the MiaAI-Lab recipe `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold` @ `4c0dea8` (TensorFold's Python
  engine v0.6.1, the MLX 4-bit checkpoint `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP`) + seven OTS layers, image
  `tensorfold-qwen38:v061-ots` (`scripts/qwen38/`).
- The recipe moved to TensorFold's Zig engine on 2026-10-08 (release 1.0.0, main @ `364f21a`: TensorFold `db281878`
  + 9 patches, image `zig-db28187-4144696f21e3`; the INT4-AutoRound checkpoint
  `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound`, FP8 KV, the n-gram table in memory). Our seven packages
  (`upstream/qwen-pr-*/`, `upstream/BATCH-2026-10.md`) patch the Python recipe it replaced and no longer apply to
  main; they are PARKED (owner 2026-10-08).
- Checkpoint formats, from the source (2026-10-08): the Python engine (v0.6.1 to the last Python release v0.6.6) reads
  this model as MLX 4-bit, EXL3 or NVIDIA ModelOpt NVFP4, and has no GPTQ / AutoRound code at all; the Zig engine on
  CUDA reads GPTQ 4-bit (symmetric, groups of 128, no act order) or the ModelOpt NVFP4 "MIXED_PRECISION" export, and
  refuses MLX (recipe `patches/0003-config-weights.patch`, `checkGptq` and the `.modelopt` check). The one checkpoint
  both read is `nvidia/Qwen3.8-Flash-Next-NVFP4` (123.6 GiB); MiaAI-Lab's `nvfp4-v066` branch measured it on the
  Python engine v0.6.6: prose / code 35.2 / 52.1 tok/s at one request, prefill 1,479-1,616 tok/s, against 2,180-2,468
  for the MLX checkpoint (its 47.7 GiB FP8 n-gram table pages from disk).
- The Zig release was staged on spark6 for the two-box comparison against spark4 (`scripts/qwen38/zig2_ab.sh`; it was
  also staged, not serving, in spark4's `~/qwen-zig`). Measured 2026-10-08 against that date's `scripts/qwen38/README.md`:
  code decode
  1.14-1.30x production at 1-4 clients, prose 0.82x at one client and 1.13x at four; fresh prefill 1.07-1.08x, which
  spark6's ~8% compute lead accounts for.
- TensorFold's Python engine is frozen at v0.6.6 (`python-0.6` branch); TensorFold's own 1.0.x release builds serve
  only Nemotron 3.5 on a GB10 (`capabilities --json`), so this recipe's Zig build is TensorFold's `zig-flashnext` line
  plus the recipe's patches.
- Automated: Hermes cron `Upstream watch` (every 6 h, ots-infra `scripts/ct106/upstream_watch.py`) messages the
  Telegram status topic when this recipe's main moves or a TensorFold release appears.
