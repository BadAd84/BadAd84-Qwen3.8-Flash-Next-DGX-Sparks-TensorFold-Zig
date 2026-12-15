# Upstream queue: what this repo still carries that is not in `ashhart/TensorFold`

Read 2026-12-06 (OTS-1063, docs only). Upstream state checked live that day with `gh pr view` / `gh search prs
--repo ashhart/TensorFold --author BadAd84` and `git grep` on upstream `main` at `ae242b20fb` (2026-12-06 22:10Z);
re-checked 2026-12-07 17:2xZ on `20d70ca8a5fc` after #5704 merged and 2026-12-09 22:1xZ on `ee3be612b94d` after
#3218 merged.
The dev composition is `patches/main-b25ea98de-r5-dev` (44 patches; `apply.sh` on a pristine `b25ea98de` gives tree
`51ba7c695fe3c91433d6784481b9278bd695d823`). The ledger sections this supersedes: `docs/UPSTREAM-WATCHLIST.md`
(2026-11-29 table, corrected in place) and `docs/OPEN-PR-COVERAGE.md` (refreshed same day).

The upstream bar used per row (upstream `CONTRIBUTING.md` + `docs/pr/SKILL.md` + the maintainer's #3368
constraints): bit-exact default path; a lossy mode only behind an explicit default-off opt-in **with a bit-exact
default-off regression test and measured quality + speed receipts for the opt-in arm** (the rule was relaxed to
this wording by 2026-12-06; it previously banned lossy caches outright); main-vs-branch GB10 A/B, alternating
arms, fresh boot per arm; a new GPU kernel registers with the kernel contract; lean and `pr_check` clean.

Buckets: **A** in flight or ready to open · **B** needs a GPU receipt (or a re-cut) first · **C** held / not
upstreamable now (reason) · **D** already upstream; drop on the next re-seat (upstream commit named).

> 2026-12-07, owner decision (adam): **the kv knob goes ON for the dev/wip recipe**; see the
> [2026-12-07 watchlist section](UPSTREAM-WATCHLIST.md#2026-12-07-flash-next-kv-in-the-display-carveout-lands-upstream-and-the-kv-knob-decision).
> The `TF_CUDA_CARVEOUT=1` flip is an env-of-record change under `PROMOTION-RULES.md` (verdict row, register,
> launcher and forwarding drivers, plus a capacity boot), so it is routed to the OTS-488 re-seat (stage 2), not done in this docs-only issue.

## A. In flight or ready to open

| patch | what | upstream state | receipts in hand | receipts missing | next action | effort |
|---|---|---|---|---|---|---|
| 0060 contract-sm121-records | repairs 34+180 stale sm_121 rows in upstream's own kernel-contract registry (nvcc 13.3), fatbin installs, `kernel-contract-limits` SMS/ABSENT args | not opened | 180/180 + 34/34 review checks vs the leg-9/OTS-868 logs; `test-kernel-contract` 349/349; `compile-cuda-tests` 210/210; `fatbins` 340/340 (adams-wsl, nvcc 13.3) | the spark6 receipt: image from this tree, `kernel-contract-limits /opt/tensorfold/fatbin 121 <dsv41>` rc 0 with kv8 rows present, and the no-ABSENT run failing | run that one spark6 check, then cut the PR (records + runner flags; no runtime path) | S |
| 0025 kv-tier-pool | a plan that leaves the prompt cache no bytes refuses the tier by name (generic guard) | not opened | host gates via the composition; exact by construction (refusal path only) | the no-regression + golden leg (watchlist 2026-11-29: "not run; batched Qwen window") | batch the leg into the next spark6 window, then cut the guard PR | S |

Ready-to-open ranking if one slot frees up: 0060 (one
spark6 check) → 0025 (one batched leg) → 0005's drain removal (below).

## B. Needs a GPU receipt (or a re-cut) before opening

| patch | what | upstream state | receipts in hand | receipts missing | next action | effort |
|---|---|---|---|---|---|---|
| 0005 prompt-sync-mx128 (drain half) | a prompt pass stops draining per chunk (the `complete()` per-chunk sync) | not opened; the chunk-3072 half already landed through **our #3726** (code `e172bcc29a`, receipt `76fb593b17` at `docs/receipts/flashnext-prompt-chunk3072/`, merge `bc99bab7b4`); see D | exact by construction (no kernel, no arithmetic); one receipt: -7.8% cold 64k at C>=2, flat in two others (old base `964174ea05`) | re-cut on current tip + GB10 main-vs-branch A/B (cold TTFT + decode 1–8) per the #3368 protocol; the relaxed-MX128 half stays retired (see C) | re-cut the drain alone, gate, then A/B | M |
| 0046 + 0047 draft-head-int4 | `TF_FLASHNEXT_DRAFT_HEAD=int4` drafts from the checkpoint's own GPTQ rows; packers on a worker pool (`packers_max` 16) | not opened | W15/W16 load receipts (78.1 s vs 90.5 s at 8→16 packers; spark6 76.9/77.9 vs 88.6/88.4, golden 6/6, OTS-574 leg C PASS); host tests failing-first | the draft A/B itself (affine4 vs int4 with bf16 control, decode 1–8 + acceptance rate); never run on device | schedule the A/B window; only then triage for upstream | L |
| 0048 shared-gu-fork | shared expert's `[gate; up]` stitched at load; `TF_FLASHNEXT_SHARED_EARLY_ROWS` early fork (default 0) | not opened | host gates; exactness by construction (same K slices, per-element sums) | shared-expert device qualification and the early-fork A/B (OTS-38 / OTS-57 windows) | run the windows; the stitch is the upstreamable half, the fork rides its own receipt | L |
| 0050 vision-image-tokens | request image-token cap 4,096 → 16,384 (OTS-537) | not opened | host gates (`test-qwen-vision-media-host` 3 pass, failing-first); whole-tree rc 0 on `3aa7b23e`/`59708019` | the spark6 vision/parity/resume receipt (OTS-537 step 2; no `docs/receipts` entry yet) | take the spark6 receipt, then open as a capability PR (no speed stake, like #3727) | S |
| 0052 qmmf-ldo | separate strided kernel family (`TF_QMMF_LDO`, default 0) writes mixed-projection tails into the consumer's rows | not opened | SASS byte-identity for all 152 base instances (nvcc 13.3, sm_121a); 8 new contract rows measured 13.3; spark6 OTS-601 leg; full gate battery | the switch-on GB10 A/B per the upstream bar (ceiling ≈1.46% of mixed in-projection work) and the image's 13.0 contract receipt | A/B in a window, then cut as an opt-in kernel-family PR with the contract rows | M |
| 0054 resume-carry-min-prefix | a short resume prefix no longer carries its eviction credit to every conversation | not opened | leg-2 spark6 mechanism receipt (credited_victims 3/2 vs 0; A3 == A1 == cold); the real-traffic ABBA ran on OTS-988 2026-12-15 and FAILed a valid run (resumed hit rate 0.8362 -> 0.7284, cached-token ratio 0.7371 -> 0.6723, the arm engaged with boot credited_victims 143/150 against 0), so `main` stays the default and the policy stays opt-in | the bug fix is still upstreamable on its own (a 2-token template prefix must not credit every conversation); the speed case for flipping the default is closed | owner call on whether to offer the carry fix upstream without a promotion case | M |
| #4449 (branch, no composition row) | block-FP8 projections load on the FP8G lane | **open draft** (head `c2352167a6`, updated 2026-12-09, earlier `17fe6e3aa2` and `2b647063c`; parent #3523 landed `6811c379d`) | none fresh | re-cut onto post-#3523 main + its receipts | re-cut the draft or retire it if 0052/0021 supersede the need; owner call | M |

## C. Held / not upstreamable now (reason)

| patch | what | why held |
|---|---|---|
| 0002 copy-resync | copy re-sync past an edit, copy ramp and miss rules | 2026-11-16 triage: **RETIRE**; no measured gain, five new getenv settings; retire candidate at the re-seat |
| 0003 + 0015 + 0023 (fp8 KV family) | `--kv-cache fp8`, fp8 on every stream/page pool, the tier's fp8 state image | Upstream has no Flash Next fp8 KV path. The outright ban is **gone**; `CONTRIBUTING.md` (read 2026-12-06) now allows lossy modes behind a default-off opt-in with quality+speed receipts; but our quality leg is still a spec: `docs/FP8-KV-QUALITY-EVAL.md` (OTS-561 Stage 1), Stage 2 not run. Blocked on that window + owner call |
| 0006 prompt-gemm2 | MX128 tile in two stages | **RETIRE from upstream**: it is the relaxed tile with another pipeline depth (banned), and upstream already ships a two-blocks-an-SM prompt tile (K32 staging) |
| 0008 shared-direct-head-piece (remainder) | shared-direct write-back + `TF_FLASHNEXT_HEAD_PIECE` bound | the part-sizing piece is upstream (#4801, see D); the remainder was never triaged for upstream and `head_piece_max` is our sizing choice; triage before any cut |
| 0009 + 0016 readout-q12 (+ahead) | hyper-connection read-outs from a lossless 12-bit copy | 2026-11-16 triage: **HOLD**; capacity cost, no served gain outside noise; 0016 follows 0009. Not upstream (`git grep TF_FLASHNEXT_HC_Q12` on `ae242b20fb`: 0) |
| 0010 round-cost | a shared round priced from the environment | **RETIRE**: superseded by upstream #2687 and measured inert |
| 0012 gather-direct | row cache reads through the page cache | **HOLD**: a switch inside P2's code, not a PR of its own |
| 0013 check-log | the window self-check logs its first differing row | **HOLD**: fold into a follow-up of #4075 or keep downstream |
| 0018 readout-fuse | decode read-out's reduce and mix inside its products (`TF_FLASHNEXT_READOUT_FUSE`) | withdrawn (OTS-185 cancelled); measured NEUTRAL (OTS-218: 420/420 exact, -0.26%..+0.70%); #4799 does not retire it; `git grep -w TF_FLASHNEXT_READOUT_FUSE` upstream: 0. Owner call: re-cut and measure the never-measured BF16 6/8-stream arm, or retire |
| 0020, 0022, 0040, 0045 (serving pins) | serving-identity rows moved by their levers | never standalone PRs; they ride their lever's diff (0028 rides 0027 below, 0047 rides 0046 in B) |
| 0021 int4-autoround (+ 0036, 0038 fixtures) | the INT4 port: family caller, four settings, dispatch helper, fixtures | **parked: needs credit**; 153 of 307 non-trivial lines shared with MiaAI-Lab's `cuda_int4.zig` (doc `3148c609` needs-credit list). Not a candidate until the owner decides; 0036/0038 only guard 0021's fields |
| 0027 (+ 0028) draft-head-format | the drafter's recode window closes before the draft head loads | nothing to upstream: no upstream path reaches the mismatch (checked on `edb66d7e6`); inert at the default `affine4` |
| 0034 cache-slots-asked | fixes our own pool-package named-slots test vs #2987's kept-pages behaviour | test-only, our package's test; no standalone upstream change |
| 0041 (+ 0044) prompt-ks-tile | 64-column block on the fused K-slice prompt tile | **A/B refuted** 2026-11-25 (`docs/receipts/PrefillKernelPort/RESULTS.md`): output-identical, does not reproduce the lead; both settings stay 0. No win to submit |
| 0051 gather-plain-note | boot warning when the gather knobs are silent on a non-NVFP4 table | no upstream home: it warns about knobs only our series has (P2's). Rides with a P2 submission if ever |
| 0053 evict-counter, 0055 disk-recall-credit | `evicted_by_policy` counters, the disk-recall count and boot guard | counters/guard only, exact; upstream has `TF_CACHE_EVICT` and `prompt_cache_others` but not our counter field. Not triaged; decide at the next triage pass, then it is an S cut |

## D. Already upstream; drop on the next re-seat

| patch | what | upstream commit |
|---|---|---|
| 0001 rows | a lone stream's copy window takes the width the boot self-check proves | #4075, `1b3798b4f` (the duplicate `TF_FLASHNEXT_WINDOW_CHECK` row is already dropped in the re-seat) |
| 0004 ngram-row-cache (gather-early half) | one pooled n-gram gather for every row a shared pass needs | #4009, `69e4d0f04` (+ `80261151d` on the base). **Trim/split at the re-seat, not a whole drop:** the gather-early half retires; P2/P3/P4 remain ours (C/B) and P5 prefill-tail is still unsubmitted |
| 0005 (chunk-3072 half) | a prompt pass holds 3,072 rows by default | our **#3726**, merged 2026-11-19: code `e172bcc29aa35fd1178c3124abfe185adf7b55e7`, receipt `76fb593b17f782a5bebaa7559fef7e41241f9d7e` (`docs/receipts/flashnext-prompt-chunk3072/`), changelog `bc99bab7b4` |
| 0007 draft-head-4bit | the draft head's rows are affine4 unless `TF_FLASHNEXT_DRAFT_HEAD=bf16` | #3477, `230837886` |
| 0008 (part-sizing piece only) | the MTP head's `fc_h` lane sizes to its own `part` rows | #4801, code `1dfcfc6df`, merge `cb440a086` |
| 0024 kv-tier-dedup | a disk-recalled state near the rewind is the rewind, with no second copy | **#5738, merged 2026-12-01, `6a8c1742d933f309d6b26e62e2fe88a8eecbd073`** |
| 0026 kv-tier-full-ask | a family without snapshot slots is budgeted the whole prompt-cache ask | **#5584 closed unmerged 2026-11-30 at our request**; upstream `97719b45` (#5502) already gives the Flash Next paged layout no snapshot slots, so the served case is covered; #5906 (the qwen3_5 variant) also closed; qwen3_5 plans in host mode, so it was unnecessary |
| 0014 mtp-mxfp8 | `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8`: the drafter's BF16 linears recoded to MXFP8 at load | **#3218 merged 2026-12-09T20:07:53Z**, merge `27fe30acafaf73c0807f5e2b8ee811efe41d6e88` (head at merge `884b57b9c7c3`, not the `220236f5a9` this ledger previously recorded nor ashhart's 12-09 rebase `653ac2acd111`); 11 commits landed under BadAd84; the `Unreleased` changelog line ends "(#3218, refs #3162). Thanks to @BadAd84." **Upstream renames the default value `bf16` to `checkpoint`** (unset/blank also means `checkpoint`; any other value, `mxfp8` on Metal/HIP, or a non-BF16 drafter linear stops the start naming the setting); the launcher's `bf16` value and the patch retirement ride OTS-488's re-seat |
| 0042 single-slice | a native lane's reduced fp32 slice is read alone; the zero-slice memset and module are gone | **#5704 merged 2026-12-07T17:07:24Z**, merge `2f0fadfd81783a317c09e3977426cfb76b92bffa` (head at merge `5f172ee8ec`); our commits `ba9aa43b21a3`, `5501c248aa05`, `bf753aaf543b`, `4eff193ba2cf` under BadAd84; the `Unreleased` line on `20d70ca8a5fc` credits "(#5704). Thanks @BadAd84." |
| 0043 round-prof | per-part pass profiler behind `TF_FLASHNEXT_PROFILE` (upstream cut uses `TF_FLASHNEXT_ROUND_PROFILE`) | same **#5704** merge `2f0fadfd8178`; the switch-name change (ours `TF_FLASHNEXT_PROFILE`, upstream `TF_FLASHNEXT_ROUND_PROFILE`) rides OTS-488's re-seat |

Already retired and not carried by the b25 package (records in `patches/main-1ece6e6db-r5*/RETIRED.md`): 0011
(#3727 `174cfff34`), 0017+0019 (#3475 `308d5e1fd`), 0029–0032 (#4183, merge `b25ea98de`), 0035+0037 (#3523,
`dfb333e43`), 0039 (`d5263b9a`).

## Fork branches carried, and the GLM-family cuts

Open on `ashhart/TensorFold` after the 2026-12-09 read: **#4449** only (draft, needs re-cut). Nothing else by
`BadAd84` is open; #5704 (0042+0043) merged 2026-12-07 as `2f0fadfd8178` and #3218 (0014) merged 2026-12-09 as
`27fe30acafaf`, both moved to D.

GLM-family cuts recorded so a stale "open" row never survives again (the ring-patch row was the example that
triggered this refresh): #5394 merged 2026-11-27 (`a5c6bb3309ab8999c5ad1dc6613e373a7f4a3d5d`), **#5395 "glm
cuda: refuse a pass the index ring cannot hold" merged 2026-11-30
(`93a3172b5d1c75f47608d1698e18dbe951df7026`)**, #5734 merged 2026-12-01 (`bb38108a4e...`), #5906 closed
unmerged 2026-12-01. None is in this composition; the ring patch's branch (`ring-past-refusal`) is fetched here
only as the fork remote.

## Counts (44 composition patches row'd)

A: 2 (0025, 0060) · B: 7 (0005, 0046, 0047, 0048, 0050, 0052, 0054, plus
the #4449 branch row with no composition patch) · C: 27 · D: 8 (0001, 0004, 0007, 0014, 0024, 0026, 0042, 0043; 0005's chunk half and
0008's part piece are absorbed within their rows). Open PRs: 1 (a draft). Closed-unmerged: #5584,
#5906. Counts re-checked 2026-12-09 after #3218 merged.
