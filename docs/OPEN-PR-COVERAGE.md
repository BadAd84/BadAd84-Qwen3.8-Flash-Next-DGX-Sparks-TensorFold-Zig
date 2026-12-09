# Our pull requests against upstream `ashhart/TensorFold`

Read on 2026-11-23 with `gh pr view` and `gh api repos/ashhart/TensorFold/commits/<sha>` for each landing commit,
and refreshed 2026-11-26 for the four landings and the three still-open PRs' states. A "landed" sha is the commit on
main whose message names the pull request. Refreshed 2026-11-27: #4183 merged (see the Merged table), two PRs stay open.
Refreshed 2026-12-06 (OTS-1063) with `gh pr view` / `gh search prs --author BadAd84`: #5738 and the three GLM-family
PRs landed; #5704 opened; the open PRs' heads moved. Refreshed again 2026-12-07: #5704 merged. Refreshed
2026-12-09: #3218 merged.

## Merged

| PR | what it carries | merged | landed |
|---|---|---|---|
| #3611 | `core/quant`: a GPTQ reader for AutoGPTQ v1 group-128 symmetric weights | 2026-11-19 | code `51a108030`, changelog `0f8e35a1a` |
| #3726 | Flash Next on CUDA: a prompt pass holds 3,072 rows | 2026-11-19 | code `e172bcc29`, changelog `bc99bab7b` |
| #3413 | Flash Next: `TF_FLASHNEXT_READOUT_FUSED`, a prompt pass's BF16 read-out on two fused tiles | 2026-11-20 | code `12233bee5`, changelog `9748adc7e` |
| #3727 | Qwen3.5/3.8 and Flash Next on CUDA: `--vision` reads a quantized ModelOpt tower | 2026-11-20 | code `174cfff34`, changelog `e0ebc7b69` |
| #2044 | glm cuda: decode windows' EXL3 experts run on the 16-pair item plan | 2026-11-20 | `82e8927f9` |
| #3477 | Flash Next: the draft head's rows are affine4 unless `TF_FLASHNEXT_DRAFT_HEAD=bf16` | 2026-11-21 | code `230837886`, changelog `50b819756` |
| #4009 | Flash Next: one pooled n-gram gather for every row a shared pass needs | 2026-11-21 | `69e4d0f04` |
| #3475 | Flash Next: `TF_FLASHNEXT_FUSED_SPLIT` runs wide split-K decode calls on the fused form | 2026-11-21 | `308d5e1fd` |
| #4799 | Flash Next: `TF_FLASHNEXT_READOUT_FUSED` defaults on (our fusion code) | 2026-11-24 | `9edf2f89d` |
| #4801 | Flash Next: the MTP head's `fc_h` lane sizes to its own `part` rows | 2026-11-24T15:15Z | `cb440a086f42590d4e22190fc1dabe1e0d7f3890` |
| #4075 | a lone stream's copy window takes the width the boot check proves | after 2026-11-24T18:37Z, read 2026-11-26 | `1b3798b4f` |
| #3523 | config-driven top-k and shared expert width | after 2026-11-24T18:37Z, read 2026-11-26 | `6811c379d` |
| #4183 | an int4 W4A16 kernel for GPTQ group-128 routed experts and the LM head (kernel, host module, contract suite, runner verb, allowances, controls) | 2026-11-27T12:21:24Z | merge `b25ea98de72b708746501b2082a0c77d6932c1eb` (upstream `main` HEAD at merge), PR head `b077ac4a0241ba93036c560f2d4effde84981589`; retirement rows in `patches/main-1ece6e6db-r5/RETIRED.md` |
| #5394 | glm tests: the shared-window check's rows are sized from the engine | 2026-11-27T22:52:28Z | `a5c6bb3309ab8999c5ad1dc6613e373a7f4a3d5d` |
| #5395 | glm cuda: a pass the index ring cannot hold is refused with an error instead of writing past the ring | 2026-11-30T23:23:11Z | `93a3172b5d1c75f47608d1698e18dbe951df7026` (PR head `d67269b3a1`) |
| #5738 | prompt cache: a state recalled from disk near the rewind is the rewind (our 0024 kv-tier-dedup) | 2026-12-01T03:37:39Z | `6a8c1742d933f309d6b26e62e2fe88a8eecbd073` |
| #5704 | the zero-slice memset dropped and a per-part pass timer added (our 0042 single-slice + 0043 round-prof, OTS-176) | 2026-12-07T17:07:24Z | `2f0fadfd81783a317c09e3977426cfb76b92bffa` (head at merge `5f172ee8ec`; our commits `ba9aa43b21a3`, `5501c248aa05`, `bf753aaf543b`, `4eff193ba2cf`) |
| #3218 | `TF_FLASHNEXT_MTP_WEIGHTS` selects how the drafter keeps its BF16 linears (our 0014 mtp-mxfp8) | 2026-12-09T20:07:53Z | `27fe30acafaf73c0807f5e2b8ee811efe41d6e88` (head at merge `884b57b9c7c3`; 11 of our commits landed; upstream renames the default value `bf16` to `checkpoint` — the launcher change rides the OTS-488 re-seat) |
| #5734 | glm cuda: opt-in `TF_GLM_DRAFT_NOISE`, a sampled stream's DFlash2 drafts follow the target's keyed draw | 2026-12-01T14:59:10Z | `bb38108a4ebda9f3a38bcd38a9c31b15f513fabc` |

Each absorbed lever is retired from our series at the next re-seat; `patches/main-1ece6e6db-r5/RETIRED.md` carries the
hunk-level record and the instruction, so nothing is re-added.

## Open

| PR | what it carries | state at 2026-12-09 |
|---|---|---|
| #4449 `flashnext-block-fp8-projections-up2` | block-FP8 projections load on the FP8G lane | open **draft**, head `17fe6e3aa2` (moved from `2b647063c`), updated 2026-12-05; its parent #3523 landed (`6811c379d`), so the draft still re-cuts onto post-#3523 main |

#4449 has stayed a draft under upstream's main since its head was last refreshed, so GitHub reads it as
conflicting; it needs a re-cut onto post-#3523 main before any further work (its parent #3523 landed as
`6811c379d` on 2026-11-25).

## The part fix

The MTP head's `fc_h` lane sizing fix (`docs/receipts/PartFix/REBASE.md`) is upstream: opened as #4801 and merged
2026-11-24T15:15Z, landing as `cb440a086f42590d4e22190fc1dabe1e0d7f3890`. Its retirement note is the 2026-11-24
section of `docs/UPSTREAM-WATCHLIST.md`; nothing is open on it.

## Our series

The dev engine is the single composition `patches/main-1ece6e6db-r5-dev`: 48 patches on upstream main `1ece6e6db` —
the twenty core levers of `patches/main-1ece6e6db-r5` with the INT4 port, the KV tier, the draft-head fix, the int4
contract suite, the gate corrections, 0041 and the OTS-34 pair (0042-0045), and the re-landed int4 draft head with
its five pin rows (0046-0047) appended; the 41-patch state of 2026-11-25 was built as `tensorfold-qwen38:ks41n`.
The granular packages
(`main-1ece6e6db-r5` plus `-r5-int4` and `-r5-kvtier` on top, and the 13-patch `patches/1.2.6` and 19-patch
`patches/1.2.7` series cut against v1.2.6 `6e9af9302` and v1.2.7 `93a2e93ec`) stay in the tree as provenance and as
the alternatives an arm can choose.

The recipe's 17 patches (`docs/RECIPE-PATCHES-VS-UPSTREAM.md`) are a porting backlog for the recipe's own 1.1.4 line
only: our levers are the composition above plus the thirteen merged pull requests and the two open ones in the
tables. The recipe's features are not part of that series.
