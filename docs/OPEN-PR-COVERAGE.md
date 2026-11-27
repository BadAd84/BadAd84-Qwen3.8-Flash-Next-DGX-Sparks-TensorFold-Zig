# Our pull requests against upstream `ashhart/TensorFold`

Read on 2026-11-23 with `gh pr view` and `gh api repos/ashhart/TensorFold/commits/<sha>` for each landing commit,
and refreshed 2026-11-26 for the four landings and the three still-open PRs' states. A "landed" sha is the commit on
main whose message names the pull request. Refreshed 2026-11-27: #4183 merged (see the Merged table), two PRs stay open.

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

Each absorbed lever is retired from our series at the next re-seat; `patches/main-1ece6e6db-r5/RETIRED.md` carries the
hunk-level record and the instruction, so nothing is re-added.

## Open

| PR | what it carries | state at 2026-11-26 |
|---|---|---|
| #3218 `flashnext-mtp-weights` | `TF_FLASHNEXT_MTP_WEIGHTS` selects how the drafter keeps its BF16 linears | head `6e53e2f4c`, untouched since 2026-11-23; upstream's device check is the open item, and upstream settles the `CHANGELOG.md` hunk at landing (the maintainer, 2026-11-19) |
| #4449 `flashnext-block-fp8-projections-up2` | block-FP8 projections load on the FP8G lane | open draft, head `2b647063c`, last pushed 2026-11-23T18:37Z and untouched since 2026-11-23; its parent #3523 has landed (`6811c379d`), so the draft re-cuts onto that tree |

#3218 has moved under upstream's main since its head was refreshed, so GitHub reads it as conflicting; it needs no
change from us before its device check, and a rebase is due at landing.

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
