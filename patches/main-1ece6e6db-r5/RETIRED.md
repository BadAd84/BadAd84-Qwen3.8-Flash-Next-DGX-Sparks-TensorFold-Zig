# Levers upstream has absorbed (hunk level)

No patch of `patches/main-964174ea05` is wholly retired on `1ece6e6db`: two patches each held a second lever that no
upstream commit implements, so both were re-seated in reduced form. What was dropped, and the commit that carries the
same behaviour on main:

| from patch | hunk retired | upstream commit | PR | evidence on `1ece6e6db` |
|---|---|---|---|---|
| 0005 | `default_chunk` 1,536 -> 3,072 in `cuda_batch_state.zig`, its startup check in `cuda_startup_test.zig`, and the scratch-bound test in `cuda_batch.zig` | `e172bcc29` "perf(flashnext): a prompt pass holds 3,072 rows by default" | #3726 (merged 2026-11-19T22:50:19Z, merge `bc99bab7b`) | `cuda_batch_state.zig` reads `pub const default_chunk: usize = 3072;`; `cuda_startup_test.zig` checks `3072`; `cuda_batch.zig`'s test is "a pass's scratch at the default chunk stays under three gigabytes" with `< 3 << 30` |
| 0008 | the fused prompt read-out: `flashnext_hcn.cu` (486 added lines), `flashnext_hcn` fatbin and blob entries, `cuda_tile_kernels.zig`'s hcn tiles, `cuda_tiles.zig`'s `nativeFused`/`readoutFused`/`pickDown`, `cuda_batch_hc.zig`'s `promptFused`/`writeback`/`mlpWriteback`/`readout`, the HC2 knobs (`TF_FLASHNEXT_PROMPT_HC2`, `TF_FLASHNEXT_HC2_MIN`, `_DN`, `_UP`), their environment rows, and the `hc-fuse` test | `12233bee5` "flashnext cuda: TF_FLASHNEXT_READOUT_FUSED, a prompt pass's BF16 read-out on two fused tiles", refined by `7358f5c4f` | #3413 (merged 2026-11-20T11:10:34Z, merge `9748adc7e`) | `readout_fused.zig` reads `TF_FLASHNEXT_READOUT_FUSED`; `cuda_tiles.zig` has `fused_rows`, `nativeFused`, `pickDown`, `fusedDown`, `fusedUpMix`, `readoutFused` |

What each reduced patch still carries:

- **0005** (`0005-prompt-sync-mx128.patch`): the prompt pass's missing drain on one rank (`TF_FLASHNEXT_PROMPT_SYNC`)
  and the relaxed MX128 prompt tile (`TF_FLASHNEXT_PROMPT_MX128`), with its kernels and `0006`'s two-stage variant
  building on it. Main still carries `if (hooks.logits == .none) try e.complete();` in `cuda_prompt.zig` (drain every
  non-final chunk) and no `prompt_mx` kernel in `qmmf.cu`.
- **0008** (`0008-shared-direct-head-piece.patch`): the shared-direct MoE write-back
  (`TF_FLASHNEXT_PROMPT_SHARED_DIRECT`, with `fn_hc_writeback_moe_sh` in `flashnext_hc.cu` and the `mode 3` glue arm)
  and the head-piece cap (`TF_FLASHNEXT_HEAD_PIECE`). Main has neither name.

Nothing else of the 19 is absorbed on `1ece6e6db`: the markers of 0001 to 0019 are absent from main except where the
two rows above say otherwise (`RECORD.md` has the per-patch verdict), and `git log -S<marker>` over
`964174ea05..1ece6e6db` finds no commit that added a marker and later removed it.

## Absorbed on main after this base: retire at the next re-seat, do not re-add

Seven more units landed upstream through 2026-11-26 — four through 2026-11-21 and three since, the #4801
and #4075/#3523 landings recorded in `docs/UPSTREAM-WATCHLIST.md` — and the int4 kernel merge of 2026-11-27 added
five more rows below them. Each is still a patch of this series because the
base predates its merge; the next re-seat onto a base that contains the commit retires it.

| unit | what upstream now carries | landing commit on main | PR | instruction |
|---|---|---|---|---|
| 0007 | the draft head's rows 4-bit by default (`TF_FLASHNEXT_DRAFT_HEAD` read through `platform/environment.zig`, `affine4` the default) | `230837886` (2026-11-21) | #3477 | Retire 0007 at the next re-seat onto a base that contains `230837886`, after checking the base's own default is `affine4`. Do not re-add it. |
| 0011 | vision tower linears decoded at load, image rows up to 16,384 | `174cfff34` (2026-11-20) | #3727 | Retire 0011 at the next re-seat onto a base that contains `174cfff34`. Do not re-add it. |
| 0017 and its contract 0019 | lane calls split over K on a cluster run on the fused form, and the kernel contract that gates it | `308d5e1fd` (2026-11-21) | #3475 | Retire both at the next re-seat onto a base that contains `308d5e1fd`. Do not re-add them. |
| 0004, the gather-early half only | one pooled n-gram gather for every row a shared pass needs | `69e4d0f04` (2026-11-21) | #4009 | Retire the gather-early half at the next re-seat onto a base that contains `69e4d0f04`, keeping the rest of 0004: its row cache and draft-ahead are in no upstream commit, so 0004 is NOT absorbed as a whole. Do not re-add the half. |
| 0008, the `part`-sizing piece only | the MTP head's `fc_h` lane sized for its own `part` rows, with its part-rows test | `cb440a086` (2026-11-24T15:15Z, merged as `cb440a086f42590d4e22190fc1dabe1e0d7f3890`) | #4801 | Retire the `part`-sizing piece at the re-seat onto a base containing `cb440a086`, if the merged code matches it. The shared-direct write-back and `TF_FLASHNEXT_HEAD_PIECE` stay — no upstream commit carries either, so 0008 is NOT retired whole. Do not re-add the piece. |
| 0001, the copy-window piece | a lone stream's copy window takes the width the boot check proves | `1b3798b4f` (read 2026-11-26; merged after 2026-11-24T18:37Z) | #4075 | 0001 already carries PR #4075's own shape (`README.md:30-31`); the name check at the re-seat onto a base containing `1b3798b4f` retires that piece. Do not assume whole-patch absorption before the check. |
| 0035 | config-driven top-k and shared expert width | `6811c379d` (read 2026-11-26; merged after 2026-11-24T18:37Z) | #3523 | By name only: 0035 is the composition's shared-width fix. The name check at the re-seat onto a base containing `6811c379d` decides whether its text retires; if it does not, keep 0035. Do not assume whole-patch absorption before the check. |
| 0029 (`int4-contract-suite`) | PR #4183's contract slice: `zig/src/cuda/int4.zig`, `int4_test.zig`, the `int4` host build step, the int4 contract entries, `int4_ref.zig`, the records and the controls header | merge `b25ea98de72b708746501b2082a0c77d6932c1eb` (2026-11-27T12:21:24Z; upstream `main` HEAD at the merge) | #4183 | Retire 0029 at the next re-seat onto a base that contains `b25ea98de7`, after a per-file name check against the merge's 27 files — the merged tree adds `zig/tests/cuda/contract_int4_run.zig` and moves run-file pieces 0029's slice predates (`5b69e6d5e2`, `c5ea895045`, `7c06ea10e4`). It leaves `measurements/pending_133.zig` unchanged because the effective nvcc 13.3 usage now lives in `int4_records.zig` (`records` plus its `cuda_133` overrides), so 0029's `pending_133` hunk retires rather than being ported. Where merged text differs, the merged text wins. Do not re-add it. |
| 0030 (`int4-contract-verb`) | the `int4-contract` runner verb, its build step and its usage line | `59c8eead1a` inside the same merge | #4183 | Retire 0030 at the same re-seat; upstream's `zig/tests/cuda/main.zig` and `main_usage.zig` carry the verb. Do not re-add it. |
| 0031 (`int4-gateup-allowance`) | the gate/up allowance without the sums' second count, and the epilogue-implied form with gate 4's proof | `09abf041bd` and `535f3f8ff8` inside the same merge | #4183 | Retire 0031 at the same re-seat after the name check confirms `int4_ref.zig`'s merged text is the tightened derivation. Do not re-add it. |
| 0032 (`int4-controls-allowances`) | the epilogue's scalar model, the three planted controls on the gate/up form, and `docs/int4-contract-allowances.md` | `ed39d049d7` inside the same merge | #4183 | Retire 0032 at the same re-seat; the merge adds `zig/tests/cuda/int4_controls.zig` and upstream's own `docs/int4-contract-allowances.md`, so our copy of that doc drops with the patch. Do not re-add it. |
| 0021 (`int4-autoround`), the kernel half only | `zig/kernels/cuda/fn_int4.cu` and its registrations (`zig/build/cuda_kernels.zig`, `zig/build/cuda.zig`, `zig/src/cuda/kernels.zig` rows) | `9b3165e7df` and `522d4cf25e` inside the same merge, plus the maintainer's `7a4e9481d9` (device from the active context) | #4183 | Retire only the kernel-and-registration hunks at the same re-seat. 0021 is NOT absorbed as a whole: the family caller, `zig/src/families/flashnext/cuda_int4.zig` and its four settings stay ours — upstream's merged `zig/src/cuda/int4.zig` reads no setting (`TF_FLASHNEXT_INT4_TILE`, `TF_FLASHNEXT_INT4_PROMPT_GATE_UP`, `TF_FLASHNEXT_HEAD_ROW_TILES` were dropped upstream, not routed), so the `dev.env` rows stay live while the caller survives. The 0022/0033/0040/0045 pin rows the merge re-pinned regenerate at the re-seat as usual. Do not re-add the kernel hunks. |

## Not retired: 0018 (`readout-fuse`) — corrected 2026-11-27 (OTS-185)

An earlier row here said #4799 (`9edf2f89d`) retires 0018. It does not. #4799 only made #3413's
`TF_FLASHNEXT_READOUT_FUSED` the default (the prompt pass's BF16 read-out on two fused tiles, `flashnext_hcn.cuh`).
0018 is a different lever: `TF_FLASHNEXT_READOUT_FUSE` folds the decode read-out's reduce and mix into its two products
(`tf_qmmf_hcact_*` and the up-mix epilogue in `qmmf.cu`/`qmmf_body.cuh`). `upstream/main` `d5263b9af` has no
`READOUT_FUSE`, `hcact` or `TF_QMMF_HCACT` anywhere, so 0018 stays a patch of this series until it is upstreamed
(the maintainer asked for it on #3413). Do not drop it at a re-seat.
