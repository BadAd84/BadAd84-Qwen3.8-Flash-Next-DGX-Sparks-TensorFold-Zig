# Promotion compliance: where this repo stands against `PROMOTION-RULES.md`

The rule file at the repo root is the owning text for env-row and launcher-option promotion. This page is the
measured state against it, written 2026-11-23, so the gaps are worked rather than rediscovered.

## What the files are today

| file | rows | what it currently is |
|---|---:|---|
| `scripts/qwen38/zig/target/env/dev.env` | 133 exports + 9 unsets | the dev arm, complete against the composed main tree's table (gate `coverage: 128 settings in scope, set 128, missing 0`, `--strict-carried` rc 0; the 26 engine defaults of OTS-482 are receipted in `docs/receipts/EnvDefaults482/`) |
| `scripts/qwen38/zig/target/env/prod.env` | 116 (99 exports + 17 unsets) | the production engine's complete record: 54 launcher values, 61 pinned engine defaults with read sites, 1 never compared (`TENSORFOLD_API_KEY`); the derived table and its provenance are in `docs/receipts/ProdEnvAudit/` |

## The rule's tests, against those files

1. **Every row set in both files.** Met for `prod.env`: 116 rows, read as `coverage: 116 settings in scope, set
   116, missing 0, absent 17, annotations 116, worklist markers 0, passage-lost 0` against the production table,
   and `citations: 116/116 resolve; 116/116 cited lines contain the name` (`check-prod-rows.py`). The
   production tree carries no settings table (its build source tar has zero `environment.zig`), so the table is
   derived from the served binary's 116 names plus the vision helper's two; the derivation and the source's
   sha256 are in `docs/receipts/ProdEnvAudit/`. (2026-11-28: `TENSORFOLD_WARM_DELAY_MS` and
   `TF_FLASHNEXT_ROCE_MAX` left the record — their readers cannot act in the recorded production shape; the
   held-out proof and its live check are `UNREACHABLE` in `docs/receipts/ProdEnvAudit/check-prod-rows.py`,
   OTS-259 R11.)
2. **`dev.env` is `prod.env` plus candidates**, applied to names both engines read. Measured by name against
   the 116-row production set: **24 names both files state**; **92 production rows `dev.env` omits** (the ones
   the dev engine does not read are `retired` on the dev side, with the production engine still setting them);
   **93 dev rows have no production row**, so they are additions on the dev engine, not candidates waiting on a
   table that does not exist.
   - **The 2 overturn rows are resolved per engine, with evidence, and are not violations.**
     `TENSORFOLD_CUDA_KERNELS`: the r5 images bake a captured kernel set, and the dev engine refuses a captured set
     with fp8 KV and with the page pool (`cuda_lanes_load.zig:33,35`), so the dev file states `native`; the register
     already carried `image-baked` and `debt` verdicts for it naming that evidence. `TF_FLASHNEXT_PRODUCT_STREAMS`:
     no read call exists in the dev tree, the recipe's `config.sh` computes it at 5, and production's launcher
     overrides 8; it is a launcher-carried name, not a lever on this serve.
3. **One verdict a row, in the register, with evidence.** Met for every case where the answer is known.
   `check-env-coverage.py` now accepts the rule's seven kinds alongside the legacy `default-ok` and `unreachable`,
   requires an evidence path on the verdict's own line, and exempts `retired`, `raw`, `launcher` and `absent` from
   table-row staleness test (those kinds exist for names without a row). The production table is read now: 116
   `prod` verdicts (52 `measured`, 2 `launcher`, 38 `debt`, 17 `inert`, 7 `absent`), all cited, and the 93
   dev-only names are additions. The dev arm is complete: 142 of 142 `dev.env` rows (133 exports + 9 unsets)
   carry one verdict (11 `measured`, 67 `inert`, 46 `debt`, 13 `launcher`, 3 `absent`, 2 `raw`), the one legacy
   `default-ok` line is
   `absent`, 0 `unreachable` lines existed, and the coverage gate reads `annotations 102`. Two moves since the
   2026-11-26 pass account for the difference from that pass's 116: `TF_FLASHNEXT_HC_Q12=0` joined `dev.env`
   through PR #3 (OTS-32), commit `c85999629`, merge `9e6950c17` at 2026-11-26T14:51:19Z, seven minutes after
   PR #2 merged (its verdict was already `raw`, a raw getenv with no table row); OTS-36 moved
   `TF_FLASHNEXT_GATHER_THREADS` from `debt` to `inert` (NO-SPEED-EFFECT from its read site); and 0048's
   `TF_FLASHNEXT_SHARED_EARLY_ROWS=0` is the 117th row (after OTS-259's removal of `TF_HY4_MEM_FLOOR_GIB`), `debt` (unmeasured until its A/B, the production arm's 6
   not adopted). The four 2026-11-25
   verdicts moved four rows from `debt` to `measured`: `TF_FLASHNEXT_SHARED_SIDE` lost every cell with 0
   (`docs/receipts/DecodeGapScreen/RESULTS.md` verdict 4), `TF_QMMF_HALF_BELOW` read inside spread on code with 0
   (`verdict 6`), and `TF_FLASHNEXT_DECODE_GRAPH` and `TF_FLASHNEXT_ATTN_LANES` read level across the five levels
   (`docs/receipts/DecodeLeversAB/RESULTS.md`, DO NOT PROMOTE).
4. **Launcher promotion mechanics.** Met. The four launchers were edited on the box, and two gates hold the
   copies: `check-launcher-sync.py --check-local` proves each repo launcher's working-tree, index and HEAD
   copies are one file, `--check-box` reads the box (the dev launcher against the repo copy, the production
   launcher against the `production` branch and against the dev launcher, and both recipe copies' filter lines
   against the recorded line: 5 checks, 0 drifted), and `check-launcher-contract.py` proves every promoted
   `dev.env` row in a documented state (`launcher 14, engine-default 79, env-carried 21`) with an explicit off
   arm for all 80 switch names (`0 problem(s)`). `TF_FLASHNEXT_PRODUCT_STREAMS` is the one launcher-wins row
   (`dev.env` 5, the launcher 8) and the contract prints it as a NOTE.
5. **Tables that predate a promotion are marked.** The dev speed tables predate the launcher widening and the
   tier's default, and their headers cite the environment they ran in rather than a promotion stamp. The stamp
   belongs on each table when the promotions land.

## Worklist, in order

1. Done, measured: every `dev.env` row carries one verdict in the register (116 of 116 at that pass, 117 today — test 3; 107 entries added:
   57 `inert`, 28 `debt`, 12 `launcher`, 6 `measured`, 3 `absent`, 1 `raw`), so 0 rows are unclassified.
2. Done, measured: the one legacy `default-ok` line is `absent` (TF_ROCE_GID_INDEX, a presence test); 0
   `unreachable` lines were present.
3. For each retired patch, check the upstream name at its absorbing commit against ours and adjust every env
   row, launcher option, driver, register verdict and read site before deleting the patch (the four re-seat
   retirements listed in `docs/UPSTREAM-WATCHLIST.md` are the first batch).
4. Re-measure or stamp every speed table whose cells predate a promotion.
5. Done, recorded 2026-11-26: the two confirmed wins of the 2026-11-25 windows got their checklist records
   in the register, record-keeping only, no env, launcher or patch touched. What ran, and only what ran: two
   levels, `C=1` and `C=8`, four cells an arm, each arm bracketed by `D0a` and `D0b`
   (`docs/receipts/DecodeGapScreen/RESULTS.md:3`). `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` is launcher-only (the dev
   launcher's exec env sets it by default); its off-arm `bf16` lost three of the four cells — `1.0` percent
   prose and `3.0` percent code at `C=1`, `0.9` percent prose at `C=8` — and the fourth, the `C=8` code
   cell, reads `1.006` against a `0.1` percent code control spread (`docs/receipts/DecodeGapScreen/RESULTS.md:24`),
   all 6/6 byte-identical. That confirmed mxfp8 and cleared the r5 drafter debt the register's own `raw` line
   and the `dev.env` comment had named (`register.env:25`, `dev.env:109-111`); no row in `docs/INT4-PORT.md`
   names it — its step-5 row names drafter-versus-plain, a different gap. `TF_FLASHNEXT_SHARED_SIDE=1` is the
   engine's own default; its off-arm `0` lost all four cells, `-0.5` to `-1.5 percent`
   (`docs/receipts/DecodeGapScreen/RESULTS.md` verdict 4), and the five-level DecodeLeversAB window inherited
   1 for every arm from `dev.env` (`docs/receipts/DecodeLeversAB/driver/window.sh` sources it at line 75,
   `dev.env:241` exports it) — that window's `ARMCHECK` covered only `DECODE_GRAPH` and `ATTN_LANES`, so it
   states no value of its own. Checklist item 1 is met at those two levels, not the five it asks for; item 2
   is a trade, not a sweep — `bf16` wins the `C=8` code cell by `0.6` percent against that `0.1` percent
   spread — so this record confirms the launcher default as it stands and claims no promotion. No default
   moved on either lever, so items 3-4 are n/a, item 5 is the two register rows, item 6 is this round of
   gates, item 7: no speed table attributed a figure to either lever as a change, so none needed restamping.
   As of this entry the register reads 116 dev rows, one verdict a row, `0 problem(s)` at the evidence gate.

## What does not change

The served dev tree's coverage gate stays as it is (101 rows in scope, set 101, passage-lost 0, zero uncited
settings): the dev file is complete against its own tree. The rule adds the production-side completeness and
the promotion mechanics around it; it does not relax either file.
