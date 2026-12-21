# ProdEnvR2: the r2 production engine's live environment, captured read-only

Captured 2026-12-21T05:51Z on forge, from spark6, with production serving and nothing stopped, started or
built. This receipt is the evidence base for refreshing `prod.env` and `register.env` to the round-2
production engine (OTS-2010 Part B).

## 1. What was captured, and how

| reading | value | command |
|---|---|---|
| image | `tensorfold-qwen38:ckpt-r2-qwen-b366fa83` | `ssh spark6 docker inspect qwen38-flash-next-tf` |
| image id | `sha256:178b93c97d9a0926d6ef300d1c329700d99c4e32be4b9f89b86b3cf251514be0` | same |
| container created | `2026-12-21T03:13:10.323395476Z` | same (the OTS-1902 cutover boot) |
| engine source | `b366fa83f3a38a02afd6268a7b6a7dbf65f971dc` | same, label `ots563.tf-ref` |
| `Config.Env` rows | 377 total, **275** `TF_`/`TENSORFOLD_` rows | `inspect.json`, `live-env.txt` |
| `inspect.json` sha256 | `f5206d7aee4334eeaa6c616a353daf610df9d920ef07de0d3ec093483c882564` | `sha256sum docs/receipts/ProdEnvR2/inspect.json` |
| `live-env.txt` sha256 | `0a570bfcdbaef91cda0be839764770001847cc65e2fb816a06bc4ab77e4809eb` | `sha256sum docs/receipts/ProdEnvR2/live-env.txt` |

- `inspect.json` is the full `docker inspect` output with **one** value redacted: `TENSORFOLD_API_KEY`
  (the r2 engine's API key, 64 characters) is written `<redacted>`. No other value was redacted, because no
  other value is a secret: `TF_COST_KEY_TRACE` and `TF_IMPRINT_MIN_*` are small integer settings whose
  names merely contain the word "key"/"tokens", and the container ids and paths are not credentials.
  `api.key` itself is on spark6 only (`~/checkpoint-serve/api.key`, 0600) and is never in this repo.
- `live-env.txt` is the sorted `TF_`/`TENSORFOLD_` subset of `Config.Env`, one `NAME=value` per line, so a
  citation can name a line. `TENSORFOLD_API_KEY` is redacted there too.
- The capture is read-only: no `docker stop`, no `start.sh`, nothing touching `~/work/gpu.lock`.

## 2. What the container carries against `main`'s env of record

The launcher's env of record is `scripts/qwen38/zig/target/env/{dev,checkpoint}.env` on `main`, sourced
`dev.env` then `checkpoint.env`, last value wins (`checkpoint-serve/start.sh`). Against the captured
container:

| reading | value |
|---|---|
| record exports | 274 rows |
| record `unset` names | 48 names |
| record names | 322 |
| container `TF_`/`TENSORFOLD_` rows | 275 |
| container rows not in the record | **1**: `TENSORFOLD_API_KEY` (the launcher adds it by name from `KEY_FILE`) |
| record rows absent from the container | **48**, and every one of them is a record `unset` name |
| value differences on shared rows | **0** |

So the container is exactly the env of record: 274 export rows byte-equal, all 48 `unset` names absent,
plus the one name the launcher adds (`TENSORFOLD_API_KEY`). That is the same reading OTS-1902's first-boot
receipt posted (`274 rows expected, 48 unset names, 0 failures`).

## 3. The conflict this receipt found: Part B step 8 against gate 9a

Part B asks for two things that cannot both hold on this engine, and the evidence is below. **Nothing in
`prod.env` or `register.env` was changed on this branch**, because every route to a green gate needed
either hand-picked verdicts or an edit to the checker's rules, and the packet's Stop rule forbids both.

**Step 8's rule.** Give each new `prod.env` row "the same verdict kind as that name's untagged dev-arm
verdict line". On `main`'s `register.env` those kinds are, over the 274 export rows:

| dev-arm kind | rows |
|---|---|
| `inert` | 158 |
| `debt` | 81 |
| `measured` | 17 |
| `launcher` | 13 |
| `raw` | 2 |
| `candidate` | 2 |
| `absent` | 1 |
| **total** | **274** |

**Gate 9a's rule.** `check-prod-env.py` compares the container in both directions against the rows whose
`prod` verdict is a *carried* kind, and `CARRIED_KINDS = {"measured", "launcher"}`. Every `TF_`/
`TENSORFOLD_` name the container carries that is not a carried row is `EXTRA`; every carried row missing
from the container is `MISSING`. Step 8's rule makes 30 rows carried (`measured` 17 + `launcher` 13) and
274 rows non-carried. The container carries 274 of those 274 names, so:

```
$ python3 scripts/qwen38/zig/target/env/check-prod-env.py --prod /tmp/scratchB/prod.env \
    --register /tmp/scratchB/register-prod-block.env \
    --inspect docs/receipts/ProdEnvR2/inspect.json --allow-any-image
prod-env: 317 rows compared (30 carried, 287 pinned; 322 in the file, 5 skipped), 274 in the container, 30 equal, 244 problem(s)
```

244 `EXTRA` findings: the 244 rows step 8 would tag `inert`/`debt`/`raw`/`candidate`/`absent` are exactly
the rows the container carries. Step 8 says a row that is *not a lever* is `inert` or `debt`; the r2
container carries it anyway, because the launcher forwards the whole env of record, so `inert`/`debt` now
mean "carried at a value nobody measured" rather than "not carried".

**The routes, and why each is closed:**

1. **Hand-pick 244 verdicts from `inert`/`debt`/`raw`/`candidate`/`absent` to `measured`/`launcher`.** That
   is exactly what the Stop rule forbids, and it would also be false: 158 of those rows are `inert` because
   the setting cannot be a lever on this serve, not because it was measured.
2. **Widen `CARRIED_KINDS` in `check-prod-env.py` to the other kinds.** Tried in scratch: it moves the 244
   `EXTRA` findings into 43 `PRESENT` findings instead, because the record `unset`s 48 names that the
   container does not carry, and a carried kind on an `unset` row is `PRESENT`. It is also an edit to the
   checker's rules, which the Stop rule forbids.
3. **Mark every container row `launcher`.** False: `launcher` means the boot script computes the value per
   boot (rank, world, parallel, reserve). Only the `TF_FLASHNEXT_*`/`TENSORFOLD_*` rows the recipe launcher
   itself supplies are `launcher`, and those are 13.

The root cause is a semantic change the round-2 cutover made, not a mistake in either rule. Under the old
`zmerge8` production, `prod.env` was the *launcher's* 54 rows plus 62 names pinned at the engine's own
default, and `measured`/`launcher` meant "the container carries this". Under r2 the launcher forwards the
whole env of record (274 export rows) and unsets 48, so nearly every name the engine reads is *carried*.
The `measured`/`launcher` distinction no longer separates carried from not-carried: it separates measured
from unmeasured. `check-prod-env.py`'s own docstring states the old contract ("pinned: ... the engine's own
default for a name the launcher does not export"), and that sentence is now untrue of this engine.

**Two further gates fail on the same step-8 block**, so the conflict is not only gate 9a's. Run against
the step-8 register block and the 322-row record, in scratch:

```
$ python3 scripts/qwen38/zig/target/env/check-env-coverage.py \
    --table docs/receipts/ProdEnvAudit/prod-settings-table.zig --dev /tmp/scratchB/prod.env \
    --register /tmp/scratchB/register-step8.env --scopes flashnext,cuda,common \
    --passes '^(TENSORFOLD|TF_FLASHNEXT)_' --tag prod
coverage: 116 settings in scope, set 29, missing 87, absent 0, annotations 29, worklist markers 0, passage-lost 143
```

with 87 `MISSING`, 279 `STALE` and 143 `PASSAGE-LOST` findings, exit 1. The cause is that the production
record's table is still the **zmerge8-derived** `docs/receipts/ProdEnvAudit/prod-settings-table.zig`: 116
names, built from the zmerge8 binary's own strings (`strings-P.txt`, 116 names). The r2 record states 322
names, so 279 of its verdicts name settings that table does not have (`STALE`), 87 of the table's names the
record no longer carries the way the table expects (`MISSING`), and 143 rows sit below the launcher's
`--passes` filter as the old record had them (`PASSAGE-LOST`). `check-prod-rows.py` fails the same way:
its `rows` check demands `set(prod) == table == oracle`, and a 322-row record against a 116-name table is a
set mismatch. So refreshing `prod.env` to r2 also requires re-deriving the production settings table from
the r2 engine's own read sites and regenerating `prod-launcher.env` - the work `ProdEnvAudit/gen.py` did for
zmerge8 - which is a campaign of its own, not a doc refresh.

**Gate 9a's image pin is a separate, legitimate one-line update.** `check-prod-env.py` pins
`--expect-image tensorfold-qwen38:zmerge8-kfix-e5139fcd8c6101c7`, so the packet's exact gate invocation
returns `NOT-PRODUCTION ... rc 3` before comparing anything. Moving that pin to
`tensorfold-qwen38:ckpt-r2-qwen-b366fa83` is not hand-picking a verdict or editing a rule - the production
image genuinely changed - but it is only worth making together with the record it pins, so it was left
alone here.

**What the fix should be, for the Senior's review.** `check-prod-env.py` needs a carried set derived from
the record's own form (an `export` row is carried, an `unset` row is not) rather than from the register's
verdict kind, keeping `measured`/`launcher` as provenance only. That is a change to a checker's rules and
so belongs in its own reviewed change, not inside this one. Under it, step 8's rule becomes green as
written: 274 export rows carried, 48 `unset` names pinned, 0 findings, once the image pin names r2. The
`check-env-coverage.py --tag prod` and `check-prod-rows.py` findings need the r2 settings table re-derived
first, whichever way the carried-set question is settled.

## 4. What was deliberately NOT done, and why

Part B's steps 6 to 8 (`git mv` the old `prod.env` to `docs/receipts/ProdEnvAudit/prod.env.zmerge8`,
`git mv` the old `# prod` register block to `docs/receipts/ProdEnvAudit/register-prod.zmerge8.txt`, write
`gen-prod-env.py` and generate the new record) were **not** run on this branch. The Stop rule is explicit:
"if any gate can only be made green by hand-picking verdicts or editing the checker's rules, stop. Post the
findings here and leave the rest for the Senior review." Section 3 is that finding, for gate 9a and for the
two table gates.

Had the steps been run, the old record would also have been moved out of the gate path while the new one
cannot be gated: `check-prod-env.py`, `check-env-coverage.py --tag prod` and `check-prod-rows.py` would all
fail on `main`, and the production env record - the artifact `AGENTS.md` calls "the production engine's
complete record" - would be a 322-row file whose table nobody had re-derived. A broken record in the gate
path is worse than a stale record that still passes its gates, so the old record stays where it is, green,
until the carried-set question and the r2 table are settled.

The capture in sections 1 and 2 is complete and is the input that work needs: `inspect.json` and
`live-env.txt` are the exact environment the r2 container carries, so whoever takes the follow-up does not
have to touch spark6 again.

## 5. The other gates, at this branch's base

| gate | result |
|---|---|
| `check-dev-env.py` | `dev-env: 0 setting(s) without a citation` |
| `check-knob-cites.py` | `104 line cite(s) checked against KNOB-COVERAGE.md`, `0 cite(s) off their setting's row` |
| `python3 -m pytest scripts/qwen38/zig/bench/tests/test_evict_replay.py` | `14 passed` |
| `check-receipt-index.py` | `1034 row(s) checked, 3 problem(s)` - three `UNLISTED` files under `docs/receipts/OTS1912/`, pre-existing on `main` and not this branch's |

**`evict_replay.py check-env`'s main-only exception list** (around lines 120-141) still applies as written,
so it needed no correction. Its three entries are checked against `prod.env`'s prompt-cache and
`TF_FLASHNEXT_*` rows:

- `TF_FLASHNEXT_MTP_FP8` is **absent** from the r2 container (`live-env.txt` does not carry it), so the
  `None` ("expected absent on main") entry holds.
- `TF_FLASHNEXT_HC_Q12` is `1` in the container, and the exception allows `("0", "1")`, so it holds.
- `TF_FLASHNEXT_KV_PAGES=4096` and `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` are the `MAIN_ENV_REQUIRED` values and
  the container carries both, so they hold.

The list's citations (`prod.env:108`, `qwen6-start.sh:42-44`) are to the *old* record and the dev launcher;
`prod.env:108` no longer exists as a row of the refreshed record under any route, which is a second reason
to leave the list alone until the checker's carried-set question is settled.

## 6. Senior re-check (OTS-2010 review, 2026-12-21)

`inspect.json` is the cutover container (`bdc5c349…`, created `03:13:10Z`), so the capture was taken before
05:38Z, not at the 05:51Z section 1 states. Production was stopped and restarted by hand at 05:38-05:40Z
(the supervisor logged "a deliberate stop" at 05:38:05Z and then `start.sh restart` scripts), so the live
container is now `12164c7a…`, created `2026-12-21T05:40:20Z`, on the same image `sha256:178b93c9…14be0`.
Its `TF_`/`TENSORFOLD_` rows minus `TENSORFOLD_API_KEY` are byte-identical to `live-env.txt`'s
(md5 `d4e611008d88e2e80d88b438b5557f8d` for both, read with `ssh spark6 docker inspect`), so the record of
the env holds; only the container id and creation time in section 1 belong to the earlier container.

## 7. Resolution (OTS-2013, Part B follow-up)

Section 3's conflict was settled by the EM-approved rule change: `check-prod-env.py` takes its carried set from the
record's form (an `export` row is carried, an `unset` row is not), and the verdict kind stays as provenance. With
it, `prod.env` and the `# prod` register block were regenerated for r2 by `scripts/qwen38/zig/target/env/gen-prod-env.py`
(322 names, no verdict hand-picked: each row's kind is its untagged dev-arm kind), the zmerge8 record was preserved under
`docs/receipts/ProdEnvAudit/*.zmerge8*`, and the r2 settings table was derived from the composed `b366fa83` tree
(`prod-settings-table.zig`, `gen-table.py`, `check-prod-rows.py`). The main-only exception list in
`evict_replay.py check-env` (section 5) still passes against the new record; its citations were corrected. One
consequence: the r2 record carries no `TENSORFOLD_PROMPT_CACHE_WHOLE`, `_WHOLE_MIN` or `TF_FLASHNEXT_MULTI_LRU`
(no reader in the r2 engine), so `test_evict_replay.py`'s missing-knob case now deletes names the r2 record does carry.
