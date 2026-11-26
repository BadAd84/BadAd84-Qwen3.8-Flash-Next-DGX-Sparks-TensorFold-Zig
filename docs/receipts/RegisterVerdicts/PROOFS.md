# The register's evidence check: clean run and its two failure proofs

`scripts/qwen38/zig/target/env/check-register-evidence.py` is the gate behind "one verdict a row, each with a
citation that resolves". The coverage checker (`check-env-coverage.py`) matches the evidence field as text and
never opens the file, so a verdict can pass it while citing a path that does not exist; this check opens all of
them and, where a verdict cites `path:line`, reads that line and requires it to contain the setting or a read
call. Fixtures below are register copies with one line changed.

## Clean run, on the register as committed

The clean run below is 2026-11-26, after two things were fixed: the verdicts that named the gitignored
serving-box tree (`work/DevTree/...`) now name the settings-ledger row that records the same setting and
its read site, keeping the read site as plain text, and the path pattern stops a closing period off the
end of a citation. That took the register from 142 problems to 0 on a bare checkout. The OTS-36
reconciliation pass the same day rewrote the seven ledger-verdict rows in place, re-copied both fixtures
from that register (the planted line is still 136, the only differing line), and moved
`TF_FLASHNEXT_GATHER_THREADS` from `debt` to `inert` on its read-site proof; the counts below are that
commit's.

```
$ python scripts/qwen38/zig/target/env/check-register-evidence.py
register: 118 dev rows, 155 dev verdicts, 118 rows covered, 0 rows without, 118 prod verdicts, 1 image-baked
register: kinds absent 4, debt 29, inert 58, launcher 13, measured 12, raw 3, retired 36
register: 208 evidence path(s) opened, 118 cited line(s) read, 41 verdict(s) cite a file without a line number (the older style)
register-check: 0 problem(s)
rc=0
```

## Proof 1: a verdict with no citation fails the coverage gate

```
$ python scripts/qwen38/zig/target/env/check-env-coverage.py --table work/DevTree/zig/src/platform/environment.zig \
    --dev scripts/qwen38/zig/target/env/dev.env --scopes flashnext,cuda,common --passes '^(TENSORFOLD|TF_)' \
    --register docs/receipts/RegisterVerdicts/fixture-no-citation.env
coverage: 99 settings in scope, set 99, missing 0, absent 2, annotations 99, worklist markers 0, passage-lost 0
fixture-no-citation.env: TF_FLASHNEXT_PROMPT_BF16 (debt) cites no evidence path
rc=1

$ python scripts/qwen38/zig/target/env/check-register-evidence.py --register docs/receipts/RegisterVerdicts/fixture-no-citation.env
register-check: 1 problem(s)
MISSING-EVIDENCE TF_FLASHNEXT_PROMPT_BF16 (line 136, debt)
rc=1
```

## Proof 2: a citation to a path that does not exist passes the coverage gate and fails this one

```
$ python scripts/qwen38/zig/target/env/check-env-coverage.py ... --register docs/receipts/RegisterVerdicts/fixture-missing-path.env
coverage: 99 settings in scope, set 99, missing 0, absent 2, annotations 99, worklist markers 0, passage-lost 0
rc=0

$ python scripts/qwen38/zig/target/env/check-register-evidence.py --register docs/receipts/RegisterVerdicts/fixture-missing-path.env
register-check: 1 problem(s)
MISSING-PATH TF_FLASHNEXT_PROMPT_BF16 (line 136): work/no-such-tree/zig/src/environment_moved.zig
rc=1
```

The pair is why both checks exist: the first proves the coverage gate can fail on a verdict, the second proves
this check is load-bearing because the coverage gate never opens the evidence file.

## The four env gates on the same tree

```
coverage: 99 settings in scope, set 99, missing 0, absent 2, annotations 99, worklist markers 0, passage-lost 0   rc=0
dev-env: 0 setting(s) without a citation                                                                        rc=0
launcher-contract: 0 problem(s)                                                                                 rc=0
check-python: CLEAN                                                                                             rc=0
```

The `annotations 6 -> 99` change is this work: the field counts in-scope rows carrying a verdict, 93 of the 99
gained one, and the other 14 added verdicts name carried-not-a-row settings.
