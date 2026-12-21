#!/usr/bin/env python3
"""Verify the r2 production record against its own evidence (modelled on ProdEnvAudit/check-prod-rows.py).

Each check prints one line and fails loudly:

  rows        prod.env's names = the derived table's names plus the names deliberately OUTSIDE the table; each
              outside name has a `launcher` or `raw` prod verdict (a name the recipe launcher supplies, or one
              the engine reads raw), is not a table name, and is not hidden: they are listed by name below.
  verdicts    every prod.env row has exactly one `# prod <kind> NAME:` line in register.env, and no verdict
              names a setting prod.env does not state.
  citations   every prod.env row has a `# Cite: <path>:<line>` within the eight lines above it; the file exists,
              the line exists and contains the name; the register verdict cites the same place.
  table       every table row's `// src:` cite resolves to a rule row naming the setting; the table's tar sha256
              is the one patches/main-57554ff216-r5-dev/RECORD.md records; each read-sites.txt line contains its name.
  container   prod.env's exports equal live-env.txt (less the redacted API key) at the same values, and its
              unset names are absent from it.

Run from anywhere: python3 docs/receipts/ProdEnvR2/check-prod-rows.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVID = ROOT / "docs/receipts/ProdEnvR2"
ENV = ROOT / "scripts/qwen38/zig/target/env"
PROD, REGISTER = ENV / "prod.env", ENV / "register.env"
TABLE, LIVE, SITES = EVID / "prod-settings-table.zig", EVID / "live-env.txt", EVID / "read-sites.txt"
RECORD = ROOT / "patches/main-57554ff216-r5-dev/RECORD.md"
OUTSIDE_KINDS = {"launcher", "raw"}
KINDS = r"(?:default-ok|debt|unreachable|measured|inert|raw|launcher|absent|candidate|retired)"

SETTING = re.compile(r"^(?:export ([A-Z0-9_]+)=(.*)|unset ([A-Z0-9_]+))$")
CITE = re.compile(r"^#\s*Cite:\s*([A-Za-z0-9_./-]+):(\d+)\s*$")
ROW = re.compile(r'\.\{ \.name = "([A-Z0-9_]+)".*// src: ([A-Za-z0-9_./-]+):(\d+)\s*$')
PROD_VERDICT = re.compile(r"^#\s*prod\s+(" + KINDS + r")\s+([A-Z0-9_]+)\s*:.*?Cite:\s*([A-Za-z0-9_./-]+:\d+)\s*$")
TAR_SHA = re.compile(r"sha256 ([0-9a-f]{64})")

rc = 0


def fail(msg: str) -> None:
    global rc
    rc = 1
    print(f"CHECK-FAIL {msg}")


def resolves(path_s: str, number: int, name: str, quoted: bool = False) -> str | None:
    p = ROOT / path_s
    if not p.is_file():
        return "no such file"
    body = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if number < 1 or number > len(body):
        return f"only {len(body)} lines"
    needle = f'"{name}"' if quoted else name
    return None if needle in body[number - 1] else f"line {number} does not contain {needle}"


def main() -> int:
    lines = PROD.read_text(encoding="utf-8").splitlines()
    prod, at = {}, {}
    for i, line in enumerate(lines):
        m = SETTING.match(line)
        if m:
            name = m.group(1) or m.group(3)
            if name in prod:
                fail(f"prod.env states {name} twice")
            prod[name] = ("export", m.group(2)) if m.group(1) else ("unset", None)
            at[name] = i
        elif line and not line.startswith("#"):
            fail(f"prod.env line {i + 1} is neither a comment, an export nor an unset: {line[:60]}")

    table, table_cites = {}, {}
    tar_sha = None
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        m = ROW.search(line)
        if m:
            table[m.group(1)] = line
            table_cites[m.group(1)] = (m.group(2), int(m.group(3)))
        t = TAR_SHA.search(line)
        if t and line.startswith("//"):
            tar_sha = t.group(1)

    reg_lines = REGISTER.read_text(encoding="utf-8").splitlines()
    verdicts, reg_cite = {}, {}
    for n, line in enumerate(reg_lines, 1):
        if line.startswith("# prod ") and not PROD_VERDICT.match(line):
            fail(f"register.env line {n}: a `# prod` line that is not `# prod <kind> NAME: ... Cite: path:line`")
        m = PROD_VERDICT.match(line)
        if m:
            if m.group(2) in verdicts:
                fail(f"register.env line {n}: {m.group(2)} has two `prod` verdicts")
            verdicts[m.group(2)] = m.group(1)
            reg_cite[m.group(2)] = m.group(3)

    outside = sorted(set(prod) - set(table))
    bad_outside = [n for n in outside if verdicts.get(n) not in OUTSIDE_KINDS]
    table_only = sorted(set(table) - set(prod))
    if not bad_outside and not table_only:
        print(f"rows: table {len(table)} + outside-table {len(outside)} = prod.env {len(prod)}; "
              f"outside names {', '.join(outside)} (all `launcher` or `raw`)")
    else:
        fail(f"rows: outside-table names without a launcher/raw verdict {bad_outside}; table names prod.env lacks {table_only}")

    if set(verdicts) == set(prod):
        print(f"verdicts: {len(verdicts)} tagged verdicts, one a row, set-equal with prod.env yes")
    else:
        fail(f"verdicts: verdict-only {sorted(set(verdicts) - set(prod))} row-without-verdict {sorted(set(prod) - set(verdicts))}")

    bad = 0
    for name in prod:
        cites = [(m.group(1), int(m.group(2))) for l in lines[max(0, at[name] - 8):at[name]] if (m := CITE.match(l))]
        if not cites:
            fail(f"UNCITED {name}")
            bad += 1
            continue
        path_s, number = cites[-1]
        why = resolves(path_s, number, name)
        if why:
            fail(f"UNRESOLVED {name} -> {path_s}:{number} ({why})")
            bad += 1
        elif reg_cite.get(name) != f"{path_s}:{number}":
            fail(f"CITE-MISMATCH {name}: prod.env cites {path_s}:{number}, register cites {reg_cite.get(name)}")
            bad += 1
    if not bad:
        print(f"citations: {len(prod)}/{len(prod)} resolve; every cited line contains the name; register cites match")

    tbad = 0
    for name, (path_s, number) in table_cites.items():
        why = resolves(path_s, number, name, quoted=True)
        if why:
            fail(f"TABLE-CITE {name} -> {path_s}:{number} ({why})")
            tbad += 1
    record = RECORD.read_text(encoding="utf-8")
    if tar_sha is None or tar_sha not in record:
        fail(f"table: tar sha256 {tar_sha} is not recorded in {RECORD.relative_to(ROOT)}")
        tbad += 1
    site_n = 0
    for line in SITES.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            site_n += 1
            if line.split(" ", 1)[0] not in line.split(" ", 2)[2]:
                fail(f"read-sites: line does not contain its name: {line[:100]}")
                tbad += 1
    if not tbad:
        print(f"table: {len(table_cites)}/{len(table)} row cites resolve to a rule row naming the setting; "
              f"tar sha256 {tar_sha[:12]}... is in RECORD.md; {site_n} read-site lines name their setting")

    live = {}
    for line in LIVE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            n, _, v = line.partition("=")
            live[n] = v
    live.pop("TENSORFOLD_API_KEY", None)
    exports = {n: v[1] for n, v in prod.items() if v[0] == "export"}
    unsets = {n for n, v in prod.items() if v[0] == "unset"}
    if exports == live and not (unsets & set(live)):
        print(f"container: {len(exports)} exports = live-env.txt at equal values; {len(unsets)} unset names absent from it")
    else:
        fail(f"container: export-only {sorted(set(exports) - set(live))} live-only {sorted(set(live) - set(exports))} "
             f"value-diff {sorted(n for n in set(exports) & set(live) if exports[n] != live[n])} "
             f"unset-but-live {sorted(unsets & set(live))}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
