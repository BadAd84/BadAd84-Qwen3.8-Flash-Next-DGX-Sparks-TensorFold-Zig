#!/usr/bin/env python3
"""Check that every `docs/KNOB-COVERAGE.md:N` cite lands on the row of the setting it cites.

A line cite (`docs/KNOB-COVERAGE.md:N`) in dev.env, prod.env or register.env is only evidence if row N of that doc
is the setting's own row. Line numbers drift whenever the doc gains or loses a line above them, and
check-register-evidence.py only asks that the cited line name the setting or a read call somewhere in the cited
row, so a stale cite can hide inside the older LINE-WRONG noise. This gate asks the stricter question.

The setting a cite belongs to:
  dev.env / prod.env  the first `export NAME` or `unset NAME` below the cite, within eight lines (the window
                      check-dev-env.py uses for citations);
  register.env        the verdict header (`# <kind> NAME:`) the cite sits under.

Row N names a setting when its first backticked ALL-CAPS token is that setting. The row a setting owns is the
row whose first table cell is that name; a worklist row that only mentions it later does not count.

Every failure prints `file:line cites KNOB-COVERAGE.md:N but row N is <name>`, followed by where the setting's
own row is, or `no row` when the doc has none (then the cite should carry the file path without a line number).
Exit status 0 when every cite lands, 1 otherwise.
"""
import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
ENV = REPO / "scripts/qwen38/zig/target/env"
DOC = REPO / "docs/KNOB-COVERAGE.md"

CITE = re.compile(r"docs/KNOB-COVERAGE\.md:(\d+)")
EXPORT = re.compile(r"^(?:export ([A-Z0-9_]+)(?:=|$)|unset ([A-Z0-9_]+)$)")
HEADER = re.compile(r"^#\s*(?:prod\s+)?(?:default-ok|debt|unreachable|measured|inert|raw|launcher|absent|candidate|retired)\s+([A-Z0-9_]+)\s*:")
FIRST_NAME = re.compile(r"`([A-Z][A-Z0-9_]+)`")
FIRST_CELL = re.compile(r"^\|\s*`([A-Z][A-Z0-9_]+)`\s*\|")
WINDOW = 8


def doc_rows(path: Path):
    """Row number -> its name (first backticked ALL-CAPS token), and setting -> rows it owns as a first cell."""
    names, owners = {}, {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = FIRST_NAME.search(line)
        if m:
            names[number] = m.group(1)
        c = FIRST_CELL.match(line)
        if c:
            owners.setdefault(c.group(1), []).append(number)
    return names, owners


def settings_for_cites(path: Path, kind: str):
    """Yield (line number, cite row, setting or None) for every line cite in the env file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not CITE.search(line):
            continue
        setting = None
        if kind == "dev":
            for j in range(i + 1, min(len(lines), i + 1 + WINDOW)):
                m = EXPORT.match(lines[j])
                if m:
                    setting = m.group(1) or m.group(2)
                    break
        else:
            for j in range(i, -1, -1):
                m = HEADER.match(lines[j])
                if m:
                    setting = m.group(1)
                    break
        for m in CITE.finditer(line):
            yield i + 1, int(m.group(1)), setting


def target_row(setting, owners):
    rows = owners.get(setting, [])
    return rows[0] if rows else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=str(DOC))
    ap.add_argument("--dev", default=str(ENV / "dev.env"))
    ap.add_argument("--prod", default=str(ENV / "prod.env"))
    ap.add_argument("--register", default=str(ENV / "register.env"))
    args = ap.parse_args()

    names, owners = doc_rows(Path(args.doc))
    problems, checked = [], 0
    for path, kind in ((Path(args.dev), "dev"), (Path(args.prod), "dev"), (Path(args.register), "register")):
        for line_no, row, setting in settings_for_cites(path, kind):
            checked += 1
            if setting is None:
                problems.append(f"{path.name}:{line_no} cites KNOB-COVERAGE.md:{row} but no setting sits under it")
                continue
            name = names.get(row, "(no setting)")
            if name == setting:
                continue
            want = target_row(setting, owners)
            where = f"{setting} is at row {want}" if want else f"{setting} has no row"
            problems.append(f"{path.name}:{line_no} cites KNOB-COVERAGE.md:{row} but row {row} is {name} ({where})")

    print(f"knob-cites: {checked} line cite(s) checked against {Path(args.doc).name}")
    for p in problems:
        print(p)
    print(f"knob-cites: {len(problems)} cite(s) off their setting's row")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
