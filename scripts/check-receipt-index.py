#!/usr/bin/env python3
"""Check docs/receipts/INDEX.md against the tracked receipts.

Every row's recorded sha256 (first 16) must equal the tracked file's, and every
tracked file under docs/receipts/ except the index itself must have a row.
The index is what a fresh clone has instead of the gitignored work/ sources, so
a stale row means a receipt changed after its row was written.

Usage: python3 scripts/check-receipt-index.py [--index PATH]
"""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = REPO / "docs/receipts/INDEX.md"
ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|.*?`([0-9a-f]{16})`\s*\|")


def tracked_receipts(repo: Path) -> list[str]:
    if (repo / ".git").exists():
        out = subprocess.run(
            ["git", "ls-files", "docs/receipts/"], cwd=repo, capture_output=True, text=True, check=True
        )
        return [line for line in out.stdout.splitlines() if line]
    # A fresh `git archive` extraction has no .git: its docs/receipts/ IS the tracked set.
    found = []
    for path in sorted((repo / "docs/receipts").rglob("*")):
        if path.is_file():
            found.append(path.relative_to(repo).as_posix())
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", default=str(DEFAULT_INDEX))
    args = ap.parse_args()
    index = Path(args.index)
    repo = index.parents[2]

    problems: list[str] = []
    rows: dict[str, int] = {}
    for number, line in enumerate(index.read_text(encoding="utf-8").splitlines(), 1):
        m = ROW.match(line)
        if not m:
            continue
        path, recorded = m.group(1), m.group(2)
        if path in rows:
            problems.append(f"DUPLICATE-ROW {path} (lines {rows[path]} and {number})")
        rows[path] = number
        full = repo / path
        if not full.exists():
            problems.append(f"MISSING-FILE {path} (line {number})")
            continue
        actual = hashlib.sha256(full.read_bytes()).hexdigest()[:16]
        if actual != recorded:
            problems.append(f"STALE-HASH {path} (line {number}): index {recorded}, file {actual}")

    idx_path = index.resolve()
    for path in tracked_receipts(repo):
        if (repo / path).resolve() == idx_path:
            continue
        if path not in rows:
            problems.append(f"UNLISTED {path}: tracked under docs/receipts/ but not in the index")

    print(f"receipt-index: {len(rows)} row(s) checked, {len(problems)} problem(s)")
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
