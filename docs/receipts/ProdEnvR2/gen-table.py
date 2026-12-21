#!/usr/bin/env python3
"""Derive the r2 production engine's settings table from its own source (OTS-2013 step 4).

The r2 engine is the composed tree at source b366fa83 (the 44 patches on upstream 57554ff216), tar
`r2-composed-b366fa83.tar.gz` sha256 42b575ef7b516d0463d44f91b10d9358b2f6904541d14327c1a6bf5f4987e2b3
(patches/main-57554ff216-r5-dev/RECORD.md). Unlike the zmerge8 engine it HAS a settings table
(zig/src/platform/environment.zig and the sibling rule tables it imports), so the table is read, not
reconstructed from `strings`. Each row's citation is its rule row in the copied table source under
docs/receipts/ProdEnvR2/src/, and read-sites.txt lists where the tree reads the name outside the table.

  python3 docs/receipts/ProdEnvR2/gen-table.py --tree /path/to/extracted/r2-composed-b366fa83

writes prod-settings-table.zig, src/ (only the table files that hold an in-scope row) and read-sites.txt.
Scopes are the serve's own (flashnext, cuda, common), as for the dev arm's coverage gate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = "docs/receipts/ProdEnvR2"
TAR_SHA = "42b575ef7b516d0463d44f91b10d9358b2f6904541d14327c1a6bf5f4987e2b3"
SCOPES = {"flashnext", "cuda", "common"}
PLATFORM = "zig/src/platform"


def load_coverage():
    spec = importlib.util.spec_from_file_location("cov", ROOT / "scripts/qwen38/zig/target/env/check-env-coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="the extracted r2-composed-b366fa83 tree")
    args = ap.parse_args()
    tree = Path(args.tree)
    cov = load_coverage()
    top = tree / PLATFORM / "environment.zig"
    if not top.is_file():
        print(f"gen-table: {top} does not exist", file=sys.stderr)
        return 2

    rows = {}  # name -> (scope, forms, file, line)
    used = set()
    for f in cov.table_files(top):
        for number, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            m = cov.ROW.search(line)
            sc = cov.SCOPE.search(line)
            if not m or not sc or sc.group(1) not in SCOPES:
                continue
            forms = cov.FORMS.search(line)
            kind = cov.KIND.search(line)
            name = m.group(1)
            if name in rows:
                print(f"gen-table: {name} is a row twice ({rows[name][2].name}:{rows[name][3]} and {f.name}:{number})", file=sys.stderr)
                return 1
            rows[name] = (sc.group(1), (forms.group(1) if forms else (kind.group(1) if kind else "?")) or "?", f, number)
            used.add(f)

    src_dir = HERE / "src" / PLATFORM
    if src_dir.exists():
        shutil.rmtree(HERE / "src")
    src_dir.mkdir(parents=True)
    for f in sorted(used):
        shutil.copyfile(f, src_dir / f.name)

    out = [
        "// SETTINGS TABLE of the r2 production engine (tensorfold-qwen38:ckpt-r2-qwen-b366fa83, engine source b366fa83).",
        "// Read from the engine's own registry: zig/src/platform/environment.zig and the sibling rule tables it imports, in the",
        f"// composed tree r2-composed-b366fa83.tar.gz (sha256 {TAR_SHA}), scopes flashnext, cuda and common.",
        "// Each row's trailing `src:` is its rule row in the copy under docs/receipts/ProdEnvR2/src/; read-sites.txt lists the",
        "// reads outside the table. check-prod-rows.py re-checks every cite. Do not hand edit: regenerate with gen-table.py.",
        "",
    ]
    sites = [f"# Reads of each table name outside the platform rule tables, in the r2 composed tree (tar sha256 {TAR_SHA}).",
             "# Format: NAME path:line: <source line>. A name with no line here is read only through the table's own accessors.", ""]
    zig_files = sorted((tree / "zig/src").rglob("*.zig"))
    texts = {}
    for p in zig_files:
        if p.parent == tree / PLATFORM and p.name.startswith("environment"):
            continue
        texts[p] = p.read_text(encoding="utf-8", errors="replace").splitlines()
    for name in sorted(rows):
        scope, forms, f, number = rows[name]
        cite = f"{REL}/src/{PLATFORM}/{f.name}:{number}"
        out.append(f'        .{{ .name = "{name}", .scope = .{scope}, .forms = "{forms}" }}, // src: {cite}')
        pat = re.compile(r'"' + re.escape(name) + r'"')
        hits = 0
        for p, lines in texts.items():
            for i, l in enumerate(lines, 1):
                if pat.search(l):
                    at = pat.search(l).start()
                    sites.append(f"{name} {p.relative_to(tree)}:{i}: {l[max(0, at - 70):at + len(name) + 70].strip()}")
                    hits += 1
                    break
            if hits >= 3:
                break
    (HERE / "prod-settings-table.zig").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    (HERE / "read-sites.txt").write_text("\n".join(sites) + "\n", encoding="utf-8", newline="\n")
    digest = hashlib.sha256((HERE / "prod-settings-table.zig").read_bytes()).hexdigest()[:16]
    print(f"gen-table: {len(rows)} settings in scope from {len(used)} table file(s); table sha256 {digest}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
