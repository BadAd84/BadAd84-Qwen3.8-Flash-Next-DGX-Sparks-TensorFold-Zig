#!/usr/bin/env python3
"""Fail when any setting the served engine reads is not SET in our env.

The rule (owner, 2026-11-23): no setting may be unset. The engine's own table is the authoritative list
of settings: every rule whose scope this serve reads. Each one must be set in the launcher env, at the
value we chose; choosing the engine default means writing that default out with its citation, never
leaving the variable absent.

  carried   an `export NAME=value` line in the launcher env states a value; `unset NAME` states a
            default that only the variable's ABSENCE gives, for a reader that tests presence. Both carry
            the evidence path the citation checker looks for above the line.
  absent    nothing at all: SILENT, the failure this gate exists for, because an upstream default then
            takes effect with nobody having looked at it.

A presence-tested setting has exactly two honest forms, and `export NAME` with no value is NEITHER
(NO-VALUE fails): a valueless export marks a name in the sourcing shell and says nothing about the
container, so an image ENV or the recipe supplies a value instead. `unset NAME` is real absence, and it
is honest only where the served image does not bake the name; where it does, the container always has a
value and the setting must be stated with the one that realises the intended default
(TENSORFOLD_CUDA_KERNELS=native, because the r5 images bake a captured kernel set). The register records
such a name as `# image-baked NAME=<value>: <evidence>`, and IMAGE-BAKED fails if it is written `unset`.

`--passes` takes the recipe launcher's own name filter (it passes `-e NAME=value` only for names the
filter matches). A value whose NAME it cannot carry never reaches the engine, so it is PASSAGE-LOST and
fails wherever it sits in the file: a stated default the launcher cannot carry is not inert, because the
env of record then claims a setting the engine runs its own default for. `--measured-before` names the line
that starts the defaults section so the message can say whether the lost value was a measured lever or a
stated default; it never downgrades the failure.

A `# <verdict> NAME:` line in the register is an ANNOTATION on a value that is set or deliberately absent,
with the verdict vocabulary of `PROMOTION-RULES.md` plus the legacy `default-ok` and `unreachable`: `measured`,
`inert`, `debt`, `raw`, `launcher`, `absent`, `candidate` and `retired`. A `retired` line names a setting the
served engine no longer reads; every other verdict annotates one it sets
never a substitute for setting it (VERDICT-ONLY fails). `--tag` reads a second engine's verdicts from the same
register: with `--tag prod` the lines are `# prod <verdict> NAME: ...`, and the untagged lines (another engine's)
are ignored, so one register can hold both without either run seeing the other's staleness. A
`# missing NAME=` worklist line is temporary:
each is moved into the launcher env with its citation and deleted here, and the gate fails while one
remains (WORKLIST). A verdict line naming a setting the table no longer has is STALE and also fails, so
the register cannot rot into a list of things that no longer exist.

Portable across the serve repos: the table path, the launcher env, the register, the scopes and the
launcher's carried-line shape are all arguments.
"""
import argparse
import re
import sys
from pathlib import Path

ROW = re.compile(r'\.\{ \.name = "([A-Z0-9_]+)"')  # a row starts here; fields are read independently
SCOPE = re.compile(r'\.scope = \.(\w+)')
KIND = re.compile(r'\.kind = \.(\w+)')
FORMS = re.compile(r'\.forms = "([^"]*)"')
VERDICT_KINDS = r"(default-ok|debt|unreachable|measured|inert|raw|launcher|absent|candidate|retired)"
VERDICT = re.compile(r"^#\s*" + VERDICT_KINDS + r"\s+([A-Z0-9_]+)\s*:\s*(.*)$")
IMAGE_BAKED = re.compile(r"^#\s*image-baked\s+([A-Z0-9_]+)=([^:]*):\s*(.*)$")
MISSING = re.compile(r"^#\s*missing\s+([A-Z0-9_]+)=(.*)$")
CITE = re.compile(r"(work/[A-Za-z0-9_./-]+|docs/[A-Za-z0-9_./-]+|int-docs/[A-Za-z0-9_./-]+|scripts/[A-Za-z0-9_./-]+)")
SERVE_NAMES = re.compile(r"^(TF_|TENSORFOLD_)")
# Register verdicts that make a carried name outside the table a deliberate statement, not an UNREAD gap.
CARRIED_OUTSIDE_TABLE = {"raw", "launcher"}


IMPORT_RE = re.compile(r'@import\("([^"]+\.zig)"\)')


def table_files(path: Path) -> list[Path]:
    """Follow sibling @import("environment_*.zig") rule tables referenced from environment.zig."""
    files = [path]
    text = path.read_text(encoding="utf-8")
    for m in IMPORT_RE.finditer(text):
        fn = m.group(1)
        if fn.endswith("_test.zig") or fn in ("sys.zig", "environment_valid_cases.zig", "environment_words.zig", "environment_flags.zig", "environment_load_direct.zig"):
            continue
        sib = path.parent / fn
        if sib.exists() and sib not in files:
            files.append(sib)
    return files


def table(path: Path, scopes: set[str]) -> dict[str, tuple[str, str]]:
    """Read a row per line, field by field: optional fields (trim, no_word, ...) must not hide a setting."""
    rows = {}
    for f in table_files(path):
        for line in f.read_text(encoding="utf-8").splitlines():
            m = ROW.search(line)
            if not m:
                continue
            scope = SCOPE.search(line)
            if not scope or scope.group(1) not in scopes:
                continue
            forms = FORMS.search(line)
            kind = KIND.search(line)
            rows[m.group(1)] = (scope.group(1), (forms.group(1) if forms else (kind.group(1) if kind else "?")) or "?")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, help="the served tree's zig/src/platform/environment.zig")
    ap.add_argument("--dev", required=True, help="the launcher env that carries our settings")
    ap.add_argument("--register", required=True, help="the register env holding verdict lines")
    ap.add_argument("--scopes", required=True, help="comma list of the table scopes this serve reads")
    ap.add_argument("--carried-pattern", default=r"^export ([A-Z0-9_]+)=",
                    help="regex with one group naming a setting the launcher env sets with a value")
    ap.add_argument("--absent-pattern", default=r"^unset ([A-Z0-9_]+)$",
                    help="regex with one group naming a setting the launcher env removes: the honest form of a "
                         "presence-tested default the served image does not bake")
    ap.add_argument("--no-value-pattern", default=r"^export ([A-Z0-9_]+)[ \t]*$",
                    help="regex with one group naming a setting the launcher env marks and gives no value: always "
                         "a NO-VALUE failure, because that says nothing about the container")
    ap.add_argument("--passes", default="",
                    help="regex a setting's NAME must match to be reachable in the container at all (the recipe "
                         "launcher's own filter, ^(TENSORFOLD|TF_) since 2026-11-23); empty disables the check")
    ap.add_argument("--measured-before", default="# --- explicit defaults",
                    help="the line that starts the defaults section: a value above it is a measured lever, so one "
                         "the launcher cannot carry is PASSAGE-LOST; below it the line is an advisory")
    ap.add_argument("--strict-carried", action="store_true",
                    help="also fail when the launcher env sets a serve setting this table does not have")
    ap.add_argument("--tag", default="",
                    help="read the register's verdict lines as `# <tag> <verdict> NAME: ...` for a second engine "
                         "sharing the file; empty reads the untagged lines (the default, unchanged)")
    args = ap.parse_args()

    scopes = {s.strip() for s in args.scopes.split(",") if s.strip()}
    rows = table(Path(args.table), scopes)
    if not rows:
        print(f"coverage: no settings parsed from {args.table} for scopes {sorted(scopes)}: the table format or scopes moved")
        return 2

    carried_re = re.compile(args.carried_pattern)
    dev_lines = Path(args.dev).read_text(encoding="utf-8").splitlines()
    dev_lines_index = {}
    for i, l in enumerate(dev_lines):
        m = re.match(r'^(?:export|unset) ([A-Z0-9_]+)', l)
        if m:
            dev_lines_index[m.group(1)] = i
    absent_re = re.compile(args.absent_pattern)
    no_value_re = re.compile(args.no_value_pattern)
    dev_lines = Path(args.dev).read_text(encoding="utf-8").splitlines()
    marker = next((i for i, l in enumerate(dev_lines) if args.measured_before and args.measured_before in l), None)
    carried = {}
    at = {}
    twice = []
    absent = set()
    no_value = []
    for i, line in enumerate(dev_lines):
        m = absent_re.search(line)
        if m:
            if m.group(1) in carried or m.group(1) in absent:
                twice.append(m.group(1))
            absent.add(m.group(1))
            carried[m.group(1)] = line.strip()
            at[m.group(1)] = i
            continue
        m = no_value_re.search(line)
        if m:
            no_value.append(m.group(1))
            continue
        m = carried_re.search(line)
        if m:
            if m.group(1) in carried:
                twice.append(m.group(1))
            carried[m.group(1)] = line.strip()
            at[m.group(1)] = i

    verdicts = {}
    baked = {}
    problems = []
    reg = Path(args.register)
    tag = args.tag.strip()
    verdict_re = VERDICT if not tag else re.compile(
        r"^#\s*" + re.escape(tag) + r"\s+" + VERDICT_KINDS + r"\s+([A-Z0-9_]+)\s*:\s*(.*)$")
    if reg.exists():
        for line in reg.read_text(encoding="utf-8").splitlines():
            b = IMAGE_BAKED.match(line) if not tag else None
            if b:
                name, value, rest = b.groups()
                if not CITE.search(rest):
                    problems.append(f"{reg.name}: {name} (image-baked) cites no evidence path")
                baked[name] = value.strip()
            m = verdict_re.match(line)
            if not m:
                continue
            kind, name, rest = m.groups()
            if name in verdicts:
                problems.append(f"{reg.name}: {name} has two verdicts")
            if not CITE.search(rest):
                problems.append(f"{reg.name}: {name} ({kind}) cites no evidence path")
            verdicts[name] = kind
    else:
        problems.append(f"{args.register} does not exist")

    # An optional setting whose read default is `null` has no textual default: absent is the only default, and a
    # value such as 0 is a different statement the engine's own validator may refuse (KV_PAGE_TEST: valid() needs > 0).
    null_default = set()
    tree_root = Path(args.table).resolve()
    for _ in range(3):
        tree_root = tree_root.parent
    opt = re.compile(r'environment\.read\(\s*\?[A-Za-z0-9_]+\s*,\s*"([A-Z0-9_]+)"\s*,\s*null\s*\)')
    for f in (tree_root / "zig" / "src").rglob("*.zig"):
        for m in opt.finditer(f.read_text(encoding="utf-8", errors="replace")):
            null_default.add(m.group(1))
    for name in sorted(set(rows) & null_default):
        line = carried.get(name, "")
        if line.startswith("unset "):
            continue
        # A value is allowed only when it is the SERVED value and the file says so: the recipe supplies some of these
        # through ${NAME:-...}, and a receipt's own env then reads the recipe's value while absence would hide it.
        idx = dev_lines_index.get(name, -1)
        window = "\n".join(dev_lines[max(0, idx - 4):idx]) if idx >= 0 else ""
        if "served value" not in window:
            problems.append(f"NULL-DEFAULT-AS-VALUE {name}: its reader defaults to null, so state it as `unset {name}` "
                            f"or write the served value with a `served value` citation above it")

    silent = sorted(n for n in rows if n not in carried)
    markers = []
    if Path(args.register).exists() and not tag:
        for line in Path(args.register).read_text(encoding="utf-8").splitlines():
            m = MISSING.match(line)
            if m:
                markers.append(m.group(1))
    non_row_kinds = {"retired", "raw", "launcher", "absent"}
    stale = sorted(n for n in verdicts if n not in rows and verdicts[n] not in non_row_kinds)
    stale += sorted(n for n in verdicts if n in rows and verdicts[n] == "retired")
    for name in silent:
        scope, forms = rows[name]
        problems.append(f"MISSING {name} ({scope}, forms {forms}): not set in the env")
    for name in stale:
        problems.append(f"STALE {name}: register names a setting the table does not have")

    counts = {"set": 0, "annotated": 0}
    for name in rows:
        if name in carried:
            counts["set"] += 1
            if name in verdicts:
                counts["annotated"] += 1
    for name in no_value:
        problems.append(f"NO-VALUE {name}: `export {name}` with no value says nothing about the container; state the "
                        f"value, or `unset {name}` where the reader tests presence and the image does not bake it")
    for name in sorted(set(twice)):
        problems.append(f"DUPLICATE {name}: the env states it more than once; the last line wins, so one of them is "
                        f"a statement nobody reads")
    for name in sorted(absent & set(baked)):
        problems.append(f"IMAGE-BAKED {name}: the served image bakes it ({baked[name]}), so `unset` cannot reach the "
                        f"container; state the value that realises the default")
    for name in sorted(n for n in baked if n not in rows):
        problems.append(f"STALE {name}: image-baked note names a setting the table does not have")
    verdict_only = sorted(n for n in verdicts if n in rows and n not in carried)
    for name in verdict_only:
        problems.append(f"VERDICT-ONLY {name}: a note in the register is not a setting; write the value in the env")
    for name in markers:
        problems.append(f"WORKLIST {name}: the register still lists it as missing; move it into the env")
    if args.passes:
        passes_re = re.compile(args.passes)
        for name in sorted(n for n in carried if n not in absent and not passes_re.search(n)):
            i = at.get(name, 0)
            where = "a measured lever" if marker is not None and i < marker else "a stated default"
            problems.append(f"PASSAGE-LOST {name}: the launcher cannot carry it into the container, so the value "
                            f"here ({where}) never reaches the engine; state it through a route the container "
                            f"reads, or record that route in the register")
    served_unknown = sorted(n for n in carried if SERVE_NAMES.match(n) and n not in rows)
    # A name read outside the table on purpose (a raw getenv, or a value the boot script computes) is not a gap, so
    # its register verdict carries it. Any other verdict, retired and none included, leaves it an UNREAD finding.
    outside_ok = [n for n in served_unknown if verdicts.get(n) in CARRIED_OUTSIDE_TABLE]
    served_unknown = [n for n in served_unknown if n not in outside_ok]
    if outside_ok and args.strict_carried:
        print("carried outside the table with a raw or launcher verdict (not a gap): " + ", ".join(outside_ok))
    if served_unknown and args.strict_carried:
        for name in served_unknown:
            problems.append(f"UNREAD {name}: the launcher sets it and this tree's table does not have it")
    elif served_unknown:
        print("carried but not in this table (series-added or other-engine settings; confirm each has a reader "
              "in the tree you serve): " + ", ".join(served_unknown))

    lost = sum(1 for p in problems if p.startswith("PASSAGE-LOST"))
    print("coverage: %d settings in scope, set %d, missing %d, absent %d, annotations %d, worklist markers %d, "
          "passage-lost %s"
          % (len(rows), counts["set"], len(silent), len(absent & set(rows)), counts["annotated"], len(markers),
             lost if args.passes else "off"))
    for p in problems:
        print(p)
    return 1 if problems or silent else 0


if __name__ == "__main__":
    sys.exit(main())
