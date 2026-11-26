#!/usr/bin/env python3
"""reseat.py TREE OUT [RESOLVERS_DIR] - re-seat a numbered patch package on the TensorFold commit checked out in TREE.

The package defaults to the dev composition, `patches/main-1ece6e6db-r5-dev`, and its old base to the upstream commit
that composition was cut against, `1ece6e6db`; TREE is the new base (upstream main at `920fe22c9` or later). Another
package and its base are named with `--series` and `--old-base` (a repo-relative or absolute directory, and a sha the
repository also holds).

One patch at a time, in order:
  1. `git apply --3way` of the patch without CHANGELOG.md;
  2. RESOLVERS_DIR/resolve_NNNN.py TREE, when there is one (a hand-written resolution of that patch's conflicts on
     this base, each edit asserted);
  3. it stops, listing the files, if a conflict is left;
  4. the changelog: our bullets up to this patch (what the first N patches add to the OLD base's CHANGELOG.md) go
     under `## Unreleased` at the top of the NEW base's file, so no patch ever conflicts there again;
  5. the new patch N is the exact difference between the staged trees before and after.
OUT gets NNNN-<lever>.patch for the new base. TREE must be a clean worktree of a repository that also holds the old
base commit (its objects are needed for the three-way applies and the old changelog).
"""
from __future__ import annotations

import argparse
import difflib
import glob
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
DEFAULT_SERIES = os.path.join("patches", "main-1ece6e6db-r5-dev")
DEFAULT_OLD_BASE = "1ece6e6dbbc073582d50738ce8e73e3c3261a73b"


def git(tree: str, *args: str, env: dict | None = None, check: bool = True, data: bytes | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=tree, capture_output=True, env={**os.environ, **(env or {})}, input=data)
    if check and r.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {r.stderr.decode(errors='replace')[:2000]}")
    return r.stdout.decode(errors="replace")


def old_changelog(tree: str, old_base: str, patches: list[str], n: int) -> list[str]:
    """CHANGELOG.md of the old base with the first n patches applied (a scratch index; nothing is checked out)."""
    idx = os.path.join(git(tree, "rev-parse", "--absolute-git-dir").strip(), "reseat-old.index")
    env = {"GIT_INDEX_FILE": idx}
    if os.path.exists(idx):
        os.remove(idx)
    git(tree, "read-tree", old_base, env=env)
    for p in patches[:n]:
        git(tree, "apply", "--cached", "--whitespace=nowarn", p, env=env)
    text = git(tree, "show", ":CHANGELOG.md", env=env)
    os.remove(idx)
    return text.replace("\r\n", "\n").split("\n")


def our_bullets(base: list[str], now: list[str]) -> list[str]:
    out = []
    for line in difflib.ndiff(base, now):
        if line.startswith("+ ") and line[2:].strip() and not line[2:].startswith("## "):
            out.append(line[2:])
    return out


def write_changelog(tree: str, new_base_text: str, bullets: list[str]) -> None:
    eol = "\r\n" if "\r\n" in new_base_text else "\n"
    lines = new_base_text.replace("\r\n", "\n").split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("## "))
    block: list[str] = []
    if lines[first].strip() != "## Unreleased":
        block += ["## Unreleased", ""]
        at = first
    else:
        at = first + 2
    for b in bullets:
        block += [b, ""]
    lines[at:at] = block
    with open(os.path.join(tree, "CHANGELOG.md"), "w", encoding="utf-8", newline="") as f:
        f.write(eol.join(lines))


def series_dir(name: str) -> str:
    """The package directory: a repo-relative path, or an absolute one used as given."""
    return name if os.path.isabs(name) else os.path.join(REPO, name)


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-seat a numbered patch package on the TensorFold commit in TREE.")
    ap.add_argument("tree", help="a clean worktree of the NEW base (its HEAD is what the patches are seated on)")
    ap.add_argument("out", help="the directory the re-seated NNNN-<lever>.patch files are written to")
    ap.add_argument("resolvers", nargs="?", default="", help="a directory of resolve_NNNN.py scripts, if any")
    ap.add_argument("--series", default=DEFAULT_SERIES,
                    help=f"the package to re-seat, repo-relative or absolute (default {DEFAULT_SERIES})")
    ap.add_argument("--old-base", default=DEFAULT_OLD_BASE,
                    help=f"the commit the package was cut against, held by TREE's repository (default {DEFAULT_OLD_BASE[:9]})")
    args = ap.parse_args()

    tree, out = args.tree, args.out
    series = series_dir(args.series)
    patches = sorted(glob.glob(os.path.join(series, "[0-9]*.patch")))
    if not patches:
        raise SystemExit(f"{series} holds no NNNN-<lever>.patch files")
    if git(tree, "cat-file", "-t", f"{args.old_base}^{{commit}}", check=False).strip() != "commit":
        raise SystemExit(f"{args.old_base} is not a commit in {tree}'s repository: the three-way applies need it")
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(os.path.join(out, "[0-9]*.patch")):
        os.remove(old)
    if git(tree, "status", "--porcelain").strip():
        raise SystemExit(f"{tree} is not clean")
    head = git(tree, "rev-parse", "HEAD").strip()
    new_base_changelog = git(tree, "show", "HEAD:CHANGELOG.md")
    old_base_changelog = old_changelog(tree, args.old_base, patches, 0)
    prev = git(tree, "rev-parse", "HEAD^{tree}").strip()
    for n, p in enumerate(patches, 1):
        name = os.path.basename(p)
        r = subprocess.run(["git", "apply", "--3way", "--exclude=CHANGELOG.md", "--whitespace=nowarn", p], cwd=tree, capture_output=True)
        log = r.stderr.decode(errors="replace")
        three = log.count("Falling back to 3-way merge") + log.count("Performing three-way merge")
        res = os.path.join(args.resolvers, f"resolve_{name[:4]}.py") if args.resolvers else ""
        resolved = ""
        if res and os.path.exists(res):
            rr = subprocess.run([sys.executable, res, tree], capture_output=True, text=True)
            if rr.returncode != 0:
                raise SystemExit(f"{name}: resolver failed: {rr.stdout[-800:]}{rr.stderr[-1500:]}")
            resolved = "; " + rr.stdout.strip().split("\n")[-1]
            for f in git(tree, "diff", "--name-only", "--diff-filter=U").split():
                text = open(os.path.join(tree, f), encoding="utf-8", errors="replace").read()
                if "<<<<<<< " not in text and ">>>>>>> " not in text:
                    git(tree, "add", "--", f)
        left = git(tree, "diff", "--name-only", "--diff-filter=U").split()
        if left:
            print(f"{name}: STOPS on {head[:9]}: conflicts left in {' '.join(left)}")
            return 3
        if r.returncode != 0 and not resolved:
            print(f"{name}: STOPS on {head[:9]}: {log.strip()[:600]}")
            return 3
        write_changelog(tree, new_base_changelog, our_bullets(old_base_changelog, old_changelog(tree, args.old_base, patches, n)))
        others = [f for f in git(tree, "ls-files", "--others", "--exclude-standard", "-z").split("\0") if f]
        if others:
            git(tree, "add", "--", *others)
        git(tree, "add", "-u")
        now = git(tree, "write-tree").strip()
        diff = subprocess.run(["git", "diff", "--binary", "--full-index", prev, now], cwd=tree, capture_output=True).stdout
        with open(os.path.join(out, name), "wb") as f:
            f.write(diff)
        print(f"{name}: seated ({three} files by three-way{resolved})")
        prev = now
    print(f"reseat: {len(patches)} patches of {os.path.relpath(series, REPO) if series.startswith(REPO) else series} "
          f"seated from {args.old_base[:9]} on {head[:9]}, tree {prev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
