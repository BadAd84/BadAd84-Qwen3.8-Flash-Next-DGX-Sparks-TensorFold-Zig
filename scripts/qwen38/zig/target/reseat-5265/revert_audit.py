#!/usr/bin/env python3
"""revert_audit.py OUT_DIR SOURCE_SERIES_DIR - a re-seat can silently undo an earlier member (a resolution built from a stale
file copy). For every patch N of the re-seated package, in order: a line N REMOVES that an EARLIER member of the package ADDED
(and still stands) must also be removed by N's own source patch; anything else is a revert and is printed.
It prints nothing when the package is clean. Whitespace-only differences are ignored."""
import collections, glob, os, re, sys

def parse(path):
    """{file: (added_lines, removed_lines)} of a unified diff."""
    out = collections.defaultdict(lambda: (collections.Counter(), collections.Counter())); cur = None
    for line in open(path, errors="replace").read().split("\n"):
        if line.startswith("diff --git "):
            cur = line.split(" b/", 1)[1]
        elif cur and line.startswith("+") and not line.startswith("+++"):
            if line[1:].strip(): out[cur][0][line[1:].strip()] += 1
        elif cur and line.startswith("-") and not line.startswith("---"):
            if line[1:].strip(): out[cur][1][line[1:].strip()] += 1
    return out

def allowed(name, f, line):
    here = os.path.dirname(os.path.abspath(__file__)); rules = []
    ap = os.path.join(here, "revert_audit.allow")
    if os.path.exists(ap):
        for l in open(ap):
            if l.strip() and not l.startswith("#"):
                a = l.rstrip("\n").split("\t"); rules.append((a[0], a[1], a[2]))
    return any((pre == "*" or name.startswith(pre)) and f == fn and re.search(rx, line) for pre, fn, rx in rules)

def main():
    out_dir, src_dir = sys.argv[1:3]
    adds = collections.defaultdict(collections.Counter)  # file -> lines added by earlier members and still standing
    n_flags = 0
    for p in sorted(glob.glob(os.path.join(out_dir, "[0-9]*.patch"))):
        name = os.path.basename(p); mine = parse(p)
        src = parse(os.path.join(src_dir, name)) if os.path.exists(os.path.join(src_dir, name)) else {}
        for f, (a, r) in mine.items():
            if f == "CHANGELOG.md": continue
            srcr = src[f][1] if f in src else collections.Counter()
            for line, k in r.items():
                standing = adds[f][line]
                legit = srcr[line]
                if standing and k > legit and not allowed(name, f, line):
                    n_flags += 1; print(f"{name}: {f}: removes a line an earlier member added, source patch does not: {line[:150]}")
            for line, k in r.items(): adds[f][line] = max(0, adds[f][line] - k)
            for line, k in a.items(): adds[f][line] += k
    return 0
sys.exit(main())
