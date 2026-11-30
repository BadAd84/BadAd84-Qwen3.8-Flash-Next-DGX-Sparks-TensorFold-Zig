#!/usr/bin/env python3
"""carry_audit.py TREE SERIES_DIR - every line a source patch ADDS (CHANGELOG and serving-pin rows aside) must stand in the
re-seated tree's file, unless the re-seat adapted it. Prints the lines that do not: compare against the previous run's list
(`carry_audit.py A B > before.txt` on the old series) to see which source changes the package missed (OTS-259 was one)."""
import glob, os, re, sys
tree, series = sys.argv[1:3]
for p in sorted(glob.glob(os.path.join(series, "[0-9]*.patch"))):
    name = os.path.basename(p); cur = None; cache = {}
    for line in open(p, errors="replace").read().split("\n"):
        if line.startswith("diff --git "): cur = line.split(" b/", 1)[1]
        elif cur and line.startswith("+") and not line.startswith("+++"):
            t = line[1:].strip()
            if len(t) < 12 or cur == "CHANGELOG.md" or cur.endswith("gradient-serving.tsv"): continue
            if cur not in cache:
                f = os.path.join(tree, cur)
                cache[cur] = open(f, errors="replace").read() if os.path.exists(f) else None
            body = cache[cur]
            if body is None: print(f"{name[:4]} {cur}: FILE MISSING"); cache[cur] = ""; continue
            if t not in body and re.sub(r"\s+", " ", t) not in re.sub(r"\s+", " ", body):
                print(f"{name[:4]} {cur}: {t[:140]}")
