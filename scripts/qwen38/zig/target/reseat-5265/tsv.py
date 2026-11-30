#!/usr/bin/env python3
"""tsv.py TREE - resolve a conflict in zig/tests/fixtures/gradient-serving.tsv: upstream's rows, plus a row (with a stale
hash) for every path only our side lists. The hashes are pins of file bytes and are recomputed for the FINAL tree by
`pins.py`, never merged by hand."""
import re, sys, os
t = sys.argv[1]; p = t + "/zig/tests/fixtures/gradient-serving.tsv"
s = open(p).read()
pat = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
have = {l.split("\t")[0] for l in re.sub(pat, lambda m: m.group(1), s).split("\n") if l}
added = []
def f(m):
    keep = m.group(1)
    for l in m.group(2).split("\n"):
        if l and l.split("\t")[0] not in have and os.path.exists(os.path.join(t, l.split("\t")[0])):
            keep += l + "\n"; have.add(l.split("\t")[0]); added.append(l.split("\t")[0])
    return keep
s = pat.sub(f, s); open(p, "w").write(s)
print(f"{len(added)} rows added from our side")
