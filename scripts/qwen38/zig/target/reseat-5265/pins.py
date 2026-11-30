#!/usr/bin/env python3
"""pins.py TREE - recompute the sha256 of every gradient-serving.tsv row whose file our series changed from the base
(b25ea98de); rows of files we did not touch keep upstream's value (test-gradient-serving is red on upstream main already)."""
import hashlib, subprocess, sys, os
t = sys.argv[1]; p = t + "/zig/tests/fixtures/gradient-serving.tsv"
out = []; n = 0
for line in open(p).read().split("\n"):
    f = line.split("\t")
    if len(f) >= 3 and f[2] == "raw" and os.path.exists(os.path.join(t, f[0])):
        cur = open(os.path.join(t, f[0]), "rb").read()
        base = subprocess.run(["git", "show", f"b25ea98de72b708746501b2082a0c77d6932c1eb:{f[0]}"], cwd=t, capture_output=True)
        if base.returncode != 0 or base.stdout != cur:
            h = hashlib.sha256(cur).hexdigest()
            if h != f[1]: f[1] = h; n += 1
    out.append("\t".join(f))
open(p, "w").write("\n".join(out)); print(f"{n} pin rows recomputed")
