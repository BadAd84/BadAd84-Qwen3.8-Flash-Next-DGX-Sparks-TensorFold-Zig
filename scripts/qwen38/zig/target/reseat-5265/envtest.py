#!/usr/bin/env python3
"""envtest.py TREE - resolve an environment_test.zig conflict: upstream's text (it imports environment_valid_cases.zig),
and every row of our old inline `valid` array whose setting environment.zig still names and that valid_cases lacks is
appended to environment_valid_cases.zig. Prints the number of rows moved."""
import re, sys
t = sys.argv[1]
p = t + "/zig/src/platform/environment_test.zig"
s = open(p).read()
pat = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
theirs = []
def f(m):
    theirs.append(m.group(2)); return m.group(1)
s = pat.sub(f, s); open(p, "w").write(s)
vp = t + "/zig/src/platform/environment_valid_cases.zig"
v = open(vp).read(); env = open(t + "/zig/src/platform/environment.zig").read()
have = set(re.findall(r'\.name = "([^"]+)", \.raw = "((?:[^"\\]|\\.)*)"', v))
rows = []
for blk in theirs:
    for line in blk.split("\n"):
        m = re.match(r'\s*\.\{ \.name = "([^"]+)", \.raw = "((?:[^"\\]|\\.)*)"', line)
        if m and (m.group(1), m.group(2)) not in have and f'.name = "{m.group(1)}"' in env:
            rows.append(line); have.add((m.group(1), m.group(2)))
if rows:
    i = v.rindex("};")
    v = v[:i] + "\n".join(rows) + "\n" + v[i:]
    open(vp, "w").write(v)
print(f"{len(rows)} rows moved to valid_cases")
