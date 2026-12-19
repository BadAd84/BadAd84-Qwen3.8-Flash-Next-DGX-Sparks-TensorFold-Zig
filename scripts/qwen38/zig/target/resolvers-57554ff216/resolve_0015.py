import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from lib import resolve
t = sys.argv[1]
resolve(t, "zig/src/families/flashnext/cuda_lanes_explain.zig", lambda i,o,th: o.splitlines(True)[0] + th.splitlines(True)[1])
print("0015 resolved")
