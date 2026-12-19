import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
from lib import resolve
t = sys.argv[1]
fp = "zig/src/families/flashnext/"
resolve(t, fp+"cuda_lanes_explain.zig", lambda i,o,th: o + [l for l in th.splitlines(True) if "Fp8KvUnsupported" in l][0])
def load(i,o,th):
    return o.splitlines(True)[0] + [l for l in th.splitlines(True) if "visionStreamBytes" in l][0]
resolve(t, fp+"cuda_lanes_load.zig", load)
resolve(t, fp+"cuda_prompt.zig", lambda i,o,th: o + th)
resolve(t, "zig/src/native/cuda.zig", lambda i,o,th: o + th)
print("0003 resolved")
