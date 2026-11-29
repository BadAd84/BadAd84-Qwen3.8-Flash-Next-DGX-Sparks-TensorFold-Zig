import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import Tree
t = Tree(sys.argv[1])
# upstream's top-k launch takes the slot count (cuda_glue.zig topkMany(..., rows, slots)): the early-fork test's fake takes it too
t.sub("zig/src/families/flashnext/cuda_split_lane_test.zig", "pub fn topkMany(_: OrderTri, _: u64, _: u64, _: u64, _: usize) !void {", "pub fn topkMany(_: OrderTri, _: u64, _: u64, _: u64, _: usize, _: usize) !void {")
# 0048's own text names the routing's slot count bare (`slots`); upstream's is the scratch's (s.slots)
t.resub("zig/src/families/flashnext/cuda_moe_native.zig", r"(?<![\w.])slots(?!\w)", "s.slots")
# the serving pins of every file the series has changed so far are recomputed for this seat (pins.py)
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "pins.py"), sys.argv[1]], capture_output=True, text=True)
print(r.stdout.strip() or r.stderr.strip())
