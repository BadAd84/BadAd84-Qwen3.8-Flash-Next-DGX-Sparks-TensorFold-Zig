import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import Tree
t = Tree(sys.argv[1]); D = "zig/src/families/flashnext/"
# upstream pairs the default top-10 routing with a 640-wide shared expert and top-5 with 1280 (cuda_widths.zig): the taught-folder
# test's off-width probe is moe_w + 64, not the 1280-wide shape's
t.sub(D + "cuda_config.zig", ".{ .integer = wt.shared_w + 64 });\n    try std.testing.expectEqualStrings(\"shared_expert_intermediate_size\"", ".{ .integer = wt.moe_w + 64 });\n    try std.testing.expectEqualStrings(\"shared_expert_intermediate_size\"")
t.done()
