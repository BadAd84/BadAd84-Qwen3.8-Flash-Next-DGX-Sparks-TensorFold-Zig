import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import Tree
t = Tree(sys.argv[1]); D = "zig/src/families/flashnext/"
# lane returns tiles.Result at this seat: the fake towers that stand in for the pass say so
t.sub(D + "cuda_mtp_prefill_test.zig", "_: anytype, _: anytype, sk: usize) !usize {\n        if (out == self.dlogits) fill(out, 32, 0x88);\n        return sk;", '_: anytype, _: anytype, sk: usize) !@import("cuda_tiles.zig").Result {\n        if (out == self.dlogits) fill(out, 32, 0x88);\n        return if (sk == 1) .rows else .{ .slices = sk };')
t.sub(D + "cuda_mtp_head_format_test.zig", "_: usize, _: usize) !usize {\n        return error.LaneNotReached;", '_: usize, _: usize) !@import("cuda_tiles.zig").Result {\n        return error.LaneNotReached;')
# 0042 creates cuda_part_rows_test.zig (the head-piece bound's test: partRows holds the 1536-row piece, and main's own 256 bound); the
# test root imports it so it compiles and runs
t.sub(D + "cuda_batch.zig", '    _ = @import("cuda_single_slice_test.zig");\n', '    _ = @import("cuda_single_slice_test.zig");\n    _ = @import("cuda_part_rows_test.zig");\n')
t.done()
