import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit import Tree
t = Tree(sys.argv[1]); D = "zig/src/families/flashnext/"
# the family-side int4 port was written for a build fixed at top-5 routing; upstream selects the shape at run time (cuda_widths.zig)
t.sub(D + "cuda_prompt_wt.zig", "/// INT4-AutoRound's routing: top-5 and the shared slot (this series builds the engine for that checkpoint alone).\npub const slots: usize = 6;", "pub const slots: usize = 11;")
t.sub(D + "cuda_prompt_wt.zig", "/// INT4-AutoRound's main-layer shared expert width (its MTP layer's is moe_w); buffers are sized by it.\npub const shared_w: usize = 1280;", "/// The wider shared expert the top-5 INT4-AutoRound shape serves (cuda_widths.zig's second supported shape).\npub const shared_w: usize = 2 * moe_w;")
t.resub(D + "cuda_moe_native.zig", r"(?<![\w.])slots(?!\w)", "s.slots")
t.sub(D + "cuda_prompt.zig", '''        if (@import("cuda_int4_load.zig").headIsInt4(&e.store)) {
            if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
            e.head_q = try @import("cuda_int4_load.zig").head(gpa, driver, &e.store);
        } else if ((try e.store.tensor("language_model.lm_head.weight")).dtype == .bf16) {
            const head_tensor = try e.store.tensor("language_model.lm_head.weight");''', '''        const int4_head = @import("cuda_int4_load.zig").headIsInt4(&e.store);
        const head_stored = if (int4_head) null else try e.store.tensor("language_model.lm_head.weight");
        if (int4_head) {
            if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
            e.head_q = try @import("cuda_int4_load.zig").head(gpa, driver, &e.store);
        } else if (head_stored.?.dtype == .bf16) {
            const head_tensor = head_stored.?;''')
t.sub(D + "cuda_prompt.zig", "} else if (head_tensor.dtype == .u32 and head_tensor.rank == 2 and head_tensor.dim(1) == dims / 4) {", "} else if (head_stored.?.dtype == .u32 and head_stored.?.rank == 2 and head_stored.?.dim(1) == dims / 4) {")
t.maybe_sub(D + "cuda_config.zig", ".{ .integer = wt.shared_w + 64 });\n    try std.testing.expectEqualStrings(\"shared_expert_intermediate_size\"", ".{ .integer = wt.moe_w + 64 });\n    try std.testing.expectEqualStrings(\"shared_expert_intermediate_size\"")
t.done()
