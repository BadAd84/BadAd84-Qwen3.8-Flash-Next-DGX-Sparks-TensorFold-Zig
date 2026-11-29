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

# upstream's fn_int4.cu (#4183) builds groups of 128 only (static_assert(GS == 128)): the group-of-64 kernels this port loaded
# do not exist there, so an engine start would fail on a missing function. The loader gives every matrix groups of 128
# (cuda_int4_load.zig: gs_down and the head's gs are checkpoint_group), so those kernels were never selected; a group of 64
# is refused by name (error.Invalid) instead. Review of OTS-106, item 7 (nvcc 13.3, sm_121, 14 of 35 symbols missing).
I = D + "cuda_int4.zig"
t.sub(I, "/// [kind: gate/up SwiGLU (gs 128), down fp32 gs 128, down bf16 gs 128, fp32 gs 64, bf16 gs 64][NT: 1, 2, 4]\nconst n_kinds = 5;", "/// [kind: gate/up SwiGLU, down fp32, down bf16; all groups of 128][NT: 1, 2, 4]\nconst n_kinds = 3;")
t.sub(I, "    .{ .gs = 128, .mats = 2, .epi = 2 }, .{ .gs = 128, .mats = 1, .epi = 0 }, .{ .gs = 128, .mats = 1, .epi = 3 },\n    .{ .gs = 64, .mats = 1, .epi = 0 },  .{ .gs = 64, .mats = 1, .epi = 3 },\n", "    .{ .gs = 128, .mats = 2, .epi = 2 }, .{ .gs = 128, .mats = 1, .epi = 0 }, .{ .gs = 128, .mats = 1, .epi = 3 },\n")
t.sub(I, "/// [gs 128, 64][fp32, bf16 out]: stages 2 (128) and 3 (64)\nconst prompt_stages = [2]usize{ 2, 3 };", "/// [gs 128][fp32, bf16 out]: 2 stages\nconst prompt_stages = [1]usize{2};")
t.sub(I, "pub const prompt_symbols = [2][2][:0]const u8{\n    .{ promptSymbol(128, 0, 2), promptSymbol(128, 3, 2) },\n    .{ promptSymbol(64, 0, 3), promptSymbol(64, 3, 3) },\n};", "pub const prompt_symbols = [1][2][:0]const u8{\n    .{ promptSymbol(128, 0, 2), promptSymbol(128, 3, 2) },\n};")
t.sub(I, "    /// the prompt down: [gs 128, 64][fp32, bf16] and their resident blocks\n    pdown: [2][2]cuda.Function,\n    pdown_blocks: [2][2]usize,", "    /// the prompt down: [gs 128][fp32, bf16] and their resident blocks\n    pdown: [1][2]cuda.Function,\n    pdown_blocks: [1][2]usize,")
t.sub(I, "        for (0..2) |g| for (0..2) |o| {\n            const sm = promptSmem(if (g == 0) 128 else 64, prompt_stages[g]);", "        for (0..1) |g| for (0..2) |o| {\n            const sm = promptSmem(128, prompt_stages[g]);")
t.sub(I, "    const kind: usize = switch (ex.gs_down) {\n        128 => if (f32_out) 1 else 2,\n        64 => if (f32_out) 3 else 4,\n        else => return error.Invalid,", "    const kind: usize = switch (ex.gs_down) {\n        128 => if (f32_out) 1 else 2,\n        else => return error.Invalid,")
t.sub(I, "    const g: usize = switch (gs) {\n        128 => 0,\n        64 => 1,\n        else => return error.Invalid,", "    const g: usize = switch (gs) {\n        128 => 0,\n        else => return error.Invalid,")
t.sub(I, "    const kind: usize = switch (m.gs) {\n        128 => if (f32_out) 1 else 2,\n        64 => if (f32_out) 3 else 4,\n        else => return error.Invalid,", "    const kind: usize = switch (m.gs) {\n        128 => if (f32_out) 1 else 2,\n        else => return error.Invalid,")

# the slice readers accept the checkpoint's group of 128 only, with a named error (a group of 64 has no kernel upstream)
t.sub(I, "/// A slice the kernels take: groups of 64 or 128 inside the source's groups of 128, whole n8 tiles, in bounds.", "/// A slice the kernels take: groups of 128 (the checkpoint's own; a group of 64 has no kernel in upstream's fn_int4.cu and\n/// is refused by name), whole n8 tiles, in bounds.")
t.sub(I, "    if (sl.gs != 64 and sl.gs != 128) return error.BadSlice;", "    if (sl.gs != checkpoint_group) return error.UnsupportedGroup;")
t.sub(I, "/// The scales of the same slice: fp16 bits [n/8][k/gs][8] (a group of 64 repeats its group of 128's scale).", "/// The scales of the same slice: fp16 bits [n/8][k/gs][8].")
t.sub(I, "    for ([_]usize{ 128, 64 }) |gs| {", "    for ([_]usize{checkpoint_group}) |gs| {")
t.append(I, """
test "a group of 64 is refused by name: upstream's kernel builds groups of 128 only" {
    const src: Source = .{ .qweight = &.{}, .scales = &.{}, .n_full = 8, .k_full = 128 };
    try std.testing.expectError(error.UnsupportedGroup, checkSlice(src, .{ .n0 = 0, .n = 8, .k0 = 0, .k = 128, .gs = 64 }));
}
""")
t.done()
