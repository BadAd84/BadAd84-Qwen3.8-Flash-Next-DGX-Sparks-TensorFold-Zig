//! Whole routed experts per rank and a shared expert with optional exact output-column partitioning.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const routed = @import("cuda_modelopt_experts.zig");
const projections = @import("cuda_projection_load.zig");
const int4_load = @import("cuda_int4_load.zig");

pub const Owned = struct {
    experts: routed.Owned,
    tfq3: ?cuda.tfq3.OwnedMoeLayer = null,
    tfq3_tables: ?cuda.DeviceBuffer = null,
    shared: [3]wt.Q4,
    rank: usize,
    world: usize,
    split_shared: bool = false,
    /// INT4-AutoRound's GPTQ int4 routed experts (fn_int4.cu); `experts` then holds no buffers
    int4: ?int4_load.Owned = null,
    /// The shared expert's intermediate width, as its gate_proj stores it (INT4-AutoRound: 1280, its MTP layer 640)
    shared_width: usize = wt.moe_w,
    /// True: shared[0] is the stitched [gate; up] weight and shared[1] holds nothing; a split rank's cut keeps the two.
    shared_fused: bool = false,

    pub fn free(self: *Owned) void {
        if (self.tfq3) |*t| t.deinit();
        if (self.tfq3_tables) |*b| b.free();
        if (self.int4) |*q| q.free() else self.experts.free();
        for (&self.shared) |*p| p.free();
    }
};

pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool) !Owned {
    var q4: ?int4_load.Owned = null;
    var e: routed.Owned = undefined;
    if (int4_load.isInt4(store, prefix)) {
        if (world != 1) return error.UnsupportedQuantization;
        q4 = try int4_load.experts(a, d, store, prefix);
        const z: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        e = .{ .up = z, .down = z, .up_scale = z, .down_scale = z, .width = wt.moe_w, .dims = wt.dims, .count = wt.experts_n };
    } else e = try routed.load(a, d, store, prefix, world, rank);
    errdefer if (q4) |*q| q.free() else e.free();
    var shared: [3]wt.Q4 = @splat(wt.Q4.empty(d));
    errdefer for (&shared) |*p| p.free();
    var buf: [256]u8 = undefined;
    const gate = try std.fmt.bufPrint(&buf, "{s}.shared_expert.gate_proj.weight", .{prefix});
    const width = (try store.tensor(gate)).dim(0);
    if (!@import("cuda_widths.zig").sharedSupported(width)) {
        std.log.err("flashnext: {s} has {d} rows; the supported shared expert widths are 640 and 1280", .{ gate, width });
        return error.UnexpectedTensor;
    }
    // The shared branch participates exactly once in the sum across ranks.
    if (rank == 0 or split) {
        if (split) {
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |name, i| {
                const n = if (i == 2) wt.dims else width;
                const k = if (i == 2) width else wt.dims;
                const key = try std.fmt.bufPrint(&buf, "{s}.shared_expert.{s}", .{ prefix, name });
                shared[i] = try projections.loadCut(a, d, store, key, n, k, try routed.Cut.init(n, world, rank), .rows);
                if (shared[i].native == null) return error.UnsupportedQuantization;
            }
        } else {
            // [gate; up] as one weight: a GEMM row holds gate|up; the SwiGLU reads the fused row stride
            shared[0] = try projections.loadStitched(a, d, store, try std.fmt.bufPrint(&buf, "{s}.shared_expert", .{prefix}), &.{ ".gate_proj", ".up_proj" }, 2 * width, wt.dims);
            if (shared[0].native == null) return error.UnsupportedQuantization;
            const key = try std.fmt.bufPrint(&buf, "{s}.shared_expert.down_proj", .{prefix});
            shared[2] = try projections.load(a, d, store, key, wt.dims, width);
            if (shared[2].native == null) return error.UnsupportedQuantization;
        }
    }
    return .{
        .experts = e,
        .shared = shared,
        .rank = rank,
        .world = world,
        .split_shared = split,
        .int4 = q4,
        .shared_width = width,
        .shared_fused = !split,
    };
}

test "the stitched gate|up keeps the two weights' K slices, so its sums are their bits" {
    // the fused weight's slices come from its shape alone (qmmf.splitK), so its sums are the two weights' bits
    for ([_]usize{ wt.moe_w, wt.shared_w }) |width| {
        // gate and up are the same shape, so one comparison covers both halves of the fused weight
        try std.testing.expectEqual(cuda.qmmf.splitK(2 * width, wt.dims), cuda.qmmf.splitK(width, wt.dims));
    }
}
