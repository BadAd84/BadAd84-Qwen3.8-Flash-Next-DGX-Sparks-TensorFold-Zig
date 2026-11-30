//! The MoE pass's native experts: NVFP4 or block-FP8 pairs (whole experts a rank at --tp), shared on rank 0, rank sum.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mixed = @import("cuda_mixed_experts.zig");
const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
const shared = @import("cuda_batch_side.zig");
const exchange = @import("cuda_moe_exchange.zig");
const Kernels = @import("cuda_batch_kernels.zig").Kernels;

const dims = wt.dims;
const experts_n = wt.experts_n;

/// y's zeros before the routed partials and the shared slot; moeBlock clears before forking the shared expert.
pub fn clearY(self: anytype, native: *const mixed.Owned, n: usize) !void {
    const s = self.s;
    const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
    if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
}

/// The native block's prefix before the router: y's zeros, then (TF_FLASHNEXT_SHARED_EARLY_ROWS) the early fork.
pub fn prefix(self: anytype, native: *const mixed.Owned, n: usize) !?shared.Side {
    try clearY(self, native, n);
    if (!shared.early(native, self.s.shared_early_rows, self.hooks.prompt, n)) return null;
    return shared.fork(self, native, n);
}

/// moeBlockKeep's native layer: routed fp32 rows into y, the shared slot's on rank 0; `forked` is the early fork.
pub fn run(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, forked: ?shared.Side) !void {
    const s = self.s;
    if (native.tfq3) |*tl| {
        const tk = if (self.k.tfq3) |*t| t else return error.UnsupportedQuantization;
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, s.picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        return;
    }
    const owned = &native.experts;
    // the rank's experts and one skip id past them (the shared slot at world 1; every other rank's pick at --tp)
    const e = owned.count + 1;
    const skip: i32 = @intCast(owned.count);
    const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
    const side = forked orelse try shared.fork(self, native, n);
    if (native.int4) |q| {
        // INT4-AutoRound: the GPTQ int4 gate/up SwiGLU and down (fn_int4.cu), the shared slot's items skipped. Both
        // forms are decided before the plan is made: a prompt gate/up routes 64-pair items (the prompt down reuses
        // that plan), a decode gate/up routes the 16-pair tile and a prompt down re-plans at 64 after gate/up read
        // it, the same control flow as production's moeRowsInt4 and int4Down. The prompt forms are only eligible
        // while the batch holds at most TF_FLASHNEXT_INT4_PROMPT_MAX_STREAMS admitted streams (0: no limit).
        const int4 = @import("cuda_int4.zig");
        const k = &self.k.int4;
        const max = self.prompt_max_streams orelse int4.promptMaxStreams();
        const pgu = int4.gateUpForm(pairs, self.admitted_streams, max, k.pgu, int4.gateUpPromptFits(q.ex, s.mixed, dims, s.moe_act)) == .prompt;
        const pdn = int4.downForm(pairs, self.admitted_streams, max, int4.promptDownOn(), int4.downPromptFits(q.ex, s.moe_act, q.ex.width, s.y)) == .prompt;
        const tile = int4.planTile(pairs, pgu, int4.wantedTile());
        try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
        if (pgu) try int4.gateUpPrompt(k, self.stream, s.mixed, dims, q.ex, plan, s.slots, e, s.moe_act, n, skip) else try int4.gateUp(k, self.stream, s.mixed, dims, q.ex, plan, s.slots, e, s.moe_act, n, skip, tile);
        if (pdn) {
            if (int4.downReplan(tile)) try self.k.router.route(self.stream, picks, pairs, e, int4.prompt_down_tile, plan);
            try int4.downPrompt(k, self.stream, s.moe_act, q.ex.width, q.ex, plan, s.slots, e, s.y, true, n, skip);
        } else try int4.down(k, self.stream, s.moe_act, q.ex.width, q.ex, plan, s.slots, e, s.y, true, n, skip, tile);
    } else switch (owned.format) {
        .nvfp4 => {
            const pt = nvfp4_tile.size(self.k, n);
            try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
            const items = cuda.grouped.maxItems(pairs, e, pt);
            try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
            try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
        },
        .fp8g => try fp8(self.k, self.stream, s.picks, s.mixed, owned.view(), plan, pairs, n, s.y, s.moe_act, s.slots),
        else => return error.UnsupportedQuantization,
    }
    if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
    if (native.world != 1) {
        const collective = self.m.collective orelse return error.TensorParallelUnavailable;
        if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
        try collective.sum(self.stream, s.y, pairs * dims);
    }
}

/// One rank's down kernel and sharedScatter write every MoE slot; another rank needs y cleared for the rank sum.
pub fn clearsY(world: usize, rank: usize) bool {
    return world != 1 or rank != 0;
}

/// `picks` as this rank's expert ids into `out`: its own experts from 0, every other id (and the shared slot) `count`.
fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, count: usize) !u64 {
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(out);
    for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(self.k.ep_picks, .{ .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
    return out;
}

/// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64, slot_n: usize) !void {
    if (layer.format != .fp8g) return error.UnsupportedQuantization;
    const e = experts_n + 1;
    const prompt = nvfp4_tile.size(k, n) != 16;
    const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
    try k.router.route(stream, picks, pairs, e, tile, plan);
    const items = cuda.grouped.maxItems(pairs, e, tile);
    try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slot_n }, layer, plan, prompt, act, items, experts_n);
    try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
}
