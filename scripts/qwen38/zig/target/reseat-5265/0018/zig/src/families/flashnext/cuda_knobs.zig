//! Flash Next's n-gram, row-cache, prompt-path and prompt-shape switches; the defaults keep the plain paths.
const sys = @import("sys");

/// TF_FLASHNEXT_GATHER_READ=pread: the table's rows through a row cache and parked readers; 0 keeps the plain reader.
pub fn gatherRead() sys.environment.Error!bool {
    return (try sys.environment.read(usize, "TF_FLASHNEXT_GATHER_READ", 0)) == 1;
}

/// TF_FLASHNEXT_GATHER_DIRECT=0: the row cache reads through the page cache instead of O_DIRECT.
pub fn gatherDirect() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_GATHER_DIRECT", true);
}

/// TF_FLASHNEXT_GATHER_THREADS: parked readers of the row cache (0 to 128, default 128; 0 gathers every row itself).
pub fn gatherThreads() sys.environment.Error!usize {
    return sys.environment.read(usize, "TF_FLASHNEXT_GATHER_THREADS", 128);
}

/// TF_FLASHNEXT_GATHER_CACHE_MIB: the row cache's address space in MiB (default 256; only slots in use are resident).
pub fn gatherCacheMib() sys.environment.Error!usize {
    return sys.environment.read(usize, "TF_FLASHNEXT_GATHER_CACHE_MIB", 256);
}

/// TF_FLASHNEXT_DRAFT_AHEAD=1: a drafted token's rows are read while the head drafts the next (needs the row cache).
pub fn draftAhead() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_DRAFT_AHEAD", false);
}

/// TF_FLASHNEXT_PREFILL_TAIL: a last prompt chunk under this many rows is evened out with the one before it (0: off).
pub fn prefillTail() sys.environment.Error!usize {
    return sys.environment.read(usize, "TF_FLASHNEXT_PREFILL_TAIL", 0);
}

/// TF_FLASHNEXT_GATHER_EARLY=1: every stream's n-gram rows gathered in one pool call, not one call a stream.
pub fn gatherEarly() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_GATHER_EARLY", false);
}

/// TF_FLASHNEXT_GATHER_LOG=1: log the gather's and the PLE join's waits of shared passes, 100 passes a line.
pub fn gatherLog() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_GATHER_LOG", false);
}

/// TF_FLASHNEXT_GATHER_LOCK_SCALES=1: lock the n-gram tables' scale arrays in memory at load (lockScales).
pub fn gatherLockScales() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_GATHER_LOCK_SCALES", false);
}

/// TF_FLASHNEXT_PROMPT_SYNC=1: drain the stream after every non-final prompt chunk (the old engine's behavior).
pub fn chunkSync() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_PROMPT_SYNC", false);
}

/// TF_FLASHNEXT_PROMPT_MX128=N: the narrowest MXFP8 projection taking the relaxed tile; default 0: the exact kernels.
pub fn mx128MinN() sys.environment.Error!usize {
    return sys.environment.read(usize, "TF_FLASHNEXT_PROMPT_MX128", 0);
}

/// TF_FLASHNEXT_HEAD_PIECE: the rows a prompt chunk MTP head pass takes at most (256, the decode piece).
pub fn headPiece() sys.environment.Error!usize {
    const rows = try sys.environment.read(usize, "TF_FLASHNEXT_HEAD_PIECE", 256);
    if (rows > @import("cuda_scratch_sizes.zig").head_piece_max) {
        @import("std").log.err("TF_FLASHNEXT_HEAD_PIECE={d}: the part scratch holds head pieces of at most {d} rows", .{ rows, @import("cuda_scratch_sizes.zig").head_piece_max });
        return error.InvalidEnvironment;
    }
    return rows;
}

/// TF_FLASHNEXT_PROMPT_SHARED_DIRECT=1: the MoE write-back reads the shared expert fp32 output in place.
pub fn sharedDirect() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_PROMPT_SHARED_DIRECT", false);
}

/// TF_FLASHNEXT_PROMPT_GEMM2=1: the relaxed prompt tile runs two stages and two blocks an SM, same arithmetic and bits.
pub fn promptGemm2() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_PROMPT_GEMM2", false);
}

/// TF_FLASHNEXT_READOUT_FUSE=1: a decode read-out's reduce, act and mix run in its down's and up's epilogues.
pub fn readoutFuse() sys.environment.Error!bool {
    return sys.environment.read(bool, "TF_FLASHNEXT_READOUT_FUSE", false);
}
