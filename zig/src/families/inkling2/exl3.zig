//! Inkling 2's EXL3 tensors: a whole exllamav3 1.x pack on mul1 (an inkling2 architecture added to it), or a
//! checkpoint whose routed experts alone are EXL3 on mcg beside BF16 dense weights. Rank cuts, grouped experts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const shard = @import("shard.zig");
const experts_run = @import("experts.zig");

const Tensor = core.checkpoint.Tensor;

/// The codebook markers' values: each stored projection names its codebook by one of these i32 scalars.
const mul1_magic: u32 = 0x83DCD12D;
const mcg_magic: u32 = 0xCBAC1FED;

pub const Codebook = cuda.exl3.Codebook;

/// What a rank takes of a projection: all of it, its output columns, or its input rows (each a multiple of 128).
pub const Cut = union(enum) { whole, cols: shard.Span, rows: shard.Span };

/// The device side of a load: uploads go through `put`, dense weights reserve their scratch on `dense`.
pub const Sink = struct {
    ctx: *anyopaque,
    put: *const fn (ctx: *anyopaque, bytes: []const u8) anyerror!u64,
    dense: *cuda.exl3.Dense,
    stream: cuda.Stream,
};

/// Single-owner 2-slot 64 MiB pinned host ring for zero-bounce async HtoD weight uploads on one stream.
pub const UploadRing = struct {
    pub const slot_bytes: usize = 64 << 20;

    d: *const cuda.Driver,
    stream: cuda.Stream,
    buf: [2]cuda.HostBuffer,
    ev: [2]cuda.Event,
    used: [2]bool = .{ false, false },
    slot: u1 = 0,

    pub fn init(d: *const cuda.Driver, stream: cuda.Stream) !UploadRing {
        var b0 = try cuda.HostBuffer.alloc(d, slot_bytes);
        errdefer b0.free();
        var b1 = try cuda.HostBuffer.alloc(d, slot_bytes);
        errdefer b1.free();
        var e0 = try cuda.Event.init(d, false);
        errdefer e0.deinit();
        var e1 = try cuda.Event.init(d, false);
        errdefer e1.deinit();
        return .{ .d = d, .stream = stream, .buf = .{ b0, b1 }, .ev = .{ e0, e1 } };
    }

    pub fn deinit(r: *UploadRing) void {
        r.stream.synchronize() catch {};
        for (&r.ev) |*e| e.deinit();
        for (&r.buf) |*b| b.free();
        r.* = undefined;
    }

    pub fn acquire(r: *UploadRing) !struct { slot: u1, mem: []u8 } {
        const s = r.slot;
        if (r.used[s]) try r.ev[s].synchronize();
        return .{ .slot = s, .mem = r.buf[s].bytes };
    }

    pub fn submit(r: *UploadRing, slot: u1, dst: u64, len: usize) !void {
        if (len == 0) return;
        try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst, r.buf[slot].bytes.ptr, len, r.stream.handle), "cuMemcpyHtoDAsync");
        try r.ev[slot].record(r.stream);
        r.used[slot] = true;
        r.slot = slot ^ 1;
    }

    /// Submit two disjoint spans from the same pinned slot (`[0..len_a) -> dst_a` and `[len_a..len_a+len_b) -> dst_b`).
    pub fn submitDual(r: *UploadRing, slot: u1, dst_a: u64, len_a: usize, dst_b: u64, len_b: usize) !void {
        if (len_a > 0) try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst_a, r.buf[slot].bytes.ptr, len_a, r.stream.handle), "cuMemcpyHtoDAsync");
        if (len_b > 0) try r.d.check(r.d.api.cuMemcpyHtoDAsync_v2(dst_b, r.buf[slot].bytes.ptr + len_a, len_b, r.stream.handle), "cuMemcpyHtoDAsync");
        if (len_a > 0 or len_b > 0) {
            try r.ev[slot].record(r.stream);
            r.used[slot] = true;
            r.slot = slot ^ 1;
        }
    }

    pub fn upload(r: *UploadRing, dst: u64, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            const n = @min(slot_bytes, bytes.len - off);
            const tok = try r.acquire();
            @memcpy(tok.mem[0..n], bytes[off..][0..n]);
            try r.submit(tok.slot, dst + off, n);
            off += n;
        }
    }

    pub fn allocAndUpload(r: *UploadRing, bytes: []const u8) !cuda.DeviceBuffer {
        var b = try cuda.DeviceBuffer.alloc(r.d, bytes.len);
        errdefer {
            r.stream.synchronize() catch {};
            b.free();
        }
        try r.upload(b.ptr, bytes);
        return b;
    }
};

/// NCCL communicator passed from `native.zig` for TP=2 split-read expert swapping during load.
pub const LoadNccl = struct {
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
};

/// Fixed 64-byte header exchanged before every per-projection NCCL bulk swap (prevents variable-bitrate deadlocks).
pub const exl3_hdr_magic: u32 = 0x54465350; // "TFSP"
pub const Exl3ProjHdr = extern struct {
    magic: u32,
    layer: u32,
    proj: u32,
    count: u32,
    words_bytes: u64,
    su_bytes: u64,
    sv_bytes: u64,
    uniform_k2: u32,
    bits_lo: u32,
    bits_hi: u32,
    codebook: u32,
    shared_in: u32,
    _pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Exl3ProjHdr) == 64);
}

/// Reusable single-projection device scratch for TP=2 split-read NCCL swap (<= ~1.05 GiB transient, freed after k=half-1).
pub const PeerScratch = struct {
    words: ?cuda.DeviceBuffer = null,
    su: ?cuda.DeviceBuffer = null,
    sv: ?cuda.DeviceBuffer = null,
    k2: ?cuda.DeviceBuffer = null,
    at_tx: ?cuda.DeviceBuffer = null,
    at_rx: ?cuda.DeviceBuffer = null,
    hdr_tx: ?cuda.DeviceBuffer = null,
    hdr_rx: ?cuda.DeviceBuffer = null,

    fn ensure(slot: *?cuda.DeviceBuffer, d: *const cuda.Driver, stream: cuda.Stream, need: usize) !u64 {
        if (slot.*) |*b| {
            if (b.len >= need) return b.ptr;
            try stream.synchronize();
            b.free();
            slot.* = null;
        }
        const nb = try cuda.DeviceBuffer.alloc(d, need);
        slot.* = nb;
        return nb.ptr;
    }

    pub fn deinit(p: *PeerScratch, stream: cuda.Stream) void {
        stream.synchronize() catch {};
        inline for (.{ "words", "su", "sv", "k2", "at_tx", "at_rx", "hdr_tx", "hdr_rx" }) |name| {
            if (@field(p, name)) |*b| {
                b.free();
                @field(p, name) = null;
            }
        }
    }
};

/// Callback allocating a tracked final DeviceBuffer inside `Weights`.
pub const AllocSink = struct {
    ctx: *anyopaque,
    alloc: *const fn (ctx: *anyopaque, len: usize) anyerror!u64,
};

/// config.json's quantization_config, before a tensor is read: EXL3 from exllamav3 1.x on mul1 (a whole pack), or on
/// mcg (routed experts only, every other tensor the source's; pack_weights checks that the dense tensors are BF16).
/// Each tensor's width and codebook marker are checked as it loads.
pub fn admit(gpa: std.mem.Allocator, config_json: []const u8) !Codebook {
    const doc = try std.json.parseFromSlice(std.json.Value, gpa, config_json, .{});
    defer doc.deinit();
    if (doc.value != .object) return error.NotExl3;
    const q = doc.value.object.get("quantization_config") orelse return error.NotExl3;
    if (q != .object) return error.NotExl3;
    const method = q.object.get("quant_method") orelse return error.NotExl3;
    if (method != .string or !std.mem.eql(u8, method.string, "exl3")) return error.NotExl3;
    const book = q.object.get("codebook") orelse return error.UnsupportedExl3;
    if (book != .string) return error.UnsupportedExl3;
    if (std.mem.eql(u8, book.string, "mcg")) return .mcg;
    if (!std.mem.eql(u8, book.string, "mul1")) return error.UnsupportedExl3;
    const version = q.object.get("version") orelse return error.UnsupportedExl3;
    if (version != .string or !std.mem.startsWith(u8, version.string, "1.")) return error.UnsupportedExl3;
    return .mul1;
}

/// One stored projection's tensors, checked: trellis [k/16][n/16][16 * bits] i16, the mul1 or mcg marker, fp16 suh
/// and svh.
pub const Group = struct {
    trellis: Tensor,
    suh: Tensor,
    svh: Tensor,
    halves: u32,
    codebook: Codebook = .mul1,

    fn tile(g: Group) usize {
        return g.halves * 16;
    }
};

pub fn group(ck: *core.Checkpoint, base: []const u8, n: usize, k: usize) !Group {
    var buf: [192]u8 = undefined;
    const t = try ck.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{base}));
    if (t.dtype != .i16 or t.rank != 3 or t.dim(0) != k / 16 or t.dim(1) != n / 16 or t.dim(2) % 8 != 0) {
        std.log.err("inkling2: {s}.trellis is not [{d}, {d}, 16 * bits]", .{ base, k / 16, n / 16 });
        return error.UnexpectedInkling2Tensor;
    }
    const halves = t.dim(2) / 8;
    if (halves < 2 or halves > 16) return error.UnsupportedExl3;
    const book: Codebook = if (ck.has(try std.fmt.bufPrint(&buf, "{s}.mul1", .{base}))) .mul1 else .mcg;
    const marker = try ck.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ base, @tagName(book) }));
    const magic: u32 = if (book == .mul1) mul1_magic else mcg_magic;
    if (marker.dtype != .i32 or marker.bytes.len != 4 or std.mem.readInt(u32, marker.bytes[0..4], .little) != magic) return error.UnsupportedExl3;
    const suh = try ck.get(try std.fmt.bufPrint(&buf, "{s}.suh", .{base}));
    const svh = try ck.get(try std.fmt.bufPrint(&buf, "{s}.svh", .{base}));
    if (!suh.is(.f16, &.{k}) or !svh.is(.f16, &.{n})) return error.UnexpectedInkling2Tensor;
    return .{ .trellis = t, .suh = suh, .svh = svh, .halves = @intCast(halves), .codebook = book };
}

/// Validate `c` and return exact `{ trellis_bytes, suh_bytes, svh_bytes }` for `cutInto`.
pub fn cutBytes(g: Group, n: usize, k: usize, c: Cut) ![3]usize {
    const tb = g.tile();
    return switch (c) {
        .whole => .{ g.trellis.bytes.len, g.suh.bytes.len, g.svh.bytes.len },
        .cols => |s| blk: {
            if (s.lo % 128 != 0 or s.len() % 128 != 0 or s.hi > n or s.len() == 0) return error.BadSplit;
            break :blk .{ (k / 16) * (s.len() / 16) * tb, g.suh.bytes.len, 2 * s.len() };
        },
        .rows => |s| blk: {
            if (s.lo % 128 != 0 or s.len() % 128 != 0 or s.hi > k or s.len() == 0) return error.BadSplit;
            break :blk .{ (s.len() / 16) * (n / 16) * tb, 2 * s.len(), g.svh.bytes.len };
        },
    };
}

/// Zero-allocation cut directly into caller-provided exact slices (bit-identical to `cut`).
pub fn cutInto(g: Group, n: usize, k: usize, c: Cut, tr_dst: []u8, su_dst: []u8, sv_dst: []u8) ![2]usize {
    const sz = try cutBytes(g, n, k, c);
    std.debug.assert(tr_dst.len == sz[0] and su_dst.len == sz[1] and sv_dst.len == sz[2]);
    cutIntoUnchecked(g, n, k, c, tr_dst, su_dst, sv_dst);
    return switch (c) {
        .whole => .{ k, n },
        .cols => |s| .{ k, s.len() },
        .rows => |s| .{ s.len(), n },
    };
}

fn cutIntoUnchecked(g: Group, n: usize, k: usize, c: Cut, tr_dst: []u8, su_dst: []u8, sv_dst: []u8) void {
    const tb = g.tile();
    const nt = n / 16;
    const tr = g.trellis.bytes;
    switch (c) {
        .whole => {
            @memcpy(tr_dst, tr);
            @memcpy(su_dst, g.suh.bytes);
            @memcpy(sv_dst, g.svh.bytes);
        },
        .cols => |s| {
            const row_bytes = (s.len() / 16) * tb;
            const lo_off = (s.lo / 16) * tb;
            const full_row = nt * tb;
            for (0..k / 16) |kt| {
                @memcpy(tr_dst[kt * row_bytes ..][0..row_bytes], tr[kt * full_row + lo_off ..][0..row_bytes]);
            }
            @memcpy(su_dst, g.suh.bytes);
            @memcpy(sv_dst, g.svh.bytes[2 * s.lo .. 2 * s.hi]);
        },
        .rows => |s| {
            @memcpy(tr_dst, tr[s.lo / 16 * nt * tb .. s.hi / 16 * nt * tb]);
            @memcpy(su_dst, g.suh.bytes[2 * s.lo .. 2 * s.hi]);
            @memcpy(sv_dst, g.svh.bytes);
        },
    }
}

/// Single-pass dual cut of one expert tensor into rank-local `(tr_a, su_a, sv_a)` and peer `(tr_b, su_b, sv_b)`.
/// For `!down` (column cuts), walks `kt` rows once so adjacent rank halves are read sequentially from page cache.
pub fn cutDualInto(
    g: Group,
    n: usize,
    k: usize,
    down: bool,
    span_a: shard.Span,
    span_b: shard.Span,
    tr_a: []u8,
    su_a: []u8,
    sv_a: []u8,
    tr_b: []u8,
    su_b: []u8,
    sv_b: []u8,
) !void {
    const ca: Cut = if (down) .{ .rows = span_a } else .{ .cols = span_a };
    const cb: Cut = if (down) .{ .rows = span_b } else .{ .cols = span_b };
    const sa = try cutBytes(g, n, k, ca);
    const sb = try cutBytes(g, n, k, cb);
    std.debug.assert(tr_a.len == sa[0] and su_a.len == sa[1] and sv_a.len == sa[2]);
    std.debug.assert(tr_b.len == sb[0] and su_b.len == sb[1] and sv_b.len == sb[2]);
    cutDualIntoUnchecked(g, n, k, down, span_a, span_b, tr_a, su_a, sv_a, tr_b, su_b, sv_b);
}

fn cutDualIntoUnchecked(
    g: Group,
    n: usize,
    k: usize,
    down: bool,
    span_a: shard.Span,
    span_b: shard.Span,
    tr_a: []u8,
    su_a: []u8,
    sv_a: []u8,
    tr_b: []u8,
    su_b: []u8,
    sv_b: []u8,
) void {
    if (down) {
        cutIntoUnchecked(g, n, k, .{ .rows = span_a }, tr_a, su_a, sv_a);
        cutIntoUnchecked(g, n, k, .{ .rows = span_b }, tr_b, su_b, sv_b);
        return;
    }
    const tb = g.tile();
    const nt = n / 16;
    const full_row = nt * tb;
    const a_row = (span_a.len() / 16) * tb;
    const a_lo = (span_a.lo / 16) * tb;
    const b_row = (span_b.len() / 16) * tb;
    const b_lo = (span_b.lo / 16) * tb;
    const tr = g.trellis.bytes;
    for (0..k / 16) |kt| {
        const base = kt * full_row;
        @memcpy(tr_a[kt * a_row ..][0..a_row], tr[base + a_lo ..][0..a_row]);
        @memcpy(tr_b[kt * b_row ..][0..b_row], tr[base + b_lo ..][0..b_row]);
    }
    @memcpy(su_a, g.suh.bytes);
    @memcpy(su_b, g.suh.bytes);
    @memcpy(sv_a, g.svh.bytes[2 * span_a.lo .. 2 * span_a.hi]);
    @memcpy(sv_b, g.svh.bytes[2 * span_b.lo .. 2 * span_b.hi]);
}

const max_cut_workers = 8;

/// Parallel pure-CPU batch cut of disjoint experts into pre-sized caller buffers (zero CUDA calls in workers).
pub fn cutBatchParallel(
    groups: []const Group,
    n: usize,
    k: usize,
    down: bool,
    span_a: shard.Span,
    off_a: []const usize,
    len_a: []const usize,
    tr_a: []u8,
    su_a: []u8,
    sv_a: []u8,
    su_stride_a: usize,
    sv_stride_a: usize,
    span_b: ?shard.Span,
    off_b: []const usize,
    len_b: []const usize,
    tr_b: []u8,
    su_b: []u8,
    sv_b: []u8,
    su_stride_b: usize,
    sv_stride_b: usize,
) void {
    if (groups.len == 0) return;
    const Job = struct {
        groups: []const Group,
        n: usize,
        k: usize,
        down: bool,
        span_a: shard.Span,
        off_a: []const usize,
        len_a: []const usize,
        tr_a: []u8,
        su_a: []u8,
        sv_a: []u8,
        su_stride_a: usize,
        sv_stride_a: usize,
        span_b: ?shard.Span,
        off_b: []const usize,
        len_b: []const usize,
        tr_b: []u8,
        su_b: []u8,
        sv_b: []u8,
        su_stride_b: usize,
        sv_stride_b: usize,
        next: std.atomic.Value(usize) = .init(0),

        fn run(j: *@This()) void {
            while (true) {
                const idx = j.next.fetchAdd(1, .monotonic);
                if (idx >= j.groups.len) return;
                const g = j.groups[idx];
                const ta = j.tr_a[j.off_a[idx]..][0..j.len_a[idx]];
                const sua = j.su_a[idx * j.su_stride_a ..][0..j.su_stride_a];
                const sva = j.sv_a[idx * j.sv_stride_a ..][0..j.sv_stride_a];
                if (j.span_b) |sb| {
                    const tb_dst = j.tr_b[j.off_b[idx]..][0..j.len_b[idx]];
                    const sub = j.su_b[idx * j.su_stride_b ..][0..j.su_stride_b];
                    const svb = j.sv_b[idx * j.sv_stride_b ..][0..j.sv_stride_b];
                    cutDualIntoUnchecked(g, j.n, j.k, j.down, j.span_a, sb, ta, sua, sva, tb_dst, sub, svb);
                } else {
                    const c: Cut = if (j.down) .{ .rows = j.span_a } else .{ .cols = j.span_a };
                    cutIntoUnchecked(g, j.n, j.k, c, ta, sua, sva);
                }
            }
        }
    };
    var job: Job = .{
        .groups = groups,
        .n = n,
        .k = k,
        .down = down,
        .span_a = span_a,
        .off_a = off_a,
        .len_a = len_a,
        .tr_a = tr_a,
        .su_a = su_a,
        .sv_a = sv_a,
        .su_stride_a = su_stride_a,
        .sv_stride_a = sv_stride_a,
        .span_b = span_b,
        .off_b = off_b,
        .len_b = len_b,
        .tr_b = tr_b,
        .su_b = su_b,
        .sv_b = sv_b,
        .su_stride_b = su_stride_b,
        .sv_stride_b = sv_stride_b,
    };
    const workers = @min(max_cut_workers, groups.len);
    var threads: [max_cut_workers - 1]?std.Thread = @splat(null);
    if (workers > 1) {
        for (threads[0 .. workers - 1]) |*t| {
            t.* = std.Thread.spawn(.{}, Job.run, .{&job}) catch null;
        }
    }
    job.run();
    for (&threads) |*t| if (t.*) |th| {
        th.join();
        t.* = null;
    };
}

/// The cut's shape (k, n) and, appended to `out`, its trellis words, suh and svh in the stored layout.
pub fn cut(gpa: std.mem.Allocator, g: Group, n: usize, k: usize, c: Cut, out: *std.ArrayList(u8), suh: *std.ArrayList(u8), svh: *std.ArrayList(u8)) ![2]usize {
    const tb = g.tile();
    const nt = n / 16;
    const tr = g.trellis.bytes;
    switch (c) {
        .whole => {
            try out.appendSlice(gpa, tr);
            try suh.appendSlice(gpa, g.suh.bytes);
            try svh.appendSlice(gpa, g.svh.bytes);
            return .{ k, n };
        },
        .cols => |s| {
            if (s.lo % 128 != 0 or s.len() % 128 != 0 or s.hi > n or s.len() == 0) return error.BadSplit;
            try out.ensureUnusedCapacity(gpa, (k / 16) * (s.len() / 16) * tb);
            for (0..k / 16) |kt| try out.appendSlice(gpa, tr[(kt * nt + s.lo / 16) * tb ..][0 .. s.len() / 16 * tb]);
            try suh.appendSlice(gpa, g.suh.bytes);
            try svh.appendSlice(gpa, g.svh.bytes[2 * s.lo .. 2 * s.hi]);
            return .{ k, s.len() };
        },
        .rows => |s| {
            if (s.lo % 128 != 0 or s.len() % 128 != 0 or s.hi > k or s.len() == 0) return error.BadSplit;
            try out.appendSlice(gpa, tr[s.lo / 16 * nt * tb .. s.hi / 16 * nt * tb]);
            try suh.appendSlice(gpa, g.suh.bytes[2 * s.lo .. 2 * s.hi]);
            try svh.appendSlice(gpa, g.svh.bytes);
            return .{ s.len(), n };
        },
    }
}

/// The stored [n][k] projection under `base`, cut to the rank, on the device for cuda.exl3.Dense.
pub fn linear(gpa: std.mem.Allocator, ck: *core.Checkpoint, sink: Sink, base: []const u8, n: usize, k: usize, c: Cut) !cuda.exl3.Weight {
    const g = try group(ck, base, n, k);
    // the dense EXL3 projections are validated on mul1 only (an mcg checkpoint keeps its dense weights BF16)
    if (g.codebook != .mul1 or cuda.exl3.variantIndex(g.halves, .mul1, 4) == null) return error.UnsupportedExl3;
    var tr: std.ArrayList(u8) = .empty;
    defer tr.deinit(gpa);
    var su: std.ArrayList(u8) = .empty;
    defer su.deinit(gpa);
    var sv: std.ArrayList(u8) = .empty;
    defer sv.deinit(gpa);
    const kn = try cut(gpa, g, n, k, c, &tr, &su, &sv);
    const st = cuda.exl3.strides(kn[0], kn[1], g.halves, false);
    const w: cuda.exl3.Weight = .{
        .trellis = try sink.put(sink.ctx, tr.items),
        .suh = try sink.put(sink.ctx, su.items),
        .svh = try sink.put(sink.ctx, sv.items),
        .k = @intCast(kn[0]),
        .n = @intCast(kn[1]),
        .halves = g.halves,
        .codebook = .mul1,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };
    try sink.dense.reserve(sink.stream, w);
    return w;
}

/// A layer's routed experts on the device and the least and most half-bit widths among their tensors.
pub const Experts = struct { layer: cuda.exl3_experts.Layer, bits: experts_run.Bits };

/// Layer `i`'s routed experts as one grouped EXL3 layer: gate and up by the rank's columns, down by its rows. Every
/// expert tensor of the layer must be on the same codebook (mul1 or mcg), the one the grouped kernel launches.
pub fn experts(gpa: std.mem.Allocator, ck: *core.Checkpoint, sink: Sink, prefix: []const u8, i: u32, count: usize, d: usize, inter: usize, span: shard.Span) !Experts {
    const mods = [3][]const u8{ "gate_proj", "up_proj", "down_proj" };
    var ptrs: [3]u64 = undefined;
    var k2: [3]u64 = undefined;
    var suh: [3]u64 = undefined;
    var svh: [3]u64 = undefined;
    var base_buf: [160]u8 = undefined;
    var bits: experts_run.Bits = .{ .lo = 16, .hi = 0 };
    var book: ?Codebook = null;
    var uniform: [3]u32 = .{ 0, 0, 0 }; // a projection's half-bit width when every expert of the layer has it, else 0
    var first_suh: std.ArrayList(u8) = .empty; // expert 0's gate suh, to check every gate and up shares it
    defer first_suh.deinit(gpa);
    var shared_in = true;
    for (mods, 0..) |mod, m| {
        const down = m == 2;
        const n = if (down) d else inter;
        const k = if (down) inter else d;
        var tr: std.ArrayList(u8) = .empty;
        defer tr.deinit(gpa);
        var su: std.ArrayList(u8) = .empty;
        defer su.deinit(gpa);
        try su.ensureTotalCapacity(gpa, count * (if (down) span.len() else k) * 2);
        var sv: std.ArrayList(u8) = .empty;
        defer sv.deinit(gpa);
        try sv.ensureTotalCapacity(gpa, count * (if (down) n else span.len()) * 2);
        const at = try gpa.alloc(usize, count);
        defer gpa.free(at);
        const widths = try gpa.alloc(i32, count);
        defer gpa.free(widths);
        for (0..count) |e| {
            const base = try std.fmt.bufPrint(&base_buf, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ prefix, i, e, mod });
            const g = try group(ck, base, n, k);
            if (book) |b| if (b != g.codebook) {
                std.log.err("inkling2: {s} is on {s}, layer {d}'s other experts on {s}", .{ base, @tagName(g.codebook), i, @tagName(b) });
                return error.UnsupportedExl3;
            };
            book = g.codebook;
            if (e == 0) try tr.ensureTotalCapacity(gpa, count * (d / 16) * (span.len() / 16) * g.tile());
            at[e] = tr.items.len;
            widths[e] = @intCast(g.halves);
            if (e == 0) uniform[m] = g.halves else if (uniform[m] != g.halves) uniform[m] = 0;
            bits = .{ .lo = @min(bits.lo, g.halves), .hi = @max(bits.hi, g.halves) };
            _ = try cut(gpa, g, n, k, if (down) .{ .rows = span } else .{ .cols = span }, &tr, &su, &sv);
        }
        if (!down) { // one suh vector for every gate and up of the layer (Inkling 2 checkpoints): rotate rows once
            const vb = k * 2;
            if (su.items.len != count * vb) shared_in = false else {
                if (m == 0) try first_suh.appendSlice(gpa, su.items[0..vb]);
                var e: usize = 0;
                while (shared_in and e < count) : (e += 1) {
                    if (!std.mem.eql(u8, first_suh.items, su.items[e * vb ..][0..vb])) shared_in = false;
                }
            }
        }
        const words = try sink.put(sink.ctx, tr.items);
        const table = try gpa.alloc(u64, count);
        defer gpa.free(table);
        for (table, at) |*t, off| t.* = words + off;
        ptrs[m] = try sink.put(sink.ctx, std.mem.sliceAsBytes(table));
        k2[m] = try sink.put(sink.ctx, std.mem.sliceAsBytes(widths));
        suh[m] = try sink.put(sink.ctx, su.items);
        svh[m] = try sink.put(sink.ctx, sv.items);
    }
    return .{ .bits = bits, .layer = .{
        .gate = ptrs[0],
        .up = ptrs[1],
        .down = ptrs[2],
        .gate_k2 = k2[0],
        .up_k2 = k2[1],
        .down_k2 = k2[2],
        .suh_g = suh[0],
        .suh_u = suh[1],
        .svh_g = svh[0],
        .svh_u = svh[1],
        .suh_d = suh[2],
        .svh_d = svh[2],
        .experts = count,
        .dims = d,
        .width = span.len(),
        .codebook = book orelse return error.UnexpectedInkling2Tensor,
        // the tiled prompt kernels take one width for gate and up and one for down (experts.promptable)
        .uniform_k2_gu = if (uniform[0] == uniform[1]) uniform[0] else 0,
        .uniform_k2_d = uniform[2],
        .shared_gu_in = shared_in,
    } };
}

fn checkSharedSuh(su_bytes: []const u8, count: usize, vb: usize, m: usize, first_suh: *std.ArrayList(u8), gpa: std.mem.Allocator, shared_in: *bool) !void {
    if (su_bytes.len != count * vb) {
        shared_in.* = false;
        return;
    }
    if (m == 0) {
        first_suh.clearRetainingCapacity();
        try first_suh.appendSlice(gpa, su_bytes[0..vb]);
    }
    var e: usize = 0;
    while (shared_in.* and e < count) : (e += 1) {
        if (!std.mem.eql(u8, first_suh.items, su_bytes[e * vb ..][0..vb])) shared_in.* = false;
    }
}

/// Parallel CPU cut directly into the single-owner 2-slot pinned `UploadRing` (zero 700 MiB intermediate heap copy).
pub fn expertsStreamed(
    gpa: std.mem.Allocator,
    ck: *core.Checkpoint,
    alloc: AllocSink,
    ring: *UploadRing,
    prefix: []const u8,
    i: u32,
    count: usize,
    d: usize,
    inter: usize,
    span: shard.Span,
) !Experts {
    const mods = [3][]const u8{ "gate_proj", "up_proj", "down_proj" };
    var ptrs: [3]u64 = undefined;
    var k2: [3]u64 = undefined;
    var suh: [3]u64 = undefined;
    var svh: [3]u64 = undefined;
    var base_buf: [160]u8 = undefined;
    var bits: experts_run.Bits = .{ .lo = 16, .hi = 0 };
    var book: ?Codebook = null;
    var uniform: [3]u32 = .{ 0, 0, 0 };
    var first_suh: std.ArrayList(u8) = .empty;
    defer first_suh.deinit(gpa);
    var shared_in = true;

    const groups = try gpa.alloc(Group, count);
    defer gpa.free(groups);
    const at = try gpa.alloc(u64, count);
    defer gpa.free(at);
    const lens = try gpa.alloc(usize, count);
    defer gpa.free(lens);
    const rel_offs = try gpa.alloc(usize, count);
    defer gpa.free(rel_offs);
    const widths = try gpa.alloc(i32, count);
    defer gpa.free(widths);
    const table = try gpa.alloc(u64, count);
    defer gpa.free(table);

    for (mods, 0..) |mod, m| {
        const down = m == 2;
        const n = if (down) d else inter;
        const k = if (down) inter else d;
        const c_cut: Cut = if (down) .{ .rows = span } else .{ .cols = span };
        const su_stride: usize = (if (down) span.len() else k) * 2;
        const sv_stride: usize = (if (down) n else span.len()) * 2;

        var total_tr: usize = 0;
        for (0..count) |e| {
            const base = try std.fmt.bufPrint(&base_buf, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ prefix, i, e, mod });
            const g = try group(ck, base, n, k);
            if (book) |b| if (b != g.codebook) {
                std.log.err("inkling2: {s} is on {s}, layer {d}'s other experts on {s}", .{ base, @tagName(g.codebook), i, @tagName(b) });
                return error.UnsupportedExl3;
            };
            book = g.codebook;
            const sz = try cutBytes(g, n, k, c_cut);
            groups[e] = g;
            at[e] = total_tr;
            lens[e] = sz[0];
            total_tr += sz[0];
            widths[e] = @intCast(g.halves);
            if (e == 0) uniform[m] = g.halves else if (uniform[m] != g.halves) uniform[m] = 0;
            bits = .{ .lo = @min(bits.lo, g.halves), .hi = @max(bits.hi, g.halves) };
        }

        const su_host = try gpa.alloc(u8, count * su_stride);
        defer gpa.free(su_host);
        const sv_host = try gpa.alloc(u8, count * sv_stride);
        defer gpa.free(sv_host);

        const words = try alloc.alloc(alloc.ctx, total_tr);
        var e0: usize = 0;
        while (e0 < count) {
            var e1 = e0;
            var batch_bytes: usize = 0;
            while (e1 < count and batch_bytes + lens[e1] <= UploadRing.slot_bytes) : (e1 += 1) {
                rel_offs[e1] = batch_bytes;
                batch_bytes += lens[e1];
            }
            if (e1 == e0) {
                // Single expert larger than 64 MiB slot: fallback to temp host alloc + chunked upload.
                const tmp_tr = try gpa.alloc(u8, lens[e0]);
                defer gpa.free(tmp_tr);
                _ = try cutInto(groups[e0], n, k, c_cut, tmp_tr, su_host[e0 * su_stride ..][0..su_stride], sv_host[e0 * sv_stride ..][0..sv_stride]);
                try ring.upload(words + at[e0], tmp_tr);
                e0 += 1;
                continue;
            }
            const tok = try ring.acquire();
            cutBatchParallel(
                groups[e0..e1],
                n,
                k,
                down,
                span,
                rel_offs[e0..e1],
                lens[e0..e1],
                tok.mem[0..batch_bytes],
                su_host[e0 * su_stride .. e1 * su_stride],
                sv_host[e0 * sv_stride .. e1 * sv_stride],
                su_stride,
                sv_stride,
                null,
                &.{},
                &.{},
                &.{},
                &.{},
                &.{},
                0,
                0,
            );
            try ring.submit(tok.slot, words + at[e0], batch_bytes);
            e0 = e1;
        }

        if (!down) try checkSharedSuh(su_host, count, k * 2, m, &first_suh, gpa, &shared_in);
        for (table, at) |*t, off| t.* = words + off;
        ptrs[m] = try alloc.alloc(alloc.ctx, std.mem.sliceAsBytes(table).len);
        try ring.upload(ptrs[m], std.mem.sliceAsBytes(table));
        k2[m] = try alloc.alloc(alloc.ctx, std.mem.sliceAsBytes(widths).len);
        try ring.upload(k2[m], std.mem.sliceAsBytes(widths));
        suh[m] = try alloc.alloc(alloc.ctx, su_host.len);
        try ring.upload(suh[m], su_host);
        svh[m] = try alloc.alloc(alloc.ctx, sv_host.len);
        try ring.upload(svh[m], sv_host);
    }

    return .{ .bits = bits, .layer = .{
        .gate = ptrs[0],
        .up = ptrs[1],
        .down = ptrs[2],
        .gate_k2 = k2[0],
        .up_k2 = k2[1],
        .down_k2 = k2[2],
        .suh_g = suh[0],
        .suh_u = suh[1],
        .svh_g = svh[0],
        .svh_u = svh[1],
        .suh_d = suh[2],
        .svh_d = svh[2],
        .experts = count,
        .dims = d,
        .width = span.len(),
        .codebook = book orelse return error.UnexpectedInkling2Tensor,
        .uniform_k2_gu = if (uniform[0] == uniform[1]) uniform[0] else 0,
        .uniform_k2_d = uniform[2],
        .shared_gu_in = shared_in,
    } };
}

/// TP=2 streamed per-layer-pair split-read + NCCL swap: reads `my_layer` once from local NVMe, dual-cuts into
/// `(my_span, peer_span)`, exchanges exact 64-byte projection headers + raw cut bytes over NCCL directly into
/// final `DeviceBuffer`s for `peer_layer`, and returns both layers' `Experts` (100% bit-identical to full-read).
pub fn expertsSplitSwap(
    gpa: std.mem.Allocator,
    ck: *core.Checkpoint,
    alloc: AllocSink,
    ring: *UploadRing,
    nccl: LoadNccl,
    scratch: *PeerScratch,
    prefix: []const u8,
    my_layer: u32,
    peer_layer: u32,
    peer_rank: c_int,
    count: usize,
    d: usize,
    inter: usize,
    my_span: shard.Span,
    peer_span: shard.Span,
) !struct { mine: Experts, peer: Experts } {
    const mods = [3][]const u8{ "gate_proj", "up_proj", "down_proj" };
    var my_ptrs: [3]u64 = undefined;
    var my_k2: [3]u64 = undefined;
    var my_suh: [3]u64 = undefined;
    var my_svh: [3]u64 = undefined;
    var my_bits: experts_run.Bits = .{ .lo = 16, .hi = 0 };
    var my_book: ?Codebook = null;
    var my_uniform: [3]u32 = .{ 0, 0, 0 };
    var my_first_suh: std.ArrayList(u8) = .empty;
    defer my_first_suh.deinit(gpa);
    var my_shared_in = true;

    var peer_ptrs: [3]u64 = undefined;
    var peer_k2: [3]u64 = undefined;
    var peer_suh: [3]u64 = undefined;
    var peer_svh: [3]u64 = undefined;
    var peer_bits: experts_run.Bits = .{ .lo = 16, .hi = 0 };
    var peer_book: ?Codebook = null;
    var peer_uniform: [3]u32 = .{ 0, 0, 0 };
    var peer_shared_in = false;

    var base_buf: [160]u8 = undefined;
    const groups = try gpa.alloc(Group, count);
    defer gpa.free(groups);
    const at_my = try gpa.alloc(u64, count);
    defer gpa.free(at_my);
    const len_my = try gpa.alloc(usize, count);
    defer gpa.free(len_my);
    const rel_my = try gpa.alloc(usize, count);
    defer gpa.free(rel_my);
    const at_peer = try gpa.alloc(u64, count);
    defer gpa.free(at_peer);
    const len_peer = try gpa.alloc(usize, count);
    defer gpa.free(len_peer);
    const rel_peer = try gpa.alloc(usize, count);
    defer gpa.free(rel_peer);
    const widths = try gpa.alloc(i32, count);
    defer gpa.free(widths);
    const table = try gpa.alloc(u64, count);
    defer gpa.free(table);
    const rx_at_host = try gpa.alloc(u64, count);
    defer gpa.free(rx_at_host);

    const hdr_tx_ptr = try PeerScratch.ensure(&scratch.hdr_tx, ring.d, ring.stream, @sizeOf(Exl3ProjHdr));
    const hdr_rx_ptr = try PeerScratch.ensure(&scratch.hdr_rx, ring.d, ring.stream, @sizeOf(Exl3ProjHdr));
    const at_tx_ptr = try PeerScratch.ensure(&scratch.at_tx, ring.d, ring.stream, count * @sizeOf(u64));
    const at_rx_ptr = try PeerScratch.ensure(&scratch.at_rx, ring.d, ring.stream, count * @sizeOf(u64));
    const k2_tx_ptr = try PeerScratch.ensure(&scratch.k2, ring.d, ring.stream, count * @sizeOf(i32));

    for (mods, 0..) |mod, m| {
        const down = m == 2;
        const n = if (down) d else inter;
        const k = if (down) inter else d;
        const cut_my: Cut = if (down) .{ .rows = my_span } else .{ .cols = my_span };
        const cut_peer: Cut = if (down) .{ .rows = peer_span } else .{ .cols = peer_span };
        const my_su_stride: usize = (if (down) my_span.len() else k) * 2;
        const my_sv_stride: usize = (if (down) n else my_span.len()) * 2;
        const peer_su_stride: usize = (if (down) peer_span.len() else k) * 2;
        const peer_sv_stride: usize = (if (down) n else peer_span.len()) * 2;

        var total_my: usize = 0;
        var total_peer: usize = 0;
        var proj_bits: experts_run.Bits = .{ .lo = 16, .hi = 0 };
        for (0..count) |e| {
            const base = try std.fmt.bufPrint(&base_buf, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ prefix, my_layer, e, mod });
            const g = try group(ck, base, n, k);
            if (my_book) |b| if (b != g.codebook) {
                std.log.err("inkling2: {s} is on {s}, layer {d}'s other experts on {s}", .{ base, @tagName(g.codebook), my_layer, @tagName(b) });
                return error.UnsupportedExl3;
            };
            my_book = g.codebook;
            const sz_my = try cutBytes(g, n, k, cut_my);
            const sz_peer = try cutBytes(g, n, k, cut_peer);
            groups[e] = g;
            at_my[e] = total_my;
            len_my[e] = sz_my[0];
            total_my += sz_my[0];
            at_peer[e] = total_peer;
            len_peer[e] = sz_peer[0];
            total_peer += sz_peer[0];
            widths[e] = @intCast(g.halves);
            if (e == 0) my_uniform[m] = g.halves else if (my_uniform[m] != g.halves) my_uniform[m] = 0;
            proj_bits = .{ .lo = @min(proj_bits.lo, g.halves), .hi = @max(proj_bits.hi, g.halves) };
        }
        my_bits = .{ .lo = @min(my_bits.lo, proj_bits.lo), .hi = @max(my_bits.hi, proj_bits.hi) };

        const my_su_host = try gpa.alloc(u8, count * my_su_stride);
        defer gpa.free(my_su_host);
        const my_sv_host = try gpa.alloc(u8, count * my_sv_stride);
        defer gpa.free(my_sv_host);
        const peer_su_host = try gpa.alloc(u8, count * peer_su_stride);
        defer gpa.free(peer_su_host);
        const peer_sv_host = try gpa.alloc(u8, count * peer_sv_stride);
        defer gpa.free(peer_sv_host);

        // Final allocation for my_layer + reusable single-projection staging buffer for peer_tx.
        const my_words = try alloc.alloc(alloc.ctx, total_my);
        const peer_words_tx = try PeerScratch.ensure(&scratch.words, ring.d, ring.stream, total_peer);
        const peer_su_tx = try PeerScratch.ensure(&scratch.su, ring.d, ring.stream, peer_su_host.len);
        const peer_sv_tx = try PeerScratch.ensure(&scratch.sv, ring.d, ring.stream, peer_sv_host.len);

        var e0: usize = 0;
        while (e0 < count) {
            var e1 = e0;
            var batch_my: usize = 0;
            var batch_peer: usize = 0;
            while (e1 < count and (batch_my + len_my[e1] + batch_peer + len_peer[e1]) <= UploadRing.slot_bytes) : (e1 += 1) {
                rel_my[e1] = batch_my;
                rel_peer[e1] = batch_peer;
                batch_my += len_my[e1];
                batch_peer += len_peer[e1];
            }
            if (e1 == e0) {
                const tmp_a = try gpa.alloc(u8, len_my[e0]);
                defer gpa.free(tmp_a);
                const tmp_b = try gpa.alloc(u8, len_peer[e0]);
                defer gpa.free(tmp_b);
                try cutDualInto(
                    groups[e0],
                    n,
                    k,
                    down,
                    my_span,
                    peer_span,
                    tmp_a,
                    my_su_host[e0 * my_su_stride ..][0..my_su_stride],
                    my_sv_host[e0 * my_sv_stride ..][0..my_sv_stride],
                    tmp_b,
                    peer_su_host[e0 * peer_su_stride ..][0..peer_su_stride],
                    peer_sv_host[e0 * peer_sv_stride ..][0..peer_sv_stride],
                );
                try ring.upload(my_words + at_my[e0], tmp_a);
                try ring.upload(peer_words_tx + at_peer[e0], tmp_b);
                e0 += 1;
                continue;
            }
            const tok = try ring.acquire();
            cutBatchParallel(
                groups[e0..e1],
                n,
                k,
                down,
                my_span,
                rel_my[e0..e1],
                len_my[e0..e1],
                tok.mem[0..batch_my],
                my_su_host[e0 * my_su_stride .. e1 * my_su_stride],
                my_sv_host[e0 * my_sv_stride .. e1 * my_sv_stride],
                my_su_stride,
                my_sv_stride,
                peer_span,
                rel_peer[e0..e1],
                len_peer[e0..e1],
                tok.mem[batch_my..][0..batch_peer],
                peer_su_host[e0 * peer_su_stride .. e1 * peer_su_stride],
                peer_sv_host[e0 * peer_sv_stride .. e1 * peer_sv_stride],
                peer_su_stride,
                peer_sv_stride,
            );
            try ring.submitDual(tok.slot, my_words + at_my[e0], batch_my, peer_words_tx + at_peer[e0], batch_peer);
            e0 = e1;
        }

        if (!down) try checkSharedSuh(my_su_host, count, k * 2, m, &my_first_suh, gpa, &my_shared_in);

        // Finalize local metadata uploads for my_layer.
        for (table, at_my) |*t, off| t.* = my_words + off;
        my_ptrs[m] = try alloc.alloc(alloc.ctx, std.mem.sliceAsBytes(table).len);
        try ring.upload(my_ptrs[m], std.mem.sliceAsBytes(table));
        my_k2[m] = try alloc.alloc(alloc.ctx, std.mem.sliceAsBytes(widths).len);
        try ring.upload(my_k2[m], std.mem.sliceAsBytes(widths));
        my_suh[m] = try alloc.alloc(alloc.ctx, my_su_host.len);
        try ring.upload(my_suh[m], my_su_host);
        my_svh[m] = try alloc.alloc(alloc.ctx, my_sv_host.len);
        try ring.upload(my_svh[m], my_sv_host);

        // Upload peer's small metadata arrays + 64-byte header on stream.
        try ring.upload(peer_su_tx, peer_su_host);
        try ring.upload(peer_sv_tx, peer_sv_host);
        try ring.upload(k2_tx_ptr, std.mem.sliceAsBytes(widths));
        try ring.upload(at_tx_ptr, std.mem.sliceAsBytes(at_peer));

        const tx_hdr: Exl3ProjHdr = .{
            .magic = exl3_hdr_magic,
            .layer = my_layer,
            .proj = @intCast(m),
            .count = @intCast(count),
            .words_bytes = total_peer,
            .su_bytes = peer_su_host.len,
            .sv_bytes = peer_sv_host.len,
            .uniform_k2 = my_uniform[m],
            .bits_lo = proj_bits.lo,
            .bits_hi = proj_bits.hi,
            .codebook = @intFromEnum(my_book.?),
            .shared_in = @intFromBool(my_shared_in),
        };
        try ring.upload(hdr_tx_ptr, std.mem.asBytes(&tx_hdr));

        // Step 2: 64-byte header exchange (prevents variable-size EXL3 deadlock).
        const HdrCtx = struct { nccl: LoadNccl, tx: u64, rx: u64, peer: c_int, stream: cuda.Stream };
        try nccl.lib.group(HdrCtx{ .nccl = nccl, .tx = hdr_tx_ptr, .rx = hdr_rx_ptr, .peer = peer_rank, .stream = ring.stream }, struct {
            fn post(x: HdrCtx) anyerror!void {
                try x.nccl.lib.check(x.nccl.lib.api.ncclSend(x.tx, @sizeOf(Exl3ProjHdr), .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclSend(hdr)");
                try x.nccl.lib.check(x.nccl.lib.api.ncclRecv(x.rx, @sizeOf(Exl3ProjHdr), .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclRecv(hdr)");
            }
        }.post);
        try ring.stream.synchronize();

        var rx_hdr: Exl3ProjHdr = undefined;
        try scratch.hdr_rx.?.download(0, std.mem.asBytes(&rx_hdr));
        if (rx_hdr.magic != exl3_hdr_magic or rx_hdr.layer != peer_layer or rx_hdr.proj != m or rx_hdr.count != count or rx_hdr.words_bytes == 0 or
            rx_hdr.su_bytes != count * my_su_stride or rx_hdr.sv_bytes != count * my_sv_stride or rx_hdr.codebook > 1)
        {
            std.log.err("inkling2: split-load header mismatch on peer layer {d} proj {d}: magic=0x{x} layer={d} proj={d} count={d} words={d} su={d} sv={d}", .{
                peer_layer, m, rx_hdr.magic, rx_hdr.layer, rx_hdr.proj, rx_hdr.count, rx_hdr.words_bytes, rx_hdr.su_bytes, rx_hdr.sv_bytes,
            });
            return error.UnexpectedInkling2Tensor;
        }
        const rx_book: Codebook = @enumFromInt(rx_hdr.codebook);
        if (peer_book) |b| if (b != rx_book) return error.UnsupportedExl3;
        peer_book = rx_book;
        peer_uniform[m] = rx_hdr.uniform_k2;
        peer_bits = .{ .lo = @min(peer_bits.lo, rx_hdr.bits_lo), .hi = @max(peer_bits.hi, rx_hdr.bits_hi) };
        if (m == 1) peer_shared_in = rx_hdr.shared_in != 0;

        // Step 3: Allocate exact FINAL DeviceBuffers for peer_layer projection m.
        const rx_words = try alloc.alloc(alloc.ctx, @intCast(rx_hdr.words_bytes));
        peer_suh[m] = try alloc.alloc(alloc.ctx, @intCast(rx_hdr.su_bytes));
        peer_svh[m] = try alloc.alloc(alloc.ctx, @intCast(rx_hdr.sv_bytes));
        peer_k2[m] = try alloc.alloc(alloc.ctx, count * @sizeOf(i32));
        peer_ptrs[m] = try alloc.alloc(alloc.ctx, count * @sizeOf(u64));

        // Step 4: Direct bulk NCCL exchange directly into final allocations.
        const BulkCtx = struct {
            nccl: LoadNccl,
            peer: c_int,
            stream: cuda.Stream,
            tx_words: u64,
            tx_words_len: usize,
            rx_words: u64,
            rx_words_len: usize,
            tx_su: u64,
            tx_su_len: usize,
            rx_su: u64,
            rx_su_len: usize,
            tx_sv: u64,
            tx_sv_len: usize,
            rx_sv: u64,
            rx_sv_len: usize,
            tx_k2: u64,
            rx_k2: u64,
            k2_len: usize,
            tx_at: u64,
            rx_at: u64,
            at_len: usize,
        };
        try nccl.lib.group(BulkCtx{
            .nccl = nccl,
            .peer = peer_rank,
            .stream = ring.stream,
            .tx_words = peer_words_tx,
            .tx_words_len = total_peer,
            .rx_words = rx_words,
            .rx_words_len = @intCast(rx_hdr.words_bytes),
            .tx_su = peer_su_tx,
            .tx_su_len = peer_su_host.len,
            .rx_su = peer_suh[m],
            .rx_su_len = @intCast(rx_hdr.su_bytes),
            .tx_sv = peer_sv_tx,
            .tx_sv_len = peer_sv_host.len,
            .rx_sv = peer_svh[m],
            .rx_sv_len = @intCast(rx_hdr.sv_bytes),
            .tx_k2 = k2_tx_ptr,
            .rx_k2 = peer_k2[m],
            .k2_len = count * @sizeOf(i32),
            .tx_at = at_tx_ptr,
            .rx_at = at_rx_ptr,
            .at_len = count * @sizeOf(u64),
        }, struct {
            fn post(x: BulkCtx) anyerror!void {
                const a = x.nccl.lib.api;
                try x.nccl.lib.check(a.ncclSend(x.tx_words, x.tx_words_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclSend(words)");
                try x.nccl.lib.check(a.ncclRecv(x.rx_words, x.rx_words_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclRecv(words)");
                try x.nccl.lib.check(a.ncclSend(x.tx_su, x.tx_su_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclSend(su)");
                try x.nccl.lib.check(a.ncclRecv(x.rx_su, x.rx_su_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclRecv(su)");
                try x.nccl.lib.check(a.ncclSend(x.tx_sv, x.tx_sv_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclSend(sv)");
                try x.nccl.lib.check(a.ncclRecv(x.rx_sv, x.rx_sv_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclRecv(sv)");
                try x.nccl.lib.check(a.ncclSend(x.tx_k2, x.k2_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclSend(k2)");
                try x.nccl.lib.check(a.ncclRecv(x.rx_k2, x.k2_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclRecv(k2)");
                try x.nccl.lib.check(a.ncclSend(x.tx_at, x.at_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclSend(at)");
                try x.nccl.lib.check(a.ncclRecv(x.rx_at, x.at_len, .u8, x.peer, x.nccl.comm, x.stream.handle), "ncclRecv(at)");
            }
        }.post);
        try ring.stream.synchronize();

        // Step 5: Rebuild local pointer table for peer_layer projection m.
        try scratch.at_rx.?.download(0, std.mem.sliceAsBytes(rx_at_host));
        for (table, rx_at_host) |*t, off| {
            if (off > rx_hdr.words_bytes) return error.UnexpectedInkling2Tensor;
            t.* = rx_words + off;
        }
        try ring.upload(peer_ptrs[m], std.mem.sliceAsBytes(table));
    }

    return .{
        .mine = .{ .bits = my_bits, .layer = .{
            .gate = my_ptrs[0],
            .up = my_ptrs[1],
            .down = my_ptrs[2],
            .gate_k2 = my_k2[0],
            .up_k2 = my_k2[1],
            .down_k2 = my_k2[2],
            .suh_g = my_suh[0],
            .suh_u = my_suh[1],
            .svh_g = my_svh[0],
            .svh_u = my_svh[1],
            .suh_d = my_suh[2],
            .svh_d = my_svh[2],
            .experts = count,
            .dims = d,
            .width = my_span.len(),
            .codebook = my_book orelse return error.UnexpectedInkling2Tensor,
            .uniform_k2_gu = if (my_uniform[0] == my_uniform[1]) my_uniform[0] else 0,
            .uniform_k2_d = my_uniform[2],
            .shared_gu_in = my_shared_in,
        } },
        .peer = .{ .bits = peer_bits, .layer = .{
            .gate = peer_ptrs[0],
            .up = peer_ptrs[1],
            .down = peer_ptrs[2],
            .gate_k2 = peer_k2[0],
            .up_k2 = peer_k2[1],
            .down_k2 = peer_k2[2],
            .suh_g = peer_suh[0],
            .suh_u = peer_suh[1],
            .svh_g = peer_svh[0],
            .svh_u = peer_svh[1],
            .suh_d = peer_suh[2],
            .svh_d = peer_svh[2],
            .experts = count,
            .dims = d,
            .width = my_span.len(),
            .codebook = peer_book orelse return error.UnexpectedInkling2Tensor,
            .uniform_k2_gu = if (peer_uniform[0] == peer_uniform[1]) peer_uniform[0] else 0,
            .uniform_k2_d = peer_uniform[2],
            .shared_gu_in = peer_shared_in,
        } },
    };
}

test "exl3: admit takes exllamav3 1.x on mul1, mcg experts, and refuses other codebooks, versions and formats" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(Codebook.mul1, try admit(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"1.6.6\",\"codebook\":\"mul1\"}}"));
    // 0xSero/Inkling-2-Small-EXL3-4bpw: routed experts on mcg, no version, the dense tensors the source's BF16
    try std.testing.expectEqual(Codebook.mcg, try admit(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4.0,\"head_bits\":16,\"codebook\":\"mcg\",\"out_scales\":\"always\"}}"));
    try std.testing.expectError(error.UnsupportedExl3, admit(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"1.6.6\",\"codebook\":\"3inst\"}}"));
    try std.testing.expectError(error.UnsupportedExl3, admit(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"0.9\",\"codebook\":\"mul1\"}}"));
    try std.testing.expectError(error.NotExl3, admit(a, "{\"text_config\":{}}"));
}

test "exl3: a cut takes a rank's tile columns of every k row, or its whole tile rows, with the matching scales" {
    const a = std.testing.allocator;
    var words: [16 * 16 * 32]u8 = undefined;
    for (0..16) |kt| for (0..16) |nt| @memset(words[(kt * 16 + nt) * 32 ..][0..32], @intCast(kt * 16 + nt));
    var scales: [512]u8 = undefined;
    for (&scales, 0..) |*s, j| s.* = @intCast(j / 2 % 256);
    const t: Tensor = .{ .dtype = .i16, .rank = 3, .shape = .{ 16, 16, 16, 1, 1 }, .bytes = &words };
    const v: Tensor = .{ .dtype = .f16, .rank = 1, .shape = .{ 256, 1, 1, 1, 1 }, .bytes = &scales };
    const g: Group = .{ .trellis = t, .suh = v, .svh = v, .halves = 2 };
    var tr: std.ArrayList(u8) = .empty;
    defer tr.deinit(a);
    var su: std.ArrayList(u8) = .empty;
    defer su.deinit(a);
    var sv: std.ArrayList(u8) = .empty;
    defer sv.deinit(a);
    try std.testing.expectEqual([2]usize{ 256, 128 }, try cut(a, g, 256, 256, .{ .cols = .{ .lo = 128, .hi = 256 } }, &tr, &su, &sv));
    try std.testing.expectEqual(@as(u8, 8), tr.items[0]);
    try std.testing.expectEqual(@as(u8, 16 + 8), tr.items[8 * 32]);
    try std.testing.expectEqualSlices(u8, scales[256..], sv.items);
    tr.clearRetainingCapacity();
    su.clearRetainingCapacity();
    sv.clearRetainingCapacity();
    try std.testing.expectEqual([2]usize{ 128, 256 }, try cut(a, g, 256, 256, .{ .rows = .{ .lo = 128, .hi = 256 } }, &tr, &su, &sv));
    try std.testing.expectEqual(@as(u8, 8 * 16), tr.items[0]);
    try std.testing.expectEqualSlices(u8, scales[256..], su.items);
    try std.testing.expectError(error.BadSplit, cut(a, g, 256, 256, .{ .cols = .{ .lo = 64, .hi = 192 } }, &tr, &su, &sv));
}

test "exl3: parallel dual-cut matches independent stock cut byte-for-byte for cols and rows" {
    const a = std.testing.allocator;
    const n_ex = 12;
    const d: usize = 256;
    const inter: usize = 256;
    const span0: shard.Span = .{ .lo = 0, .hi = 128 };
    const span1: shard.Span = .{ .lo = 128, .hi = 256 };

    var word_bufs: [n_ex][]u8 = undefined;
    var su_bufs: [n_ex][512]u8 = undefined;
    var sv_bufs: [n_ex][512]u8 = undefined;
    var groups: [n_ex]Group = undefined;
    defer for (word_bufs) |b| a.free(b);

    for (0..n_ex) |e| {
        const halves: u32 = if (e % 3 == 0) 4 else if (e % 3 == 1) 6 else 8;
        const tb: usize = halves * 16;
        word_bufs[e] = try a.alloc(u8, 16 * 16 * tb);
        for (word_bufs[e], 0..) |*byte, idx| byte.* = @truncate(idx *% 31 +% e *% 17 +% 3);
        for (&su_bufs[e], 0..) |*byte, idx| byte.* = @truncate(idx *% 7 +% e *% 5 +% 1);
        for (&sv_bufs[e], 0..) |*byte, idx| byte.* = @truncate(idx *% 11 +% e *% 13 +% 2);
        groups[e] = .{
            .trellis = .{ .dtype = .i16, .rank = 3, .shape = .{ 16, 16, halves * 8, 1, 1 }, .bytes = word_bufs[e] },
            .suh = .{ .dtype = .f16, .rank = 1, .shape = .{ 256, 1, 1, 1, 1 }, .bytes = &su_bufs[e] },
            .svh = .{ .dtype = .f16, .rank = 1, .shape = .{ 256, 1, 1, 1, 1 }, .bytes = &sv_bufs[e] },
            .halves = halves,
            .codebook = .mcg,
        };
    }

    for ([_]bool{ false, true }) |down| {
        const n = if (down) d else inter;
        const k = if (down) inter else d;
        const c0: Cut = if (down) .{ .rows = span0 } else .{ .cols = span0 };
        const c1: Cut = if (down) .{ .rows = span1 } else .{ .cols = span1 };

        var ref_tr0: std.ArrayList(u8) = .empty;
        defer ref_tr0.deinit(a);
        var ref_su0: std.ArrayList(u8) = .empty;
        defer ref_su0.deinit(a);
        var ref_sv0: std.ArrayList(u8) = .empty;
        defer ref_sv0.deinit(a);
        var ref_tr1: std.ArrayList(u8) = .empty;
        defer ref_tr1.deinit(a);
        var ref_su1: std.ArrayList(u8) = .empty;
        defer ref_su1.deinit(a);
        var ref_sv1: std.ArrayList(u8) = .empty;
        defer ref_sv1.deinit(a);

        var off0: [n_ex]usize = undefined;
        var len0: [n_ex]usize = undefined;
        var off1: [n_ex]usize = undefined;
        var len1: [n_ex]usize = undefined;
        var tot0: usize = 0;
        var tot1: usize = 0;
        for (0..n_ex) |e| {
            _ = try cut(a, groups[e], n, k, c0, &ref_tr0, &ref_su0, &ref_sv0);
            _ = try cut(a, groups[e], n, k, c1, &ref_tr1, &ref_su1, &ref_sv1);
            const s0 = try cutBytes(groups[e], n, k, c0);
            const s1 = try cutBytes(groups[e], n, k, c1);
            off0[e] = tot0;
            len0[e] = s0[0];
            tot0 += s0[0];
            off1[e] = tot1;
            len1[e] = s1[0];
            tot1 += s1[0];
        }

        const su_s: usize = (if (down) span0.len() else k) * 2;
        const sv_s: usize = (if (down) n else span0.len()) * 2;
        const got_tr0 = try a.alloc(u8, tot0);
        defer a.free(got_tr0);
        const got_su0 = try a.alloc(u8, n_ex * su_s);
        defer a.free(got_su0);
        const got_sv0 = try a.alloc(u8, n_ex * sv_s);
        defer a.free(got_sv0);
        const got_tr1 = try a.alloc(u8, tot1);
        defer a.free(got_tr1);
        const got_su1 = try a.alloc(u8, n_ex * su_s);
        defer a.free(got_su1);
        const got_sv1 = try a.alloc(u8, n_ex * sv_s);
        defer a.free(got_sv1);

        cutBatchParallel(
            &groups,
            n,
            k,
            down,
            span0,
            &off0,
            &len0,
            got_tr0,
            got_su0,
            got_sv0,
            su_s,
            sv_s,
            span1,
            &off1,
            &len1,
            got_tr1,
            got_su1,
            got_sv1,
            su_s,
            sv_s,
        );
        try std.testing.expectEqualSlices(u8, ref_tr0.items, got_tr0);
        try std.testing.expectEqualSlices(u8, ref_su0.items, got_su0);
        try std.testing.expectEqualSlices(u8, ref_sv0.items, got_sv0);
        try std.testing.expectEqualSlices(u8, ref_tr1.items, got_tr1);
        try std.testing.expectEqualSlices(u8, ref_su1.items, got_su1);
        try std.testing.expectEqualSlices(u8, ref_sv1.items, got_sv1);
    }
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(Exl3ProjHdr));
}
