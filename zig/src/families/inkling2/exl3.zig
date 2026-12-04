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

/// A layer's routed experts on the device, half-bit bounds, and the actual per-expert span hash loaded by this rank.
pub const Experts = struct { layer: cuda.exl3_experts.Layer, bits: experts_run.Bits, spans_hash: u64 };

/// TF_INKLING2_EXL3_PARITY_BAL (default 1): intra-layer e%2 parity balancing on TP4 mcg EXL3 checkpoints with
/// uneven 128-block split (e.g. 2304 / 128 = 18 = 5+5+4+4). Leaves shard.zig Share.inter untouched.
pub fn parityBalFromEnv() !bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_EXL3_PARITY_BAL", true);
}

/// Per-expert TP4 parity span specification (leaves shard.Share.inter untouched for DSpark and NVFP4).
pub const ParitySpec = struct {
    mode: i32 = 0, // 0: legacy uniform span; 1: odd experts (width_max - 128) [Ranks 0/1]; 2: even experts (width_max - 128) [Ranks 2/3]
    width_max: usize,
    base_blk: usize = 0,
    rank: usize = 0,
    fallback: shard.Span,

    pub fn init(inter: usize, share: shard.Share, codebook: Codebook, enabled: bool) ParitySpec {
        if (!enabled or codebook != .mcg or share.world != 4 or inter % 128 != 0) {
            return .{ .mode = 0, .width_max = share.inter.len(), .fallback = share.inter };
        }
        const units = inter / 128;
        if (units < 4 or units % 4 != 2) {
            return .{ .mode = 0, .width_max = share.inter.len(), .fallback = share.inter };
        }
        const base = units / 4;
        return .{
            .mode = if (share.rank < 2) 1 else 2,
            .width_max = (base + 1) * 128,
            .base_blk = base,
            .rank = share.rank,
            .fallback = share.inter,
        };
    }

    pub fn spanFor(spec: ParitySpec, e: usize) shard.Span {
        if (spec.mode == 0) return spec.fallback;
        const r = spec.rank;
        const b = spec.base_blk;
        if ((e & 1) == 0) {
            // Even experts: [b+1, b+1, b, b] blocks of 128 across Ranks 0..3 (e.g. [640, 640, 512, 512]).
            const lo_blk = r * b + @min(r, 2);
            const n_blk = b + @intFromBool(r < 2);
            return .{ .lo = lo_blk * 128, .hi = (lo_blk + n_blk) * 128 };
        } else {
            // Odd experts: [b, b, b+1, b+1] blocks of 128 across Ranks 0..3 (e.g. [512, 512, 640, 640]).
            const lo_blk = r * b + (if (r > 2) r - 2 else 0);
            const n_blk = b + @intFromBool(r >= 2);
            return .{ .lo = lo_blk * 128, .hi = (lo_blk + n_blk) * 128 };
        }
    }
};

pub const spans_hash_init: u64 = 0xcbf29ce484222325;

pub fn hashExpertSpan(h: u64, layer_idx: u32, e: usize, sp: shard.Span) u64 {
    var x = h;
    for ([4]u64{ layer_idx, e, sp.lo, sp.hi }) |v| {
        x ^= v;
        x *%= 0x100000001b3;
    }
    return x;
}

/// Cross-rank init all-gather digest of loaded EXL3 expert spans (fail closed on any mismatch).
pub const LayoutDigest = extern struct {
    parity_mode: i32,
    width_max: u32,
    layers: u32,
    experts: u32,
    spans_hash: u64,
    reserved: u64 = 0,
};

pub fn expectedSpansHash(inter: usize, rank: usize, world: usize, layers: usize, experts_count: usize, parity_on: bool) !u64 {
    const fallback = try shard.Span.part(inter, 128, rank, world);
    const share: shard.Share = .{
        .rank = rank,
        .world = world,
        .kv = .{ .lo = 0, .hi = 1 },
        .heads = .{ .lo = 0, .hi = 1 },
        .inter = fallback,
        .vocab = .{ .lo = 0, .hi = 128 },
    };
    const spec = ParitySpec.init(inter, share, .mcg, parity_on);
    if (parity_on and spec.mode == 0) return error.Exl3ParityMismatch;
    var h = spans_hash_init;
    for (0..layers) |li| {
        for (0..experts_count) |e| {
            h = hashExpertSpan(h, @intCast(li), e, spec.spanFor(e));
        }
    }
    return h;
}

/// Verify all TP ranks loaded a matching, disjoint, full-coverage EXL3 expert partition across every layer.
pub fn verifyAllRanks(digests: []const LayoutDigest, inter: usize, layers: usize, experts_count: usize) !void {
    if (digests.len < 2) return;
    const world = digests.len;
    const parity_on = digests[0].parity_mode != 0;
    if (parity_on and (world != 4 or inter % 128 != 0 or (inter / 128) % 4 != 2)) return error.Exl3ParityMismatch;
    for (digests, 0..) |dg, r| {
        if (dg.layers != layers or dg.experts != experts_count) return error.Exl3ParityMismatch;
        const want_mode: i32 = if (!parity_on) 0 else if (r < 2) 1 else 2;
        if (dg.parity_mode != want_mode) return error.Exl3ParityMismatch;
        const want_w: usize = if (parity_on) ((inter / 128) / 4 + 1) * 128 else (try shard.Span.part(inter, 128, r, world)).len();
        if (dg.width_max != want_w) return error.Exl3ParityMismatch;
        const want_hash = try expectedSpansHash(inter, r, world, layers, experts_count, parity_on);
        if (dg.spans_hash != want_hash) return error.Exl3ParityMismatch;
    }
}

/// Layer `i`'s routed experts as one grouped EXL3 layer: gate and up by the rank's columns, down by its rows. Every
/// expert tensor of the layer must be on the same codebook (mul1 or mcg), the one the grouped kernel launches.
pub fn experts(gpa: std.mem.Allocator, ck: *core.Checkpoint, sink: Sink, prefix: []const u8, i: u32, count: usize, d: usize, inter: usize, share: shard.Share, parity_bal: bool, spans_hash_in: u64) !Experts {
    const mods = [3][]const u8{ "gate_proj", "up_proj", "down_proj" };
    var ptrs: [3]u64 = undefined;
    var k2: [3]u64 = undefined;
    var suh: [3]u64 = undefined;
    var svh: [3]u64 = undefined;
    var base_buf: [160]u8 = undefined;
    var bits: experts_run.Bits = .{ .lo = 16, .hi = 0 };
    var book: ?Codebook = null;
    var spec: ?ParitySpec = null;
    var spans_hash = spans_hash_in;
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
        var sv: std.ArrayList(u8) = .empty;
        defer sv.deinit(gpa);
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
            if (spec == null) spec = ParitySpec.init(inter, share, g.codebook, parity_bal);
            const sp_spec = spec.?;
            const width_max = sp_spec.width_max;
            if (e == 0) {
                try su.ensureTotalCapacity(gpa, count * (if (down) width_max else k) * 2);
                try sv.ensureTotalCapacity(gpa, count * (if (down) n else width_max) * 2);
                var total_w_tiles: usize = 0;
                for (0..count) |ee| total_w_tiles += sp_spec.spanFor(ee).len() / 16;
                try tr.ensureTotalCapacity(gpa, (d / 16) * total_w_tiles * g.tile());
            }
            const span_e = sp_spec.spanFor(e);
            if (m == 0) spans_hash = hashExpertSpan(spans_hash, i, e, span_e);
            at[e] = tr.items.len;
            widths[e] = @intCast(g.halves);
            if (e == 0) uniform[m] = g.halves else if (uniform[m] != g.halves) uniform[m] = 0;
            bits = .{ .lo = @min(bits.lo, g.halves), .hi = @max(bits.hi, g.halves) };
            _ = try cut(gpa, g, n, k, if (down) .{ .rows = span_e } else .{ .cols = span_e }, &tr, &su, &sv);
            // Gate 3 Guardrail #2: zero-pad 512-wide svh_g/svh_u/suh_d to width_max=640 so e * width_max never OOBs.
            if (span_e.len() < width_max) {
                const pad_bytes = (width_max - span_e.len()) * 2;
                const dst = if (down) &su else &sv;
                try dst.appendNTimes(gpa, 0, pad_bytes);
            }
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
    const final_spec = spec orelse return error.UnexpectedInkling2Tensor;
    return .{ .bits = bits, .spans_hash = spans_hash, .layer = .{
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
        .width = final_spec.width_max,
        .codebook = book orelse return error.UnexpectedInkling2Tensor,
        // the tiled prompt kernels take one width for gate and up and one for down (experts.promptable)
        .uniform_k2_gu = if (uniform[0] == uniform[1]) uniform[0] else 0,
        .uniform_k2_d = uniform[2],
        .shared_gu_in = shared_in,
        .parity_mode = final_spec.mode,
    } };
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

test "exl3: TP4 column-sharded gate/up cuts preserve byte-identical suh_g across all 4 ranks" {
    const a = std.testing.allocator;
    const k: usize = 256;
    const n: usize = 2304;
    const words = try a.alloc(u8, (k / 16) * (n / 16) * 32);
    defer a.free(words);
    @memset(words, 0x3c);
    var suh_src: [k * 2]u8 = undefined;
    for (&suh_src, 0..) |*b, idx| b.* = @truncate((idx * 37 +% 11) & 0xff);
    const svh_src = try a.alloc(u8, n * 2);
    defer a.free(svh_src);
    @memset(svh_src, 0x55);
    const g: Group = .{
        .trellis = .{ .dtype = .i16, .rank = 3, .shape = .{ k / 16, n / 16, 16, 1, 1 }, .bytes = words },
        .suh = .{ .dtype = .f16, .rank = 1, .shape = .{ k, 1, 1, 1, 1 }, .bytes = &suh_src },
        .svh = .{ .dtype = .f16, .rank = 1, .shape = .{ n, 1, 1, 1, 1 }, .bytes = svh_src },
        .halves = 2,
    };
    const spans = [4]shard.Span{
        .{ .lo = 0, .hi = 640 },
        .{ .lo = 640, .hi = 1280 },
        .{ .lo = 1280, .hi = 1792 },
        .{ .lo = 1792, .hi = 2304 },
    };
    var rank_suh: [4][k * 2]u8 = undefined;
    for (spans, 0..) |sp, r| {
        var tr: std.ArrayList(u8) = .empty;
        defer tr.deinit(a);
        var su: std.ArrayList(u8) = .empty;
        defer su.deinit(a);
        var sv: std.ArrayList(u8) = .empty;
        defer sv.deinit(a);
        const kn = try cut(a, g, n, k, .{ .cols = sp }, &tr, &su, &sv);
        try std.testing.expectEqual([2]usize{ k, sp.len() }, kn);
        try std.testing.expectEqual(k * 2, su.items.len);
        @memcpy(&rank_suh[r], su.items);
        try std.testing.expectEqualSlices(u8, &suh_src, &rank_suh[r]);
    }
    for (1..4) |r| try std.testing.expectEqualSlices(u8, &rank_suh[0], &rank_suh[r]);
}

test "exl3: TP4 e%2 parity balancing partitions [0, 2304) cleanly, keeps TP2/mul1/off legacy, and rejects cross-rank mismatch" {
    const inter: usize = 2304;
    var specs: [4]ParitySpec = undefined;
    var digests: [4]LayoutDigest = undefined;
    for (0..4) |r| {
        const sh: shard.Share = .{
            .rank = r,
            .world = 4,
            .kv = .{ .lo = r * 2, .hi = (r + 1) * 2 },
            .heads = .{ .lo = r * 12, .hi = (r + 1) * 12 },
            .inter = try shard.Span.part(inter, 128, r, 4),
            .vocab = .{ .lo = 0, .hi = 128 },
        };
        // mul1 and disabled stay legacy (mode=0)
        try std.testing.expectEqual(@as(i32, 0), ParitySpec.init(inter, sh, .mul1, true).mode);
        try std.testing.expectEqual(@as(i32, 0), ParitySpec.init(inter, sh, .mcg, false).mode);
        specs[r] = ParitySpec.init(inter, sh, .mcg, true);
        try std.testing.expectEqual(@as(i32, if (r < 2) 1 else 2), specs[r].mode);
        try std.testing.expectEqual(@as(usize, 640), specs[r].width_max);
        digests[r] = .{
            .parity_mode = specs[r].mode,
            .width_max = @intCast(specs[r].width_max),
            .layers = 48,
            .experts = 384,
            .spans_hash = try expectedSpansHash(inter, r, 4, 48, 384, true),
        };
    }
    // Verify disjoint contiguous partition for even and odd experts
    for ([_]usize{ 0, 1, 2, 3, 382, 383 }) |e| {
        var cursor: usize = 0;
        for (0..4) |r| {
            const sp = specs[r].spanFor(e);
            try std.testing.expectEqual(cursor, sp.lo);
            const want_len: usize = if ((e & 1) == 0) (if (r < 2) 640 else 512) else (if (r < 2) 512 else 640);
            try std.testing.expectEqual(want_len, sp.len());
            cursor = sp.hi;
        }
        try std.testing.expectEqual(inter, cursor);
    }
    // Every rank owns exactly 192*640 + 192*512 = 384*576 cols per layer
    for (0..4) |r| {
        var total: usize = 0;
        for (0..384) |e| total += specs[r].spanFor(e).len();
        try std.testing.expectEqual(@as(usize, 384 * 576), total);
    }
    try verifyAllRanks(&digests, inter, 48, 384);
    // Flip rank 2 to legacy -> fail closed
    var bad = digests;
    bad[2].parity_mode = 0;
    try std.testing.expectError(error.Exl3ParityMismatch, verifyAllRanks(&bad, inter, 48, 384));
    // Corrupt spans_hash on rank 3 -> fail closed
    var bad2 = digests;
    bad2[3].spans_hash ^= 1;
    try std.testing.expectError(error.Exl3ParityMismatch, verifyAllRanks(&bad2, inter, 48, 384));
    // Legacy TP4 (all mode=0) -> PASS
    var leg: [4]LayoutDigest = undefined;
    for (0..4) |r| {
        const sp = try shard.Span.part(inter, 128, r, 4);
        leg[r] = .{
            .parity_mode = 0,
            .width_max = @intCast(sp.len()),
            .layers = 48,
            .experts = 384,
            .spans_hash = try expectedSpansHash(inter, r, 4, 48, 384, false),
        };
    }
    try verifyAllRanks(&leg, inter, 48, 384);
    // TP2 stays legacy (mode=0)
    const tp2: shard.Share = .{ .rank = 0, .world = 2, .kv = .{ .lo = 0, .hi = 4 }, .heads = .{ .lo = 0, .hi = 24 }, .inter = try shard.Span.part(inter, 128, 0, 2), .vocab = .{ .lo = 0, .hi = 128 } };
    try std.testing.expectEqual(@as(i32, 0), ParitySpec.init(inter, tp2, .mcg, true).mode);
}
