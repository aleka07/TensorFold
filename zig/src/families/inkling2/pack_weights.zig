//! One TP rank's Inkling 2 weights from an EXL3 pack, a ModelOpt NVFP4/MXFP8 checkpoint, or BF16 dense weights with
//! EXL3 mcg routed experts (0xSero/Inkling-2-Small-EXL3-4bpw).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("shape.zig");
const shard = @import("shard.zig");
const exl3 = @import("exl3.zig");
const experts = @import("experts.zig");
const modelopt = @import("modelopt.zig");
const ops = @import("ops.zig");

const Tensor = core.checkpoint.Tensor;

pub const Bf16Linear = struct {
    ptr: u64, // row-major bf16 [n, k]
    n: u32,
    k: u32,
};

pub const Linear = union(enum) {
    exl3: cuda.exl3.Weight,
    bf16: Bf16Linear,
    q8: ops.Q8Linear, // TF_INKLING2_DENSE_FP8 / TF_INKLING2_HEAD_FP8: 8-bit codes, the bf16 copy freed at load
};

/// Load-time 8-bit weights (lossy, opt-in; BF16 dense checkpoints only): `dense` takes every layer's q, k, v, r,
/// gate and o, `head` the rank's unembedding rows, as int8 codes with an fp32 scale a 128-column group (a row-scaled
/// e4m3 copy measured ~2.6% rms error on these weights, int8 groups ~0.7%). Each is quantized on the device right
/// after it loads and its bf16 buffer freed, so the load never holds both copies of more than one layer.
pub const Fp8Load = struct {
    k: ?*const ops.Kernels = null,
    dense: bool = false,
    dense_q4: bool = false,
    head: bool = false,
};

pub const LayerExperts = union(enum) {
    exl3: struct {
        layer: cuda.exl3_experts.Layer,
        bits: experts.Bits,
    },
    modelopt: modelopt.Layer,
};

/// The text decoder's tensors sit under this prefix; the vision tower and the drafter ship beside the pack.
pub const prefix = "model.llm.";

/// q, r, gate by the rank's query heads, k, v by its key heads, o by its rows; the raw tensors cut the same way.
pub const Attention = struct {
    q: Linear,
    k: Linear,
    v: Linear,
    r: Linear,
    gate: Linear,
    o: Linear,
    sink: u64, // bf16 [heads][hidden]
    q_scale: u64, // bf16 [heads][128]
    rel_scale: u64, // bf16 [heads][16]
    rel_proj: u64, // bf16 [16][1024], whole
    k_conv: u64, // sliding: bf16 [kv * 128][4]; global: static taps bf16 [4][kv * 128]
    v_conv: u64,
    k_proj: u64 = 0, // global: the dynamic taps' projection, bf16 [kv * 4][hidden]
    v_proj: u64 = 0,
    fp8: ?Attn8 = null, // TF_INKLING2_ATTN_FP8: decode rows' e4m3 copies of the wide projections
};

/// A layer's 8-bit projections in the order a prompt call expands them into its bf16 slots (forward.Q8Prompt).
pub const q8_order = .{ "q", "k", "v", "r", "gate", "o" };

/// The wide bf16 projections (86% of a layer's attention bytes) as e4m3 rows; k, v and r stay bf16 (narrow, and
/// they run beside q on the side stream, where e4m3 rows were no faster on GB10).
pub const Attn8 = struct { q: ops.Fp8Linear, gate: ops.Fp8Linear, o: ops.Fp8Linear };

pub const Layer = struct {
    kind: cfg.Kind,
    norms: [3]u64, // attn_norm (sliding) or q/k/v input norms (global), bf16 [hidden]
    attn_query: u64, // fp32 [nq][hidden]; 0 on layer 0 (no mix)
    nq: u32,
    mlp_query: u64, // fp32 [hidden]
    mlp_norm: u64,
    attn_conv: u64, // bf16 [hidden][4]
    mlp_conv: u64,
    attn: Attention,
    router: u64, // bf16 [experts][hidden]
    bias: u64, // fp32 [experts]
    experts: LayerExperts,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    config: cfg.Config,
    share: shard.Share,
    is_modelopt: bool = false, // ModelOpt NVFP4/MXFP8 routed experts (else EXL3)
    bf16_dense: bool = false, // attention projections and head BF16: ModelOpt, or EXL3 experts alone
    dense_fp8: bool = false, // TF_INKLING2_DENSE_FP8: the layers' projections are 8-bit (Linear.q8), no bf16 copy
    dense_q4: bool = false, // TF_INKLING2_DENSE_Q4: q, gate and o use asymmetric group-32 INT4 (5.0 bpw)
    head_fp8: bool = false, // TF_INKLING2_HEAD_FP8: the head is 8-bit (Linear.q8), no bf16 copy
    padded_vocab: usize = 0,
    embed: u64 = 0, // bf16 [vocab][hidden], whole on every rank
    embed_norm: u64 = 0,
    norm: u64 = 0,
    out_query: u64 = 0, // fp32 [hidden]
    head: Linear = undefined, // the rank's vocabulary rows of the head
    layers: []Layer = &.{},
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,
    exl3_parity_mode: i32 = 0,
    exl3_width_max: u32 = 0,
    exl3_spans_hash: u64 = exl3.spans_hash_init,

    pub fn exl3LayoutDigest(w: *const Weights) exl3.LayoutDigest {
        return .{
            .parity_mode = w.exl3_parity_mode,
            .width_max = w.exl3_width_max,
            .layers = @intCast(w.config.layers),
            .experts = @intCast(w.config.experts),
            .spans_hash = w.exl3_spans_hash,
        };
    }

    /// The block units a rank's expert columns and head rows are cut in: EXL3 experts take 128-column blocks (core's
    /// grouped tiles), ModelOpt 32; a BF16 head 16 rows (201,024 is no multiple of 128), an EXL3 head 128.
    pub fn units(w: *const Weights) [2]usize {
        return .{ if (w.is_modelopt) 32 else 128, if (w.bf16_dense) 16 else 128 };
    }

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    /// TF_INKLING2_ATTN_FP8=1: each layer's q, gate and o as e4m3 rows (amax / 448 scales), quantized on the device.
    pub fn quantizeAttention(w: *Weights, k: *const ops.Kernels, s: cuda.Stream) !void {
        for (w.layers) |*l| {
            const a = &l.attn;
            var q8: [3]ops.Fp8Linear = undefined;
            for ([_]Linear{ a.q, a.gate, a.o }, &q8) |lin, *dst| {
                const b = switch (lin) {
                    .bf16 => |x| x,
                    else => return error.Inkling2Fp8Weights,
                };
                const codes: usize = (@as(usize, b.n) * b.k + 255) / 256 * 256;
                var buf = try cuda.DeviceBuffer.alloc(w.d, codes + @as(usize, b.n) * 4);
                errdefer buf.free();
                try w.buffers.append(w.gpa, buf);
                w.bytes += buf.len;
                try ops.fp8Rows(k, s, b.ptr, buf.ptr, buf.ptr + codes, b.n, b.k);
                dst.* = .{ .codes = buf.ptr, .scale = buf.ptr + codes, .n = b.n, .k = b.k };
            }
            a.fp8 = .{ .q = q8[0], .gate = q8[1], .o = q8[2] };
        }
        try s.synchronize();
    }

    /// A bf16 Linear as int8 codes and group scales on `s`; its bf16 buffer is freed once the stream drains.
    fn toQ8(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, lin: Linear) !Linear {
        const b = switch (lin) {
            .bf16 => |x| x,
            else => return error.Inkling2Fp8Weights,
        };
        if (b.k % ops.q8_group != 0) return error.Inkling2Fp8Rows;
        const codes: usize = (@as(usize, b.n) * b.k + 255) / 256 * 256;
        var buf = try cuda.DeviceBuffer.alloc(w.d, codes + @as(usize, b.n) * (b.k / ops.q8_group) * 4);
        errdefer buf.free();
        try ops.q8Rows(k, s, b.ptr, buf.ptr, buf.ptr + codes, b.n, b.k);
        try s.synchronize();
        try w.buffers.append(w.gpa, buf);
        w.bytes += buf.len;
        w.drop(b.ptr);
        return .{ .q8 = .{ .codes = buf.ptr, .scale = buf.ptr + codes, .n = b.n, .k = b.k } };
    }

    /// Free the buffer `put` made at `ptr` (a weight now held another way).
    fn drop(w: *Weights, ptr: u64) void {
        var i = w.buffers.items.len;
        while (i > 0) {
            i -= 1;
            if (w.buffers.items[i].ptr != ptr) continue;
            var b = w.buffers.swapRemove(i);
            w.bytes -= b.len;
            b.free();
            return;
        }
        unreachable; // every Linear's bf16 rows came from put
    }

    fn toQ4(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, lin: Linear) !Linear {
        const b = switch (lin) {
            .bf16 => |x| x,
            else => return error.Inkling2Fp8Weights,
        };
        if (b.k % ops.q8_group != 0) return error.Inkling2Fp8Rows;
        const codes: usize = (@as(usize, b.n) * (b.k / 2) + 255) / 256 * 256;
        var buf = try cuda.DeviceBuffer.alloc(w.d, codes + @as(usize, b.n) * (b.k / ops.q4_group) * 4);
        errdefer buf.free();
        try ops.q4a32Rows(k, s, b.ptr, buf.ptr, buf.ptr + codes, b.n, b.k);
        try s.synchronize();
        try w.buffers.append(w.gpa, buf);
        w.bytes += buf.len;
        w.drop(b.ptr);
        return .{ .q8 = .{ .codes = buf.ptr, .scale = buf.ptr + codes, .n = b.n, .k = b.k, .q4 = true } };
    }

    /// The layer's projections as 8-bit weights (TF_INKLING2_DENSE_FP8; q/gate/o as group-32 INT4 when TF_INKLING2_DENSE_Q4=1), their bf16 rows freed.
    fn layerToQ8(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, l: *Layer) !void {
        const a = &l.attn;
        inline for (q8_order) |name| {
            const use_q4 = w.dense_q4 and (comptime (std.mem.eql(u8, name, "q") or std.mem.eql(u8, name, "gate") or std.mem.eql(u8, name, "o")));
            @field(a, name) = if (use_q4) try w.toQ4(k, s, @field(a, name)) else try w.toQ8(k, s, @field(a, name));
        }
    }

    fn put(ctx: *anyopaque, bytes: []const u8) anyerror!u64 {
        const w: *Weights = @ptrCast(@alignCast(ctx));
        const b = try cuda.DeviceBuffer.fromHost(w.d, bytes);
        errdefer {
            var owned = b;
            owned.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.ptr;
    }
};

fn isModeloptConfig(gpa: std.mem.Allocator, bytes: []const u8) bool {
    var doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const qc = doc.value.object.get("quantization_config") orelse return false;
    if (qc != .object) return false;
    const qm = qc.object.get("quant_method") orelse return false;
    if (qm != .string) return false;
    return std.ascii.eqlIgnoreCase(qm.string, "modelopt");
}

const Loader = struct {
    gpa: std.mem.Allocator,
    w: *Weights,
    ck: *core.Checkpoint,
    sink: exl3.Sink,
    parity_bal: bool = true,
    buf: [192]u8 = undefined,
    name: []const u8 = "",

    fn get(L: *Loader, comptime fmt: []const u8, args: anytype) !Tensor {
        L.name = try std.fmt.bufPrint(&L.buf, prefix ++ fmt, args);
        return L.ck.get(L.name);
    }

    fn expect(L: *Loader, comptime fmt: []const u8, args: anytype, dtype: core.checkpoint.DType, dims: []const usize) !Tensor {
        const t = try L.get(fmt, args);
        if (!t.is(dtype, dims)) {
            std.log.err("inkling2: {s} is not {s}{any}", .{ L.name, @tagName(dtype), dims });
            return error.UnexpectedInkling2Tensor;
        }
        return t;
    }

    fn put(L: *Loader, bytes: []const u8) !u64 {
        return L.sink.put(L.sink.ctx, bytes);
    }

    /// Rows [lo, hi) of a stored row-major tensor whose rows are `row_bytes` long.
    fn rows(L: *Loader, t: Tensor, lo: usize, hi: usize) !u64 {
        const rb = t.bytes.len / t.dim(0);
        return L.put(t.bytes[lo * rb .. hi * rb]);
    }

    /// Columns [lo, hi) of every row of a stored 2-D bf16 tensor.
    fn cols(L: *Loader, t: Tensor, lo: usize, hi: usize) !u64 {
        const n = t.dim(1);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(L.gpa);
        for (0..t.dim(0)) |r| try out.appendSlice(L.gpa, t.bytes[2 * (r * n + lo) .. 2 * (r * n + hi)]);
        return L.put(out.items);
    }

    fn lin(L: *Loader, i: u32, name: []const u8, n: usize, k: usize, c: exl3.Cut) !Linear {
        if (!L.w.bf16_dense) {
            var b: [128]u8 = undefined;
            return .{ .exl3 = try exl3.linear(L.gpa, L.ck, L.sink, try std.fmt.bufPrint(&b, prefix ++ "layers.{d}.attn.{s}", .{ i, name }), n, k, c) };
        }
        const t = try L.expect("layers.{d}.attn.{s}.weight", .{ i, name }, .bf16, &.{ n, k });
        return switch (c) {
            .whole => .{ .bf16 = .{ .ptr = try L.put(t.bytes), .n = @intCast(n), .k = @intCast(k) } },
            .cols => |sp| .{ .bf16 = .{ .ptr = try L.rows(t, sp.lo, sp.hi), .n = @intCast(sp.len()), .k = @intCast(k) } },
            .rows => |sp| .{ .bf16 = .{ .ptr = try L.cols(t, sp.lo, sp.hi), .n = @intCast(n), .k = @intCast(sp.len()) } },
        };
    }

    /// Slice 3D tensor [E, N_full, rb] along dim 1 to [E, hi - lo, rb] and upload.
    fn slice3dDim1(L: *Loader, t: Tensor, E: usize, N_full: usize, rb: usize, lo: usize, hi: usize) !u64 {
        const N_part = hi - lo;
        const out = try L.gpa.alloc(u8, E * N_part * rb);
        defer L.gpa.free(out);
        const src_e_stride = N_full * rb;
        const dst_e_stride = N_part * rb;
        const lo_off = lo * rb;
        for (0..E) |e| {
            @memcpy(out[e * dst_e_stride ..][0..dst_e_stride], t.bytes[e * src_e_stride + lo_off ..][0..dst_e_stride]);
        }
        return L.put(out);
    }

    /// Slice 3D tensor [E, H, rb_full] along dim 2 bytes [byte_lo..byte_hi) to [E, H, byte_hi - byte_lo] and upload.
    fn slice3dDim2(L: *Loader, t: Tensor, E: usize, H: usize, rb_full: usize, byte_lo: usize, byte_hi: usize) !u64 {
        const rb_part = byte_hi - byte_lo;
        const total_rows = E * H;
        const out = try L.gpa.alloc(u8, total_rows * rb_part);
        defer L.gpa.free(out);
        for (0..total_rows) |r| {
            @memcpy(out[r * rb_part ..][0..rb_part], t.bytes[r * rb_full + byte_lo ..][0..rb_part]);
        }
        return L.put(out);
    }

    fn loadModeloptExperts(L: *Loader, i: u32) !modelopt.Layer {
        const c = &L.w.config;
        const sp = L.w.share.inter;
        const E: usize = c.experts;
        const h: usize = c.hidden;
        const inter_full: usize = c.intermediate;
        const inter_part: usize = sp.len();
        const w13_probe = try L.get("layers.{d}.mlp.experts.w13_weight", .{i});
        const fmt: modelopt.Format = switch (w13_probe.dtype) {
            .u8 => .nvfp4,
            .f8_e4m3 => .mxfp8,
            else => return error.UnexpectedInkling2Tensor,
        };
        const w13_rb: usize = if (fmt == .nvfp4) h / 2 else h;
        const w13_srb: usize = if (fmt == .nvfp4) h / 16 else h / 32;
        const w13_w = try L.expect("layers.{d}.mlp.experts.w13_weight", .{i}, if (fmt == .nvfp4) .u8 else .f8_e4m3, &.{ E, 2 * inter_full, w13_rb });
        const w13_s = try L.expect("layers.{d}.mlp.experts.w13_weight_scale", .{i}, if (fmt == .nvfp4) .f8_e4m3 else .u8, &.{ E, 2 * inter_full, w13_srb });
        var w13: modelopt.Projection = .{
            .codes = try L.slice3dDim1(w13_w, E, 2 * inter_full, w13_rb, 2 * sp.lo, 2 * sp.hi),
            .scales = try L.slice3dDim1(w13_s, E, 2 * inter_full, w13_srb, 2 * sp.lo, 2 * sp.hi),
            .n = @intCast(2 * inter_part),
            .k = @intCast(h),
        };
        if (fmt == .nvfp4) {
            w13.amax = try L.put((try L.expect("layers.{d}.mlp.experts.w13_weight_amax", .{i}, .f32, &.{E})).bytes);
            w13.denominator = try L.put((try L.expect("layers.{d}.mlp.experts.w13_weight_outer_scale_denominator", .{i}, .f32, &.{1})).bytes);
        }

        const w2_rb: usize = if (fmt == .nvfp4) inter_full / 2 else inter_full;
        const w2_srb: usize = if (fmt == .nvfp4) inter_full / 16 else inter_full / 32;
        const w2_lo: usize = if (fmt == .nvfp4) sp.lo / 2 else sp.lo;
        const w2_hi: usize = if (fmt == .nvfp4) sp.hi / 2 else sp.hi;
        const w2_slo: usize = if (fmt == .nvfp4) sp.lo / 16 else sp.lo / 32;
        const w2_shi: usize = if (fmt == .nvfp4) sp.hi / 16 else sp.hi / 32;
        const w2_w = try L.expect("layers.{d}.mlp.experts.w2_weight", .{i}, if (fmt == .nvfp4) .u8 else .f8_e4m3, &.{ E, h, w2_rb });
        const w2_s = try L.expect("layers.{d}.mlp.experts.w2_weight_scale", .{i}, if (fmt == .nvfp4) .f8_e4m3 else .u8, &.{ E, h, w2_srb });
        var w2: modelopt.Projection = .{
            .codes = try L.slice3dDim2(w2_w, E, h, w2_rb, w2_lo, w2_hi),
            .scales = try L.slice3dDim2(w2_s, E, h, w2_srb, w2_slo, w2_shi),
            .n = @intCast(h),
            .k = @intCast(inter_part),
        };
        if (fmt == .nvfp4) {
            w2.amax = try L.put((try L.expect("layers.{d}.mlp.experts.w2_weight_amax", .{i}, .f32, &.{E})).bytes);
            w2.denominator = try L.put((try L.expect("layers.{d}.mlp.experts.w2_weight_outer_scale_denominator", .{i}, .f32, &.{1})).bytes);
        }
        return .{ .format = fmt, .experts = @intCast(E), .w13 = w13, .w2 = w2 };
    }

    fn attention(L: *Loader, i: u32) !Attention {
        const c = &L.w.config;
        const s = L.w.share;
        const h: usize = c.hidden;
        const D: usize = c.head_dim;
        const H: usize = c.heads;
        const KV: usize = c.kv_heads;
        const q: shard.Span = .{ .lo = s.heads.lo * D, .hi = s.heads.hi * D };
        const kv: shard.Span = .{ .lo = s.kv.lo * D, .hi = s.kv.hi * D };
        const rel: shard.Span = .{ .lo = s.heads.lo * c.d_rel, .hi = s.heads.hi * c.d_rel };
        var a: Attention = .{
            .q = try L.lin(i, "wq_du", H * D, h, .{ .cols = q }),
            .k = try L.lin(i, "wk_dv", KV * D, h, .{ .cols = kv }),
            .v = try L.lin(i, "wv_dv", KV * D, h, .{ .cols = kv }),
            .r = try L.lin(i, "wr_du", H * c.d_rel, h, if (s.whole()) .whole else .{ .cols = rel }),
            .gate = try L.lin(i, "gate_attn", H * D, h, .{ .cols = q }),
            .o = try L.lin(i, "wo_ud", h, H * D, .{ .rows = q }),
            .sink = try L.rows(try L.expect("layers.{d}.attn.attn_sink_proj.weight", .{i}, .bf16, &.{ H, h }), s.heads.lo, s.heads.hi),
            .q_scale = try L.rows(try L.expect("layers.{d}.attn.q_l2_clip.scale", .{i}, .bf16, &.{ H, D }), s.heads.lo, s.heads.hi),
            .rel_scale = try L.rows(try L.expect("layers.{d}.attn.rel_l2_clip.scale", .{i}, .bf16, &.{ H, c.d_rel }), s.heads.lo, s.heads.hi),
            .rel_proj = try L.rows(try L.expect("layers.{d}.attn.rel_logits_proj.proj", .{i}, .bf16, &.{ c.d_rel, c.rel_extent }), 0, c.d_rel),
            .k_conv = 0,
            .v_conv = 0,
        };
        if (c.layer[i] == .sliding) {
            a.k_conv = try L.rows(try L.expect("layers.{d}.attn.k_sconv.weight", .{i}, .bf16, &.{ KV * D, 1, c.conv }), kv.lo, kv.hi);
            a.v_conv = try L.rows(try L.expect("layers.{d}.attn.v_sconv.weight", .{i}, .bf16, &.{ KV * D, 1, c.conv }), kv.lo, kv.hi);
        } else {
            a.k_conv = try L.cols(try L.expect("layers.{d}.attn.k_sconv.static_w", .{i}, .bf16, &.{ c.conv, KV * D }), kv.lo, kv.hi);
            a.v_conv = try L.cols(try L.expect("layers.{d}.attn.v_sconv.static_w", .{i}, .bf16, &.{ c.conv, KV * D }), kv.lo, kv.hi);
            const t0 = s.kv.lo * c.conv;
            const t1 = s.kv.hi * c.conv;
            a.k_proj = try L.rows(try L.expect("layers.{d}.attn.k_sconv.weight_proj", .{i}, .bf16, &.{ KV * c.conv, h }), t0, t1);
            a.v_proj = try L.rows(try L.expect("layers.{d}.attn.v_sconv.weight_proj", .{i}, .bf16, &.{ KV * c.conv, h }), t0, t1);
        }
        return a;
    }

    fn vector(L: *Loader, comptime fmt: []const u8, args: anytype, dtype: core.checkpoint.DType, n: usize) !u64 {
        return L.put((try L.expect(fmt, args, dtype, &.{n})).bytes);
    }

    fn layer(L: *Loader, i: u32) !Layer {
        const c = &L.w.config;
        const h: usize = c.hidden;
        const global = c.layer[i] == .global;
        var l: Layer = undefined;
        l.kind = c.layer[i];
        l.norms = @splat(0);
        if (global) {
            for ([_][]const u8{ "q", "k", "v" }, 0..) |n, j| l.norms[j] = try L.vector("layers.{d}.{s}_input_norm.weight", .{ i, n }, .bf16, h);
        } else l.norms[0] = try L.vector("layers.{d}.attn_norm.weight", .{i}, .bf16, h);
        l.nq = if (global) 3 else 1;
        l.attn_query = 0;
        if (i > 0) {
            const t = try L.get("attn_res.attn_queries.{d}", .{i - 1});
            if (t.dtype != .f32 or t.numel() != l.nq * h) return error.UnexpectedInkling2Tensor;
            l.attn_query = try L.put(t.bytes);
        }
        l.mlp_query = try L.vector("attn_res.mlp_queries.{d}", .{i}, .f32, h);
        l.mlp_norm = try L.vector("layers.{d}.mlp_norm.weight", .{i}, .bf16, h);
        l.attn_conv = try L.put((try L.expect("layers.{d}.attn_sconv.weight", .{i}, .bf16, &.{ h, 1, c.conv })).bytes);
        l.mlp_conv = try L.put((try L.expect("layers.{d}.mlp_sconv.weight", .{i}, .bf16, &.{ h, 1, c.conv })).bytes);
        l.attn = try L.attention(i);
        l.router = try L.put((try L.expect("layers.{d}.mlp.gate.weight", .{i}, .bf16, &.{ c.experts, h })).bytes);
        l.bias = try L.vector("layers.{d}.mlp.gate.bias", .{i}, .f32, c.experts);
        if (L.w.is_modelopt) {
            l.experts = .{ .modelopt = try L.loadModeloptExperts(i) };
        } else {
            const ex = try exl3.experts(L.gpa, L.ck, L.sink, prefix, i, c.experts, h, c.intermediate, L.w.share, L.parity_bal, L.w.exl3_spans_hash);
            if (i == 0) {
                L.w.exl3_parity_mode = ex.layer.parity_mode;
                L.w.exl3_width_max = @intCast(ex.layer.width);
            } else if (L.w.exl3_parity_mode != ex.layer.parity_mode or L.w.exl3_width_max != ex.layer.width) {
                return error.Exl3ParityMismatch;
            }
            L.w.exl3_spans_hash = ex.spans_hash;
            l.experts = .{ .exl3 = .{ .layer = ex.layer, .bits = ex.bits } };
        }
        return l;
    }
};

fn beginLayerPrefetch(ck: *const core.Checkpoint, i: usize, count: usize) !core.checkpoint_read_ahead.Scope {
    if (count == 0) return .{};
    var buf: [160]u8 = undefined;
    return core.checkpoint_read_ahead.checkpoint(ck, try std.fmt.bufPrint(&buf, prefix ++ "layers.{d}.", .{i}), count);
}

/// The rank's weights of `layers`, the embedding whole, its vocabulary's head rows.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dense: *cuda.exl3.Dense, stream: cuda.Stream, dir: []const u8, c: cfg.Config, rank: usize, world: usize, f8: Fp8Load) !Weights {
    const readers = try core.checkpoint_read_ahead.readers();
    const book: ?exl3.Codebook = blk: {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(bytes);
        if (isModeloptConfig(gpa, bytes)) break :blk null;
        break :blk try exl3.admit(gpa, bytes); // exllamav3 1.x on mul1, or mcg experts, before a tensor is read
    };
    const is_modelopt = book == null;
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer core.checkpoint.cache.close(&ck);
    // An EXL3 checkpoint whose attention is stored as BF16 .weight tensors quantized its routed experts alone
    const bf16_dense = is_modelopt or ck.has(prefix ++ "layers.0.attn.wq_du.weight");
    if (book == .mcg and !bf16_dense) {
        std.log.err("inkling2: an mcg EXL3 checkpoint needs BF16 dense weights (no {s}layers.0.attn.wq_du.weight)", .{prefix});
        return error.UnsupportedExl3;
    }
    if (!is_modelopt) std.log.info("inkling2: EXL3 {s} routed experts, {s} dense weights", .{ @tagName(book.?), if (bf16_dense) "BF16" else "EXL3" });
    const padded: usize = if (bf16_dense) c.vocab else blk: {
        const head_svh = try ck.get(prefix ++ "unembed.svh");
        const p = head_svh.dim(0);
        if (p < c.vocab or p % 128 != 0) return error.UnexpectedInkling2Tensor;
        break :blk p;
    };
    var w: Weights = .{ .gpa = gpa, .d = d, .config = c, .share = undefined, .is_modelopt = is_modelopt, .bf16_dense = bf16_dense, .padded_vocab = padded };
    if ((f8.dense or f8.head) and (!bf16_dense or f8.k == null)) {
        std.log.warn("inkling2: TF_INKLING2_DENSE_FP8 / TF_INKLING2_HEAD_FP8 take BF16 dense weights; this checkpoint keeps its own", .{});
    } else {
        w.dense_fp8 = f8.dense;
        if (f8.dense and f8.dense_q4 and !f8.k.?.q8_tc) {
            std.log.warn("inkling2: TF_INKLING2_DENSE_Q4=1 requires TF_INKLING2_Q8_TC=1 (sm_80+); falling back to Q8", .{});
        }
        w.dense_q4 = f8.dense and f8.dense_q4 and f8.k.?.q8_tc;
        w.head_fp8 = f8.head;
    }
    const u = w.units();
    w.share = try shard.Share.ofUnits(&c, padded, u[0], u[1], rank, world);
    errdefer w.deinit();
    // Hold page-cache DONTNEED advice only across the pipelined layer loop (where layer i+1 read-ahead overlaps
    // layer i's ck.release()). On TP (world > 1), native.zig already holds the outer all-rank barrier Load until
    // tp_watch.ready; finishing here drops single-rank layer page cache before embed/head allocate without ever
    // prematurely advising shared TP shards.
    var prefetch_hold = core.checkpoint.cache.Load.begin(io, readers > 0);
    defer prefetch_hold.deinit();
    const parity_bal = try exl3.parityBalFromEnv();
    var L: Loader = .{ .gpa = gpa, .w = &w, .ck = &ck, .sink = .{ .ctx = &w, .put = Weights.put, .dense = dense, .stream = stream }, .parity_bal = parity_bal };
    w.layers = try gpa.alloc(Layer, c.layers);
    var ahead: u64 = 0;
    var cur: core.checkpoint_read_ahead.Scope = if (w.layers.len > 0) try beginLayerPrefetch(&ck, 0, readers) else .{};
    defer cur.deinit();
    for (w.layers, 0..) |*l, i| {
        ahead += try cur.check();
        cur.deinit();
        var next: core.checkpoint_read_ahead.Scope = if (i + 1 < w.layers.len) try beginLayerPrefetch(&ck, i + 1, readers) else .{};
        errdefer next.deinit();
        l.* = try L.layer(@intCast(i));
        if (w.dense_fp8) try w.layerToQ8(f8.k.?, stream, l);
        ck.release(); // the pages read so far, before they crowd the device's allocations
        cur = next;
    }
    cur.deinit();
    prefetch_hold.finish();
    if (!is_modelopt and w.exl3_parity_mode != 0) {
        std.log.info("inkling2: TF_INKLING2_EXL3_PARITY_BAL=1: TP4 rank {d} parity_mode={d} width_max={d} (192x640 + 192x512 = 384x576 cols/layer)", .{ rank, w.exl3_parity_mode, w.exl3_width_max });
    }
    if (readers > 0) std.log.info("inkling2: {d} readers read {d:.1} GiB ahead of the loader", .{ readers, @as(f64, @floatFromInt(ahead)) / (1 << 30) });
    w.embed = try L.put((try L.expect("embed.weight", .{}, .bf16, &.{ c.vocab, c.hidden })).bytes);
    w.embed_norm = try L.vector("embed_norm.weight", .{}, .bf16, c.hidden);
    w.norm = try L.vector("norm.weight", .{}, .bf16, c.hidden);
    w.out_query = try L.vector("attn_res.output_query", .{}, .f32, c.hidden);
    const v = w.share.vocab;
    if (bf16_dense) {
        const head_t = try L.expect("unembed.weight", .{}, .bf16, &.{ padded, c.hidden });
        w.head = .{ .bf16 = .{ .ptr = try L.rows(head_t, v.lo, v.hi), .n = @intCast(v.len()), .k = c.hidden } };
        if (w.head_fp8) w.head = try w.toQ8(f8.k.?, stream, w.head);
    } else {
        w.head = .{ .exl3 = try exl3.linear(gpa, &ck, L.sink, prefix ++ "unembed", padded, c.hidden, if (w.share.whole()) .whole else .{ .cols = v }) };
    }
    try stream.synchronize();
    return w;
}

test "pack_weights: beginLayerPrefetch returns empty scope at count 0 and TF_LOAD_PREFETCH defaults to 16" {
    var s0 = try beginLayerPrefetch(undefined, 0, 0);
    defer s0.deinit();
    try std.testing.expectEqual(@as(u64, 0), try s0.check());
    try std.testing.expectEqual(@as(usize, 16), try core.checkpoint_read_ahead.readerCount(null));
    try std.testing.expectEqual(@as(usize, 0), try core.checkpoint_read_ahead.readerCount("0"));
    try std.testing.expectEqual(@as(usize, 8), try core.checkpoint_read_ahead.readerCount("8"));
}
