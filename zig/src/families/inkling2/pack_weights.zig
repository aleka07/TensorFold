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
    kvr_q4: bool = false,
    head: bool = false,
    head_q4_cert: bool = false,
    router_q8: bool = false,
};

pub const LoadNccl = exl3.LoadNccl;

pub const LoadOptions = struct {
    drop_immediate: bool = false,
    want_split: bool = false,
    nccl: ?LoadNccl = null,
    identity: ?*const core.checkpoint_identity.Content = null,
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
    router: u64, // bf16 [experts][hidden] (0 when router_q8 != null)
    router_q8: ?ops.Q8Linear = null, // TF_INKLING2_ROUTER_Q8=1 (opt-in): int8 g128 router, bf16 freed at load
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
    kvr_q4: bool = false, // TF_INKLING2_KVR_Q4 (opt-in with DENSE_Q4): k, v and r also use asym group-32 INT4
    head_fp8: bool = false, // TF_INKLING2_HEAD_FP8: the head is 8-bit (Linear.q8), no bf16 copy
    router_q8: bool = false, // TF_INKLING2_ROUTER_Q8 (opt-in): 48L router weights quantized to INT8 g128, bf16 freed
    head_q4: ?ops.HeadQ4Cert = null, // TF_INKLING2_HEAD_Q4_CERT (opt-in): target-owned g128 INT4 head + exact bounds (shared with DSpark)
    padded_vocab: usize = 0,
    embed: u64 = 0, // bf16 [vocab][hidden], whole on every rank
    embed_norm: u64 = 0,
    norm: u64 = 0,
    out_query: u64 = 0, // fp32 [hidden]
    head: Linear = undefined, // the rank's vocabulary rows of the head
    layers: []Layer = &.{},
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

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

    const QuantQueued = struct { out: Linear, old: u64 };

    /// Queue bf16 -> int8 quantization on `s` without syncing or dropping the bf16 source yet.
    fn toQ8Queued(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, lin: Linear) !QuantQueued {
        const b = switch (lin) {
            .bf16 => |x| x,
            else => return error.Inkling2Fp8Weights,
        };
        if (b.k % ops.q8_group != 0) return error.Inkling2Fp8Rows;
        const codes: usize = (@as(usize, b.n) * b.k + 255) / 256 * 256;
        var buf = try cuda.DeviceBuffer.alloc(w.d, codes + @as(usize, b.n) * (b.k / ops.q8_group) * 4);
        errdefer {
            s.synchronize() catch {};
            buf.free();
        }
        try ops.q8Rows(k, s, b.ptr, buf.ptr, buf.ptr + codes, b.n, b.k);
        try w.buffers.append(w.gpa, buf);
        w.bytes += buf.len;
        return .{ .out = .{ .q8 = .{ .codes = buf.ptr, .scale = buf.ptr + codes, .n = b.n, .k = b.k } }, .old = b.ptr };
    }

    /// A bf16 Linear as int8 codes and group scales on `s`; its bf16 buffer is freed once the stream drains.
    fn toQ8(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, lin: Linear) !Linear {
        const res = try w.toQ8Queued(k, s, lin);
        try s.synchronize();
        w.drop(res.old);
        return res.out;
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

    /// Queue bf16 -> asymmetric group-32 INT4 quantization on `s` without syncing or dropping the bf16 source yet.
    fn toQ4Queued(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, lin: Linear) !QuantQueued {
        const b = switch (lin) {
            .bf16 => |x| x,
            else => return error.Inkling2Fp8Weights,
        };
        if (b.k % ops.q8_group != 0) return error.Inkling2Fp8Rows;
        const codes: usize = (@as(usize, b.n) * (b.k / 2) + 255) / 256 * 256;
        var buf = try cuda.DeviceBuffer.alloc(w.d, codes + @as(usize, b.n) * (b.k / ops.q4_group) * 4);
        errdefer {
            s.synchronize() catch {};
            buf.free();
        }
        try ops.q4a32Rows(k, s, b.ptr, buf.ptr, buf.ptr + codes, b.n, b.k);
        try w.buffers.append(w.gpa, buf);
        w.bytes += buf.len;
        return .{ .out = .{ .q8 = .{ .codes = buf.ptr, .scale = buf.ptr + codes, .n = b.n, .k = b.k, .q4 = true } }, .old = b.ptr };
    }

    /// The layer's projections as 8-bit/4-bit weights: queues all 6 kernels, syncs `s` once, then frees the 6 bf16 buffers.
    fn layerToQ8(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, l: *Layer) !void {
        const a = &l.attn;
        var old_ptrs: [q8_order.len]u64 = @splat(0);
        var n_old: usize = 0;
        errdefer {
            s.synchronize() catch {};
            for (old_ptrs[0..n_old]) |p| w.drop(p);
        }
        inline for (q8_order) |name| {
            const use_q4 = w.dense_q4 and (w.kvr_q4 or (comptime (std.mem.eql(u8, name, "q") or std.mem.eql(u8, name, "gate") or std.mem.eql(u8, name, "o"))));
            const res = if (use_q4) try w.toQ4Queued(k, s, @field(a, name)) else try w.toQ8Queued(k, s, @field(a, name));
            @field(a, name) = res.out;
            old_ptrs[n_old] = res.old;
            n_old += 1;
        }
        try s.synchronize();
        for (old_ptrs[0..n_old]) |p| w.drop(p);
        n_old = 0;
    }

    /// Quantize `l.router` BF16 [experts, hidden] -> Q8 g128 and free the BF16 buffer (TF_INKLING2_ROUTER_Q8=1).
    fn routerToQ8(w: *Weights, k: *const ops.Kernels, s: cuda.Stream, l: *Layer) !void {
        const res = try w.toQ8Queued(k, s, .{ .bf16 = .{ .ptr = l.router, .n = w.config.experts, .k = w.config.hidden } });
        try s.synchronize();
        w.drop(res.old);
        l.router = 0;
        l.router_q8 = res.out.q8;
    }

    /// Build target-owned symmetric g128 INT4 head + exact outward bounds from resident Q8 head (`TF_INKLING2_HEAD_Q4_CERT=1`).
    fn buildHeadQ4Cert(w: *Weights, k: *const ops.Kernels, s: cuda.Stream) !void {
        const q = switch (w.head) {
            .q8 => |x| x,
            else => return,
        };
        if (q.q4 or q.k % ops.q8_group != 0 or q.k > 4608) return;
        const ng: usize = @as(usize, q.k) / ops.q8_group;
        const real: usize = @min(@as(usize, q.n), @as(usize, w.config.real_vocab) -| w.share.vocab.lo);
        const codes_len = std.mem.alignForward(usize, @as(usize, q.n) * (@as(usize, q.k) / 2), 256);
        const scale_len = std.mem.alignForward(usize, @as(usize, q.n) * ng * 4, 256);
        const e2_len = std.mem.alignForward(usize, @as(usize, q.n) * 4, 256);
        const smax_len = std.mem.alignForward(usize, ng * 4, 256);
        const alpha_len: usize = 256;
        var buf = try cuda.DeviceBuffer.alloc(w.d, codes_len + scale_len + e2_len + smax_len + alpha_len);
        errdefer {
            s.synchronize() catch {};
            buf.free();
        }
        const codes = buf.ptr;
        const scale = codes + codes_len;
        const e2_row = scale + scale_len;
        const s_max = e2_row + e2_len;
        const alpha_err = s_max + smax_len;
        try ops.headQ4QuantQ8(k, w.d, s, q, codes, scale, e2_row, s_max, alpha_err, real);
        try w.buffers.append(w.gpa, buf);
        w.bytes += buf.len;
        w.head_q4 = .{
            .codes = codes,
            .scale = scale,
            .e2_row = e2_row,
            .s_max = s_max,
            .alpha_err = alpha_err,
            .n = q.n,
            .k = q.k,
            .real = @intCast(real),
            .vlo = @intCast(w.share.vocab.lo),
        };
    }

    fn allocTracked(ctx: *anyopaque, len: usize) anyerror!u64 {
        const w: *Weights = @ptrCast(@alignCast(ctx));
        var b = try cuda.DeviceBuffer.alloc(w.d, len);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.ptr;
    }

    const RingPutCtx = struct {
        w: *Weights,
        ring: *exl3.UploadRing,

        fn put(ctx: *anyopaque, bytes: []const u8) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            var b = try self.ring.allocAndUpload(bytes);
            errdefer {
                self.ring.stream.synchronize() catch {};
                b.free();
            }
            try self.w.buffers.append(self.w.gpa, b);
            self.w.bytes += b.len;
            return b.ptr;
        }
    };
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

    /// Load layer `i`'s dense tensors (norms, queries, convs, attention, router, bias); caller populates `l.experts`.
    fn layerDense(L: *Loader, i: u32) !Layer {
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
        l.router_q8 = null;
        l.bias = try L.vector("layers.{d}.mlp.gate.bias", .{i}, .f32, c.experts);
        return l;
    }
};

fn beginLayerPrefetch(ck: *const core.Checkpoint, i: usize, count: usize) !core.checkpoint_read_ahead.Scope {
    if (count == 0) return .{};
    var buf: [160]u8 = undefined;
    return core.checkpoint_read_ahead.checkpoint(ck, try std.fmt.bufPrint(&buf, prefix ++ "layers.{d}.", .{i}), count);
}

fn beginLayerExpertsPrefetch(ck: *const core.Checkpoint, i: usize, count: usize) !core.checkpoint_read_ahead.Scope {
    if (count == 0) return .{};
    var buf: [160]u8 = undefined;
    return core.checkpoint_read_ahead.checkpoint(ck, try std.fmt.bufPrint(&buf, prefix ++ "layers.{d}.mlp.experts.", .{i}), count);
}

fn lowerRange(_: void, x: [2]u64, y: [2]u64) bool {
    return x[0] < y[0];
}

fn appendMergedSpans(gpa: std.mem.Allocator, out: *std.ArrayList(core.checkpoint_read_ahead.Span), path: [*:0]const u8, ranges: [][2]u64) !void {
    const chunk = core.checkpoint_read_ahead.chunk;
    std.mem.sort([2]u64, ranges, {}, lowerRange);
    var k: usize = 0;
    while (k < ranges.len) {
        var lo, var hi = ranges[k];
        k += 1;
        while (k < ranges.len and ranges[k][0] <= hi) : (k += 1) hi = @max(hi, ranges[k][1]);
        while (lo < hi) : (lo = @min(lo + chunk, hi)) try out.append(gpa, .{ .path = path, .lo = lo, .hi = @min(lo + chunk, hi) });
    }
}

/// Prefetch layer `i`'s non-expert tensors only (used in Phase A of TP=2 split-load so unread expert shards stay untouched).
fn beginLayerDensePrefetch(ck: *const core.Checkpoint, i: usize, count: usize) !core.checkpoint_read_ahead.Scope {
    if (count == 0) return .{};
    var lp_buf: [160]u8 = undefined;
    var ex_buf: [160]u8 = undefined;
    const layer_pfx = try std.fmt.bufPrint(&lp_buf, prefix ++ "layers.{d}.", .{i});
    const expert_pfx = try std.fmt.bufPrint(&ex_buf, prefix ++ "layers.{d}.mlp.experts.", .{i});
    var out: std.ArrayList(core.checkpoint_read_ahead.Span) = .empty;
    errdefer out.deinit(ck.gpa);
    var ranges: std.ArrayList([2]u64) = .empty;
    defer ranges.deinit(ck.gpa);
    for (ck.files.items) |*f| {
        if (f.map.section == null) continue;
        ranges.clearRetainingCapacity();
        var it = f.names.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (std.mem.startsWith(u8, name, layer_pfx) and !std.mem.startsWith(u8, name, expert_pfx)) {
                try ranges.append(ck.gpa, .{ f.data + e.value_ptr.begin, f.data + e.value_ptr.end });
            }
        }
        try appendMergedSpans(ck.gpa, &out, f.path, ranges.items);
    }
    const owned = try out.toOwnedSlice(ck.gpa);
    return .{ .reader = try core.checkpoint_read_ahead.start(ck.gpa, ck.io, owned, count) };
}

/// Prefetch tail tensors (`embed`, `unembed`, `norm`, `output_query`) and optional `mtp.safetensors` alongside the last layer.
fn beginTailPrefetch(gpa: std.mem.Allocator, io: std.Io, ck: *const core.Checkpoint, dir: []const u8, count: usize) !core.checkpoint_read_ahead.Scope {
    if (count == 0) return .{};
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    var out: std.ArrayList(core.checkpoint_read_ahead.Span) = .empty;
    errdefer out.deinit(gpa);
    var ranges: std.ArrayList([2]u64) = .empty;
    defer ranges.deinit(gpa);
    const tail_prefixes = [_][]const u8{
        prefix ++ "embed",
        prefix ++ "unembed",
        prefix ++ "norm.",
        prefix ++ "attn_res.output_query",
    };
    for (ck.files.items) |*f| {
        if (f.map.section == null) continue;
        ranges.clearRetainingCapacity();
        var it = f.names.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            for (tail_prefixes) |tp| if (std.mem.startsWith(u8, name, tp)) {
                try ranges.append(gpa, .{ f.data + e.value_ptr.begin, f.data + e.value_ptr.end });
                break;
            };
        }
        try appendMergedSpans(gpa, &out, f.path, ranges.items);
    }
    // Pre-warm sibling mtp.safetensors if present so DSpark opens immediately from page cache.
    const mtp_path = try std.fmt.allocPrintSentinel(arena.allocator(), "{s}/mtp.safetensors", .{dir}, 0);
    if (std.Io.Dir.cwd().statFile(io, mtp_path, .{})) |st| {
        const chunk = core.checkpoint_read_ahead.chunk;
        var lo: u64 = 0;
        while (lo < st.size) : (lo = @min(lo + chunk, st.size)) {
            try out.append(gpa, .{ .path = mtp_path.ptr, .lo = lo, .hi = @min(lo + chunk, st.size) });
        }
    } else |_| {}
    const owned = try out.toOwnedSlice(gpa);
    const reader = try core.checkpoint_read_ahead.start(gpa, io, owned, count);
    return .{ .reader = reader, .arena = arena };
}

fn flushExpertDrops(ck: *const core.Checkpoint, pending: []bool, identity: ?*const core.checkpoint_identity.Content) usize {
    if (identity) |id| if (!id.isDone()) return 0;
    var buf: [160]u8 = undefined;
    var released: usize = 0;
    for (pending, 0..) |*p, idx| {
        if (!p.*) continue;
        const pfx = std.fmt.bufPrint(&buf, prefix ++ "layers.{d}.mlp.experts.", .{idx}) catch continue;
        released += ck.releasePrefix(pfx);
        p.* = false;
    }
    return released;
}

fn voteLoadSplit(d: *const cuda.Driver, stream: cuda.Stream, nccl: LoadNccl, local_want: bool) !bool {
    var dev = try cuda.DeviceBuffer.alloc(d, 4);
    defer dev.free();
    const val: u32 = @intFromBool(local_want);
    try dev.upload(0, std.mem.asBytes(&val));
    try nccl.lib.check(nccl.lib.api.ncclAllReduce(dev.ptr, dev.ptr, 1, .u32, .min, nccl.comm, stream.handle), "ncclAllReduce(load_split)");
    try stream.synchronize();
    var agreed: u32 = 0;
    try dev.download(0, std.mem.asBytes(&agreed));
    return agreed != 0;
}

fn loadPrefetchReaders() !usize {
    if (std.c.getenv("TF_LOAD_PREFETCH") != null) return core.checkpoint_read_ahead.readers();
    if (try @import("sys").environment.read(?u32, "TF_INKLING2_LOAD_PREFETCH", null)) |n| return @intCast(n);
    return core.checkpoint_read_ahead.readers();
}

/// The rank's weights of `layers`, the embedding whole, its vocabulary's head rows.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dense: *cuda.exl3.Dense, stream: cuda.Stream, dir: []const u8, c: cfg.Config, rank: usize, world: usize, f8: Fp8Load) !Weights {
    return loadWith(gpa, io, d, dense, stream, dir, c, rank, world, f8, .{});
}

pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dense: *cuda.exl3.Dense, stream: cuda.Stream, dir: []const u8, c: cfg.Config, rank: usize, world: usize, f8: Fp8Load, opts: LoadOptions) !Weights {
    const readers = try loadPrefetchReaders();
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
    defer {
        const can_release = !opts.drop_immediate or (opts.identity == null) or opts.identity.?.isDone();
        if (can_release) core.checkpoint.cache.close(&ck) else ck.close();
    }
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
        w.kvr_q4 = w.dense_q4 and f8.kvr_q4;
        w.head_fp8 = f8.head;
    }
    w.router_q8 = f8.router_q8 and bf16_dense and f8.k != null and c.hidden % ops.q8_group == 0 and c.experts <= 512;
    const u = w.units();
    w.share = try shard.Share.ofUnits(&c, padded, u[0], u[1], rank, world);
    errdefer w.deinit();

    // Unanimous cross-rank vote on TP=2 split-read so a single-rank toggle mismatch never deadlocks NCCL.
    const can_split = world == 2 and !is_modelopt and opts.nccl != null and c.layers >= 2 and (c.layers % 2 == 0);
    const load_split = if (world == 2 and opts.nccl != null)
        try voteLoadSplit(d, stream, opts.nccl.?, can_split and opts.want_split)
    else
        false;

    // Hold page-cache DONTNEED advice only when immediate per-layer expert drop is disabled.
    var prefetch_hold = core.checkpoint.cache.Load.begin(io, !opts.drop_immediate and readers > 0);
    defer prefetch_hold.deinit();

    // Single-owner 2-slot 64 MiB pinned host ring for zero-bounce async HtoD uploads.
    var ring = try exl3.UploadRing.init(d, stream);
    defer ring.deinit();
    var put_ctx: Weights.RingPutCtx = .{ .w = &w, .ring = &ring };
    const alloc_sink: exl3.AllocSink = .{ .ctx = &w, .alloc = Weights.allocTracked };
    var L: Loader = .{ .gpa = gpa, .w = &w, .ck = &ck, .sink = .{ .ctx = &put_ctx, .put = Weights.RingPutCtx.put, .dense = dense, .stream = stream } };

    w.layers = try gpa.alloc(Layer, c.layers);
    const pending_drops = try gpa.alloc(bool, c.layers);
    defer gpa.free(pending_drops);
    @memset(pending_drops, false);

    var ahead: u64 = 0;
    var dropped_files: usize = 0;
    if (load_split) {
        const half = w.layers.len / 2;
        const peer_rank: usize = 1 - rank;
        const peer_share = try shard.Share.ofUnits(&c, padded, u[0], u[1], peer_rank, world);
        std.log.info("inkling2: TF_INKLING2_LOAD_SPLIT=1: TP=2 streamed split-read ({d} layers/rank + NCCL swap, drop_immediate={})", .{ half, opts.drop_immediate });

        // Phase A: load dense/norms/router across all layers (quantizing per layer with 1 sync/layer).
        var cur_d = try beginLayerDensePrefetch(&ck, 0, readers);
        defer cur_d.deinit();
        for (w.layers, 0..) |*l, i| {
            ahead += try cur_d.check();
            cur_d.deinit();
            var next_d: core.checkpoint_read_ahead.Scope = if (i + 1 < w.layers.len) try beginLayerDensePrefetch(&ck, i + 1, readers) else .{};
            errdefer next_d.deinit();
            l.* = try L.layerDense(@intCast(i));
            if (w.dense_fp8) try w.layerToQ8(f8.k.?, stream, l);
            if (w.router_q8) try w.routerToQ8(f8.k.?, stream, l);
            cur_d = next_d;
        }
        cur_d.deinit();

        // Phase B: streamed per-layer-pair (k, k + half) EXL3 dual-cut + NCCL swap directly into final buffers.
        var scratch: exl3.PeerScratch = .{};
        defer scratch.deinit(stream);
        const first_my: usize = if (rank == 0) 0 else half;
        var cur_ex = try beginLayerExpertsPrefetch(&ck, first_my, readers);
        defer cur_ex.deinit();
        for (0..half) |k| {
            const my_layer: usize = if (rank == 0) k else k + half;
            const peer_layer: usize = if (rank == 0) k + half else k;
            ahead += try cur_ex.check();
            cur_ex.deinit();
            var next_ex = if (k + 1 < half)
                try beginLayerExpertsPrefetch(&ck, if (rank == 0) k + 1 else k + 1 + half, readers)
            else
                try beginTailPrefetch(gpa, io, &ck, dir, readers);
            errdefer next_ex.deinit();
            const pair = try exl3.expertsSplitSwap(
                gpa,
                &ck,
                alloc_sink,
                &ring,
                opts.nccl.?,
                &scratch,
                prefix,
                @intCast(my_layer),
                @intCast(peer_layer),
                @intCast(peer_rank),
                c.experts,
                c.hidden,
                c.intermediate,
                w.share.inter,
                peer_share.inter,
            );
            w.layers[my_layer].experts = .{ .exl3 = .{ .layer = pair.mine.layer, .bits = pair.mine.bits } };
            w.layers[peer_layer].experts = .{ .exl3 = .{ .layer = pair.peer.layer, .bits = pair.peer.bits } };
            if (opts.drop_immediate) {
                pending_drops[my_layer] = true;
                dropped_files += flushExpertDrops(&ck, pending_drops, opts.identity);
            }
            cur_ex = next_ex;
        }
        // Free reusable <= 1.05 GiB peer staging buffer BEFORE embed/head allocate.
        scratch.deinit(stream);
        ahead += try cur_ex.check();
        cur_ex.deinit();
    } else {
        var cur: core.checkpoint_read_ahead.Scope = if (w.layers.len > 0) try beginLayerPrefetch(&ck, 0, readers) else .{};
        defer cur.deinit();
        for (w.layers, 0..) |*l, i| {
            ahead += try cur.check();
            cur.deinit();
            var next: core.checkpoint_read_ahead.Scope = if (i + 1 < w.layers.len)
                try beginLayerPrefetch(&ck, i + 1, readers)
            else
                try beginTailPrefetch(gpa, io, &ck, dir, readers);
            errdefer next.deinit();
            l.* = try L.layerDense(@intCast(i));
            if (w.is_modelopt) {
                l.experts = .{ .modelopt = try L.loadModeloptExperts(@intCast(i)) };
            } else {
                const ex = try exl3.expertsStreamed(gpa, &ck, alloc_sink, &ring, prefix, @intCast(i), c.experts, c.hidden, c.intermediate, w.share.inter);
                l.experts = .{ .exl3 = .{ .layer = ex.layer, .bits = ex.bits } };
            }
            if (w.dense_fp8) try w.layerToQ8(f8.k.?, stream, l);
            if (w.router_q8) try w.routerToQ8(f8.k.?, stream, l);
            if (opts.drop_immediate) {
                pending_drops[i] = true;
                dropped_files += flushExpertDrops(&ck, pending_drops, opts.identity);
            } else {
                ck.release(); // the pages read so far, before they crowd the device's allocations
            }
            cur = next;
        }
        ahead += try cur.check();
        cur.deinit();
    }
    if (opts.drop_immediate) dropped_files += flushExpertDrops(&ck, pending_drops, opts.identity);
    prefetch_hold.finish();
    if (opts.drop_immediate) std.log.info("inkling2: TF_INKLING2_DROP_IMMEDIATE=1: immediately advised {d} completed expert shards", .{dropped_files});
    if (readers > 0) std.log.info("inkling2: {d} readers read {d:.1} GiB ahead of the loader", .{ readers, @as(f64, @floatFromInt(ahead)) / (1 << 30) });
    w.embed = try L.put((try L.expect("embed.weight", .{}, .bf16, &.{ c.vocab, c.hidden })).bytes);
    w.embed_norm = try L.vector("embed_norm.weight", .{}, .bf16, c.hidden);
    w.norm = try L.vector("norm.weight", .{}, .bf16, c.hidden);
    w.out_query = try L.vector("attn_res.output_query", .{}, .f32, c.hidden);
    const v = w.share.vocab;
    if (bf16_dense) {
        const head_t = try L.expect("unembed.weight", .{}, .bf16, &.{ padded, c.hidden });
        w.head = .{ .bf16 = .{ .ptr = try L.rows(head_t, v.lo, v.hi), .n = @intCast(v.len()), .k = c.hidden } };
        if (w.head_fp8) {
            w.head = try w.toQ8(f8.k.?, stream, w.head);
            if (f8.head_q4_cert and f8.k != null and f8.k.?.q8_tc and f8.k.?.q8_top1) {
                try w.buildHeadQ4Cert(f8.k.?, stream);
            }
        }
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

test "pack_weights: beginLayerDensePrefetch skips experts and beginTailPrefetch covers embed, unembed and mtp" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dense_bytes: [256]u8 = @splat(1);
    const exp_bytes: [512]u8 = @splat(2);
    const embed_bytes: [384]u8 = @splat(3);
    const head_bytes: [192]u8 = @splat(4);
    const mtp_bytes: [128]u8 = @splat(5);
    // Write a model shard with dense + expert + tail tensors and a sibling mtp.safetensors.
    const hdr =
        "{\"model.llm.layers.0.attn.wq_du.weight\":{\"dtype\":\"U8\",\"shape\":[256],\"data_offsets\":[0,256]}," ++
        "\"model.llm.layers.0.mlp.experts.0.gate_proj.trellis\":{\"dtype\":\"U8\",\"shape\":[512],\"data_offsets\":[256,768]}," ++
        "\"model.llm.embed.weight\":{\"dtype\":\"U8\",\"shape\":[384],\"data_offsets\":[768,1152]}," ++
        "\"model.llm.unembed.weight\":{\"dtype\":\"U8\",\"shape\":[192],\"data_offsets\":[1152,1344]}}";
    const img = try gpa.alloc(u8, 8 + hdr.len + 1344);
    defer gpa.free(img);
    std.mem.writeInt(u64, img[0..8], hdr.len, .little);
    @memcpy(img[8..][0..hdr.len], hdr);
    @memcpy(img[8 + hdr.len ..][0..256], &dense_bytes);
    @memcpy(img[8 + hdr.len + 256 ..][0..512], &exp_bytes);
    @memcpy(img[8 + hdr.len + 768 ..][0..384], &embed_bytes);
    @memcpy(img[8 + hdr.len + 1152 ..][0..192], &head_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp.safetensors", .data = &mtp_bytes });
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var sd = try beginLayerDensePrefetch(&ck, 0, 2);
    defer sd.deinit();
    try std.testing.expectEqual(@as(u64, 256), try sd.check());
    var se = try beginLayerExpertsPrefetch(&ck, 0, 2);
    defer se.deinit();
    try std.testing.expectEqual(@as(u64, 512), try se.check());
    var st = try beginTailPrefetch(gpa, io, &ck, dir, 2);
    defer st.deinit();
    try std.testing.expectEqual(@as(u64, 384 + 192 + 128), try st.check());
}
