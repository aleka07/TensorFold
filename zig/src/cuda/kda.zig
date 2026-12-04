//! Shared CUDA KDA: 128 key/value channels, four conv taps, BF16 rows and FP32 state and sums.

const std = @import("std");
const cuda = @import("root.zig");

/// Key and value channels a head (kda.cuh DK, DV); zig/kda_header_host.zig holds these and taps to the header.
pub const dk = 128;
pub const dv = 128;
/// The conv window's taps (kda.cuh TAPS): three kept rows and the current one.
pub const taps = 4;
/// Windows of this many rows or more (prefill chunks) take the three-kernel chain (kda.WIDE_ROWS).
pub const wide_rows = 64;
/// L7b chunkwise WY KDA prefill (`tf_glm_kda_wy_c32_bf16_3t`): C=32 tokens/chunk, 512 threads, 95,872 B dynamic smem.
pub const wy_threads: u32 = 512;
pub const wy_smem: u32 = 95872;
/// W3-4 (L4c-Exact) batched multi-stream KDA decode (`tf_glm_kda_batch_chain`): up to 16 segments by value in cuda.Args.
pub const max_batch_segs: usize = 16;

pub const BatchSeg = extern struct {
    conv: u64 = 0,
    state_in: u64 = 0,
    state_out: u64 = 0,
    proj_dst: u64 = 0,
    k_save: u64 = 0,
    v_save: u64 = 0,
    g_save: u64 = 0,
    b_save: u64 = 0,
    row0: i32 = 0,
    rows: i32 = 0,
};

pub const BatchSegs = extern struct {
    seg: [max_batch_segs]BatchSeg = @splat(.{}),
};

comptime {
    std.debug.assert(@sizeOf(BatchSeg) == 72);
    std.debug.assert(@sizeOf(BatchSegs) == 1152);
}

pub const BatchCommon = struct {
    p: u64,
    p_stride: usize,
    b_off: usize,
    a: u64,
    a_stride: usize,
    g: u64,
    g_stride: usize,
    conv_w: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    eps: f32,
    lower: f32,
    heads: usize,
    out: u64,
};

/// A model's KDA shape against the one the kernels are built for, refused before anything is allocated or launched.
pub fn geometry(key_dim: usize, value_dim: usize, conv_taps: usize) error{KdaGeometry}!void {
    if (key_dim != dk or value_dim != dv or conv_taps != taps) return error.KdaGeometry;
}

/// glm_kda.cu's entries.
pub const Kernels = struct {
    chain: cuda.Function,
    replay: cuda.Function,
    replay_layers: cuda.Function,
    prep: cuda.Function,
    step: cuda.Function,
    out: cuda.Function,
    wy: ?cuda.Function = null,
    fused_prefill: ?cuda.Function = null,
    batch_chain: ?cuda.Function = null,
    pdl: bool, // dependent launches (each entry opens with glm_pdl::enter()); the loader's caller opts in

    pub fn load(m: cuda.Module) !Kernels {
        var k: Kernels = undefined;
        inline for (.{ "chain", "replay", "replay_layers", "prep", "step", "out" }) |name| @field(k, name) = try m.function("tf_glm_kda_" ++ name);
        k.wy = null;
        var wy_handle: cuda.abi.Function = null;
        if (m.d.api.cuModuleGetFunction(&wy_handle, m.handle, "tf_glm_kda_wy_c32_bf16_3t") == cuda.abi.success) {
            const wy_fn: cuda.Function = .{ .d = m.d, .handle = wy_handle };
            if (wy_fn.allowDynamicShared(wy_smem)) |_| {
                k.wy = wy_fn;
            } else |_| {}
        }
        k.fused_prefill = null;
        var fp_handle: cuda.abi.Function = null;
        if (m.d.api.cuModuleGetFunction(&fp_handle, m.handle, "tf_glm_kda_fused_prefill") == cuda.abi.success) {
            k.fused_prefill = .{ .d = m.d, .handle = fp_handle };
        }
        k.batch_chain = null;
        var bc_handle: cuda.abi.Function = null;
        if (m.d.api.cuModuleGetFunction(&bc_handle, m.handle, "tf_glm_kda_batch_chain") == cuda.abi.success) {
            k.batch_chain = .{ .d = m.d, .handle = bc_handle };
        }
        k.pdl = false;
        return k;
    }
};

/// One layer's chain inputs, `heads` heads: p rows [q|k|v|f_a|g_a|...] (beta at `b_off`), decay and gate rows, states.
pub const Chain = struct {
    p: u64,
    p_stride: usize,
    b_off: usize,
    a: u64,
    a_stride: usize,
    g: u64,
    g_stride: usize,
    conv_state: u64,
    conv_w: u64,
    state_in: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    eps: f32,
    lower: f32,
    heads: usize,
};

/// Where a chain writes: out bf16, state_out like state_in, and replay's rows: k fp32, v bf16, decay and beta fp32.
pub const Saves = struct { out: u64, state_out: u64, k: u64, v: u64, g: u64, b: u64 };

/// The three-kernel chain's scratch: q fp32 and the read-out bf16, [rows][heads][128] each.
pub const Wide = struct { q: u64, y: u64 };

/// kda.chain: `rows` rows through the fused kernel, or with `wide` through prep, step and out (WARPS 8, TR 16).
pub fn chain(ks: *const Kernels, stream: cuda.Stream, c: Chain, rows: usize, s: Saves, wide: ?Wide) !void {
    try validate(c, rows);
    const h: c_int = @intCast(c.heads);
    if (wide) |w| {
        const pdl = ks.pdl and rows < wide_rows; // a prompt chunk's chain launches plain: dependent, its first token comes later
        var a: cuda.Args = .{};
        a.add(h);
        a.add(c.p);
        a.add(@as(c_int, @intCast(c.p_stride)));
        a.add(@as(c_int, @intCast(c.b_off)));
        a.add(c.a);
        a.add(@as(c_int, @intCast(c.a_stride)));
        for ([_]u64{ c.conv_state, c.conv_w, c.a_log, c.dt_bias }) |v| a.add(v);
        a.add(c.lower);
        for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| a.add(v);
        const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = @intCast(c.heads) };
        try cuda.launch.launch(ks.prep, .{ .grid = grid, .block = .{ .x = 512 }, .pdl = pdl }, stream, &a);
        var b: cuda.Args = .{};
        b.add(h);
        for ([_]u64{ c.state_in, w.q, s.k, s.v, s.g, s.b }) |v| b.add(v);
        b.add(@as(c_int, @intCast(rows)));
        b.add(w.y);
        b.add(s.state_out);
        try cuda.launch.launch(ks.step, .{ .grid = .{ .x = @intCast(c.heads), .y = dv / 4 / 8 }, .block = .{ .x = 8 * 32 }, .pdl = pdl }, stream, &b);
        var o: cuda.Args = .{};
        o.add(h);
        o.add(w.y);
        o.add(c.g);
        o.add(@as(c_int, @intCast(c.g_stride)));
        o.add(c.norm_w);
        o.add(c.eps);
        o.add(s.out);
        return cuda.launch.launch(ks.out, .{ .grid = grid, .block = .{ .x = dv }, .pdl = pdl }, stream, &o);
    }
    var a: cuda.Args = .{};
    a.add(h);
    a.add(c.p);
    a.add(@as(c_int, @intCast(c.p_stride)));
    a.add(@as(c_int, @intCast(c.b_off)));
    a.add(c.a);
    a.add(@as(c_int, @intCast(c.a_stride)));
    a.add(c.g);
    a.add(@as(c_int, @intCast(c.g_stride)));
    for ([_]u64{ c.conv_state, c.conv_w, c.state_in, c.a_log, c.dt_bias, c.norm_w }) |v| a.add(v);
    a.add(c.eps);
    a.add(c.lower);
    a.add(@as(c_int, @intCast(rows)));
    for ([_]u64{ s.out, s.state_out, s.k, s.v, s.g, s.b }) |v| a.add(v);
    try cuda.launch.launch(ks.chain, .{ .grid = .{ .x = @intCast(c.heads) }, .block = .{ .x = 1024 }, .pdl = ks.pdl }, stream, &a);
}

/// Chunkwise WY KDA prefill (`tf_glm_kda_wy_c32_bf16_3t`): leaves `c.p` (for convShift) and `c.state_in` untouched.
pub fn wy(ks: *const Kernels, stream: cuda.Stream, c: Chain, rows: usize, out: u64, state_out: u64) !void {
    try validate(c, rows);
    const f = ks.wy orelse return error.FormatNotLoaded;
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(c.heads)));
    a.add(c.p);
    a.add(@as(c_int, @intCast(c.p_stride)));
    a.add(@as(c_int, @intCast(c.b_off)));
    a.add(c.a);
    a.add(@as(c_int, @intCast(c.a_stride)));
    a.add(c.g);
    a.add(@as(c_int, @intCast(c.g_stride)));
    for ([_]u64{ c.conv_state, c.conv_w, c.state_in, c.a_log, c.dt_bias, c.norm_w }) |v| a.add(v);
    a.add(c.eps);
    a.add(c.lower);
    a.add(@as(c_int, @intCast(rows)));
    a.add(out);
    a.add(state_out);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(c.heads) }, .block = .{ .x = wy_threads }, .shared = wy_smem, .pdl = false }, stream, &a);
}

/// W3-3 (L7b-Exact) bit-exact fused serial KDA prefill (`tf_glm_kda_fused_prefill`): leaves `c.p` and `c.state_in` untouched.
pub fn fusedPrefill(ks: *const Kernels, stream: cuda.Stream, c: Chain, rows: usize, out: u64, state_out: u64) !void {
    try validate(c, rows);
    const f = ks.fused_prefill orelse return error.FormatNotLoaded;
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(c.heads)));
    a.add(c.p);
    a.add(@as(c_int, @intCast(c.p_stride)));
    a.add(@as(c_int, @intCast(c.b_off)));
    a.add(c.a);
    a.add(@as(c_int, @intCast(c.a_stride)));
    a.add(c.g);
    a.add(@as(c_int, @intCast(c.g_stride)));
    for ([_]u64{ c.conv_state, c.conv_w, c.state_in, c.a_log, c.dt_bias, c.norm_w }) |v| a.add(v);
    a.add(c.eps);
    a.add(c.lower);
    a.add(@as(c_int, @intCast(rows)));
    a.add(out);
    a.add(state_out);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(c.heads) }, .block = .{ .x = 1024 }, .pdl = false }, stream, &a);
}

/// W3-4 (L4c-Exact) bit-exact batched multi-stream KDA decode (`tf_glm_kda_batch_chain`, grid=(H, 1, S), block=1024).
/// Packs up to 16 segment descriptors by value into `cuda.Args` (1,152 B + ~112 B <= 2,048 B) and writes `st.proj` in-kernel.
pub fn batchChain(ks: *const Kernels, stream: cuda.Stream, c: BatchCommon, segs: []const BatchSeg) !void {
    if (segs.len == 0 or segs.len > max_batch_segs) return error.KdaShape;
    const limit = std.math.maxInt(c_int);
    if (c.heads == 0 or c.heads > limit / (3 * dk)) return error.KdaShape;
    const n = c.heads * dk;
    if (c.p_stride > limit or c.a_stride > limit or c.g_stride > limit or c.b_off > limit) return error.KdaShape;
    if (c.b_off < 3 * n or c.b_off + c.heads > c.p_stride or c.a_stride < n or c.g_stride < n) return error.KdaShape;
    for (segs) |sg| if (sg.row0 < 0 or sg.rows <= 0) return error.KdaShape;
    const f = ks.batch_chain orelse return error.FormatNotLoaded;
    var packed_segs: BatchSegs = .{};
    @memcpy(packed_segs.seg[0..segs.len], segs);
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(c.heads)));
    a.add(c.p);
    a.add(@as(c_int, @intCast(c.p_stride)));
    a.add(@as(c_int, @intCast(c.b_off)));
    a.add(c.a);
    a.add(@as(c_int, @intCast(c.a_stride)));
    a.add(c.g);
    a.add(@as(c_int, @intCast(c.g_stride)));
    for ([_]u64{ c.conv_w, c.a_log, c.dt_bias, c.norm_w }) |v| a.add(v);
    a.add(c.eps);
    a.add(c.lower);
    a.add(c.out);
    a.add(packed_segs);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(c.heads), .y = 1, .z = @intCast(segs.len) }, .block = .{ .x = 1024 }, .pdl = ks.pdl }, stream, &a);
}

/// kda.replay: the state after the first `rows` saved rows, from state_in.
pub fn replay(ks: *const Kernels, stream: cuda.Stream, state_in: u64, k: u64, v: u64, g: u64, b: u64, rows: usize, heads: usize, state_out: u64) !void {
    if (heads == 0 or heads > std.math.maxInt(c_int) or rows > std.math.maxInt(c_int)) return error.KdaShape;
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(heads)));
    for ([_]u64{ state_in, k, v, g, b }) |x| a.add(x);
    a.add(@as(c_int, @intCast(rows)));
    a.add(state_out);
    try cuda.launch.launch(ks.replay, .{ .grid = .{ .x = @intCast(heads) }, .block = .{ .x = 1024 }, .pdl = ks.pdl }, stream, &a);
}

/// The fixed kernel envelope; strides are elements, never bytes. Refuse before narrowing or launching.
fn validate(c: Chain, rows: usize) !void {
    const limit = std.math.maxInt(c_int);
    if (c.heads == 0 or c.heads > limit / (3 * dk) or rows == 0 or rows > limit) return error.KdaShape;
    const n = c.heads * dk;
    if (c.p_stride > limit or c.a_stride > limit or c.g_stride > limit or c.b_off > limit) return error.KdaShape;
    if (c.b_off < 3 * n or c.b_off + c.heads > c.p_stride or c.a_stride < n or c.g_stride < n) return error.KdaShape;
}

/// Batched replay strides are FP32/BF16 elements as declared by the original kernel, not byte offsets.
pub const Replay = struct {
    state_in: u64,
    state_stride: usize,
    k: u64,
    v: u64,
    g: u64,
    b: u64,
    kv_stride: usize,
    b_stride: usize,
    state_out: u64,
};

/// Restore each layer after a rejected suffix, preserving the saved-row order and the original launch ABI.
pub fn replayLayers(ks: *const Kernels, stream: cuda.Stream, s: Replay, rows: usize, heads: usize, layers: usize) !void {
    if (heads == 0 or heads > std.math.maxInt(c_int) or rows > std.math.maxInt(c_int) or
        layers == 0 or layers > std.math.maxInt(u32) / heads) return error.KdaShape;
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(heads)));
    a.add(s.state_in);
    a.add(s.state_stride);
    for ([_]u64{ s.k, s.v, s.g, s.b }) |x| a.add(x);
    a.add(s.kv_stride);
    a.add(s.b_stride);
    a.add(@as(c_int, @intCast(rows)));
    a.add(s.state_out);
    try cuda.launch.launch(ks.replay_layers, .{ .grid = .{ .x = @intCast(layers * heads) }, .block = .{ .x = 1024 }, .pdl = ks.pdl }, stream, &a);
}

test {
    _ = @import("kda_test.zig");
}
