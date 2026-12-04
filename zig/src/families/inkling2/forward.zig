//! Inkling 2's decoder forward on one rank: streams' rows (prompt chunks or decode rows) to softcapped logits.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("shape.zig");
const kernels = @import("kernels.zig");
const ops = @import("ops.zig");
const experts = @import("experts.zig");
const modelopt = @import("modelopt.zig");
const weights = @import("pack_weights.zig");
const vision = @import("vision.zig");
const prompt_dense = @import("prompt_dense.zig");

const Buf = cuda.DeviceBuffer;

/// cuBLASLt BF16 (and Blackwell MXFP8) prompt projections: D[rows, n] = X[rows, k] . W[n, k]^T with fp32 accumulate.
pub const Bf16Prompt = struct {
    const workspace_bytes = 32 << 20;
    const GemmPlan = struct { m: usize, n: usize, k: usize, out: cuda.cublaslt.DataType, lin: cuda.cublaslt.Linear };
    pub const Mxfp8Buf = struct { q: u64, s: u64 };

    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    lt: cuda.cublaslt.Library,
    ws: Buf,
    plans: std.ArrayList(GemmPlan) = .empty,
    mxfp8_plans: std.ArrayList(GemmPlan) = .empty,
    x_q: ?Buf = null,
    x_s: ?Buf = null,
    mxfp8_on: bool = false,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver) !Bf16Prompt {
        var lt = try cuda.cublaslt.Library.open();
        errdefer lt.close();
        const ws = try Buf.alloc(d, workspace_bytes);
        const mxfp8_on = (try d.currentCapability() >= 120) and (try @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_MXFP8", true));
        return .{ .gpa = gpa, .d = d, .lt = lt, .ws = ws, .mxfp8_on = mxfp8_on };
    }

    pub fn deinit(p: *Bf16Prompt) void {
        for (p.plans.items) |*x| x.lin.deinit();
        p.plans.deinit(p.gpa);
        for (p.mxfp8_plans.items) |*x| x.lin.deinit();
        p.mxfp8_plans.deinit(p.gpa);
        if (p.x_q) |*b| b.free();
        if (p.x_s) |*b| b.free();
        p.ws.free();
        p.lt.close();
    }

    fn plan(p: *Bf16Prompt, m: usize, n: usize, k: usize, out: cuda.cublaslt.DataType) !*const cuda.cublaslt.Linear {
        for (p.plans.items) |*x| if (x.m == m and x.n == n and x.k == k and x.out == out) return &x.lin;
        var lin = try cuda.cublaslt.Linear.init(&p.lt, m, n, k, out, workspace_bytes);
        errdefer lin.deinit();
        try p.plans.append(p.gpa, .{ .m = m, .n = n, .k = k, .out = out, .lin = lin });
        return &p.plans.items[p.plans.items.len - 1].lin;
    }

    fn planMxfp8(p: *Bf16Prompt, m: usize, n: usize, k: usize) !*const cuda.cublaslt.Linear {
        for (p.mxfp8_plans.items) |*x| if (x.m == m and x.n == n and x.k == k and x.out == .bf16) return &x.lin;
        var lin = try cuda.cublaslt.Linear.initMxfp8(&p.lt, m, n, k, .bf16, workspace_bytes);
        errdefer lin.deinit();
        try p.mxfp8_plans.append(p.gpa, .{ .m = m, .n = n, .k = k, .out = .bf16, .lin = lin });
        return &p.mxfp8_plans.items[p.mxfp8_plans.items.len - 1].lin;
    }

    pub fn quantizeX(p: *Bf16Prompt, k_ops: *const ops.Kernels, s: cuda.Stream, x: u64, rows: usize, k: usize) !Mxfp8Buf {
        const q_bytes = std.mem.alignForward(usize, rows * k, 256);
        const s_bytes = std.mem.alignForward(usize, std.mem.alignForward(usize, rows, 128) * std.mem.alignForward(usize, k / 32, 4), 256);
        if (p.x_q == null or p.x_q.?.len < q_bytes) {
            if (p.x_q) |*old| old.free();
            p.x_q = try Buf.alloc(p.d, q_bytes);
        }
        if (p.x_s == null or p.x_s.?.len < s_bytes) {
            if (p.x_s) |*old| old.free();
            p.x_s = try Buf.alloc(p.d, s_bytes);
        }
        try ops.bf16ToMxfp8(k_ops, s, x, p.x_q.?.ptr, p.x_s.?.ptr, rows, k);
        return .{ .q = p.x_q.?.ptr, .s = p.x_s.?.ptr };
    }

    pub fn runMxfp8(p: *Bf16Prompt, s: cuda.Stream, rows: usize, n: usize, k: usize, x_q: u64, x_s: u64, w_q: u64, w_s: u64, y: u64) !void {
        const lin = try p.planMxfp8(rows, n, k);
        try lin.runMxfp8(x_q, x_s, w_q, w_s, y, p.ws.ptr, p.ws.len, s.handle);
    }

    pub fn run(p: *Bf16Prompt, s: cuda.Stream, w: weights.Bf16Linear, x: u64, rows: usize, y: u64, out_f32: bool) !void {
        const dt: cuda.cublaslt.DataType = if (out_f32) .f32 else .bf16;
        const lin = try p.plan(rows, w.n, w.k, dt);
        try lin.run(x, w.ptr, y, p.ws.ptr, p.ws.len, s.handle);
    }
};

/// TF_INKLING2_DENSE_FP8 prompt calls (16 rows and up, cuBLASLt): each layer's six 8-bit projections expanded to bf16
/// for the GEMMs, in two layer slots. Layer 0 expands on the main stream; while layer i runs, the side stream (idle in
/// a prompt call: its projections join the main stream from 16 rows) expands layer i + 1 into the other slot, after
/// layer i - 1's GEMMs read it, and layer i + 1 waits for it. Its cost lands beside the exchanges' waits.
pub const Q8Prompt = struct {
    slots: [2]Buf,
    ready: [2]cuda.Event,
    fork: cuda.Event,
    offs: [6]usize, // byte offsets of q, k, v, r, gate and o in a slot (pack_weights.q8_order)
    room: [6]usize, // bytes each holds: the widest layer's

    pub fn init(d: *const cuda.Driver, layers: []const weights.Layer) !Q8Prompt {
        var offs: [6]usize = undefined;
        var room: [6]usize = @splat(0);
        for (layers) |*l| inline for (weights.q8_order, 0..) |name, i| {
            const w = @field(l.attn, name).q8;
            room[i] = @max(room[i], std.mem.alignForward(usize, @as(usize, w.n) * w.k * 2, 256));
        };
        var total: usize = 0;
        for (&offs, room) |*o, r| {
            o.* = total;
            total += r;
        }
        var a = try Buf.alloc(d, total);
        errdefer a.free();
        var b = try Buf.alloc(d, total);
        errdefer b.free();
        var r0 = try cuda.Event.init(d, false);
        errdefer r0.deinit();
        var r1 = try cuda.Event.init(d, false);
        errdefer r1.deinit();
        return .{ .slots = .{ a, b }, .ready = .{ r0, r1 }, .fork = try cuda.Event.init(d, false), .offs = offs, .room = room };
    }

    pub fn deinit(q: *Q8Prompt) void {
        q.fork.deinit();
        for (&q.ready) |*e| e.deinit();
        for (&q.slots) |*b| b.free();
    }

    /// Layer `l`'s projections expanded into slot `slot` on `s` (q/r/gate and optionally o to MXFP8 when enabled).
    fn expand(q: *const Q8Prompt, k: *const ops.Kernels, s: cuda.Stream, l: *const weights.Layer, slot: usize, mxfp8_qg: bool, mxfp8_o: bool) !void {
        inline for (weights.q8_order, 0..) |name, i| {
            const w = @field(l.attn, name).q8;
            const dst = q.slots[slot].ptr + q.offs[i];
            if ((mxfp8_qg and (i == 0 or i == 3 or i == 4)) or (mxfp8_o and i == 5)) {
                try ops.q8ToMxfp8(k, s, w, dst, dst + std.mem.alignForward(usize, @as(usize, w.n) * w.k, 256));
            } else {
                std.debug.assert(@as(usize, w.n) * w.k * 2 <= q.room[i]);
                try ops.q8Expand(k, s, w, dst);
            }
        }
    }

    /// Where slot `slot` holds projection `i` (pack_weights.q8_order).
    fn at(q: *const Q8Prompt, slot: usize, i: usize) u64 {
        return q.slots[slot].ptr + q.offs[i];
    }

    fn scaleAt(q: *const Q8Prompt, slot: usize, i: usize, w: ops.Q8Linear) u64 {
        return q.slots[slot].ptr + q.offs[i] + std.mem.alignForward(usize, @as(usize, w.n) * w.k, 256);
    }
};

/// The kernels a forward launches: dense and grouped EXL3 or ModelOpt, the family's attention and glue.
pub const Modules = struct {
    dense: cuda.exl3.Dense,
    experts: experts.Kernels,
    moe_modelopt: ?modelopt.Kernels = null,
    attn: kernels.Kernels,
    ops: ops.Kernels,
    side: Side,
    prompt: ?prompt_dense.Prompt = null, // prompt rows' EXL3 dense projections (Engine.init sets it once the weights load)
    bf16_gemm: ?Bf16Prompt = null, // prompt rows' BF16 dense projections via cuBLASLt
    q8_prompt: ?Q8Prompt = null, // TF_INKLING2_DENSE_FP8 with cuBLASLt: prompt calls' bf16 expansions, two layers
    mtp: Mtp,
    launches: Launches = .{},

    pub fn load(d: *const cuda.Driver) !Modules {
        var dense = try cuda.exl3.Dense.load(d);
        errdefer dense.unload();
        var ex = try experts.Kernels.load(d);
        errdefer ex.unload();
        var attn = try kernels.Kernels.load(d);
        errdefer attn.unload();
        var o = try ops.Kernels.load(d);
        errdefer o.unload();
        var mtp = try Mtp.load(d);
        errdefer mtp.mod.unload();
        const lp = try Launches.read(d);
        o.pdl = lp.pdl;
        attn.pdl = lp.pdl;
        ex.pdl = lp.pdl;
        return .{ .dense = dense, .experts = ex, .attn = attn, .ops = o, .side = try Side.init(d), .mtp = mtp, .launches = lp };
    }

    pub fn deinit(m: *Modules) void {
        if (m.q8_prompt) |*q| q.deinit();
        if (m.bf16_gemm) |*g| g.deinit();
        if (m.prompt) |*p| p.deinit();
        if (m.moe_modelopt) |*mo| mo.unload();
        m.side.deinit();
        m.mtp.mod.unload();
        m.ops.unload();
        m.attn.unload();
        m.experts.unload();
        m.dense.unload();
    }
};

/// The decode launches' policy, read once at load (sm_90 up for both):
/// - TF_INKLING2_PDL (default 1): mix, rowdot, q8dot, route, conv (ops), prep_conv, rel_table, attn{,_db}, merge
///   (attention) and tf_exl3_grouped_dec_1 launch as programmatic dependent launches. Each opens with
///   griddepcontrol.wait then launch_dependents (common/pdl.cuh), so it starts beside the grid before and reads and
///   writes exactly as a plain launch: the same bits. The RoCE gathers, copies, cuBLASLt and every other kernel stay
///   plain launches.
/// - TF_INKLING2_L2_PREFETCH (default 0): decode calls prefetch the next layer's 8-bit q codes into L2 from the side
///   stream after each layer's experts (beside the experts' exchange, the conv and the next mix), at most half the L2.
/// - TF_INKLING2_L2_STAGE (default 0): decode calls stage each layer's 8-bit o (beside prep and attention) and its
///   router (beside the exchange, conv and mlp mix) into L2 from the side stream: hints only, the same bits.
pub const Launches = struct {
    pdl: bool = false,
    l2_prefetch: usize = 0, // bytes a layer's q prefetch takes at most (0: off)
    l2_stage: bool = false, // TF_INKLING2_L2_STAGE: decode calls stage o and the router into L2 from the side stream
    l2: usize = 0, // the device's L2 bytes
    persisting_l2: usize = 0, // its most L2 set-aside for persisting lines (logged; the prefetch sets none aside)

    fn read(d: *const cuda.Driver) !Launches {
        const env = @import("sys").environment;
        var dev: cuda.abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        const attr = struct {
            fn f(dd: *const cuda.Driver, dv: cuda.abi.Device, a: cuda.abi.DeviceAttribute) usize {
                var v: c_int = 0;
                dd.check(dd.api.cuDeviceGetAttribute(&v, a, dv), "cuDeviceGetAttribute") catch return 0; // unknown: 0
                return @intCast(@max(v, 0));
            }
        }.f;
        const sm90 = attr(d, dev, .compute_capability_major) >= 9;
        const l2 = attr(d, dev, .l2_cache_size);
        const l2_stage = sm90 and try env.read(bool, "TF_INKLING2_L2_STAGE", false);
        const pf = !l2_stage and sm90 and try env.read(bool, "TF_INKLING2_L2_PREFETCH", false);
        return .{
            .pdl = sm90 and try env.read(bool, "TF_INKLING2_PDL", true),
            .l2_prefetch = if (pf) l2 / 2 else 0,
            .l2_stage = l2_stage,
            .l2 = l2,
            .persisting_l2 = attr(d, dev, .max_persisting_l2_cache_size),
        };
    }
};

/// mtp.cu's target-side kernels: a tapped layer's rows into the drafter's features, a slot's conv states backed up.
pub const Mtp = struct {
    mod: cuda.Module,
    tap: cuda.Function,
    backup: cuda.Function,

    fn load(d: *const cuda.Driver) !Mtp {
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_mtp);
        errdefer mod.unload();
        return .{ .mod = mod, .tap = try mod.function("tf_ink2s_tap"), .backup = try mod.function("tf_ink2s_conv_backup") };
    }
};

/// The layers whose input rows DSpark reads (mtp_config target_layer_ids), in its features' order; `layers` (48)
/// names the final normed row, the one the head reads (HF's last hidden state).
pub const tap_layers = [_]u32{ 5, 11, 17, 23, 29, 35, 41, 48 };

/// Bytes of one tapped row: every tap of one position, bf16.
pub fn tapRowBytes(c: *const cfg.Config) usize {
    return tap_layers.len * @as(usize, c.hidden) * 2;
}

/// Where a call writes its rows' taps: bf16 [rows][taps][hidden] from row `row0` of `buf`.
pub const Taps = struct { buf: u64, row0: usize = 0, prenorm48: bool = false, shift: bool = false };

/// The tap a layer's input rows fill (null: none): tap j is layer tap_layers[j]'s input, or its output (`shift`).
fn tapAt(t: Taps, i: usize) ?usize {
    for (tap_layers[0 .. tap_layers.len - 1], 0..) |l, j| if (l + @intFromBool(t.shift) == i) return j;
    return null;
}

/// Each conv site's input a row (fp32), kept by a decode call so a cut window rolls its states back (ops.rewind):
/// site (layer, j) holds `rows` rows of C (kv * 128 for k and v, hidden after attention and the MLP).
pub const Hist = struct {
    base: u64,
    rows: usize,
    kvw: usize,
    hidden: usize,

    pub fn layerBytes(h: Hist) usize {
        return h.rows * (2 * h.kvw + 2 * h.hidden) * 4;
    }

    /// Byte offset of site j (k, v, attention, MLP) of layer i.
    pub fn offset(h: Hist, i: usize, j: usize) usize {
        const within = if (j < 2) j * h.rows * h.kvw * 4 else 2 * h.rows * h.kvw * 4 + (j - 2) * h.rows * h.hidden * 4;
        return i * h.layerBytes() + within;
    }

    pub fn width(h: Hist, j: usize) usize {
        return if (j < 2) h.kvw else h.hidden;
    }
};

/// A layer's narrow projections (r, k, v, row dots) run here beside q and the gate, on their own EXL3 scratch.
pub const Side = struct {
    stream: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,
    dense: cuda.exl3.Dense,
    // TF_INKLING2_MOE_HALF / TF_INKLING2_ASYNC_ROCE: high-priority side stream for overlapped RoCE wait_reduce
    // (leaves SMs free for concurrent main-stream compute while ensuring sub-us wake on RDMA completion).
    hi: ?cuda.Stream = null,
    roce_stage: cuda.Event,
    roce_done: cuda.Event,
    band0_done: cuda.Event,
    roce0_done: cuda.Event,

    fn init(d: *const cuda.Driver) !Side {
        var st = try cuda.Stream.init(d, true);
        errdefer st.deinit();
        const env = @import("sys").environment;
        const need_hi = (try env.read(bool, "TF_INKLING2_MOE_HALF", false)) or (try env.read(bool, "TF_INKLING2_ASYNC_ROCE", true));
        var hi: ?cuda.Stream = if (need_hi) try cuda.Stream.initPriority(d, .highest) else null;
        errdefer if (hi) |*h| h.deinit();
        var fork = try cuda.Event.init(d, false);
        errdefer fork.deinit();
        var join = try cuda.Event.init(d, false);
        errdefer join.deinit();
        var roce_stage = try cuda.Event.init(d, false);
        errdefer roce_stage.deinit();
        var roce_done = try cuda.Event.init(d, false);
        errdefer roce_done.deinit();
        var band0_done = try cuda.Event.init(d, false);
        errdefer band0_done.deinit();
        var roce0_done = try cuda.Event.init(d, false);
        errdefer roce0_done.deinit();
        return .{ .stream = st, .fork = fork, .join = join, .dense = try cuda.exl3.Dense.load(d), .hi = hi, .roce_stage = roce_stage, .roce_done = roce_done, .band0_done = band0_done, .roce0_done = roce0_done };
    }

    fn deinit(x: *Side) void {
        x.roce0_done.deinit();
        x.band0_done.deinit();
        x.roce_done.deinit();
        x.roce_stage.deinit();
        if (x.hi) |*h| h.deinit();
        x.dense.unload();
        x.join.deinit();
        x.fork.deinit();
        x.stream.deinit();
    }
};

/// The geometry a stream's caches and a call's scratch are sized for.
pub const Shape = struct {
    rows: usize, // most rows a call takes
    context: usize, // most positions a stream reaches
    heads: usize, // the rank's query heads
    kv: usize, // the rank's key heads
    ring_rows: usize = 0, // rows a call may write into a sliding ring (0: rows)
    logit_rows: usize = 0, // rows of logits a call keeps (0: rows); 1 for prompt chunks, whose head is their last row's
    kv8: bool = false, // --kv-cache fp8: e4m3 codes + fp32 scales
    kv4: bool = false, // --kv-cache int4: H-rotated int4 codes + fp16 scales a 32-dim group (inkling2/kv4.cuh)

    pub fn sliding(s: Shape, c: *const cfg.Config) kernels.Layer {
        return kernels.Layer.sliding(c.window, @intCast(if (s.ring_rows > 0) s.ring_rows else s.rows));
    }

    pub fn global(s: Shape) kernels.Layer {
        return kernels.Layer.global(@intCast(s.context));
    }

    fn layer(s: Shape, c: *const cfg.Config, i: usize) kernels.Layer {
        return if (c.layer[i] == .sliding) s.sliding(c) else s.global();
    }
};

/// Partials a (row, head) needs for a call whose rows reach `last_pos`: a sliding window's, or the global chunks'.
pub fn stride(c: *const cfg.Config, last_pos: usize) u32 {
    const sl = kernels.Layer.sliding(c.window, 1);
    return @max(kernels.slotsFor(sl, 1), kernels.chunks(last_pos, kernels.global_chunk));
}

pub const page_tokens: usize = 1024;

/// Total pooled global KV tokens shared across all slots when KV_DTYPE=int4 (0: legacy contiguous per-slot global KV).
pub fn globalPoolTokens() usize {
    return @import("sys").environment.read(u32, "TF_INKLING2_GLOBAL_POOL_TOKENS", 0) catch 0;
}

/// Bytes of one cache slot of a stream: K and V rings a layer plus four conv states (the per-stream cost).
pub fn slotBytes(c: *const cfg.Config, s: Shape) u64 {
    const pool = if (s.kv4) globalPoolTokens() else 0;
    var total: u64 = 0;
    for (0..c.layers) |i| {
        const l = s.layer(c, i);
        if (pool > 0 and c.layer[i] == .global) {
            // Amortize the fixed pooled global KV across 4 concurrent streams for admission accounting.
            const pool_pages = (pool + page_tokens - 1) / page_tokens;
            const pool_ring = pool_pages * page_tokens;
            const per_rank_global = 2 * @as(u64, pool_ring) * s.kv * (kernels.code4_bytes + kernels.scale4_bytes);
            total += per_rank_global / 4;
        } else {
            total += 2 * @as(u64, if (s.kv4) l.cacheBytes4(s.kv) else if (s.kv8) l.cacheBytes8(s.kv) else l.cacheBytes(s.kv));
        }
        total += 2 * 3 * @as(u64, s.kv) * c.head_dim * 4 + 2 * 3 * @as(u64, c.hidden) * 4;
    }
    return total;
}

fn alloc(d: *const cuda.Driver, list: *std.ArrayList(Buf), gpa: std.mem.Allocator, bytes: usize) !u64 {
    var b = try Buf.alloc(d, @max(bytes, 256));
    errdefer b.free();
    try b.fill8(0, null);
    try list.append(gpa, b);
    return b.ptr;
}

/// TF_INKLING2_MIX_PRE: block j is made at layer j * block_layers (the boundary layers, in order) and never changes,
/// so tf_ink2_mix_pre makes its rows' rr and their scores against every later mix query once, in consumer order: the
/// boundary layer's MLP mix, then each later layer's attention mix (its nq queries) and MLP mix, then the final mix.
/// Each wide mix then reads them through its own device MixPre (tf_ink2_mix_rows_pre). Scratch: fp32 [rows][1 + Q_j]
/// a block (~9 MB at 4,096 rows), the query pointers and 97 MixPre records.
pub const MixPlan = struct {
    qs: [ops.max_blocks]u64 = @splat(0), // block j's query pointer list (device u64 [nq[j]])
    nq: [ops.max_blocks]usize = @splat(0),
    store: [ops.max_blocks]u64 = @splat(0), // block j's fp32 [rows][1 + nq[j]]
    table: u64 = 0, // device MixPre [layers][2] (attention, MLP), then the final mix's
    layers: usize = 0,
    blocks: usize = 0, // blocks the layers make

    fn init(b: *Buffers, d: *const cuda.Driver, w: *const weights.Weights, rows: usize) !MixPlan {
        const c = &w.config;
        const nl = w.layers.len;
        const bl: usize = c.block_layers;
        var plan: MixPlan = .{ .layers = nl };
        const gpa = b.gpa;
        var ptrs: std.ArrayList(u64) = .empty;
        defer ptrs.deinit(gpa);
        var tab = try gpa.alloc(ops.MixPre, 2 * nl + 1);
        defer gpa.free(tab);
        @memset(tab, .{});
        const h: usize = c.hidden;
        var j: usize = 0;
        while (j * bl < nl) : (j += 1) {
            if (j == ops.max_blocks) return error.Inkling2Blocks;
            const lb = j * bl; // the boundary layer that makes block j
            ptrs.clearRetainingCapacity();
            // consumer order; each consumer's MixPre entry j points at its first query's slot
            tab[2 * lb + 1].slot[j] = @intCast(ptrs.items.len);
            try ptrs.append(gpa, w.layers[lb].mlp_query);
            for (lb + 1..nl) |l| {
                const ly = &w.layers[l];
                if (ly.attn_query != 0) {
                    tab[2 * l].slot[j] = @intCast(ptrs.items.len);
                    for (0..ly.nq) |q| try ptrs.append(gpa, ly.attn_query + q * h * 4);
                }
                tab[2 * l + 1].slot[j] = @intCast(ptrs.items.len);
                try ptrs.append(gpa, ly.mlp_query);
            }
            if (w.out_query != 0) {
                tab[2 * nl].slot[j] = @intCast(ptrs.items.len);
                try ptrs.append(gpa, w.out_query);
            }
            const nq = ptrs.items.len;
            plan.nq[j] = nq;
            plan.qs[j] = try alloc(d, &b.bufs, gpa, nq * 8);
            const qv: Buf = .{ .d = d, .ptr = plan.qs[j], .len = nq * 8, .borrowed = true };
            try qv.upload(0, std.mem.sliceAsBytes(ptrs.items));
            plan.store[j] = try alloc(d, &b.bufs, gpa, rows * (1 + nq) * 4);
            for (tab) |*e| {
                e.p[j] = plan.store[j];
                e.stride[j] = @intCast(1 + nq);
            }
        }
        plan.blocks = j;
        plan.table = try alloc(d, &b.bufs, gpa, tab.len * @sizeOf(ops.MixPre));
        const tv: Buf = .{ .d = d, .ptr = plan.table, .len = tab.len * @sizeOf(ops.MixPre), .borrowed = true };
        try tv.upload(0, std.mem.sliceAsBytes(tab));
        return plan;
    }

    /// The device MixPre of layer `l`'s attention (kind 0) or MLP (kind 1) mix, or the final mix (l = layers).
    fn at(p: MixPlan, l: usize, kind: usize) u64 {
        const i = if (l == p.layers) 2 * l else 2 * l + kind;
        return p.table + i * @sizeOf(ops.MixPre);
    }
};

/// `slots` streams' caches and conv states: K and V rings a layer, the last three inputs of each short convolution.
pub const State = struct {
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(Buf) = .empty,
    kc: []u64 = &.{},
    vc: []u64 = &.{},
    ks: []u64 = &.{},
    vs: []u64 = &.{},
    conv: [][4]u64 = &.{}, // k, v (fp32 [slots][3][kv * 128]) and attention, MLP (fp32 [slots][3][hidden]) a layer
    pos: []usize = &.{}, // positions each slot's caches hold
    ring: [2]usize = .{ 0, 0 }, // sliding and global ring slots a key head
    kv: usize = 0,
    kv8: bool = false,
    kv4: bool = false,
    // Paged global int4 KV pool (TF_INKLING2_GLOBAL_POOL_TOKENS > 0): 1024-token pages shared across all slots.
    pool_pages: usize = 0,
    max_pages: usize = 0,
    slots: usize = 0,
    kv_share: bool = false, // TF_INKLING2_KV_SHARE (default 1 when paged): detached CoW refcounted prefix sharing
    page_table_host: []i32 = &.{},
    page_table_dev: ?Buf = null,
    page_refs: []u32 = &.{}, // refcount per physical page (0 = free, 1 = exclusive, >= 2 = shared read-only CoW)
    free_pages: usize = 0,
    page_table_dirty: bool = false,
    slot_active: []bool = &.{},
    layer_global: []bool = &.{},

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, c: *const cfg.Config, s: Shape, slots: usize) !State {
        var st: State = .{ .gpa = gpa, .kv = s.kv, .kv8 = s.kv8 and !s.kv4, .kv4 = s.kv4, .slots = slots };
        errdefer st.deinit();
        st.kc = try gpa.alloc(u64, c.layers);
        st.vc = try gpa.alloc(u64, c.layers);
        st.ks = try gpa.alloc(u64, c.layers);
        st.vs = try gpa.alloc(u64, c.layers);
        st.layer_global = try gpa.alloc(bool, c.layers);
        @memset(st.ks, 0);
        @memset(st.vs, 0);
        st.conv = try gpa.alloc([4]u64, c.layers);
        st.pos = try gpa.alloc(usize, slots);
        @memset(st.pos, 0);
        st.ring = .{ s.sliding(c).ring, s.global().ring };
        const pool_toks = if (s.kv4) globalPoolTokens() else 0;
        if (pool_toks > 0) {
            st.pool_pages = (pool_toks + page_tokens - 1) / page_tokens;
            st.max_pages = (st.ring[1] + page_tokens - 1) / page_tokens;
            st.kv_share = try @import("sys").environment.read(bool, "TF_INKLING2_KV_SHARE", true);
            st.page_table_host = try gpa.alloc(i32, slots * st.max_pages);
            @memset(st.page_table_host, -1);
            st.page_table_dev = try Buf.alloc(d, slots * st.max_pages * 4);
            try st.page_table_dev.?.upload(0, std.mem.sliceAsBytes(st.page_table_host));
            st.page_refs = try gpa.alloc(u32, st.pool_pages);
            @memset(st.page_refs, 0);
            st.free_pages = st.pool_pages;
            st.slot_active = try gpa.alloc(bool, slots);
            @memset(st.slot_active, false);
            std.log.info("inkling2: paged global int4 KV pool: {d} tokens ({d} pages x {d}) shared across {d} slots (max {d} pages/slot, TF_INKLING2_KV_SHARE={d})", .{ st.pool_pages * page_tokens, st.pool_pages, page_tokens, slots, st.max_pages, @intFromBool(st.kv_share) });
        }
        for (0..c.layers) |i| {
            const l = s.layer(c, i);
            const is_g = c.layer[i] == .global;
            st.layer_global[i] = is_g;
            if (s.kv4) {
                const tokens_total = if (is_g and st.pool_pages > 0) st.pool_pages * page_tokens else slots * @as(usize, l.ring);
                const cb = tokens_total * s.kv * kernels.code4_bytes;
                const sb = tokens_total * s.kv * kernels.scale4_bytes;
                st.kc[i] = try alloc(d, &st.bufs, gpa, cb);
                st.vc[i] = try alloc(d, &st.bufs, gpa, cb);
                st.ks[i] = try alloc(d, &st.bufs, gpa, sb);
                st.vs[i] = try alloc(d, &st.bufs, gpa, sb);
            } else if (s.kv8) {
                const cb = @as(usize, l.ring) * s.kv * kernels.head_dim;
                const sb = @as(usize, l.ring) * s.kv * 4;
                st.kc[i] = try alloc(d, &st.bufs, gpa, slots * cb);
                st.vc[i] = try alloc(d, &st.bufs, gpa, slots * cb);
                st.ks[i] = try alloc(d, &st.bufs, gpa, slots * sb);
                st.vs[i] = try alloc(d, &st.bufs, gpa, slots * sb);
            } else {
                st.kc[i] = try alloc(d, &st.bufs, gpa, slots * l.cacheBytes(s.kv));
                st.vc[i] = try alloc(d, &st.bufs, gpa, slots * l.cacheBytes(s.kv));
            }
            for (0..2) |j| st.conv[i][j] = try alloc(d, &st.bufs, gpa, slots * 3 * s.kv * c.head_dim * 4);
            for (2..4) |j| st.conv[i][j] = try alloc(d, &st.bufs, gpa, slots * 3 * @as(usize, c.hidden) * 4);
        }
        return st;
    }

    /// Bytes of one physical global int4 KV page (K or V codes) per layer on this rank.
    pub fn pageCodeBytes(st: *const State) usize {
        return st.kv * page_tokens * kernels.code4_bytes;
    }

    /// Bytes of one physical global int4 KV page (K or V fp16 group scales) per layer on this rank.
    pub fn pageScaleBytes(st: *const State) usize {
        return st.kv * page_tokens * kernels.scale4_bytes;
    }

    /// Increment refcounts for a slice of already-live physical pages (deterministic across all TP ranks).
    pub fn retainPages(st: *State, pages: []const u32) void {
        if (st.pool_pages == 0) return;
        for (pages) |p| {
            std.debug.assert(p < st.pool_pages and st.page_refs[p] > 0);
            st.page_refs[p] += 1;
        }
    }

    /// Decrement refcounts for a slice of physical pages, returning any that reach 0 to `free_pages`.
    pub fn releasePages(st: *State, pages: []const u32) void {
        if (st.pool_pages == 0) return;
        for (pages) |p| {
            std.debug.assert(p < st.pool_pages and st.page_refs[p] > 0);
            st.page_refs[p] -= 1;
            if (st.page_refs[p] == 0) st.free_pages += 1;
        }
    }

    /// Copy the first `ceil(at / page_tokens)` physical page IDs of `slot` into `out`.
    pub fn slotPages(st: *const State, slot: usize, at: usize, out: []u32) !void {
        const want = (at + page_tokens - 1) / page_tokens;
        if (out.len != want or slot >= st.slots or want > st.max_pages) return error.BadKeep;
        const row = st.page_table_host[slot * st.max_pages ..][0..st.max_pages];
        for (0..want) |p| {
            if (row[p] < 0) return error.BadKeep;
            const phys: usize = @intCast(row[p]);
            if (phys >= st.pool_pages or st.page_refs[phys] == 0) return error.BadKeep;
            out[p] = @intCast(phys);
        }
    }

    /// Map a detached snapshot's refcounted global pages into `slot` (order protects pages shared by both old and new).
    pub fn mapSlotPages(st: *State, slot: usize, pages: []const u32) void {
        if (st.pool_pages == 0) return;
        std.debug.assert(slot < st.slots and pages.len <= st.max_pages);
        st.retainPages(pages);
        st.freeSlotPages(slot);
        const row = st.page_table_host[slot * st.max_pages ..][0..st.max_pages];
        for (pages, 0..) |phys, p| row[p] = @intCast(phys);
        st.slot_active[slot] = true;
        st.page_table_dirty = true;
    }

    /// Async D2D copy of one physical global int4 KV page across every global layer on this rank (0-ULP CoW).
    pub fn copyPage(st: *const State, d: *const cuda.Driver, stream: cuda.Stream, dst_phys: usize, src_phys: usize) !void {
        std.debug.assert(dst_phys < st.pool_pages and src_phys < st.pool_pages and dst_phys != src_phys);
        const cb = st.pageCodeBytes();
        const sb = st.pageScaleBytes();
        for (st.layer_global, 0..) |is_g, i| {
            if (!is_g) continue;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(st.kc[i] + dst_phys * cb, st.kc[i] + src_phys * cb, cb, stream.handle), "cuMemcpyDtoDAsync");
            try d.check(d.api.cuMemcpyDtoDAsync_v2(st.vc[i] + dst_phys * cb, st.vc[i] + src_phys * cb, cb, stream.handle), "cuMemcpyDtoDAsync");
            try d.check(d.api.cuMemcpyDtoDAsync_v2(st.ks[i] + dst_phys * sb, st.ks[i] + src_phys * sb, sb, stream.handle), "cuMemcpyDtoDAsync");
            try d.check(d.api.cuMemcpyDtoDAsync_v2(st.vs[i] + dst_phys * sb, st.vs[i] + src_phys * sb, sb, stream.handle), "cuMemcpyDtoDAsync");
        }
    }

    /// Deterministically allocate the lowest-index free physical page (`page_refs[phys] == 0`).
    fn allocFreePage(st: *State, next_free: *usize) usize {
        while (next_free.* < st.pool_pages and st.page_refs[next_free.*] != 0) : (next_free.* += 1) {}
        std.debug.assert(next_free.* < st.pool_pages);
        const phys = next_free.*;
        st.page_refs[phys] = 1;
        st.free_pages -= 1;
        next_free.* += 1;
        return phys;
    }

    fn countNeededPages(st: *const State, row: []const i32, first_write_page: usize, want: usize) usize {
        var need: usize = 0;
        for (0..want) |p| {
            if (row[p] < 0) {
                need += 1;
            } else if (st.kv_share and p >= first_write_page and st.page_refs[@intCast(row[p])] >= 2) {
                need += 1;
            }
        }
        return need;
    }

    /// Ensure `slot` has mapped pages up to `needed_tokens` AND exclusive (`refcount == 1`) writable pages from
    /// `write_from` onward. Shared pages (`refcount >= 2`) before `write_from` remain strictly read-only; any
    /// shared page touched at or past `write_from` triggers CoW (D2D copy of the single partial tail page when
    /// `write_from % page_tokens != 0`). Deterministic across all TP ranks.
    pub fn ensureWritablePages(st: *State, d: *const cuda.Driver, stream: cuda.Stream, slot: usize, write_from: usize, needed_tokens: usize, kept_store: anytype) !void {
        if (st.pool_pages == 0) return;
        const want = @min(st.max_pages, (needed_tokens + page_tokens - 1) / page_tokens);
        const first_write_page = @min(want, write_from / page_tokens);
        const row = st.page_table_host[slot * st.max_pages ..][0..st.max_pages];
        while (true) {
            const need = st.countNeededPages(row, first_write_page, want);
            if (need == 0) return;
            if (need <= st.free_pages) break;
            if (st.kv_share) {
                if (!kept_store.evictLru(st, stream)) return error.ContextFull;
            } else {
                const before = st.free_pages;
                for (0..st.slots) |other| {
                    if (other == slot or st.slot_active[other]) continue;
                    kept_store.overwrite(other, 0);
                    st.freeSlotPages(other);
                    if (st.free_pages >= need) break;
                }
                if (st.free_pages == before) return error.ContextFull;
            }
        }
        var next_free: usize = 0;
        for (0..want) |p| {
            if (row[p] < 0) {
                const phys = st.allocFreePage(&next_free);
                row[p] = @intCast(phys);
                st.page_table_dirty = true;
            } else if (st.kv_share and p >= first_write_page) {
                const old_phys: usize = @intCast(row[p]);
                if (st.page_refs[old_phys] >= 2) {
                    const new_phys = st.allocFreePage(&next_free);
                    errdefer {
                        st.page_refs[new_phys] = 0;
                        st.free_pages += 1;
                    }
                    // Preserve prefix tokens [p * page_tokens .. write_from) on a partial tail page.
                    if (p == first_write_page and (write_from % page_tokens) != 0) {
                        try st.copyPage(d, stream, new_phys, old_phys);
                    }
                    st.page_refs[old_phys] -= 1;
                    std.debug.assert(st.page_refs[old_phys] >= 1);
                    row[p] = @intCast(new_phys);
                    st.page_table_dirty = true;
                }
            }
        }
    }

    pub fn freeSlotPages(st: *State, slot: usize) void {
        if (st.pool_pages == 0) return;
        const row = st.page_table_host[slot * st.max_pages ..][0..st.max_pages];
        var freed = false;
        for (row) |*entry| {
            if (entry.* >= 0) {
                const phys: usize = @intCast(entry.*);
                std.debug.assert(phys < st.pool_pages and st.page_refs[phys] > 0);
                st.page_refs[phys] -= 1;
                if (st.page_refs[phys] == 0) st.free_pages += 1;
                entry.* = -1;
                freed = true;
            }
        }
        if (freed) st.page_table_dirty = true;
    }

    pub fn syncPageTable(st: *State, stream: cuda.Stream) !void {
        if (st.pool_pages == 0 or !st.page_table_dirty) return;
        try st.page_table_dev.?.uploadAsync(0, std.mem.sliceAsBytes(st.page_table_host), stream.handle);
        st.page_table_dirty = false;
    }

    pub fn cache(st: *const State, i: usize) kernels.Cache {
        const paged = st.pool_pages > 0 and st.layer_global[i];
        return .{
            .k = st.kc[i],
            .v = st.vc[i],
            .ks = st.ks[i],
            .vs = st.vs[i],
            .int4 = st.kv4,
            .page_table = if (paged) st.page_table_dev.?.ptr else 0,
            .max_pages = if (paged) @intCast(st.max_pages) else 0,
        };
    }

    /// Back to empty streams: caches and conv states zeroed.
    pub fn reset(st: *State) !void {
        for (st.bufs.items) |b| try b.fill8(0, null);
        @memset(st.pos, 0);
        if (st.pool_pages > 0) {
            @memset(st.page_table_host, -1);
            @memset(st.page_refs, 0);
            @memset(st.slot_active, false);
            st.free_pages = st.pool_pages;
            try st.page_table_dev.?.upload(0, std.mem.sliceAsBytes(st.page_table_host));
            st.page_table_dirty = false;
        }
    }

    /// One slot's conv states zeroed on `s` (a fresh pass; its rings are only read at positions it writes).
    pub fn clearSlot(st: *State, c: *const cfg.Config, d: *const cuda.Driver, slot: usize, s: cuda.Stream) !void {
        for (st.conv) |cv| for (cv, 0..) |base, j| {
            const n = 3 * (if (j < 2) st.kv * c.head_dim else @as(usize, c.hidden)) * 4;
            const view: Buf = .{ .d = d, .ptr = base + slot * n, .len = n, .borrowed = true };
            try view.fill8(0, s.handle);
        };
        st.pos[slot] = 0;
        st.freeSlotPages(slot);
        if (st.pool_pages > 0) st.slot_active[slot] = true;
    }

    pub fn deinit(st: *State) void {
        if (st.page_table_dev) |*b| b.free();
        if (st.page_table_host.len > 0) st.gpa.free(st.page_table_host);
        if (st.page_refs.len > 0) st.gpa.free(st.page_refs);
        if (st.slot_active.len > 0) st.gpa.free(st.slot_active);
        if (st.layer_global.len > 0) st.gpa.free(st.layer_global);
        for (st.bufs.items) |*b| b.free();
        st.bufs.deinit(st.gpa);
        st.gpa.free(st.kc);
        st.gpa.free(st.vc);
        st.gpa.free(st.ks);
        st.gpa.free(st.vs);
        st.gpa.free(st.conv);
        st.gpa.free(st.pos);
    }
};

/// Rows an experts call takes (ModelOpt's kernels, and EXL3 layers not all on the tiled prompt kernels); EXL3 calls
/// whose layers all are take a whole prompt pass (TF_INKLING2_PROMPT_ROWS=4096: one 4,096-row call, so an expert's
/// rows meet its weights in one 128-member item, experts.prompt128_from).
const expert_rows = 2048;

/// Most streams one call takes.
pub const max_items = 64;

/// One stream's rows in a call: its slot and the ids at its next positions.
pub const Item = struct { slot: usize, ids: []const i32 };

/// Attention partials a call's rows write: `slots` (row, head, chunk) entries, fp32 sums, each chunk's max and total.
pub const Partials = struct { o: u64, ml: u64, slots: usize };

/// A call's scratch, sized for Shape.rows rows; the partials may be another Buffers' (one stream runs them in order).
pub const Buffers = struct {
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(Buf) = .empty,
    ids: Buf, // int32 rows, then pos, seg_of, the segments and the tiles
    route_done: u64 = 0, // u32 a decode row: the ids buffer's tail (stage_tail)
    x: u64 = 0, // bf16 [rows][hidden]: the residual stream between layers
    resid: u64 = 0, // fp32 [rows][hidden]: the residual inside a layer
    blocks: u64 = 0, // bf16 [8][rows][hidden]: the completed blocks' inputs of these rows
    normed: u64 = 0, // bf16 [3][rows][hidden]
    q: u64 = 0,
    r: u64 = 0,
    gate: u64 = 0,
    kf: u64 = 0,
    vf: u64 = 0,
    kraw: u64 = 0,
    vraw: u64 = 0,
    dk: u64 = 0,
    dv: u64 = 0,
    sink: u64 = 0,
    qo: u64 = 0,
    relo: u64 = 0,
    tab: u64 = 0,
    parts: Partials = .{ .o = 0, .ml = 0, .slots = 0 },
    att: u64 = 0,
    ao: u64 = 0,
    scores: u64 = 0,
    pick: u64 = 0,
    wts: u64 = 0,
    moe: u64 = 0,
    gathered: u64 = 0, // fp32 [world][rows][hidden]: every rank's partial of a site (world > 1; lazy on BF16 RoCE prompt bufs)
    ao_buf_idx: ?usize = null, // index in `bufs` when `ao` is BF16-sized (lazily upgraded to FP32 on fallback)
    moe_buf_idx: ?usize = null, // index in `bufs` when `moe` is BF16-sized (lazily upgraded to FP32 on fallback)
    ao_f32_bytes: usize = 0,
    gathered_bytes: usize = 0,
    exs: experts.Scratch = undefined,
    exs_body_bytes: usize = 0,
    exs_buf_idx: ?usize = null, // index in `bufs` when `exs` omits `xu` (lazily upgraded via ensureExsFull on non-MXFP8 fallback)
    exs_full_bytes: usize = 0,
    exs_layer: ?cuda.exl3_experts.Layer = null,
    moe_modelopt_scratch: u64 = 0,
    moe_modelopt_scratch_bytes: usize = 0,
    preexp_slab_on: bool = true,
    async_roce_on: bool = true,
    deslice_global_on: bool = true,
    sp_prefill_on: bool = true,
    dspark_tp2_on: bool = true,
    moe_band2_on: bool = true,
    moe_fp8_y_on: bool = false,
    expert_rows: usize = expert_rows, // the rows one experts call takes
    logits: Buf, // fp32 [logit rows][padded vocab of the rank]: a call's head rows from row 0
    pre: ?MixPlan = null, // TF_INKLING2_MIX_PRE (wide calls' buffers only)

    /// Scratch for `s.rows` rows; `shared` partials, else its own for every row at the shape's context.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, s: Shape, shared: ?Partials) !Buffers {
        return initWith(gpa, d, w, s, shared, null);
    }

    /// `init`, optionally borrowing `shared_logits` (e.g. `bp` borrowing `bd.logits` for multi-item last-row draws).
    pub fn initWith(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, s: Shape, shared: ?Partials, shared_logits: ?Buf) !Buffers {
        const c = &w.config;
        var b: Buffers = .{ .gpa = gpa, .ids = .{ .d = d, .ptr = 0, .len = 0 }, .logits = .{ .d = d, .ptr = 0, .len = 0 } };
        errdefer b.deinit(); // ids and logits start empty, so a failure before either is made frees neither
        const n = s.rows;
        const h: usize = c.hidden;
        const hd: usize = c.head_dim;
        const A = struct {
            fn f(bb: *Buffers, dd: *const cuda.Driver, bytes: usize) !u64 {
                return alloc(dd, &bb.bufs, bb.gpa, bytes);
            }
        }.f;
        const staged = stageBytes(n, max_items, kernels.tileCount(n, c.group()) + max_items);
        b.ids = try Buf.alloc(d, staged);
        try b.ids.fill8(0, null);
        b.route_done = b.ids.ptr + staged - stage_tail;
        b.x = try A(&b, d, n * h * 2);
        b.resid = try A(&b, d, n * h * 4);
        b.blocks = try A(&b, d, ops.max_blocks * n * h * 2);
        b.normed = try A(&b, d, 3 * n * h * 2);
        b.q = try A(&b, d, n * s.heads * hd * 2);
        b.r = try A(&b, d, n * s.heads * c.d_rel * 2);
        b.gate = try A(&b, d, n * s.heads * hd * 2);
        b.kf = try A(&b, d, n * s.kv * hd * 4);
        b.vf = try A(&b, d, n * s.kv * hd * 4);
        b.kraw = try A(&b, d, n * s.kv * hd * 2);
        b.vraw = try A(&b, d, n * s.kv * hd * 2);
        b.dk = try A(&b, d, n * s.kv * c.conv * 4);
        b.dv = try A(&b, d, n * s.kv * c.conv * 4);
        b.sink = try A(&b, d, n * s.heads * 2);
        b.qo = try A(&b, d, n * s.heads * hd * 2);
        b.relo = try A(&b, d, n * s.heads * c.d_rel * 2);
        b.tab = try A(&b, d, kernels.tableBytes(n, @intCast(s.heads)));
        b.parts = shared orelse blk: {
            const slots = n * s.heads * stride(c, s.context - 1);
            break :blk .{ .o = try A(&b, d, slots * hd * 4), .ml = try A(&b, d, slots * 8), .slots = slots };
        };
        b.att = try A(&b, d, n * s.heads * hd * 2);
        // On multi-rank prompt buffers (n > 128, never CUDA-graphed), in-place BF16 RoCE AR uses only BF16 ao/moe
        // and never touches FP32 `gathered` (saving 288 + 144 = 432 MiB/rank @ 8192 TP2). Lazily upgraded on fallback.
        const defer_fp32_gather = w.share.world > 1 and n > 128;
        b.ao_f32_bytes = n * h * 4;
        if (defer_fp32_gather) {
            b.ao_buf_idx = b.bufs.items.len;
            b.ao = try A(&b, d, n * h * 2);
        } else {
            b.ao = try A(&b, d, n * h * 4);
        }
        b.scores = try A(&b, d, n * @as(usize, c.experts) * 4);
        b.pick = try A(&b, d, n * c.topk * 4);
        b.wts = try A(&b, d, n * c.topk * 4);
        if (defer_fp32_gather) {
            b.moe_buf_idx = b.bufs.items.len;
            b.moe = try A(&b, d, n * h * 2);
        } else {
            b.moe = try A(&b, d, n * h * 4);
        }
        if (w.share.world > 1) {
            if (defer_fp32_gather) {
                b.gathered_bytes = w.share.world * n * h * 4;
            } else {
                b.gathered = try A(&b, d, w.share.world * n * h * 4);
            }
        }
        switch (w.layers[0].experts) {
            .exl3 => |ex| {
                var ls: std.ArrayList(cuda.exl3_experts.Layer) = .empty;
                defer ls.deinit(gpa);
                for (w.layers) |l| switch (l.experts) {
                    .exl3 => |y| try ls.append(gpa, y.layer),
                    .modelopt => return error.Inkling2MixedExperts,
                };
                const fast = try experts.fastFromEnv();
                // every layer tiled from prompt_from rows: the grouped kernels' z stays at 767 rows, so a call may
                // take the whole pass; else 2,048 rows a call as before
                const er = if (experts.groupedRows(ls.items, fast, n) < n) n else @min(n, expert_rows);
                b.expert_rows = er;
                const gr = experts.groupedRows(ls.items, fast, er);
                const exs_full = try experts.scratchBytes(ex.layer, er, c.topk, gr);
                const mxfp8_env = try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_PROMPT_MXFP8", true);
                const can_compact = blk: {
                    if (n <= 128 or gr >= er or !mxfp8_env or !(try experts.fuseFromEnv()) or c.topk != 8) break :blk false;
                    if (try d.currentCapability() < 120) break :blk false;
                    for (ls.items) |ly| {
                        if (!ly.shared_gu_in or ly.dims > 4608 or ly.dims % 256 != 0 or ly.width / 128 > 16) break :blk false;
                        if ((ly.uniform_k2_gu != 4 and ly.uniform_k2_gu != 6) or (ly.uniform_k2_d != 4 and ly.uniform_k2_d != 6 and ly.uniform_k2_d != 8)) break :blk false;
                    }
                    break :blk true;
                };
                if (can_compact) {
                    const exs_compact = try experts.scratchBytesCompact(ex.layer, er, c.topk, gr);
                    b.exs_buf_idx = b.bufs.items.len;
                    b.exs_full_bytes = exs_full;
                    b.exs_layer = ex.layer;
                    const exs_base = try A(&b, d, exs_compact);
                    b.exs = try experts.scratchCompact(exs_base, ex.layer, er, c.topk, gr);
                    b.exs_body_bytes = exs_compact - (b.exs.body - exs_base);
                } else {
                    const exs_base = try A(&b, d, exs_full);
                    b.exs = try experts.scratch(exs_base, ex.layer, er, c.topk, gr);
                    b.exs_body_bytes = exs_full - (b.exs.body - exs_base);
                }
            },
            .modelopt => {
                const mb = try modelopt.scratchBytes(@min(n, expert_rows), c.topk, h, w.share.inter.len());
                b.moe_modelopt_scratch = try A(&b, d, mb);
                b.moe_modelopt_scratch_bytes = mb;
            },
        }
        b.preexp_slab_on = try @import("sys").environment.read(bool, "TF_INKLING2_PREEXP_SLAB", true);
        b.async_roce_on = try @import("sys").environment.read(bool, "TF_INKLING2_ASYNC_ROCE", true);
        b.deslice_global_on = try @import("sys").environment.read(bool, "TF_INKLING2_DESLICE_GLOBAL", true);
        b.sp_prefill_on = try @import("sys").environment.read(bool, "TF_INKLING2_SP_PREFILL", true);
        b.dspark_tp2_on = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_TP2", w.share.world == 2) and
            try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_FP8", true) and
            w.head != .exl3;
        b.moe_band2_on = try @import("sys").environment.read(bool, "TF_INKLING2_MOE_BAND2", true);
        b.moe_fp8_y_on = try @import("sys").environment.read(bool, "TF_INKLING2_MOE_FP8_Y", false);
        if (f_pre: {
            const k = @import("sys").environment.read(bool, "TF_INKLING2_MIX_PRE", true) catch false;
            break :f_pre k;
        } and ops.wideMix(n)) b.pre = try MixPlan.init(&b, d, w, n);
        if (shared_logits) |lg| {
            b.logits = .{ .d = d, .ptr = lg.ptr, .len = lg.len, .borrowed = true };
        } else {
            const lr = if (s.logit_rows > 0) s.logit_rows else n;
            b.logits = try Buf.alloc(d, lr * w.share.vocab.len() * 4);
        }
        return b;
    }

    /// Lazily allocate FP32 `gathered` and upgrade BF16-pruned `ao`/`moe` to FP32 when a prompt call falls back off
    /// in-place BF16 RoCE (e.g. TF_ROCE=0, TF_INKLING2_ROCE_AR_BF16=0, or NCCL-only). Never called inside a graph.
    pub fn ensureFp32Fallback(b: *Buffers, d: *const cuda.Driver, s: cuda.Stream) !void {
        const need = b.ao_buf_idx != null or b.moe_buf_idx != null or (b.gathered == 0 and b.gathered_bytes > 0);
        if (!need) return;
        try s.synchronize();
        if (b.ao_buf_idx) |idx| {
            var nb = try Buf.alloc(d, @max(b.ao_f32_bytes, 256));
            errdefer nb.free();
            try nb.fill8(0, null);
            b.bufs.items[idx].free();
            b.bufs.items[idx] = nb;
            b.ao = nb.ptr;
            b.ao_buf_idx = null;
        }
        if (b.moe_buf_idx) |idx| {
            var nb = try Buf.alloc(d, @max(b.ao_f32_bytes, 256));
            errdefer nb.free();
            try nb.fill8(0, null);
            b.bufs.items[idx].free();
            b.bufs.items[idx] = nb;
            b.moe = nb.ptr;
            b.moe_buf_idx = null;
        }
        if (b.gathered == 0 and b.gathered_bytes > 0) {
            b.gathered = try alloc(d, &b.bufs, b.gpa, b.gathered_bytes);
        }
    }

    /// Lazily grow compact MXFP8 expert scratch (`!exs.has_xu`) to full size (with `xu`) when a tiled call falls back
    /// off `fused_rot_q && use_mx_dn` (e.g. TF_INKLING2_EXL3_PROMPT_MXFP8=0 or runSplit). Never called inside a graph.
    pub fn ensureExsFull(b: *Buffers, d: *const cuda.Driver, s: cuda.Stream) !void {
        if (b.exs.has_xu) return;
        const idx = b.exs_buf_idx orelse return;
        const ly = b.exs_layer orelse return;
        try s.synchronize();
        var nb = try Buf.alloc(d, @max(b.exs_full_bytes, 256));
        errdefer nb.free();
        try nb.fill8(0, null);
        b.bufs.items[idx].free();
        b.bufs.items[idx] = nb;
        b.exs = try experts.scratch(nb.ptr, ly, b.exs.rows, b.exs.slots, b.exs.grouped_rows);
        b.exs_body_bytes = b.exs_full_bytes - (b.exs.body - nb.ptr);
        b.exs_buf_idx = null;
    }

    pub fn deinit(b: *Buffers) void {
        for (b.bufs.items) |*x| x.free();
        b.bufs.deinit(b.gpa);
        if (b.ids.len != 0) b.ids.free();
        if (b.logits.len != 0) b.logits.free();
    }
};

/// Partials for `rows` rows of `heads` heads at `context`, to share between a rank's Buffers.
pub fn partialsFor(d: *const cuda.Driver, list: *std.ArrayList(Buf), gpa: std.mem.Allocator, slots: usize) !Partials {
    return .{ .o = try alloc(d, list, gpa, slots * kernels.head_dim * 4), .ml = try alloc(d, list, gpa, slots * 8), .slots = slots };
}

/// How the ranks' partials (after o_proj and the experts) meet: one rank alone, or gathered in rank order.
pub const Exchange = union(enum) {
    local,
    nccl: Nccl,

    /// `ordered`: prompt calls of `ordered_rows` rows or more meet as an fp32 reduce-scatter in rank order, a bf16
    /// round and a bf16 all-gather (TF_INKLING2_ORDERED_EXCHANGE, unset is on); decode calls keep the fp32 all-gather.
    pub const Nccl = struct { lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, group: ?*const cuda.tp_group.Group = null, ordered: bool = false };
};

/// The fewest rows a call's partials take the ordered exchange at (fewer: the fp32 all-gather, as decode graphs hold).
pub const ordered_rows = 32;

/// TF_INKLING2_ORDERED_EXCHANGE: 0 keeps every call on the fp32 all-gather.
pub fn orderedFromEnv() !bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_ORDERED_EXCHANGE", true);
}

/// A conv input made of `parts` fp32 rank partials, `stride` elements apart, or bf16 rows already summed and rounded.
const Parts = struct { x: u64, parts: i32, stride: i64, bf16: bool = false };

/// The ordered exchange's sends and receives of fp32 column slices, in one NCCL group.
const Swap = struct {
    x: Exchange.Nccl,
    s: cuda.Stream,
    pack: u64, // fp32 [world][rows][slice]: this rank's partial by owner
    recv: u64, // fp32 [world][rows][slice]: every rank's partial of this rank's slice
    bytes: usize, // one slice of every row
    rank: usize,
    world: usize,

    fn post(t: Swap) anyerror!void {
        for (0..t.world) |p| {
            if (p == t.rank) continue;
            if (t.x.group) |g| {
                try g.send(t.s, t.pack + p * t.bytes, t.bytes, p);
                try g.recv(t.s, t.recv + p * t.bytes, t.bytes, p);
            } else {
                try t.x.lib.check(t.x.lib.api.ncclSend(t.pack + p * t.bytes, t.bytes, .u8, @intCast(p), t.x.comm, t.s.handle), "ncclSend");
                try t.x.lib.check(t.x.lib.api.ncclRecv(t.recv + p * t.bytes, t.bytes, .u8, @intCast(p), t.x.comm, t.s.handle), "ncclRecv");
            }
        }
    }
};

/// Causal micro-slice width for split-phase async RoCE-compute overlap (TF_INKLING2_ASYNC_ROCE=1).
pub const async_slice_rows: usize = 2048;

pub fn maxAsyncSlices(n: usize) usize {
    return (n + async_slice_rows - 1) / async_slice_rows;
}

/// Where a call's staged words sit in Buffers.ids: ids, pos, seg_of (int32 a row), then segments and tiles.
/// `ns` stripe segments, `nm` single-segment tiles, and `nas` causal micro-slice headers follow the tiles.
pub const Layout = struct {
    segs: [2]usize,
    conv: usize,
    tiles: usize,
    stripes: usize,
    mono_tiles: usize,
    async_segs: [2]usize,
    async_conv: usize,
    end: usize,
};

/// Maximum global query stripes in one staged plan (covers multi-item prefill_many and mixed decode+prefill).
pub const max_plan_stripes = 128;
/// Maximum tiles for one single-segment allow_split stripe (up to split_rows=64 rows at max group=8 -> 8 tiles).
pub const max_mono_tiles = kernels.tileCount(kernels.split_rows, 8);

pub fn layoutFull(n: usize, ni: usize, nt: usize, ns: usize, nm: usize, nas: usize) Layout {
    const at0 = std.mem.alignForward(usize, n * 12, 16);
    const seg = ni * @sizeOf(kernels.Seg);
    const tiles = at0 + 2 * seg + ni * 16;
    const stripes = tiles + nt * @sizeOf(kernels.Tile);
    const mono = stripes + ns * @sizeOf(kernels.Seg);
    const async_s0 = mono + nm * @sizeOf(kernels.Tile);
    const async_s1 = async_s0 + nas * @sizeOf(kernels.Seg);
    // Align async_conv to 16B for int4 LDG.E.128 even when nt is odd (cf691a1f2).
    const async_c = if (nas > 0) std.mem.alignForward(usize, async_s1 + nas * @sizeOf(kernels.Seg), 16) else async_s1;
    return .{
        .segs = .{ at0, at0 + seg },
        .conv = at0 + 2 * seg,
        .tiles = tiles,
        .stripes = stripes,
        .mono_tiles = mono,
        .async_segs = .{ async_s0, async_s1 },
        .async_conv = async_c,
        .end = async_c + nas * 16,
    };
}

pub fn layout(n: usize, ni: usize, nt: usize, ns: usize, nas: usize) Layout {
    return layoutFull(n, ni, nt, ns, 0, nas);
}

/// The ids buffer's last bytes, past every call's staged words (uploads never reach them): tf_ink2_route's
/// finished-block counts, a u32 a row (ops.routes takes fewer than 32 rows), zeroed once and left zero by the kernel.
const stage_tail = 256;

fn stageBytes(n: usize, ni: usize, nt: usize) usize {
    return layoutFull(n, ni, nt, @max(maxStripes(n), max_plan_stripes), max_mono_tiles, maxAsyncSlices(n)).end + 16 + stage_tail;
}

/// A global query stripe's rows are a multiple of this: the prompt kernel's (row, head) blocks fall as in one call.
pub const stripe_align = kernels.prompt_pairs;

fn maxStripes(n: usize) usize {
    return (n + stripe_align - 1) / stripe_align;
}

/// Rows a query stripe of one stream's prompt rows takes on global layers when the call's partials (`slots`)
/// cannot hold every row at `stride` chunks: 0 when they can (no stripes), null when even one stripe cannot.
pub fn stripeRows(c: *const cfg.Config, n: usize, heads: usize, stride_: u32, slots: usize) ?usize {
    if (n * heads * stride_ <= slots) return 0;
    const sliding = kernels.slotsFor(kernels.Layer.sliding(c.window, 1), 1);
    if (n * heads * sliding > slots) return null; // the sliding layers run every row at once
    const rows = slots / (heads * stride_) / stripe_align * stripe_align;
    return if (rows == 0) null else rows;
}

/// A contiguous row span whose final normed hidden states are projected by lm_head into b.logits.
pub const LogitSpan = struct { row0: u32, count: u32 };

/// One global-layer attention stripe in a staged plan (either a prompt query stripe or a piggybacked decode item).
pub const StripeMeta = struct {
    row0: u32,
    rows: u32,
    last_pos: u32,
    stride: u32,
    allow_split: bool = false,
};

/// Result of planning global-layer stripes for a batch of items (pure host-testable).
pub const GlobalStripePlan = struct {
    stripe: usize = 0, // legacy single-item stripe width (0 when unstriped or multi-item)
    n_stripes: usize = 0,
    nm: usize = 0, // mono_tiles count staged for allow_split stripes
    meta: [max_plan_stripes]StripeMeta = undefined,
    segs: [max_plan_stripes]kernels.Seg = undefined,
};

/// Plan global-layer stripes for `segs_g[0..ni]` (each item's global Seg with row0, n, p0, pad=slot, off).
/// Pure host function so multi-item prefill_many and mixed decode+prefill striping can be unit-tested without a GPU.
pub fn buildGlobalStripes(
    c: *const cfg.Config,
    decode: bool,
    decode_items: usize,
    n: usize,
    heads: usize,
    group: u32,
    slots: usize,
    last: usize,
    segs_g: []const kernels.Seg,
) !GlobalStripePlan {
    var out: GlobalStripePlan = .{};
    const ni = segs_g.len;
    const sp = stride(c, last);
    if (decode) {
        if (n * heads * sp > slots) return error.Inkling2Partials;
        return out;
    }
    if (ni == 1) {
        const st_rows = stripeRows(c, n, heads, sp, slots) orelse return error.Inkling2Partials;
        if (st_rows == 0) return out;
        const ns = (n + st_rows - 1) / st_rows;
        if (ns > max_plan_stripes) return error.Inkling2Partials;
        out.stripe = st_rows;
        out.n_stripes = ns;
        const g = segs_g[0];
        for (0..ns) |j| {
            const r0 = j * st_rows;
            const m = @min(st_rows, n - r0);
            out.meta[j] = .{
                .row0 = @intCast(r0),
                .rows = @intCast(m),
                .last_pos = @intCast(@as(usize, @intCast(g.p0)) + r0 + m - 1),
                .stride = sp,
                .allow_split = false,
            };
            out.segs[j] = .{ .row0 = 0, .n = @intCast(m), .p0 = g.p0 + @as(i32, @intCast(r0)), .pad = g.pad, .off = g.off };
        }
        return out;
    }
    // Multi-item prompt or mixed batch: verify sliding partials fit all n rows, then emit per-item global stripes so
    // each item gets streams=1 (prompt4_fp8_preexp for prompts, split/attn_db4 for piggybacked decode windows).
    const sliding_slots = kernels.slotsFor(kernels.Layer.sliding(c.window, 1), 1);
    if (n * heads * sliding_slots > slots) return error.Inkling2Partials;
    var ns: usize = 0;
    var need_mono: usize = 0;
    for (segs_g, 0..) |g, j| {
        const len_j: usize = @intCast(g.n);
        const p0_j: usize = @intCast(g.p0);
        const row0_j: usize = @intCast(g.row0);
        const last_j = p0_j + len_j - 1;
        const sp_j = stride(c, last_j);
        const is_dec = j < decode_items;
        if (is_dec) {
            if (len_j > kernels.split_rows) return error.Inkling2Rows;
            if (len_j * heads * sp_j > slots) return error.Inkling2Partials;
            if (ns >= max_plan_stripes) return error.Inkling2Partials;
            out.meta[ns] = .{
                .row0 = @intCast(row0_j),
                .rows = @intCast(len_j),
                .last_pos = @intCast(last_j),
                .stride = sp_j,
                .allow_split = true,
            };
            out.segs[ns] = .{ .row0 = 0, .n = @intCast(len_j), .p0 = g.p0, .pad = g.pad, .off = g.off };
            ns += 1;
            need_mono = @max(need_mono, kernels.tileCount(len_j, group));
        } else {
            const st_j = stripeRows(c, len_j, heads, sp_j, slots) orelse return error.Inkling2Partials;
            const chunk_j = if (st_j > 0) st_j else len_j;
            // Short prompt items (<= split_rows = 64) that fit split partials stay on exact BF16 split attention
            // (tf_ink2_attn_db4), matching solo ni == 1 instead of downgrading to FP8 prompt attention.
            const split_prompt = st_j == 0 and len_j <= kernels.split_rows and len_j * heads * sp_j * kernels.subs <= slots;
            var off: usize = 0;
            while (off < len_j) : (off += chunk_j) {
                const m = @min(chunk_j, len_j - off);
                if (ns >= max_plan_stripes) return error.Inkling2Partials;
                out.meta[ns] = .{
                    .row0 = @intCast(row0_j + off),
                    .rows = @intCast(m),
                    .last_pos = @intCast(p0_j + off + m - 1),
                    .stride = sp_j,
                    .allow_split = split_prompt,
                };
                out.segs[ns] = .{ .row0 = 0, .n = @intCast(m), .p0 = g.p0 + @as(i32, @intCast(off)), .pad = g.pad, .off = g.off };
                ns += 1;
            }
            if (split_prompt) need_mono = @max(need_mono, kernels.tileCount(len_j, group));
        }
    }
    if (need_mono > max_mono_tiles) return error.Inkling2Partials;
    out.n_stripes = ns;
    out.nm = need_mono;
    return out;
}

/// A prompt call's image rows (bf16 [tokens][hidden]) and spans; its rows stand at prompt positions lo, lo + 1, ...
pub const Images = struct { rows: u64, spans: []const vision.Span, lo: usize };

/// A staged call: its rows, streams, tiles, the latest row's position, partial stride, and optional global stripes.
pub const Plan = struct {
    n: usize,
    ni: usize,
    nt: usize,
    last: usize,
    stride: u32,
    stripe: usize = 0,
    n_stripes: usize = 0,
    nm: usize = 0,
    async_slices: usize = 0,
    slot0: usize = 0,
    decode_rows: usize = 0,
    decode_tiles: usize = 0,
    prompt_fa2_sliding: bool = false, // ni > 1 and every prompt item (items[decode_items..ni]) has >= 64 rows
    item_rows: [max_items]u32 = @splat(0),
    stripes: [max_plan_stripes]StripeMeta = undefined,
};

/// TF_INKLING2_PREFILL_PROF=1: rank 0 logs CUDA-event per-phase GPU ms for non-decode passes with n >= 1024.
/// Zero overhead when off (default 0): no CUDA events allocated or recorded.
fn prefillProfEnabled() bool {
    const S = struct {
        var on: ?bool = null;
    };
    if (S.on == null) S.on = @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_PROF", false) catch false;
    return S.on.?;
}

const ProfPhase = enum(u8) {
    qkv_dense = 0,
    attn_swa = 1,
    attn_glob = 2,
    o_proj_dense = 3,
    o_proj_roce = 4,
    router = 5,
    moe_exl3_gu_dn = 6,
    moe_combine_roce = 7,
    mix_conv = 8,
    other = 9,
};
const prof_phase_count = 10;

const PrefillProf = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    active: bool,
    wall0_ns: u64 = 0,
    ev_48l_start: ?cuda.Event = null,
    ev_48l_end: ?cuda.Event = null,
    marks: std.ArrayList(Mark) = .empty,

    const Mark = struct { ev: cuda.Event, next_phase: ProfPhase };

    fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, active: bool) PrefillProf {
        return .{
            .gpa = gpa,
            .d = d,
            .s = s,
            .active = active,
            .wall0_ns = if (active) @import("lanes.zig").clockNs() else 0,
        };
    }

    fn deinit(p: *PrefillProf) void {
        if (!p.active) return;
        for (p.marks.items) |*m| m.ev.deinit();
        p.marks.deinit(p.gpa);
        if (p.ev_48l_start) |*e| e.deinit();
        if (p.ev_48l_end) |*e| e.deinit();
    }

    inline fn mark(p: *PrefillProf, next_phase: ProfPhase) !void {
        if (!p.active) return;
        var ev = try cuda.Event.init(p.d, true);
        errdefer ev.deinit();
        try ev.record(p.s);
        try p.marks.append(p.gpa, .{ .ev = ev, .next_phase = next_phase });
    }

    inline fn start48L(p: *PrefillProf) !void {
        if (!p.active) return;
        var ev = try cuda.Event.init(p.d, true);
        errdefer ev.deinit();
        try ev.record(p.s);
        p.ev_48l_start = ev;
    }

    inline fn end48L(p: *PrefillProf) !void {
        if (!p.active) return;
        var ev = try cuda.Event.init(p.d, true);
        errdefer ev.deinit();
        try ev.record(p.s);
        p.ev_48l_end = ev;
    }

    fn finishAndLog(p: *PrefillProf, n: usize, ni: usize, last: usize, async_roce: bool, sp_prefill: bool) !void {
        if (!p.active) return;
        try p.s.synchronize();
        const wall_ms = @as(f64, @floatFromInt(@import("lanes.zig").clockNs() - p.wall0_ns)) / 1e6;
        var sum: [prof_phase_count]f64 = @splat(0);
        if (p.marks.items.len >= 2) {
            for (0..p.marks.items.len - 1) |idx| {
                const a = p.marks.items[idx];
                const b = p.marks.items[idx + 1];
                const ms: f64 = @floatCast(try cuda.Event.elapsedMs(a.ev, b.ev));
                sum[@intFromEnum(a.next_phase)] += ms;
            }
        }
        const total_48l: f64 = if (p.ev_48l_start != null and p.ev_48l_end != null)
            @floatCast(try cuda.Event.elapsedMs(p.ev_48l_start.?, p.ev_48l_end.?))
        else
            0;
        const attn_tot = sum[@intFromEnum(ProfPhase.attn_swa)] + sum[@intFromEnum(ProfPhase.attn_glob)];
        std.log.info(
            "inkling2 prefill_prof: n={d} ni={d} last={d} async_roce={d} sp_prefill={d} | qkv_dense={d:.2}ms attn_swa_glob={d:.2}ms(swa={d:.2} glob={d:.2}) o_proj_dense={d:.2}ms o_proj_roce={d:.2}ms router={d:.2}ms moe_exl3_gu_dn={d:.2}ms moe_combine_roce={d:.2}ms mix_conv={d:.2}ms other={d:.2}ms | total_48L={d:.2}ms wall={d:.2}ms ({d:.0} tok/s)",
            .{
                n,
                ni,
                last,
                @intFromBool(async_roce),
                @intFromBool(sp_prefill),
                sum[@intFromEnum(ProfPhase.qkv_dense)],
                attn_tot,
                sum[@intFromEnum(ProfPhase.attn_swa)],
                sum[@intFromEnum(ProfPhase.attn_glob)],
                sum[@intFromEnum(ProfPhase.o_proj_dense)],
                sum[@intFromEnum(ProfPhase.o_proj_roce)],
                sum[@intFromEnum(ProfPhase.router)],
                sum[@intFromEnum(ProfPhase.moe_exl3_gu_dn)],
                sum[@intFromEnum(ProfPhase.moe_combine_roce)],
                sum[@intFromEnum(ProfPhase.mix_conv)],
                sum[@intFromEnum(ProfPhase.other)],
                total_48l,
                wall_ms,
                if (wall_ms > 0) @as(f64, @floatFromInt(n)) * 1000.0 / wall_ms else 0,
            },
        );
    }
};

pub const Forward = struct {
    d: *const cuda.Driver,
    m: *Modules,
    w: *const weights.Weights,
    b: *Buffers,
    shape: Shape,
    stream: cuda.Stream,
    exchange: Exchange = .local,
    images: ?Images = null, // a prompt call's pictures: its one stream's rows from prompt position `lo`
    last_logits: bool = false, // the head on the call's last row only (a prompt chunk draws from it alone)
    skip_logits: bool = false, // no head at all: a prompt call before the prompt's last (nothing draws from it)
    defer_head: bool = false, // stop after the final mix & tap 48 so the caller can stripe `runHead` over <= 32-row chunks
    logit_spans: ?[]const LogitSpan = null, // explicit row spans for lm_head (multi-item prefill_many / mixed decode+prefill)
    greedy_head: bool = false, // all-greedy decode batch: fuse post-softcap tile top-1 into Q8 TC lm_head epilogue
    /// A decode call (verify windows): every projection, expert and exchange on the decode kernels at any row count,
    /// so a window's row has the bits a lone decode row of the same token would.
    decode: bool = false,
    /// Row-invariant exact kernel path for `< 128`-row prompt passes (solo `prefillChunk` and short-prompt
    /// `prefillMany`), keeping `f.decode = false` so `buildGlobalStripes` builds per-item global stripes cleanly.
    exact_mode: bool = false,
    /// Number of leading items in `items` that are piggybacked decode windows (placed at rows 0..decode_rows, recorded in `hist`).
    decode_items: usize = 0,
    hist: ?Hist = null, // each conv site's input rows recorded (a window that may be cut)
    taps: ?Taps = null, // rank 0 with a drafter: the tapped layers' rows
    taps_symmetric: bool = true, // true iff every TP rank agrees on `taps != null` (false on rank-0-only drafting)

    fn isExact(f: Forward) bool {
        return f.decode or f.exact_mode;
    }

    /// Where a site's fp32 partial of `n` rows goes: this rank's slot of the gathered buffer, or `own` at one rank.
    fn slot(f: Forward, own: u64, n: usize) u64 {
        if (f.w.share.world == 1) return own;
        return f.b.gathered + f.w.share.rank * n * f.w.config.hidden * 4;
    }

    /// Every rank's partial into every rank's gathered buffer (RoCE writes when they fit); convs add them in order.
    fn gather(f: Forward, n: usize) !Parts {
        const h: usize = f.w.config.hidden;
        switch (f.exchange) {
            .local => return error.Inkling2NoExchange,
            .nccl => |x| if (x.group) |g| try g.allGather(f.stream, f.slot(0, n), f.b.gathered, n * h * 4) else try x.lib.check(x.lib.api.ncclAllGather(f.slot(0, n), f.b.gathered, n * h, .f32, x.comm, f.stream.handle), "ncclAllGather"),
        }
        return .{ .x = f.b.gathered, .parts = @intCast(f.w.share.world), .stride = @intCast(n * h) };
    }

    /// Whether one-round BF16 RoCE all-reduce handles `n` rows on this group (TF_INKLING2_ROCE_AR_BF16).
    fn canRoceAr(f: Forward, n: usize) bool {
        if (!f.m.ops.roce_ar_bf16 or f.w.share.world <= 1) return false;
        const x = switch (f.exchange) {
            .local => return false,
            .nccl => |x| x,
        };
        const g = x.group orelse return false;
        return g.canRoceAllReduce(n * @as(usize, f.w.config.hidden) * 2);
    }

    /// Whether a single-stream prefill pass (> 2048 rows) can overlap 2048-row causal micro-slice
    /// o_proj and MoE BF16 split-phase RoCE wait_reduce on Side.hi with next-slice compute/combine.
    pub fn canAsyncRoce(f: Forward, p: Plan) bool {
        if (f.isExact() or f.decode_items != 0 or !f.b.async_roce_on or f.hist != null or p.ni != 1 or p.async_slices <= 1) return false;
        if (!f.canRoceAr(p.n) or f.m.side.hi == null) return false;
        const g = f.exchange.nccl.group orelse return false;
        const h: usize = f.w.config.hidden;
        if (async_slice_rows * f.shape.heads * p.stride > f.b.parts.slots) return false;
        var sl: usize = 0;
        while (sl < p.async_slices) : (sl += 1) {
            const r0 = sl * async_slice_rows;
            const m = @min(async_slice_rows, p.n - r0);
            if (!g.canSplitRoceAllReduce(m * h * 2)) return false;
        }
        return true;
    }

    /// Fail-closed gate for Wave 3A TP=2 Exact Sequence-Parallel prefill (1/2 SP conv/mix/router/rot_quant +
    /// 0.50N RS-only with 0-RTT +3-row causal halo + Half-BW AG(Xq + Xsc + pick + wts) + overlapped 8-layer DSpark taps).
    /// Enters ONLY when `world == 2 && canAsyncRoce && ni == 1 && !isExact && decode_items == 0 && hist == null && n >= 1024 && n % 2 == 0`;
    /// `TF_ROCE=0`, odd `n`, short tails (`q_last < 3`), `ni > 1`, decode/exact, ModelOpt, and `TF_INKLING2_SP_PREFILL=0` stay 100% untouched.
    pub fn canSpPrefill(f: Forward, p: Plan) bool {
        if (!f.b.sp_prefill_on or f.w.share.world != 2 or !f.canAsyncRoce(p)) return false;
        // Require symmetric cross-rank DSpark tap parity: launchSpPrefill predicates RoCE gathers on `f.taps`.
        // When rank-0-only drafting is active (`!f.taps_symmetric`, or `f.taps != null and !f.b.dspark_tp2_on`),
        // both ranks decline SP prefill in lockstep so RoCE collectives never mismatch.
        if (!f.taps_symmetric) return false;
        if (f.taps != null and !f.b.dspark_tp2_on) return false;
        if (p.ni != 1 or f.isExact() or f.decode_items != 0 or f.hist != null) return false;
        if (p.n < 1024 or (p.n & 1) != 0 or f.b.expert_rows < p.n) return false;
        const rem_last = p.n % async_slice_rows;
        if (rem_last != 0 and rem_last < 6) return false; // ensure q_last >= 3 for 3-row causal halo
        if (f.w.config.hidden != 4608 or f.w.config.topk != 8) return false;
        if (f.b.pre == null or !f.m.ops.pre_on or f.m.ops.mix_rows_pre_v_off == null) return false;
        if (f.m.bf16_gemm == null or !f.m.ops.router_gemm) return false;
        const group = f.exchange.nccl.group orelse return false;
        const max_roce = group.maxRoceSliceBytes();
        const h: usize = f.w.config.hidden;
        const max_rs_bytes = (async_slice_rows / 2 + 3) * h * 2;
        const cv_bytes = f.w.layers.len * 2 * 3 * h * 4;
        const min_ag_xq = cuda.roce.Gather.agXqTp2ShardBytes(h / 16, async_slice_rows / 2);
        if (max_roce < @max(@max(max_rs_bytes, cv_bytes), min_ag_xq)) return false;
        for (f.w.layers) |l| {
            switch (l.experts) {
                .exl3 => |ex| {
                    if (!experts.canMxfp8AsyncCombine(&f.m.experts, ex.layer, p.n, f.w.config.topk, true)) return false;
                },
                .modelopt => return false,
            }
        }
        return true;
    }

    /// The conv input of a partial site: the local buffer at one rank, else the gathered parts (or ordered sums).
    /// `free`: an n * hidden * 4-byte buffer the site does not use (its local partial; ranks write the gathered slot).
    fn summed(f: Forward, own: u64, n: usize, free: u64) !Parts {
        if (f.w.share.world == 1) return .{ .x = own, .parts = 1, .stride = 0 };
        if (f.canRoceAr(n)) {
            try f.exchange.nccl.group.?.allReduceF32ToBf16(f.stream, f.slot(own, n), own, n * @as(usize, f.w.config.hidden) * 2);
            return .{ .x = own, .parts = 1, .stride = 0, .bf16 = true };
        }
        if (try f.reduceOrdered(n, own, free)) |p| return p;
        return f.gather(n);
    }

    /// Each rank owns hidden / world columns: it receives every rank's fp32 partial of them, adds the partials in rank
    /// order and rounds to bf16 (tf_ink2_conv's input() bits at round_in = 1), then the ranks all-gather the bf16
    /// slices. Payload a rank: (world - 1) / world * n * hidden * (4 + 2) bytes, not (world - 1) * n * hidden * 4.
    /// Scratch: `a` and `b` (n * hidden * 4 bytes each), the next rank's gathered slot, and this rank's slot once split.
    fn reduceOrdered(f: Forward, n: usize, a: u64, b: u64) !?Parts {
        const x = switch (f.exchange) {
            .local => return null,
            .nccl => |x| x,
        };
        const h: usize = f.w.config.hidden;
        const world = f.w.share.world;
        const rank = f.w.share.rank;
        if (!x.ordered or f.isExact() or n < ordered_rows or !ops.splits(h, world)) return null;
        if (x.group) |g| if (g.isRing()) return null;
        if (x.group == null and world >= 4) return null;
        const k = &f.m.ops;
        const s = f.stream;
        const sc = h / world;
        const part = n * h * 4;
        const mine = f.slot(0, n);
        const next = f.b.gathered + ((rank + 1) % world) * part;
        const sums = next; // bf16 [n][sc]: this rank's slice, summed
        const all = next + n * h * 2; // bf16 [world][n][sc]
        if (k.row_reduce and n % world == 0) {
            // TF_INKLING2_ROW_REDUCE: each rank owns n / world whole rows instead of h / world columns. The partials
            // leave and the sums return as contiguous rows, so no split or join; every element is still the fp32
            // partials added in rank order and rounded to bf16 once, so the bits are the column path's.
            const rr = n / world;
            const rb = rr * h * 4; // one rank's rows of an fp32 partial
            try x.lib.group(Swap{ .x = x, .s = s, .pack = mine, .recv = b, .bytes = rb, .rank = rank, .world = world }, Swap.post);
            // peer p's partial of this rank's rows sits at b + p * rb, this rank's own at mine + rank * rb
            var part0: u64 = b;
            var step: i64 = @intCast(rr * h);
            if (world == 2) {
                const own = mine + rank * rb;
                const other = b + (1 - rank) * rb;
                part0 = if (rank == 0) own else other;
                const part1 = if (rank == 0) other else own;
                step = @divExact(@as(i64, @intCast(part1)) - @as(i64, @intCast(part0)), 4);
            } else try copy(f.d, b + rank * rb, mine + rank * rb, rb, s);
            try ops.sumRoundAt(k, s, part0, step, world, rr * h, a);
            if (x.group) |g| try g.allGather(s, a, mine, rr * h * 2) else try x.lib.check(x.lib.api.ncclAllGather(a, mine, rr * h, .bf16, x.comm, s.handle), "ncclAllGather");
            return .{ .x = mine, .parts = 1, .stride = 0, .bf16 = true };
        }
        try ops.splitCols(k, s, mine, a, n, h, world);
        const bytes = n * sc * 4;
        try x.lib.group(Swap{ .x = x, .s = s, .pack = a, .recv = b, .bytes = bytes, .rank = rank, .world = world }, Swap.post);
        try copy(f.d, b + rank * bytes, a + rank * bytes, bytes, s);
        try ops.sumRound(k, s, b, n * sc, world, n * sc, sums);
        if (x.group) |g| try g.allGather(s, sums, all, n * sc * 2) else try x.lib.check(x.lib.api.ncclAllGather(sums, all, n * sc, .bf16, x.comm, s.handle), "ncclAllGather");
        try ops.joinCols(k, s, all, mine, n, h, world);
        return .{ .x = mine, .parts = 1, .stride = 0, .bf16 = true };
    }

    /// Row chunks of a piped experts exchange (TF_INKLING2_MOE_PIPE).
    const pipe_chunks = 4;

    /// Whether a call's experts exchange can be piped: the ordered, row-owned reduce at two ranks, whole chunks.
    fn pipes(f: Forward, n: usize) bool {
        if (f.canRoceAr(n)) return false;
        const x = switch (f.exchange) {
            .local => return false,
            .nccl => |x| x,
        };
        const k = &f.m.ops;
        if (!k.row_reduce or !x.ordered or f.isExact() or f.w.share.world != 2 or n < ordered_rows or !ops.splits(f.w.config.hidden, 2)) return false;
        if (k.moe_half) return n % 2 == 0;
        return k.moe_pipe and n % (pipe_chunks * 2) == 0;
    }

    /// reduceOrdered's row-owned exchange of the experts' partial with the whole swap beside half the combine
    /// (TF_INKLING2_MOE_HALF): the main stream combines the rows the other rank owns, the side stream sends them and
    /// receives the other rank's partial of this rank's rows while the main stream combines this rank's rows; then
    /// the ordered sum and the gather run on the main stream as in reduceOrdered. The messages keep their size, and
    /// every row's partial, sum and rounding are reduceOrdered's, so the bits are too.
    fn halfReduce(f: Forward, cmb: experts.Combine, n: usize, a: u64, b: u64) !Parts {
        const x = f.exchange.nccl;
        const k = &f.m.ops;
        const s = f.stream;
        const sd = &f.m.side;
        const h: usize = f.w.config.hidden;
        const rank = f.w.share.rank;
        const mine = f.slot(0, n);
        const rr = n / 2;
        const rb = rr * h * 4;
        const hs = sd.hi orelse sd.stream;
        try cmb.rows(s, mine, (1 - rank) * rr, rr);
        try sd.fork.record(s);
        try hs.wait(sd.fork);
        // Swap sends mine + (1 - rank) * rb (just combined) and receives into b + (1 - rank) * rb
        try x.lib.group(Swap{ .x = x, .s = hs, .pack = mine, .recv = b, .bytes = rb, .rank = rank, .world = 2 }, Swap.post);
        try cmb.rows(s, mine, rank * rr, rr);
        try sd.join.record(hs);
        try s.wait(sd.join);
        const own = mine + rank * rb;
        const other = b + (1 - rank) * rb;
        const part0 = if (rank == 0) own else other;
        const part1 = if (rank == 0) other else own;
        const step = @divExact(@as(i64, @intCast(part1)) - @as(i64, @intCast(part0)), 4);
        try ops.sumRoundAt(k, s, part0, step, 2, rr * h, a);
        if (x.group) |g| try g.allGather(s, a, mine, rr * h * 2) else try x.lib.check(x.lib.api.ncclAllGather(a, mine, rr * h, .bf16, x.comm, s.handle), "ncclAllGather");
        return .{ .x = mine, .parts = 1, .stride = 0, .bf16 = true };
    }

    /// reduceOrdered's row-owned exchange of the experts' partial, chunk by chunk: the main stream combines a chunk's
    /// slot rows, then the side stream swaps, sums and gathers that chunk while the main stream combines the next.
    /// Each row's partial, sum and rounding are the unpiped path's, so the bits are too. A chunk's bf16 rows land on
    /// fp32 rows the side stream has already sent and summed (chunk c's at bytes c..c+1 of m * h * 2, inside chunk
    /// c / 2's fp32 rows), never on a chunk the main stream may still be writing.
    fn pipedReduce(f: Forward, cmb: experts.Combine, n: usize, a: u64, b: u64) !Parts {
        const x = f.exchange.nccl;
        const k = &f.m.ops;
        const s = f.stream;
        const sd = &f.m.side;
        const h: usize = f.w.config.hidden;
        const rank = f.w.share.rank;
        const mine = f.slot(0, n);
        const m = n / pipe_chunks;
        const rr = m / 2;
        const rb = rr * h * 4;
        for (0..pipe_chunks) |ci| {
            try cmb.rows(s, mine, ci * m, m);
            try sd.fork.record(s);
            try sd.stream.wait(sd.fork);
            const ss = sd.stream;
            const part = mine + ci * m * h * 4;
            const recv = b + ci * m * h * 4;
            try x.lib.group(Swap{ .x = x, .s = ss, .pack = part, .recv = recv, .bytes = rb, .rank = rank, .world = 2 }, Swap.post);
            const own = part + rank * rb;
            const other = recv + (1 - rank) * rb;
            const part0 = if (rank == 0) own else other;
            const part1 = if (rank == 0) other else own;
            const step = @divExact(@as(i64, @intCast(part1)) - @as(i64, @intCast(part0)), 4);
            const sums = a + ci * rr * h * 2;
            try ops.sumRoundAt(k, ss, part0, step, 2, rr * h, sums);
            const dst = mine + ci * m * h * 2;
            if (x.group) |g| try g.allGather(ss, sums, dst, rr * h * 2) else try x.lib.check(x.lib.api.ncclAllGather(sums, dst, rr * h, .bf16, x.comm, ss.handle), "ncclAllGather");
        }
        try sd.join.record(sd.stream);
        try s.wait(sd.join);
        return .{ .x = mine, .parts = 1, .stride = 0, .bf16 = true };
    }

    fn dense(f: Forward, wt: weights.Linear, x: u64, rows: usize, y: u64, dt: cuda.exl3.DType) !void {
        try f.proj(f.stream, &f.m.dense, wt, null, 0, x, rows, y, dt);
    }

    /// dense, with decode rows on `w8` when the layer holds e4m3 copies (TF_INKLING2_ATTN_FP8).
    /// `ex`: the weight's bf16 expansion when a prompt call made one (Q8Prompt), else 0.
    fn dense8(f: Forward, wt: weights.Linear, w8: ?ops.Fp8Linear, ex: u64, x: u64, rows: usize, y: u64, dt: cuda.exl3.DType) !void {
        try f.proj(f.stream, &f.m.dense, wt, w8, ex, x, rows, y, dt);
    }

    /// A projection of bf16 rows: EXL3 (GEMM or decode) or BF16 (cuBLASLt for prompt rows, rowdot for decode).
    fn proj(f: Forward, s: cuda.Stream, de: *cuda.exl3.Dense, wt: weights.Linear, w8: ?ops.Fp8Linear, ex: u64, x: u64, rows: usize, y: u64, dt: cuda.exl3.DType) !void {
        switch (wt) {
            .exl3 => |ew| {
                if (!f.isExact()) if (f.m.prompt) |*p| if (dt != .f16 and p.takes(ew, rows)) return p.run(s, ew, x, rows, y, dt == .f32);
                try de.decode(s, ew, x, .bf16, rows, y, dt);
            },
            .bf16 => |bw| {
                if (rows >= 16 and !f.isExact()) if (f.m.bf16_gemm) |*g| return g.run(s, bw, x, rows, y, dt == .f32);
                if (w8) |q| if (dt != .f16 and (rows <= ops.fp8_rows_max or f.isExact())) {
                    // a decode call's rows in launches of at most 16: each row's sums are the same at any count
                    const ob: usize = if (dt == .bf16) 2 else 4;
                    var r0: usize = 0;
                    while (r0 < rows) : (r0 += ops.fp8_rows_max) {
                        const m = @min(ops.fp8_rows_max, rows - r0);
                        try ops.rowdot8(&f.m.ops, s, x + r0 * bw.k * 2, q, y + r0 * bw.n * ob, m, dt == .bf16, false);
                    }
                    return;
                };
                try ops.rowdot(&f.m.ops, s, x, bw.ptr, y, rows, bw.n, bw.k, dt == .bf16, false);
            },
            .q8 => |q| {
                if (dt == .f16) return error.Inkling2Fp8Rows;
                // prompt rows on cuBLASLt (the main stream): the layer's bf16 expansion, made a layer ahead
                if (ex != 0 and rows >= 16 and !f.isExact()) if (f.m.bf16_gemm) |*g| return g.run(s, .{ .ptr = ex, .n = q.n, .k = q.k }, x, rows, y, dt == .f32);
                // decode rows and short calls: 8-bit rows in launches of at most 32 (q8_tc) or 16 (scalar)
                const ob: usize = if (dt == .bf16) 2 else 4;
                const chunk_max: usize = if (f.m.ops.q8_tc) ops.q8_tc_rows_max else ops.fp8_rows_max;
                var r0: usize = 0;
                while (r0 < rows) : (r0 += chunk_max) {
                    const m = @min(chunk_max, rows - r0);
                    try ops.q8dot(&f.m.ops, s, x + r0 * q.k * 2, q, y + r0 * q.n * ob, m, dt == .bf16, false);
                }
            },
        }
    }

    /// Rows [0, n) of bf16 [n][hidden] `src` as tap `j` of the call's taps.
    fn tap(f: Forward, t: Taps, src: u64, n: usize, j: usize) !void {
        return f.tapOn(f.stream, t, src, n, j);
    }

    fn tapOn(f: Forward, stream: cuda.Stream, t: Taps, src: u64, n: usize, j: usize) !void {
        const h: usize = f.w.config.hidden;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(t.buf + t.row0 * tap_layers.len * h * 2);
        a.add(@as(i32, @intCast(h)));
        a.add(@as(i32, tap_layers.len));
        a.add(@as(i32, @intCast(j)));
        try cuda.launch.launch(f.m.mtp.tap, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Run ops.conv, splitting decode items (rows 0..decode_rows, recorded in `hist`) from prefill items (`hist = 0`)
    /// so `e.hist` is never overwritten past decode rows during mixed passes.
    fn convRun(f: Forward, args: ops.ConvArgs, streams: usize, p: Plan) !void {
        if (args.hist != 0 and f.decode_items > 0 and f.decode_items < p.ni) {
            var dec = args;
            dec.rows = @intCast(p.decode_rows);
            try ops.conv(&f.m.ops, f.stream, dec, f.decode_items);
            var pf = args;
            pf.hist = 0;
            pf.rows = @intCast(p.n - p.decode_rows);
            pf.segs = args.segs + f.decode_items * 16;
            try ops.conv(&f.m.ops, f.stream, pf, p.ni - f.decode_items);
            return;
        }
        try ops.conv(&f.m.ops, f.stream, args, streams);
    }

    /// Each item's ids at its stream's next positions through every layer; the rows' logits land in b.logits (the
    /// last row's alone at row 0 for last_logits, or packed spans for logit_spans).
    pub fn run(f: Forward, st: *State, items: []const Item) !void {
        const p = try f.stage(st, items);
        try f.launch(st, p);
        advance(st, items);
    }

    /// The items' streams stand past their rows.
    pub fn advance(st: *State, items: []const Item) void {
        for (items) |it| st.pos[it.slot] += it.ids.len;
    }

    /// The call's ids, positions, segments and tiles uploaded (after the stream drains); launch runs on them.
    pub fn stage(f: Forward, st: *const State, items: []const Item) !Plan {
        const c = &f.w.config;
        var n: usize = 0;
        for (items) |it| {
            if (it.ids.len == 0 or st.pos[it.slot] + it.ids.len > f.shape.context) return error.Inkling2Rows;
            n += it.ids.len;
        }
        if (n == 0 or n > f.shape.rows or items.len > max_items or f.decode_items > items.len) return error.Inkling2Rows;
        const gpa = f.w.gpa;
        var host: std.ArrayList(u8) = .empty;
        defer host.deinit(gpa);
        for (items) |it| try host.appendSlice(gpa, std.mem.sliceAsBytes(it.ids));
        for (items) |it| for (0..it.ids.len) |i| try host.appendSlice(gpa, std.mem.asBytes(&@as(i32, @intCast(st.pos[it.slot] + i))));
        for (items, 0..) |it, j| for (0..it.ids.len) |_| try host.appendSlice(gpa, std.mem.asBytes(&@as(i32, @intCast(j))));
        var segs: [2][max_items]kernels.Seg = undefined;
        var cs: [max_items][4]i32 = undefined;
        var item_rows: [max_items]u32 = @splat(0);
        var last: usize = 0;
        var row0: usize = 0;
        var decode_rows: usize = 0;
        var prompt_fa2_sliding = items.len > 1;
        const per = [2]usize{ f.shape.kv * st.ring[0] * c.head_dim, f.shape.kv * st.ring[1] * c.head_dim };
        for (items, 0..) |it, j| {
            const p0 = st.pos[it.slot];
            for (0..2) |r| segs[r][j] = .{ .row0 = @intCast(row0), .n = @intCast(it.ids.len), .p0 = @intCast(p0), .pad = @intCast(it.slot), .off = @intCast(it.slot * per[r]) };
            cs[j] = .{ @intCast(row0), @intCast(it.ids.len), @intCast(it.slot), 0 };
            item_rows[j] = @intCast(it.ids.len);
            if (j < f.decode_items) {
                decode_rows += it.ids.len;
            } else if (it.ids.len < 64) {
                prompt_fa2_sliding = false;
            }
            last = @max(last, p0 + it.ids.len - 1);
            row0 += it.ids.len;
        }
        const ni = items.len;
        var tl: [8192]kernels.Tile = undefined;
        const nt = try kernels.tiles(segs[0][0..ni], c.group(), &tl);
        var decode_tiles: usize = 0;
        if (f.decode_items > 0) {
            for (segs[0][0..f.decode_items]) |sg| decode_tiles += kernels.tileCount(@intCast(sg.n), c.group());
        }
        const sp = stride(c, last);
        const gplan = try buildGlobalStripes(c, f.decode, f.decode_items, n, f.shape.heads, c.group(), f.b.parts.slots, last, segs[1][0..ni]);
        const nas: usize = if (!f.decode and ni == 1 and n > async_slice_rows) maxAsyncSlices(n) else 0;
        const lay = layoutFull(n, ni, nt, gplan.n_stripes, gplan.nm, nas);
        try host.appendNTimes(gpa, 0, lay.segs[0] - host.items.len);
        try host.appendSlice(gpa, std.mem.sliceAsBytes(segs[0][0..ni]));
        try host.appendSlice(gpa, std.mem.sliceAsBytes(segs[1][0..ni]));
        try host.appendSlice(gpa, std.mem.sliceAsBytes(cs[0..ni]));
        try host.appendSlice(gpa, std.mem.sliceAsBytes(tl[0..nt]));
        if (gplan.n_stripes > 0) try host.appendSlice(gpa, std.mem.sliceAsBytes(gplan.segs[0..gplan.n_stripes]));
        if (gplan.nm > 0) {
            var mono: [max_mono_tiles]kernels.Tile = undefined;
            for (0..gplan.nm) |t| mono[t] = .{ .seg = 0, .m0 = @intCast(t * kernels.tile_pairs) };
            try host.appendSlice(gpa, std.mem.sliceAsBytes(mono[0..gplan.nm]));
        }
        // Causal 2048-row micro-slice Seg/conv headers (row0 = 0 so per-slice intermediates stay L2-hot at offset 0)
        for (0..2) |kind| {
            for (0..nas) |sl| {
                const r0 = sl * async_slice_rows;
                const m = @min(async_slice_rows, n - r0);
                const sg = segs[kind][0];
                const one: kernels.Seg = .{ .row0 = 0, .n = @intCast(m), .p0 = sg.p0 + @as(i32, @intCast(r0)), .pad = sg.pad, .off = sg.off };
                try host.appendSlice(gpa, std.mem.asBytes(&one));
            }
        }
        if (nas > 0) try host.appendNTimes(gpa, 0, lay.async_conv - host.items.len);
        for (0..nas) |sl| {
            const r0 = sl * async_slice_rows;
            const m = @min(async_slice_rows, n - r0);
            const one_c = [4]i32{ 0, @intCast(m), cs[0][2], 0 };
            try host.appendSlice(gpa, std.mem.asBytes(&one_c));
        }
        std.debug.assert(host.items.len == lay.end);
        var p: Plan = .{
            .n = n,
            .ni = ni,
            .nt = nt,
            .last = last,
            .stride = sp,
            .stripe = gplan.stripe,
            .n_stripes = gplan.n_stripes,
            .nm = gplan.nm,
            .async_slices = nas,
            .slot0 = if (items.len > 0) items[0].slot else 0,
            .decode_rows = decode_rows,
            .decode_tiles = decode_tiles,
            .prompt_fa2_sliding = prompt_fa2_sliding and f.decode_items < ni,
            .item_rows = item_rows,
        };
        if (gplan.n_stripes > 0) @memcpy(p.stripes[0..gplan.n_stripes], gplan.meta[0..gplan.n_stripes]);
        try f.stream.synchronize(); // the previous call's kernels may still read the staged rows
        try f.b.ids.upload(0, host.items);
        return p;
    }

    /// A staged call's kernels only (no host work): a graph captures exactly this.
    pub fn launch(f: Forward, st: *const State, p: Plan) !void {
        const c = &f.w.config;
        const n = p.n;
        const h: usize = c.hidden;
        const s = f.stream;
        const k = &f.m.ops;
        const b = f.b;
        const base = b.ids.ptr;
        const lay = layoutFull(n, p.ni, p.nt, p.n_stripes, p.nm, p.async_slices);
        const async_roce = f.canAsyncRoce(p);
        if (f.canSpPrefill(p)) return f.launchSpPrefill(st, p, lay);
        var prof = PrefillProf.init(f.w.gpa, f.d, s, prefillProfEnabled() and !f.decode and f.w.share.rank == 0 and n >= 1024);
        defer prof.deinit();
        const exact = f.isExact();
        const exact_mix_v2 = exact and k.mix_cluster and k.mix_cl_c4608_v2 != null and h == 4608;
        var rows_by: [2]kernels.Rows = undefined;
        for (&rows_by, lay.segs) |*r, at| r.* = .{ .rows = @intCast(n), .heads = @intCast(f.shape.heads), .kv_heads = @intCast(f.shape.kv), .pos = base + n * 4, .seg_of = base + n * 8, .segs = base + at, .tiles = base + lay.tiles, .n_tiles = @intCast(p.nt), .last_pos = @intCast(p.last), .streams = @intCast(p.ni), .no_fp8_prompt = exact };
        const conv_segs = base + lay.conv;
        const streams = p.ni;
        try ops.embed(k, s, base, n, f.w.embed, f.w.embed_norm, b.x, h, c.eps);
        if (f.images) |im| try vision.splice(f.d, s, c.hidden, im.rows, im.spans, im.lo, im.lo + n, b.x);
        var nb: usize = 0;
        const hd: usize = c.head_dim;
        const kvw = f.shape.kv * hd;
        const can_fuse_roce_cm_r1 = !async_roce and n == 1 and h == 4608 and k.roce_fuse_cm and k.mix_cluster and k.mix_cl_c4608_v2 != null and f.canRoceAr(1) and (if (f.exchange.nccl.group) |g| g.canRoceConvMixC4608() else false);
        const can_fuse_roce_cm_mr = !async_roce and n >= 2 and n <= 8 and streams >= 1 and streams <= n and (f.decode_items == 0 or f.decode_items == p.ni) and h == 4608 and k.roce_cm_mr and k.mix_cluster and k.mix_cl_c4608_v2 != null and f.canRoceAr(n) and (if (f.exchange.nccl.group) |g| g.canRoceConvMixC4608Mr(n) else false);
        const can_fuse_roce_cm = can_fuse_roce_cm_r1 or can_fuse_roce_cm_mr;
        var attn_mix_fused = false;
        var final_mix_fused = false;
        // TF_INKLING2_DENSE_FP8 prompt GEMMs: layer 0's expansion now, each next layer's beside the one before
        const qp: ?*const Q8Prompt = if (!exact and n >= 16 and f.m.bf16_gemm != null and f.w.dense_fp8) if (f.m.q8_prompt) |*q| q else null else null;
        const mxfp8_qg = qp != null and n >= 128 and f.m.bf16_gemm.?.mxfp8_on;
        const mxfp8_o = mxfp8_qg and f.canRoceAr(n);
        if (qp) |q| try q.expand(k, s, &f.w.layers[0], 0, mxfp8_qg, mxfp8_o);
        try prof.start48L();
        for (f.w.layers, 0..) |*l, i| {
            try prof.mark(.other);
            if (qp) |q| {
                if (i > 0) try s.wait(q.ready[i % 2]); // layer i's expansion, made while layer i - 1 ran
                if (i + 1 < f.w.layers.len) {
                    // the other slot after layer i - 1's GEMMs (queued on s before this fork) read it
                    try q.fork.record(s);
                    try f.m.side.stream.wait(q.fork);
                    try q.expand(k, f.m.side.stream, &f.w.layers[i + 1], (i + 1) % 2, mxfp8_qg, mxfp8_o);
                    try q.ready[(i + 1) % 2].record(f.m.side.stream);
                }
            }
            if (f.taps) |t| if (tapAt(t, i)) |j| try f.tap(t, b.x, n, j);
            const global = l.kind == .global;
            var mix: ops.MixArgs = .{ .partial = b.x, .query = l.attn_query, .out = b.normed, .n_blocks = @intCast(nb), .partial_bf16 = 1, .nq = @intCast(l.nq), .rows = @intCast(n), .c = @intCast(h), .eps = c.eps };
            for (0..nb) |j| mix.blocks[j] = b.blocks + j * n * h * 2;
            mix.norm = l.norms;
            const pre: ?MixPlan = if (!exact_mix_v2 and b.pre != null and k.pre_on and ops.wideMix(n)) b.pre.? else null;
            try prof.mark(.mix_conv);
            if (!attn_mix_fused) {
                try ops.mixWithExact(k, s, mix, if (pre) |pp| pp.at(i, 0) else 0, exact);
            }
            attn_mix_fused = false;
            const xq = b.normed;
            const xk = if (global) b.normed + n * h * 2 else xq;
            const xv = if (global) b.normed + 2 * n * h * 2 else xq;
            const a = &l.attn;
            const sd = &f.m.side;
            const cv = st.conv[i];
            const hs = f.hist;
            var lay_i = f.shape.layer(c, i);
            // the caches' rings, whatever rows this call's scratch holds
            lay_i.ring = @intCast(st.ring[@intFromBool(global)]);
            const rows = rows_by[@intFromBool(global)];
            const prep: kernels.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = c.log_floor, .alpha = c.log_alpha, .eps = c.eps };
            // TF_INKLING2_REL_FUSED: a sliding prompt call's attention makes its biases in the tile (the same bits);
            // decode and verify calls keep the table (47.7 KB smem db4r lowers occupancy on small decode batches)
            const rp: ?[2]u64 = if (!exact and !global and kernels.fusesRel(&f.m.attn, st.cache(i))) .{ b.relo, a.rel_proj } else null;
            const preexp_need: usize = @as(usize, f.shape.kv) * lay_i.chunk * 256;
            const preexp_slab: u64 = if (!exact and global) blk: {
                if (b.exs_body_bytes >= preexp_need) break :blk b.exs.body;
                if (b.preexp_slab_on and b.moe_modelopt_scratch != 0 and b.moe_modelopt_scratch_bytes >= preexp_need) break :blk b.moe_modelopt_scratch;
                break :blk 0;
            } else 0;
            const boundary = i % c.block_layers == 0;
            var ao: Parts = undefined;
            var fused_o_cm = false;
            if (async_roce and global and b.deslice_global_on) {
                // De-sliced global attention (TF_INKLING2_DESLICE_GLOBAL=1): run full-M QKV (preserving distinct xq/xk/xv),
                // K/V convs, prep, relTable and attendWithSlab once (or in maximal p.stripes fitting b.parts.slots) so
                // tf_ink2_expand_kv4_fp8 runs once instead of 4x per global layer, then keep 2048-row micro-sliced
                // o_proj + Side.hi split-phase RoCE wait_reduce overlap.
                const hi = sd.hi.?;
                const group = f.exchange.nccl.group.?;
                try prof.mark(.qkv_dense);
                if (!mxfp8_qg) try f.proj(s, &sd.dense, a.r, null, exAt(qp, i, 3), xq, n, b.r, .bf16);
                try f.proj(s, &sd.dense, a.k, null, exAt(qp, i, 1), xk, n, b.kf, .f32);
                try f.proj(s, &sd.dense, a.v, null, exAt(qp, i, 2), xv, n, b.vf, .f32);
                try ops.rowdot(k, s, xq, a.sink, b.sink, n, f.shape.heads, h, true, false);
                try ops.rowdot(k, s, xk, a.k_proj, b.dk, n, f.shape.kv * c.conv, h, false, false);
                try ops.rowdot(k, s, xv, a.v_proj, b.dv, n, f.shape.kv * c.conv, h, false, false);
                if (mxfp8_qg) {
                    const g = &f.m.bf16_gemm.?;
                    const xb = try g.quantizeX(k, s, xq, n, h);
                    const wq = a.q.q8;
                    const wr = a.r.q8;
                    const wg = a.gate.q8;
                    try g.runMxfp8(s, n, wq.n, wq.k, xb.q, xb.s, qp.?.at(i % 2, 0), qp.?.scaleAt(i % 2, 0, wq), b.q);
                    try g.runMxfp8(s, n, wr.n, wr.k, xb.q, xb.s, qp.?.at(i % 2, 3), qp.?.scaleAt(i % 2, 3, wr), b.r);
                    try g.runMxfp8(s, n, wg.n, wg.k, xb.q, xb.s, qp.?.at(i % 2, 4), qp.?.scaleAt(i % 2, 4, wg), b.gate);
                } else {
                    try f.dense8(a.q, if (a.fp8) |q| q.q else null, exAt(qp, i, 0), xq, n, b.q, .bf16);
                    try f.dense8(a.gate, if (a.fp8) |q| q.gate else null, exAt(qp, i, 4), xq, n, b.gate, .bf16);
                }
                try prof.mark(.mix_conv);
                try ops.conv(k, s, .{ .hist = 0, .x = b.kf, .state = cv[0], .w = a.k_conv, .dyn = b.dk, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(n), .mode = 0, .out = b.kraw, .segs = conv_segs, .state_stride = @intCast(3 * kvw) }, 1);
                try ops.conv(k, s, .{ .hist = 0, .x = b.vf, .state = cv[1], .w = a.v_conv, .dyn = b.dv, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(n), .mode = 0, .out = b.vraw, .segs = conv_segs, .state_stride = @intCast(3 * kvw) }, 1);
                try prof.mark(.attn_glob);
                try kernels.prep(&f.m.attn, s, rows, lay_i, prep, .{ b.q, b.kraw, b.vraw, b.r }, .{ a.q_scale, a.rel_scale }, b.qo, b.relo, st.cache(i));
                try kernels.relTable(&f.m.attn, s, rows, b.relo, a.rel_proj, b.tab);
                if (p.n_stripes == 0) {
                    var gr = rows;
                    gr.no_split = true;
                    try kernels.attendWithSlab(&f.m.attn, s, gr, lay_i, p.stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, null, preexp_slab);
                } else {
                    const hh: usize = f.shape.heads;
                    for (p.stripes[0..p.n_stripes], 0..) |sm, j| {
                        const r0: usize = sm.row0;
                        var sr = rows;
                        sr.rows = sm.rows;
                        sr.streams = 1;
                        sr.pos = rows.pos + r0 * 4;
                        sr.seg_of = rows.seg_of + r0 * 4;
                        sr.segs = base + lay.stripes + j * @sizeOf(kernels.Seg);
                        sr.last_pos = sm.last_pos;
                        sr.no_split = true;
                        sr.no_prompt = false;
                        try kernels.attendWithSlab(&f.m.attn, s, sr, lay_i, sm.stride, b.parts.slots, b.qo + r0 * hh * hd * 2, st.cache(i), b.tab + r0 * hh * kernels.extent * 2, b.parts.o, b.parts.ml, b.sink + r0 * hh * 2, b.gate + r0 * hh * hd * 2, b.att + r0 * hh * hd * 2, null, preexp_slab);
                    }
                }
                var sl: usize = 0;
                while (sl < p.async_slices) : (sl += 1) {
                    const r0 = sl * async_slice_rows;
                    const m = @min(async_slice_rows, n - r0);
                    const att_s = b.att + r0 * f.shape.heads * hd * 2;
                    const ao_s = b.ao + r0 * h * 2;
                    try prof.mark(.o_proj_dense);
                    if (mxfp8_o and m >= 128) {
                        const g = &f.m.bf16_gemm.?;
                        const wo = a.o.q8;
                        const ob = try g.quantizeX(k, s, att_s, m, wo.k);
                        try g.runMxfp8(s, m, wo.n, wo.k, ob.q, ob.s, qp.?.at(i % 2, 5), qp.?.scaleAt(i % 2, 5, wo), ao_s);
                    } else {
                        try f.dense8(a.o, if (a.fp8) |q| q.o else null, if (mxfp8_o) 0 else exAt(qp, i, 5), att_s, m, ao_s, .bf16);
                    }
                    try prof.mark(.o_proj_roce);
                    if (sl > 0) try s.wait(sd.roce_done);
                    try group.allReduceBf16Stage(s, ao_s, ao_s, m * h * 2);
                    try sd.roce_stage.record(s);
                    try hi.wait(sd.roce_stage);
                    try group.allReduceBf16WaitReduce(hi, ao_s, ao_s, m * h * 2);
                    try sd.roce_done.record(hi);
                }
                if (boundary) {
                    try prof.mark(.mix_conv);
                    if (nb == ops.max_blocks) return error.Inkling2Blocks;
                    try copy(f.d, b.blocks + nb * n * h * 2, b.x, n * h * 2, s);
                    if (pre) |pp| try ops.mixPre(k, s, b.blocks + nb * n * h * 2, pp.qs[nb], pp.nq[nb], n, h, pp.store[nb]);
                    nb += 1;
                }
                try prof.mark(.o_proj_roce);
                try s.wait(sd.roce_done);
                ao = .{ .x = b.ao, .parts = 1, .stride = 0, .bf16 = true };
            } else if (async_roce) {
                // Causal 2048-row micro-slices overlapping o_proj split-phase RoCE wait_reduce of slice sl
                // on Side.hi (<=8 CTAs) with Dense+Conv+CausalAttn+o_proj of slice sl+1 on main stream.
                const hi = sd.hi.?;
                const group = f.exchange.nccl.group.?;
                var sl: usize = 0;
                while (sl < p.async_slices) : (sl += 1) {
                    const r0 = sl * async_slice_rows;
                    const m = @min(async_slice_rows, n - r0);
                    const xq_s = xq + r0 * h * 2;
                    const xk_s = xk + r0 * h * 2;
                    const xv_s = xv + r0 * h * 2;
                    const ao_s = b.ao + r0 * h * 2;
                    const sl_conv_segs = base + lay.async_conv + sl * 16;
                    const mxfp8_sl = mxfp8_qg and m >= 128;
                    try prof.mark(.qkv_dense);
                    if (!mxfp8_sl) try f.proj(s, &sd.dense, a.r, null, if (mxfp8_qg) 0 else exAt(qp, i, 3), xq_s, m, b.r, .bf16);
                    try f.proj(s, &sd.dense, a.k, null, exAt(qp, i, 1), xk_s, m, b.kf, .f32);
                    try f.proj(s, &sd.dense, a.v, null, exAt(qp, i, 2), xv_s, m, b.vf, .f32);
                    try ops.rowdot(k, s, xq_s, a.sink, b.sink, m, f.shape.heads, h, true, false);
                    if (global) {
                        try ops.rowdot(k, s, xk_s, a.k_proj, b.dk, m, f.shape.kv * c.conv, h, false, false);
                        try ops.rowdot(k, s, xv_s, a.v_proj, b.dv, m, f.shape.kv * c.conv, h, false, false);
                    }
                    if (mxfp8_sl) {
                        const g = &f.m.bf16_gemm.?;
                        const xb = try g.quantizeX(k, s, xq_s, m, h);
                        const wq = a.q.q8;
                        const wr = a.r.q8;
                        const wg = a.gate.q8;
                        try g.runMxfp8(s, m, wq.n, wq.k, xb.q, xb.s, qp.?.at(i % 2, 0), qp.?.scaleAt(i % 2, 0, wq), b.q);
                        try g.runMxfp8(s, m, wr.n, wr.k, xb.q, xb.s, qp.?.at(i % 2, 3), qp.?.scaleAt(i % 2, 3, wr), b.r);
                        try g.runMxfp8(s, m, wg.n, wg.k, xb.q, xb.s, qp.?.at(i % 2, 4), qp.?.scaleAt(i % 2, 4, wg), b.gate);
                    } else {
                        try f.dense8(a.q, if (a.fp8) |q| q.q else null, if (mxfp8_qg) 0 else exAt(qp, i, 0), xq_s, m, b.q, .bf16);
                        try f.dense8(a.gate, if (a.fp8) |q| q.gate else null, if (mxfp8_qg) 0 else exAt(qp, i, 4), xq_s, m, b.gate, .bf16);
                    }
                    // Strictly causal K/V short convs update cv[0]/cv[1] in order across micro-slices (0-ULP identical)
                    try prof.mark(.mix_conv);
                    try ops.conv(k, s, .{ .hist = 0, .x = b.kf, .state = cv[0], .w = a.k_conv, .dyn = if (global) b.dk else 0, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(m), .mode = 0, .out = b.kraw, .segs = sl_conv_segs, .state_stride = @intCast(3 * kvw) }, 1);
                    try ops.conv(k, s, .{ .hist = 0, .x = b.vf, .state = cv[1], .w = a.v_conv, .dyn = if (global) b.dv else 0, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(m), .mode = 0, .out = b.vraw, .segs = sl_conv_segs, .state_stride = @intCast(3 * kvw) }, 1);
                    const sr: kernels.Rows = .{
                        .rows = @intCast(m),
                        .heads = @intCast(f.shape.heads),
                        .kv_heads = @intCast(f.shape.kv),
                        .pos = rows.pos + r0 * 4,
                        .seg_of = rows.seg_of + r0 * 4,
                        .segs = base + lay.async_segs[@intFromBool(global)] + sl * @sizeOf(kernels.Seg),
                        .tiles = base + lay.tiles,
                        .n_tiles = @intCast(kernels.tileCount(m, c.group())),
                        .last_pos = @intCast(p.last + 1 - n + r0 + m - 1),
                        .streams = 1,
                        .no_split = m > kernels.split_rows,
                    };
                    try prof.mark(if (global) .attn_glob else .attn_swa);
                    try kernels.prep(&f.m.attn, s, sr, lay_i, prep, .{ b.q, b.kraw, b.vraw, b.r }, .{ a.q_scale, a.rel_scale }, b.qo, b.relo, st.cache(i));
                    if (rp == null) try kernels.relTable(&f.m.attn, s, sr, b.relo, a.rel_proj, b.tab);
                    const att_stride: u32 = if (global) p.stride else kernels.slotsFor(lay_i, 1);
                    try kernels.attendWithSlab(&f.m.attn, s, sr, lay_i, att_stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, rp, preexp_slab);
                    try prof.mark(.o_proj_dense);
                    if (mxfp8_o and m >= 128) {
                        const g = &f.m.bf16_gemm.?;
                        const wo = a.o.q8;
                        const ob = try g.quantizeX(k, s, b.att, m, wo.k);
                        try g.runMxfp8(s, m, wo.n, wo.k, ob.q, ob.s, qp.?.at(i % 2, 5), qp.?.scaleAt(i % 2, 5, wo), ao_s);
                    } else {
                        try f.dense8(a.o, if (a.fp8) |q| q.o else null, if (mxfp8_o) 0 else exAt(qp, i, 5), b.att, m, ao_s, .bf16);
                    }
                    // Wait for previous slice's wait_reduce to advance K_EPOCH (already complete during slice sl compute)
                    try prof.mark(.o_proj_roce);
                    if (sl > 0) try s.wait(sd.roce_done);
                    try group.allReduceBf16Stage(s, ao_s, ao_s, m * h * 2);
                    try sd.roce_stage.record(s);
                    try hi.wait(sd.roce_stage);
                    try group.allReduceBf16WaitReduce(hi, ao_s, ao_s, m * h * 2);
                    try sd.roce_done.record(hi);
                }
                if (boundary) {
                    try prof.mark(.mix_conv);
                    if (nb == ops.max_blocks) return error.Inkling2Blocks;
                    try copy(f.d, b.blocks + nb * n * h * 2, b.x, n * h * 2, s);
                    if (pre) |pp| try ops.mixPre(k, s, b.blocks + nb * n * h * 2, pp.qs[nb], pp.nq[nb], n, h, pp.store[nb]);
                    nb += 1;
                }
                try prof.mark(.o_proj_roce);
                try s.wait(sd.roce_done);
                ao = .{ .x = b.ao, .parts = 1, .stride = 0, .bf16 = true };
            } else {
                // prompt rows run the narrow projections on the main stream: one GEMM scratch, and they fill the GPU alone
                try prof.mark(.qkv_dense);
                const ss = if (!exact and ((f.m.prompt != null and n >= prompt_dense.min_rows) or (f.m.bf16_gemm != null and n >= 16))) s else sd.stream;
                // TF_INKLING2_Q8_TC / TF_INKLING2_Q8_MERGE: decode rows' five 8-bit projections in one grid on main stream
                const all_q8 = a.q == .q8 and a.gate == .q8 and a.r == .q8 and a.k == .q8 and a.v == .q8;
                const any_q4 = all_q8 and (a.q.q8.q4 or a.gate.q8.q4 or a.r.q8.q4 or a.k.q8.q4 or a.v.q8.q4);
                const merged_tc = exact and n >= 1 and n <= ops.q8_tc_rows_max and k.q8_tc and a.fp8 == null and all_q8;
                const merged = merged_tc or (!any_q4 and exact and n == 1 and k.q8_merge and a.fp8 == null and all_q8);
                try sd.fork.record(s);
                try ss.wait(sd.fork);
                if (!merged) {
                    if (!mxfp8_qg) try f.proj(ss, &sd.dense, a.r, null, exAt(qp, i, 3), xq, n, b.r, .bf16);
                    try f.proj(ss, &sd.dense, a.k, null, exAt(qp, i, 1), xk, n, b.kf, .f32);
                    try f.proj(ss, &sd.dense, a.v, null, exAt(qp, i, 2), xv, n, b.vf, .f32);
                }
                try ops.rowdot(k, ss, xq, a.sink, b.sink, n, f.shape.heads, h, true, false);
                if (global) {
                    try ops.rowdot(k, ss, xk, a.k_proj, b.dk, n, f.shape.kv * c.conv, h, false, false);
                    try ops.rowdot(k, ss, xv, a.v_proj, b.dv, n, f.shape.kv * c.conv, h, false, false);
                }
                try sd.join.record(ss);
                if (merged) {
                    const calls = [_]ops.Q8Call{
                        .{ .x = xq, .w = a.q.q8, .out = b.q, .out_bf16 = true },
                        .{ .x = xq, .w = a.gate.q8, .out = b.gate, .out_bf16 = true },
                        .{ .x = xq, .w = a.r.q8, .out = b.r, .out_bf16 = true },
                        .{ .x = xk, .w = a.k.q8, .out = b.kf, .out_bf16 = false },
                        .{ .x = xv, .w = a.v.q8, .out = b.vf, .out_bf16 = false },
                    };
                    if (merged_tc) try ops.q8TcSet(k, s, n, &calls) else try ops.q8dotSet(k, s, &calls);
                } else if (mxfp8_qg) {
                    const g = &f.m.bf16_gemm.?;
                    const xb = try g.quantizeX(k, s, xq, n, h);
                    const wq = a.q.q8;
                    const wr = a.r.q8;
                    const wg = a.gate.q8;
                    try g.runMxfp8(s, n, wq.n, wq.k, xb.q, xb.s, qp.?.at(i % 2, 0), qp.?.scaleAt(i % 2, 0, wq), b.q);
                    try g.runMxfp8(s, n, wr.n, wr.k, xb.q, xb.s, qp.?.at(i % 2, 3), qp.?.scaleAt(i % 2, 3, wr), b.r);
                    try g.runMxfp8(s, n, wg.n, wg.k, xb.q, xb.s, qp.?.at(i % 2, 4), qp.?.scaleAt(i % 2, 4, wg), b.gate);
                } else {
                    try f.dense8(a.q, if (a.fp8) |q| q.q else null, exAt(qp, i, 0), xq, n, b.q, .bf16);
                    try f.dense8(a.gate, if (a.fp8) |q| q.gate else null, exAt(qp, i, 4), xq, n, b.gate, .bf16);
                }
                try s.wait(sd.join);
                // TF_INKLING2_L2_STAGE: decode calls stage this layer's 8-bit/4-bit o into L2 from the side stream beside
                // prep and attention (hints only; post-loop join below closes layer 47 cleanly for CUDA graph capture).
                if (f.decode and f.m.launches.l2_stage) switch (a.o) {
                    .q8 => |q| {
                        try sd.fork.record(s);
                        try sd.stream.wait(sd.fork);
                        const cbytes: usize = if (q.q4) @as(usize, q.n) * (q.k / 2) else @as(usize, q.n) * q.k;
                        const grp: usize = if (q.q4) ops.q4_group else ops.q8_group;
                        const sbytes: usize = @as(usize, q.n) * (@as(usize, q.k) / grp) * 4;
                        try ops.l2Prefetch(k, sd.stream, q.codes, cbytes);
                        try ops.l2Prefetch(k, sd.stream, q.scale, sbytes);
                    },
                    else => {},
                };
                if (kernels.convPreps(&f.m.attn, n)) {
                    try prof.mark(if (global) .attn_glob else .attn_swa);
                    const cp: kernels.ConvPrep = .{ .segs = conv_segs, .n_streams = @intCast(streams), .state_stride = @intCast(3 * kvw), .k_state = cv[0], .v_state = cv[1], .k_w = a.k_conv, .v_w = a.v_conv, .k_dyn = if (global) b.dk else 0, .v_dyn = if (global) b.dv else 0, .k_hist = histAt(hs, i, 0), .v_hist = histAt(hs, i, 1) };
                    if (st.cache(i).int4 and rp == null) {
                        // decode/verify int4 calls without rel_fused: K/V convs + prep4 + rel_table in one launch (0-ULP identical)
                        try kernels.prepConvRel4(&f.m.attn, s, rows, lay_i, prep, .{ b.q, b.kf, b.vf, b.r }, .{ a.q_scale, a.rel_scale }, b.qo, b.relo, a.rel_proj, b.tab, st.cache(i), cp);
                    } else {
                        // decode-sized calls: the K and V convs inside prep's launch (the same bits, two launches fewer)
                        try kernels.prepConv(&f.m.attn, s, rows, lay_i, prep, .{ b.q, b.kf, b.vf, b.r }, .{ a.q_scale, a.rel_scale }, b.qo, b.relo, st.cache(i), cp);
                        if (rp == null) try kernels.relTable(&f.m.attn, s, rows, b.relo, a.rel_proj, b.tab);
                    }
                } else {
                    try prof.mark(.mix_conv);
                    try f.convRun(.{ .hist = histAt(hs, i, 0), .x = b.kf, .state = cv[0], .w = a.k_conv, .dyn = if (global) b.dk else 0, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(n), .mode = 0, .out = b.kraw, .segs = conv_segs, .state_stride = @intCast(3 * kvw) }, streams, p);
                    try f.convRun(.{ .hist = histAt(hs, i, 1), .x = b.vf, .state = cv[1], .w = a.v_conv, .dyn = if (global) b.dv else 0, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(n), .mode = 0, .out = b.vraw, .segs = conv_segs, .state_stride = @intCast(3 * kvw) }, streams, p);
                    try prof.mark(if (global) .attn_glob else .attn_swa);
                    try kernels.prep(&f.m.attn, s, rows, lay_i, prep, .{ b.q, b.kraw, b.vraw, b.r }, .{ a.q_scale, a.rel_scale }, b.qo, b.relo, st.cache(i));
                    if (rp == null) try kernels.relTable(&f.m.attn, s, rows, b.relo, a.rel_proj, b.tab);
                }
                if (p.n_stripes == 0) {
                    try kernels.attendWithSlab(&f.m.attn, s, rows, lay_i, p.stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, rp, preexp_slab);
                } else if (!global) {
                    const sl_stride = kernels.slotsFor(lay_i, 1);
                    const fa2_ok = p.ni > 1 and p.prompt_fa2_sliding and rp != null and f.m.attn.fa2_sliding and st.cache(i).int4 and
                        lay_i.window <= kernels.extent and lay_i.ring % kernels.tile_keys == 0 and f.shape.heads / f.shape.kv >= 6;
                    if (fa2_ok) {
                        if (p.decode_rows > 0) {
                            var dr = rows;
                            dr.rows = @intCast(p.decode_rows);
                            dr.n_tiles = @intCast(p.decode_tiles);
                            dr.streams = @intCast(f.decode_items);
                            try kernels.attend(&f.m.attn, s, dr, lay_i, sl_stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, rp);
                        }
                        for (f.decode_items..p.ni) |j| {
                            var sr = rows;
                            sr.rows = p.item_rows[j];
                            sr.streams = 1;
                            sr.segs = base + lay.segs[0] + j * @sizeOf(kernels.Seg);
                            try kernels.attend(&f.m.attn, s, sr, lay_i, sl_stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, rp);
                        }
                    } else {
                        // a striped call's sliding layers: every row at once, partials for the window's chunks alone
                        try kernels.attend(&f.m.attn, s, rows, lay_i, sl_stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, rp);
                    }
                } else {
                    // per-item global stripes: prompt stripes use prompt4_fp8_preexp; piggybacked decode stripes use split/attn_db4
                    const hh: usize = f.shape.heads;
                    for (p.stripes[0..p.n_stripes], 0..) |sm, j| {
                        const r0: usize = sm.row0;
                        const m: usize = sm.rows;
                        var sr = rows;
                        sr.rows = sm.rows;
                        sr.streams = 1;
                        sr.pos = rows.pos + r0 * 4;
                        sr.seg_of = rows.seg_of + r0 * 4;
                        sr.segs = base + lay.stripes + j * @sizeOf(kernels.Seg);
                        sr.last_pos = sm.last_pos;
                        if (sm.allow_split) {
                            sr.no_split = false;
                            sr.no_prompt = true;
                            sr.tiles = base + lay.mono_tiles;
                            sr.n_tiles = @intCast(kernels.tileCount(m, c.group()));
                        } else {
                            sr.no_split = true;
                            sr.no_prompt = false;
                        }
                        const slab = if (sm.allow_split) @as(u64, 0) else preexp_slab;
                        try kernels.attendWithSlab(&f.m.attn, s, sr, lay_i, sm.stride, b.parts.slots, b.qo + r0 * hh * hd * 2, st.cache(i), b.tab + r0 * hh * kernels.extent * 2, b.parts.o, b.parts.ml, b.sink + r0 * hh * 2, b.gate + r0 * hh * hd * 2, b.att + r0 * hh * hd * 2, null, slab);
                    }
                }
                const ar_bf16 = f.canRoceAr(n);
                if (!ar_bf16 and f.w.share.world > 1) try b.ensureFp32Fallback(f.d, s);
                try prof.mark(.o_proj_dense);
                if (mxfp8_o and ar_bf16) {
                    const g = &f.m.bf16_gemm.?;
                    const wo = a.o.q8;
                    const ob = try g.quantizeX(k, s, b.att, n, wo.k);
                    try g.runMxfp8(s, n, wo.n, wo.k, ob.q, ob.s, qp.?.at(i % 2, 5), qp.?.scaleAt(i % 2, 5, wo), b.ao);
                } else if (ar_bf16) {
                    try f.dense8(a.o, if (a.fp8) |q| q.o else null, exAt(qp, i, 5), b.att, n, b.ao, .bf16);
                } else {
                    try f.dense8(a.o, if (a.fp8) |q| q.o else null, exAt(qp, i, 5), b.att, n, f.slot(b.ao, n), .f32);
                }
                // TF_INKLING2_L2_STAGE: and the router's rows beside the exchange, the conv and the mlp mix
                if (f.decode and f.m.launches.l2_stage) {
                    try sd.fork.record(s);
                    try sd.stream.wait(sd.fork);
                    if (l.router_q8) |rq| {
                        try ops.l2Prefetch(k, sd.stream, rq.codes, @as(usize, rq.n) * rq.k);
                        try ops.l2Prefetch(k, sd.stream, rq.scale, @as(usize, rq.n) * (@as(usize, rq.k) / ops.q8_group) * 4);
                    } else {
                        try ops.l2Prefetch(k, sd.stream, l.router, @as(usize, c.experts) * h * 2);
                    }
                }
                try prof.mark(.o_proj_roce);
                if (can_fuse_roce_cm and ar_bf16 and (nb + @intFromBool(boundary)) <= ops.max_blocks) {
                    try f.runRoceConvMix(s, .{
                        .ar_in = b.ao,
                        .blocks_base = b.blocks,
                        .bx = b.x,
                        .resid = b.resid,
                        .conv_state = cv[2],
                        .conv_w = l.attn_conv,
                        .conv_hist = histAt(hs, i, 2),
                        .conv_segs = conv_segs,
                        .mix_query = l.mlp_query,
                        .mix_norm0 = l.mlp_norm,
                        .mix_norm1 = 0,
                        .mix_norm2 = 0,
                        .mix_out = b.normed,
                        .nb_before = @intCast(nb),
                        .boundary = @intFromBool(boundary),
                        .mode = 1,
                        .eps = c.eps,
                    }, n, streams, 1);
                    if (boundary) nb += 1;
                    fused_o_cm = true;
                } else {
                    ao = if (ar_bf16) blk: {
                        try f.exchange.nccl.group.?.allReduceBf16(s, b.ao, b.ao, n * h * 2);
                        break :blk .{ .x = b.ao, .parts = 1, .stride = 0, .bf16 = true };
                    } else try f.summed(b.ao, n, b.moe);
                    if (boundary) {
                        try prof.mark(.mix_conv);
                        if (nb == ops.max_blocks) return error.Inkling2Blocks;
                        try copy(f.d, b.blocks + nb * n * h * 2, b.x, n * h * 2, s);
                        // TF_INKLING2_MIX_PRE: the new block's rr and its scores against every later mix query, once
                        if (pre) |pp| try ops.mixPre(k, s, b.blocks + nb * n * h * 2, pp.qs[nb], pp.nq[nb], n, h, pp.store[nb]);
                        nb += 1;
                    }
                }
            }
            if (!fused_o_cm) {
                try prof.mark(.mix_conv);
                try f.convRun(.{ .hist = histAt(hs, i, 2), .x = ao.x, .parts = ao.parts, .part_stride = ao.stride, .x_bf16 = @intFromBool(ao.bf16), .state = cv[2], .w = l.attn_conv, .base = if (boundary) 0 else b.x, .resid = b.resid, .round_in = @intFromBool(!ao.bf16), .c = @intCast(h), .rows = @intCast(n), .mode = 1, .segs = conv_segs, .state_stride = @intCast(3 * h) }, streams, p);
                var mm: ops.MixArgs = .{ .partial = b.resid, .query = l.mlp_query, .out = b.normed, .n_blocks = @intCast(nb), .partial_bf16 = 0, .nq = 1, .rows = @intCast(n), .c = @intCast(h), .eps = c.eps };
                for (0..nb) |j| mm.blocks[j] = b.blocks + j * n * h * 2;
                mm.norm[0] = l.mlp_norm;
                try ops.mixWithExact(k, s, mm, if (pre) |pp| pp.at(i, 1) else 0, exact);
            }
            try prof.mark(.router);
            if (l.router_q8) |rq| {
                const q_bytes = n * f.shape.heads * hd * 2;
                const r_bytes = @as(usize, c.experts) * h * 2;
                if (!exact and n >= 32 and k.router_gemm and f.m.bf16_gemm != null and q_bytes >= r_bytes) {
                    try ops.q8Expand(k, s, rq, b.q);
                    try f.m.bf16_gemm.?.run(s, .{ .ptr = b.q, .n = @intCast(c.experts), .k = @intCast(h) }, b.normed, n, b.scores, true);
                    try ops.topkSig(k, s, b.scores, l.bias, b.pick, b.wts, n, c.experts, c.topk, c.route_scale);
                } else {
                    var r0: usize = 0;
                    while (r0 < n) : (r0 += ops.q8_tc_rows_max) {
                        const m = @min(ops.q8_tc_rows_max, n - r0);
                        try ops.routeQ8(k, s, b.normed + r0 * h * 2, rq, b.scores + r0 * c.experts * 4, l.bias, b.pick + r0 * c.topk * 4, b.wts + r0 * c.topk * 4, b.route_done, m, c.topk, c.route_scale);
                    }
                }
            } else if (exact and ops.routes(k, @min(n, ops.q8_tc_rows_max), c.experts, h, c.topk) and @min(n, ops.q8_tc_rows_max) * 4 <= stage_tail) {
                var r0: usize = 0;
                while (r0 < n) : (r0 += ops.q8_tc_rows_max) {
                    const m = @min(ops.q8_tc_rows_max, n - r0);
                    try ops.route(k, s, b.normed + r0 * h * 2, l.router, b.scores + r0 * c.experts * 4, l.bias, b.pick + r0 * c.topk * 4, b.wts + r0 * c.topk * 4, b.route_done, m, c.experts, h, c.topk, c.route_scale);
                }
            } else if (ops.routes(k, n, c.experts, h, c.topk) and n * 4 <= stage_tail) {
                try ops.route(k, s, b.normed, l.router, b.scores, l.bias, b.pick, b.wts, b.route_done, n, c.experts, h, c.topk, c.route_scale);
            } else if (!exact and n >= 32 and k.router_gemm and f.m.bf16_gemm != null) {
                try f.m.bf16_gemm.?.run(s, .{ .ptr = l.router, .n = @intCast(c.experts), .k = @intCast(h) }, b.normed, n, b.scores, true);
                try ops.topkSig(k, s, b.scores, l.bias, b.pick, b.wts, n, c.experts, c.topk, c.route_scale);
            } else {
                try ops.rowdot(k, s, b.normed, l.router, b.scores, n, c.experts, h, false, true);
                try ops.topk(k, s, b.scores, l.bias, b.pick, b.wts, n, c.experts, c.topk, c.route_scale);
            }
            // TF_INKLING2_MOE_PIPE: one tiled experts call leaves its slot combine to pipedReduce
            var pending: ?experts.Combine = null;
            const piped = f.pipes(n) and b.expert_rows >= n and l.experts == .exl3;
            // Decode/verify and exact_mode short-prompt passes stay on grouped EXL3 decode kernels
            // (`w <= b.exs.grouped_rows`, `< prompt_from`) for 0-ULP bit-exactness vs rows=1 / solo prefill.
            const ex_step: usize = if (exact and l.experts == .exl3 and b.exs.grouped_rows > 0) @min(b.expert_rows, b.exs.grouped_rows) else b.expert_rows;
            const want_moe_bf16 = !piped and f.canRoceAr(n) and l.experts == .exl3 and
                (b.expert_rows >= n or (exact and f.m.experts.hasCombineBf16()));
            const moe_direct_bf16 = switch (l.experts) {
                .exl3 => |ex| want_moe_bf16 and blk: {
                    var check_r0: usize = 0;
                    while (check_r0 < n) : (check_r0 += ex_step) {
                        const cw = @min(ex_step, n - check_r0);
                        if (!experts.willWriteBf16(&f.m.experts, ex.layer, cw, c.topk, true, !exact)) break :blk false;
                    }
                    break :blk true;
                },
                .modelopt => false,
            };
            const moe_async_roce = async_roce and moe_direct_bf16 and b.expert_rows >= n and switch (l.experts) {
                .exl3 => |ex| experts.canMxfp8AsyncCombine(&f.m.experts, ex.layer, n, c.topk, !exact),
                .modelopt => false,
            };
            if (!moe_direct_bf16 and f.w.share.world > 1) try b.ensureFp32Fallback(f.d, s);
            const out = if (moe_direct_bf16) b.moe else f.slot(b.moe, n);
            const out_elem_bytes: usize = if (moe_direct_bf16) 2 else 4;
            var moe_is_bf16 = false;
            var mo: Parts = undefined;
            if (moe_async_roce) {
                const ex = l.experts.exl3;
                const caps: experts.Caps = .{ .gate = c.gate_softcap, .up = c.up_softcap };
                const group = f.exchange.nccl.group.?;
                const hi = sd.hi orelse sd.stream;
                // Unified persistent M-loop MXFP8 MoE: when TF_INKLING2_MOE_BAND2=1 (default) and h == 4608,
                // split dn into two 9cb (2304-col) bands in disjoint halves of sc.body (0 B extra VRAM),
                // overlapping Band 0 compact combine + RoCE AR on Side.hi behind Band 1 dn (0-ULP on BF16).
                if (b.moe_band2_on and h == 4608 and c.topk == 8) {
                    const band_cbs: usize = 9;
                    const band_cols: usize = band_cbs * 256;
                    const band_packs: usize = band_cols / 8;
                    const out_packs: usize = h / 8;
                    const max_roce = group.maxRoceSliceBytes();
                    const chunk_rows = @max(@as(usize, 1), @min(n, max_roce / (band_cols * 2)));
                    // b.ao (n * 4608 * 2 B) is dead during MoE: hold contiguous Band 0 & Band 1 combined rows.
                    const tmp_b0 = b.ao;
                    const tmp_b1 = b.ao + n * band_cols * 2;
                    try prof.mark(.moe_exl3_gu_dn);
                    const bp = try experts.runMxfp8Gu(&f.m.experts, s, ex.layer, caps, ex.bits, b.normed, h, b.pick, n, b.exs, false, band_cbs, b.moe_fp8_y_on);
                    try experts.runMxfp8DownBand(&f.m.experts, s, ex.layer, bp, 0);
                    try sd.band0_done.record(s);
                    try hi.wait(sd.band0_done);
                    try experts.combineBand(&f.m.experts, hi, bp, 0, b.wts, tmp_b0, band_cols, 0, 0, n);
                    var r_b0: usize = 0;
                    while (r_b0 < n) : (r_b0 += chunk_rows) {
                        const m_c = @min(chunk_rows, n - r_b0);
                        try group.allReduceBf16BandStage(hi, tmp_b0 + r_b0 * band_cols * 2, m_c * band_cols * 2);
                        try group.allReduceBf16BandWaitReduce(hi, tmp_b0 + r_b0 * band_cols * 2, b.moe + r_b0 * h * 2, out_packs, 0, band_packs, m_c, true);
                    }
                    try sd.roce0_done.record(hi);

                    try experts.runMxfp8DownBand(&f.m.experts, s, ex.layer, bp, 1);
                    try prof.mark(.moe_combine_roce);
                    try experts.combineBand(&f.m.experts, s, bp, 1, b.wts, tmp_b1, band_cols, 0, 0, n);
                    try s.wait(sd.roce0_done);
                    var r_b1: usize = 0;
                    while (r_b1 < n) : (r_b1 += chunk_rows) {
                        const m_c = @min(chunk_rows, n - r_b1);
                        try group.allReduceBf16BandStage(s, tmp_b1 + r_b1 * band_cols * 2, m_c * band_cols * 2);
                        try group.allReduceBf16BandWaitReduce(s, tmp_b1 + r_b1 * band_cols * 2, b.moe + r_b1 * h * 2, out_packs, band_packs, band_packs, m_c, false);
                    }
                } else {
                    try prof.mark(.moe_exl3_gu_dn);
                    try experts.runMxfp8NoCombine(&f.m.experts, s, ex.layer, caps, ex.bits, b.normed, h, b.pick, n, b.exs);
                    try prof.mark(.moe_combine_roce);
                    for (0..p.async_slices) |sl| {
                        const sl_r0 = sl * async_slice_rows;
                        const sl_m = @min(async_slice_rows, n - sl_r0);
                        const moe_s = b.moe + sl_r0 * h * 2;
                        try experts.combineSliceBf16(&f.m.experts, s, b.exs, b.wts, moe_s, h, sl_r0, sl_m);
                        if (sl > 0) try s.wait(sd.roce_done);
                        try group.allReduceBf16Stage(s, moe_s, moe_s, sl_m * h * 2);
                        try sd.roce_stage.record(s);
                        try hi.wait(sd.roce_stage);
                        try group.allReduceBf16WaitReduce(hi, moe_s, moe_s, sl_m * h * 2);
                        try sd.roce_done.record(hi);
                    }
                    try s.wait(sd.roce_done);
                }
                mo = .{ .x = b.moe, .parts = 1, .stride = 0, .bf16 = true };
            } else {
                try prof.mark(.moe_exl3_gu_dn);
                var r0: usize = 0;
                while (r0 < n) : (r0 += ex_step) {
                    const w = @min(ex_step, n - r0);
                    const caps: experts.Caps = .{ .gate = c.gate_softcap, .up = c.up_softcap };
                    const sel = r0 * c.topk * 4;
                    switch (l.experts) {
                        .exl3 => |ex| {
                            if (!b.exs.has_xu and w >= experts.prompt_from and (piped or !experts.usesCompactMxfp8(&f.m.experts, ex.layer, w, c.topk, true, !exact))) {
                                try b.ensureExsFull(f.d, s);
                            }
                            if (piped) {
                                pending = try experts.runSplit(&f.m.experts, s, ex.layer, caps, ex.bits, b.normed + r0 * h * 2, h, .bf16, b.pick + sel, b.wts + sel, w, out + r0 * h * 4, b.exs);
                            } else if (moe_direct_bf16) {
                                moe_is_bf16 = try experts.runMaybeBf16With(&f.m.experts, s, ex.layer, caps, ex.bits, b.normed + r0 * h * 2, h, .bf16, b.pick + sel, b.wts + sel, w, out + r0 * h * out_elem_bytes, b.exs, true, !exact);
                            } else {
                                _ = try experts.runMaybeBf16With(&f.m.experts, s, ex.layer, caps, ex.bits, b.normed + r0 * h * 2, h, .bf16, b.pick + sel, b.wts + sel, w, out + r0 * h * 4, b.exs, false, !exact);
                            }
                        },
                        .modelopt => |ml| if (exact)
                            try modelopt.runF32Decode(&f.m.moe_modelopt.?, s, ml, caps, b.normed + r0 * h * 2, h, b.pick + sel, b.wts + sel, w, c.topk, out + r0 * h * 4, b.moe_modelopt_scratch)
                        else
                            try modelopt.runF32(&f.m.moe_modelopt.?, s, ml, caps, b.normed + r0 * h * 2, h, b.pick + sel, b.wts + sel, w, c.topk, out + r0 * h * 4, b.moe_modelopt_scratch),
                    }
                }
                // TF_INKLING2_L2_PREFETCH: the next layer's 8-bit q into L2 from the side stream, beside this layer's
                // exchange, conv and the next mix (the next layer's r, k and v on the side stream follow it, and their
                // join brings it back to the main stream before the q projection's end)
                if (f.decode and f.m.launches.l2_prefetch > 0 and i + 1 < f.w.layers.len) switch (f.w.layers[i + 1].attn.q) {
                    .q8 => |q| {
                        try sd.fork.record(s);
                        try sd.stream.wait(sd.fork);
                        const cbytes: usize = if (q.q4) @as(usize, q.n) * (q.k / 2) else @as(usize, q.n) * q.k;
                        try ops.l2Prefetch(k, sd.stream, q.codes, @min(cbytes, f.m.launches.l2_prefetch));
                    },
                    else => {},
                };
                try prof.mark(.moe_combine_roce);
                var fused_mlp_cm = false;
                if (can_fuse_roce_cm and moe_is_bf16 and out == b.moe and nb <= ops.max_blocks) {
                    if (i + 1 < f.w.layers.len) {
                        const nl = &f.w.layers[i + 1];
                        if (nl.nq == 1 or nl.nq == 3) {
                            try f.runRoceConvMix(f.stream, .{
                                .ar_in = out,
                                .blocks_base = b.blocks,
                                .bx = b.x,
                                .resid = b.resid,
                                .conv_state = cv[3],
                                .conv_w = l.mlp_conv,
                                .conv_hist = histAt(hs, i, 3),
                                .conv_segs = conv_segs,
                                .mix_query = nl.attn_query,
                                .mix_norm0 = nl.norms[0],
                                .mix_norm1 = if (nl.nq == 3) nl.norms[1] else 0,
                                .mix_norm2 = if (nl.nq == 3) nl.norms[2] else 0,
                                .mix_out = b.normed,
                                .nb_before = @intCast(nb),
                                .boundary = 0,
                                .mode = 2,
                                .eps = c.eps,
                            }, n, streams, nl.nq);
                            attn_mix_fused = true;
                            fused_mlp_cm = true;
                        }
                    } else if (!(f.skip_logits and !f.defer_head and f.taps == null)) {
                        try f.runRoceConvMix(f.stream, .{
                            .ar_in = out,
                            .blocks_base = b.blocks,
                            .bx = b.x,
                            .resid = b.resid,
                            .conv_state = cv[3],
                            .conv_w = l.mlp_conv,
                            .conv_hist = histAt(hs, i, 3),
                            .conv_segs = conv_segs,
                            .mix_query = f.w.out_query,
                            .mix_norm0 = f.w.norm,
                            .mix_norm1 = 0,
                            .mix_norm2 = 0,
                            .mix_out = b.normed,
                            .nb_before = @intCast(nb),
                            .boundary = 0,
                            .mode = 2,
                            .eps = c.eps,
                        }, n, streams, 1);
                        final_mix_fused = true;
                        fused_mlp_cm = true;
                    }
                }
                if (!fused_mlp_cm) {
                    mo = if (moe_is_bf16) blk: {
                        try f.exchange.nccl.group.?.allReduceBf16(f.stream, out, b.moe, n * h * 2);
                        break :blk .{ .x = b.moe, .parts = 1, .stride = 0, .bf16 = true };
                    } else if (pending) |cmb| (if (k.moe_half) try f.halfReduce(cmb, n, b.moe, b.ao) else try f.pipedReduce(cmb, n, b.moe, b.ao)) else try f.summed(b.moe, n, b.ao);
                    try prof.mark(.mix_conv);
                    try f.convRun(.{ .hist = histAt(hs, i, 3), .x = mo.x, .parts = mo.parts, .part_stride = mo.stride, .x_bf16 = @intFromBool(mo.bf16), .state = cv[3], .w = l.mlp_conv, .resid = b.resid, .out = b.x, .round_in = @intFromBool(!mo.bf16), .c = @intCast(h), .rows = @intCast(n), .mode = 2, .segs = conv_segs, .state_stride = @intCast(3 * h) }, streams, p);
                }
            }
            if (moe_async_roce) {
                try prof.mark(.mix_conv);
                try f.convRun(.{ .hist = histAt(hs, i, 3), .x = mo.x, .parts = mo.parts, .part_stride = mo.stride, .x_bf16 = @intFromBool(mo.bf16), .state = cv[3], .w = l.mlp_conv, .resid = b.resid, .out = b.x, .round_in = @intFromBool(!mo.bf16), .c = @intCast(h), .rows = @intCast(n), .mode = 2, .segs = conv_segs, .state_stride = @intCast(3 * h) }, streams, p);
            }
        }
        // Close layer 47's L2_STAGE side-stream fork before all post-loop taps and early returns (graph capture safety).
        if (f.decode and f.m.launches.l2_stage) {
            try f.m.side.join.record(f.m.side.stream);
            try s.wait(f.m.side.join);
        }
        try prof.mark(.other);
        try prof.end48L();
        try prof.finishAndLog(n, p.ni, p.last, async_roce, false);
        if (f.taps) |t| if (t.prenorm48) try f.tap(t, b.x, n, tap_layers.len - 1);
        if (f.skip_logits and !f.defer_head and f.taps == null) return; // nothing draws from this call's rows
        if (!final_mix_fused) {
            var fm: ops.MixArgs = .{ .partial = b.x, .query = f.w.out_query, .out = b.normed, .n_blocks = @intCast(nb), .partial_bf16 = 1, .nq = 1, .rows = @intCast(n), .c = @intCast(h), .eps = c.eps };
            for (0..nb) |j| fm.blocks[j] = b.blocks + j * n * h * 2;
            fm.norm[0] = f.w.norm;
            const fpre: u64 = if (!exact_mix_v2 and b.pre != null and k.pre_on and ops.wideMix(n)) b.pre.?.at(f.w.layers.len, 0) else 0;
            try ops.mixWithExact(k, s, fm, fpre, exact);
        }
        if (f.taps) |t| if (!t.prenorm48) try f.tap(t, b.normed, n, tap_layers.len - 1);
        if (f.skip_logits or f.defer_head) return; // taps only, or caller runs `runHead` in stripes
        if (f.logit_spans) |spans| {
            var total_head: usize = 0;
            for (spans) |sp| {
                if (@as(usize, sp.row0) + sp.count > n) return error.Inkling2Rows;
                total_head += sp.count;
            }
            if (total_head == 0) return;
            var head_in: u64 = undefined;
            if (spans.len == 1) {
                head_in = b.normed + @as(usize, spans[0].row0) * h * 2;
            } else {
                // b.x (bf16 [n][h]) is dead after the final mix and taps: pack selected rows contiguously for one lm_head call
                var dst_row: usize = 0;
                for (spans) |sp| {
                    if (sp.count == 0) continue;
                    try copy(f.d, b.x + dst_row * h * 2, b.normed + @as(usize, sp.row0) * h * 2, @as(usize, sp.count) * h * 2, s);
                    dst_row += sp.count;
                }
                head_in = b.x;
            }
            try f.runHead(head_in, total_head, b.logits.ptr, b.logits.len, f.greedy_head);
        } else {
            const hr: usize = if (f.last_logits) n - 1 else 0; // rows before hr keep no logits
            try f.runHead(b.normed + hr * h * 2, n - hr, b.logits.ptr, b.logits.len, f.greedy_head);
        }
    }

    /// Dispatch r == 1 (`allReduceConvMixC4608`) or r = 2..8 (`allReduceConvMixC4608Mr`) spin-hiding RoCE+conv+mix.
    fn runRoceConvMix(f: Forward, s: cuda.Stream, cm: cuda.roce.Gather.ConvMixArgs, n: usize, streams: usize, nq: usize) !void {
        const g = f.exchange.nccl.group.?;
        if (n == 1) return g.allReduceConvMixC4608(s, cm, nq);
        return g.allReduceConvMixC4608Mr(s, .{
            .ar_in = cm.ar_in,
            .blocks_base = cm.blocks_base,
            .bx = cm.bx,
            .resid = cm.resid,
            .conv_state = cm.conv_state,
            .conv_w = cm.conv_w,
            .conv_hist = cm.conv_hist,
            .conv_segs = cm.conv_segs,
            .mix_query = cm.mix_query,
            .mix_norm0 = cm.mix_norm0,
            .mix_norm1 = cm.mix_norm1,
            .mix_norm2 = cm.mix_norm2,
            .mix_out = cm.mix_out,
            .nb_before = cm.nb_before,
            .boundary = cm.boundary,
            .mode = cm.mode,
            .eps = cm.eps,
            .n_rows = @intCast(n),
        }, streams, nq);
    }

    /// Project `n_head` normalized rows into softcapped logits (or fused Q8 TC tile top-1 partials when `greedy_head`).
    pub fn runHead(f: Forward, normed: u64, n_head: usize, dst_logits: u64, dst_bytes: usize, greedy_head: bool) !void {
        const c = &f.w.config;
        const k = &f.m.ops;
        const s = f.stream;
        const nv = f.w.share.vocab.len();
        if (n_head * nv * 4 > dst_bytes) return error.Inkling2Logits;
        if (greedy_head and k.q8_tc and k.q8_top1 and n_head <= ops.q8_tc_rows_max and f.w.head == .q8) {
            const real = @min(nv, @as(usize, c.real_vocab) -| f.w.share.vocab.lo);
            // Q4 cert reads Q4 weights once for n_head <= 4 (-0.85 ms at r=1, -0.57 ms at r=4); for n_head > 4,
            // multiple screen_r4 passes exceed 1x Q8 weight bytes, so keep stock Q8 TC for r=5..32.
            if (n_head <= 4) if (f.w.head_q4) |hq| if (hq.n == nv and hq.k == c.hidden and hq.real == real and dst_bytes >= ops.headQ4CertScratch(n_head, nv).end) {
                try ops.q8dotTop1CapCert(k, s, normed, f.w.head.q8, hq, dst_logits, dst_bytes, n_head, real, f.w.share.vocab.lo, c.logit_softcap);
                return;
            };
            try ops.q8dotTop1Cap(k, s, normed, f.w.head.q8, dst_logits, n_head, real, f.w.share.vocab.lo, c.logit_softcap);
        } else if (k.q8_tc and n_head <= ops.q8_tc_rows_max and f.w.head == .q8) {
            try ops.q8dotCap(k, s, normed, f.w.head.q8, dst_logits, n_head, c.logit_softcap);
        } else {
            try f.dense(f.w.head, normed, n_head, dst_logits, .f32);
            try ops.softcap(k, s, dst_logits, n_head * nv, c.logit_softcap);
        }
    }

    /// Wave 3A TP=2 Exact Sequence-Parallel prefill:
    /// - Slice-interleaved 1/2 SP layout: each rank owns `q_sl = m_sl / 2` contiguous rows per 2048-row slice.
    /// - Uses stock dual-rail RoCE protocol (0 host-proxy changes): 0.50N RS-only with 0-RTT +3-row causal halo,
    ///   Half-BW AG(Xq + Xsc + pick + wts) for EXL3 MoE, and BF16 normed AG (all distinct xq/xk/xv planes on global layers).
    /// - Preserves Wave 2 global-layer attention de-slicing (`deslice_global_on`) and splits MoE/conv/mix/router/rot_quant 2x.
    /// - Overlaps all 8 DSpark tap gathers (`{5..48}`) on Side.hi behind EXL3 gu+dn and replicates final Rank-1 cv[2..3].
    fn launchSpPrefill(f: Forward, st: *const State, p: Plan, lay: Layout) !void {
        const c = &f.w.config;
        const n = p.n;
        const h: usize = c.hidden;
        const hd: usize = c.head_dim;
        const kvw = f.shape.kv * hd;
        const s = f.stream;
        const k = &f.m.ops;
        const b = f.b;
        const sd = &f.m.side;
        const hi = sd.hi.?;
        const group = f.exchange.nccl.group.?;
        const rank = f.w.share.rank;
        const base = b.ids.ptr;
        const S = p.async_slices;
        const m_sp = n / 2;
        const m_0: usize = async_slice_rows;
        const q_0: usize = m_0 / 2;
        const rest_rows = m_sp - q_0;
        const row_packs_bf16 = (h * 2) / 16;
        const row_packs_xq = h / 16;
        const pre = b.pre.?;

        var prof = PrefillProf.init(f.w.gpa, f.d, s, prefillProfEnabled() and rank == 0 and n >= 1024);
        defer prof.deinit();

        const align256 = struct {
            fn run(v: usize) usize {
                return (v + 255) & ~@as(usize, 255);
            }
        }.run;
        const sliceLen = struct {
            fn run(sl: usize, n_tot: usize) usize {
                return @min(async_slice_rows, n_tot - sl * async_slice_rows);
            }
        }.run;

        // Zero-allocation disjoint buffer map for TP=2 (m_sp = n / 2):
        // - b.x[0..m_sp): SP residual stream.
        // - b.resid[0..m_sp): SP FP32 layer residual; upper half `b.resid + m_sp * h * 4` (= 2 * m_sp BF16 rows) holds
        //   `sp_recv` ([m_sp + 3*S + 3][h] BF16 with 0-RTT +3-row causal halo per slice).
        // - b.blocks[0..8*m_sp): SP completed blocks; upper half `sp_scratch = b.blocks + 8 * m_sp * h * 2` (8 * m_sp BF16 rows)
        //   holds sp_normed_0, sp_normed_rest, mlp_normed_sp, xq_sp, xsc_sp, pick_sp, wts_sp (strictly disjoint!).
        // - b.normed: full [nq][n][h] gathered BF16 normed rows (slice sl plane q at b.normed + (q * n + r0) * h * 2).
        // - b.ao: [n][h] BF16 local o_proj partials (slice sl at b.ao + r0 * h * 2); tap gather / cv[2..3] staging afterward.
        // - b.moe: [n][h] BF16 MoE combine output.
        const sp_recv = b.resid + m_sp * h * 4;
        const sp_scratch = b.blocks + ops.max_blocks * m_sp * h * 2;
        const sp_normed_0 = sp_scratch;
        const sp_normed_rest = sp_normed_0 + 3 * q_0 * h * 2;
        const mlp_normed_sp = sp_scratch + 3 * m_sp * h * 2;
        const xq_sp = mlp_normed_sp + align256(m_sp * h * 2);
        const xsc_sp = xq_sp + align256(m_sp * h);
        const pick_sp = xsc_sp + align256(m_sp);
        const wts_sp = pick_sp + align256(m_sp * c.topk * 4);
        const xq_global = b.exs.body;
        const xsc_global = b.exs.body + align256(n * h);

        const max_roce = group.maxRoceSliceBytes();
        var max_ag_slices: usize = 1;
        while (max_ag_slices < S - 1 and cuda.roce.Gather.agXqTp2ShardBytes(row_packs_xq, (max_ag_slices + 1) * q_0) <= max_roce) {
            max_ag_slices += 1;
        }

        // 1. SP embedding (+ optional per-slice vision splice): each rank embeds only its 1/2 rows per slice into b.x[0..m_sp).
        for (0..S) |sl| {
            const r0 = sl * async_slice_rows;
            const m_sl = sliceLen(sl, n);
            const q_sl = m_sl / 2;
            const sp_r0 = r0 / 2;
            const dst = b.x + sp_r0 * h * 2;
            try ops.embed(k, s, base + (r0 + rank * q_sl) * 4, q_sl, f.w.embed, f.w.embed_norm, dst, h, c.eps);
            if (f.images) |im| {
                const lo_sl = im.lo + r0 + rank * q_sl;
                try vision.splice(f.d, s, c.hidden, im.rows, im.spans, lo_sl, lo_sl + q_sl, dst);
            }
        }

        var nb: usize = 0;
        const qp: ?*const Q8Prompt = if (f.m.bf16_gemm != null and f.w.dense_fp8) if (f.m.q8_prompt) |*q| q else null else null;
        const mxfp8_qg = qp != null and f.m.bf16_gemm.?.mxfp8_on;
        const mxfp8_o = mxfp8_qg;
        if (qp) |q| try q.expand(k, s, &f.w.layers[0], 0, mxfp8_qg, mxfp8_o);
        const state_bytes = 3 * h * 4;
        const slot_cv_off = p.slot0 * state_bytes;
        const prep: kernels.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = c.log_floor, .alpha = c.log_alpha, .eps = c.eps };
        const pos_base = base + n * 4;
        const seg_of_base = base + n * 8;
        const conv_segs = base + lay.conv;
        const full_glob_rows: kernels.Rows = .{
            .rows = @intCast(n),
            .heads = @intCast(f.shape.heads),
            .kv_heads = @intCast(f.shape.kv),
            .pos = pos_base,
            .seg_of = seg_of_base,
            .segs = base + lay.segs[1],
            .tiles = base + lay.tiles,
            .n_tiles = @intCast(p.nt),
            .last_pos = @intCast(p.last),
            .streams = 1,
            .no_fp8_prompt = false,
        };

        try prof.start48L();
        for (f.w.layers, 0..) |*l, i| {
            try prof.mark(.other);
            if (qp) |q| {
                if (i > 0) try s.wait(q.ready[i % 2]);
                if (i + 1 < f.w.layers.len) {
                    try q.fork.record(s);
                    try sd.stream.wait(q.fork);
                    try q.expand(k, sd.stream, &f.w.layers[i + 1], (i + 1) % 2, mxfp8_qg, mxfp8_o);
                    try q.ready[(i + 1) % 2].record(sd.stream);
                }
            }
            const tap_j: ?usize = if (f.taps) |t| tapAt(t, i) else null;
            const global = l.kind == .global;
            const nq: usize = l.nq;
            const a = &l.attn;
            const cv = st.conv[i];
            const cv2_slot = cv[2] + slot_cv_off;
            const cv3_slot = cv[3] + slot_cv_off;
            const boundary = i % c.block_layers == 0;
            var lay_i = f.shape.layer(c, i);
            lay_i.ring = @intCast(st.ring[@intFromBool(global)]);
            const rp: ?[2]u64 = if (!global and kernels.fusesRel(&f.m.attn, st.cache(i))) .{ b.relo, a.rel_proj } else null;
            const preexp_need: usize = @as(usize, f.shape.kv) * lay_i.chunk * 256;
            const preexp_slab: u64 = if (global and b.exs_body_bytes >= preexp_need) b.exs.body else 0;

            // 2.1 Split SP(attn_mix): sl=0 first -> overlap AG(xq, sl=0) on Side.hi behind SP(attn_mix, sl=1..S-1).
            try prof.mark(.mix_conv);
            var mix0: ops.MixArgs = .{
                .partial = b.x,
                .query = l.attn_query,
                .out = sp_normed_0,
                .n_blocks = @intCast(nb),
                .partial_bf16 = 1,
                .nq = @intCast(nq),
                .rows = @intCast(q_0),
                .c = @intCast(h),
                .eps = c.eps,
            };
            for (0..nb) |j| mix0.blocks[j] = b.blocks + j * m_sp * h * 2;
            mix0.norm = l.norms;
            try ops.mixWithPreOffset(k, s, mix0, pre.at(i, 0), 0);

            try group.gatherRoceStage(s, sp_normed_0, q_0 * h * 2);
            try sd.roce_stage.record(s);
            try hi.wait(sd.roce_stage);
            try group.gatherRoceWait(hi, sp_normed_0, b.normed, q_0 * h * 2, true);
            try sd.roce_done.record(hi);

            var mix_rest: ops.MixArgs = .{
                .partial = b.x + q_0 * h * 2,
                .query = l.attn_query,
                .out = sp_normed_rest,
                .n_blocks = @intCast(nb),
                .partial_bf16 = 1,
                .nq = @intCast(nq),
                .rows = @intCast(rest_rows),
                .c = @intCast(h),
                .eps = c.eps,
            };
            for (0..nb) |j| mix_rest.blocks[j] = b.blocks + (j * m_sp + q_0) * h * 2;
            mix_rest.norm = l.norms;
            try ops.mixWithPreOffset(k, s, mix_rest, pre.at(i, 0), q_0);

            try prof.mark(.o_proj_roce);
            try s.wait(sd.roce_done); // sl=0 xq is now ready in b.normed[0..m_0); K_EPOCH owned by s.

            // 2.2 Attention: de-sliced global layers (preserving expand_kv4_fp8 once/layer) or 2048-row sliding slices.
            if (global and b.deslice_global_on) {
                // Gather remaining xq slices [1..S-1] into b.normed[0..n), then overlap AG(xk) + AG(xv) on Side.hi behind q/r/gate/sink!
                for (1..S) |sl_q| {
                    const r0_q = sl_q * async_slice_rows;
                    const m_q = sliceLen(sl_q, n);
                    const q_q = m_q / 2;
                    const sp_q = r0_q / 2;
                    try group.allGather(s, sp_normed_rest + (sp_q - q_0) * h * 2, b.normed + r0_q * h * 2, q_q * h * 2);
                }
                const xq_full = b.normed;
                const xk_full = b.normed + n * h * 2;
                const xv_full = b.normed + 2 * n * h * 2;
                try sd.roce_stage.record(s);
                try hi.wait(sd.roce_stage);
                for (1..3) |q_idx| {
                    const dst_plane = b.normed + q_idx * n * h * 2;
                    try group.gatherRoceLowCta(hi, sp_normed_0 + q_idx * q_0 * h * 2, dst_plane, q_0 * h * 2);
                    for (1..S) |sl_k| {
                        const r0_k = sl_k * async_slice_rows;
                        const m_k = sliceLen(sl_k, n);
                        const q_k = m_k / 2;
                        const sp_k = r0_k / 2;
                        const src_k = sp_normed_rest + (q_idx * rest_rows + (sp_k - q_0)) * h * 2;
                        try group.gatherRoceLowCta(hi, src_k, dst_plane + r0_k * h * 2, q_k * h * 2);
                    }
                }
                try sd.roce_done.record(hi);

                try prof.mark(.qkv_dense);
                try ops.rowdot(k, s, xq_full, a.sink, b.sink, n, f.shape.heads, h, true, false);
                if (mxfp8_qg) {
                    const g = &f.m.bf16_gemm.?;
                    const xb = try g.quantizeX(k, s, xq_full, n, h);
                    const wq = a.q.q8;
                    const wr = a.r.q8;
                    const wg = a.gate.q8;
                    try g.runMxfp8(s, n, wq.n, wq.k, xb.q, xb.s, qp.?.at(i % 2, 0), qp.?.scaleAt(i % 2, 0, wq), b.q);
                    try g.runMxfp8(s, n, wr.n, wr.k, xb.q, xb.s, qp.?.at(i % 2, 3), qp.?.scaleAt(i % 2, 3, wr), b.r);
                    try g.runMxfp8(s, n, wg.n, wg.k, xb.q, xb.s, qp.?.at(i % 2, 4), qp.?.scaleAt(i % 2, 4, wg), b.gate);
                } else {
                    try f.proj(s, &sd.dense, a.r, null, exAt(qp, i, 3), xq_full, n, b.r, .bf16);
                    try f.dense8(a.q, if (a.fp8) |q| q.q else null, exAt(qp, i, 0), xq_full, n, b.q, .bf16);
                    try f.dense8(a.gate, if (a.fp8) |q| q.gate else null, exAt(qp, i, 4), xq_full, n, b.gate, .bf16);
                }

                try prof.mark(.o_proj_roce);
                try s.wait(sd.roce_done);
                try prof.mark(.qkv_dense);
                try f.proj(s, &sd.dense, a.k, null, exAt(qp, i, 1), xk_full, n, b.kf, .f32);
                try f.proj(s, &sd.dense, a.v, null, exAt(qp, i, 2), xv_full, n, b.vf, .f32);
                try ops.rowdot(k, s, xk_full, a.k_proj, b.dk, n, f.shape.kv * c.conv, h, false, false);
                try ops.rowdot(k, s, xv_full, a.v_proj, b.dv, n, f.shape.kv * c.conv, h, false, false);

                try prof.mark(.mix_conv);
                try ops.conv(k, s, .{ .hist = 0, .x = b.kf, .state = cv[0], .w = a.k_conv, .dyn = b.dk, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(n), .mode = 0, .out = b.kraw, .segs = conv_segs, .state_stride = @intCast(3 * kvw) }, 1);
                try ops.conv(k, s, .{ .hist = 0, .x = b.vf, .state = cv[1], .w = a.v_conv, .dyn = b.dv, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(n), .mode = 0, .out = b.vraw, .segs = conv_segs, .state_stride = @intCast(3 * kvw) }, 1);

                try prof.mark(.attn_glob);
                try kernels.prep(&f.m.attn, s, full_glob_rows, lay_i, prep, .{ b.q, b.kraw, b.vraw, b.r }, .{ a.q_scale, a.rel_scale }, b.qo, b.relo, st.cache(i));
                try kernels.relTable(&f.m.attn, s, full_glob_rows, b.relo, a.rel_proj, b.tab);
                if (p.n_stripes == 0) {
                    var gr = full_glob_rows;
                    gr.no_split = true;
                    try kernels.attendWithSlab(&f.m.attn, s, gr, lay_i, p.stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, null, preexp_slab);
                } else {
                    const hh: usize = f.shape.heads;
                    for (p.stripes[0..p.n_stripes], 0..) |sm, j| {
                        const r0_st: usize = sm.row0;
                        var sr = full_glob_rows;
                        sr.rows = sm.rows;
                        sr.streams = 1;
                        sr.pos = pos_base + r0_st * 4;
                        sr.seg_of = seg_of_base + r0_st * 4;
                        sr.segs = base + lay.stripes + j * @sizeOf(kernels.Seg);
                        sr.last_pos = sm.last_pos;
                        sr.no_split = true;
                        sr.no_prompt = false;
                        try kernels.attendWithSlab(&f.m.attn, s, sr, lay_i, sm.stride, b.parts.slots, b.qo + r0_st * hh * hd * 2, st.cache(i), b.tab + r0_st * hh * kernels.extent * 2, b.parts.o, b.parts.ml, b.sink + r0_st * hh * 2, b.gate + r0_st * hh * hd * 2, b.att + r0_st * hh * hd * 2, null, preexp_slab);
                    }
                }
                var sl: usize = 0;
                while (sl < S) : (sl += 1) {
                    const r0 = sl * async_slice_rows;
                    const m_sl = sliceLen(sl, n);
                    const q_sl = m_sl / 2;
                    const sp_r0 = r0 / 2;
                    const halo_r0 = sp_r0 + 3 * sl;
                    const att_s = b.att + r0 * f.shape.heads * hd * 2;
                    const ao_cur = b.ao + r0 * h * 2;
                    try prof.mark(.o_proj_dense);
                    if (mxfp8_o and m_sl >= 128) {
                        const g = &f.m.bf16_gemm.?;
                        const wo = a.o.q8;
                        const ob = try g.quantizeX(k, s, att_s, m_sl, wo.k);
                        try g.runMxfp8(s, m_sl, wo.n, wo.k, ob.q, ob.s, qp.?.at(i % 2, 5), qp.?.scaleAt(i % 2, 5, wo), ao_cur);
                    } else {
                        try f.dense8(a.o, if (a.fp8) |q| q.o else null, if (mxfp8_o) 0 else exAt(qp, i, 5), att_s, m_sl, ao_cur, .bf16);
                    }
                    try prof.mark(.o_proj_roce);
                    if (sl > 0) try s.wait(sd.roce_done);
                    try group.rsBf16HaloStageTp2(s, ao_cur, row_packs_bf16, q_sl, 3);
                    try sd.roce_stage.record(s);
                    try hi.wait(sd.roce_stage);
                    try group.rsBf16HaloWaitReduceTp2(hi, ao_cur, sp_recv + halo_r0 * h * 2, row_packs_bf16, 0, row_packs_bf16, q_sl, 3, true);
                    try sd.roce_done.record(hi);
                }
            } else {
                var sl: usize = 0;
                while (sl < S) : (sl += 1) {
                    const r0 = sl * async_slice_rows;
                    const m_sl = sliceLen(sl, n);
                    const q_sl = m_sl / 2;
                    const sp_r0 = r0 / 2;
                    const halo_r0 = sp_r0 + 3 * sl;
                    const xq_s = b.normed + r0 * h * 2;
                    const xk_s = if (global) b.normed + (n + r0) * h * 2 else xq_s;
                    const xv_s = if (global) b.normed + (2 * n + r0) * h * 2 else xq_s;
                    const ao_cur = b.ao + r0 * h * 2;
                    const sl_conv_segs = base + lay.async_conv + sl * 16;
                    const mxfp8_sl = mxfp8_qg and m_sl >= 128;

                    if (sl == 0 and global) {
                        try sd.roce_stage.record(s);
                        try hi.wait(sd.roce_stage);
                        try group.gatherRoceLowCta(hi, sp_normed_0 + q_0 * h * 2, xk_s, q_0 * h * 2);
                        try group.gatherRoceLowCta(hi, sp_normed_0 + 2 * q_0 * h * 2, xv_s, q_0 * h * 2);
                        try sd.roce_done.record(hi);
                    }
                    if (sl == 0 and !global) {
                        const m_1 = sliceLen(1, n);
                        const q_1 = m_1 / 2;
                        try sd.roce_stage.record(s);
                        try hi.wait(sd.roce_stage);
                        try group.gatherRoceLowCta(hi, sp_normed_rest, b.normed + m_0 * h * 2, q_1 * h * 2);
                        try sd.roce_done.record(hi);
                    }

                    try prof.mark(.qkv_dense);
                    try ops.rowdot(k, s, xq_s, a.sink, b.sink, m_sl, f.shape.heads, h, true, false);
                    if (mxfp8_sl) {
                        const g = &f.m.bf16_gemm.?;
                        const xb = try g.quantizeX(k, s, xq_s, m_sl, h);
                        const wq = a.q.q8;
                        const wr = a.r.q8;
                        const wg = a.gate.q8;
                        try g.runMxfp8(s, m_sl, wq.n, wq.k, xb.q, xb.s, qp.?.at(i % 2, 0), qp.?.scaleAt(i % 2, 0, wq), b.q);
                        try g.runMxfp8(s, m_sl, wr.n, wr.k, xb.q, xb.s, qp.?.at(i % 2, 3), qp.?.scaleAt(i % 2, 3, wr), b.r);
                        try g.runMxfp8(s, m_sl, wg.n, wg.k, xb.q, xb.s, qp.?.at(i % 2, 4), qp.?.scaleAt(i % 2, 4, wg), b.gate);
                    } else {
                        try f.proj(s, &sd.dense, a.r, null, if (mxfp8_qg) 0 else exAt(qp, i, 3), xq_s, m_sl, b.r, .bf16);
                        try f.dense8(a.q, if (a.fp8) |q| q.q else null, if (mxfp8_qg) 0 else exAt(qp, i, 0), xq_s, m_sl, b.q, .bf16);
                        try f.dense8(a.gate, if (a.fp8) |q| q.gate else null, if (mxfp8_qg) 0 else exAt(qp, i, 4), xq_s, m_sl, b.gate, .bf16);
                    }

                    if (sl == 0 and global) {
                        try prof.mark(.o_proj_roce);
                        try s.wait(sd.roce_done);
                        const m_1 = sliceLen(1, n);
                        const q_1 = m_1 / 2;
                        try sd.roce_stage.record(s);
                        try hi.wait(sd.roce_stage);
                        for (0..nq) |q_idx| {
                            try group.gatherRoceLowCta(hi, sp_normed_rest + q_idx * rest_rows * h * 2, b.normed + (q_idx * n + m_0) * h * 2, q_1 * h * 2);
                        }
                        try sd.roce_done.record(hi);
                        try prof.mark(.qkv_dense);
                    }

                    try f.proj(s, &sd.dense, a.k, null, exAt(qp, i, 1), xk_s, m_sl, b.kf, .f32);
                    try f.proj(s, &sd.dense, a.v, null, exAt(qp, i, 2), xv_s, m_sl, b.vf, .f32);
                    if (global) {
                        try ops.rowdot(k, s, xk_s, a.k_proj, b.dk, m_sl, f.shape.kv * c.conv, h, false, false);
                        try ops.rowdot(k, s, xv_s, a.v_proj, b.dv, m_sl, f.shape.kv * c.conv, h, false, false);
                    }

                    try prof.mark(.mix_conv);
                    try ops.conv(k, s, .{ .hist = 0, .x = b.kf, .state = cv[0], .w = a.k_conv, .dyn = if (global) b.dk else 0, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(m_sl), .mode = 0, .out = b.kraw, .segs = sl_conv_segs, .state_stride = @intCast(3 * kvw) }, 1);
                    try ops.conv(k, s, .{ .hist = 0, .x = b.vf, .state = cv[1], .w = a.v_conv, .dyn = if (global) b.dv else 0, .heads = @intCast(f.shape.kv), .c = @intCast(kvw), .rows = @intCast(m_sl), .mode = 0, .out = b.vraw, .segs = sl_conv_segs, .state_stride = @intCast(3 * kvw) }, 1);

                    const sr: kernels.Rows = .{
                        .rows = @intCast(m_sl),
                        .heads = @intCast(f.shape.heads),
                        .kv_heads = @intCast(f.shape.kv),
                        .pos = pos_base + r0 * 4,
                        .seg_of = seg_of_base + r0 * 4,
                        .segs = base + lay.async_segs[@intFromBool(global)] + sl * @sizeOf(kernels.Seg),
                        .tiles = base + lay.tiles,
                        .n_tiles = @intCast(kernels.tileCount(m_sl, c.group())),
                        .last_pos = @intCast(p.last + 1 - n + r0 + m_sl - 1),
                        .streams = 1,
                        .no_split = m_sl > kernels.split_rows,
                    };
                    try prof.mark(if (global) .attn_glob else .attn_swa);
                    try kernels.prep(&f.m.attn, s, sr, lay_i, prep, .{ b.q, b.kraw, b.vraw, b.r }, .{ a.q_scale, a.rel_scale }, b.qo, b.relo, st.cache(i));
                    if (rp == null) try kernels.relTable(&f.m.attn, s, sr, b.relo, a.rel_proj, b.tab);
                    const att_stride: u32 = if (global) p.stride else kernels.slotsFor(lay_i, 1);
                    try kernels.attendWithSlab(&f.m.attn, s, sr, lay_i, att_stride, b.parts.slots, b.qo, st.cache(i), b.tab, b.parts.o, b.parts.ml, b.sink, b.gate, b.att, rp, preexp_slab);

                    try prof.mark(.o_proj_dense);
                    if (mxfp8_o and m_sl >= 128) {
                        const g = &f.m.bf16_gemm.?;
                        const wo = a.o.q8;
                        const ob = try g.quantizeX(k, s, b.att, m_sl, wo.k);
                        try g.runMxfp8(s, m_sl, wo.n, wo.k, ob.q, ob.s, qp.?.at(i % 2, 5), qp.?.scaleAt(i % 2, 5, wo), ao_cur);
                    } else {
                        try f.dense8(a.o, if (a.fp8) |q| q.o else null, if (mxfp8_o) 0 else exAt(qp, i, 5), b.att, m_sl, ao_cur, .bf16);
                    }

                    try prof.mark(.o_proj_roce);
                    try s.wait(sd.roce_done);
                    try group.rsBf16HaloStageTp2(s, ao_cur, row_packs_bf16, q_sl, 3);
                    try sd.roce_stage.record(s);
                    try hi.wait(sd.roce_stage);
                    try group.rsBf16HaloWaitReduceTp2(hi, ao_cur, sp_recv + halo_r0 * h * 2, row_packs_bf16, 0, row_packs_bf16, q_sl, 3, true);
                    if (sl + 2 < S) {
                        const sl_next = sl + 2;
                        const r0_nx = sl_next * async_slice_rows;
                        const m_nx = sliceLen(sl_next, n);
                        const q_nx = m_nx / 2;
                        const sp_nx = r0_nx / 2;
                        for (0..nq) |q_idx| {
                            const src_nx = sp_normed_rest + (q_idx * rest_rows + (sp_nx - q_0)) * h * 2;
                            try group.gatherRoceLowCta(hi, src_nx, b.normed + (q_idx * n + r0_nx) * h * 2, q_nx * h * 2);
                        }
                    }
                    try sd.roce_done.record(hi);
                }
            }

            // 2.3 Overlap o_proj RS(S-1) behind boundary + SP(attn_conv + mlp_mix + router + rot_quant) on sl=0..S-2!
            try prof.mark(.mix_conv);
            if (boundary) {
                if (nb == ops.max_blocks) return error.Inkling2Blocks;
                try copy(f.d, b.blocks + nb * m_sp * h * 2, b.x, m_sp * h * 2, s);
                try ops.mixPre(k, s, b.blocks + nb * m_sp * h * 2, pre.qs[nb], pre.nq[nb], m_sp, h, pre.store[nb]);
                nb += 1;
            }
            for (0..S - 1) |sl_c| {
                const sp_r0 = sl_c * q_0;
                const halo_r0 = sp_r0 + 3 * sl_c;
                try ops.convVec8Sp(k, s, .{
                    .x = sp_recv + halo_r0 * h * 2,
                    .state = cv2_slot,
                    .w = l.attn_conv,
                    .base = if (boundary) 0 else b.x + sp_r0 * h * 2,
                    .resid = b.resid + sp_r0 * h * 4,
                    .c = @intCast(h),
                    .rows = @intCast(q_0),
                    .cols = @intCast(h),
                    .mode = 1,
                    .read_state = @intFromBool(rank == 0 and sl_c == 0),
                    .write_state = 0,
                });
            }
            const m_head_sp = (S - 1) * q_0;
            const q_last = m_sp - m_head_sp;
            var mm0: ops.MixArgs = .{
                .partial = b.resid,
                .query = l.mlp_query,
                .out = mlp_normed_sp,
                .n_blocks = @intCast(nb),
                .partial_bf16 = 0,
                .nq = 1,
                .rows = @intCast(m_head_sp),
                .c = @intCast(h),
                .eps = c.eps,
            };
            for (0..nb) |j| mm0.blocks[j] = b.blocks + j * m_sp * h * 2;
            mm0.norm[0] = l.mlp_norm;
            try ops.mixWithPreOffset(k, s, mm0, pre.at(i, 1), 0);

            try prof.mark(.router);
            const sp_router_ptr: u64 = if (l.router_q8) |rq| blk: {
                try ops.q8Expand(k, s, rq, b.q);
                break :blk b.q;
            } else l.router;
            try f.m.bf16_gemm.?.run(s, .{ .ptr = sp_router_ptr, .n = @intCast(c.experts), .k = @intCast(h) }, mlp_normed_sp, m_head_sp, b.scores, true);
            try ops.topkSig(k, s, b.scores, l.bias, pick_sp, wts_sp, m_head_sp, c.experts, c.topk, c.route_scale);
            const ex = l.experts.exl3;
            try experts.rotQuantRows(&f.m.experts, s, ex.layer, mlp_normed_sp, h, xq_sp, xsc_sp, m_head_sp);

            // Join o_proj RS(S-1), then launch Half-BW AG(Xq, sl=0..S-2) overlapped behind SP(sl=S-1)!
            try prof.mark(.o_proj_roce);
            try s.wait(sd.roce_done);
            var ag_sl: usize = 0;
            while (ag_sl < S - 1) {
                const cnt = @min(max_ag_slices, (S - 1) - ag_sl);
                const m_sub_sp = cnt * q_0;
                const sp_off = ag_sl * q_0;
                const ag_args: cuda.roce.Gather.AgXqTp2Args = .{
                    .xq_in = xq_sp + sp_off * h,
                    .xsc_in = xsc_sp + sp_off,
                    .pick_in = pick_sp + sp_off * c.topk * 4,
                    .wts_in = wts_sp + sp_off * c.topk * 4,
                    .xq_out = xq_global,
                    .xsc_out = xsc_global,
                    .pick_out = b.pick,
                    .wts_out = b.wts,
                    .row_packs = @intCast(row_packs_xq),
                    .m_sub_sp = @intCast(m_sub_sp),
                    .sl_start = @intCast(ag_sl),
                    .n_total = @intCast(n),
                };
                try group.agXqStageTp2(s, ag_args);
                if (ag_sl + cnt < S - 1) {
                    try group.agXqWaitUnpackTp2(s, ag_args, false);
                } else {
                    try sd.roce_stage.record(s);
                    try hi.wait(sd.roce_stage);
                    try group.agXqWaitUnpackTp2(hi, ag_args, true);
                    try sd.roce_done.record(hi);
                }
                ag_sl += cnt;
            }

            // SP(sl = S-1) on main stream while Side.hi unpacks AG(Xq, 0..S-2)!
            try prof.mark(.mix_conv);
            const halo_last = m_head_sp + 3 * (S - 1);
            try ops.convVec8Sp(k, s, .{
                .x = sp_recv + halo_last * h * 2,
                .state = cv2_slot,
                .w = l.attn_conv,
                .base = if (boundary) 0 else b.x + m_head_sp * h * 2,
                .resid = b.resid + m_head_sp * h * 4,
                .c = @intCast(h),
                .rows = @intCast(q_last),
                .cols = @intCast(h),
                .mode = 1,
                .read_state = 0,
                .write_state = @intFromBool(rank == 1),
            });
            var mm1: ops.MixArgs = .{
                .partial = b.resid + m_head_sp * h * 4,
                .query = l.mlp_query,
                .out = mlp_normed_sp + m_head_sp * h * 2,
                .n_blocks = @intCast(nb),
                .partial_bf16 = 0,
                .nq = 1,
                .rows = @intCast(q_last),
                .c = @intCast(h),
                .eps = c.eps,
            };
            for (0..nb) |j| mm1.blocks[j] = b.blocks + (j * m_sp + m_head_sp) * h * 2;
            mm1.norm[0] = l.mlp_norm;
            try ops.mixWithPreOffset(k, s, mm1, pre.at(i, 1), m_head_sp);

            try prof.mark(.router);
            try f.m.bf16_gemm.?.run(s, .{ .ptr = sp_router_ptr, .n = @intCast(c.experts), .k = @intCast(h) }, mlp_normed_sp + m_head_sp * h * 2, q_last, b.scores, true);
            try ops.topkSig(k, s, b.scores, l.bias, pick_sp + m_head_sp * c.topk * 4, wts_sp + m_head_sp * c.topk * 4, q_last, c.experts, c.topk, c.route_scale);
            try experts.rotQuantRows(&f.m.experts, s, ex.layer, mlp_normed_sp + m_head_sp * h * 2, h, xq_sp + m_head_sp * h, xsc_sp + m_head_sp, q_last);

            // Finish AG(Xq, 0..S-2) and run final slice AG(Xq, S-1) -> global (xq, xsc, pick, wts) ready!
            try prof.mark(.o_proj_roce);
            try s.wait(sd.roce_done);
            const ag_last: cuda.roce.Gather.AgXqTp2Args = .{
                .xq_in = xq_sp + m_head_sp * h,
                .xsc_in = xsc_sp + m_head_sp,
                .pick_in = pick_sp + m_head_sp * c.topk * 4,
                .wts_in = wts_sp + m_head_sp * c.topk * 4,
                .xq_out = xq_global,
                .xsc_out = xsc_global,
                .pick_out = b.pick,
                .wts_out = b.wts,
                .row_packs = @intCast(row_packs_xq),
                .m_sub_sp = @intCast(q_last),
                .sl_start = @intCast(S - 1),
                .n_total = @intCast(n),
            };
            try group.agXqStageTp2(s, ag_last);
            try group.agXqWaitUnpackTp2(s, ag_last, false);

            // 2.4 Overlap internal DSpark tap AG(b.x) + tap on Side.hi behind EXL3 gu+dn (0 ms exposed!).
            if (tap_j) |tj| {
                try sd.roce_stage.record(s);
                try hi.wait(sd.roce_stage);
                for (0..S) |sl_t| {
                    const r0_t = sl_t * async_slice_rows;
                    const m_t = sliceLen(sl_t, n);
                    const q_t = m_t / 2;
                    const sp_t = r0_t / 2;
                    try group.gatherRoceLowCta(hi, b.x + sp_t * h * 2, b.ao + r0_t * h * 2, q_t * h * 2);
                }
                try f.tapOn(hi, f.taps.?, b.ao, n, tj);
                try sd.roce_done.record(hi);
            }

            // 2.5 EXL3 MoE gu+dn (skipping rot_quant!) + 2-band 9cb+9cb (default) or legacy slice combine + TP=2 RS-only (+3 halo).
            const caps: experts.Caps = .{ .gate = c.gate_softcap, .up = c.up_softcap };
            if (b.moe_band2_on) {
                const band_cbs: usize = 9;
                const band_cols: usize = band_cbs * 256; // 2304
                const band_packs: usize = band_cols / 8; // 288
                const moe_b0 = b.moe;
                const moe_b1 = b.moe + n * band_cols * 2;

                try prof.mark(.moe_exl3_gu_dn);
                const bp = try experts.runMxfp8Gu(&f.m.experts, s, ex.layer, caps, ex.bits, 0, 0, b.pick, n, b.exs, true, band_cbs, b.moe_fp8_y_on);
                try experts.runMxfp8DownBand(&f.m.experts, s, ex.layer, bp, 0);
                try sd.band0_done.record(s);
                // Side.hi runs strictly in FIFO order: any tap_j AG+tap finishes first, then waits band0_done,
                // runs Band 0 compact combine + multi-slice RS into sp_recv[:, 0..2304), then records roce0_done.
                try hi.wait(sd.band0_done);
                try experts.combineBand(&f.m.experts, hi, bp, 0, b.wts, moe_b0, band_cols, 0, 0, n);
                var sl_b0: usize = 0;
                while (sl_b0 < S) {
                    var cnt: usize = 1;
                    while (sl_b0 + cnt < S and cuda.roce.Gather.rsBandTp2Bytes(band_packs, n, sl_b0, cnt + 1) <= max_roce) : (cnt += 1) {}
                    try group.rsBandStageTp2(hi, moe_b0, band_packs, n, sl_b0, cnt, true);
                    try group.rsBandWaitReduceTp2(hi, moe_b0, sp_recv, row_packs_bf16, 0, band_packs, n, sl_b0, cnt, true);
                    sl_b0 += cnt;
                }
                try sd.roce0_done.record(hi);

                // Band 1 dn (disjoint y_band1) + Band 1 compact combine (disjoint moe_b1) overlapped with Band 0 combine+RS!
                try experts.runMxfp8DownBand(&f.m.experts, s, ex.layer, bp, 1);
                try prof.mark(.moe_combine_roce);
                try experts.combineBand(&f.m.experts, s, bp, 1, b.wts, moe_b1, band_cols, 0, 0, n);
                try s.wait(sd.roce0_done); // strictly serialize RoCE ops; sp_recv[:, 0..2304) is now complete!

                // Band 1 multi-slice RS: last chunk's wait_reduce overlaps on Side.hi behind Band 0 convVec8Sp [0..2304)!
                var sl_b1: usize = 0;
                while (sl_b1 < S) {
                    var cnt: usize = 1;
                    while (sl_b1 + cnt < S and cuda.roce.Gather.rsBandTp2Bytes(band_packs, n, sl_b1, cnt + 1) <= max_roce) : (cnt += 1) {}
                    try group.rsBandStageTp2(s, moe_b1, band_packs, n, sl_b1, cnt, false);
                    if (sl_b1 + cnt < S) {
                        try group.rsBandWaitReduceTp2(s, moe_b1, sp_recv, row_packs_bf16, band_packs, band_packs, n, sl_b1, cnt, false);
                    } else {
                        try sd.roce_stage.record(s);
                        try hi.wait(sd.roce_stage);
                        try group.rsBandWaitReduceTp2(hi, moe_b1, sp_recv, row_packs_bf16, band_packs, band_packs, n, sl_b1, cnt, true);
                        try sd.roce_done.record(hi);
                    }
                    sl_b1 += cnt;
                }

                // 2.6 Overlap Band 1 RS wait_reduce behind Band 0 convVec8Sp [0..2304), then finish Band 1 [2304..4608)!
                try prof.mark(.mix_conv);
                for (0..S) |sl_c| {
                    const r0_c = sl_c * async_slice_rows;
                    const q_c = sliceLen(sl_c, n) / 2;
                    const sp_r0 = r0_c / 2;
                    const halo_r0 = sp_r0 + 3 * sl_c;
                    try ops.convVec8Sp(k, s, .{
                        .x = sp_recv + halo_r0 * h * 2,
                        .state = cv3_slot,
                        .w = l.mlp_conv,
                        .resid = b.resid + sp_r0 * h * 4,
                        .out = b.x + sp_r0 * h * 2,
                        .c = @intCast(h),
                        .rows = @intCast(q_c),
                        .col0 = 0,
                        .cols = @intCast(band_cols),
                        .mode = 2,
                        .read_state = @intFromBool(rank == 0 and sl_c == 0),
                        .write_state = @intFromBool(rank == 1 and sl_c == S - 1),
                    });
                }
                try prof.mark(.moe_combine_roce);
                try s.wait(sd.roce_done);
                try prof.mark(.mix_conv);
                for (0..S) |sl_c| {
                    const r0_c = sl_c * async_slice_rows;
                    const q_c = sliceLen(sl_c, n) / 2;
                    const sp_r0 = r0_c / 2;
                    const halo_r0 = sp_r0 + 3 * sl_c;
                    try ops.convVec8Sp(k, s, .{
                        .x = sp_recv + halo_r0 * h * 2,
                        .state = cv3_slot,
                        .w = l.mlp_conv,
                        .resid = b.resid + sp_r0 * h * 4,
                        .out = b.x + sp_r0 * h * 2,
                        .c = @intCast(h),
                        .rows = @intCast(q_c),
                        .col0 = @intCast(band_cols),
                        .cols = @intCast(band_cols),
                        .mode = 2,
                        .read_state = @intFromBool(rank == 0 and sl_c == 0),
                        .write_state = @intFromBool(rank == 1 and sl_c == S - 1),
                    });
                }
            } else {
                try prof.mark(.moe_exl3_gu_dn);
                try experts.runMxfp8NoCombinePreQuant(&f.m.experts, s, ex.layer, caps, ex.bits, b.pick, n, b.exs);

                try prof.mark(.moe_combine_roce);
                var sl_m: usize = 0;
                while (sl_m < S) : (sl_m += 1) {
                    const r0_m = sl_m * async_slice_rows;
                    const m_m = sliceLen(sl_m, n);
                    const q_m = m_m / 2;
                    const sp_m = r0_m / 2;
                    const halo_m = sp_m + 3 * sl_m;
                    const moe_cur = b.moe + r0_m * h * 2;
                    try experts.combineSliceBf16(&f.m.experts, s, b.exs, b.wts, moe_cur, h, r0_m, m_m);
                    if (sl_m > 0 or tap_j != null) try s.wait(sd.roce_done);
                    try group.rsBf16HaloStageTp2(s, moe_cur, row_packs_bf16, q_m, 3);
                    try sd.roce_stage.record(s);
                    try hi.wait(sd.roce_stage);
                    try group.rsBf16HaloWaitReduceTp2(hi, moe_cur, sp_recv + halo_m * h * 2, row_packs_bf16, 0, row_packs_bf16, q_m, 3, true);
                    try sd.roce_done.record(hi);
                }

                // 2.6 Overlap MoE RS(S-1) behind SP(mlp_conv, sl=0..S-2), then finish sl=S-1!
                try prof.mark(.mix_conv);
                for (0..S - 1) |sl_c| {
                    const sp_r0 = sl_c * q_0;
                    const halo_r0 = sp_r0 + 3 * sl_c;
                    try ops.convVec8Sp(k, s, .{
                        .x = sp_recv + halo_r0 * h * 2,
                        .state = cv3_slot,
                        .w = l.mlp_conv,
                        .resid = b.resid + sp_r0 * h * 4,
                        .out = b.x + sp_r0 * h * 2,
                        .c = @intCast(h),
                        .rows = @intCast(q_0),
                        .cols = @intCast(h),
                        .mode = 2,
                        .read_state = @intFromBool(rank == 0 and sl_c == 0),
                        .write_state = 0,
                    });
                }
                try prof.mark(.moe_combine_roce);
                try s.wait(sd.roce_done);
                try prof.mark(.mix_conv);
                try ops.convVec8Sp(k, s, .{
                    .x = sp_recv + halo_last * h * 2,
                    .state = cv3_slot,
                    .w = l.mlp_conv,
                    .resid = b.resid + m_head_sp * h * 4,
                    .out = b.x + m_head_sp * h * 2,
                    .c = @intCast(h),
                    .rows = @intCast(q_last),
                    .cols = @intCast(h),
                    .mode = 2,
                    .read_state = 0,
                    .write_state = @intFromBool(rank == 1),
                });
            }
        }
        try prof.mark(.other);
        try prof.end48L();

        // 3. End-of-pass Rank-1 broadcast of cv[2..3] (5.06 MiB AG -> both ranks hold exact final conv states!).
        const total_cv_bytes = f.w.layers.len * 2 * state_bytes;
        if (rank == 1) {
            for (0..f.w.layers.len) |li| {
                try copy(f.d, b.ao + (2 * li) * state_bytes, st.conv[li][2] + slot_cv_off, state_bytes, s);
                try copy(f.d, b.ao + (2 * li + 1) * state_bytes, st.conv[li][3] + slot_cv_off, state_bytes, s);
            }
        }
        try group.allGather(s, b.ao, b.normed, total_cv_bytes);
        if (rank == 0) {
            const src_r1 = b.normed + total_cv_bytes;
            for (0..f.w.layers.len) |li| {
                try copy(f.d, st.conv[li][2] + slot_cv_off, src_r1 + (2 * li) * state_bytes, state_bytes, s);
                try copy(f.d, st.conv[li][3] + slot_cv_off, src_r1 + (2 * li + 1) * state_bytes, state_bytes, s);
            }
        }
        try prof.finishAndLog(n, p.ni, p.last, true, true);

        // 4. Tap-48 (prenorm48), skip_logits, final mix, and lm_head.
        if (f.taps) |t| if (t.prenorm48) {
            for (0..S) |sl_t| {
                const r0_t = sl_t * async_slice_rows;
                const m_t = sliceLen(sl_t, n);
                const q_t = m_t / 2;
                const sp_t = r0_t / 2;
                try group.allGather(s, b.x + sp_t * h * 2, b.ao + r0_t * h * 2, q_t * h * 2);
            }
            try f.tap(t, b.ao, n, tap_layers.len - 1);
        };
        if (f.skip_logits and !f.defer_head and f.taps == null) return;

        // Fast path when only the last row (row n - 1, owned by Rank 1 at SP row m_sp - 1) is needed for lm_head.
        if (f.last_logits and f.taps == null and !f.defer_head and f.logit_spans == null) {
            const last_sp = m_sp - 1;
            var fm1: ops.MixArgs = .{
                .partial = b.x + last_sp * h * 2,
                .query = f.w.out_query,
                .out = b.ao,
                .n_blocks = @intCast(nb),
                .partial_bf16 = 1,
                .nq = 1,
                .rows = 1,
                .c = @intCast(h),
                .eps = c.eps,
            };
            for (0..nb) |j| fm1.blocks[j] = b.blocks + (j * m_sp + last_sp) * h * 2;
            fm1.norm[0] = f.w.norm;
            try ops.mixWithPreOffset(k, s, fm1, pre.at(f.w.layers.len, 0), last_sp);
            try group.allGather(s, b.ao, b.normed, h * 2);
            try f.runHead(b.normed + h * 2, 1, b.logits.ptr, b.logits.len, f.greedy_head);
            return;
        }

        // Full-row final mix (for post-norm tap-48, defer_head, logit_spans, or full logits): SP mix + AG -> b.normed.
        var fm: ops.MixArgs = .{
            .partial = b.x,
            .query = f.w.out_query,
            .out = b.ao,
            .n_blocks = @intCast(nb),
            .partial_bf16 = 1,
            .nq = 1,
            .rows = @intCast(m_sp),
            .c = @intCast(h),
            .eps = c.eps,
        };
        for (0..nb) |j| fm.blocks[j] = b.blocks + j * m_sp * h * 2;
        fm.norm[0] = f.w.norm;
        try ops.mixWithPreOffset(k, s, fm, pre.at(f.w.layers.len, 0), 0);
        for (0..S) |sl_f| {
            const r0_f = sl_f * async_slice_rows;
            const m_f = sliceLen(sl_f, n);
            const q_f = m_f / 2;
            const sp_f = r0_f / 2;
            try group.allGather(s, b.ao + sp_f * h * 2, b.normed + r0_f * h * 2, q_f * h * 2);
        }
        if (f.taps) |t| if (!t.prenorm48) try f.tap(t, b.normed, n, tap_layers.len - 1);
        if (f.skip_logits or f.defer_head) return;
        if (f.logit_spans) |spans| {
            var total_head: usize = 0;
            for (spans) |sp| {
                if (@as(usize, sp.row0) + sp.count > n) return error.Inkling2Rows;
                total_head += sp.count;
            }
            if (total_head == 0) return;
            var head_in: u64 = undefined;
            if (spans.len == 1) {
                head_in = b.normed + @as(usize, spans[0].row0) * h * 2;
            } else {
                var dst_row: usize = 0;
                for (spans) |sp| {
                    if (sp.count == 0) continue;
                    try copy(f.d, b.x + dst_row * h * 2, b.normed + @as(usize, sp.row0) * h * 2, @as(usize, sp.count) * h * 2, s);
                    dst_row += sp.count;
                }
                head_in = b.x;
            }
            try f.runHead(head_in, total_head, b.logits.ptr, b.logits.len, f.greedy_head);
        } else {
            const hr: usize = if (f.last_logits) n - 1 else 0;
            try f.runHead(b.normed + hr * h * 2, n - hr, b.logits.ptr, b.logits.len, f.greedy_head);
        }
    }
};

/// Where a prompt call's Q8Prompt holds layer `i`'s projection `j` (pack_weights.q8_order), else 0.
fn exAt(qp: ?*const Q8Prompt, i: usize, j: usize) u64 {
    const q = qp orelse return 0;
    return q.at(i % 2, j);
}

/// A conv site's hist rows when the call records them (0: none).
fn histAt(h: ?Hist, i: usize, j: usize) u64 {
    const x = h orelse return 0;
    return x.base + x.offset(i, j);
}

fn copy(d: *const cuda.Driver, dst: u64, src: u64, bytes: usize, s: cuda.Stream) !void {
    const view: Buf = .{ .d = d, .ptr = dst, .len = bytes, .borrowed = true };
    try view.copyFrom(0, src, bytes, s.handle);
}

test "forward: a staged call's words sit where launch reads them" {
    const l = layout(3, 2, 2, 0, 0);
    try std.testing.expectEqual(@as(usize, 48), l.segs[0]);
    try std.testing.expectEqual(@as(usize, 48 + 2 * 2 * 24), l.conv); // two segment arrays (sliding, global)
    try std.testing.expectEqual(@as(usize, 48 + 2 * 2 * 24 + 2 * 16), l.tiles);
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(kernels.Seg));
    const l8 = layout(8192, 1, kernels.tileCount(8192, 6), 0, maxAsyncSlices(8192));
    try std.testing.expectEqual(@as(usize, 4), maxAsyncSlices(8192));
    try std.testing.expectEqual(l8.async_segs[0] + 4 * @sizeOf(kernels.Seg), l8.async_segs[1]);
    try std.testing.expectEqual(@as(usize, 0), l8.async_conv % 16);
    try std.testing.expectEqual(l8.async_conv + 4 * 16, l8.end);
    try std.testing.expect(l8.end + stage_tail <= stageBytes(8192, max_items, kernels.tileCount(8192, 6) + max_items));
    const c: cfg.Config = .{};
    try std.testing.expectEqual(@as(u32, 5), stride(&c, 100));
    try std.testing.expectEqual(@as(u32, 64), stride(&c, 1048575));
}

test {
    _ = @import("forward_test.zig");
}
