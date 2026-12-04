//! Inkling 2's attention kernels (inkling2/attention.cu): the launch plan's geometry and the four launches.
const std = @import("std");
const cuda = @import("cuda");

pub const head_dim = 128;
pub const d_rel = 16;
pub const extent = 1024;
/// Keys a tile of tf_ink2_attn reads at once, and (row, head) pairs a block holds.
pub const tile_keys = 64;
pub const tile_pairs = 64;
/// Key chunks: a chunk is one block's keys; rows fold their chunks in order, so a row's bits never depend on its call.
pub const sliding_chunk = 256;
pub const global_chunk = 16384;
/// A global chunk's keys fold in sub-chunks of this many: small calls run each in its own block (attention.cu kSub).
pub const global_sub = 1024;
pub const subs = global_chunk / global_sub;
/// Most rows a call splits its global chunks for (beyond, the tiles fill the GPU without it).
pub const split_rows = 64;
/// A prompt block's (row, head) pairs (8 warps) and its three K/V tile stages.
pub const prompt_pairs = 128;
pub const prompt_threads = 256;
pub const prompt_shared = 3 * 2 * tile_keys * head_dim * 2;
pub const prompt4_shared = 2 * tile_keys * head_dim * 2 + 2 * (2 * tile_keys * (head_dim / 2) + 2 * tile_keys * (head_dim / 32) * 2);
pub const prompt4_fp8_shared = 2 * tile_keys * head_dim + 2 * (2 * tile_keys * (head_dim / 2) + 2 * tile_keys * (head_dim / 32) * 2);
pub const prompt4_preexp_shared = 2 * (2 * tile_keys * head_dim); // 2 stages x 16 KiB (8 KiB ks + 8 KiB vs) = 32,768 B

/// One stream's rows in a call (attention.cu's Seg): rows row0.. at positions p0.., its caches `off` elements in.
pub const Seg = extern struct { row0: i32, n: i32, p0: i32, pad: i32 = 0, off: i64 };
/// A block's (row, head) pairs: segment `seg`, pairs m0..m0+63 of it (attention.cu's int2).
pub const Tile = extern struct { seg: i32, m0: i32 };

/// A layer's cache shape for the kernels: `window` 0 is a global layer; `ring` slots a key head (a multiple of 64).
pub const Layer = struct {
    window: u32,
    ring: u32,
    chunk: u32,
    tau: bool,

    pub fn sliding(window: u32, rows: u32) Layer {
        return .{ .window = window, .ring = ringFor(window, rows), .chunk = sliding_chunk, .tau = false };
    }

    pub fn global(capacity: u32) Layer {
        return .{ .window = 0, .ring = @intCast(std.mem.alignForward(usize, capacity, tile_keys)), .chunk = global_chunk, .tau = true };
    }

    /// Bytes of one stream's K (or V) cache on a rank with `kv` key heads (bf16 rows).
    pub fn cacheBytes(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * head_dim * 2;
    }

    /// The same as fp8 codes plus their fp32 scale a (key head, slot) (--kv-cache fp8).
    pub fn cacheBytes8(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * (head_dim + 4);
    }

    /// The same as int4 codes plus an fp16 scale a 32-dim group (--kv-cache int4, inkling2/kv4.cuh): 72 bytes a
    /// (key head, slot).
    pub fn cacheBytes4(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * (code4_bytes + scale4_bytes);
    }
};

/// An int4 row's bytes a (key head, slot): its codes (two a byte) and its four fp16 group scales (kv4.cuh).
pub const code4_bytes = head_dim / 2;
pub const scale4_bytes = head_dim / 32 * 2;

/// A layer's caches (addresses): K and V rows; with `ks`/`vs`, fp8 codes and their fp32 scale a (key head, slot),
/// the scale of the row at element offset e at ks[e / 128] (bf16 rows when 0). With `int4`, the codes of element e
/// at byte e / 2 of `k`/`v` and its group's fp16 scale at ks[e / 32], all in the rotated basis (kv4.cuh).
pub const Cache = struct {
    k: u64,
    v: u64,
    ks: u64 = 0,
    vs: u64 = 0,
    int4: bool = false,
    page_table: u64 = 0,
    max_pages: u32 = 0,

    pub fn fp8(c: Cache) bool {
        return c.ks != 0 and !c.int4;
    }

    /// Whether the launches take scale planes after their arguments (fp8 or int4 caches).
    pub fn scaled(c: Cache) bool {
        return c.ks != 0;
    }
};

/// Sliding ring slots: the window plus a call's rows less one, so a chunk never overwrites keys it still reads.
pub fn ringFor(window: u32, rows: u32) u32 {
    return @intCast(std.mem.alignForward(usize, @as(usize, window) + rows - 1, tile_keys));
}

/// The tiles of a call's segments, `group` query heads a key head; returns how many were written.
pub fn tiles(segs: []const Seg, group: u32, out: []Tile) error{TooManyTiles}!usize {
    var n: usize = 0;
    for (segs, 0..) |s, i| {
        var m: usize = 0;
        while (m < @as(usize, @intCast(s.n)) * group) : (m += tile_pairs) {
            if (n == out.len) return error.TooManyTiles;
            out[n] = .{ .seg = @intCast(i), .m0 = @intCast(m) };
            n += 1;
        }
    }
    return n;
}

pub fn tileCount(rows: usize, group: u32) usize {
    return std.math.divCeil(usize, rows * group, tile_pairs) catch unreachable;
}

/// Chunks a call addresses: up to its last position's.
pub fn chunks(last_pos: usize, chunk: u32) u32 {
    return @intCast(last_pos / chunk + 1);
}

/// Scratch bytes of a call: the bias table (bf16) and the partials (fp32 sums plus each chunk's max and total).
pub fn tableBytes(rows: usize, heads: u32) usize {
    return rows * heads * extent * 2;
}

pub fn partialBytes(rows: usize, heads: u32, n_chunks: u32) usize {
    return rows * heads * n_chunks * (head_dim * 4 + 8);
}

pub const Kernels = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    rel_table: cuda.Function,
    attn: cuda.Function,
    attn_fold: cuda.Function,
    merge: cuda.Function,
    pmod: cuda.Module,
    attn_prompt: cuda.Function,
    // fp8 caches: the same launches with the scales after their arguments
    prep8: cuda.Function,
    attn8: cuda.Function,
    attn_fold8: cuda.Function,
    attn_prompt8: cuda.Function,
    // int4 caches: the same launches with the fp16 group scales after their arguments, and the rotating merge
    prep4: cuda.Function,
    attn4: cuda.Function,
    attn_fold4: cuda.Function,
    attn_prompt4: cuda.Function,
    attn_prompt4_fp8: cuda.Function,
    expand_kv4_fp8: cuda.Function,
    attn_prompt4_fp8_preexp: cuda.Function,
    prompt4_fp8: bool = false,
    prompt4_preexp: bool = false,
    prompt4_preexp_hoist: bool = true,
    merge4: cuda.Function,
    // decode calls: K and V convs fused into prep (TF_INKLING2_DECODE_KV_CONV_PREP), by cache kind
    prep_conv: [3]cuda.Function, // bf16, fp8, int4
    prep_conv4_rel: cuda.Function, // int4 prep_conv4 + rel_table in one dependent launch
    conv_prep: bool,
    // tf_ink2_attn with each next K/V tile's loads in flight (TF_INKLING2_ATTN_DB), by cache kind: the same bits
    attn_db: [3]cuda.Function, // bf16 (two cp.async stages, db_shared), fp8, int4 (next codes in registers)
    attn_db4r: cuda.Function, // tf_ink2_attn_db4 with the rel biases made in the tile (TF_INKLING2_REL_FUSED)
    attn_sl_prompt4: cuda.Function, // TF_INKLING2_FA2_SLIDING: single-pass FA2 sliding prompt kernel for int4 KV
    sliding_snap: cuda.Function, // compact window-sized sliding KV snapshot pack/unpack across all sliding layers
    fa2_sliding: bool = false,
    rel_fused: bool = false, // TF_INKLING2_REL_FUSED: sliding prompt calls on int4 caches skip tf_ink2_rel_table
    db: Db = .auto,
    sms: u32 = 48, // the device's multiprocessors (bf16's prefetching blocks take one each)
    /// TF_INKLING2_PDL (Modules.load sets it): prep_conv, rel_table, attn{,8,4}, attn_db{,8,4} and merge{,4} launch
    /// dependent (attention.cu opens each with tf_pdl::enter()); prep, the fold and prompt kernels stay plain.
    pdl: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_attn);
        errdefer mod.unload();
        var pmod = try cuda.Module.load(d, cuda.kernels.inkling2_pattn);
        errdefer pmod.unload();
        const attn_prompt = try pmod.function("tf_ink2_attn_prompt");
        try attn_prompt.allowDynamicShared(prompt_shared);
        const attn_prompt8 = try pmod.function("tf_ink2_attn_prompt8");
        try attn_prompt8.allowDynamicShared(prompt_shared);
        const attn_prompt4 = try pmod.function("tf_ink2_attn_prompt4");
        try attn_prompt4.allowDynamicShared(prompt4_shared);
        const attn_prompt4_fp8 = try pmod.function("tf_ink2_attn_prompt4_fp8");
        try attn_prompt4_fp8.allowDynamicShared(prompt4_fp8_shared);
        const expand_kv4_fp8 = try pmod.function("tf_ink2_expand_kv4_fp8");
        const attn_prompt4_fp8_preexp = try pmod.function("tf_ink2_attn_prompt4_fp8_preexp");
        try attn_prompt4_fp8_preexp.allowDynamicShared(prompt4_preexp_shared);
        const attn_db = try mod.function("tf_ink2_attn_db");
        try attn_db.allowDynamicShared(db_shared);
        const env = @import("sys").environment;
        const db = try env.read(?bool, "TF_INKLING2_ATTN_DB", null);
        var dev: cuda.abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        return .{
            .sms = @intCast(@max(sms, 1)),
            .prep_conv = .{ try mod.function("tf_ink2_prep_conv"), try mod.function("tf_ink2_prep_conv8"), try mod.function("tf_ink2_prep_conv4") },
            .prep_conv4_rel = try mod.function("tf_ink2_prep_conv4_rel"),
            .conv_prep = try env.read(bool, "TF_INKLING2_DECODE_KV_CONV_PREP", true),
            .attn_db = .{ attn_db, try mod.function("tf_ink2_attn_db8"), try mod.function("tf_ink2_attn_db4") },
            .attn_db4r = try mod.function("tf_ink2_attn_db4r"),
            .attn_sl_prompt4 = try mod.function("tf_ink2_attn_sl_prompt4"),
            .sliding_snap = try mod.function("tf_ink2_sliding_snap"),
            .fa2_sliding = try env.read(bool, "TF_INKLING2_FA2_SLIDING", true),
            .rel_fused = try env.read(bool, "TF_INKLING2_REL_FUSED", true),
            .db = if (db) |on| (if (on) Db.on else Db.off) else .auto,
            .mod = mod,
            .pmod = pmod,
            .attn_prompt = attn_prompt,
            .attn_prompt8 = attn_prompt8,
            .prep8 = try mod.function("tf_ink2_prep8"),
            .attn8 = try mod.function("tf_ink2_attn8"),
            .attn_fold8 = try mod.function("tf_ink2_attn_fold8"),
            .attn_prompt4 = attn_prompt4,
            .attn_prompt4_fp8 = attn_prompt4_fp8,
            .expand_kv4_fp8 = expand_kv4_fp8,
            .attn_prompt4_fp8_preexp = attn_prompt4_fp8_preexp,
            .prompt4_fp8 = try env.read(bool, "TF_INKLING2_PROMPT4_FP8", true),
            .prompt4_preexp = try env.read(bool, "TF_INKLING2_PROMPT4_PREEXP", true),
            .prompt4_preexp_hoist = try env.read(bool, "TF_INKLING2_PROMPT4_PREEXP_HOIST", true),
            .prep4 = try mod.function("tf_ink2_prep4"),
            .attn4 = try mod.function("tf_ink2_attn4"),
            .attn_fold4 = try mod.function("tf_ink2_attn_fold4"),
            .merge4 = try mod.function("tf_ink2_merge4"),
            .prep = try mod.function("tf_ink2_prep"),
            .rel_table = try mod.function("tf_ink2_rel_table"),
            .attn = try mod.function("tf_ink2_attn"),
            .attn_fold = try mod.function("tf_ink2_attn_fold"),
            .merge = try mod.function("tf_ink2_merge"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.pmod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

/// The constants tf_ink2_prep takes from config.json.
pub const Prep = struct { qk_clip: f32, rel_clip: f32, floor: f32, alpha: f32, eps: f32 };

/// The rows' device inputs and outputs (addresses); row arrays are `rows` long, the caches the layer's.
pub const Rows = struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos: u64,
    seg_of: u64,
    segs: u64,
    tiles: u64,
    n_tiles: u32,
    last_pos: u32, // the call's latest row position (a global layer's chunks run to it)
    streams: u32 = 1, // segments in `segs`: one stream's prompt rows take the prompt kernel
    no_split: bool = false, // a query stripe: never the split kernel, so its rows' bits are the whole call's
    no_prompt: bool = false, // a piggybacked decode stripe: never the prompt FP8/BF16 kernel (use split/fold for 0-ULP parity)
    no_fp8_prompt: bool = false, // decode/verify calls > split_rows stay on exact BF16 attn_prompt4 (never lossy FP8)
};

fn int(x: anytype) c_int {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try goShared(f, s, grid, threads, 0, a);
}

fn goShared(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s, a);
}

/// goShared for a kernel that opens with tf_pdl::enter(): a dependent launch when `k.pdl`.
fn goDep(k: *const Kernels, f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared, .pdl = k.pdl }, s, a);
}

/// q, rel (per head) and k, v (per key head, written to the caches at pos % ring) from the projections' rows.
pub fn prep(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache) !void {
    var a: cuda.Args = .{};
    for (raw) |v| a.add(v);
    for (scales) |v| a.add(v);
    for ([_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    addScales(&a, kv);
    if (kv.int4) {
        a.add(kv.page_table);
        a.add(int(kv.max_pages));
    }
    try go(if (kv.int4) k.prep4 else if (kv.fp8()) k.prep8 else k.prep, s, .{ .x = r.rows, .y = r.heads + 2 * r.kv_heads }, 32, &a);
}

/// A decode call's K and V short convs for prepConv (attention.cu's ConvPrep): ops.conv's mode 0 on fp32 rows of
/// one part, without input rounding, per stream of `segs` (int4 a stream: row0, rows, state slot).
pub const ConvPrep = extern struct {
    segs: u64,
    n_streams: i32,
    pad: i32 = 0,
    state_stride: i64, // elements between the streams' states
    k_state: u64,
    v_state: u64,
    k_w: u64,
    v_w: u64,
    k_dyn: u64 = 0, // fp32 [rows][kv_heads][4] (global layers), 0: static taps
    v_dyn: u64 = 0,
    k_hist: u64 = 0, // fp32 [rows][kv_heads * 128] (0: none)
    v_hist: u64 = 0,
};

/// Most rows a stream may bring to prepConv: its K and V warps walk them in order, as tf_ink2_conv's 32-row block.
pub const conv_prep_rows = 32;

/// Whether a call's K and V convs fuse into prep: decode-sized calls (each stream's rows in one walk).
pub fn convPreps(k: *const Kernels, rows: usize) bool {
    return k.conv_prep and rows > 0 and rows <= conv_prep_rows;
}

/// prep with the K and V convs fused in: `raw` holds q, the convs' fp32 K and V inputs, rel (one launch for three).
pub fn prepConv(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache, cp: ConvPrep) !void {
    if (!convPreps(k, r.rows)) return error.Inkling2ConvPrep;
    var a: cuda.Args = .{};
    for (raw) |v| a.add(v);
    for (scales) |v| a.add(v);
    for ([_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    addScales(&a, kv);
    a.add(cp);
    if (kv.int4) {
        a.add(kv.page_table);
        a.add(int(kv.max_pages));
    }
    const rows = @max(r.rows, @as(u32, @intCast(cp.n_streams)));
    try goDep(k, k.prep_conv[kind(kv)], s, .{ .x = rows, .y = r.heads + 2 * r.kv_heads }, 32, 0, &a);
}

/// int4 prepConv + relTable in one dependent launch (same bits as prepConv(int4) followed by relTable).
pub fn prepConvRel4(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, proj: u64, tab: u64, kv: Cache, cp: ConvPrep) !void {
    if (!convPreps(k, r.rows) or !kv.int4) return error.Inkling2ConvPrep;
    var a: cuda.Args = .{};
    for (raw) |v| a.add(v);
    for (scales) |v| a.add(v);
    for ([_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    a.add(int(r.rows));
    addScales(&a, kv);
    a.add(cp);
    a.add(kv.page_table);
    a.add(int(kv.max_pages));
    a.add(proj);
    a.add(tab);
    const rel_rg = (r.rows + 3) / 4;
    const n_rel_blks = 32 * rel_rg;
    const q_pairs = r.rows * r.heads;
    const n_q_blks = (q_pairs + 3) / 4;
    const kv_warps = @as(u32, @intCast(cp.n_streams)) * 2 * r.kv_heads;
    const n_kv_blks = (kv_warps + 3) / 4;
    try goDep(k, k.prep_conv4_rel, s, .{ .x = n_rel_blks + n_q_blks + n_kv_blks }, 128, 0, &a);
}

/// A cache's kernel index: bf16, fp8, int4.
fn kind(kv: Cache) usize {
    return if (kv.int4) 2 else if (kv.fp8()) 1 else 0;
}

/// Two stages of a 64-key K and V tile (136-half rows): tf_ink2_attn_db's dynamic shared memory.
pub const db_shared: u32 = 2 * 2 * tile_keys * (head_dim + 8) * 2;

/// TF_INKLING2_ATTN_DB: 0 (off) or 1 (on) for every launch; unset, `auto` takes the prefetching kernels where they
/// measured faster on GB10 (tools/wave2_exact bench, TP2 decode shapes): int4 always (sliding -5..-8% to +1%,
/// global -5..-9%); fp8 on global layers (-2..-8%; sliding with 4+ rows a stream +5..+7%, its spills); bf16 while
/// the grid fits one block a multiprocessor (sliding -7..-14%; past it, two stages a block halve the blocks a
/// multiprocessor holds: global +14..+20%).
pub const Db = enum { auto, on, off };

pub fn prefetches(k: *const Kernels, kv: Cache, global_layer: bool, grid: cuda.Dim3) bool {
    return switch (k.db) {
        .off => false,
        .on => true,
        .auto => switch (kind(kv)) {
            0 => @as(u64, grid.x) * grid.y * grid.z <= k.sms,
            1 => global_layer,
            else => true,
        },
    };
}

/// A decode attention launch (tf_ink2_attn's arguments in `a`): the prefetching form where `prefetches` says.
fn attnGo(k: *const Kernels, s: cuda.Stream, kv: Cache, global_layer: bool, grid: cuda.Dim3, a: *cuda.Args) !void {
    const i = kind(kv);
    if (!prefetches(k, kv, global_layer, grid)) return goDep(k, if (kv.int4) k.attn4 else if (kv.fp8()) k.attn8 else k.attn, s, grid, 128, 0, a);
    return goDep(k, k.attn_db[i], s, grid, 128, if (i == 0) db_shared else 0, a);
}

/// Whether a sliding prompt call makes its rel biases inside attention (tf_ink2_attn_db4r) rather than from a table:
/// TF_INKLING2_REL_FUSED, an int4 cache and the prefetching kernels (which int4 always takes unless ATTN_DB=0).
pub fn fusesRel(k: *const Kernels, kv: Cache) bool {
    return k.rel_fused and kv.int4 and k.db != .off;
}

/// The bias table of each (row, head): its rel vector against the layer's rel_logits_proj [16][1024].
pub fn relTable(k: *const Kernels, s: cuda.Stream, r: Rows, rel: u64, proj: u64, tab: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ rel, proj, tab }) |v| a.add(v);
    try goDep(k, k.rel_table, s, .{ .x = r.rows * r.heads }, 256, 0, &a);
}

/// Within-layer slab cache for `tf_ink2_expand_kv4_fp8`.
/// Scoped strictly to ONE layer and ONE single-stream slice loop (never shared across streams or layers,
/// so `kept.zig` CoW/eviction never mutates cached chunks mid-layer).
/// Immutable completed chunks (`ci < cached_full` and `ci < persistCap(slab_bytes)`) keep their expanded
/// E4M3 slab across causal slices (`sl = 0..S-1`); the growing active tail chunk and any overflow chunks
/// (`ci >= persistCap`) re-expand into the reserved tail slot without overwriting cached completed slabs.
pub const PreexpCache = struct {
    base: u64 = 0,
    bytes: usize = 0,
    slab_bytes: usize = 0,
    cached_full: u32 = 0,

    pub fn maxSlots(self: PreexpCache, slab_bytes: usize) u32 {
        if (self.base == 0 or slab_bytes == 0) return 0;
        const n = self.bytes / slab_bytes;
        return @intCast(@min(n, std.math.maxInt(u32)));
    }

    pub fn persistCap(self: PreexpCache, slab_bytes: usize) u32 {
        const m = self.maxSlots(slab_bytes);
        return if (m >= 2) m - 1 else 0;
    }

    pub const Slot = struct {
        ptr: u64,
        hit: bool,
    };

    pub fn slotFor(self: PreexpCache, ci: u32, slab_bytes: usize, hoist_on: bool) Slot {
        const cap = if (hoist_on) self.persistCap(slab_bytes) else 0;
        if (cap == 0) {
            return .{ .ptr = self.base, .hit = false };
        }
        if (ci < cap) {
            return .{
                .ptr = self.base + @as(u64, ci) * @as(u64, slab_bytes),
                .hit = ci < self.cached_full,
            };
        }
        return .{
            .ptr = self.base + @as(u64, cap) * @as(u64, slab_bytes),
            .hit = false,
        };
    }

    pub fn recordCompleted(self: *PreexpCache, completed_chunks: u32, slab_bytes: usize, hoist_on: bool) void {
        if (!hoist_on) return;
        const cap = self.persistCap(slab_bytes);
        if (cap == 0) return;
        self.cached_full = @max(self.cached_full, @min(completed_chunks, cap));
    }
};

/// Attention into chunk partials (`stride` a row and head; a split call's sub-chunks), then the ordered merge.
/// `rel`: a sliding call that fusesRel passes its rel rows and the layer's rel_logits_proj; `tab` is then not read.
pub fn attend(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64, rel: ?[2]u64) !void {
    return attendWithSlab(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out, rel, 0);
}

pub fn attendWithSlab(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64, rel: ?[2]u64, preexp_slab: u64) !void {
    const slab_bytes: usize = @as(usize, r.kv_heads) * @as(usize, l.chunk) * 256;
    var local: PreexpCache = .{ .base = preexp_slab, .bytes = if (preexp_slab != 0) slab_bytes else 0 };
    return attendWithCache(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out, rel, &local);
}

pub fn attendWithCache(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64, rel: ?[2]u64, preexp: *PreexpCache) !void {
    if (slotsFor(l, r.last_pos + 1) > stride) return error.Inkling2Partials;
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, tab, r.segs, r.tiles, part_o, part_ml }) |v| a.add(v);
    var slots_rh = stride; // partials a row and head
    var per: u32 = 1; // partials a chunk: its sub-chunks' when split
    if (l.window > 0) {
        if (rel) |rp| if (k.fa2_sliding and kv.int4 and r.streams == 1 and r.rows >= 64 and
            l.window <= extent and l.ring % tile_keys == 0 and r.heads / r.kv_heads >= 6)
        {
            var sl: cuda.Args = .{};
            for ([_]u64{ q, kv.k, kv.v, kv.ks, kv.vs, rp[0], rp[1], sink, gate, r.segs, out }) |v| sl.add(v);
            for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window }) |v| sl.add(int(v));
            sl.add(scale);
            const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
            try go(k.attn_sl_prompt4, s, .{ .x = blocks, .y = r.kv_heads, .z = 1 }, prompt_threads, &sl);
            return;
        };
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(0));
        addScales(&a, kv);
        const grid: cuda.Dim3 = .{ .x = r.n_tiles, .y = r.kv_heads, .z = tileChunks(r.heads / r.kv_heads, l) };
        if (rel) |rp| {
            if (!fusesRel(k, kv)) return error.Inkling2RelFused;
            a.add(rp[0]);
            a.add(rp[1]);
            try goDep(k, k.attn_db4r, s, grid, 128, 0, &a);
        } else {
            if (kv.int4) {
                a.add(kv.page_table);
                a.add(int(kv.max_pages));
            }
            try attnGo(k, s, kv, false, grid, &a);
        }
    } else if (split(r, stride, slots)) {
        // every sub-chunk of `stride` chunks (past the rows return at once), so graphs replay by stride
        per = subs;
        slots_rh = stride * subs;
        for ([_]u32{ r.heads, r.kv_heads, l.ring, 0, l.chunk, 0, slots_rh }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(1));
        addScales(&a, kv);
        if (kv.int4) {
            a.add(kv.page_table);
            a.add(int(kv.max_pages));
        }
        try attnGo(k, s, kv, true, .{ .x = r.n_tiles, .y = r.kv_heads, .z = slots_rh }, &a);
    } else if (r.streams == 1 and !r.no_prompt) { // one stream's rows: 128 pairs a block share each K/V tile, the fold's bits
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, part_o, part_ml }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| p.add(int(v));
        p.add(scale);
        addScales(&p, kv);
        if (kv.int4) {
            p.add(kv.page_table);
            p.add(int(kv.max_pages));
        }
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        const slab_bytes: usize = @as(usize, r.kv_heads) * @as(usize, l.chunk) * 256;
        if (kv.int4 and !r.no_fp8_prompt and k.prompt4_fp8 and k.prompt4_preexp and preexp.maxSlots(slab_bytes) > 0 and r.rows >= 256 and l.chunk % tile_keys == 0) {
            if (preexp.slab_bytes != slab_bytes) {
                preexp.slab_bytes = slab_bytes;
                preexp.cached_full = 0;
            }
            const live_chunks = slotsFor(l, r.last_pos + 1);
            const full_tiles = l.chunk / tile_keys;
            var ci: u32 = 0;
            while (ci < live_chunks) : (ci += 1) {
                const slot = preexp.slotFor(ci, slab_bytes, k.prompt4_preexp_hoist);
                if (!slot.hit) {
                    var ep: cuda.Args = .{};
                    for ([_]u64{ kv.k, kv.v, kv.ks, kv.vs, r.segs, kv.page_table }) |v| ep.add(v);
                    for ([_]u32{ kv.max_pages, r.kv_heads, l.ring, l.chunk, ci }) |v| ep.add(int(v));
                    ep.add(slot.ptr);
                    try go(k.expand_kv4_fp8, s, .{ .x = full_tiles, .y = r.kv_heads, .z = 1 }, prompt_threads, &ep);
                }

                var cp: cuda.Args = .{};
                for ([_]u64{ q, kv.k, kv.v, tab, r.segs, part_o, part_ml }) |v| cp.add(v);
                for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| cp.add(int(v));
                cp.add(scale);
                cp.add(slot.ptr);
                cp.add(int(ci));
                try goShared(k.attn_prompt4_fp8_preexp, s, .{ .x = blocks, .y = r.kv_heads, .z = 1 }, prompt_threads, prompt4_preexp_shared, &cp);
            }
            const completed_chunks: u32 = @intCast((@as(usize, r.last_pos) + 1) / @as(usize, l.chunk));
            preexp.recordCompleted(completed_chunks, slab_bytes, k.prompt4_preexp_hoist);
        } else if (kv.int4 and !r.no_fp8_prompt and k.prompt4_fp8) {
            try goShared(k.attn_prompt4_fp8, s, .{ .x = blocks, .y = r.kv_heads, .z = stride }, prompt_threads, prompt4_fp8_shared, &p);
        } else if (kv.int4) {
            try goShared(k.attn_prompt4, s, .{ .x = blocks, .y = r.kv_heads, .z = stride }, prompt_threads, prompt4_shared, &p);
        } else {
            try goShared(if (kv.fp8()) k.attn_prompt8 else k.attn_prompt, s, .{ .x = blocks, .y = r.kv_heads, .z = stride }, prompt_threads, prompt_shared, &p);
        }
    } else { // a block a chunk, its sub-chunks folded in order
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        addScales(&a, kv);
        if (kv.int4) {
            a.add(kv.page_table);
            a.add(int(kv.max_pages));
        }
        try go(if (kv.int4) k.attn_fold4 else if (kv.fp8()) k.attn_fold8 else k.attn_fold, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = stride }, 128, &a);
    }
    var b: cuda.Args = .{};
    for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
    for ([_]u32{ r.heads, l.window, l.chunk, 0, slots_rh, per }) |v| b.add(int(v));
    try goDep(k, if (kv.int4) k.merge4 else k.merge, s, .{ .x = r.rows * r.heads }, head_dim, 0, &b);
}

/// An fp8 or int4 cache's scales after a launch's arguments (none for bf16 caches: their kernels take none).
fn addScales(a: *cuda.Args, kv: Cache) void {
    if (!kv.scaled()) return;
    a.add(kv.ks);
    a.add(kv.vs);
}

/// Whether a global call runs a block a sub-chunk: few rows, and partials for every row, head and sub-chunk.
pub fn split(r: Rows, stride: u32, slots: usize) bool {
    return !r.no_split and r.rows <= split_rows and @as(usize, r.rows) * r.heads * stride * subs <= slots;
}

/// Chunks a sliding tile's keys span at most: its rows (64 pairs over `group` heads) plus the window before them.
pub fn tileChunks(group: u32, l: Layer) u32 {
    return (63 / group + l.window) / l.chunk + 2;
}

/// Partials a (row, head) needs on a layer for positions below `context`: a sliding row's window, every global chunk.
pub fn slotsFor(l: Layer, context: usize) u32 {
    if (l.window > 0) return (l.window - 1) / l.chunk + 2;
    return chunks(context - 1, l.chunk);
}

/// The key chunk block `z` of a tile reads (attention.cu): a sliding tile counts from its first row's first key.
pub fn tileChunk(l: Layer, first_pos: usize, z: usize) usize {
    return if (l.window > 0) ((first_pos + 1) -| l.window) / l.chunk + z else z;
}

/// The partial slot tf_ink2_attn stores chunk `c` of a row at `pos` in; null outside the row's keys (stores nothing).
pub fn partialSlot(l: Layer, c: usize, pos: usize) ?usize {
    const lo = if (l.window > 0) (pos + 1) -| l.window else 0;
    if (c < lo / l.chunk or c > pos / l.chunk) return null;
    return c - lo / l.chunk;
}

/// Per sliding-layer device pointers for tf_ink2_sliding_snap (attention.cu ink2::SlidingLayerPtrs).
pub const SlidingLayerPtrs = extern struct {
    kc: u64,
    vc: u64,
    ks: u64,
    vs: u64,
};

/// Pack (`pack = true`) or unpack (`pack = false`) compact sliding-window KV snapshots across all sliding layers
/// in one launch. On unpack, also zero-fills chunk-aligned boundary padding `[lo_keep - pad_left, lo_keep)` and
/// `[at, at + pad_right)` with canonical non-NaN zeros so tile boundary reads never see uninitialized/NaN data.
pub fn slidingSnap(
    f: cuda.Function,
    s: cuda.Stream,
    layers_dev: u64,
    snap_buf: u64,
    n_sliding: usize,
    kv_heads: usize,
    ring: usize,
    snap_rows: usize,
    slot: usize,
    kv_kind: u32,
    keep_rows: usize,
    pad_left: usize,
    pad_right: usize,
    r_start0: usize,
    pack: bool,
) !void {
    const total_rows = if (pack) keep_rows else (pad_left + keep_rows + pad_right);
    if (n_sliding == 0 or kv_heads == 0 or total_rows == 0) return;
    var a: cuda.Args = .{};
    a.add(layers_dev);
    a.add(snap_buf);
    a.add(int(n_sliding));
    a.add(int(kv_heads));
    a.add(int(ring));
    a.add(int(snap_rows));
    a.add(int(slot));
    a.add(int(kv_kind));
    a.add(int(keep_rows));
    a.add(int(pad_left));
    a.add(int(pad_right));
    a.add(int(r_start0));
    a.add(int(@intFromBool(pack)));
    const row_blocks: u32 = @intCast((total_rows + 63) / 64);
    try go(f, s, .{ .x = row_blocks, .y = @intCast(n_sliding), .z = @intCast(2 * kv_heads) }, 128, &a);
}

test {
    _ = @import("kernels_test.zig");
}
