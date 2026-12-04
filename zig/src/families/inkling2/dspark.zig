//! Inkling 2 Small's DSpark drafter (mtp.safetensors) on CUDA: committed target taps into five layers' context
//! caches, an eight-row proposal block, and the folded Markov head walked greedily on the device. It runs on the
//! target's stream, so the tapped rows are read in order with no fence.
//! Alone (one rank, four, or TF_INKLING2_DSPARK_TP2=0) it runs on rank 0 and makes no NCCL call: the draft logits read
//! a whole copy of the unembedding. Split (TF_INKLING2_DSPARK_TP2, on at two ranks): both ranks run it in step (rank 0
//! sends each drafter step first, follow.Kind.draft), each tapping its own rows (the target's rows are the same bits
//! on both after every MLP conv), with the target's split: a rank's query and key heads of q, k, v and the context
//! k, v, its half of gate and up, and the matching columns of o and down, whose fp32 partials cross by the group's
//! gather and are added in rank order on both. The draft logits read each rank's resident head rows (no copy) and
//! the folded Markov head of the same rows; each walk step's (value, id) pairs cross and both ranks pick the same.
//! Math: the Metal Mini drafter (#4337, #4447), Inkling 2 Small's CUDA DSpark kernels (#4128) and the Inkling 2 Mini
//! DGX Spark recipe's CUDA drafter (MiaAI-Lab), at Small's widths (mtp.cu).
//! Fast path (TF_INKLING2_DSPARK_FP8, on unless 0): the five layers' projections, the draft head and the folded
//! Markov phi as row-scaled e4m3 copies on tensor cores, and a shared round's streams held as one batch of up to
//! `max_batch` blocks, so each weight is read once a round. Drafts alone read them: the target verifies every draft,
//! so replies stay token for token those of `"draft": false`.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const shared = @import("config.zig");
const engine = @import("engine.zig");
const fw = @import("forward.zig");
const ops = @import("ops.zig");
const sampler = @import("sampler.zig");
const weights = @import("pack_weights.zig");
const shard = @import("shard.zig");
const follow_steps = @import("follow.zig");

const dr = lanes.drafter;
const HoldCost = std.meta.Elem(@TypeOf(@as(dr.Facts, undefined).hold_costs));
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

/// The target's tapped layers, in the order a features row concatenates them (mtp_config target_layer_ids).
pub const taps = fw.tap_layers;
pub const hidden = 4608;
pub const heads = 48;
pub const kv_heads = 8;
pub const head_dim = 128;
const q_width = heads * head_dim;
const kv_width = kv_heads * head_dim;
pub const inter = 18432;
pub const rank = 256;
pub const n_layers = 5;
/// The global layer (mtp_config local_layer_ids: 0, 1, 3, 4 slide).
const global_layer = 2;
const fusions = n_layers + 1; // fuse_weight rows: the layers', then the Markov head's
/// A proposal block's rows (the pending token and seven masks) and the drafts it offers.
pub const block = 8;
pub const depth = block - 1;
pub const timed_depths = [_]u32{ 1, 2, 4, depth };

/// Quantize active draft depth into packed headRows bucket {0, 1, 2, 4, 7} so CUDA encode graphs
/// stay bounded (<= 4x keys per (B, lnc, gnc)) and packed row count B * n_bucket <= 56 < max_rows.
pub fn headBucket(n: usize) usize {
    if (n == 0) return 0;
    if (n <= 1) return 1;
    if (n <= 2) return 2;
    if (n <= 4) return 4;
    return depth;
}
pub const window = 1024;
/// A sliding layer's ring: the window, the block, rounded to 128.
pub const local_ring = std.mem.alignForward(usize, window + block, 128);
/// Committed rows one absorb pass takes (a prompt chunk's).
pub const absorb_rows = engine.prompt_rows;
const chunk = 1024;
const row_bytes = taps.len * hidden * 2;
/// Streams one hold pass batches: up to 8 streams (64 rows, mtp.cu's tf_ink2s_q4_tc_m4 at most; single hold at PARALLEL=8).
pub const max_batch = 8;
const max_rows = max_batch * block;
/// Kernel chunk width for kappa_r7_batch and vocab4/vocab8 kernels (<= 4 streams; second slice hits L2 cache).
const vocab_batch_max = 4;

/// The global layer's ring: the served window, its block, rounded to 128 (a block past the window never wraps).
pub fn globalRing(context: usize) usize {
    return std.mem.alignForward(usize, context + block, 128);
}

/// A stream's caches: four sliding rings and the global ring (K and V bf16), the newest f row and the walk.
pub fn laneBytes(context: usize) usize {
    return laneBytesAt(context, kv_heads);
}

/// laneBytes for a rank's `hk` key heads (split: half the rings).
pub fn laneBytesAt(context: usize, hk: usize) usize {
    const kvw = hk * head_dim;
    return (n_layers - 1) * 2 * local_ring * kvw * 2 + 2 * globalRing(context) * kvw * 2 + hidden * 2 + 256;
}

/// TF_INKLING2_DSPARK_TP2: the drafter split over two ranks (rank 0's `leader` sends each step to the other first).
pub const Split = struct {
    rank: usize,
    world: usize,
    group: *const cuda.tp_group.Group,
    leader: ?*follow_steps.Leader = null,
};

/// The drafter steps rank 0 sends the other rank (follow.Kind.draft, the header's depth).
pub const Op = enum(u32) { open = 1, reserve, absorb, hold, release };

/// Words a step's item takes: absorb (slot, source, row, start, rows), hold (slot, anchor, drafts, pending, from,
/// seed_lo, seed_hi, inv_t, top_k, top_p, min_log).
pub const item_words = 5;
pub const hold_item_words = 11;

const WalkSampleMeta = extern struct {
    seed: u64 = 0,
    inv_t: f32 = 0,
    base_pos: u32 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_log: f32 = -std.math.inf(f32),
    pad: u32 = 0,

    comptime {
        std.debug.assert(@sizeOf(WalkSampleMeta) == 32);
    }
};

const dspark_topk_max = 64;

const DsparkCand = extern struct {
    key: u32,
    id: u32,
};

const DsparkShardTopK = extern struct {
    local_max: f32,
    local_z: f32,
    win_id: i32,
    count: u32,
    cands: [dspark_topk_max]DsparkCand,

    comptime {
        std.debug.assert(@sizeOf(DsparkCand) == 8);
        std.debug.assert(@sizeOf(DsparkShardTopK) == 528);
        std.debug.assert(@sizeOf(DsparkShardTopK) % 16 == 0);
    }
};

const topk_pair_bytes = max_batch * @sizeOf(DsparkShardTopK);

/// A rank's part of the drafter: its query heads, key heads and intermediate rows (the whole at one rank).
pub const Part = struct {
    heads: shard.Span,
    kv: shard.Span,
    inter: shard.Span,

    pub fn of(r: usize, world: usize) !Part {
        const kv = try shard.Span.part(kv_heads, 1, r, world);
        const g = heads / kv_heads;
        return .{ .kv = kv, .heads = .{ .lo = kv.lo * g, .hi = kv.hi * g }, .inter = try shard.Span.part(inter, 128, r, world) };
    }
};

/// Rows [lo, hi) of a bf16 [n][k] tensor.
const Rows = struct {
    bytes: []const u8,
    n: usize,
    k: usize,

    fn of(t: core.checkpoint.Tensor, lo: usize, hi: usize) Rows {
        const k = t.dim(1);
        return .{ .bytes = t.bytes[lo * k * 2 .. hi * k * 2], .n = hi - lo, .k = k };
    }

    fn all(t: core.checkpoint.Tensor) Rows {
        return of(t, 0, t.dim(0));
    }
};

/// One rank's chunk of a walk step's gather: max_batch (value, id) pairs, then (TF_INKLING2_DSPARK_CHANCES) max_batch
/// fp32 softmax denominators and padding (16 bytes a stream, 16-byte aligned).
const pair_bytes = max_batch * 16;
const pair_stride = pair_bytes / 8; // float2 units between two ranks' pairs (tf_ink2s_pick_join's stride)

/// A row-major [n, k] weight on the device: bf16 at `ptr` (0: none), and/or e4m3 `codes` [n, k] with an fp32 scale
/// a row (0: none), or group-128 symmetric int4 `codes` [n, k/2] with fp32 scale [n, k/128] when `q4` is true.
const Linear = struct { ptr: u64, n: usize, k: usize, codes: u64 = 0, scale: u64 = 0, q4: bool = false };

const Layer = struct {
    qkv: Linear, // [q | k | v][H]
    ctx: Linear, // [k_ctx | v_ctx][H]
    o: Linear,
    gu: Linear, // [gate | up][H]
    down: Linear,
    input_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    k_norm_ctx: u64,
};

const Kernels = struct {
    mod: cuda.Module,
    fuse: cuda.Function,
    ctx_kv: cuda.Function,
    init_rows: cuda.Function,
    resnorm: cuda.Function,
    block_qkv: cuda.Function,
    attn: cuda.Function,
    attn_f: ?cuda.Function = null, // TF_INKLING2_DSPARK_ATTN_FIXED: tf_ink2s_attn_f (48 query rows a key head fixed)
    attn_tc: ?cuda.Function = null, // TF_INKLING2_DSPARK_ATTN_TC: Tensor Core hold attention (<= 48 query rows, sm_80+)
    merge: cuda.Function,
    swiglu: cuda.Function,
    kappa: cuda.Function,
    kappa_f: ?cuda.Function = null, // TF_INKLING2_KAPPA_FIXED: tf_ink2s_kappa_r7 (7 rows, C 4608 fixed)
    kappa_batch: cuda.Function, // tf_ink2s_kappa_r7_batch: batched across B<=4 streams (reads 14.94 MB rnn once)
    rnn_raw: cuda.Function,
    rnn_gate: cuda.Function,
    vocab: cuda.Function,
    pick_part: cuda.Function,
    pick: cuda.Function,
    fold: cuda.Function,
    mm8: [2]cuda.Function, // tf_ink2s_mm8_m1 (<= 16 rows), _m2 (<= 32)
    mm8f: [2]cuda.Function, // the same, fp32 out: a split rank's partial
    q4_quant_bf16: cuda.Function,
    q4_quant_q8: cuda.Function,
    q4_tc: [3]cuda.Function, // tf_ink2s_q4_tc_m1 (<= 16 rows), _m2 (<= 32), _m4 (<= 64)
    q4_tc_f32: [3]cuda.Function, // tf_ink2s_q4_tc_f32_m1 (<= 16 rows), _m2 (<= 32), _m4 (<= 64): split FP32 partial fallback
    phi8: cuda.Function,
    vocab8: cuda.Function,
    vocab8_pick: cuda.Function, // fused vocab8 + pick_part + lse_part (no x.logits DRAM traffic)
    vocab8_topk: cuda.Function, // fused vocab8 + block exact top-K (<= 64) for filtered coupled Gumbel-max
    vocab4_pick: [vocab_batch_max]cuda.Function, // fused group-128 INT4 phi + pick_part + lse_part + coupled sample (B=1..4)
    vocab4_topk: cuda.Function, // fused group-128 INT4 phi + block exact top-K (<= 64)
    ctx_kv_fp8: cuda.Function,
    block_qkv_fp8: cuda.Function,
    attn_tc_fp8: cuda.Function,
    block_qkv_meta: cuda.Function,
    block_qkv_fp8_meta: cuda.Function,
    attn_tc_meta: cuda.Function,
    attn_tc_fp8_meta: cuda.Function,
    merge_meta: cuda.Function,
    resnorm_parts: cuda.Function,
    resnorm_parts_c: ?cuda.Function = null, // TF_INKLING2_RESNORM_PARTS_C: P 2, C 4608, s kept in registers
    pick_local: cuda.Function,
    pick_join: cuda.Function,
    pick_chance: cuda.Function, // single-rank pick + chance for greedy/unfiltered coupled walk
    topk_local: cuda.Function, // K-way block top-K merge + single-rank filtered sample or split shard pack
    topk_join: cuda.Function, // split TP filtered top-K merge + coupled Gumbel-max sample + chance
    lse_part: cuda.Function, // TF_INKLING2_DSPARK_CHANCES
    lse_local: cuda.Function,
    chance_join: cuda.Function,
    gather_head_rows: cuda.Function,

    fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_mtp);
        errdefer mod.unload();
        var k: Kernels = undefined;
        k.mod = mod;
        inline for (.{ "fuse", "ctx_kv", "init_rows", "resnorm", "block_qkv", "attn", "merge", "swiglu", "kappa", "rnn_raw", "rnn_gate", "vocab", "pick_part", "pick", "fold" }) |name| {
            @field(k, name) = try mod.function("tf_ink2s_" ++ name);
        }
        k.mm8 = .{ try mod.function("tf_ink2s_mm8_m1"), try mod.function("tf_ink2s_mm8_m2") };
        k.mm8f = .{ try mod.function("tf_ink2s_mm8f_m1"), try mod.function("tf_ink2s_mm8f_m2") };
        k.q4_quant_bf16 = try mod.function("tf_ink2s_q4_quant_bf16");
        k.q4_quant_q8 = try mod.function("tf_ink2s_q4_quant_q8");
        k.q4_tc = .{ try mod.function("tf_ink2s_q4_tc_m1"), try mod.function("tf_ink2s_q4_tc_m2"), try mod.function("tf_ink2s_q4_tc_m4") };
        k.q4_tc_f32 = .{ try mod.function("tf_ink2s_q4_tc_f32_m1"), try mod.function("tf_ink2s_q4_tc_f32_m2"), try mod.function("tf_ink2s_q4_tc_f32_m4") };
        k.phi8 = try mod.function("tf_ink2s_phi8");
        // k starts undefined: every optional kernel is set either way
        k.attn_f = if (try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_ATTN_FIXED", true)) try mod.function("tf_ink2s_attn_f") else null;
        k.attn_tc = if (try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_ATTN_TC", true) and try d.currentCapability() >= 80) try mod.function("tf_ink2s_attn_tc") else null;
        k.vocab8 = try mod.function("tf_ink2s_vocab8");
        k.vocab8_pick = try mod.function("tf_ink2s_vocab8_pick");
        k.vocab8_topk = try mod.function("tf_ink2s_vocab8_topk");
        k.vocab4_pick = .{
            try mod.function("tf_ink2s_vocab4_pick_b1"),
            try mod.function("tf_ink2s_vocab4_pick_b2"),
            try mod.function("tf_ink2s_vocab4_pick_b3"),
            try mod.function("tf_ink2s_vocab4_pick_b4"),
        };
        k.vocab4_topk = try mod.function("tf_ink2s_vocab4_topk");
        k.ctx_kv_fp8 = try mod.function("tf_ink2s_ctx_kv_fp8");
        k.block_qkv_fp8 = try mod.function("tf_ink2s_block_qkv_fp8");
        k.attn_tc_fp8 = try mod.function("tf_ink2s_attn_tc_fp8");
        k.block_qkv_meta = try mod.function("tf_ink2s_block_qkv_meta");
        k.block_qkv_fp8_meta = try mod.function("tf_ink2s_block_qkv_fp8_meta");
        k.attn_tc_meta = try mod.function("tf_ink2s_attn_tc_meta");
        k.attn_tc_fp8_meta = try mod.function("tf_ink2s_attn_tc_fp8_meta");
        k.merge_meta = try mod.function("tf_ink2s_merge_meta");
        k.resnorm_parts = try mod.function("tf_ink2s_resnorm_parts");
        k.kappa_f = if (try @import("sys").environment.read(bool, "TF_INKLING2_KAPPA_FIXED", true)) try mod.function("tf_ink2s_kappa_r7") else null;
        k.kappa_batch = try mod.function("tf_ink2s_kappa_r7_batch");
        k.resnorm_parts_c = if (try @import("sys").environment.read(bool, "TF_INKLING2_RESNORM_PARTS_C", true)) try mod.function("tf_ink2s_resnorm_parts_c") else null;
        k.pick_local = try mod.function("tf_ink2s_pick_local");
        k.pick_join = try mod.function("tf_ink2s_pick_join");
        k.pick_chance = try mod.function("tf_ink2s_pick_chance");
        k.topk_local = try mod.function("tf_ink2s_topk_local");
        k.topk_join = try mod.function("tf_ink2s_topk_join");
        k.lse_part = try mod.function("tf_ink2s_lse_part");
        k.lse_local = try mod.function("tf_ink2s_lse_local");
        k.chance_join = try mod.function("tf_ink2s_chance_join");
        k.gather_head_rows = try mod.function("tf_ink2s_gather_head_rows");
        return k;
    }
};

const AttnArgs = extern struct {
    q: u64,
    kc: u64,
    vc: u64,
    po: u64,
    pml: u64,
    T: i32,
    hq: i32,
    hk: i32,
    ring: i32,
    lo: i32,
    hi: i32,
    c0: i32,
    scale: f32,
    pt: u64 = 0,
    max_pages: i32 = 0,
    slot: i32 = 0,
    ksc: u64 = 0,
    vsc: u64 = 0,
};

/// One stream's draft state: its rings, the newest f row and the last walk.
const Slot = struct {
    k: [n_layers]u64,
    v: [n_layers]u64,
    rings: [n_layers]usize,
    newest: u64,
    walk: u64, // int32 [block]: the pending token, then the drafts
    used: bool = false,
};

const LaneState = struct {
    slot: usize,
    from: u64 = 0, // the first committed row the context holds (a resumed prompt starts past 0)
    end: u64 = 0, // rows [from, end) absorbed
    held: u32 = 0,
    walk_host: [block]i32 = @splat(0),
    walk_ready: bool = false,
    chance: [block]f32 = @splat(0), // TF_INKLING2_DSPARK_CHANCES: the held drafts' probabilities under the drafter
    chance_n: u32 = 0, // how many of them are valid (0: none)
};

const WalkKey = struct { B: u8, n: u8, filtered: bool = false };
const EncKey = struct { B: u8, lnc: u16, gnc: u16, n_bucket: u8 };
const EncodeMeta = extern struct {
    k: [n_layers]u64,
    v: [n_layers]u64,
    rings: [n_layers]i32,
    anchor: i32,
    slot: i32,
    lo_local: i32,
    lo_global: i32,
    hi: i32,
    c0_local: i32,
    nc_local: i32,
    c0_global: i32,
    nc_global: i32,
    _pad: [2]i32 = .{ 0, 0 },
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target: *const weights.Weights,
    ops_k: *const ops.Kernels,
    gemm: ?*fw.Bf16Prompt, // rank 0's cuBLASLt for absorbed prompt rows (null: row dots)
    k: Kernels,
    eps: f32,
    theta: f32,
    cap: f32,
    context: usize,
    vocab: usize, // the head's rows (padded vocabulary)
    valid: usize, // its real tokens
    eng: *const engine.Engine,
    split: ?Split = null, // TF_INKLING2_DSPARK_TP2
    part: Part = undefined, // this rank's heads, key heads and intermediate rows
    vlo: usize = 0, // the draft logits' rows: global ids [vlo, vlo + nv), the first nvalid real
    nv: usize = 0,
    nvalid: usize = 0,
    head: ?weights.Linear = null, // split: the rank's resident head rows (the target's own)
    head_q4: ?Linear = null, // TF_INKLING2_DSPARK_Q4: group-128 int4 copy of split resident head rows (paid by layer Q4 savings)
    gath: u64 = 0, // split: fp32 [world][max_rows][H], every rank's partial of o or down
    pairs: u64 = 0, // split: float2 [world][max_batch], every rank's (value, id) of a walk step
    topk_parts: u64 = 0, // DsparkCand [max_batch][max_parts][64]: per-block exact top-K for filtered coupled walk
    topk_pairs: u64 = 0, // split: DsparkShardTopK [world][max_batch], gathered across ranks in filtered walk
    layers: [n_layers]Layer = undefined,
    unembed: Linear = undefined, // alone: the whole head [vocab][H], e4m3 rows (fp8), else bf16
    fp8: bool = true, // TF_INKLING2_DSPARK_FP8: e4m3 layers, head and phi
    q4: bool = false, // TF_INKLING2_DSPARK_Q4: group-128 symmetric int4 layers + draft head on sm_80+
    fuse: u64 = 0,
    mask: u64 = 0,
    norm: u64 = 0,
    rnn: u64 = 0,
    rnn_bias: u64 = 0,
    w1: u64 = 0,
    phi: u64 = 0,
    beta: u64 = 0,
    phi8: u64 = 0, // e4m3 phi [V][R] (fp8), its row scales in phi_scales
    phi_scales: u64 = 0,
    dflare: u64 = 0, // [6][H]: the five layers', then the Markov head's
    // scratch, one hold or one absorb pass at a time on the target's stream; a hold's rows are max_rows at most
    c: u64 = 0, // bf16 [6][absorb_rows][H]
    kv: u64 = 0, // bf16 [absorb_rows][2 * kv]
    x: u64 = 0,
    x_head: u64 = 0, // bf16 [max_batch * depth][H]: packed active-depth rows for headRows (leaves x.x intact for kappa_batch)
    resid: u64 = 0,
    next_resid: u64 = 0,
    y: u64 = 0,
    anchor: u64 = 0, // bf16 [max_batch][H]
    pend: u64 = 0, // int32 [max_batch]: the held streams' pending tokens
    walks: u64 = 0, // u64 [max_batch]: the held streams' walks
    newests: u64 = 0, // u64 [max_batch]: the held streams' newest f rows (for batched kappa_r7)
    qkv: u64 = 0,
    q: u64 = 0,
    att: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    base: u64 = 0, // bf16 [max_rows - 1][V]: stream s's step j at packed row s * headBucket(max_n) + j
    kappa: u64 = 0, // fp32 [max_batch][7][3R]
    state: u64 = 0, // bf16 [max_batch][R]
    latent: u64 = 0, // bf16 [max_batch][R]
    logits: u64 = 0, // fp32 [max_batch][V]
    raw: u64 = 0, // fp32 [max_batch][3R]: a recurrence step's sums
    picks: u64 = 0, // float2 [max_batch][V / 4096]: the pick's first stage
    po: u64 = 0,
    pml: u64 = 0,
    chunks: usize = 0,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    weight_bytes: usize = 0,
    slots: std.ArrayList(Slot) = .empty,
    slot_bufs: std.ArrayList(DeviceBuffer) = .empty,
    pool_pages: usize = 0,
    max_pages: usize = 0,
    global_k_pool: u64 = 0,
    global_v_pool: u64 = 0,
    global_ks_pool: u64 = 0,
    global_vs_pool: u64 = 0,
    global_kv_fp8: bool = false,
    pt_slots: usize = 0,
    page_table_host: []i32 = &.{},
    page_table_dev: ?DeviceBuffer = null,
    page_free: []bool = &.{},
    free_pages: usize = 0,
    page_table_dirty: bool = false,
    lanes: std.AutoHashMapUnmanaged(*Stream, LaneState) = .empty,
    debug: bool = false, // TF_INKLING2_DSPARK_DEBUG: each block's drafts and scales in the log
    chances_on: bool = false, // TF_INKLING2_DSPARK_CHANCES: each draft's probability (logged with TF_INKLING2_VERIFY_TRACE)
    grant: bool = false, // TF_INKLING2_DSPARK_GRANT: the depth rule prices verify rows by them (needs chances_on)
    calib: bool = false, // TF_INKLING2_DSPARK_CALIB: a draft's chance from its p through calib_table, not p itself
    sums: u64 = 0, // fp32 [max_batch][V / 4096]: tf_ink2s_lse_part's block sums
    chance_dev: u64 = 0, // fp32 [max_batch][block]: the walk's chances
    hold_host: ?cuda.HostBuffer = null, // pinned staging for async holdFn D2H (chance_dev + walk_host)
    step_ms: f64 = 0, // a timed block's ms / depth: the depth rule prices a drafted round by it (fixed block)
    batch_ms: [max_batch]f64 = @splat(0), // a timed hold pass of 1..max_batch blocks at full depth
    hold_costs: [max_batch * timed_depths.len]HoldCost = undefined,
    sampled_hold_costs: [max_batch * timed_depths.len]HoldCost = undefined,
    phi_q4: bool = false,
    walk_graph_on: bool = false,
    walk_gengine: cuda.graph_cache.CudaEngine = undefined,
    walk_graphs: cuda.graph_cache.Cache(WalkKey) = undefined,
    enc_meta: u64 = 0,
    enc_graph_on: bool = false,
    enc_gengine: cuda.graph_cache.CudaEngine = undefined,
    enc_graphs: cuda.graph_cache.Cache(EncKey) = undefined,
    walk_sample_meta: u64 = 0,
    coupled_sample: bool = true,

    fn alloc(x: *Drafter, bytes: usize) !u64 {
        var b = try DeviceBuffer.alloc(x.d, @max(bytes, 256));
        errdefer b.free();
        try x.buffers.append(x.gpa, b);
        return b.ptr;
    }

    fn upload(x: *Drafter, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(x.d, bytes);
        errdefer b.free();
        try x.buffers.append(x.gpa, b);
        x.weight_bytes += bytes.len;
        return b.ptr;
    }

    /// Rows of `parts` stacked as one weight: e4m3 rows (quantized on the device, the bf16 copy dropped) when `fp8`,
    /// else bf16; `both` keeps the bf16 copy beside the codes.
    fn stackAs(x: *Drafter, parts: []const Rows, fp8: bool, both: bool) !Linear {
        if (!fp8) return x.stack(parts);
        const k = parts[0].k;
        var n: usize = 0;
        for (parts) |p| n += p.n;
        if (k % 64 != 0) return error.DSparkTensorShape;
        var tmp = try DeviceBuffer.alloc(x.d, n * k * 2);
        defer tmp.free();
        var at: usize = 0;
        for (parts) |p| {
            if (p.k != k) return error.DSparkTensorShape;
            const len = p.n * k * 2;
            try cuda.copy_source.enqueue(x.d, tmp.ptr + at, p.bytes[0..len], x.s);
            at += len;
        }
        var w = try x.quantize(tmp.ptr, n, k);
        if (both) {
            w.ptr = try x.alloc(n * k * 2);
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(w.ptr, tmp.ptr, n * k * 2, x.s.handle), "cuMemcpyDtoDAsync");
            x.weight_bytes += n * k * 2;
        }
        try x.s.synchronize();
        return w;
    }

    /// Columns [lo, hi) of a bf16 [n][k] tensor as e4m3 codes with the whole rows' scales (amax / 448 over all k
    /// columns): the whole weight's codes, sliced, so a split rank's partial and the other's add to the whole row's sum.
    fn colsAs(x: *Drafter, t: core.checkpoint.Tensor, lo: usize, hi: usize) !Linear {
        const n = t.dim(0);
        const k = t.dim(1);
        const w = hi - lo;
        if (k % 64 != 0 or w % 64 != 0 or hi > k) return error.DSparkTensorShape;
        if (x.q4 and w % 128 == 0) {
            var tmp = try DeviceBuffer.alloc(x.d, n * k * 2 + n * w * 2);
            defer tmp.free();
            try cuda.copy_source.enqueue(x.d, tmp.ptr, t.bytes[0 .. n * k * 2], x.s);
            const sub = tmp.ptr + n * k * 2;
            const p: cuda.abi.Memcpy2D = .{ .src = tmp.ptr + lo * 2, .src_pitch = k * 2, .dst = sub, .dst_pitch = w * 2, .width = w * 2, .height = n };
            try x.d.check(x.d.api.cuMemcpy2DAsync_v2(&p, x.s.handle), "cuMemcpy2DAsync");
            const res = try x.quantizeQ4(sub, n, w);
            try x.s.synchronize();
            return res;
        }
        var tmp = try DeviceBuffer.alloc(x.d, n * k * 2 + n * k);
        defer tmp.free();
        try cuda.copy_source.enqueue(x.d, tmp.ptr, t.bytes[0 .. n * k * 2], x.s);
        const all = tmp.ptr + n * k * 2;
        const scale = try x.alloc(n * 4);
        try ops.fp8Rows(x.ops_k, x.s, tmp.ptr, all, scale, n, k);
        const codes = try x.alloc(n * w);
        x.weight_bytes += n * w + n * 4;
        const p: cuda.abi.Memcpy2D = .{ .src = all + lo, .src_pitch = k, .dst = codes, .dst_pitch = w, .width = w, .height = n };
        try x.d.check(x.d.api.cuMemcpy2DAsync_v2(&p, x.s.handle), "cuMemcpy2DAsync");
        try x.s.synchronize();
        return .{ .ptr = 0, .n = n, .k = w, .codes = codes, .scale = scale };
    }

    /// A bf16 [n, k] device weight's group-128 symmetric int4 copy: codes [n, k/2] and fp32 scales [n, k/128].
    fn quantizeQ4(x: *Drafter, w: u64, n: usize, k: usize) !Linear {
        const ng = k / 128;
        const codes = try x.alloc(n * (k / 2));
        const scale = try x.alloc(n * ng * 4);
        x.weight_bytes += n * (k / 2) + n * ng * 4;
        var a: cuda.Args = .{};
        for ([_]u64{ w, codes, scale }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(k)));
        try go(x.k.q4_quant_bf16, x.s, .{ .x = @intCast((n * ng + 7) / 8) }, 256, &a);
        return .{ .ptr = 0, .n = n, .k = k, .codes = codes, .scale = scale, .q4 = true };
    }

    /// A bf16 [n, k] device weight's e4m3 (or group-128 int4 when x.q4) copy: codes and scales.
    fn quantize(x: *Drafter, w: u64, n: usize, k: usize) !Linear {
        if (x.q4 and k % 128 == 0) return x.quantizeQ4(w, n, k);
        const codes = try x.alloc(n * k);
        const scale = try x.alloc(n * 4);
        x.weight_bytes += n * k + n * 4;
        try ops.fp8Rows(x.ops_k, x.s, w, codes, scale, n, k);
        return .{ .ptr = 0, .n = n, .k = k, .codes = codes, .scale = scale };
    }

    /// Rows of `parts` stacked as one bf16 [sum n][k] weight.
    fn stack(x: *Drafter, parts: []const Rows) !Linear {
        const k = parts[0].k;
        var n: usize = 0;
        for (parts) |p| {
            if (p.k != k) return error.DSparkTensorShape;
            n += p.n;
        }
        if (parts.len == 1) return .{ .ptr = try x.upload(parts[0].bytes[0 .. n * k * 2]), .n = n, .k = k };
        const host = try x.gpa.alloc(u8, n * k * 2);
        defer x.gpa.free(host);
        var at: usize = 0;
        for (parts) |p| {
            const len = p.n * k * 2;
            @memcpy(host[at..][0..len], p.bytes[0..len]);
            at += len;
        }
        return .{ .ptr = try x.upload(host), .n = n, .k = k };
    }

    /// `dir`: the checkpoint folder (its mtp.safetensors and its shards' unembedding) or the .safetensors file.
    /// `split`: this rank's part of a split drafter (both ranks call init in step; null: rank 0 alone).
    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: *engine.Engine, model_dir: []const u8, dir: []const u8, split: ?Split) !*Drafter {
        const x = load(gpa, io, e, model_dir, dir, split) catch |err| {
            if (split) |sp| _ = agree(sp, e, false) catch {};
            return err;
        };
        errdefer x.deinit();
        if (split) |sp| if (!try agree(sp, e, true)) return error.DSparkPeerFailed;
        try x.timeBlock(io);
        return x;
    }

    /// A split rank that cannot open its part says so, so the other's init ends instead of waiting for it.
    pub fn refuse(sp: Split, e: *engine.Engine) void {
        _ = agree(sp, e, false) catch {};
    }

    /// Every split rank's word that its part loaded: true when all did (the first gather the parts make in step).
    fn agree(sp: Split, e: *engine.Engine, ok: bool) !bool {
        var b = try DeviceBuffer.alloc(e.d, 16 * sp.world);
        defer b.free();
        const mine = [4]u32{ @intFromBool(ok), 0, 0, 0 };
        try b.upload(sp.rank * 16, std.mem.sliceAsBytes(&mine));
        try sp.group.allGather(e.stream, b.ptr + sp.rank * 16, b.ptr, 16);
        try e.stream.synchronize();
        try sp.group.check();
        var all: [4 * 8]u32 = undefined;
        if (sp.world > 8) return error.DSparkSplitWorld;
        try b.download(0, std.mem.sliceAsBytes(all[0 .. 4 * sp.world]));
        for (0..sp.world) |q| if (all[4 * q] == 0) return false;
        return true;
    }

    fn load(gpa: std.mem.Allocator, io: std.Io, e: *engine.Engine, model_dir: []const u8, dir: []const u8, split: ?Split) !*Drafter {
        const mtp = try readMtp(gpa, io, model_dir);
        try admit(mtp, &e.c);
        const x = try gpa.create(Drafter);
        errdefer gpa.destroy(x);
        x.* = .{ .gpa = gpa, .d = e.d, .s = e.stream, .target = &e.w, .ops_k = &e.m.ops, .gemm = if (e.m.bf16_gemm) |*g| g else null, .k = try Kernels.load(e.d), .eps = e.c.eps, .theta = mtp.rope_theta, .cap = e.c.logit_softcap, .context = e.capacity, .vocab = e.c.vocab, .valid = e.c.real_vocab, .eng = e, .split = split };
        errdefer x.deinit();
        const pool_toks = fw.globalPoolTokens();
        if (pool_toks > 0) {
            x.pool_pages = std.math.divCeil(usize, pool_toks, chunk) catch unreachable;
            x.max_pages = std.math.divCeil(usize, globalRing(x.context), chunk) catch unreachable;
        }
        x.debug = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_DEBUG", false);
        x.chances_on = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_CHANCES", true);
        x.grant = x.chances_on and try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_GRANT", true);
        x.calib = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_CALIB", false);
        x.fp8 = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_FP8", true);
        const cap_sm80 = try e.d.currentCapability() >= 80;
        x.q4 = x.fp8 and try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_Q4", true) and cap_sm80;
        x.phi_q4 = x.fp8 and try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_PHI_Q4", false) and cap_sm80 and rank % 128 == 0;
        x.walk_graph_on = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_WALK_GRAPH", true);
        x.walk_gengine = .{ .d = e.d };
        x.walk_graphs = .init(gpa, x.walk_gengine.engine(), .{});
        x.walk_graphs.name = "dspark walk";
        x.enc_graph_on = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_ENCODE_GRAPH", true);
        x.coupled_sample = try @import("sys").environment.read(bool, "TF_INKLING2_DSPARK_COUPLED_SAMPLE", true);
        x.enc_gengine = .{ .d = e.d };
        x.enc_graphs = .init(gpa, x.enc_gengine.engine(), .{});
        x.enc_graphs.name = "dspark encode";
        if (split) |sp| {
            if (!x.fp8) return error.DSparkSplitFp8; // native.splitFor refuses this first
            x.part = try Part.of(sp.rank, sp.world);
            const v = e.w.share.vocab;
            if (sp.world != e.w.share.world or sp.rank != e.w.share.rank or v.hi > x.vocab) return error.DSparkSplitWorld;
            x.head = switch (e.w.head) {
                .q8, .bf16 => e.w.head,
                .exl3 => return error.DSparkSplitHead,
            };
            x.vlo = v.lo;
            x.nv = v.len();
            if (sp.rank != 0) x.debug = false; // rank 0 logs
        } else {
            x.part = try Part.of(0, 1);
            x.nv = x.vocab;
        }
        x.nvalid = @min(x.nv, x.valid -| x.vlo);
        {
            var ck: core.checkpoint.Checkpoint = .{ .gpa = gpa, .io = io };
            defer ck.close();
            if (std.mem.endsWith(u8, dir, ".safetensors")) {
                try ck.add(std.fs.path.dirname(dir) orelse ".", std.fs.path.basename(dir));
            } else ck.add(dir, "mtp.safetensors") catch |err| {
                std.log.err("Inkling 2 Small DSpark: cannot open {s}/mtp.safetensors ({s})", .{ dir, @errorName(err) });
                return error.DSparkMissingFile;
            };
            try x.loadWeights(&ck);
            try x.scratch();
            // the whole head from the target's shards: the drafter's base logits and the folded Markov head
            var head = try core.Checkpoint.openModelPrefix(gpa, io, model_dir, weights.prefix ++ "unembed");
            defer core.checkpoint.cache.close(&head);
            const u = head.get(weights.prefix ++ "unembed.weight") catch {
                std.log.err("Inkling 2 Small DSpark: the target's shards have no {s}unembed.weight", .{weights.prefix});
                return error.DSparkMissingTensor;
            };
            if (!u.is(.bf16, &.{ x.vocab, hidden })) return error.DSparkTensorShape;
            if (x.split != null) {
                // this rank's rows of the bf16 head only while the Markov head folds through them; the draft logits
                // read the target's resident rows of the same ids
                var tmp = try DeviceBuffer.fromHost(x.d, u.bytes[x.vlo * hidden * 2 ..][0 .. x.nv * hidden * 2]);
                defer tmp.free();
                head.release();
                x.unembed = .{ .ptr = tmp.ptr, .n = x.nv, .k = hidden };
                try x.foldHead(&ck);
                x.unembed = .{ .ptr = 0, .n = x.nv, .k = hidden };
                if (x.phi_q4) try x.q4Phi() else try x.fp8Phi();
                if (x.q4 and hidden % 128 == 0) {
                    if (e.w.head_q4) |hq| if (hq.n == x.nv and hq.k == hidden and hq.vlo == x.vlo) {
                        // Borrow target's exact-same g128 symmetric INT4 head_q4 (0 B duplicate VRAM).
                        x.head_q4 = .{ .ptr = 0, .n = hq.n, .k = hq.k, .codes = hq.codes, .scale = hq.scale, .q4 = true };
                    };
                    if (x.head_q4 == null) if (x.head) |h| switch (h) {
                        .q8 => |q| {
                            const ng = hidden / 128;
                            const codes = try x.alloc(q.n * (hidden / 2));
                            const scale = try x.alloc(q.n * ng * 4);
                            x.weight_bytes += q.n * (hidden / 2) + q.n * ng * 4;
                            var qa: cuda.Args = .{};
                            for ([_]u64{ q.codes, q.scale, codes, scale }) |v| qa.add(v);
                            qa.add(@as(i32, @intCast(q.n)));
                            qa.add(@as(i32, @intCast(hidden)));
                            try go(x.k.q4_quant_q8, x.s, .{ .x = @intCast((q.n * ng + 7) / 8) }, 256, &qa);
                            x.head_q4 = .{ .ptr = 0, .n = q.n, .k = hidden, .codes = codes, .scale = scale, .q4 = true };
                        },
                        else => {},
                    };
                }
                try x.s.synchronize();
            } else if (x.fp8) {
                // the bf16 head only while the Markov head folds through it, then its e4m3 rows alone
                var tmp = try DeviceBuffer.fromHost(x.d, u.bytes);
                defer tmp.free();
                head.release();
                x.unembed = .{ .ptr = tmp.ptr, .n = x.vocab, .k = hidden };
                try x.foldHead(&ck);
                x.unembed = try x.quantize(tmp.ptr, x.vocab, hidden);
                if (x.phi_q4) try x.q4Phi() else try x.fp8Phi();
                try x.s.synchronize();
            } else {
                x.unembed = .{ .ptr = try x.upload(u.bytes), .n = x.vocab, .k = hidden };
                head.release();
                try x.foldHead(&ck);
            }
        }
        try x.s.synchronize();
        if (x.split) |sp| {
            std.log.info("Inkling 2 Small DSpark: rank {d} of {d}'s part, fp8 drafter weights {d:.2} GiB (heads {d}..{d}, key heads {d}..{d}, intermediate {d}..{d}, folded head rows {d}..{d}; draft logits on the resident {s} head)", .{ sp.rank, sp.world, @as(f64, @floatFromInt(x.weight_bytes)) / (1 << 30), x.part.heads.lo, x.part.heads.hi, x.part.kv.lo, x.part.kv.hi, x.part.inter.lo, x.part.inter.hi, x.vlo, x.vlo + x.nv, @tagName(x.head.?) });
        } else std.log.info("Inkling 2 Small DSpark: {s} drafter weights {d:.2} GiB (layers, head, folded head)", .{ if (x.fp8) "fp8" else "bf16", @as(f64, @floatFromInt(x.weight_bytes)) / (1 << 30) });
        return x;
    }

    fn get(ck: *core.checkpoint.Checkpoint, name: []const u8, shape: []const usize) !core.checkpoint.Tensor {
        const t = ck.get(name) catch {
            std.log.err("Inkling 2 Small DSpark: mtp.safetensors has no {s}", .{name});
            return error.DSparkMissingTensor;
        };
        if (!t.is(.bf16, shape)) {
            std.log.err("Inkling 2 Small DSpark: {s} is not bf16{any}", .{ name, shape });
            return error.DSparkTensorShape;
        }
        return t;
    }

    fn layerTensor(ck: *core.checkpoint.Checkpoint, i: usize, suffix: []const u8, shape: []const usize) !core.checkpoint.Tensor {
        var b: [96]u8 = undefined;
        return get(ck, try std.fmt.bufPrint(&b, "layers.{d}.{s}", .{ i, suffix }), shape);
    }

    fn loadWeights(x: *Drafter, ck: *core.checkpoint.Checkpoint) !void {
        const H = hidden;
        const dflare = try x.gpa.alloc(u8, fusions * H * 2);
        defer x.gpa.free(dflare);
        for (&x.layers, 0..) |*l, i| {
            const q = try layerTensor(ck, i, "self_attn.q_proj.weight", &.{ q_width, H });
            const k = try layerTensor(ck, i, "self_attn.k_proj.weight", &.{ kv_width, H });
            const v = try layerTensor(ck, i, "self_attn.v_proj.weight", &.{ kv_width, H });
            const kc = try layerTensor(ck, i, "self_attn.k_proj_ctx.weight", &.{ kv_width, H });
            const vc = try layerTensor(ck, i, "self_attn.v_proj_ctx.weight", &.{ kv_width, H });
            const g = try layerTensor(ck, i, "mlp.gate_proj.weight", &.{ inter, H });
            const u = try layerTensor(ck, i, "mlp.up_proj.weight", &.{ inter, H });
            const f = x.fp8;
            const hq = x.part.heads;
            const hk = x.part.kv;
            const ir = x.part.inter;
            const qlo = hq.lo * head_dim;
            const qhi = hq.hi * head_dim;
            const klo = hk.lo * head_dim;
            const khi = hk.hi * head_dim;
            l.qkv = try x.stackAs(&.{ Rows.of(q, qlo, qhi), Rows.of(k, klo, khi), Rows.of(v, klo, khi) }, f, false);
            // bf16 for absorbed prompt rows (cuBLASLt), e4m3 for a round's
            l.ctx = try x.stackAs(&.{ Rows.of(kc, klo, khi), Rows.of(vc, klo, khi) }, f, true);
            const o = try layerTensor(ck, i, "self_attn.o_proj.weight", &.{ H, q_width });
            l.o = if (x.split != null) try x.colsAs(o, qlo, qhi) else try x.stackAs(&.{Rows.all(o)}, f, false);
            l.gu = try x.stackAs(&.{ Rows.of(g, ir.lo, ir.hi), Rows.of(u, ir.lo, ir.hi) }, f, false);
            const dn = try layerTensor(ck, i, "mlp.down_proj.weight", &.{ H, inter });
            l.down = if (x.split != null) try x.colsAs(dn, ir.lo, ir.hi) else try x.stackAs(&.{Rows.all(dn)}, f, false);
            l.input_norm = try x.upload((try layerTensor(ck, i, "input_layernorm.weight", &.{H})).bytes);
            l.post_norm = try x.upload((try layerTensor(ck, i, "post_attention_layernorm.weight", &.{H})).bytes);
            l.q_norm = try x.upload((try layerTensor(ck, i, "self_attn.q_norm.weight", &.{head_dim})).bytes);
            l.k_norm = try x.upload((try layerTensor(ck, i, "self_attn.k_norm.weight", &.{head_dim})).bytes);
            l.k_norm_ctx = try x.upload((try layerTensor(ck, i, "self_attn.k_norm_ctx.weight", &.{head_dim})).bytes);
            @memcpy(dflare[i * H * 2 ..][0 .. H * 2], (try layerTensor(ck, i, "dflare_norm.weight", &.{H})).bytes);
            ck.release();
        }
        @memcpy(dflare[n_layers * H * 2 ..][0 .. H * 2], (try get(ck, "markov_head.dflare_norm.weight", &.{H})).bytes);
        x.dflare = try x.upload(dflare);
        x.fuse = try x.upload((try get(ck, "fuse_weight", &.{ fusions, taps.len })).bytes);
        x.mask = try x.upload((try get(ck, "mask_embed", &.{H})).bytes);
        x.norm = try x.upload((try get(ck, "norm.weight", &.{H})).bytes);
        x.rnn = try x.upload((try get(ck, "markov_head.rnn_proj.weight", &.{ 3 * rank, 2 * H + 2 * rank })).bytes);
        x.rnn_bias = try x.upload((try get(ck, "markov_head.rnn_proj.bias", &.{3 * rank})).bytes);
        x.w1 = try x.upload((try get(ck, "markov_head.markov_w1.weight", &.{ x.vocab, rank })).bytes);
    }

    fn scratch(x: *Drafter) !void {
        const H = hidden;
        const R = absorb_rows;
        const V = x.nv;
        const qw = x.part.heads.len() * head_dim;
        const kvw = x.part.kv.len() * head_dim;
        const ni = x.part.inter.len();
        x.chunks = globalRing(x.context) / chunk + 1;
        x.c = try x.alloc(fusions * R * H * 2);
        x.kv = try x.alloc(R * 2 * kvw * 2);
        const M = max_rows;
        x.x = try x.alloc(M * H * 2);
        x.x_head = try x.alloc(max_batch * depth * H * 2);
        x.resid = try x.alloc(M * H * 2);
        x.next_resid = try x.alloc(M * H * 2);
        x.y = try x.alloc(M * H * 2);
        x.anchor = try x.alloc(max_batch * H * 2);
        x.pend = try x.alloc(max_batch * 4);
        x.walks = try x.alloc(max_batch * 8);
        x.newests = try x.alloc(max_batch * 8);
        x.enc_meta = try x.alloc(max_batch * @sizeOf(EncodeMeta));
        x.walk_sample_meta = try x.alloc(max_batch * @sizeOf(WalkSampleMeta));
        x.qkv = try x.alloc(M * (qw + 2 * kvw) * 2);
        x.q = try x.alloc(M * qw * 2);
        x.att = try x.alloc(M * qw * 2);
        x.gu = try x.alloc(M * 2 * ni * 2);
        x.act = try x.alloc(M * ni * 2);
        if (x.split) |sp| {
            x.gath = try x.alloc(sp.world * M * H * 4);
            x.pairs = try x.alloc(sp.world * pair_bytes);
            x.topk_pairs = try x.alloc(sp.world * topk_pair_bytes);
        }
        x.base = try x.alloc((M - 1) * V * 2);
        x.kappa = try x.alloc(max_batch * depth * 3 * rank * 4);
        x.state = try x.alloc(max_batch * rank * 2);
        x.latent = try x.alloc(max_batch * rank * 2);
        x.logits = try x.alloc(max_batch * V * 4);
        x.raw = try x.alloc(max_batch * 3 * rank * 4);
        const max_parts = @max(pickParts(V), vocabPickParts(V));
        x.picks = try x.alloc(max_batch * max_parts * 8);
        x.sums = try x.alloc(max_batch * max_parts * 4);
        x.topk_parts = try x.alloc(max_batch * max_parts * dspark_topk_max * @sizeOf(DsparkCand));
        if (x.chances_on) {
            x.chance_dev = try x.alloc(max_batch * block * 4);
            x.hold_host = try cuda.HostBuffer.alloc(x.d, 2 * max_batch * block * 4);
        }
        x.po = try x.alloc(x.chunks * block * x.part.heads.len() * head_dim * 4);
        x.pml = try x.alloc(x.chunks * block * x.part.heads.len() * 2 * 4);
    }

    /// phi = U . hidden_out and beta = U . bias over the whole head: one matmul of the head with hidden_out's
    /// columns (and the bias) as its rows, then split and rounded to bf16 (fp32 sums).
    fn foldHead(x: *Drafter, ck: *core.checkpoint.Checkpoint) !void {
        const H = hidden;
        const V = x.nv; // this rank's rows of the head (split), else all
        const ho = try get(ck, "markov_head.hidden_out.weight", &.{ H, rank });
        const hb = try get(ck, "markov_head.hidden_out.bias", &.{H});
        const rows = try x.gpa.alloc(u16, (rank + 1) * H);
        defer x.gpa.free(rows);
        const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, ho.bytes);
        for (0..H) |h| for (0..rank) |r| {
            rows[r * H + h] = src[h * rank + r];
        };
        @memcpy(std.mem.sliceAsBytes(rows[rank * H ..][0..H]), hb.bytes);
        var xin = try DeviceBuffer.fromHost(x.d, std.mem.sliceAsBytes(rows));
        defer xin.free();
        var y = try DeviceBuffer.alloc(x.d, (rank + 1) * V * 4);
        defer y.free();
        try x.matmul(xin.ptr, rank + 1, x.unembed, y.ptr, false);
        x.phi = try x.alloc(V * rank * 2);
        x.beta = try x.alloc(V * 2);
        x.weight_bytes += V * (rank + 1) * 2;
        var a: cuda.Args = .{};
        a.add(y.ptr);
        a.add(@as(i32, @intCast(V)));
        a.add(@as(i32, rank));
        a.add(x.phi);
        a.add(x.beta);
        const n = V * (rank + 1);
        try go(x.k.fold, x.s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
        try x.s.synchronize();
    }

    /// phi as e4m3 rows at amax / 448 each, for the walk (draft logits alone; keeps full draft acceptance on prose).
    fn fp8Phi(x: *Drafter) !void {
        const V = x.nv;
        x.phi8 = try x.alloc(V * rank);
        x.phi_scales = try x.alloc(V * 4);
        x.weight_bytes += V * (rank + 4);
        var a: cuda.Args = .{};
        for ([_]u64{ x.phi, x.phi8, x.phi_scales }) |v| a.add(v);
        a.add(@as(i32, @intCast(V)));
        try go(x.k.phi8, x.s, .{ .x = @intCast((V + 7) / 8) }, 256, &a);
    }

    /// phi as group-128 symmetric INT4 rows (uint8 [V][rank/2] + fp32 scales [V][rank/128]) for the walk (2x less DRAM).
    fn q4Phi(x: *Drafter) !void {
        const V = x.nv;
        const ng = rank / 128;
        x.phi8 = try x.alloc(V * (rank / 2));
        x.phi_scales = try x.alloc(V * ng * 4);
        x.weight_bytes += V * (rank / 2 + ng * 4);
        var a: cuda.Args = .{};
        for ([_]u64{ x.phi, x.phi8, x.phi_scales }) |v| a.add(v);
        a.add(@as(i32, @intCast(V)));
        a.add(@as(i32, rank));
        try go(x.k.q4_quant_bf16, x.s, .{ .x = @intCast((V * ng + 7) / 8) }, 256, &a);
    }

    pub fn deinit(x: *Drafter) void {
        x.enc_graphs.deinit();
        x.walk_graphs.deinit();
        x.lanes.deinit(x.gpa);
        if (x.hold_host) |*hb| hb.free();
        if (x.page_table_dev) |*b| b.free();
        if (x.page_table_host.len > 0) x.gpa.free(x.page_table_host);
        if (x.page_free.len > 0) x.gpa.free(x.page_free);
        for (x.slot_bufs.items) |*b| b.free();
        x.slot_bufs.deinit(x.gpa);
        x.slots.deinit(x.gpa);
        for (x.buffers.items) |*b| b.free();
        x.buffers.deinit(x.gpa);
        x.k.mod.unload();
        x.gpa.destroy(x);
    }

    /// Device bytes besides the streams': weights, the whole head, the folded head and the scratch.
    pub fn fixedBytes(x: *const Drafter) usize {
        var n: usize = 0;
        for (x.buffers.items) |b| n += b.len;
        return n;
    }

    /// `streams` slots' caches, allocated now (the host's count); a smaller count than held keeps them. Split: on
    /// every rank (rank 0 sends the step first).
    pub fn reserve(x: *Drafter, streams: u32) !void {
        if (x.slots.items.len < streams) try x.tell(.reserve, streams, &.{});
        try x.reserveSlots(streams);
    }

    /// The other split rank: a slot rank 0 names that this rank has not made (rank 0 reserves on both first).
    fn haveSlot(x: *const Drafter, slot: u32, op: Op) !void {
        if (slot < x.slots.items.len) return;
        std.log.err("Inkling 2 Small DSpark: rank {d}: {s} names slot {d} with {d} made here", .{ x.rankOf(), @tagName(op), slot, x.slots.items.len });
        return error.BadStep;
    }

    fn rankOf(x: *const Drafter) usize {
        return if (x.split) |sp| sp.rank else 0;
    }

    /// A stream's incremental cache bytes on this rank (when pooled, the 2 GiB global pool is already allocated in init).
    pub fn streamBytes(x: *const Drafter) usize {
        const kvw = x.part.kv.len() * head_dim;
        if (x.pool_pages > 0) {
            return (n_layers - 1) * 2 * local_ring * kvw * 2 + hidden * 2 + 256;
        }
        return laneBytesAt(x.context, x.part.kv.len());
    }

    fn reserveSlots(x: *Drafter, streams: u32) !void {
        const kvw = x.part.kv.len() * head_dim;
        if (x.pool_pages > 0) {
            if (x.global_k_pool == 0) {
                const hk = x.part.kv.len();
                x.global_kv_fp8 = x.k.attn_tc != null and block * (x.part.heads.len() / hk) <= 48;
                if (x.global_kv_fp8) {
                    const code_bytes = x.pool_pages * chunk * kvw;
                    const scale_bytes = x.pool_pages * chunk * hk * 4;
                    x.global_k_pool = try x.slotAlloc(code_bytes);
                    x.global_v_pool = try x.slotAlloc(code_bytes);
                    x.global_ks_pool = try x.slotAlloc(scale_bytes);
                    x.global_vs_pool = try x.slotAlloc(scale_bytes);
                    std.log.info("Inkling 2 Small DSpark: paged global FP8 KV pool: {d} tokens ({d} pages x {d}, {d:.2} GiB)", .{ x.pool_pages * chunk, x.pool_pages, chunk, @as(f64, @floatFromInt(2 * (code_bytes + scale_bytes))) / (1 << 30) });
                } else {
                    const pool_bytes = x.pool_pages * chunk * kvw * 2;
                    x.global_k_pool = try x.slotAlloc(pool_bytes);
                    x.global_v_pool = try x.slotAlloc(pool_bytes);
                    std.log.info("Inkling 2 Small DSpark: paged global BF16 KV pool: {d} tokens ({d} pages x {d}, {d:.2} GiB)", .{ x.pool_pages * chunk, x.pool_pages, chunk, @as(f64, @floatFromInt(2 * pool_bytes)) / (1 << 30) });
                }
                x.page_free = try x.gpa.alloc(bool, x.pool_pages);
                @memset(x.page_free, true);
                x.free_pages = x.pool_pages;
            }
            if (streams > x.pt_slots) {
                const new_host = try x.gpa.alloc(i32, streams * x.max_pages);
                @memset(new_host, -1);
                if (x.page_table_host.len > 0) {
                    @memcpy(new_host[0..x.page_table_host.len], x.page_table_host);
                    x.gpa.free(x.page_table_host);
                }
                x.page_table_host = new_host;
                if (x.page_table_dev) |*b| b.free();
                x.page_table_dev = try DeviceBuffer.alloc(x.d, new_host.len * @sizeOf(i32));
                x.pt_slots = streams;
                x.page_table_dirty = true;
            }
        }
        while (x.slots.items.len < streams) {
            var sl: Slot = .{ .k = undefined, .v = undefined, .rings = undefined, .newest = 0, .walk = 0 };
            for (0..n_layers) |i| {
                if (i == global_layer and x.pool_pages > 0) {
                    sl.rings[i] = globalRing(x.context);
                    sl.k[i] = x.global_k_pool;
                    sl.v[i] = x.global_v_pool;
                } else {
                    sl.rings[i] = if (i == global_layer) globalRing(x.context) else local_ring;
                    const bytes = sl.rings[i] * kvw * 2;
                    sl.k[i] = try x.slotAlloc(bytes);
                    sl.v[i] = try x.slotAlloc(bytes);
                }
            }
            sl.newest = try x.slotAlloc(hidden * 2);
            sl.walk = try x.slotAlloc(block * 4);
            try x.slots.append(x.gpa, sl);
        }
    }

    fn ensurePagesRange(x: *Drafter, slot: usize, from_tok: usize, end_tok: usize) !void {
        if (x.pool_pages == 0 or end_tok <= from_tok) return;
        const p0 = from_tok / chunk;
        const p1 = @min(x.max_pages, std.math.divCeil(usize, end_tok, chunk) catch unreachable);
        const row = x.page_table_host[slot * x.max_pages ..][0..x.max_pages];
        for (p0..p1) |lp| {
            if (row[lp] >= 0) continue;
            var found: ?usize = null;
            for (x.page_free, 0..) |free, pp| {
                if (free) {
                    found = pp;
                    break;
                }
            }
            const pp = found orelse return error.ContextFull;
            x.page_free[pp] = false;
            x.free_pages -= 1;
            row[lp] = @intCast(pp);
            x.page_table_dirty = true;
        }
    }

    fn freeSlotPages(x: *Drafter, slot: usize) void {
        if (x.pool_pages == 0 or slot >= x.pt_slots) return;
        const row = x.page_table_host[slot * x.max_pages ..][0..x.max_pages];
        for (row) |*p| {
            if (p.* >= 0) {
                x.page_free[@intCast(p.*)] = true;
                x.free_pages += 1;
                p.* = -1;
                x.page_table_dirty = true;
            }
        }
    }

    fn syncPageTable(x: *Drafter) !void {
        if (x.pool_pages == 0 or !x.page_table_dirty) return;
        const dev = x.page_table_dev orelse return;
        try cuda.copy_source.enqueue(x.d, dev.ptr, std.mem.sliceAsBytes(x.page_table_host), x.s);
        x.page_table_dirty = false;
    }

    fn slotAlloc(x: *Drafter, bytes: usize) !u64 {
        var b = try DeviceBuffer.alloc(x.d, bytes);
        errdefer b.free();
        try x.slot_bufs.append(x.gpa, b);
        return b.ptr;
    }

    pub fn drafter(x: *Drafter) dr.Drafter {
        if (x.grant) return .{ .kind = "DSpark", .ptr = x, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .chances = chancesFn } };
        return .{ .kind = "DSpark", .ptr = x, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn } };
    }

    fn self(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &taps;
    }

    /// Hold passes of 1..max_batch blocks and their seven-step walks timed on one scratch slot (median of 3 after a
    /// warm-up), so the round loop weighs a drafted round's cost against a plain one (plain_guard) instead of taking
    /// drafts as free. The depth rule prices a draft at one block's ms / depth (a batched pass: the deepest stream's).
    fn timeBlock(x: *Drafter, io: std.Io) !void {
        try x.reserveSlots(1); // split: every rank times in step, each its own slot 0
        const sl = &x.slots.items[0];
        var l: LaneState = .{ .slot = 0 };
        const zero = [1]i32{0};
        try cuda.copy_source.enqueue(x.d, sl.walk, std.mem.sliceAsBytes(&zero), x.s);
        var items: [max_batch]BatchItem = undefined;
        for (&items) |*it| it.* = .{ .l = &l, .sl = sl, .anchor = 0, .n = depth, .pending = 0 };
        // Warm up every batch size (B=1..max_batch) before timing so CUDA graphs and boost clocks are settled.
        // Loop shape is identical and unconditional across both TP ranks (RoCE collectives in encodeBatch/walkBatch).
        const time_filtered = x.phi8 != 0 and x.coupled_sample;
        for (0..max_batch) |b| {
            for (items[0 .. b + 1]) |*it| {
                it.n = depth;
                it.inv_t = 0;
                it.top_k = 0;
                it.top_p = 1.0;
                it.min_log = -std.math.inf(f32);
            }
            try x.encodeBatch(items[0 .. b + 1]);
            try x.walkBatch(items[0 .. b + 1]);
            if (time_filtered) {
                for (items[0 .. b + 1]) |*it| {
                    it.inv_t = 1.0 / 0.7;
                    it.top_k = 20;
                }
                try x.walkBatch(items[0 .. b + 1]);
            }
        }
        try x.s.synchronize();
        for (0..max_batch) |b| {
            for (timed_depths, 0..) |d_val, di| {
                for (items[0 .. b + 1]) |*it| {
                    it.n = d_val;
                    it.inv_t = 0;
                    it.top_k = 0;
                    it.top_p = 1.0;
                    it.min_log = -std.math.inf(f32);
                }
                const g_ms = try x.timed(io, items[0 .. b + 1], .both);
                const idx = b * timed_depths.len + di;
                x.hold_costs[idx] = .{ .streams = @intCast(b + 1), .depth = d_val, .ms = g_ms };
                if (d_val == depth) x.batch_ms[b] = g_ms;
                if (time_filtered) {
                    for (items[0 .. b + 1]) |*it| {
                        it.inv_t = 1.0 / 0.7;
                        it.top_k = 20;
                    }
                    const s_ms = try x.timed(io, items[0 .. b + 1], .both);
                    x.sampled_hold_costs[idx] = .{ .streams = @intCast(b + 1), .depth = d_val, .ms = s_ms };
                } else {
                    x.sampled_hold_costs[idx] = x.hold_costs[idx];
                }
            }
        }
        for (&items) |*it| {
            it.n = depth;
            it.inv_t = 0;
            it.top_k = 0;
        }
        const enc = try x.timed(io, items[0..1], .encode);
        const walk = try x.timed(io, items[0..1], .walk);
        x.freeSlotPages(0);
        x.step_ms = x.batch_ms[0] / depth;
        const b4_d1 = x.hold_costs[3 * timed_depths.len + 0].ms;
        const b4_d7 = x.hold_costs[3 * timed_depths.len + timed_depths.len - 1].ms;
        const b4_s7 = x.sampled_hold_costs[3 * timed_depths.len + timed_depths.len - 1].ms;
        std.log.info("Inkling 2 Small DSpark: a block takes {d:.2} ms ({d:.2} ms a draft for the depth rule; layers and head {d:.2} ms, walk {d:.2} ms); {d} blocks batched 2/4/{d}: {d:.2} / {d:.2} / {d:.2} ms (B=4 d1/d7 greedy {d:.2}/{d:.2} ms, filt d7 {d:.2} ms)", .{ x.batch_ms[0], x.step_ms, enc, walk, max_batch, max_batch, x.batch_ms[1], x.batch_ms[3], x.batch_ms[max_batch - 1], b4_d1, b4_d7, b4_s7 });
    }

    fn timed(x: *Drafter, io: std.Io, items: []const BatchItem, what: enum { both, encode, walk }) !f64 {
        var ms: [4]f64 = undefined;
        if (what == .walk) try x.encodeBatch(items);
        for (&ms) |*m| {
            try x.s.synchronize();
            const t0 = std.Io.Timestamp.now(io, .awake);
            if (what != .walk) try x.encodeBatch(items);
            if (what != .encode) try x.walkBatch(items);
            try x.s.synchronize();
            m.* = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
        }
        std.mem.sort(f64, ms[1..], {}, std.sort.asc(f64));
        return ms[2];
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const x = self(ptr);
        return .{ .depth = depth, .step_ms = x.step_ms, .fixed_block = true, .plain_guard = true, .batched = true, .stream_bytes = x.streamBytes(), .chances = x.grant, .hold_costs = &x.hold_costs, .sampled_hold_costs = &x.sampled_hold_costs, .shared_plain_wait_most = 16, .copy_first = x.eng.burst.copy_drafts };
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        if (x.lanes.contains(s)) return error.DraftStreamOpen;
        const slot = for (x.slots.items, 0..) |sl, i| {
            if (!sl.used) break i;
        } else blk: {
            try x.reserve(@intCast(x.slots.items.len + 1)); // past the host's count: one more, if it fits
            break :blk x.slots.items.len - 1;
        };
        try x.lanes.put(x.gpa, s, .{ .slot = slot });
        x.slots.items[slot].used = true;
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const x = self(ptr);
        if (x.lanes.fetchRemove(s)) |e| {
            x.slots.items[e.value.slot].used = false;
            x.freeSlotPages(e.value.slot);
            x.tell(.release, e.value.slot, &.{}) catch {};
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const x = self(ptr);
        var need_sync = false;
        for (streams) |s| {
            const l = x.lanes.getPtr(s) orelse return error.DraftStreamUnknown;
            if (!l.walk_ready) {
                need_sync = true;
                break;
            }
        }
        if (need_sync) {
            try x.s.synchronize();
            if (x.split) |sp| try sp.group.check(); // a RoCE gather that failed since leaves no valid pick
        }
        for (streams, out) |s, toks| {
            const l = x.lanes.getPtr(s) orelse return error.DraftStreamUnknown;
            if (toks.len > l.held) return error.DraftHeldFewer;
            var steps: [block]i32 = undefined;
            if (l.walk_ready) {
                steps = l.walk_host;
                l.walk_ready = false;
            } else {
                try cuda.memory.download(x.d, x.slots.items[l.slot].walk, std.mem.sliceAsBytes(&steps));
            }
            for (toks, steps[1..][0..toks.len]) |*t, w| {
                if (w < 0 or w >= x.valid) return error.DraftNonfinite;
                t.* = @intCast(w);
            }
        }
    }

    /// TF_INKLING2_DSPARK_GRANT: held draft i's chance of landing, its parents' included (the product of the drafter's
    /// per-step match probabilities for drafts 0..i, downloaded at hold).
    /// Greedy streams use p_draft(argmax); coupled-sampled streams (temperature > 0 with coupled_sample=1) use the
    /// Gumbel-conditioned softmax posterior 1 / sum_{j in S_kept} exp(score_j - score_max), which tracks coupled
    /// acceptance across peaked code/JSON and high-entropy prose without prematurely truncating low-entropy drafts.
    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.DraftStreamUnknown;
        const sampled = if (s.sampling) |sm| sm.temperature > 0 else false;
        if (sampled and !x.coupled_sample) return false;
        if (l.chance_n == 0 or out.len > l.chance_n) return false;
        chainChances(l.chance[0..out.len], !sampled and x.calib, out);
        return true;
    }

    fn shouldFetchChances(chances_on: bool, tr: bool, coupled_sample: bool, items: []const dr.Hold) bool {
        if (!chances_on) return false;
        if (tr) return true;
        for (items) |item| {
            const sampled = if (item.sampling) |sm| sm.temperature > 0 else false;
            if (!sampled or coupled_sample) return true;
        }
        return false;
    }

    fn sanitizeChance(p32: f32) f64 {
        if (std.math.isNan(p32)) return 0.0;
        return std.math.clamp(@as(f64, p32), 0.0, 1.0);
    }

    fn chainChances(step_chances: []const f32, use_calib: bool, out: []f64) void {
        var run: f64 = 1.0;
        for (out, step_chances) |*o, c| {
            run *= if (use_calib) calibrated(c) else sanitizeChance(c);
            o.* = run;
        }
    }

    /// TF_INKLING2_DSPARK_CALIB: a reached draft's landing rate against its p, piecewise linear through the bins of
    /// Phase 13C's stage A (16 calibration prompts, greedy): the drafter is overconfident below p ~ 0.9.
    const calib_table = [_][2]f64{ .{ 0, 0 }, .{ 0.168, 0.080 }, .{ 0.251, 0.133 }, .{ 0.351, 0.226 }, .{ 0.452, 0.259 }, .{ 0.548, 0.429 }, .{ 0.650, 0.462 }, .{ 0.749, 0.544 }, .{ 0.851, 0.623 }, .{ 0.987, 0.894 }, .{ 1, 0.9 } };

    fn calibrated(p32: f32) f64 {
        const p: f64 = std.math.clamp(@as(f64, p32), 0, 1);
        for (calib_table[1..], 1..) |hi, i| {
            const lo = calib_table[i - 1];
            if (p <= hi[0]) return lo[1] + (hi[1] - lo[1]) * (p - lo[0]) / (hi[0] - lo[0]);
        }
        return calib_table[calib_table.len - 1][1];
    }

    /// out [rows][w.n] = in [rows][w.k] . w^T: e4m3 rows on tensor cores for a hold's (bf16 out), cuBLASLt for
    /// absorbed prompt rows, else row dots.
    fn matmul(x: *Drafter, in: u64, rows: usize, w: Linear, out: u64, out_bf16: bool) !void {
        if (w.codes != 0 and rows <= max_rows and out_bf16) {
            if (w.q4) {
                var a: cuda.Args = .{};
                a.add(in);
                a.add(@as(i32, @intCast(w.k)));
                for ([_]u64{ w.codes, w.scale, out }) |v| a.add(v);
                for ([_]usize{ w.n, rows, w.n, w.k }) |v| a.add(@as(i32, @intCast(v)));
                const qi: usize = if (rows <= 16) 0 else if (rows <= 32) 1 else 2;
                return go(x.k.q4_tc[qi], x.s, .{ .x = @intCast((w.n + 15) / 16) }, 256, &a);
            }
            var r0: usize = 0;
            while (r0 < rows) : (r0 += 32) {
                const m = @min(32, rows - r0);
                var a: cuda.Args = .{};
                a.add(in + r0 * w.k * 2);
                a.add(@as(i32, @intCast(w.k)));
                for ([_]u64{ w.codes, w.scale, out + r0 * w.n * 2 }) |v| a.add(v);
                for ([_]usize{ w.n, m, w.n, w.k }) |v| a.add(@as(i32, @intCast(v)));
                try go(x.k.mm8[@intFromBool(m > 16)], x.s, .{ .x = @intCast((w.n + 31) / 32) }, 256, &a);
            }
            return;
        }
        if (w.ptr == 0) return error.DSparkNoBf16Weight;
        if (rows >= 16) if (x.gemm) |g| return g.run(x.s, .{ .ptr = w.ptr, .n = @intCast(w.n), .k = @intCast(w.k) }, in, rows, out, !out_bf16);
        try ops.rowdot(x.ops_k, x.s, in, w.ptr, out, rows, w.n, w.k, out_bf16, false);
    }

    /// Rows [start, start + rows) of `features` (device bf16 [rows][8][H]) into the stream's five context caches.
    /// When `global_only` is true (prompt chunks strictly before the final 1,024-token sliding window), only
    /// global_layer's fusion and KV cache are computed (skipping 4 sliding rings and `newest`).
    fn absorbRows(x: *Drafter, sl: *const Slot, slot_idx: usize, features: u64, start: u64, rows: usize, global_only: bool) !void {
        const H = hidden;
        var a: cuda.Args = .{};
        if (global_only) {
            for ([_]u64{ features, x.fuse + global_layer * 8 * 2, x.dflare + global_layer * H * 2, x.c + global_layer * rows * H * 2, sl.newest }) |v| a.add(v);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, H));
            a.add(@as(i32, 0));
            a.add(x.eps);
            try go(x.k.fuse, x.s, .{ .x = @intCast(rows), .y = 1 }, 256, &a);
        } else {
            for ([_]u64{ features, x.fuse, x.dflare, x.c, sl.newest }) |v| a.add(v);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, H));
            a.add(@as(i32, fusions));
            a.add(x.eps);
            try go(x.k.fuse, x.s, .{ .x = @intCast(rows), .y = fusions }, 256, &a);
        }
        const hk = x.part.kv.len();
        const kvw = hk * head_dim;
        for (x.layers, 0..) |l, i| {
            if (global_only and i != global_layer) continue;
            try x.matmul(x.c + i * rows * H * 2, rows, l.ctx, x.kv, true);
            const paged = i == global_layer and x.pool_pages > 0;
            const fp8_kv = paged and x.global_kv_fp8;
            var b: cuda.Args = .{};
            for ([_]u64{ x.kv, x.kv + kvw * 2 }) |v| b.add(v);
            b.add(@as(i32, @intCast(2 * kvw)));
            for ([_]u64{ l.k_norm_ctx, sl.k[i], sl.v[i] }) |v| b.add(v);
            if (fp8_kv) {
                b.add(x.global_ks_pool);
                b.add(x.global_vs_pool);
            }
            b.add(@as(i32, @intCast(kvw)));
            b.add(@as(i32, @intCast(start)));
            b.add(@as(i32, @intCast(sl.rings[i])));
            b.add(x.eps);
            b.add(x.theta);
            b.add(if (paged) x.page_table_dev.?.ptr else @as(u64, 0));
            b.add(@as(i32, if (paged) @intCast(x.max_pages) else 0));
            b.add(@as(i32, if (paged) @intCast(slot_idx) else 0));
            try go(if (fp8_kv) x.k.ctx_kv_fp8 else x.k.ctx_kv, x.s, .{ .x = @intCast(rows), .y = @intCast(hk) }, head_dim, &b);
        }
    }

    /// Committed rows [start, start + rows) at `features` into the slot's caches, absorb_rows a pass.
    fn absorbAll(x: *Drafter, sl: *const Slot, slot_idx: usize, features: u64, start: u64, rows: usize, global_only: bool) !void {
        if (x.pool_pages > 0) {
            try x.ensurePagesRange(slot_idx, @intCast(start), @intCast(start + rows));
            try x.syncPageTable();
        }
        var done: usize = 0;
        while (done < rows) {
            const n = @min(absorb_rows, rows - done);
            try x.absorbRows(sl, slot_idx, features + done * row_bytes, start + done, n, global_only);
            done += n;
        }
    }

    /// Where a features pointer sits in the engine's tapped rows: (0, row) of the slots' held rows, (1, row) of
    /// `taps_p` (last prompt call or > shared_rows wide burst), or (2, row) of `taps_d` (<= shared_rows wide burst).
    /// The other split rank's engine holds the same rows at the same places (it ran the same forwards with its own
    /// taps), so the step names the place, not the pointer.
    fn source(x: *const Drafter, ptr: u64) ![2]u32 {
        const bufs = [3]?cuda.DeviceBuffer{ x.eng.held, x.eng.taps_p, x.eng.taps_d };
        for (bufs, 0..) |b, i| if (b) |buf| if (ptr >= buf.ptr and ptr < buf.ptr + buf.len) {
            const off = ptr - buf.ptr;
            if (off % row_bytes != 0) return error.DraftFeaturesUnsupported;
            return .{ @intCast(i), @intCast(off / row_bytes) };
        };
        return error.DraftFeaturesUnsupported;
    }

    /// Rank 0 of a split drafter: the step to the other rank before this rank runs it (no-op otherwise).
    fn tell(x: *Drafter, op: Op, a: u64, words: []const u32) !void {
        const sp = x.split orelse return;
        const l = sp.leader orelse return;
        try l.draft(@backingInt(op), a, words);
    }

    /// The other split rank (follow.zig): rank 0's drafter step, its items as rank 0 ran them.
    pub fn step(x: *Drafter, op: Op, a: u64, words: []const u32) !void {
        const r = x.rankOf();
        const stride_w: usize = if (op == .hold) hold_item_words else item_words;
        if (words.len % stride_w != 0) {
            std.log.err("Inkling 2 Small DSpark: rank {d}: {s} with {d} words, not whole items of {d}", .{ r, @tagName(op), words.len, stride_w });
            return error.BadStep;
        }
        const n = words.len / stride_w;
        switch (op) {
            .open => {
                std.log.err("Inkling 2 Small DSpark: rank {d}: a second open", .{r});
                return error.BadStep;
            },
            .reserve => try x.reserveSlots(@intCast(a)),
            .absorb => for (0..n) |i| {
                const w = words[i * item_words ..][0..item_words];
                if (w[1] > 2) {
                    std.log.err("Inkling 2 Small DSpark: rank {d}: absorb item {d} from source {d}", .{ r, i, w[1] });
                    return error.BadStep;
                }
                try x.haveSlot(w[0], op);
                const buf = (switch (w[1]) {
                    0 => x.eng.held,
                    1 => x.eng.taps_p,
                    2 => x.eng.taps_d,
                    else => unreachable,
                }) orelse return error.UnpreparedInkling2Taps;
                const global_only = (w[4] & 0x8000_0000) != 0;
                const rows: usize = w[4] & 0x7fff_ffff;
                if ((@as(usize, w[2]) + rows) * row_bytes > buf.len or @as(usize, w[3]) + rows > x.context) {
                    std.log.err("Inkling 2 Small DSpark: rank {d}: absorb item {d} (slot {d}, source {d}, row {d}, start {d}, rows {d}) past its buffer ({d} rows) or the context ({d})", .{ r, i, w[0], w[1], w[2], w[3], rows, buf.len / row_bytes, x.context });
                    return error.BadStep;
                }
                try x.absorbAll(&x.slots.items[w[0]], w[0], buf.ptr + @as(u64, w[2]) * row_bytes, w[3], rows, global_only);
            },
            .release => {
                try x.haveSlot(@intCast(a), op);
                x.freeSlotPages(@intCast(a));
            },
            .hold => {
                if (n == 0 or n > max_batch) {
                    std.log.err("Inkling 2 Small DSpark: rank {d}: hold of {d} streams (1..{d})", .{ r, n, max_batch });
                    return error.BadStep;
                }
                var ls: [max_batch]LaneState = undefined;
                var batch: [max_batch]BatchItem = undefined;
                for (0..n) |b| try x.haveSlot(words[b * hold_item_words], op);
                for (0..n) |b| {
                    const w = words[b * hold_item_words ..][0..hold_item_words];
                    if (w[2] == 0 or w[2] > depth or w[1] + block > x.context + block) {
                        std.log.err("Inkling 2 Small DSpark: rank {d}: hold item {d} (slot {d}, anchor {d}, drafts {d}) out of range (depth {d}, context {d})", .{ r, b, w[0], w[1], w[2], depth, x.context });
                        return error.BadStep;
                    }
                    ls[b] = .{ .slot = w[0], .from = w[4], .end = w[1] };
                    const sl = &x.slots.items[w[0]];
                    const pending = [1]i32{@intCast(w[3])};
                    try cuda.copy_source.enqueue(x.d, sl.walk, std.mem.sliceAsBytes(&pending), x.s);
                    const seed: u64 = @as(u64, w[5]) | (@as(u64, w[6]) << 32);
                    const inv_t: f32 = @bitCast(w[7]);
                    const top_k: u32 = w[8];
                    const top_p: f32 = @bitCast(w[9]);
                    const min_log: f32 = @bitCast(w[10]);
                    batch[b] = .{ .l = &ls[b], .sl = sl, .anchor = w[1], .n = w[2], .pending = w[3], .seed = seed, .inv_t = inv_t, .top_k = top_k, .top_p = top_p, .min_log = min_log };
                }
                try x.encodeBatch(batch[0..n]);
                try x.walkBatch(batch[0..n]);
            },
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const x = self(ptr);
        var words: [follow_steps.put_ids]u32 = undefined; // split: the items the other rank absorbs alike
        var nw: usize = 0;
        for (items) |item| {
            const l = x.lanes.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
            if (item.rows != null) return error.TreesNotBuilt;
            if (f.rows == 0) continue;
            if (item.start + f.rows > x.context) return error.DraftContextGap;
            if (item.start > l.end or l.end == 0) l.from = item.start; // a gap (a resumed prompt): attend from here
            const sl = &x.slots.items[l.slot];
            const plen = item.stream.prompt().len;
            const global_only = item.prompt and plen > 1025 and item.start + f.rows <= plen - 1 - 1024;
            if (x.split != null) {
                if (nw + item_words > words.len) {
                    try x.tell(.absorb, 0, words[0..nw]);
                    nw = 0;
                }
                const src = try x.source(f.buffer + f.offset);
                const rows_word: u32 = @as(u32, @intCast(f.rows)) | (if (global_only) @as(u32, 0x8000_0000) else 0);
                words[nw..][0..item_words].* = .{ @intCast(l.slot), src[0], src[1], @intCast(item.start), rows_word };
                nw += item_words;
            }
            try x.absorbAll(sl, l.slot, f.buffer + f.offset, item.start, f.rows, global_only);
            if (x.debug) try x.logFeatures(f.buffer + f.offset + (f.rows - 1) * row_bytes, item.start + f.rows - 1, item.follow);
            if (x.chances_on and @import("lanes.zig").trace()) std.log.info("dspark absorb slot={d} rows={d}", .{ l.slot, f.rows });
            l.end = item.start + f.rows; // rows past a rewound end are rewritten in place
            l.held = 0;
            l.walk_ready = false;
            l.chance_n = 0;
        }
        if (nw > 0) try x.tell(.absorb, 0, words[0..nw]);
    }

    /// Split: this rank's fp32 partial of `w` (its K columns) into its slot of the gather, every rank's slot
    /// gathered, then tf_ink2s_resnorm over their rank-order sum: resid, the norm `wn`, new_resid and out as resnorm.
    fn reduced(x: *Drafter, in: u64, rows: usize, w: Linear, resid: u64, wn: u64, new_resid: u64, out: u64) !void {
        const sp = x.split.?;
        if (w.codes == 0 or rows > max_rows or w.n != hidden) return error.DSparkSplitShape;
        if (x.ops_k.roce_ar_bf16 and sp.group.canRoceAllReduce(rows * hidden * 2)) {
            const bytes_bf16 = rows * hidden * 2;
            try x.matmul(in, rows, w, x.y, true);
            if (bytes_bf16 <= 1536 * 1024) {
                try sp.group.allReduceBf16OneRound(x.s, x.y, x.y, bytes_bf16);
            } else {
                try sp.group.allReduceBf16(x.s, x.y, x.y, bytes_bf16);
            }
            return x.resnorm(x.y, resid, wn, new_resid, out, false, rows);
        }
        const bytes = rows * hidden * 4;
        const mine = x.gath + sp.rank * bytes;
        if (w.q4) {
            var a: cuda.Args = .{};
            a.add(in);
            a.add(@as(i32, @intCast(w.k)));
            for ([_]u64{ w.codes, w.scale, mine }) |v| a.add(v);
            for ([_]usize{ w.n, rows, w.n, w.k }) |v| a.add(@as(i32, @intCast(v)));
            const qi: usize = if (rows <= 16) 0 else if (rows <= 32) 1 else 2;
            try go(x.k.q4_tc_f32[qi], x.s, .{ .x = @intCast((w.n + 15) / 16) }, 256, &a);
        } else {
            var r0: usize = 0;
            while (r0 < rows) : (r0 += 32) {
                const m = @min(32, rows - r0);
                var a: cuda.Args = .{};
                a.add(in + r0 * w.k * 2);
                a.add(@as(i32, @intCast(w.k)));
                for ([_]u64{ w.codes, w.scale, mine + r0 * w.n * 4 }) |v| a.add(v);
                for ([_]usize{ w.n, m, w.n, w.k }) |v| a.add(@as(i32, @intCast(v)));
                try go(x.k.mm8f[@intFromBool(m > 16)], x.s, .{ .x = @intCast((w.n + 31) / 32) }, 256, &a);
            }
        }
        try sp.group.allGather(x.s, mine, x.gath, bytes);
        var b: cuda.Args = .{};
        b.add(x.gath);
        b.add(@as(i64, @intCast(rows * hidden)));
        b.add(@as(i32, @intCast(sp.world)));
        for ([_]u64{ resid, wn, new_resid, out }) |v| b.add(v);
        b.add(@as(i32, hidden));
        b.add(x.eps);
        // TF_INKLING2_RESNORM_PARTS_C: two ranks at hidden 4608 take the register-kept kernel (same bits)
        const rp = if (x.k.resnorm_parts_c) |f| (if (sp.world == 2 and hidden == 4608) f else x.k.resnorm_parts) else x.k.resnorm_parts;
        try go(rp, x.s, .{ .x = @intCast(rows) }, 256, &b);
    }

    /// Split: out bf16 [rows][nv] = in [rows][H] . this rank's resident head rows (the target's 8-bit or bf16
    /// rows; no copy), up to 16 rows a launch.
    fn headRows(x: *Drafter, in: u64, rows: usize, out: u64) !void {
        if (x.head_q4) |hq| if (rows <= max_rows) {
            return x.matmul(in, rows, hq, out, true);
        };
        const h = x.head orelse return error.DSparkSplitHead;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += ops.fp8_rows_max) {
            const m = @min(ops.fp8_rows_max, rows - r0);
            const xin = in + r0 * hidden * 2;
            const o = out + r0 * x.nv * 2;
            switch (h) {
                .q8 => |q| try ops.q8dot(x.ops_k, x.s, xin, q, o, m, true, false),
                .bf16 => |b| try ops.rowdot(x.ops_k, x.s, xin, b.ptr, o, m, b.n, b.k, true, false),
                .exl3 => return error.DSparkSplitHead,
            }
        }
    }

    fn resnorm(x: *Drafter, in: u64, resid: u64, w: u64, new_resid: u64, out: u64, init_: bool, rows: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ in, resid, w, new_resid, out }) |v| a.add(v);
        a.add(@as(i32, hidden));
        a.add(@as(i32, @intFromBool(init_)));
        a.add(x.eps);
        try go(x.k.resnorm, x.s, .{ .x = @intCast(rows) }, 256, &a);
    }

    /// The held streams' proposal blocks (block rows each, stacked) through the five layers as one batch, the head's
    /// base rows and each stream's Markov contexts. Each stream's own rows meet its own caches in block_qkv and the
    /// attention; every projection reads its weight once for all of them.
    fn encodeBatch(x: *Drafter, items: []const BatchItem) !void {
        const H = hidden;
        const B = items.len;
        const T = B * block;
        var max_n: usize = 0;
        for (items) |it| max_n = @max(max_n, it.n);
        const n_bucket = headBucket(max_n);
        var pend: [max_batch]i32 = undefined;
        var walks: [max_batch]u64 = undefined;
        var newests: [max_batch]u64 = undefined;
        for (items, 0..) |it, b| {
            pend[b] = @intCast(it.pending);
            walks[b] = it.sl.walk;
            newests[b] = it.sl.newest;
        }
        try cuda.copy_source.enqueue(x.d, x.pend, std.mem.sliceAsBytes(pend[0..B]), x.s);
        try cuda.copy_source.enqueue(x.d, x.walks, std.mem.sliceAsBytes(walks[0..B]), x.s);
        try cuda.copy_source.enqueue(x.d, x.newests, std.mem.sliceAsBytes(newests[0..B]), x.s);
        const hq = x.part.heads.len();
        const hk = x.part.kv.len();
        const qw = hq * head_dim;
        const ni = x.part.inter.len();
        const ld = qw + 2 * hk * head_dim;
        if (x.pool_pages > 0) {
            for (items) |it| try x.ensurePagesRange(it.l.slot, @intCast(it.l.from), @intCast(it.anchor + block));
            try x.syncPageTable();
        }
        if (x.enc_graph_on and x.k.attn_tc != null and block * (hq / hk) <= 48 and depth == 7 and H == 4608 and B <= max_batch) {
            var metas: [max_batch]EncodeMeta = undefined;
            var max_lnc: usize = 1;
            var max_gnc: usize = 1;
            for (items, 0..) |it, b| {
                const anchor: usize = @intCast(it.anchor);
                const hi: usize = anchor + block - 1;
                const lo_g: usize = @intCast(it.l.from);
                const lo_l: usize = if (anchor > window) @max(lo_g, anchor - window) else lo_g;
                const c0_l = lo_l / chunk;
                const nc_l = hi / chunk - c0_l + 1;
                const c0_g = lo_g / chunk;
                const nc_g = hi / chunk - c0_g + 1;
                max_lnc = @max(max_lnc, nc_l);
                max_gnc = @max(max_gnc, nc_g);
                var rings_i32: [n_layers]i32 = undefined;
                for (0..n_layers) |li| rings_i32[li] = @intCast(it.sl.rings[li]);
                metas[b] = .{
                    .k = it.sl.k,
                    .v = it.sl.v,
                    .rings = rings_i32,
                    .anchor = @intCast(anchor),
                    .slot = if (x.pool_pages > 0) @intCast(it.l.slot) else 0,
                    .lo_local = @intCast(lo_l),
                    .lo_global = @intCast(lo_g),
                    .hi = @intCast(hi),
                    .c0_local = @intCast(c0_l),
                    .nc_local = @intCast(nc_l),
                    .c0_global = @intCast(c0_g),
                    .nc_global = @intCast(nc_g),
                };
            }
            try cuda.copy_source.enqueue(x.d, x.enc_meta, std.mem.sliceAsBytes(metas[0..B]), x.s);
            const gnc = std.math.ceilPowerOfTwo(usize, @max(1, max_gnc)) catch max_gnc;
            const Body = struct {
                x: *Drafter,
                B: usize,
                lnc: usize,
                gnc: usize,
                n_bucket: usize,
                fn run(ptr: *anyopaque, _: cuda.Stream) anyerror!void {
                    const self_p: *@This() = @ptrCast(@alignCast(ptr));
                    try self_p.x.encodeBatchGraphLaunch(self_p.B, self_p.lnc, self_p.gnc, self_p.n_bucket);
                }
            };
            var body: Body = .{ .x = x, .B = B, .lnc = max_lnc, .gnc = gnc, .n_bucket = n_bucket };
            const key: EncKey = .{ .B = @intCast(B), .lnc = @intCast(max_lnc), .gnc = @intCast(gnc), .n_bucket = @intCast(n_bucket) };
            const pt_ptr: u64 = if (x.pool_pages > 0) x.page_table_dev.?.ptr else 0;
            const print = cuda.graph_cache.fingerprintOf(&.{ x.x, x.x_head, x.qkv, x.q, x.po, x.pml, x.base, x.kappa, x.enc_meta, pt_ptr });
            _ = try x.enc_graphs.run(key, x.s, print, .{ .ctx = &body, .run = Body.run });
            return;
        }
        try ops.embed(x.ops_k, x.s, x.pend, B, x.target.embed, x.target.embed_norm, x.anchor, H, x.eps);
        var a: cuda.Args = .{};
        for ([_]u64{ x.anchor, x.mask, x.x }) |v| a.add(v);
        a.add(@as(i32, H));
        try go(x.k.init_rows, x.s, .{ .x = @intCast(T) }, 256, &a);
        try x.resnorm(x.x, x.resid, x.layers[0].input_norm, x.resid, x.x, true, T);
        for (x.layers, 0..) |ly, i| {
            try x.matmul(x.x, T, ly.qkv, x.qkv, true);
            const paged = i == global_layer and x.pool_pages > 0;
            const fp8_kv = paged and x.global_kv_fp8;
            for (items, 0..) |it, b| {
                const anchor = it.anchor;
                const hi: usize = @intCast(anchor + block - 1);
                const pt_ptr: u64 = if (paged) x.page_table_dev.?.ptr else 0;
                const mp: i32 = if (paged) @intCast(x.max_pages) else 0;
                const sl_id: i32 = if (paged) @intCast(it.l.slot) else 0;
                var bq: cuda.Args = .{};
                bq.add(x.qkv + b * block * ld * 2);
                bq.add(@as(i32, @intCast(ld)));
                for ([_]u64{ ly.q_norm, ly.k_norm, x.q + b * block * qw * 2, it.sl.k[i], it.sl.v[i] }) |v| bq.add(v);
                if (fp8_kv) {
                    bq.add(x.global_ks_pool);
                    bq.add(x.global_vs_pool);
                }
                bq.add(@as(i32, @intCast(hq)));
                bq.add(@as(i32, @intCast(hk)));
                bq.add(@as(i32, @intCast(anchor)));
                bq.add(@as(i32, @intCast(it.sl.rings[i])));
                bq.add(x.eps);
                bq.add(x.theta);
                bq.add(pt_ptr);
                bq.add(mp);
                bq.add(sl_id);
                try go(if (fp8_kv) x.k.block_qkv_fp8 else x.k.block_qkv, x.s, .{ .x = block, .y = @intCast(hq + hk) }, head_dim, &bq);
                // keys: the committed context (a sliding layer's last window of it) and the block itself
                const local = i != global_layer;
                var lo: usize = @intCast(it.l.from);
                if (local and anchor > window) lo = @max(lo, @as(usize, @intCast(anchor)) - window);
                const c0 = lo / chunk;
                const nc = hi / chunk - c0 + 1;
                const aa: AttnArgs = .{ .q = x.q + b * block * qw * 2, .kc = it.sl.k[i], .vc = it.sl.v[i], .po = x.po, .pml = x.pml, .T = block, .hq = @intCast(hq), .hk = @intCast(hk), .ring = @intCast(it.sl.rings[i]), .lo = @intCast(lo), .hi = @intCast(hi), .c0 = @intCast(c0), .scale = 1.0 / @sqrt(@as(f32, head_dim)), .pt = pt_ptr, .max_pages = mp, .slot = sl_id, .ksc = if (fp8_kv) x.global_ks_pool else 0, .vsc = if (fp8_kv) x.global_vs_pool else 0 };
                var c: cuda.Args = .{};
                c.add(aa);
                // TF_INKLING2_DSPARK_ATTN_TC: Tensor Core hold attention for <= 48 query rows a key head (6x-13x faster)
                if (fp8_kv) {
                    try go(x.k.attn_tc_fp8, x.s, .{ .x = @intCast(nc), .y = @intCast(hk) }, 96, &c);
                } else if (x.k.attn_tc) |ftc| if (block * (hq / hk) <= 48) {
                    try go(ftc, x.s, .{ .x = @intCast(nc), .y = @intCast(hk) }, 96, &c);
                } else {
                    const af = if (x.k.attn_f) |f| (if (block * (hq / hk) == 48) f else x.k.attn) else x.k.attn;
                    try go(af, x.s, .{ .x = @intCast(nc), .y = @intCast(hk) }, 256, &c);
                } else {
                    const af = if (x.k.attn_f) |f| (if (block * (hq / hk) == 48) f else x.k.attn) else x.k.attn;
                    try go(af, x.s, .{ .x = @intCast(nc), .y = @intCast(hk) }, 256, &c);
                }
                var m: cuda.Args = .{};
                for ([_]u64{ x.po, x.pml }) |v| m.add(v);
                m.add(@as(i32, @intCast(nc)));
                m.add(@as(i32, @intCast(block * hq)));
                m.add(x.att + b * block * qw * 2);
                try go(x.k.merge, x.s, .{ .x = @intCast(block * hq) }, head_dim, &m);
            }
            const next = if (i + 1 < x.layers.len) x.layers[i + 1].input_norm else x.norm;
            if (x.split != null) {
                try x.reduced(x.att, T, ly.o, x.resid, ly.post_norm, x.next_resid, x.x);
            } else {
                try x.matmul(x.att, T, ly.o, x.y, true);
                try x.resnorm(x.y, x.resid, ly.post_norm, x.next_resid, x.x, false, T);
            }
            try x.matmul(x.x, T, ly.gu, x.gu, true);
            var g: cuda.Args = .{};
            for ([_]u64{ x.gu, x.gu + ni * 2 }) |v| g.add(v);
            g.add(@as(i32, @intCast(2 * ni)));
            g.add(x.act);
            g.add(@as(i32, @intCast(ni)));
            try go(x.k.swiglu, x.s, .{ .x = @intCast((ni + 255) / 256), .y = @intCast(T) }, 256, &g);
            if (x.split != null) {
                try x.reduced(x.act, T, ly.down, x.next_resid, next, x.resid, x.x);
            } else {
                try x.matmul(x.act, T, ly.down, x.y, true);
                try x.resnorm(x.y, x.next_resid, next, x.resid, x.x, false, T);
            }
        }
        // Pack active draft rows 1..n_bucket of each stream into separate x_head (leaving x.x intact for kappa_batch)
        // and run headRows on only B * n_bucket rows (stream b's step j lands at packed row b * n_bucket + j).
        if (n_bucket > 0) {
            const head_rows = B * n_bucket;
            var gh: cuda.Args = .{};
            gh.add(x.x);
            gh.add(x.x_head);
            gh.add(@as(i32, @intCast(B)));
            gh.add(@as(i32, block));
            gh.add(@as(i32, @intCast(n_bucket)));
            gh.add(@as(i32, H));
            try go(x.k.gather_head_rows, x.s, .{ .x = @intCast(head_rows) }, 256, &gh);
            if (x.split != null) try x.headRows(x.x_head, head_rows, x.base) else try x.matmul(x.x_head, head_rows, x.unembed, x.base, true);
        }
        if (depth == 7 and H == 4608 and B <= max_batch) {
            var b0: usize = 0;
            while (b0 < B) : (b0 += vocab_batch_max) {
                const nb = @min(vocab_batch_max, B - b0);
                var k: cuda.Args = .{};
                k.add(x.x + (b0 * block + 1) * H * 2);
                k.add(@as(i64, block * H));
                for ([_]u64{ x.newests + b0 * 8, x.rnn, x.rnn_bias, x.kappa + b0 * depth * 3 * rank * 4 }) |v| k.add(v);
                k.add(@as(i64, depth * 3 * rank));
                k.add(@as(i32, @intCast(nb)));
                k.add(@as(i32, rank));
                try go(x.k.kappa_batch, x.s, .{ .x = 3 * rank / 8 }, 256, &k);
            }
        } else {
            for (items, 0..) |it, b| {
                var k: cuda.Args = .{};
                for ([_]u64{ x.x + (b * block + 1) * H * 2, it.sl.newest, x.rnn, x.rnn_bias, x.kappa + b * depth * 3 * rank * 4 }) |v| k.add(v);
                k.add(@as(i32, depth));
                k.add(@as(i32, H));
                k.add(@as(i32, rank));
                // TF_INKLING2_KAPPA_FIXED: 7 rows at H 4608 take the fixed-count kernel (same bits)
                const kf = if (x.k.kappa_f) |f| (if (depth == 7 and H == 4608) f else x.k.kappa) else x.k.kappa;
                try go(kf, x.s, .{ .x = 3 * rank / 8 }, 256, &k);
            }
        }
    }

    /// Graph-capturable encodeBatch body: all per-stream pointers and bounds come from x.enc_meta[0..B].
    fn encodeBatchGraphLaunch(x: *Drafter, B: usize, lnc: usize, gnc: usize, n_bucket: usize) !void {
        const H = hidden;
        const T = B * block;
        const hq = x.part.heads.len();
        const hk = x.part.kv.len();
        const qw = hq * head_dim;
        const ni = x.part.inter.len();
        const ld = qw + 2 * hk * head_dim;
        const pt_ptr: u64 = if (x.pool_pages > 0) x.page_table_dev.?.ptr else 0;
        const mp: i32 = if (x.pool_pages > 0) @intCast(x.max_pages) else 0;

        try ops.embed(x.ops_k, x.s, x.pend, B, x.target.embed, x.target.embed_norm, x.anchor, H, x.eps);
        var a: cuda.Args = .{};
        for ([_]u64{ x.anchor, x.mask, x.x }) |v| a.add(v);
        a.add(@as(i32, H));
        try go(x.k.init_rows, x.s, .{ .x = @intCast(T) }, 256, &a);
        try x.resnorm(x.x, x.resid, x.layers[0].input_norm, x.resid, x.x, true, T);

        for (x.layers, 0..) |ly, i| {
            try x.matmul(x.x, T, ly.qkv, x.qkv, true);
            const is_global: i32 = @intFromBool(i == global_layer);
            const paged = i == global_layer and x.pool_pages > 0;
            const fp8_kv = paged and x.global_kv_fp8;
            const nc_bucket: usize = if (i == global_layer) gnc else lnc;
            {
                var bq: cuda.Args = .{};
                bq.add(x.qkv);
                bq.add(@as(i32, @intCast(ld)));
                for ([_]u64{ ly.q_norm, ly.k_norm, x.q }) |v| bq.add(v);
                if (fp8_kv) {
                    bq.add(x.global_ks_pool);
                    bq.add(x.global_vs_pool);
                }
                bq.add(@as(i32, @intCast(hq)));
                bq.add(@as(i32, @intCast(hk)));
                bq.add(@as(i32, block));
                bq.add(x.eps);
                bq.add(x.theta);
                bq.add(if (paged) pt_ptr else @as(u64, 0));
                bq.add(if (paged) mp else @as(i32, 0));
                bq.add(x.enc_meta);
                bq.add(@as(i32, @intCast(i)));
                try go(if (fp8_kv) x.k.block_qkv_fp8_meta else x.k.block_qkv_meta, x.s, .{ .x = block, .y = @intCast(hq + hk), .z = @intCast(B) }, head_dim, &bq);
            }
            const batch_attn = B > 1 and B * nc_bucket <= x.chunks;
            if (batch_attn) {
                const aa: AttnArgs = .{
                    .q = x.q,
                    .kc = 0,
                    .vc = 0,
                    .po = x.po,
                    .pml = x.pml,
                    .T = block,
                    .hq = @intCast(hq),
                    .hk = @intCast(hk),
                    .ring = 0,
                    .lo = 0,
                    .hi = 0,
                    .c0 = 0,
                    .scale = 1.0 / @sqrt(@as(f32, head_dim)),
                    .pt = if (paged) pt_ptr else 0,
                    .max_pages = if (paged) mp else 0,
                    .slot = 0,
                    .ksc = if (fp8_kv) x.global_ks_pool else 0,
                    .vsc = if (fp8_kv) x.global_vs_pool else 0,
                };
                var c: cuda.Args = .{};
                c.add(aa);
                c.add(x.enc_meta);
                c.add(@as(i32, 0));
                c.add(@as(i32, @intCast(i)));
                if (fp8_kv) {
                    c.add(@as(i32, @intCast(nc_bucket)));
                    try go(x.k.attn_tc_fp8_meta, x.s, .{ .x = @intCast(nc_bucket), .y = @intCast(hk), .z = @intCast(B) }, 96, &c);
                } else {
                    c.add(is_global);
                    c.add(@as(i32, @intCast(nc_bucket)));
                    try go(x.k.attn_tc_meta, x.s, .{ .x = @intCast(nc_bucket), .y = @intCast(hk), .z = @intCast(B) }, 96, &c);
                }
                var m: cuda.Args = .{};
                for ([_]u64{ x.po, x.pml }) |v| m.add(v);
                m.add(@as(i32, @intCast(block * hq)));
                m.add(x.att);
                m.add(x.enc_meta);
                m.add(@as(i32, 0));
                m.add(is_global);
                m.add(@as(i32, @intCast(nc_bucket)));
                try go(x.k.merge_meta, x.s, .{ .x = @intCast(block * hq), .y = @intCast(B) }, head_dim, &m);
            } else {
                for (0..B) |b| {
                    const aa: AttnArgs = .{
                        .q = x.q + b * block * qw * 2,
                        .kc = 0,
                        .vc = 0,
                        .po = x.po,
                        .pml = x.pml,
                        .T = block,
                        .hq = @intCast(hq),
                        .hk = @intCast(hk),
                        .ring = 0,
                        .lo = 0,
                        .hi = 0,
                        .c0 = 0,
                        .scale = 1.0 / @sqrt(@as(f32, head_dim)),
                        .pt = if (paged) pt_ptr else 0,
                        .max_pages = if (paged) mp else 0,
                        .slot = 0,
                        .ksc = if (fp8_kv) x.global_ks_pool else 0,
                        .vsc = if (fp8_kv) x.global_vs_pool else 0,
                    };
                    var c: cuda.Args = .{};
                    c.add(aa);
                    c.add(x.enc_meta);
                    c.add(@as(i32, @intCast(b)));
                    c.add(@as(i32, @intCast(i)));
                    if (fp8_kv) {
                        c.add(@as(i32, 0));
                        try go(x.k.attn_tc_fp8_meta, x.s, .{ .x = @intCast(nc_bucket), .y = @intCast(hk) }, 96, &c);
                    } else {
                        c.add(is_global);
                        c.add(@as(i32, 0));
                        try go(x.k.attn_tc_meta, x.s, .{ .x = @intCast(nc_bucket), .y = @intCast(hk) }, 96, &c);
                    }
                    var m: cuda.Args = .{};
                    for ([_]u64{ x.po, x.pml }) |v| m.add(v);
                    m.add(@as(i32, @intCast(block * hq)));
                    m.add(x.att + b * block * qw * 2);
                    m.add(x.enc_meta);
                    m.add(@as(i32, @intCast(b)));
                    m.add(is_global);
                    m.add(@as(i32, 0));
                    try go(x.k.merge_meta, x.s, .{ .x = @intCast(block * hq) }, head_dim, &m);
                }
            }
            const next = if (i + 1 < x.layers.len) x.layers[i + 1].input_norm else x.norm;
            if (x.split != null) {
                try x.reduced(x.att, T, ly.o, x.resid, ly.post_norm, x.next_resid, x.x);
            } else {
                try x.matmul(x.att, T, ly.o, x.y, true);
                try x.resnorm(x.y, x.resid, ly.post_norm, x.next_resid, x.x, false, T);
            }
            try x.matmul(x.x, T, ly.gu, x.gu, true);
            var g: cuda.Args = .{};
            for ([_]u64{ x.gu, x.gu + ni * 2 }) |v| g.add(v);
            g.add(@as(i32, @intCast(2 * ni)));
            g.add(x.act);
            g.add(@as(i32, @intCast(ni)));
            try go(x.k.swiglu, x.s, .{ .x = @intCast((ni + 255) / 256), .y = @intCast(T) }, 256, &g);
            if (x.split != null) {
                try x.reduced(x.act, T, ly.down, x.next_resid, next, x.resid, x.x);
            } else {
                try x.matmul(x.act, T, ly.down, x.y, true);
                try x.resnorm(x.y, x.next_resid, next, x.resid, x.x, false, T);
            }
        }
        if (n_bucket > 0) {
            const head_rows = B * n_bucket;
            var gh: cuda.Args = .{};
            gh.add(x.x);
            gh.add(x.x_head);
            gh.add(@as(i32, @intCast(B)));
            gh.add(@as(i32, block));
            gh.add(@as(i32, @intCast(n_bucket)));
            gh.add(@as(i32, H));
            try go(x.k.gather_head_rows, x.s, .{ .x = @intCast(head_rows) }, 256, &gh);
            if (x.split != null) try x.headRows(x.x_head, head_rows, x.base) else try x.matmul(x.x_head, head_rows, x.unembed, x.base, true);
        }
        var b0: usize = 0;
        while (b0 < B) : (b0 += vocab_batch_max) {
            const nb = @min(vocab_batch_max, B - b0);
            var k: cuda.Args = .{};
            k.add(x.x + (b0 * block + 1) * H * 2);
            k.add(@as(i64, block * H));
            for ([_]u64{ x.newests + b0 * 8, x.rnn, x.rnn_bias, x.kappa + b0 * depth * 3 * rank * 4 }) |v| k.add(v);
            k.add(@as(i64, depth * 3 * rank));
            k.add(@as(i32, @intCast(nb)));
            k.add(@as(i32, rank));
            try go(x.k.kappa_batch, x.s, .{ .x = 3 * rank / 8 }, 256, &k);
        }
    }

    /// Drafts for every held stream, its deepest's steps: each step's states and latents, the folded logits
    /// (the FP8/INT4 phi read once for all streams), each stream's pick into its walk[j + 1] (past a stream's own depth: unread).
    fn walkBatch(x: *Drafter, items: []const BatchItem) !void {
        const B = items.len;
        var n: usize = 0;
        for (items) |it| n = @max(n, it.n);
        if (n == 0) return;
        var any_filtered = false;
        if (x.phi8 != 0) {
            var sm: [max_batch]WalkSampleMeta = @splat(.{});
            for (items, 0..) |it, bi| {
                const eff_inv_t = if (x.coupled_sample) it.inv_t else 0;
                const filt = eff_inv_t > 0 and !sampler.isUnfilteredParams(it.top_k, it.top_p, it.min_log);
                if (filt) any_filtered = true;
                sm[bi] = .{
                    .seed = if (eff_inv_t > 0) it.seed else 0,
                    .inv_t = eff_inv_t,
                    .base_pos = @intCast(it.anchor + 1),
                    .top_k = if (eff_inv_t > 0) it.top_k else 0,
                    .top_p = if (eff_inv_t > 0) it.top_p else 1.0,
                    .min_log = if (eff_inv_t > 0) it.min_log else -std.math.inf(f32),
                    .pad = 0,
                };
            }
            try cuda.copy_source.enqueue(x.d, x.walk_sample_meta, std.mem.sliceAsBytes(sm[0..B]), x.s);
        }
        if (x.walk_graph_on) {
            const Body = struct {
                x: *Drafter,
                B: usize,
                n: usize,
                filtered: bool,
                fn run(ptr: *anyopaque, _: cuda.Stream) anyerror!void {
                    const self_p: *@This() = @ptrCast(@alignCast(ptr));
                    try self_p.x.walkBatchLaunch(self_p.B, self_p.n, self_p.filtered);
                }
            };
            var body: Body = .{ .x = x, .B = B, .n = n, .filtered = any_filtered };
            const key: WalkKey = .{ .B = @intCast(B), .n = @intCast(n), .filtered = any_filtered };
            const print = cuda.graph_cache.fingerprintOf(&.{ x.kappa, x.walks, x.base, x.phi8, x.picks, x.pairs, x.topk_parts, x.topk_pairs });
            _ = try x.walk_graphs.run(key, x.s, print, .{ .ctx = &body, .run = Body.run });
            return;
        }
        try x.walkBatchLaunch(B, n, any_filtered);
    }

    fn walkBatchLaunch(x: *Drafter, B: usize, n: usize, filtered: bool) !void {
        const V = x.nv; // split: this rank's rows; the picks cross below
        const base_rows = headBucket(n);
        const fused_vp = x.phi8 != 0;
        const parts = if (fused_vp) vocabPickParts(V) else pickParts(V);
        for (0..n) |j| {
            var a: cuda.Args = .{};
            a.add(x.kappa);
            a.add(@as(i64, depth * 3 * rank));
            for ([_]u64{ x.rnn, x.w1, x.walks }) |v| a.add(v);
            a.add(@as(i32, @intCast(j)));
            for ([_]u64{ x.state, x.raw }) |v| a.add(v);
            a.add(@as(i32, rank));
            a.add(@as(i32, hidden));
            try go(x.k.rnn_raw, x.s, .{ .x = 3 * rank / 8, .y = @intCast(B) }, 256, &a);
            var g: cuda.Args = .{};
            g.add(x.raw);
            g.add(@as(i32, @intCast(j)));
            for ([_]u64{ x.state, x.latent }) |v| g.add(v);
            g.add(@as(i32, rank));
            try go(x.k.rnn_gate, x.s, .{ .x = @intCast(B) }, rank, &g);
            if (fused_vp and filtered) {
                var s0: usize = 0;
                while (s0 < B) : (s0 += vocab_batch_max) {
                    const nb = @min(vocab_batch_max, B - s0);
                    var b: cuda.Args = .{};
                    b.add(x.base + (s0 * base_rows + j) * V * 2);
                    b.add(@as(i64, @intCast(base_rows * V)));
                    for ([_]u64{ x.latent + s0 * rank * 2, x.phi8, x.phi_scales, x.beta }) |v| b.add(v);
                    b.add(x.cap);
                    b.add(@as(i32, @intCast(x.nvalid)));
                    b.add(@as(i32, @intCast(V)));
                    b.add(@as(i32, @intCast(nb)));
                    b.add(x.picks + s0 * parts * 8);
                    b.add(x.sums + s0 * parts * 4);
                    b.add(x.walk_sample_meta + s0 * @sizeOf(WalkSampleMeta));
                    b.add(@as(i32, @intCast(j)));
                    b.add(@as(i32, @intCast(x.vlo)));
                    b.add(x.topk_parts + s0 * parts * dspark_topk_max * @sizeOf(DsparkCand));
                    try go(if (x.phi_q4) x.k.vocab4_topk else x.k.vocab8_topk, x.s, .{ .x = @intCast(parts) }, 256, &b);
                }
                if (x.split) |sp| {
                    const shard_bytes = B * @sizeOf(DsparkShardTopK);
                    const mine = x.topk_pairs + sp.rank * shard_bytes;
                    var tl: cuda.Args = .{};
                    tl.add(x.picks);
                    tl.add(x.sums);
                    tl.add(x.topk_parts);
                    tl.add(@as(i32, @intCast(parts)));
                    tl.add(@as(i32, @intCast(x.vlo)));
                    tl.add(x.walk_sample_meta);
                    tl.add(@as(i32, @intCast(j)));
                    tl.add(mine);
                    tl.add(@as(u64, 0));
                    tl.add(@as(u64, 0));
                    tl.add(@as(i32, block));
                    try go(x.k.topk_local, x.s, .{ .x = @intCast(B) }, 256, &tl);
                    try sp.group.allGather(x.s, mine, x.topk_pairs, shard_bytes);
                    var tj: cuda.Args = .{};
                    tj.add(x.topk_pairs);
                    tj.add(@as(i32, @intCast(sp.world)));
                    tj.add(@as(i32, @intCast(B)));
                    tj.add(x.walk_sample_meta);
                    tj.add(x.walks);
                    tj.add(if (x.chances_on) x.chance_dev else @as(u64, 0));
                    tj.add(@as(i32, block));
                    tj.add(@as(i32, @intCast(j)));
                    try go(x.k.topk_join, x.s, .{ .x = @intCast(B) }, 256, &tj);
                } else {
                    var tl: cuda.Args = .{};
                    tl.add(x.picks);
                    tl.add(x.sums);
                    tl.add(x.topk_parts);
                    tl.add(@as(i32, @intCast(parts)));
                    tl.add(@as(i32, @intCast(x.vlo)));
                    tl.add(x.walk_sample_meta);
                    tl.add(@as(i32, @intCast(j)));
                    tl.add(@as(u64, 0));
                    tl.add(x.walks);
                    tl.add(if (x.chances_on) x.chance_dev else @as(u64, 0));
                    tl.add(@as(i32, block));
                    try go(x.k.topk_local, x.s, .{ .x = @intCast(B) }, 256, &tl);
                }
                continue;
            }
            if (fused_vp) {
                var s0: usize = 0;
                while (s0 < B) : (s0 += vocab_batch_max) {
                    const nb = @min(vocab_batch_max, B - s0);
                    var b: cuda.Args = .{};
                    b.add(x.base + (s0 * base_rows + j) * V * 2);
                    b.add(@as(i64, @intCast(base_rows * V)));
                    for ([_]u64{ x.latent + s0 * rank * 2, x.phi8, x.phi_scales, x.beta }) |v| b.add(v);
                    b.add(x.cap);
                    b.add(@as(i32, @intCast(x.nvalid)));
                    b.add(@as(i32, @intCast(V)));
                    b.add(@as(i32, @intCast(nb)));
                    b.add(x.picks + s0 * parts * 8);
                    b.add(if (x.chances_on) x.sums + s0 * parts * 4 else @as(u64, 0));
                    b.add(x.walk_sample_meta + s0 * @sizeOf(WalkSampleMeta));
                    b.add(@as(i32, @intCast(j)));
                    b.add(@as(i32, @intCast(x.vlo)));
                    try go(if (x.phi_q4) x.k.vocab4_pick[nb - 1] else x.k.vocab8_pick, x.s, .{ .x = @intCast(parts) }, 256, &b);
                }
            } else {
                for (0..B) |s_| {
                    var b: cuda.Args = .{};
                    for ([_]u64{ x.base + (s_ * base_rows + j) * V * 2, x.latent + s_ * rank * 2, x.phi, x.beta }) |v| b.add(v);
                    b.add(x.cap);
                    b.add(@as(i32, @intCast(x.nvalid)));
                    b.add(@as(i32, @intCast(V)));
                    b.add(x.logits + s_ * V * 4);
                    try go(x.k.vocab, x.s, .{ .x = @intCast((V + 7) / 8) }, 256, &b);
                }
                var c: cuda.Args = .{};
                c.add(x.logits);
                c.add(@as(i64, @intCast(V)));
                c.add(@as(i32, @intCast(V)));
                c.add(x.picks);
                try go(x.k.pick_part, x.s, .{ .x = @intCast(parts), .y = @intCast(B) }, 256, &c);
                if (x.chances_on) {
                    var q: cuda.Args = .{};
                    q.add(x.logits);
                    q.add(@as(i64, @intCast(V)));
                    q.add(@as(i32, @intCast(V)));
                    q.add(x.picks);
                    q.add(x.sums);
                    try go(x.k.lse_part, x.s, .{ .x = @intCast(parts), .y = @intCast(B) }, 256, &q);
                }
            }
            if (x.split) |sp| {
                // each rank's best (value, global id) a stream, gathered; every rank picks the same from them
                const mine = x.pairs + sp.rank * pair_bytes;
                var e: cuda.Args = .{};
                e.add(x.picks);
                e.add(@as(i32, @intCast(parts)));
                e.add(@as(i32, @intCast(x.vlo)));
                e.add(mine);
                try go(x.k.pick_local, x.s, .{ .x = @intCast(B) }, 256, &e);
                if (x.chances_on) {
                    var q: cuda.Args = .{};
                    q.add(x.picks);
                    q.add(x.sums);
                    q.add(@as(i32, @intCast(parts)));
                    q.add(mine + max_batch * 8); // the chunk's denominators, after its pairs
                    try go(x.k.lse_local, x.s, .{ .x = @intCast(B) }, 32, &q);
                }
                try sp.group.allGather(x.s, mine, x.pairs, pair_bytes);
                var jn: cuda.Args = .{};
                jn.add(x.pairs);
                jn.add(@as(i32, @intCast(sp.world)));
                jn.add(@as(i32, pair_stride));
                jn.add(@as(i32, @intCast(B)));
                jn.add(x.walks);
                jn.add(@as(i32, @intCast(j)));
                try go(x.k.pick_join, x.s, .{ .x = 1 }, 32, &jn);
                if (x.chances_on) {
                    var q: cuda.Args = .{};
                    q.add(x.pairs);
                    q.add(@as(i32, @intCast(sp.world)));
                    q.add(@as(i32, pair_stride));
                    q.add(x.pairs + max_batch * 8);
                    q.add(@as(i32, pair_bytes / 4));
                    q.add(@as(i32, @intCast(B)));
                    q.add(x.chance_dev);
                    q.add(@as(i32, block));
                    q.add(@as(i32, @intCast(j)));
                    try go(x.k.chance_join, x.s, .{ .x = 1 }, 32, &q);
                }
                continue;
            }
            if (x.chances_on) {
                var e: cuda.Args = .{};
                e.add(x.picks);
                e.add(x.sums);
                e.add(@as(i32, @intCast(parts)));
                e.add(x.walks);
                e.add(x.chance_dev);
                e.add(@as(i32, block));
                e.add(@as(i32, @intCast(j)));
                try go(x.k.pick_chance, x.s, .{ .x = @intCast(B) }, 256, &e);
            } else {
                var e: cuda.Args = .{};
                e.add(x.picks);
                e.add(@as(i32, @intCast(parts)));
                e.add(x.walks);
                e.add(@as(i32, @intCast(j)));
                try go(x.k.pick, x.s, .{ .x = @intCast(B) }, 256, &e);
            }
        }
    }

    fn logFeatures(x: *Drafter, row: u64, pos: u64, follow: []const u32) !void {
        return logFeaturesImpl(x, row, pos, follow);
    }

    fn logBlock(x: *Drafter, sl: *const Slot, anchor: u64, n: usize, bi: usize, base_rows: usize) !void {
        return logBlockImpl(x, sl, anchor, n, bi, base_rows);
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const x = self(ptr);
        var batch: [max_batch]BatchItem = undefined;
        var words: [max_batch * hold_item_words]u32 = undefined; // split: the batch the other rank holds alike
        var at: usize = 0;
        while (at < items.len) {
            const nb: usize = @min(max_batch, items.len - at); // usize: @min with a comptime bound is a u3, and nb * hold_item_words wraps
            for (items[at..][0..nb], batch[0..nb], 0..) |item, *b, bi| {
                const l = x.lanes.getPtr(item.stream) orelse return error.DraftStreamUnknown;
                if (item.lanes != null) return error.TreesNotBuilt;
                if (item.depth == 0 or item.position == 0) return error.DraftDepth;
                const anchor = item.position - 1;
                if (l.end != anchor) return error.DraftContextGap;
                if (anchor + block > x.context + block) return error.DraftContextGap;
                const sl = &x.slots.items[l.slot];
                const pending = [1]i32{@intCast(item.pending)};
                try cuda.copy_source.enqueue(x.d, sl.walk, std.mem.sliceAsBytes(&pending), x.s);
                var seed: u64 = 0;
                var inv_t: f32 = 0;
                var top_k: u32 = 0;
                var top_p: f32 = 1.0;
                var min_log: f32 = -std.math.inf(f32);
                if (x.coupled_sample) {
                    if (item.sampling) |sm| {
                        if (sm.temperature > 0) {
                            const rr = sampler.rule(sm);
                            seed = rr.seed;
                            inv_t = rr.inv_t;
                            top_k = rr.top_k;
                            top_p = rr.top_p;
                            min_log = rr.min_log;
                        }
                    }
                }
                b.* = .{ .l = l, .sl = sl, .anchor = anchor, .n = @min(item.depth, depth), .pending = item.pending, .seed = seed, .inv_t = inv_t, .top_k = top_k, .top_p = top_p, .min_log = min_log };
                words[bi * hold_item_words ..][0..hold_item_words].* = .{
                    @intCast(l.slot),
                    @intCast(anchor),
                    @intCast(b.n),
                    item.pending,
                    @intCast(l.from),
                    @truncate(seed),
                    @truncate(seed >> 32),
                    @bitCast(inv_t),
                    top_k,
                    @bitCast(top_p),
                    @bitCast(min_log),
                };
            }
            try x.tell(.hold, nb, words[0 .. nb * hold_item_words]);
            const tr = @import("lanes.zig").trace();
            const t0: ?u64 = if (tr) @import("lanes.zig").clockNs() else null;
            try x.encodeBatch(batch[0..nb]);
            try x.walkBatch(batch[0..nb]);
            const need_chances = shouldFetchChances(x.chances_on, tr, x.coupled_sample, items[at..][0..nb]);
            if (need_chances) {
                const hb = x.hold_host.?.bytes;
                const chance_bytes = nb * block * 4;
                const walk_base = max_batch * block * 4;
                try x.d.check(x.d.api.cuMemcpyDtoHAsync_v2(hb.ptr, x.chance_dev, chance_bytes, x.s.handle), "cuMemcpyDtoHAsync");
                for (batch[0..nb], 0..) |b, bi| {
                    try x.d.check(x.d.api.cuMemcpyDtoHAsync_v2(hb.ptr + walk_base + bi * block * 4, b.sl.walk, block * 4, x.s.handle), "cuMemcpyDtoHAsync");
                }
                try x.s.synchronize();
                if (t0) |t| {
                    var deepest: usize = 0;
                    for (batch[0..nb]) |b| deepest = @max(deepest, b.n);
                    const ns = @import("lanes.zig").clockNs() - t;
                    std.log.info("hold streams={d} depth={d} ms={d:.3}", .{ nb, deepest, @as(f64, @floatFromInt(ns)) / 1e6 });
                }
                if (x.split) |sp| try sp.group.check();
                const cs = x.hold_host.?.slice([block]f32)[0..nb];
                for (batch[0..nb], cs, 0..) |b, c, bi| {
                    b.l.chance = c;
                    b.l.chance_n = @intCast(b.n);
                    @memcpy(std.mem.sliceAsBytes(&b.l.walk_host), hb[walk_base + bi * block * 4 ..][0 .. block * 4]);
                    b.l.walk_ready = true;
                    if (tr) std.log.info("dspark hold slot={d} n={d} p={d:.4} {d:.4} {d:.4} {d:.4} {d:.4} {d:.4} {d:.4}", .{ b.l.slot, b.n, c[0], c[1], c[2], c[3], c[4], c[5], c[6] });
                }
            } else {
                if (t0) |t| {
                    try x.s.synchronize();
                    var deepest: usize = 0;
                    for (batch[0..nb]) |b| deepest = @max(deepest, b.n);
                    const ns = @import("lanes.zig").clockNs() - t;
                    std.log.info("hold streams={d} depth={d} ms={d:.3}", .{ nb, deepest, @as(f64, @floatFromInt(ns)) / 1e6 });
                }
                for (batch[0..nb]) |b| {
                    b.l.chance_n = 0;
                    b.l.walk_ready = false;
                }
            }
            var batch_max_n: usize = 0;
            for (batch[0..nb]) |b| batch_max_n = @max(batch_max_n, b.n);
            const batch_base_rows = headBucket(batch_max_n);
            for (batch[0..nb], 0..) |b, bi| {
                b.l.held = @intCast(b.n);
                if (x.debug) try x.logBlock(b.sl, b.anchor, b.n, bi, batch_base_rows);
            }
            at += nb;
        }
    }
};

/// A held stream in one hold pass: its draft state, slot, block anchor, drafts, pending token and sampling rule.
const BatchItem = struct { l: *LaneState, sl: *const Slot, anchor: u64, n: usize, pending: u32, seed: u64 = 0, inv_t: f32 = 0, top_k: u32 = 0, top_p: f32 = 1.0, min_log: f32 = -std.math.inf(f32) };

fn rms(v: []align(1) const u16) f64 {
    var s: f64 = 0;
    for (v) |h| {
        const f: f32 = @bitCast(@as(u32, h) << 16);
        s += @as(f64, f) * f;
    }
    return @sqrt(s / @as(f64, @floatFromInt(v.len)));
}

fn logFeaturesImpl(x: *Drafter, row: u64, pos: u64, follow: []const u32) !void {
    try x.s.synchronize();
    const host = try x.gpa.alloc(u16, taps.len * hidden);
    defer x.gpa.free(host);
    try cuda.memory.download(x.d, row, std.mem.sliceAsBytes(host));
    var r: [taps.len]f64 = undefined;
    for (&r, 0..) |*v, j| v.* = rms(host[j * hidden ..][0..hidden]);
    std.log.info("dspark: absorbed through {d} (next {d}): tap rms {any}", .{ pos, if (follow.len > 0) follow[follow.len - 1] else 0, r });
}

fn logBlockImpl(x: *Drafter, sl: *const Slot, anchor: u64, n: usize, bi: usize, base_rows: usize) !void {
    try x.s.synchronize();
    var steps: [block]i32 = undefined;
    try cuda.memory.download(x.d, sl.walk, std.mem.sliceAsBytes(&steps));
    const hx = try x.gpa.alloc(u16, 2 * hidden);
    defer x.gpa.free(hx);
    try cuda.memory.download(x.d, x.x + bi * block * hidden * 2, std.mem.sliceAsBytes(hx));
    const nw = try x.gpa.alloc(u16, hidden);
    defer x.gpa.free(nw);
    try cuda.memory.download(x.d, sl.newest, std.mem.sliceAsBytes(nw));
    var best: usize = 0;
    var bv: f32 = -std.math.inf(f32);
    if (base_rows > 0) {
        const base = try x.gpa.alloc(u16, x.nv);
        defer x.gpa.free(base);
        try cuda.memory.download(x.d, x.base + (bi * base_rows) * x.nv * 2, std.mem.sliceAsBytes(base));
        for (base[0..x.nvalid], 0..) |h, i| {
            const f: f32 = @bitCast(@as(u32, h) << 16);
            if (f > bv) {
                bv = f;
                best = x.vlo + i; // split: rank 0's rows alone
            }
        }
    }
    std.log.info("dspark: block at {d}: walk {any} (n {d}); out rms row0 {d:.3} row1 {d:.3}; newest f rms {d:.3}; row1 base argmax {d} ({d:.2})", .{ anchor, steps[0 .. n + 1], n, rms(hx[0..hidden]), rms(hx[hidden..]), rms(nw), best, bv });
}

fn pickParts(v: usize) usize {
    return (v + 4095) / 4096;
}

fn vocabPickParts(v: usize) usize {
    return (v + 1023) / 1024;
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

/// The checkpoint's mtp_config (config.json), parsed by the shared reader.
fn readMtp(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !shared.Mtp {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
    defer gpa.free(bytes);
    var why: shared.Why = .{};
    const c = shared.parse(gpa, bytes, &why) catch |err| {
        std.log.err("Inkling 2 Small DSpark: {s}", .{why.text()});
        return err;
    };
    return c.mtp orelse error.DSparkNotConfigured;
}

/// The checkpoint's mtp_config must be the head this engine was written for.
fn admit(m: shared.Mtp, c: *const @import("shape.zig").Config) !void {
    const local = [n_layers]bool{ true, true, false, true, true };
    if (c.hidden != hidden or m.layers != n_layers or m.q_heads != heads or m.kv_heads != kv_heads or m.head_dim != head_dim or
        m.inter != inter or m.window != window or m.block != block or m.rank != rank or m.taps_n != taps.len or
        !std.mem.eql(bool, m.local[0..n_layers], &local) or !std.mem.eql(u32, m.taps[0..m.taps_n], &taps))
        return error.UnsupportedDSparkConfig;
}

test "rings hold a block past the window, and a stream's bytes count all five layers" {
    try std.testing.expectEqual(@as(usize, 1152), local_ring);
    try std.testing.expectEqual(@as(usize, 262272), globalRing(262144));
    try std.testing.expectEqual(4 * 2 * 1152 * 1024 * 2 + 2 * 262272 * 1024 * 2 + 4608 * 2 + 256, laneBytes(262144));
    try std.testing.expectEqual(@as(usize, 8 * 4608 * 2), row_bytes);
}

test "split: two ranks take half the heads, key heads and intermediate rows, and half a stream's rings" {
    const a = try Part.of(0, 2);
    const b = try Part.of(1, 2);
    try std.testing.expectEqual(shard.Span{ .lo = 0, .hi = 24 }, a.heads);
    try std.testing.expectEqual(shard.Span{ .lo = 24, .hi = 48 }, b.heads);
    try std.testing.expectEqual(shard.Span{ .lo = 4, .hi = 8 }, b.kv);
    try std.testing.expectEqual(shard.Span{ .lo = 0, .hi = 9216 }, a.inter);
    try std.testing.expectEqual(shard.Span{ .lo = 9216, .hi = 18432 }, b.inter);
    const one = try Part.of(0, 1);
    try std.testing.expect(one.heads.len() == heads and one.kv.len() == kv_heads and one.inter.len() == inter);
    try std.testing.expectEqual(laneBytes(262144), laneBytesAt(262144, kv_heads));
    // the rings halve; the newest f row and the walk stay whole
    try std.testing.expectEqual(laneBytes(262144) - hidden * 2 - 256, 2 * (laneBytesAt(262144, 4) - hidden * 2 - 256));
    // o's and down's K halves stay whole 64-column chunks (tf_ink2s_mm8f), and a step's items fit one put
    try std.testing.expect(a.heads.len() * head_dim % 64 == 0 and a.inter.len() % 64 == 0);
    try std.testing.expect(16 * item_words <= follow_steps.put_ids and max_batch * hold_item_words <= follow_steps.mbox_ids and pair_bytes % 16 == 0 and topk_pair_bytes % 16 == 0);
}

test "dspark: stochastic chancesFn chains calibrated coupled probabilities and guards disabled coupling" {
    var out: [4]f64 = undefined;
    Drafter.chainChances(&.{ 0.95, 0.80, 0.50, std.math.nan(f32) }, false, &out);
    try std.testing.expectApproxEqAbs(@as(f64, 0.95), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.76), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.38), out[2], 1e-6);
    try std.testing.expectEqual(@as(f64, 0.0), out[3]);

    var d: Drafter = undefined;
    d.lanes = .empty;
    defer d.lanes.deinit(std.testing.allocator);
    d.coupled_sample = true;
    d.calib = false;
    var s = try Stream.init(std.testing.allocator, .{ .id = "stoch", .prompt = &.{ 1, 2 }, .max_new = 8, .sampling = .{ .seed = 7, .temperature = 0.7, .top_k = 20, .top_p = 0.95 } });
    defer s.deinit(std.testing.allocator);
    var ls: LaneState = .{ .slot = 0, .chance_n = 3 };
    ls.chance[0] = 0.9;
    ls.chance[1] = 0.8;
    ls.chance[2] = 0.5;
    try d.lanes.put(std.testing.allocator, &s, ls);
    var got: [3]f64 = undefined;
    try std.testing.expect(try Drafter.chancesFn(&d, &s, &got));
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), got[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.72), got[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.36), got[2], 1e-6);
    // When coupled sampling is disabled, T > 0 drafts are greedy against stochastic target -> chancesFn returns false.
    d.coupled_sample = false;
    try std.testing.expect(!try Drafter.chancesFn(&d, &s, &got));

    // holdFn must fetch chances + walk_host for coupled T > 0 streams (and skip only uncoupled T > 0).
    const sampled_hold = [_]dr.Hold{.{ .stream = &s, .pending = 1, .position = 2, .depth = 4, .sampling = s.sampling }};
    try std.testing.expect(Drafter.shouldFetchChances(true, false, true, &sampled_hold));
    try std.testing.expect(!Drafter.shouldFetchChances(true, false, false, &sampled_hold));
    try std.testing.expect(Drafter.shouldFetchChances(true, true, false, &sampled_hold));
    try std.testing.expect(!Drafter.shouldFetchChances(false, true, true, &sampled_hold));
}

/// tf_ink2s_better's order: the greater value, the lower id among equals.
fn better(bv: *f32, bi: *i32, v: f32, i: i32) void {
    if (v > bv.* or (v == bv.* and i < bi.*)) {
        bv.* = v;
        bi.* = i;
    }
}

test "split: each rank's best (value, global id), joined, is the whole vocabulary's first maximum" {
    var prng = std.Random.DefaultPrng.init(0x15);
    const r = prng.random();
    var x: [4096 + 777]f32 = undefined;
    for (0..2000) |trial| {
        // few distinct values, so ties across the ranks' boundary are common; some rows have no finite logit
        for (&x) |*v| v.* = if (trial % 97 == 0) -std.math.inf(f32) else @floatFromInt(r.intRangeAtMost(i32, -3, 3));
        if (trial % 5 == 0) x[r.uintLessThan(usize, x.len)] = 9;
        if (trial % 7 == 0) x[x.len / 2] = 9; // a tie at the ranks' boundary
        var wv: f32 = -std.math.inf(f32);
        var wi: i32 = 0x7fffffff;
        for (x, 0..) |v, i| better(&wv, &wi, v, @intCast(i));
        const whole: i32 = if (wi == 0x7fffffff) 0 else wi;
        const cut = r.uintLessThan(usize, x.len - 1) + 1;
        var jv: f32 = -std.math.inf(f32);
        var ji: i32 = 0x7fffffff;
        for ([2][2]usize{ .{ 0, cut }, .{ cut, x.len } }) |span| {
            var bv: f32 = -std.math.inf(f32);
            var bi: i32 = 0x7fffffff;
            for (x[span[0]..span[1]], 0..) |v, i| better(&bv, &bi, v, @intCast(i));
            better(&jv, &ji, bv, if (bi == 0x7fffffff) bi else @as(i32, @intCast(span[0])) + bi); // pick_local
        }
        try std.testing.expectEqual(whole, if (ji == 0x7fffffff) 0 else ji); // pick_join
    }
}
