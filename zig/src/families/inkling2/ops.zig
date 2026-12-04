//! Inkling 2's glue kernels (inkling2/ops.cu): embedding, residual mix, row dots, router, SwiGLU epilogue, convs.
const std = @import("std");
const cuda = @import("cuda");

pub const max_blocks = 8;
pub const max_queries = 3;

/// ops.cu's MixArgs, field for field.
pub const MixArgs = extern struct {
    blocks: [max_blocks]u64 = @splat(0),
    partial: u64,
    query: u64,
    norm: [max_queries]u64 = @splat(0),
    out: u64,
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    c: i32,
    eps: f32,
};

/// ops.cu's Q8Set, field for field: up to 5 tf_ink2_q8dot_r1_c1 calls over the same rows and C in one grid.
pub const Q8Set = extern struct {
    x: [5]u64 = @splat(0),
    w: [5]u64 = @splat(0),
    scale: [5]u64 = @splat(0),
    out: [5]u64 = @splat(0),
    j: [5]i32 = @splat(0),
    out_bf16: [5]i32 = @splat(0),
    start: [6]i32 = @splat(0),
    n: i32 = 0,
    rows: i32 = 0,
    c: i32 = 0,
    is_q4: [5]i32 = @splat(0),
};

/// One call of q8dotSet: its rows' input, weight and output.
pub const Q8Call = struct { x: u64, w: Q8Linear, out: u64, out_bf16: bool };

/// One call of rowdotSet3: its rows' input, bf16 weight, output, output width and output type.
pub const RowdotCall = struct { x: u64, w: u64, out: u64, j: usize, out_bf16: bool };

/// ops.cu's ConvArgs, field for field.
pub const ConvArgs = extern struct {
    x: u64,
    state: u64,
    w: u64,
    dyn: u64 = 0,
    base: u64 = 0,
    resid: u64 = 0,
    out: u64 = 0,
    segs: u64 = 0, // int4 per stream: row0, rows, state slot (0: one stream)
    hist: u64 = 0, // fp32 [rows][c]: each row's input as the state keeps it (0: none)
    part_stride: i64 = 0, // elements between the ranks' partials of x (parts > 1)
    state_stride: i64 = 0, // elements between the streams' states
    parts: i32 = 1,
    x_bf16: i32 = 0,
    round_in: i32 = 0,
    heads: i32 = 1,
    c: i32,
    rows: i32,
    mode: i32,
};

/// ops.cu's ConvSpArgs, field for field (TP4 SP prefill multi-slice uint4 static-tap conv with +3 halo & column slicing).
pub const ConvSpArgs = extern struct {
    x: u64,
    state: u64,
    w: u64,
    base: u64 = 0,
    resid: u64,
    out: u64 = 0,
    c: i32,
    q_stride: i32,
    q_last: i32,
    num_slices: i32,
    col0: i32 = 0,
    cols: i32,
    mode: i32,
    read_state: i32 = 0,
    write_state: i32 = 0,
    pad: i32 = 0,
};

pub const Kernels = struct {
    mod: cuda.Module,
    rows_mod: cuda.Module,
    rowdot_tiles: cuda.Function,
    rowdot_tiles2: cuda.Function, // tf_ink2_rowdot_tiles2: rowdot_tiles's bits, 1.9x on GB10
    tiles2: bool, // TF_INKLING2_ROUTER_TILES2 (default on): prompt rows take rowdot_tiles2
    row_reduce: bool, // TF_INKLING2_ROW_REDUCE (default on): ordered prompt reduces own whole rows (forward.zig)
    roce_ar_bf16: bool, // TF_INKLING2_ROCE_AR_BF16 (default on): 1-round BF16 RoCE all-reduce for o_proj and MoE down
    roce_fuse_cm: bool, // TF_INKLING2_ROCE_FUSE_CM (default on): spin-hiding RoCE+conv+mix mega-kernel for r in 1..8, C==4608
    moe_pipe: bool, // TF_INKLING2_MOE_PIPE: the experts' exchange in row chunks beside their slot combines (forward.zig)
    moe_half: bool, // TF_INKLING2_MOE_HALF: the experts' whole swap beside the combine of this rank's own rows
    prompt_tail: cuda.Function,
    embed: cuda.Function,
    mix: cuda.Function,
    mix_cl: cuda.Function, // tf_ink2_mix_cl: tf_ink2_mix's bits from an 8-CTA cluster a row
    mix_cluster: bool, // TF_INKLING2_MIX_CLUSTER (default on): decode rows with a query take `mix_cl`
    mix_cl_c4608: ?cuda.Function = null, // TF_INKLING2_MIX_CL_FIXED: mix_cl with C = 4608 fixed (C = 4608 calls)
    mix_cl_c4608_v2: ?cuda.Function = null, // 2-sync uint4 8-CTA x 96-thread mix_cl for C = 4608 (100% bit-exact)
    mix_rows: cuda.Function,
    mix_pre: cuda.Function, // tf_ink2_mix_pre: a completed block's rr and its later mix scores (TF_INKLING2_MIX_PRE)
    mix_rows_pre_c: ?cuda.Function = null, // TF_INKLING2_MIX_PRE_C: mix_rows_pre at C = 4608, blends kept in registers
    mix_rows_pre_v: ?[2]cuda.Function = null, // TF_INKLING2_MIX_PRE_V: vectorized multi-query mix_rows_pre (nq=1,3)
    mix_rows_pre_v_off: ?[2]cuda.Function = null, // row-offset variant for TP4 SP split mixes (nq=1,3)
    mix_rows_pre: cuda.Function, // tf_ink2_mix_rows_pre: tf_ink2_mix_rows with completed blocks' rr and scores read
    pre_on: bool, // TF_INKLING2_MIX_PRE: wide mixes take precomputed block scores (forward.zig MixPlan)
    rowdot: cuda.Function,
    rowdot_w1: cuda.Function, // tf_ink2_rowdot_w1: 1-warp/CTA small-J rowdot (0-ULP identical)
    rowdot_set3: cuda.Function, // tf_ink2_rowdot_set3: fused 3-in-1 global rowdot (sink + k_proj + v_proj)
    rowdot_rows: [2]cuda.Function, // tf_ink2_rowdot_r8, _r16: tf_ink2_rowdot's bits, each weight read once for the rows
    rowdot8: [4]cuda.Function, // tf_ink2_rowdot8_r1, _r4, _r8, _r16: TF_INKLING2_ATTN_FP8's e4m3 rows
    fp8_rows: cuda.Function,
    q8_rows: cuda.Function, // tf_ink2_q8_rows: TF_INKLING2_DENSE_FP8 / _HEAD_FP8's load-time int8 quantizer
    q8_expand: cuda.Function, // tf_ink2_q8_expand: a prompt GEMM's bf16 weight from its int8 codes
    bf16_to_mxfp8: cuda.Function, // TF_INKLING2_PREFILL_MXFP8: bf16 activations -> E4M3 + swizzled UE8M0
    q8_to_mxfp8: cuda.Function, // TF_INKLING2_PREFILL_MXFP8: q8 weights -> E4M3 + swizzled UE8M0
    q8dot: [q8_launches.len]cuda.Function, // tf_ink2_q8dot_r{R}_c{NC}, q8_launches' order
    topk: cuda.Function,
    topk_sig: cuda.Function,
    router_gemm: bool, // TF_INKLING2_ROUTER_GEMM (default on): prompt router on cuBLASLt BF16->F32 + topk_sig
    q8dot_set: cuda.Function, // tf_ink2_q8dot_set: several 1-row q8dot calls in one grid
    q8_tc: bool, // TF_INKLING2_Q8_TC (default on, sm_80+): single-pass Tensor Core int8 GEMM for 1..16 rows
    q8_top1: bool, // TF_INKLING2_Q8_TOP1 (default on): fuse greedy post-softcap tile top-1 into lm_head epilogue
    head_q4_screen: bool, // TF_INKLING2_HEAD_Q4_SCREEN (default on): greedy Q4-screen + bit-exact Q8-rescore using resident DSpark head_q4
    q8_tc_bf16: [2]cuda.Function,
    q8_tc_f32: [2]cuda.Function,
    q8_tc_f32_cap: [2]cuda.Function,
    q8_tc_top1_cap: [2]cuda.Function,
    q8_tc_set: [2]cuda.Function,
    head_xnorm: cuda.Function,
    q4_head_screen: [2]cuda.Function,
    q4_head_select: cuda.Function,
    q8_head_rescore: cuda.Function,
    q8_head_fallback: [2]cuda.Function,
    q4a32_rows: cuda.Function,
    q4a32_expand: cuda.Function,
    q4a32_to_mxfp8: cuda.Function,
    q4a32_tc_bf16: [2]cuda.Function,
    q4a32_tc_f32: [2]cuda.Function,
    top1_parts: cuda.Function,
    q8_fixed: ?[12]cuda.Function = null, // TF_INKLING2_Q8_FIXED: r8_c2 at 5..8 rows, r16_c2 at 9..16, rows fixed
    q8_dense_x: ?cuda.Function = null, // TF_INKLING2_Q8_DENSE_X: r4_c2 with full block rows on the fixed-count body
    q8_merge: bool, // TF_INKLING2_Q8_MERGE: a decode row's q, gate, r, k and v take q8dot_set
    route: cuda.Function, // tf_ink2_route: rowdot's sigmoid scores and topk's picks in one launch
    route_v2: ?cuda.Function = null, // TF_INKLING2_ROUTE_V2 (default on): 96-CTA x 128t float4-ldcg topk r=1 router (0-ULP)
    route_m4: cuda.Function, // tf_ink2_route_m4: multi-row (up to 4 rows/CTA) weight-reusing fused router
    route_m8: cuda.Function, // tf_ink2_route_m8: multi-row (up to 8 rows/CTA) weight-reusing fused router
    route_batch: ?[2]cuda.Function = null, // TF_INKLING2_ROUTE_BATCH (default on, sm_80+): 0-ULP 2D cp.async multi-row router (rows 5..32)
    route_fused: bool, // TF_INKLING2_ROUTE_FUSED (default on): decode rows take `route`
    conv: cuda.Function,
    conv_vec8: cuda.Function, // prefill-only (rows >= 128) uint4 vectorized static-tap conv (0-ULP vs tf_ink2_conv)
    conv_vec8_sp: cuda.Function, // TP4 SP prefill uint4 static-tap conv with 0-RTT +3 halo & column slicing
    softcap: cuda.Function,
    top1: cuda.Function,
    tobf: cuda.Function,
    put_words: cuda.Function,
    rewind: cuda.Function,
    race1: cuda.Function,
    split_cols: cuda.Function,
    sum_round: cuda.Function,
    join_cols: cuda.Function,
    l2_prefetch: cuda.Function, // tf_ink2_l2_prefetch: TF_INKLING2_L2_PREFETCH's bulk L2 prefetch of a static weight
    /// TF_INKLING2_PDL (Modules.load sets it): mix, rowdot, q8dot, route and conv launch dependent (ops.cu waits first).
    pdl: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_ops);
        errdefer mod.unload();
        var rows_mod = try cuda.Module.load(d, cuda.kernels.inkling2_rows);
        errdefer rows_mod.unload();
        return .{
            .mod = mod,
            .rows_mod = rows_mod,
            .rowdot_tiles = try rows_mod.function("tf_ink2_rowdot_tiles"),
            .rowdot_tiles2 = try rows_mod.function("tf_ink2_rowdot_tiles2"),
            .tiles2 = try @import("sys").environment.read(bool, "TF_INKLING2_ROUTER_TILES2", true),
            .row_reduce = try @import("sys").environment.read(bool, "TF_INKLING2_ROW_REDUCE", true),
            .roce_ar_bf16 = try @import("sys").environment.read(bool, "TF_INKLING2_ROCE_AR_BF16", true),
            .roce_fuse_cm = try @import("sys").environment.read(bool, "TF_INKLING2_ROCE_FUSE_CM", true),
            .moe_pipe = try @import("sys").environment.read(bool, "TF_INKLING2_MOE_PIPE", false),
            .moe_half = try @import("sys").environment.read(bool, "TF_INKLING2_MOE_HALF", false),
            .prompt_tail = try rows_mod.function("tf_ink2_prompt_tail"),
            .embed = try mod.function("tf_ink2_embed"),
            .mix = try mod.function("tf_ink2_mix"),
            .mix_cl = try mod.function("tf_ink2_mix_cl"),
            .mix_cl_c4608 = if (try @import("sys").environment.read(bool, "TF_INKLING2_MIX_CL_FIXED", true)) try mod.function("tf_ink2_mix_cl_c4608") else null,
            .mix_cl_c4608_v2 = if (try @import("sys").environment.read(bool, "TF_INKLING2_MIX_CL_FIXED", true)) try mod.function("tf_ink2_mix_cl_c4608_v2") else null,
            .mix_cluster = try @import("sys").environment.read(bool, "TF_INKLING2_MIX_CLUSTER", true) and try d.currentCapability() >= 90, // clusters: sm_90 on
            .mix_rows = try mod.function("tf_ink2_mix_rows"),
            .mix_pre = try mod.function("tf_ink2_mix_pre"),
            .mix_rows_pre = try mod.function("tf_ink2_mix_rows_pre"),
            .mix_rows_pre_c = if (try @import("sys").environment.read(bool, "TF_INKLING2_MIX_PRE_C", true)) try mod.function("tf_ink2_mix_rows_pre_c") else null,
            .mix_rows_pre_v = if (try @import("sys").environment.read(bool, "TF_INKLING2_MIX_PRE_V", true)) .{ try mod.function("tf_ink2_mix_rows_pre_v1"), try mod.function("tf_ink2_mix_rows_pre_v3") } else null,
            .mix_rows_pre_v_off = if (try @import("sys").environment.read(bool, "TF_INKLING2_MIX_PRE_V", true)) .{ try mod.function("tf_ink2_mix_rows_pre_v1_off"), try mod.function("tf_ink2_mix_rows_pre_v3_off") } else null,
            .pre_on = try @import("sys").environment.read(bool, "TF_INKLING2_MIX_PRE", true),
            .rowdot = try mod.function("tf_ink2_rowdot"),
            .rowdot_w1 = try mod.function("tf_ink2_rowdot_w1"),
            .rowdot_set3 = try mod.function("tf_ink2_rowdot_set3"),
            .rowdot_rows = .{ try mod.function("tf_ink2_rowdot_r8"), try mod.function("tf_ink2_rowdot_r16") },
            .rowdot8 = .{ try mod.function("tf_ink2_rowdot8_r1"), try mod.function("tf_ink2_rowdot8_r4"), try mod.function("tf_ink2_rowdot8_r8"), try mod.function("tf_ink2_rowdot8_r16") },
            .fp8_rows = try mod.function("tf_ink2_fp8_rows"),
            .q8_rows = try mod.function("tf_ink2_q8_rows"),
            .q8_expand = try mod.function("tf_ink2_q8_expand"),
            .bf16_to_mxfp8 = try mod.function("tf_ink2_bf16_to_mxfp8"),
            .q8_to_mxfp8 = try mod.function("tf_ink2_q8_to_mxfp8"),
            .q8_dense_x = if (try @import("sys").environment.read(bool, "TF_INKLING2_Q8_DENSE_X", true)) try mod.function("tf_ink2_q8dot_r4_c2_x") else null,
            .q8_fixed = if (try @import("sys").environment.read(bool, "TF_INKLING2_Q8_FIXED", true)) blk: {
                var f: [12]cuda.Function = undefined;
                inline for (0..4) |i| f[i] = try mod.function(std.fmt.comptimePrint("tf_ink2_q8dot_r8_c2_f{d}", .{i + 5}));
                inline for (0..8) |i| f[4 + i] = try mod.function(std.fmt.comptimePrint("tf_ink2_q8dot_r16_c2_f{d}", .{i + 9}));
                break :blk f;
            } else null,
            .q8dot = blk: {
                var f: [q8_launches.len]cuda.Function = undefined;
                inline for (q8_launches, 0..) |l, i| f[i] = try mod.function(std.fmt.comptimePrint("tf_ink2_q8dot_r{d}_c{d}", .{ l[0], l[1] }));
                break :blk f;
            },
            .topk = try mod.function("tf_ink2_topk"),
            .topk_sig = try mod.function("tf_ink2_topk_sig"),
            .router_gemm = try @import("sys").environment.read(bool, "TF_INKLING2_ROUTER_GEMM", true),
            .q8dot_set = try mod.function("tf_ink2_q8dot_set"),
            .q8_tc = try @import("sys").environment.read(bool, "TF_INKLING2_Q8_TC", true) and try d.currentCapability() >= 80,
            .q8_top1 = try @import("sys").environment.read(bool, "TF_INKLING2_Q8_TOP1", true),
            .head_q4_screen = try @import("sys").environment.read(bool, "TF_INKLING2_HEAD_Q4_SCREEN", true),
            .q8_tc_bf16 = .{ try mod.function("tf_ink2_q8_tc_bf16"), try mod.function("tf_ink2_q8_tc_bf16_m2") },
            .q8_tc_f32 = .{ try mod.function("tf_ink2_q8_tc_f32"), try mod.function("tf_ink2_q8_tc_f32_m2") },
            .q8_tc_f32_cap = .{ try mod.function("tf_ink2_q8_tc_f32_cap"), try mod.function("tf_ink2_q8_tc_f32_cap_m2") },
            .q8_tc_top1_cap = .{ try mod.function("tf_ink2_q8_tc_top1_cap"), try mod.function("tf_ink2_q8_tc_top1_cap_m2") },
            .q8_tc_set = .{ try mod.function("tf_ink2_q8_tc_set"), try mod.function("tf_ink2_q8_tc_set_m2") },
            .head_xnorm = try mod.function("tf_ink2_head_xnorm"),
            .q4_head_screen = .{ try mod.function("tf_ink2_q4_head_screen"), try mod.function("tf_ink2_q4_head_screen_m2") },
            .q4_head_select = try mod.function("tf_ink2_q4_head_select"),
            .q8_head_rescore = try mod.function("tf_ink2_q8_head_rescore"),
            .q8_head_fallback = .{ try mod.function("tf_ink2_q8_head_fallback"), try mod.function("tf_ink2_q8_head_fallback_m2") },
            .q4a32_rows = try mod.function("tf_ink2_q4a32_rows"),
            .q4a32_expand = try mod.function("tf_ink2_q4a32_expand"),
            .q4a32_to_mxfp8 = try mod.function("tf_ink2_q4a32_to_mxfp8"),
            .q4a32_tc_bf16 = .{ try mod.function("tf_ink2_q4a32_tc_bf16"), try mod.function("tf_ink2_q4a32_tc_bf16_m2") },
            .q4a32_tc_f32 = .{ try mod.function("tf_ink2_q4a32_tc_f32"), try mod.function("tf_ink2_q4a32_tc_f32_m2") },
            .top1_parts = try mod.function("tf_ink2_top1_parts"),
            .q8_merge = try @import("sys").environment.read(bool, "TF_INKLING2_Q8_MERGE", true),
            .route = try mod.function("tf_ink2_route"),
            .route_v2 = if (try @import("sys").environment.read(bool, "TF_INKLING2_ROUTE_V2", true)) try mod.function("tf_ink2_route_v2") else null,
            .route_m4 = try mod.function("tf_ink2_route_m4"),
            .route_m8 = try mod.function("tf_ink2_route_m8"),
            .route_batch = if (try @import("sys").environment.read(bool, "TF_INKLING2_ROUTE_BATCH", true) and try d.currentCapability() >= 80) .{ try mod.function("tf_ink2_route_batch_r4"), try mod.function("tf_ink2_route_batch_r8") } else null,
            .route_fused = try @import("sys").environment.read(bool, "TF_INKLING2_ROUTE_FUSED", true),
            .conv = try mod.function("tf_ink2_conv"),
            .conv_vec8 = try mod.function("tf_ink2_conv_vec8"),
            .conv_vec8_sp = try mod.function("tf_ink2_conv_vec8_sp"),
            .softcap = try mod.function("tf_ink2_softcap"),
            .top1 = try mod.function("tf_ink2_top1"),
            .tobf = try mod.function("tf_ink2_tobf"),
            .put_words = try mod.function("tf_ink2_put_words"),
            .rewind = try mod.function("tf_ink2_conv_rewind"),
            .race1 = try mod.function("tf_ink2_race1"),
            .split_cols = try mod.function("tf_ink2_split_cols_f32"),
            .sum_round = try mod.function("tf_ink2_sum_round_bf16"),
            .join_cols = try mod.function("tf_ink2_join_cols_bf16"),
            .l2_prefetch = try mod.function("tf_ink2_l2_prefetch"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.rows_mod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

fn int(x: anytype) i32 {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

/// go for a kernel that opens with tf_pdl::enter() (common/pdl.cuh): a dependent launch when `k.pdl`.
fn goDep(k: *const Kernels, f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .pdl = k.pdl }, s, a);
}

/// Embedding rows of `ids` (int32 on the device) through embed_norm into bf16 [rows, c].
pub fn embed(k: *const Kernels, s: cuda.Stream, ids: u64, rows: usize, table: u64, norm: u64, out: u64, c: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ ids, table, norm, out }) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(k.embed, s, .{ .x = @intCast(rows) }, 256, &a);
}

/// ops.cu's kMixCl (CTAs in tf_ink2_mix_cl's cluster) and the most rows it takes (all 1..32 decode/verify rows).
const mix_cl_ctas = 8;
const mix_cl_rows = 32;

/// ops.cu's MixPre: where tf_ink2_mix_rows_pre finds completed block j's rr and scores (row r at p[j] + r * stride[j]:
/// rr, then the scores; this mix's first query at 1 + slot[j]).
pub const MixPre = extern struct { p: [max_blocks]u64 = @splat(0), stride: [max_blocks]i32 = @splat(0), slot: [max_blocks]i32 = @splat(0) };

/// Rows of a mix that take tf_ink2_mix_rows (and so may take tf_ink2_mix_rows_pre): past the 1..32 decode/verify band.
pub fn wideMix(rows: usize) bool {
    return rows > mix_cl_rows;
}

/// A completed block's rr and its `nqs` later mix scores for `rows` rows into `out` (fp32 [rows][1 + nqs]); `qs`: a
/// device array of `nqs` query pointers (fp32 [c] each).
pub fn mixPre(k: *const Kernels, s: cuda.Stream, blk: u64, qs: u64, nqs: usize, rows: usize, c: usize, out: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ blk, qs }) |v| a.add(v);
    for ([_]i32{ int(nqs), int(rows), int(c) }) |v| a.add(v);
    a.add(out);
    try go(k.mix_pre, s, .{ .x = @intCast((rows + 7) / 8) }, 512, &a); // ops.cu kPreRows
}

/// mix, with `pre` (a device MixPre, 0: none) for a wide call with a query and completed blocks: their rr and scores
/// come from tf_ink2_mix_pre (the same bits).
pub fn mixWith(k: *const Kernels, s: cuda.Stream, m: MixArgs, pre: u64) !void {
    return mixWithExact(k, s, m, pre, false);
}

/// Like `mixWith`, with `exact = true` (decode/verify and short-prompt `exact_mode` passes) staying on the
/// 24-warp `mix_cl_c4608_v2` tree across all row counts when available (so `rows <= 32` and `rows > 32` match
/// 0-ULP bit-for-bit) and skipping `mix_rows_pre_v` otherwise.
pub fn mixWithExact(k: *const Kernels, s: cuda.Stream, m: MixArgs, pre: u64, exact: bool) !void {
    if (exact and m.query != 0 and k.mix_cluster) {
        if (k.mix_cl_c4608_v2) |f2| if (m.c == 4608) {
            var a: cuda.Args = .{};
            a.add(m);
            return goDep(k, f2, s, .{ .x = @intCast(m.rows), .y = mix_cl_ctas }, 96, &a);
        };
    }
    if (pre == 0 or !wideMix(@intCast(m.rows)) or m.query == 0 or m.n_blocks == 0) return mix(k, s, m);
    if (m.c > 10 * 512 or @rem(m.c, 128) != 0) return error.Inkling2MixWidth;
    var a: cuda.Args = .{};
    a.add(m);
    a.add(pre);
    if (!exact) if (k.mix_rows_pre_v) |v| if (m.c == 4608 and (m.nq == 1 or m.nq == 3)) {
        return go(v[@intFromBool(m.nq == 3)], s, .{ .x = @intCast(m.rows) }, 576, &a);
    };
    try go(if (k.mix_rows_pre_c) |f| (if (m.c == 4608) f else k.mix_rows_pre) else k.mix_rows_pre, s, .{ .x = @intCast(m.rows) }, 512, &a);
}

/// SP prefill residual mix over a slice of rows starting at `pre_row0` in `MixPre`, staying strictly on the
/// wide prefill reduction trees (`tf_ink2_mix_rows_pre_v{1,3}_off` when `query != 0 && n_blocks > 0`, else
/// `tf_ink2_mix_rows`) so every row is 0-ULP bit-identical to full-n replicated prefill even for 1-row final mix.
pub fn mixWithPreOffset(k: *const Kernels, s: cuda.Stream, m: MixArgs, pre: u64, pre_row0: usize) !void {
    if (m.c > 10 * 512 or @rem(m.c, 128) != 0) return error.Inkling2MixWidth;
    if (pre != 0 and m.query != 0 and m.n_blocks > 0) {
        if (k.mix_rows_pre_v_off) |vo| if (m.c == 4608 and (m.nq == 1 or m.nq == 3)) {
            var a: cuda.Args = .{};
            a.add(m);
            a.add(pre);
            a.add(int(pre_row0));
            return go(vo[@intFromBool(m.nq == 3)], s, .{ .x = @intCast(m.rows) }, 576, &a);
        };
    }
    var a: cuda.Args = .{};
    a.add(m);
    try go(k.mix_rows, s, .{ .x = @intCast(m.rows) }, 512, &a);
}

/// The residual mix of each row and query, normed: a block a row (decode rows with a query: a cluster a row).
pub fn mix(k: *const Kernels, s: cuda.Stream, m: MixArgs) !void {
    if (m.c > 10 * 512 or @rem(m.c, 128) != 0) return error.Inkling2MixWidth; // ops.cu: kMixCache x 512 columns, 16-byte copies
    var a: cuda.Args = .{};
    a.add(m);
    // equal bits either way; tf_ink2_mix (decode rows) a dependent launch under TF_INKLING2_PDL, mix_rows plain.
    // tf_ink2_mix_cl (ops.cu: __cluster_dims__ 1 x 8) measured 1.4-3.4x faster than tf_ink2_mix up to 12 rows with a
    // query on GB10 (tools/mix_cluster), slower at 16 rows with 3 queries and without a query.
    if (m.rows <= mix_cl_rows and m.query != 0 and k.mix_cluster) {
        if (k.mix_cl_c4608_v2) |f2| if (m.c == 4608) {
            return goDep(k, f2, s, .{ .x = @intCast(m.rows), .y = mix_cl_ctas }, 96, &a);
        };
        return goDep(k, if (k.mix_cl_c4608) |f| (if (m.c == 4608) f else k.mix_cl) else k.mix_cl, s, .{ .x = @intCast(m.rows), .y = mix_cl_ctas }, 512 / mix_cl_ctas, &a);
    }
    if (m.rows <= 16) return goDep(k, k.mix, s, .{ .x = @intCast(m.rows) }, 512, &a);
    try go(k.mix_rows, s, .{ .x = @intCast(m.rows) }, 512, &a);
}

/// out[row, j] = x[row] . w[j] over `c` (bf16 in), `j` outputs a row, bf16 or fp32 out, sigmoid when `sigmoid`.
pub fn rowdot(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, sigmoid: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, out }) |v| a.add(v);
    if (rows > 32 and c % 128 == 0 and k.tiles2) { // prompt rows (> 32), fp32 or bf16 out: preserves r=1..32 0-ULP parity
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(sigmoid), @intFromBool(out_bf16) }) |v| a.add(v);
        return go(k.rowdot_tiles2, s, .{ .x = @intCast((j + 15) / 16), .y = @intCast((rows + 31) / 32) }, 256, &a);
    }
    if (rows > 32 and !out_bf16 and c % 128 == 0) { // prompt rows (> 32): 32 x 16 tiles, the same sums in the same order
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(sigmoid) }) |v| a.add(v);
        return go(k.rowdot_tiles, s, .{ .x = @intCast((rows + 31) / 32), .y = @intCast((j + 15) / 16) }, 256, &a);
    }
    if (rows > 4 and rows <= 16 and j >= 1024) { // wide outputs, 5..16 rows: each weight read once (GB10: 8 rows of wq 99 -> 75 us)
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
        return goDep(k, k.rowdot_rows[@intFromBool(rows > 8)], s, .{ .x = @intCast((j + 7) / 8) }, 256, &a);
    }
    for ([_]i32{ int(j), int(c), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
    if (rows <= 16 and j <= 32 and c % 8 == 0) { // small-J decode/verify: 1 warp/CTA spreads across SMs (0-ULP identical)
        return goDep(k, k.rowdot_w1, s, .{ .x = @intCast(rows), .y = @intCast(j) }, 32, &a);
    }
    try goDep(k, k.rowdot, s, .{ .x = @intCast(rows), .y = @intCast((j + 7) / 8) }, 256, &a);
}

/// Fused 3-in-1 rowdot for global layers (sink + k_proj + v_proj, 0-ULP identical to three ops.rowdot calls).
pub fn rowdotSet3(k: *const Kernels, s: cuda.Stream, rows: usize, c: usize, calls: [3]RowdotCall) !void {
    const total_j = calls[0].j + calls[1].j + calls[2].j;
    if (rows == 0 or total_j == 0) return;
    var a: cuda.Args = .{};
    for (calls) |cl| {
        for ([_]u64{ cl.x, cl.w, cl.out }) |v| a.add(v);
        a.add(int(cl.j));
        a.add(@as(i32, @intFromBool(cl.out_bf16)));
    }
    a.add(int(c));
    try goDep(k, k.rowdot_set3, s, .{ .x = @intCast(rows), .y = @intCast(total_j) }, 32, &a);
}

/// An e4m3 copy of a bf16 [n, k] weight: codes [n, k] and an fp32 scale a row (TF_INKLING2_ATTN_FP8).
pub const Fp8Linear = struct { codes: u64, scale: u64, n: u32, k: u32 };

/// Most rows rowdot8 takes a launch.
pub const fp8_rows_max = 16;
/// Most rows q8_tc (MT=1 for 1..16, MT=2 for 17..32) takes a launch.
pub const q8_tc_rows_max = 32;

/// out[row, j] = scale[j] * (x[row] . codes[j]) for 1..16 rows, bf16 or fp32 out, sigmoid when `sigmoid`; k % 128 == 0.
pub fn rowdot8(k: *const Kernels, s: cuda.Stream, x: u64, w: Fp8Linear, out: u64, rows: usize, out_bf16: bool, sigmoid: bool) !void {
    if (rows == 0 or rows > fp8_rows_max or w.k % 128 != 0) return error.Inkling2Fp8Rows;
    var a: cuda.Args = .{};
    for ([_]u64{ x, w.codes, w.scale, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(w.n), int(w.k), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
    const f: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
    try go(k.rowdot8[f], s, .{ .x = @intCast((w.n + 7) / 8) }, 256, &a);
}

/// Quantize bf16 [n, c] at `w` into e4m3 `codes` [n, c] and fp32 `scale` [n] (amax / 448 a row).
pub fn fp8Rows(k: *const Kernels, s: cuda.Stream, w: u64, codes: u64, scale: u64, n: usize, c: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ w, codes, scale }) |v| a.add(v);
    a.add(int(c));
    try go(k.fp8_rows, s, .{ .x = @intCast(n) }, 256, &a);
}

/// An 8-bit [n, k] weight (TF_INKLING2_DENSE_FP8 / TF_INKLING2_HEAD_FP8, bf16 freed at load): int8 codes [n, k] and
/// an fp32 scale a 128-column group [n, k / 128] (amax / 127). When `q4` is true (TF_INKLING2_DENSE_Q4), asymmetric
/// group-32 INT4: packed uint8 codes [n, k / 2] and __half2 {lo, scale} [n, k / 32]. k % 128 == 0.
pub const Q8Linear = struct { codes: u64, scale: u64, n: u32, k: u32, q4: bool = false };

pub const q8_group = 128;
pub const q4_group = 32;

/// ops.cu's tf_ink2_q8dot_r{R}_c{NC} launches: R rows a block row, NC outputs a warp.
const q8_launches = [_][2]u32{ .{ 1, 1 }, .{ 1, 2 }, .{ 2, 1 }, .{ 2, 2 }, .{ 4, 1 }, .{ 4, 2 }, .{ 8, 2 }, .{ 16, 2 } };

/// The launch q8dot takes for `rows` (1..16) of `w` (an index into q8_launches), measured on GB10: a narrow weight
/// (under 1024 outputs) runs a block row a row (its grid is too small otherwise); a wide one that the L2 holds 1, 2 or
/// 4 rows a block row at 2 outputs a warp; a weight past the L2 (the head) every row in one block row. Every launch
/// gives a row the same bits (q8Rows' sums do not depend on R, NC or the grid).
fn q8Launch(w: Q8Linear, rows: usize) usize {
    const bytes = @as(usize, w.n) * w.k;
    if (w.n < 1024) return if (rows <= 4) 0 else if (rows <= 8) 1 else 3;
    if (bytes > 16 << 20) return switch (rows) {
        1 => 0,
        2 => 2,
        3, 4 => 4,
        5...8 => 6,
        else => 7,
    };
    return if (rows == 1) 0 else if (rows == 2) 2 else 5;
}

/// out[row, j] = x[row] . (codes[j] * scale[j, group]) for 1..16 rows, bf16 or fp32 out, sigmoid when `sigmoid`.
/// One row of up to 5 Q8 projections over the same C in one launch: tf_ink2_q8dot_r1_c1's bits for each (its warps
/// and sums), from one grid instead of a launch each. One row only: at 2 or more rows the separate launches' tuned
/// row blocks read each weight once and win (tools/q8_set: 1 row 17 us a layer faster, 2 rows 96 us slower).
pub fn q8dotSet(k: *const Kernels, s: cuda.Stream, calls: []const Q8Call) !void {
    if (calls.len == 0 or calls.len > 5) return error.Inkling2Fp8Rows;
    var m: Q8Set = .{ .n = @intCast(calls.len), .rows = 1, .c = @intCast(calls[0].w.k) };
    var blocks: u32 = 0;
    for (calls, 0..) |c, i| {
        if (c.w.q4) return error.Inkling2Fp8Rows; // tf_ink2_q8dot_set reads int8 [N, K]; Q4 codes are [N, K/2]
        if (c.w.k != calls[0].w.k or c.w.k % q8_group != 0) return error.Inkling2Fp8Rows;
        m.x[i] = c.x;
        m.w[i] = c.w.codes;
        m.scale[i] = c.w.scale;
        m.out[i] = c.out;
        m.j[i] = @intCast(c.w.n);
        m.out_bf16[i] = @intFromBool(c.out_bf16);
        m.start[i] = @intCast(blocks);
        blocks += (c.w.n + 7) / 8;
    }
    m.start[calls.len] = @intCast(blocks);
    var a: cuda.Args = .{};
    a.add(m);
    try goDep(k, k.q8dot_set, s, .{ .x = blocks, .y = 1 }, 256, &a);
}

/// 1..32 rows of up to 5 Q8 projections over the same C in one Tensor Core grid (TF_INKLING2_Q8_TC).
pub fn q8TcSet(k: *const Kernels, s: cuda.Stream, rows: usize, calls: []const Q8Call) !void {
    if (rows == 0 or rows > q8_tc_rows_max or calls.len == 0 or calls.len > 5) return error.Inkling2Fp8Rows;
    var m: Q8Set = .{ .n = @intCast(calls.len), .rows = @intCast(rows), .c = @intCast(calls[0].w.k) };
    var blocks: u32 = 0;
    for (calls, 0..) |c, i| {
        if (c.w.k != calls[0].w.k or c.w.k % q8_group != 0) return error.Inkling2Fp8Rows;
        m.x[i] = c.x;
        m.w[i] = c.w.codes;
        m.scale[i] = c.w.scale;
        m.out[i] = c.out;
        m.j[i] = @intCast(c.w.n);
        m.out_bf16[i] = @intFromBool(c.out_bf16);
        m.is_q4[i] = @intFromBool(c.w.q4);
        m.start[i] = @intCast(blocks);
        blocks += (c.w.n + 15) / 16;
    }
    m.start[calls.len] = @intCast(blocks);
    var a: cuda.Args = .{};
    a.add(m);
    try goDep(k, k.q8_tc_set[@intFromBool(rows > 16)], s, .{ .x = blocks, .y = 1 }, 256, &a);
}

/// Fused Q8 Tensor Core FP32 GEMM + logit softcap (tanh(x / cap) * cap) for 1..32 rows (eliminates tf_ink2_softcap).
pub fn q8dotCap(k: *const Kernels, s: cuda.Stream, x: u64, w: Q8Linear, out: u64, rows: usize, cap: f32) !void {
    if (w.q4 or rows == 0 or rows > q8_tc_rows_max or w.k % q8_group != 0) return error.Inkling2Fp8Rows;
    var a: cuda.Args = .{};
    for ([_]u64{ x, w.codes, w.scale, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(w.n), int(w.k) }) |v| a.add(v);
    a.add(cap);
    try goDep(k, k.q8_tc_f32_cap[@intFromBool(rows > 16)], s, .{ .x = @intCast((w.n + 15) / 16), .y = 1 }, 256, &a);
}

pub fn top1PartsCount(n: usize) usize {
    return (n + 15) / 16;
}

pub fn top1PartIdsOff(rows: usize, n: usize) usize {
    return std.mem.alignForward(usize, rows * top1PartsCount(n) * 4, 256);
}

/// Borrowed pointers to the resident DSpark group-128 symmetric INT4 copy of this rank's Q8 head.
pub const HeadQ4 = struct {
    codes: u64,
    scale: u64,
    n: usize,
    k: usize,
};

pub const head_screen_max_cands: usize = 4096;
pub const head_screen_max_ng: usize = 64;
const head_screen_off_max_lb: usize = q8_tc_rows_max * head_screen_max_ng * 4; // 8,192 B
const head_screen_off_cnt: usize = head_screen_off_max_lb + 256; // 8,448 B
const head_screen_off_ovf: usize = head_screen_off_cnt + 256; // 8,704 B
const head_screen_off_cids: usize = head_screen_off_ovf + 256; // 8,960 B
pub const head_screen_bytes: usize = head_screen_off_cids + q8_tc_rows_max * head_screen_max_cands * 4; // 533,248 B (~521 KiB)

/// Greedy-only lm_head Q4-screen + bit-exact Q8-rescore into the same `(part_vals, part_ids)` layout in `buf`
/// as `q8dotTop1Cap` (so `top1Parts` and CUDA graph capture stay unchanged). Falls back automatically on GPU
/// to full `q8TcCore` if any row exceeds 4096 candidates or encounters non-finite values.
pub fn q4HeadScreenTop1Cap(
    k: *const Kernels,
    s: cuda.Stream,
    x: u64,
    w8: Q8Linear,
    w4: HeadQ4,
    buf: u64,
    screen_buf: u64,
    rows: usize,
    real: usize,
    base: usize,
    cap: f32,
) !void {
    if (w8.q4 or rows == 0 or rows > q8_tc_rows_max or w8.k % q8_group != 0 or w8.k / q8_group > head_screen_max_ng or w4.n != w8.n or w4.k != w8.k or cap <= 0.0) {
        return error.Inkling2Fp8Rows;
    }
    const n_blocks = top1PartsCount(w8.n);
    const rescore_blocks = @min(@as(usize, 256), n_blocks);
    const part_ids = buf + top1PartIdsOff(rows, w8.n);
    const nx = screen_buf;
    const max_lb = screen_buf + head_screen_off_max_lb;
    const cand_cnt = screen_buf + head_screen_off_cnt;
    const overflow = screen_buf + head_screen_off_ovf;
    const cand_ids = screen_buf + head_screen_off_cids;
    const m2 = @intFromBool(rows > 16);

    var a0: cuda.Args = .{};
    for ([_]u64{ x, nx, max_lb, cand_cnt, overflow }) |v| a0.add(v);
    for ([_]i32{ int(rows), int(w8.k) }) |v| a0.add(v);
    try goDep(k, k.head_xnorm, s, .{ .x = @intCast(rows), .y = 1 }, 256, &a0);

    var a1: cuda.Args = .{};
    for ([_]u64{ x, w4.codes, w4.scale, nx, buf, max_lb, overflow }) |v| a1.add(v);
    for ([_]i32{ int(rows), int(w8.n), int(w8.k), int(real) }) |v| a1.add(v);
    try goDep(k, k.q4_head_screen[m2], s, .{ .x = @intCast(n_blocks), .y = 1 }, 256, &a1);

    var a2: cuda.Args = .{};
    for ([_]u64{ buf, max_lb, cand_cnt, overflow, cand_ids }) |v| a2.add(v);
    for ([_]i32{ int(rows), int(w8.n), int(real) }) |v| a2.add(v);
    a2.add(cap);
    try goDep(k, k.q4_head_select, s, .{ .x = 16, .y = @intCast(rows) }, 256, &a2);

    var a3: cuda.Args = .{};
    for ([_]u64{ x, w8.codes, w8.scale, cand_ids, cand_cnt, overflow, buf, part_ids }) |v| a3.add(v);
    for ([_]i32{ int(rows), int(w8.k) }) |v| a3.add(v);
    a3.add(@as(u32, @intCast(base)));
    a3.add(cap);
    a3.add(int(n_blocks));
    try goDep(k, k.q8_head_rescore, s, .{ .x = @intCast(rescore_blocks), .y = @intCast(rows) }, 256, &a3);

    var a4: cuda.Args = .{};
    for ([_]u64{ x, w8.codes, w8.scale, overflow, buf, part_ids }) |v| a4.add(v);
    for ([_]i32{ int(rows), int(w8.n), int(w8.k), int(real) }) |v| a4.add(v);
    a4.add(@as(u32, @intCast(base)));
    a4.add(cap);
    a4.add(int(rescore_blocks));
    try goDep(k, k.q8_head_fallback[m2], s, .{ .x = @intCast(n_blocks), .y = 1 }, 256, &a4);
}

/// Fused Q8 TC lm_head + softcap + per-16-column-CTA greedy top-1 (writes partial vals/ids into `buf`).
pub fn q8dotTop1Cap(k: *const Kernels, s: cuda.Stream, x: u64, w: Q8Linear, buf: u64, rows: usize, real: usize, base: usize, cap: f32) !void {
    if (w.q4 or rows == 0 or rows > q8_tc_rows_max or w.k % q8_group != 0) return error.Inkling2Fp8Rows;
    const part_ids = buf + top1PartIdsOff(rows, w.n);
    var a: cuda.Args = .{};
    for ([_]u64{ x, w.codes, w.scale, buf, part_ids }) |v| a.add(v);
    for ([_]i32{ int(rows), int(w.n), int(w.k), int(real) }) |v| a.add(v);
    a.add(@as(u32, @intCast(base)));
    a.add(cap);
    try goDep(k, k.q8_tc_top1_cap[@intFromBool(rows > 16)], s, .{ .x = @intCast(top1PartsCount(w.n)), .y = 1 }, 256, &a);
}

/// Reduce per-CTA greedy top-1 partials (written by q8dotTop1Cap into `buf`) to final (val, id) per row.
pub fn top1Parts(k: *const Kernels, s: cuda.Stream, buf: u64, rows: usize, n: usize, val: u64, id: u64) !void {
    const n_blocks = top1PartsCount(n);
    const part_ids = buf + top1PartIdsOff(rows, n);
    var a: cuda.Args = .{};
    a.add(buf);
    a.add(part_ids);
    a.add(int(n_blocks));
    a.add(val);
    a.add(id);
    try go(k.top1_parts, s, .{ .x = @intCast(rows) }, 1024, &a);
}

pub fn q8dot(k: *const Kernels, s: cuda.Stream, x: u64, w: Q8Linear, out: u64, rows: usize, out_bf16: bool, sigmoid: bool) !void {
    const max_r: usize = if (k.q8_tc and !sigmoid) q8_tc_rows_max else fp8_rows_max;
    if (rows == 0 or rows > max_r or w.k % q8_group != 0) return error.Inkling2Fp8Rows;
    if (w.q4) {
        if (sigmoid or !k.q8_tc) return error.Inkling2Fp8Rows;
        var a: cuda.Args = .{};
        for ([_]u64{ x, w.codes, w.scale, out }) |v| a.add(v);
        for ([_]i32{ int(rows), int(w.n), int(w.k) }) |v| a.add(v);
        const f = if (out_bf16) k.q4a32_tc_bf16[@intFromBool(rows > 16)] else k.q4a32_tc_f32[@intFromBool(rows > 16)];
        return goDep(k, f, s, .{ .x = @intCast((w.n + 15) / 16), .y = 1 }, 256, &a);
    }
    if (k.q8_tc and !sigmoid) {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w.codes, w.scale, out }) |v| a.add(v);
        for ([_]i32{ int(rows), int(w.n), int(w.k) }) |v| a.add(v);
        const f = if (out_bf16) k.q8_tc_bf16[@intFromBool(rows > 16)] else k.q8_tc_f32[@intFromBool(rows > 16)];
        return goDep(k, f, s, .{ .x = @intCast((w.n + 15) / 16), .y = 1 }, 256, &a);
    }
    const i = q8Launch(w, rows);
    const r: usize = q8_launches[i][0];
    const nc: usize = q8_launches[i][1];
    var a: cuda.Args = .{};
    for ([_]u64{ x, w.codes, w.scale, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(w.n), int(w.k), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
    // TF_INKLING2_Q8_FIXED: the head-sized launches with every row in one block row take the kernel of their row count
    var f = if (k.q8_fixed) |q| (if (r == 8 and nc == 2 and rows >= 5 and rows <= 8) q[rows - 5] else if (r == 16 and nc == 2 and rows >= 9) q[4 + rows - 9] else k.q8dot[i]) else k.q8dot[i];
    // TF_INKLING2_Q8_DENSE_X: the mid-size weights' r4_c2 at 4 rows and more
    if (k.q8_dense_x) |dx| if (r == 4 and nc == 2 and rows >= 4) {
        f = dx;
    };
    try goDep(k, f, s, .{ .x = @intCast((w.n + 8 * nc - 1) / (8 * nc)), .y = @intCast((rows + r - 1) / r) }, 256, &a);
}

/// Quantize bf16 [n, c] at `w` into int8 `codes` [n, c] and fp32 `scale` [n, c / 128] (amax / 127 a group).
pub fn q8Rows(k: *const Kernels, s: cuda.Stream, w: u64, codes: u64, scale: u64, n: usize, c: usize) !void {
    if (c % q8_group != 0) return error.Inkling2Fp8Rows;
    var a: cuda.Args = .{};
    for ([_]u64{ w, codes, scale }) |v| a.add(v);
    a.add(int(c));
    try go(k.q8_rows, s, .{ .x = @intCast(n) }, 256, &a);
}

/// Quantize bf16 [n, c] at `w` into asym group-32 INT4 `codes` [n, c / 2] and `__half2` `ms` [n, c / 32].
pub fn q4a32Rows(k: *const Kernels, s: cuda.Stream, w: u64, codes: u64, ms: u64, n: usize, c: usize) !void {
    if (c % q8_group != 0) return error.Inkling2Fp8Rows;
    const ng = c / q4_group;
    var a: cuda.Args = .{};
    for ([_]u64{ w, codes, ms }) |v| a.add(v);
    a.add(int(n));
    a.add(int(c));
    try go(k.q4a32_rows, s, .{ .x = @intCast((n * ng + 7) / 8) }, 256, &a);
}

/// `w` as bf16 [n, k] at `out` (code * scale, rounded once): a prompt GEMM's weight.
pub fn q8Expand(k: *const Kernels, s: cuda.Stream, w: Q8Linear, out: u64) !void {
    const vecs: i64 = @intCast(@as(usize, w.n) * w.k / 16);
    var a: cuda.Args = .{};
    for ([_]u64{ w.codes, w.scale, out }) |v| a.add(v);
    a.add(vecs);
    try go(if (w.q4) k.q4a32_expand else k.q8_expand, s, .{ .x = @intCast(@divTrunc(vecs + 255, 256)) }, 256, &a);
}

/// Quantize bf16 [rows, c] -> E4M3 [rows, c] + Blackwell 128x4 swizzled UE8M0 scales (TF_INKLING2_PREFILL_MXFP8).
pub fn bf16ToMxfp8(k: *const Kernels, s: cuda.Stream, x: u64, out: u64, sc: u64, rows: usize, c: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, out, sc }) |v| a.add(v);
    a.add(int(rows));
    a.add(int(c));
    try go(k.bf16_to_mxfp8, s, .{ .x = @intCast((rows * c + 255) / 256) }, 256, &a);
}

/// Expand Q8 (or Q4a32) weight [n, k] directly -> E4M3 [n, k] + Blackwell 128x4 swizzled UE8M0 scales.
pub fn q8ToMxfp8(k: *const Kernels, s: cuda.Stream, w: Q8Linear, out: u64, sc: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ w.codes, w.scale, out, sc }) |v| a.add(v);
    a.add(int(w.n));
    a.add(int(w.k));
    try go(if (w.q4) k.q4a32_to_mxfp8 else k.q8_to_mxfp8, s, .{ .x = @intCast((@as(usize, w.n) * w.k + 255) / 256) }, 256, &a);
}

/// The router's picks and weights from fp32 sigmoid scores [rows, experts] and the selection bias.
pub fn topk(k: *const Kernels, s: cuda.Stream, scores: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32) !void {
    if (experts > 512 * 8 or top > 32) return error.Inkling2RouterShape;
    var a: cuda.Args = .{};
    for ([_]u64{ scores, bias, pick, wts }) |v| a.add(v);
    a.add(int(experts));
    a.add(int(top));
    a.add(scale);
    try go(k.topk, s, .{ .x = @intCast(rows) }, 512, &a);
}

/// topk with sigmoid applied to raw pre-sigmoid fp32 router logits [rows, experts] (after cuBLASLt router GEMM).
pub fn topkSig(k: *const Kernels, s: cuda.Stream, logits: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32) !void {
    if (experts > 512 * 8 or top > 32) return error.Inkling2RouterShape;
    var a: cuda.Args = .{};
    for ([_]u64{ logits, bias, pick, wts }) |v| a.add(v);
    a.add(int(experts));
    a.add(int(top));
    a.add(scale);
    try go(k.topk_sig, s, .{ .x = @intCast(rows) }, 512, &a);
}

/// The most experts and picks tf_ink2_route takes (32 lanes of 16 scores; a pick a lane).
pub const route_experts = 512;
pub const route_top = 32;

/// Whether `rows` rows' router takes the fused launch: rows <= 32 (preserves r=1..32 0-ULP parity).
pub fn routes(k: *const Kernels, rows: usize, experts: usize, c: usize, top: usize) bool {
    const tiled = rows > 32 and c % 128 == 0;
    const wide = rows > 4 and rows <= 16 and experts >= 1024;
    return k.route_fused and rows > 0 and !tiled and !wide and experts <= route_experts and top <= route_top;
}

/// The router in one launch: rowdot's sigmoid scores [rows, experts] (the same bits), then topk's picks and weights
/// (the same bits) from the last block of each row group. `done`: a zeroed u32 per row group, left zero by the kernel.
pub fn route(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, scores: u64, bias: u64, pick: u64, wts: u64, done: u64, rows: usize, experts: usize, c: usize, top: usize, scale: f32) !void {
    if (!routes(k, rows, experts, c, top)) return error.Inkling2RouterShape;
    if (k.route_batch) |rb| if (rows >= 5 and rows <= 32 and c % 256 == 0 and x % 16 == 0 and w % 16 == 0) {
        const use_r8 = rows >= 9;
        const br: usize = if (use_r8) 8 else 4;
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, scores }) |v| a.add(v);
        a.add(int(rows));
        a.add(int(experts));
        a.add(int(c));
        for ([_]u64{ bias, pick, wts }) |v| a.add(v);
        a.add(int(top));
        a.add(scale);
        a.add(done);
        return goDep(k, rb[@intFromBool(use_r8)], s, .{ .x = @intCast((experts + 7) / 8), .y = @intCast((rows + br - 1) / br) }, 256, &a);
    };
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, scores }) |v| a.add(v);
    a.add(int(experts));
    a.add(int(c));
    for ([_]u64{ bias, pick, wts }) |v| a.add(v);
    a.add(int(top));
    a.add(scale);
    a.add(done);
    const gy: u32 = @intCast((experts + 7) / 8);
    if (rows == 1) {
        if (k.route_v2) |rv2| {
            return goDep(k, rv2, s, .{ .x = 1, .y = @intCast((experts + 3) / 4) }, 128, &a);
        }
        return goDep(k, k.route, s, .{ .x = 1, .y = gy }, 256, &a);
    }
    a.add(int(rows));
    if (rows <= 16) {
        return goDep(k, k.route_m4, s, .{ .x = @intCast((rows + 3) / 4), .y = gy }, 256, &a);
    }
    try goDep(k, k.route_m8, s, .{ .x = @intCast((rows + 7) / 8), .y = gy }, 256, &a);
}

/// A short convolution over each of `streams` streams' rows, their states carried (ops.cu's tf_ink2_conv).
pub fn conv(k: *const Kernels, s: cuda.Stream, c: ConvArgs, streams: usize) !void {
    var a: cuda.Args = .{};
    a.add(c);
    // a stream's rows in blocks of 32 (blocks past a stream's rows return at once)
    const z: u32 = @intCast(std.math.divCeil(i32, c.rows, 32) catch unreachable);
    if (c.rows >= 128 and c.c >= 1536 and c.parts == 1 and c.dyn == 0 and c.hist == 0 and @rem(c.c, 8) == 0 and @rem(c.state_stride, 4) == 0 and
        c.x % 16 == 0 and c.state % 16 == 0 and c.w % 16 == 0 and c.base % 16 == 0 and c.resid % 16 == 0 and c.out % 16 == 0)
    {
        const gx: u32 = @intCast(std.math.divCeil(i32, @divExact(c.c, 8), 192) catch unreachable);
        const gz: u32 = @intCast(std.math.divCeil(i32, c.rows, 128) catch unreachable);
        return go(k.conv_vec8, s, .{ .x = gx, .y = @intCast(streams), .z = gz }, 192, &a);
    }
    try goDep(k, k.conv, s, .{ .x = @intCast(std.math.divCeil(i32, c.c, 128) catch unreachable), .y = @intCast(streams), .z = z }, 128, &a);
}

/// TP4 SP prefill multi-slice uint4 static-tap short convolution with +3 causal overlap halo and optional column slicing.
pub fn convVec8Sp(k: *const Kernels, s: cuda.Stream, c: ConvSpArgs) !void {
    if (c.q_stride <= 0 or c.q_last <= 0 or c.num_slices <= 0 or c.cols <= 0 or
        @rem(c.c, 8) != 0 or @rem(c.col0, 8) != 0 or @rem(c.cols, 8) != 0) return error.Inkling2SplitWidth;
    const max_rows = if (c.num_slices > 1) @max(c.q_stride, c.q_last) else c.q_last;
    var a: cuda.Args = .{};
    a.add(c);
    const gx: u32 = @intCast(std.math.divCeil(i32, @divExact(c.cols, 8), 192) catch unreachable);
    const gz: u32 = @intCast(std.math.divCeil(i32, max_rows, 32) catch unreachable);
    try go(k.conv_vec8_sp, s, .{ .x = gx, .y = @intCast(c.num_slices), .z = gz }, 192, &a);
}

/// ops.cu's RewindSite: a conv site's slot-0 state, byte offsets of its rows in a hist and in a slot's backup, its C.
pub const RewindSite = extern struct { state: u64, hist: i64, backup: i64, c: i32, pad: i32 = 0 };

/// A slot's last window keeps `n` rows: every site's state from its backup (`backup`: the slot's) and `hist` rows.
pub fn rewind(k: *const Kernels, s: cuda.Stream, sites: u64, n_sites: usize, widest: usize, backup: u64, hist: u64, slot: usize, row0: usize, n: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ sites, backup, hist }) |v| a.add(v);
    for ([_]i32{ int(slot), int(row0), int(n) }) |v| a.add(v);
    try go(k.rewind, s, .{ .x = @intCast((widest + 127) / 128), .y = @intCast(n_sites) }, 128, &a);
}

/// `bytes` of a static weight at `ptr` into L2 (tf_ink2_l2_prefetch, TF_INKLING2_L2_PREFETCH): a plain launch of 16 KiB
/// bulk prefetches a thread, `bytes` rounded down to 16 (hints: no kernel's bits change).
pub fn l2Prefetch(k: *const Kernels, s: cuda.Stream, ptr: u64, bytes: usize) !void {
    if (bytes < 16 or ptr % 16 != 0) return;
    var a: cuda.Args = .{};
    a.add(ptr);
    a.add(@as(i64, @intCast(bytes)));
    const threads: usize = 256;
    const blocks = @max(1, @min(8, std.math.divCeil(usize, bytes, threads * 16384) catch unreachable));
    try go(k.l2_prefetch, s, .{ .x = @intCast(blocks) }, @intCast(threads), &a);
}

/// tanh(x / cap) * cap over `n` fp32 logits in place.
pub fn softcap(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, cap: f32) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(n)));
    a.add(cap);
    try go(k.softcap, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
}

/// Each of `rows` fp32 rows (`stride` apart): its largest value among the first `n` (lowest id on ties), id + `base`.
pub fn top1(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, base: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(int(base));
    a.add(val);
    a.add(id);
    try go(k.top1, s, .{ .x = @intCast(rows) }, 1024, &a);
}

/// One fp32 row's keyed Gumbel race at position `pos` (sample.cu's keys, ids `base` + i): best score and id.
pub fn race1(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, base: usize, seed: u64, inv_t: f32, pos: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(int(n));
    a.add(int(base));
    a.add(seed);
    a.add(inv_t);
    a.add(@as(u32, @intCast(pos)));
    a.add(val);
    a.add(id);
    try go(k.race1, s, .{ .x = 1 }, 1024, &a);
}

/// `rows` fp32 rows into bf16 rows of `out` at column `col0`: `n` columns rounded, the rest of `width` set to -inf.
pub fn tobf(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, out: u64, out_stride: usize, col0: usize, width: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(out);
    a.add(@as(i64, @intCast(out_stride)));
    a.add(@as(i64, @intCast(col0)));
    a.add(int(width));
    try go(k.tobf, s, .{ .x = @intCast((width + 255) / 256), .y = @intCast(rows) }, 256, &a);
}

/// Whether `c` columns split into `world` slices the ordered exchange's kernels move whole (8 columns at a time).
pub fn splits(c: usize, world: usize) bool {
    return world > 1 and c % (world * 8) == 0;
}

fn spread(elems: usize) u32 {
    return @intCast(@max(1, @min((elems + 255) / 256, 48 * 16)));
}

/// sumRound with a signed `stride` (elements; part r at x + r * stride): TF_INKLING2_ROW_REDUCE's own and received rows.
pub fn sumRoundAt(k: *const Kernels, s: cuda.Stream, x: u64, stride: i64, parts: usize, count: usize, out: u64) !void {
    if (count % 4 != 0 or @mod(stride, 4) != 0) return error.Inkling2SplitWidth;
    var a: cuda.Args = .{};
    for ([_]u64{ x, out }) |v| a.add(v);
    a.add(@as(i64, @divExact(stride, 4)));
    a.add(int(parts));
    a.add(@as(i64, @intCast(count / 4)));
    try go(k.sum_round, s, .{ .x = spread(count / 4) }, 256, &a);
}

/// fp32 [rows][c] at `x` into [world][rows][c / world] at `out` (column slice p of every row at slice p).
pub fn splitCols(k: *const Kernels, s: cuda.Stream, x: u64, out: u64, rows: usize, c: usize, world: usize) !void {
    if (!splits(c, world)) return error.Inkling2SplitWidth;
    var a: cuda.Args = .{};
    for ([_]u64{ x, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(c), int(world) }) |v| a.add(v);
    try go(k.split_cols, s, .{ .x = spread(rows * c / 4) }, 256, &a);
}

/// `parts` fp32 slices of `count` elements (`stride` apart) at `x`, added in rank order and rounded to bf16 at `out`.
pub fn sumRound(k: *const Kernels, s: cuda.Stream, x: u64, stride: usize, parts: usize, count: usize, out: u64) !void {
    if (count % 4 != 0 or stride % 4 != 0) return error.Inkling2SplitWidth;
    var a: cuda.Args = .{};
    for ([_]u64{ x, out }) |v| a.add(v);
    a.add(@as(i64, @intCast(stride / 4)));
    a.add(int(parts));
    a.add(@as(i64, @intCast(count / 4)));
    try go(k.sum_round, s, .{ .x = spread(count / 4) }, 256, &a);
}

/// bf16 [world][rows][c / world] at `x` back into [rows][c] at `out`.
pub fn joinCols(k: *const Kernels, s: cuda.Stream, x: u64, out: u64, rows: usize, c: usize, world: usize) !void {
    if (!splits(c, world)) return error.Inkling2SplitWidth;
    var a: cuda.Args = .{};
    for ([_]u64{ x, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(c), int(world) }) |v| a.add(v);
    try go(k.join_cols, s, .{ .x = spread(rows * c / 8) }, 256, &a);
}

/// ops.cu's Ink2Words: a link step's header and ids, passed by value.
pub const Words = extern struct { w: [96]u32 };

/// The first `n` of `words` to `dst` on the stream (no host buffer to keep alive).
pub fn putWords(k: *const Kernels, s: cuda.Stream, dst: u64, n: usize, words: Words) !void {
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(int(n));
    a.add(words);
    try go(k.put_words, s, .{ .x = 1 }, 128, &a);
}

test "ops: the argument structs keep ops.cu's layouts" {
    try std.testing.expectEqual(@as(usize, 8 * 8 + 8 + 8 + 3 * 8 + 8 + 6 * 4), @sizeOf(MixArgs));
    try std.testing.expectEqual(@as(usize, 9 * 8 + 2 * 8 + 7 * 4 + 4), @sizeOf(ConvArgs));
    try std.testing.expectEqual(@as(usize, 6 * 8 + 10 * 4), @sizeOf(ConvSpArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(RewindSite));
}

test "ops: q8dotSet and q8dot refuse Q4 weights when Q8_TC is off" {
    var k: Kernels = undefined;
    k.q8_tc = false;
    const s: cuda.Stream = undefined;
    const q4w: Q8Linear = .{ .codes = 0x1000, .scale = 0x2000, .n = 1536, .k = 4608, .q4 = true };
    const calls = [_]Q8Call{.{ .x = 0x3000, .w = q4w, .out = 0x4000, .out_bf16 = true }};
    try std.testing.expectError(error.Inkling2Fp8Rows, q8dotSet(&k, s, &calls));
    try std.testing.expectError(error.Inkling2Fp8Rows, q8dot(&k, s, 0x3000, q4w, 0x4000, 1, true, false));
    try std.testing.expectError(error.Inkling2Fp8Rows, q8dotCap(&k, s, 0x3000, q4w, 0x4000, 1, 30.0));
    try std.testing.expectError(error.Inkling2Fp8Rows, q8dotTop1Cap(&k, s, 0x3000, q4w, 0x4000, 1, 1536, 0, 30.0));
}

test "ops: routes() accepts rows 1..32 for C=4608, E=384, K=8 and rejects rows > 32" {
    var k: Kernels = undefined;
    k.route_fused = true;
    k.route_batch = .{ .{ .d = undefined, .handle = null }, .{ .d = undefined, .handle = null } };
    try std.testing.expect(routes(&k, 1, 384, 4608, 8));
    try std.testing.expect(routes(&k, 5, 384, 4608, 8));
    try std.testing.expect(routes(&k, 16, 384, 4608, 8));
    try std.testing.expect(routes(&k, 32, 384, 4608, 8));
    try std.testing.expect(!routes(&k, 33, 384, 4608, 8));
    k.route_batch = null;
    try std.testing.expect(routes(&k, 32, 384, 4608, 8));
    try std.testing.expect(!routes(&k, 33, 384, 4608, 8));
}

test "ops: q4HeadScreenTop1Cap validates dims/bounds and launches 5-kernel pipeline on fake driver" {
    const Fake = struct {
        var ids: [8]usize = @splat(0);
        var gx: [8]u32 = @splat(0);
        var gy: [8]u32 = @splat(0);
        var count: usize = 0;
        fn launch(f: cuda.abi.Function, x: c_uint, y: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
            if (count < ids.len) {
                ids[count] = @intFromPtr(f);
                gx[count] = x;
                gy[count] = y;
            }
            count += 1;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const fun = struct {
        fn of(drv: *const cuda.Driver, i: usize) cuda.Function {
            return .{ .d = drv, .handle = @ptrFromInt(i) };
        }
    };
    var k: Kernels = undefined;
    k.pdl = false;
    k.head_xnorm = fun.of(&d, 101);
    k.q4_head_screen = .{ fun.of(&d, 102), fun.of(&d, 103) };
    k.q4_head_select = fun.of(&d, 104);
    k.q8_head_rescore = fun.of(&d, 105);
    k.q8_head_fallback = .{ fun.of(&d, 106), fun.of(&d, 107) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const w8: Q8Linear = .{ .codes = 0x1000, .scale = 0x2000, .n = 50176, .k = 4608, .q4 = false };
    const w4: HeadQ4 = .{ .codes = 0x3000, .scale = 0x4000, .n = 50176, .k = 4608 };

    try std.testing.expectEqual(@as(usize, 533248), head_screen_bytes);
    // Reject invalid rows, mismatched dims, non-positive cap, or Q4 target weight
    try std.testing.expectError(error.Inkling2Fp8Rows, q4HeadScreenTop1Cap(&k, s, 0x5000, w8, w4, 0x6000, 0x7000, 0, 50111, 0, 30.0));
    try std.testing.expectError(error.Inkling2Fp8Rows, q4HeadScreenTop1Cap(&k, s, 0x5000, w8, w4, 0x6000, 0x7000, 33, 50111, 0, 30.0));
    try std.testing.expectError(error.Inkling2Fp8Rows, q4HeadScreenTop1Cap(&k, s, 0x5000, w8, w4, 0x6000, 0x7000, 4, 50111, 0, 0.0));
    try std.testing.expectError(error.Inkling2Fp8Rows, q4HeadScreenTop1Cap(&k, s, 0x5000, w8, .{ .codes = 1, .scale = 2, .n = 1024, .k = 4608 }, 0x6000, 0x7000, 4, 50111, 0, 30.0));

    // rows = 8 -> m1 kernels (102, 106)
    Fake.count = 0;
    try q4HeadScreenTop1Cap(&k, s, 0x5000, w8, w4, 0x6000, 0x7000, 8, 50111, 100000, 30.0);
    try std.testing.expectEqual(@as(usize, 5), Fake.count);
    try std.testing.expectEqual([5]usize{ 101, 102, 104, 105, 106 }, Fake.ids[0..5].*);
    try std.testing.expectEqual([5]u32{ 8, 3136, 16, 256, 3136 }, Fake.gx[0..5].*);
    try std.testing.expectEqual([5]u32{ 1, 1, 8, 8, 1 }, Fake.gy[0..5].*);

    // rows = 24 -> m2 kernels (103, 107)
    Fake.count = 0;
    try q4HeadScreenTop1Cap(&k, s, 0x5000, w8, w4, 0x6000, 0x7000, 24, 50111, 100000, 30.0);
    try std.testing.expectEqual(@as(usize, 5), Fake.count);
    try std.testing.expectEqual([5]usize{ 101, 103, 104, 105, 107 }, Fake.ids[0..5].*);
    try std.testing.expectEqual([5]u32{ 24, 3136, 16, 256, 3136 }, Fake.gx[0..5].*);
    try std.testing.expectEqual([5]u32{ 1, 1, 24, 24, 1 }, Fake.gy[0..5].*);
}
