//! Inkling 2 Mini's routed experts: stored NVFP4/MXFP8 codes, bf16 activations and fp32 routing.
const std = @import("std");
const cuda = @import("cuda");
const experts = @import("experts.zig");
const core = @import("core");

pub const Format = enum(i32) { nvfp4 = 0, mxfp8 = 1 };
pub const max_slots = 32;
pub const max_prompt_rows = 16384;
const max_experts = 512;

pub const Projection = struct {
    codes: u64,
    scales: u64,
    amax: u64 = 0,
    denominator: u64 = 0,
    n: u32,
    k: u32,
};

/// One physical layer. Loop visits share these device pointers.
pub const Layer = struct {
    format: Format,
    experts: u32,
    w13: Projection,
    w2: Projection,
};

pub const Weight = extern struct {
    codes: u64,
    scales: u64,
    amax: u64,
    denominator: u64,
    experts: i64,
    n: i64,
    k: i64,
    group: i32,
    format: i32,
    row0: i32,
    row_step: i32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    plan: cuda.Function,
    decode: cuda.Function,
    prompt: cuda.Function,
    act: cuda.Function,
    combine: cuda.Function,
    combine_f32: cuda.Function,
    combine_bf16_vec8: cuda.Function,
    // Blackwell sm_121a fused NVFP4 & MXFP8 decode / verify kernels (Patch 0087 + Wave 2A)
    fast_sm121: bool = false,
    w13_act_r1: cuda.Function,
    w2_comb_r1: cuda.Function,
    w2_comb_r1_k576: cuda.Function,
    w13_act_grp: cuda.Function,
    w2_grp: cuda.Function,
    w2_grp_k576: cuda.Function,
    mxfp8_w13_act_r1: cuda.Function,
    mxfp8_w2_comb_r1: cuda.Function,
    mxfp8_w2_comb_r1_k576: cuda.Function,
    mxfp8_w13_act_grp: cuda.Function,
    mxfp8_w2_grp: cuda.Function,
    mxfp8_w2_grp_k576: cuda.Function,
    // Lossless BF16-activation NVFP4 BM=64/128 decode-verify kernels (rows > 32, decode; r <= 32 stays 0-ULP unchanged)
    nvfp4_w13_bm64_act: cuda.Function,
    nvfp4_w13_bm128_act: cuda.Function,
    nvfp4_w2_bm64_k576: cuda.Function,
    nvfp4_w2_bm128_k576: cuda.Function,
    // Lossless BF16-activation MXFP8 BM=128 (<= 8192 & wide decode-verify) & persistent sub3 (> 8192 prefill) kernels
    mxfp8_w13_bm128_act: cuda.Function,
    mxfp8_w2_bm128_k576: cuda.Function,
    mxfp8_w13_sub3_persist: cuda.Function,
    mxfp8_w2_sub3_persist: cuda.Function,
    resident: usize,
    tc: ?Tc = null, // TF_INKLING2_PREFILL_TC=1: listed prompt groups on the block-scaled FP4 mma (lossy)

    /// modelopt_tc.cu: prompt inputs to NVFP4, and the NVFP4 x NVFP4 grouped projection (sm_120a / sm_121a only).
    pub const Tc = struct {
        mod: cuda.Module,
        quant: cuda.Function,
        experts: cuda.Function,
        w13_ks8_act: cuda.Function,
        w2_k576_oneshot: cuda.Function,
        w13_ks8_cp_persist: cuda.Function,
        w2_k576_persist: cuda.Function,
    };

    pub fn loadTc(k: *Kernels, d: *const cuda.Driver) !void {
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_modelopt_tc);
        errdefer mod.unload();
        k.tc = .{
            .mod = mod,
            .quant = try mod.function("tf_ink2tc_quant"),
            .experts = try mod.function("tf_ink2tc_experts"),
            .w13_ks8_act = try mod.function("tf_ink2tc_w13_ks8_act"),
            .w2_k576_oneshot = try mod.function("tf_ink2tc_w2_k576_oneshot"),
            .w13_ks8_cp_persist = try mod.function("tf_ink2tc_w13_ks8_cp_persist"),
            .w2_k576_persist = try mod.function("tf_ink2tc_w2_k576_persist"),
        };
    }

    pub fn load(d: *const cuda.Driver, sms: usize) !Kernels {
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_modelopt);
        errdefer mod.unload();
        const decode = try mod.function("tf_ink2moe_up");
        const sm = d.currentCapability() catch 0;
        return .{
            .mod = mod,
            .plan = try mod.function("tf_ink2moe_plan"),
            .decode = decode,
            .prompt = try mod.function("tf_ink2moe_prompt_up"),
            .act = try mod.function("tf_ink2moe_act"),
            .combine = try mod.function("tf_ink2moe_combine"),
            .combine_f32 = try mod.function("tf_ink2moe_combine_f32"),
            .combine_bf16_vec8 = try mod.function("tf_ink2moe_combine_bf16_vec8"),
            .fast_sm121 = sm >= 120,
            .w13_act_r1 = try mod.function("tf_ink2moe_nvfp4_w13_act_r1"),
            .w2_comb_r1 = try mod.function("tf_ink2moe_nvfp4_w2_comb_r1"),
            .w2_comb_r1_k576 = try mod.function("tf_ink2moe_nvfp4_w2_comb_r1_k576"),
            .w13_act_grp = try mod.function("tf_ink2moe_nvfp4_w13_act_grp"),
            .w2_grp = try mod.function("tf_ink2moe_nvfp4_w2_grp"),
            .w2_grp_k576 = try mod.function("tf_ink2moe_nvfp4_w2_grp_k576"),
            .mxfp8_w13_act_r1 = try mod.function("tf_ink2moe_mxfp8_w13_act_r1"),
            .mxfp8_w2_comb_r1 = try mod.function("tf_ink2moe_mxfp8_w2_comb_r1"),
            .mxfp8_w2_comb_r1_k576 = try mod.function("tf_ink2moe_mxfp8_w2_comb_r1_k576"),
            .mxfp8_w13_act_grp = try mod.function("tf_ink2moe_mxfp8_w13_act_grp"),
            .mxfp8_w2_grp = try mod.function("tf_ink2moe_mxfp8_w2_grp"),
            .mxfp8_w2_grp_k576 = try mod.function("tf_ink2moe_mxfp8_w2_grp_k576"),
            .nvfp4_w13_bm64_act = try mod.function("tf_ink2moe_nvfp4_w13_bm64_act"),
            .nvfp4_w13_bm128_act = try mod.function("tf_ink2moe_nvfp4_w13_bm128_act"),
            .nvfp4_w2_bm64_k576 = try mod.function("tf_ink2moe_nvfp4_w2_bm64_k576"),
            .nvfp4_w2_bm128_k576 = try mod.function("tf_ink2moe_nvfp4_w2_bm128_k576"),
            .mxfp8_w13_bm128_act = try mod.function("tf_ink2moe_mxfp8_w13_bm128_act"),
            .mxfp8_w2_bm128_k576 = try mod.function("tf_ink2moe_mxfp8_w2_bm128_k576"),
            .mxfp8_w13_sub3_persist = try mod.function("tf_ink2moe_mxfp8_w13_sub3_persist"),
            .mxfp8_w2_sub3_persist = try mod.function("tf_ink2moe_mxfp8_w2_sub3_persist"),
            .resident = @max(1, try decode.occupancy(128, 0)) * sms,
        };
    }

    pub fn unload(k: *Kernels) void {
        if (k.tc) |*t| t.mod.unload();
        k.mod.unload();
    }
};

fn aligned(n: usize) usize {
    return (n + 255) / 256 * 256;
}

pub const Layout = struct {
    gate: u64,
    up: u64,
    act: u64,
    down: u64,
    items: u64,
    item_count: u64,
    members: u64,
    // TF_INKLING2_PREFILL_TC: the prompt rows and the activations as NVFP4 codes, e4m3 scales and amax / 2688 a row
    xq: u64,
    xs: u64,
    xi: u64,
    aq: u64,
    as: u64,
    ai: u64,
    bytes: usize,
};

/// Reconstructs the stable intermediate addresses inside one scratch allocation.
pub fn layout(base: u64, rows: usize, slots: usize, hidden: usize, intermediate: usize) Layout {
    const pairs = rows * slots;
    const items_max = (pairs + 15) / 16 + @min(pairs, max_experts);
    var at = base;
    const take = struct {
        fn f(p: *u64, bytes: usize) u64 {
            const r = p.*;
            p.* = r + aligned(bytes);
            return r;
        }
    }.f;
    const act = take(&at, pairs * intermediate * 2);
    const down_bytes = pairs * hidden * 2;
    const down = take(&at, down_bytes);
    // gate and up are strictly dead once w2 writes down (and unused altogether by fused w13_act kernels):
    // alias them inside down whenever down holds both aligned buffers (saves 72/144/288 MiB at 4K/8K/16K).
    const half_gu = aligned(pairs * intermediate * 2);
    const gate = if (down_bytes >= 2 * half_gu) down else take(&at, pairs * intermediate * 2);
    const up = if (down_bytes >= 2 * half_gu) down + half_gu else take(&at, pairs * intermediate * 2);
    const items = take(&at, items_max * 12);
    const item_count = take(&at, 4);
    const members = take(&at, pairs * 4);
    const xq = take(&at, rows * hidden / 2);
    const xs = take(&at, rows * hidden / 16);
    const xi = take(&at, rows * 4);
    const aq = take(&at, pairs * intermediate / 2);
    const as = take(&at, pairs * intermediate / 16);
    const ai = take(&at, pairs * 4);
    return .{ .gate = gate, .up = up, .act = act, .down = down, .items = items, .item_count = item_count, .members = members, .xq = xq, .xs = xs, .xi = xi, .aq = aq, .as = as, .ai = ai, .bytes = at - base };
}

/// Gate, up, activation and per-expert outputs, plus the ascending-expert group plan.
pub fn scratchBytes(rows: usize, slots: usize, hidden: usize, intermediate: usize) !usize {
    if (rows == 0 or rows > max_prompt_rows or slots == 0 or slots > max_slots) return error.BadExperts;
    return layout(0, rows, slots, hidden, intermediate).bytes;
}

fn i32d(v: usize) i32 {
    return @intCast(v);
}

pub fn weight(p: Projection, l: Layer, row0: i32, row_step: i32) Weight {
    return .{
        .codes = p.codes,
        .scales = p.scales,
        .amax = p.amax,
        .denominator = p.denominator,
        .experts = l.experts,
        .n = p.n,
        .k = p.k,
        .group = if (l.format == .nvfp4) 16 else 32,
        .format = @backingInt(l.format),
        .row0 = row0,
        .row_step = row_step,
    };
}

/// Output columns a decode warp of tf_ink2moe_up owns (modelopt.cu kDecodeTiles n8 tiles); the prompt kernel owns 32.
const decode_columns: usize = 16;

/// `up` (decode only): w is w13 in row order, gate rows to `out` and up rows to `up`.
fn projection(s: cuda.Stream, fn_: cuda.Function, prompt: bool, resident: usize, x: u64, x_stride: usize, slots: usize, w: Weight, items: u64, item_count: u64, members: u64, out: u64, up: u64, item_bound: usize) !void {
    const kg: usize = @intCast(@divExact(w.k, 32));
    const outputs: usize = @intCast(if (w.row_step == 2) @divExact(w.n, 2) else w.n);
    const nb = outputs / if (prompt) @as(usize, 32) else decode_columns;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(i32d(x_stride));
    a.add(i32d(slots));
    a.add(w);
    a.add(i32d(kg));
    a.add(i32d(nb));
    for ([_]u64{ items, item_count, members, out }) |v| a.add(v);
    a.add(i32d(if (up != 0) outputs / 2 else outputs));
    a.add(@as(i32, -1));
    if (!prompt) a.add(up);
    const bound = item_bound * nb;
    // every unit its own warp: a persistent grid of `resident` blocks leaves the last wave part empty
    _ = resident;
    const grid = (bound + 3) / 4;
    if (grid == 0) return;
    try cuda.launch.launch(fn_, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
}

/// Run one MoE layer. `pick` is row-major int32 expert IDs; routing `weights` are fp32. Writes bf16 `out`.
pub fn run(k: *const Kernels, s: cuda.Stream, l: Layer, caps: experts.Caps, x: u64, x_stride: usize, pick: u64, weights: u64, rows: usize, slots: usize, out: u64, scratch: u64) !void {
    return runWith(k, s, l, caps, x, x_stride, pick, weights, rows, slots, out, scratch, false, false, true);
}

/// Run one prefill MoE layer (plan + w13 + act + w2) over all `rows` into `scratch.down` without running combine.
/// Paired with `combineSliceBf16` to overlap per-slice combine with split-phase async RoCE all-reduce (0-ULP identical).
pub fn runNoCombine(k: *const Kernels, s: cuda.Stream, l: Layer, caps: experts.Caps, x: u64, x_stride: usize, pick: u64, weights: u64, rows: usize, slots: usize, scratch: u64) !void {
    if (rows <= 32) return error.BadExperts;
    return runWith(k, s, l, caps, x, x_stride, pick, weights, rows, slots, 0, scratch, false, false, false);
}

/// Combine row slice `[r0, r0 + slice_rows)` of a `total_rows` `runNoCombine` call into BF16 `out + r0 * hidden * 2`.
pub fn combineSliceBf16(k: *const Kernels, s: cuda.Stream, l: Layer, pick: u64, weights: u64, scratch: u64, total_rows: usize, r0: usize, slice_rows: usize, slots: usize, out: u64) !void {
    if (slice_rows == 0 or r0 + slice_rows > total_rows) return error.BadExperts;
    const hidden: usize = l.w2.n;
    const intermediate: usize = l.w2.k;
    var b = layout(scratch, total_rows, slots, hidden, intermediate);
    b.down += r0 * slots * hidden * 2;
    return combineRun(
        k,
        s,
        pick + r0 * slots * 4,
        weights + r0 * slots * 4,
        b,
        out + r0 * hidden * 2,
        slice_rows,
        hidden,
        slots,
        l.experts,
        false,
        false,
    );
}

/// Run one MoE layer and write fp32 `out` (for TP all-gather partials).
pub fn runF32(k: *const Kernels, s: cuda.Stream, l: Layer, caps: experts.Caps, x: u64, x_stride: usize, pick: u64, weights: u64, rows: usize, slots: usize, out: u64, scratch: u64) !void {
    return runWith(k, s, l, caps, x, x_stride, pick, weights, rows, slots, out, scratch, true, false, true);
}

/// runF32 on the decode kernels at any row count: a verify window's rows get a lone decode row's bits (no listed
/// prompt kernel, no TF_INKLING2_PREFILL_TC).
pub fn runF32Decode(k: *const Kernels, s: cuda.Stream, l: Layer, caps: experts.Caps, x: u64, x_stride: usize, pick: u64, weights: u64, rows: usize, slots: usize, out: u64, scratch: u64) !void {
    return runWith(k, s, l, caps, x, x_stride, pick, weights, rows, slots, out, scratch, true, true, true);
}

/// Decode MoE that writes directly to BF16 when `want_bf16` is true (feeding RoCE `allReduceBf16` directly).
pub fn runMaybeBf16Decode(k: *const Kernels, s: cuda.Stream, l: Layer, caps: experts.Caps, x: u64, x_stride: usize, pick: u64, weights: u64, rows: usize, slots: usize, out: u64, scratch: u64, want_bf16: bool) !bool {
    try runWith(k, s, l, caps, x, x_stride, pick, weights, rows, slots, out, scratch, !want_bf16, true, true);
    return want_bf16;
}

fn runWith(k: *const Kernels, s: cuda.Stream, l: Layer, caps: experts.Caps, x: u64, x_stride: usize, pick: u64, weights: u64, rows: usize, slots: usize, out: u64, scratch: u64, out_f32: bool, decode: bool, do_combine: bool) !void {
    if (rows == 0 or rows > max_prompt_rows or slots == 0 or slots > max_slots or l.experts == 0 or l.experts > max_experts) return error.BadExperts;
    if (l.w13.n % 64 != 0 or l.w13.k % 32 != 0 or l.w2.n % 32 != 0 or l.w2.k % 32 != 0) return error.BadExperts;
    if (l.w13.k != l.w2.n or l.w13.n / 2 != l.w2.k or x_stride < l.w13.k) return error.BadExperts;
    const hidden: usize = l.w2.n;
    const intermediate: usize = l.w2.k;
    const pairs = rows * slots;
    const b = layout(scratch, rows, slots, hidden, intermediate);

    // Blackwell sm_121a fast lossless NVFP4 & MXFP8 decode / verify dispatch (Patch 0087 + Wave 2A):
    // - rows == 1: 2-kernel fused w13+act + retiled w2+combine (0 spills, direct BF16 or FP32)
    // - rows in 2..32: grouped tile=4 FP32 kernels (0-ULP bit-exact to rows == 1 across 1x-4x conc spec verify)
    // Requires 16-byte BF16 row alignment (x % 16 == 0, x_stride % 8 == 0) for uint4 activation loads.
    if (decode and k.fast_sm121 and rows <= 32 and pairs <= max_experts and x_stride % 8 == 0 and x % 16 == 0) {
        const w13 = weight(l.w13, l, 0, 1);
        const w2 = weight(l.w2, l, 0, 1);
        const is_mxfp8 = l.format == .mxfp8;
        if (rows == 1) {
            var a1: cuda.Args = .{};
            a1.add(x);
            a1.add(pick);
            a1.add(w13);
            a1.add(b.act);
            a1.add(i32d(slots));
            a1.add(i32d(intermediate));
            a1.add(caps.gate);
            a1.add(caps.up);
            const f_w13_r1 = if (is_mxfp8) k.mxfp8_w13_act_r1 else k.w13_act_r1;
            try cuda.launch.launch(f_w13_r1, .{ .grid = .{ .x = @intCast((slots * intermediate + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a1);

            var a2: cuda.Args = .{};
            a2.add(b.act);
            a2.add(pick);
            a2.add(weights);
            a2.add(w2);
            a2.add(out);
            a2.add(i32d(slots));
            a2.add(@as(i32, if (out_f32) 1 else 0));
            if (intermediate == 576 and slots <= 8 and ((!is_mxfp8 and hidden % 16 == 0) or (is_mxfp8 and hidden % 8 == 0))) {
                const f_w2_k576 = if (is_mxfp8) k.mxfp8_w2_comb_r1_k576 else k.w2_comb_r1_k576;
                const rows_per_cta: usize = if (is_mxfp8) 8 else 16;
                try cuda.launch.launch(f_w2_k576, .{ .grid = .{ .x = @intCast(hidden / rows_per_cta), .y = 1, .z = 1 }, .block = .{ .x = 288 } }, s, &a2);
            } else {
                const f_w2_r1 = if (is_mxfp8) k.mxfp8_w2_comb_r1 else k.w2_comb_r1;
                try cuda.launch.launch(f_w2_r1, .{ .grid = .{ .x = @intCast((hidden + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a2);
            }
            return;
        }
        const tile: usize = 4;
        const item_bound = @min(pairs, (pairs + tile - 1) / tile + @min(pairs, @as(usize, l.experts)));
        var g: cuda.Args = .{};
        for ([_]u64{ pick, b.items, b.members, b.item_count }) |v| g.add(v);
        for ([_]usize{ rows, slots, l.experts, tile }) |v| g.add(i32d(v));
        try cuda.launch.launch(k.plan, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &g);

        var a1: cuda.Args = .{};
        a1.add(x);
        a1.add(i32d(x_stride));
        a1.add(i32d(slots));
        a1.add(w13);
        for ([_]u64{ b.items, b.item_count, b.members, b.act }) |v| a1.add(v);
        a1.add(i32d(intermediate));
        a1.add(caps.gate);
        a1.add(caps.up);
        const f_w13_grp = if (is_mxfp8) k.mxfp8_w13_act_grp else k.w13_act_grp;
        try cuda.launch.launch(f_w13_grp, .{ .grid = .{ .x = @intCast((item_bound * intermediate + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a1);

        var a2: cuda.Args = .{};
        a2.add(b.act);
        a2.add(w2);
        for ([_]u64{ b.items, b.item_count, b.members, b.down }) |v| a2.add(v);
        if (intermediate == 576 and ((!is_mxfp8 and hidden % 16 == 0) or (is_mxfp8 and hidden % 8 == 0))) {
            const f_w2_grp_k576 = if (is_mxfp8) k.mxfp8_w2_grp_k576 else k.w2_grp_k576;
            const rows_per_cta: usize = if (is_mxfp8) 8 else 16;
            try cuda.launch.launch(f_w2_grp_k576, .{ .grid = .{ .x = @intCast(item_bound * (hidden / rows_per_cta)), .y = 1, .z = 1 }, .block = .{ .x = 288 } }, s, &a2);
        } else {
            const f_w2_grp = if (is_mxfp8) k.mxfp8_w2_grp else k.w2_grp;
            try cuda.launch.launch(f_w2_grp, .{ .grid = .{ .x = @intCast((item_bound * hidden + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a2);
        }

        return combineRun(k, s, pick, weights, b, out, rows, hidden, slots, l.experts, out_f32, decode);
    }

    // Lossless BF16-act NVFP4 BM=64/128 decode-verify fast path (rows > 32, decode):
    // 0 activation quant, exact E2M1*E4M3 -> BF16 Table::look, FP32 outer in epilogue; r <= 32 stays strictly untouched.
    // BM=64 for rows in 33..64 (32 KiB smem, 220-222 GB/s), BM=128 for rows > 64 (avoids splitting hot Zipfian experts).
    if (canFastNvfp4DecodeVerify(l, caps, x, x_stride, b, rows, decode)) {
        const use_bm128 = rows > 64;
        const tile_nv: usize = if (use_bm128) 128 else 64;
        const item_bound_nv = (pairs + tile_nv - 1) / tile_nv + @min(pairs, @as(usize, l.experts));
        var g_nv: cuda.Args = .{};
        for ([_]u64{ pick, b.items, b.members, b.item_count }) |v| g_nv.add(v);
        for ([_]usize{ rows, slots, l.experts, tile_nv }) |v| g_nv.add(i32d(v));
        try cuda.launch.launch(k.plan, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &g_nv);

        var a1: cuda.Args = .{};
        a1.add(x);
        a1.add(i32d(x_stride));
        a1.add(i32d(slots));
        a1.add(weight(l.w13, l, 0, 1));
        for ([_]u64{ b.items, b.item_count, b.members, b.act }) |v| a1.add(v);
        a1.add(caps.gate);
        a1.add(caps.up);
        const grid1 = item_bound_nv * @as(usize, @intCast(@divExact(l.w13.n, tc_n)));
        const f_w13_nv = if (use_bm128) k.nvfp4_w13_bm128_act else k.nvfp4_w13_bm64_act;
        if (grid1 > 0) try cuda.launch.launch(f_w13_nv, .{ .grid = .{ .x = @intCast(grid1), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a1);

        var a2: cuda.Args = .{};
        a2.add(b.act);
        a2.add(weight(l.w2, l, 0, 1));
        for ([_]u64{ b.items, b.item_count, b.members, b.down }) |v| a2.add(v);
        const grid2 = item_bound_nv * @as(usize, @intCast(@divExact(l.w2.n, tc_n)));
        const f_w2_nv = if (use_bm128) k.nvfp4_w2_bm128_k576 else k.nvfp4_w2_bm64_k576;
        if (grid2 > 0) try cuda.launch.launch(f_w2_nv, .{ .grid = .{ .x = @intCast(grid2), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a2);

        if (!do_combine) return;
        return combineRun(k, s, pick, weights, b, out, rows, hidden, slots, l.experts, out_f32, decode);
    }

    // Lossless BF16-act MXFP8 fast path (rows > 32, prefill or wide decode-verify): 0 activation quant, 0 bit diffs vs stock.
    // rows <= 8192 (or decode-verify): BM=128 (tile=128); prefill rows > 8192: 0-spill sub3 persistent (tile=192).
    if (canFastMxfp8Prefill(l, caps, x, x_stride, b, rows, decode) or canFastMxfp8DecodeVerify(l, caps, x, x_stride, b, rows, decode)) {
        const use_sub3 = !decode and rows > 8192;
        const tile_mx: usize = if (use_sub3) 192 else 128;
        const item_bound_mx = (pairs + tile_mx - 1) / tile_mx + @min(pairs, @as(usize, l.experts));
        var g_mx: cuda.Args = .{};
        for ([_]u64{ pick, b.items, b.members, b.item_count }) |v| g_mx.add(v);
        for ([_]usize{ rows, slots, l.experts, tile_mx }) |v| g_mx.add(i32d(v));
        try cuda.launch.launch(k.plan, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &g_mx);

        var a1: cuda.Args = .{};
        a1.add(x);
        a1.add(i32d(x_stride));
        a1.add(i32d(slots));
        a1.add(weight(l.w13, l, 0, 1));
        for ([_]u64{ b.items, b.item_count, b.members, b.act }) |v| a1.add(v);
        a1.add(caps.gate);
        a1.add(caps.up);
        const grid1 = item_bound_mx * @as(usize, @intCast(@divExact(l.w13.n, tc_n)));
        const f_w13_mx = if (use_sub3) k.mxfp8_w13_sub3_persist else k.mxfp8_w13_bm128_act;
        if (grid1 > 0) try cuda.launch.launch(f_w13_mx, .{ .grid = .{ .x = @intCast(grid1), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a1);

        var a2: cuda.Args = .{};
        a2.add(b.act);
        a2.add(weight(l.w2, l, 0, 1));
        for ([_]u64{ b.items, b.item_count, b.members, b.down }) |v| a2.add(v);
        const grid2 = item_bound_mx * @as(usize, @intCast(@divExact(l.w2.n, tc_n)));
        const f_w2_mx = if (use_sub3) k.mxfp8_w2_sub3_persist else k.mxfp8_w2_bm128_k576;
        if (grid2 > 0) try cuda.launch.launch(f_w2_mx, .{ .grid = .{ .x = @intCast(grid2), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a2);

        if (!do_combine) return;
        return combineRun(k, s, pick, weights, b, out, rows, hidden, slots, l.experts, out_f32, decode);
    }

    const listed = rows >= 32 and !decode;
    const tc_ok = listed and l.format == .nvfp4 and l.w13.k % tc_k == 0 and l.w2.k % tc_k == 0 and l.w13.n % tc_n == 0 and l.w2.n % tc_n == 0;
    // Persistent M-loop NVFP4 TC fast path for wide chunks (rows > 4096):
    // 0-spill sub3 cp w13 (tile=576 @ 8K, 384 @ 16K) + B-pinned w2 persist (0 bit diffs vs exp0100; <= 4096 untouched).
    if (tc_ok and rows > 4096 and canFastTcW13(l, caps, b, rows, decode) and canFastTcW2(l, b, rows, decode)) if (k.tc) |*tc| {
        const tile_p: usize = if (rows > 12288) 384 else 576;
        const item_bound_p = (pairs + tile_p - 1) / tile_p + @min(pairs, @as(usize, l.experts));
        var gp: cuda.Args = .{};
        for ([_]u64{ pick, b.items, b.members, b.item_count }) |v| gp.add(v);
        for ([_]usize{ rows, slots, l.experts, tile_p }) |v| gp.add(i32d(v));
        try cuda.launch.launch(k.plan, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &gp);

        try tcQuant(tc, s, x, x_stride, rows, hidden, b.xq, b.xs, b.xi);
        try tcW13Ks8CpPersist(tc, s, b.xq, b.xs, b.xi, slots, weight(l.w13, l, 0, 1), b.items, b.item_count, b.members, b.act, caps, item_bound_p);
        try tcQuant(tc, s, b.act, intermediate, pairs, intermediate, b.aq, b.as, b.ai);
        try tcW2K576Persist(tc, s, b.aq, b.as, b.ai, 0, weight(l.w2, l, 0, 1), b.items, b.item_count, b.members, b.down, item_bound_p);
        if (!do_combine) return;
        return combineRun(k, s, pick, weights, b, out, rows, hidden, slots, l.experts, out_f32, decode);
    };

    const tile: usize = if (listed) 64 else 16;
    const item_bound = (pairs + tile - 1) / tile + @min(pairs, @as(usize, l.experts));

    var g: cuda.Args = .{};
    for ([_]u64{ pick, b.items, b.members, b.item_count }) |v| g.add(v);
    for ([_]usize{ rows, slots, l.experts, tile }) |v| g.add(i32d(v));
    try cuda.launch.launch(k.plan, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &g); // modelopt.cu kPlanThreads

    if (tc_ok) if (k.tc) |*tc| {
        try tcQuant(tc, s, x, x_stride, rows, hidden, b.xq, b.xs, b.xi);
        if (canFastTcW13(l, caps, b, rows, decode)) {
            try tcW13Ks8Act(tc, s, b.xq, b.xs, b.xi, slots, weight(l.w13, l, 0, 1), b.items, b.item_count, b.members, b.act, caps, item_bound);
        } else {
            try tcProjection(tc, s, b.xq, b.xs, b.xi, slots, weight(l.w13, l, 0, 1), b.items, b.item_count, b.members, b.gate, b.up, item_bound);
            try actRun(k, s, b, pairs * intermediate, caps);
        }
        try tcQuant(tc, s, b.act, intermediate, pairs, intermediate, b.aq, b.as, b.ai);
        if (canFastTcW2(l, b, rows, decode)) {
            try tcW2K576Oneshot(tc, s, b.aq, b.as, b.ai, 0, weight(l.w2, l, 0, 1), b.items, b.item_count, b.members, b.down, item_bound);
        } else {
            try tcProjection(tc, s, b.aq, b.as, b.ai, 0, weight(l.w2, l, 0, 1), b.items, b.item_count, b.members, b.down, 0, item_bound);
        }
        if (!do_combine) return;
        return combineRun(k, s, pick, weights, b, out, rows, hidden, slots, l.experts, out_f32, decode);
    };

    const fn_ = if (listed) k.prompt else k.decode;
    if (listed) {
        try projection(s, fn_, true, k.resident, x, x_stride, slots, weight(l.w13, l, 0, 2), b.items, b.item_count, b.members, b.gate, 0, item_bound);
        try projection(s, fn_, true, k.resident, x, x_stride, slots, weight(l.w13, l, 1, 2), b.items, b.item_count, b.members, b.up, 0, item_bound);
    } else {
        try projection(s, fn_, false, k.resident, x, x_stride, slots, weight(l.w13, l, 0, 1), b.items, b.item_count, b.members, b.gate, b.up, item_bound);
    }

    try actRun(k, s, b, pairs * intermediate, caps);
    try projection(s, fn_, listed, k.resident, b.act, intermediate, 0, weight(l.w2, l, 0, 1), b.items, b.item_count, b.members, b.down, 0, item_bound);
    if (!do_combine) return;
    try combineRun(k, s, pick, weights, b, out, rows, hidden, slots, l.experts, out_f32, decode);
}

fn actRun(k: *const Kernels, s: cuda.Stream, b: Layout, n: usize, caps: experts.Caps) !void {
    var aa: cuda.Args = .{};
    for ([_]u64{ b.gate, b.up, b.act }) |v| aa.add(v);
    aa.add(i32d(n));
    aa.add(caps.gate);
    aa.add(caps.up);
    try cuda.launch.launch(k.act, .{ .grid = .{ .x = @intCast((n + 255) / 256), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &aa);
}

fn combineRun(k: *const Kernels, s: cuda.Stream, pick: u64, weights: u64, b: Layout, out: u64, rows: usize, hidden: usize, slots: usize, experts_n: u32, out_f32: bool, decode: bool) !void {
    var ca: cuda.Args = .{};
    for ([_]u64{ pick, weights, b.down, out }) |v| ca.add(v);
    for ([_]i32{ i32d(rows), i32d(hidden), i32d(slots), @intCast(experts_n) }) |v| ca.add(v);
    if (!out_f32 and rows > 32 and hidden % 8 == 0 and b.down % 16 == 0 and out % 16 == 0) {
        _ = decode;
        const vec_count = rows * (hidden / 8);
        try cuda.launch.launch(k.combine_bf16_vec8, .{ .grid = .{ .x = @intCast((vec_count + 255) / 256), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &ca);
        return;
    }
    const count = rows * hidden;
    try cuda.launch.launch(if (out_f32) k.combine_f32 else k.combine, .{ .grid = .{ .x = @intCast((count + 255) / 256), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &ca);
}

/// modelopt_tc.cu's tiles: k192 stages, 64 weight rows a block.
const tc_k = 192;
const tc_n = 64;

/// Guard for lossless BF16-act NVFP4 BM=64/128 wide decode-verify fast path (strictly rows > 32, decode).
fn canFastNvfp4DecodeVerify(l: Layer, caps: experts.Caps, x: u64, x_stride: usize, b: Layout, rows: usize, decode: bool) bool {
    return decode and rows > 32 and l.format == .nvfp4 and
        l.w13.k % 256 == 0 and l.w13.n % tc_n == 0 and
        l.w2.k == 576 and l.w2.n % tc_n == 0 and
        caps.gate > 0 and caps.up > 0 and
        x % 16 == 0 and x_stride % 8 == 0 and
        l.w13.codes % 16 == 0 and l.w2.codes % 16 == 0 and
        l.w13.scales % 2 == 0 and l.w2.scales % 2 == 0 and
        l.w13.amax != 0 and l.w13.denominator != 0 and
        l.w2.amax != 0 and l.w2.denominator != 0 and
        b.act % 16 == 0 and b.down % 4 == 0;
}

/// Guard for lossless BF16-act MXFP8 BM=128 wide decode-verify fast path (strictly rows > 32, decode; 0 bit diffs vs body).
fn canFastMxfp8DecodeVerify(l: Layer, caps: experts.Caps, x: u64, x_stride: usize, b: Layout, rows: usize, decode: bool) bool {
    return decode and rows > 32 and l.format == .mxfp8 and
        l.w13.k % 128 == 0 and l.w13.n % tc_n == 0 and
        l.w2.k == 576 and l.w2.n % tc_n == 0 and
        caps.gate > 0 and caps.up > 0 and
        x % 16 == 0 and x_stride % 8 == 0 and
        l.w13.codes % 16 == 0 and l.w2.codes % 16 == 0 and
        b.act % 16 == 0 and b.down % 4 == 0;
}

/// RTG1-5 guard: lossless BF16-act MXFP8 BM=128 prefill fast path (strictly rows > 32, !decode).
fn canFastMxfp8Prefill(l: Layer, caps: experts.Caps, x: u64, x_stride: usize, b: Layout, rows: usize, decode: bool) bool {
    return !decode and rows > 32 and l.format == .mxfp8 and
        l.w13.k % 128 == 0 and l.w13.n % tc_n == 0 and
        l.w2.k == 576 and l.w2.n % tc_n == 0 and
        caps.gate > 0 and caps.up > 0 and
        x % 16 == 0 and x_stride % 8 == 0 and
        l.w13.codes % 16 == 0 and l.w2.codes % 16 == 0 and
        b.act % 16 == 0 and b.down % 4 == 0;
}

/// RTG1-5 guard: NVFP4 TC fused w13+SwiGLU KS=8 fast path (strictly rows > 32, !decode).
fn canFastTcW13(l: Layer, caps: experts.Caps, b: Layout, rows: usize, decode: bool) bool {
    return !decode and rows > 32 and l.format == .nvfp4 and
        l.w13.k % 512 == 0 and l.w13.n % tc_n == 0 and
        caps.gate > 0 and caps.up > 0 and
        l.w13.codes % 16 == 0 and l.w13.scales % 16 == 0 and
        b.xq % 16 == 0 and b.xs % 16 == 0;
}

/// RTG1-5 guard: NVFP4 TC single-shot K=576 w2 fast path (strictly rows > 32, !decode).
fn canFastTcW2(l: Layer, b: Layout, rows: usize, decode: bool) bool {
    return !decode and rows > 32 and l.format == .nvfp4 and
        l.w2.k == 576 and l.w2.n % tc_n == 0 and
        l.w2.codes % 16 == 0 and l.w2.scales % 4 == 0 and
        b.aq % 16 == 0 and b.as % 4 == 0 and b.down % 4 == 0;
}

/// Rows bf16 [rows][x_stride] to NVFP4 codes [rows][k / 2], e4m3 scales [rows][k / 16] and amax / 2688 a row.
fn tcQuant(tc: *const Kernels.Tc, s: cuda.Stream, x: u64, x_stride: usize, rows: usize, k: usize, codes: u64, scales: u64, inv: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(i32d(x_stride));
    a.add(i32d(rows));
    a.add(i32d(k));
    for ([_]u64{ codes, scales, inv }) |v| a.add(v);
    try cuda.launch.launch(tc.quant, .{ .grid = .{ .x = @intCast((rows + 7) / 8), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
}

/// One grouped projection on the FP4 mma; `up` set (w13): even weight rows to `out`, odd ones to `up`.
fn tcProjection(tc: *const Kernels.Tc, s: cuda.Stream, codes: u64, scales: u64, inv: u64, slots: usize, w: Weight, items: u64, item_count: u64, members: u64, out: u64, up: u64, item_bound: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ codes, scales, inv }) |v| a.add(v);
    a.add(i32d(slots));
    a.add(w);
    for ([_]u64{ items, item_count, members, out, up }) |v| a.add(v);
    const grid = item_bound * @as(usize, @intCast(@divExact(w.n, tc_n)));
    if (grid == 0) return;
    try cuda.launch.launch(tc.experts, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
}

/// Fast NVFP4 TC fused w13 + softcap SwiGLU (KS=8 256B ld.global.nc.v4, BM=64, BN=64, 256 threads).
fn tcW13Ks8Act(tc: *const Kernels.Tc, s: cuda.Stream, codes: u64, scales: u64, inv: u64, slots: usize, w: Weight, items: u64, item_count: u64, members: u64, act_out: u64, caps: experts.Caps, item_bound: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ codes, scales, inv }) |v| a.add(v);
    a.add(i32d(slots));
    a.add(w);
    for ([_]u64{ items, item_count, members, act_out }) |v| a.add(v);
    a.add(caps.gate);
    a.add(caps.up);
    const grid = item_bound * @as(usize, @intCast(@divExact(w.n, tc_n)));
    if (grid == 0) return;
    try cuda.launch.launch(tc.w13_ks8_act, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
}

/// Fast NVFP4 TC single-shot K=576 w2 projection (BM=64, BN=64, 128 threads).
fn tcW2K576Oneshot(tc: *const Kernels.Tc, s: cuda.Stream, codes: u64, scales: u64, inv: u64, slots: usize, w: Weight, items: u64, item_count: u64, members: u64, out: u64, item_bound: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ codes, scales, inv }) |v| a.add(v);
    a.add(i32d(slots));
    a.add(w);
    for ([_]u64{ items, item_count, members, out }) |v| a.add(v);
    const grid = item_bound * @as(usize, @intCast(@divExact(w.n, tc_n)));
    if (grid == 0) return;
    try cuda.launch.launch(tc.w2_k576_oneshot, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
}

/// Persistent M-loop NVFP4 TC fused w13 + softcap SwiGLU (0-spill sub3 cp, BM_STEP=192, BN=64, 256 threads).
fn tcW13Ks8CpPersist(tc: *const Kernels.Tc, s: cuda.Stream, codes: u64, scales: u64, inv: u64, slots: usize, w: Weight, items: u64, item_count: u64, members: u64, act_out: u64, caps: experts.Caps, item_bound: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ codes, scales, inv }) |v| a.add(v);
    a.add(i32d(slots));
    a.add(w);
    for ([_]u64{ items, item_count, members, act_out }) |v| a.add(v);
    a.add(caps.gate);
    a.add(caps.up);
    const grid = item_bound * @as(usize, @intCast(@divExact(w.n, tc_n)));
    if (grid == 0) return;
    try cuda.launch.launch(tc.w13_ks8_cp_persist, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
}

/// Persistent M-loop NVFP4 TC K=576 w2 projection (B pinned in SMEM, BM=64, BN=64, 128 threads).
fn tcW2K576Persist(tc: *const Kernels.Tc, s: cuda.Stream, codes: u64, scales: u64, inv: u64, slots: usize, w: Weight, items: u64, item_count: u64, members: u64, out: u64, item_bound: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ codes, scales, inv }) |v| a.add(v);
    a.add(i32d(slots));
    a.add(w);
    for ([_]u64{ items, item_count, members, out }) |v| a.add(v);
    const grid = item_bound * @as(usize, @intCast(@divExact(w.n, tc_n)));
    if (grid == 0) return;
    try cuda.launch.launch(tc.w2_k576_persist, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
}

fn put(e: anytype, bytes: []const u8) !u64 {
    const p = try e.alloc(bytes.len);
    try e.arena.upload(p - e.arena.ptr, bytes);
    return p;
}

fn loadProjection(e: anytype, ck: *core.Checkpoint, prefix: []const u8, name: []const u8, format: Format, count: usize, n: usize, k: usize) !Projection {
    var wb: [256]u8 = undefined;
    var sb: [256]u8 = undefined;
    const weight_name = try std.fmt.bufPrint(&wb, "{s}{s}_weight", .{ prefix, name });
    const scale_name = try std.fmt.bufPrint(&sb, "{s}{s}_weight_scale", .{ prefix, name });
    const w = switch (format) {
        .nvfp4 => try ck.expect(weight_name, .u8, &.{ count, n, k / 2 }),
        .mxfp8 => try ck.expect(weight_name, .f8_e4m3, &.{ count, n, k }),
    };
    const scales = switch (format) {
        .nvfp4 => try ck.expect(scale_name, .f8_e4m3, &.{ count, n, k / 16 }),
        .mxfp8 => try ck.expect(scale_name, .u8, &.{ count, n, k / 32 }),
    };
    var p: Projection = .{ .codes = try put(e, w.bytes), .scales = try put(e, scales.bytes), .n = @intCast(n), .k = @intCast(k) };
    if (format == .nvfp4) {
        var ab: [256]u8 = undefined;
        var db: [256]u8 = undefined;
        const amax = try ck.expect(try std.fmt.bufPrint(&ab, "{s}{s}_weight_amax", .{ prefix, name }), .f32, &.{count});
        const denominator = try ck.expect(try std.fmt.bufPrint(&db, "{s}{s}_weight_outer_scale_denominator", .{ prefix, name }), .f32, &.{1});
        p.amax = try put(e, amax.bytes);
        p.denominator = try put(e, denominator.bytes);
    }
    return p;
}

/// Upload the checkpoint's two stored projections without a repack or an activation-quantization side input.
pub fn load(e: anytype, ck: *core.Checkpoint, prefix: []const u8, format: Format, count: usize, hidden: usize, intermediate: usize) !Layer {
    if (count == 0 or count > max_experts or hidden % 32 != 0 or intermediate % 32 != 0) return error.BadExperts;
    return .{
        .format = format,
        .experts = @intCast(count),
        .w13 = try loadProjection(e, ck, prefix, "w13", format, count, 2 * intermediate, hidden),
        .w2 = try loadProjection(e, ck, prefix, "w2", format, count, hidden, intermediate),
    };
}

test "Mini's expert scratch holds all tensor-core stages and the group plan" {
    const bytes = try scratchBytes(2048, 8, 2304, 1152);
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(Weight));
    // gate+up alias onto down when hidden >= 2*intermediate, so live BF16 payload is act + down (+ plan & TC quant)
    try std.testing.expect(bytes > 2048 * 8 * (1152 + 2304) * 2);
    try std.testing.expectEqual(@as(i32, 0), @backingInt(Format.nvfp4));
    try std.testing.expectEqual(@as(i32, 1), @backingInt(Format.mxfp8));
    try std.testing.expectError(error.BadExperts, scratchBytes(0, 8, 2304, 1152));
}

/// One-member warp: A/B lanes explicit; exact rationals expose scalar/mma FP32 reduction diffs despite BF16 rounding.
const FragmentHostProbe = struct {
    const expert_count = 2;
    const hidden = 64; // two 32-column output blocks in the down projection
    const intermediate = 64; // two gate/up blocks and two 32-input groups in down
    const gate_cap = 4;
    const up_cap = 25;

    const Matrix = struct {
        codes: []const u8,
        scales: []const u8,
        n: usize,
        k: usize,

        /// Checkpoint NVFP4 -> BF16, with outer scale one to isolate fragment addressing.
        fn decoded(m: Matrix, e: usize, row: usize, col: usize) u16 {
            const z = (e * m.n + row) * m.k + col;
            const nib = (m.codes[z / 2] >> @as(u3, @intCast(4 * (col & 1)))) & 15;
            const magnitude = ([8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 })[nib & 7];
            const q = if ((nib & 8) != 0) -magnitude else magnitude;
            const scale_code = m.scales[z / 16];
            const se = (scale_code >> 3) & 15;
            const sm = scale_code & 7;
            const sign: u32 = if ((scale_code & 128) != 0) 0x80000000 else 0;
            const scale: f32 = if (se == 0)
                @as(f32, @floatFromInt(sm)) * 0x1p-9 * (if (sign != 0) @as(f32, -1) else 1)
            else
                @bitCast(sign | ((@as(u32, se) + 120) << 23) | (@as(u32, sm) << 20));
            return core.bf16_round.bits(q * scale);
        }
    };

    fn value(bits: u16) f32 {
        return core.bf16_round.value(bits);
    }

    fn fill(codes: []u8, scales: []u8, e: usize, n: usize, k: usize, one_per_row: bool) void {
        const order = [16]u8{ 2, 10, 4, 13, 1, 7, 14, 0, 3, 9, 5, 12, 6, 15, 11, 8 };
        const scale_codes = [4]u8{ 0x28, 0x30, 0x2c, 0x34 }; // 1/4, 1/2, 3/8, 3/4
        for (0..n) |row| for (0..k) |col| {
            const z = (e * n + row) * k + col;
            const index = (7 * row + 11 * col + (row * col) % 13 + 3 * e) & 15;
            var code = order[index];
            // Down's one nonzero rotates through all K positions over the two output tiles.
            if (one_per_row and col != (19 * row + 7 * e) % k) code = 0;
            if (one_per_row and col == (19 * row + 7 * e) % k and (code & 7) == 0) code = 2;
            if ((col & 1) == 0) codes[z / 2] = code else codes[z / 2] |= code << 4;
            if ((col & 15) == 0) scales[z / 16] = scale_codes[(3 * row + col / 16 + e) & 3];
        };
    }

    /// The arithmetic baseline: dequantize row-major weights and evaluate x @ W directly.
    fn scalarProjection(m: Matrix, e: usize, row0: usize, row_step: usize, x: []const u16, out: []u16) void {
        for (out, 0..) |*o, col| {
            var sum: f32 = 0;
            const row = row0 + row_step * col;
            for (0..m.k) |k| sum += value(x[k]) * value(m.decoded(e, row, k));
            o.* = core.bf16_round.bits(sum);
        }
    }

    /// Served RT=1 (ten max): materialize uint2/uint4 A/B; m16n8k16 D gathers PTX lanes, B column 2*t+n, not lane gq.
    fn fragmentProjection(m: Matrix, e: usize, row0: usize, row_step: usize, x: []const u16, out: []u16, members: usize) void {
        const width = out.len / members;
        for (0..width / 32) |cb| {
            var acc: [32][4][4]f32 = std.mem.zeroes([32][4][4]f32);
            for (0..m.k / 32) |g| {
                // [lane][row half][q][uint2 member][BF16 in the member]
                var a: [32][2][2][2][2]f32 = std.mem.zeroes([32][2][2][2][2]f32);
                // Four ld_w uint4s: [n8 tile][lane][eight BF16 values in x,y,z,w].
                var b: [4][32][8]f32 = undefined;
                for (0..32) |lane| {
                    const gq = lane >> 2;
                    const t = lane & 3;
                    for (0..2) |h| for (0..2) |q| for (0..2) |pair| for (0..2) |element| {
                        const i = gq + 8 * h;
                        // x = X + token*x_stride + 4*t; uint2 spans two adjacent pairs.
                        const col = 32 * g + 16 * q + 4 * t + 2 * pair + element;
                        a[lane][h][q][pair][element] = if (i < members) value(x[col]) else 0;
                    };
                    for (0..4) |j| for (0..8) |i| {
                        const row = row0 + row_step * (cb * 32 + 8 * j + gq);
                        const col = g * 32 + 4 * t + (i & 3) + 16 * (i >> 2);
                        b[j][lane][i] = value(m.decoded(e, row, col));
                    };
                }
                for (0..2) |q| for (0..4) |j| for (0..32) |lane| {
                    const gq = lane >> 2;
                    const t = lane & 3;
                    for (0..2) |h| for (0..2) |n| {
                        const output_col = 2 * t + n;
                        var dot: f32 = 0;
                        for (0..16) |kk| {
                            // uint2 A/B permute mma K as 4*t+(0,1,2,3), valid only together; gather both source lanes.
                            const a_lane = 4 * gq + kk / 4;
                            const b_lane = 4 * output_col + kk / 4;
                            const av = a[a_lane][h][q][(kk & 3) / 2][kk & 1];
                            const bv = b[j][b_lane][4 * q + (kk & 3)];
                            dot += av * bv;
                        }
                        acc[lane][j][2 * h + n] += dot;
                    };
                };
            }
            // Every valid member uses its own lane group's D row, including h=1,q=1.
            for (0..32) |lane| for (0..2) |h| {
                const member = (lane >> 2) + 8 * h;
                if (member >= members) continue;
                for (0..4) |j| for (0..2) |n| {
                    const col = cb * 32 + 8 * j + 2 * (lane & 3) + n;
                    out[member * width + col] = core.bf16_round.bits(acc[lane][j][2 * h + n]);
                };
            };
        }
    }

    fn reference(m13: Matrix, m2: Matrix, x: []const u16) [hidden]u16 {
        var gate: [expert_count * intermediate]u16 = undefined;
        var up: [expert_count * intermediate]u16 = undefined;
        var act: [expert_count * intermediate]u16 = undefined;
        var down: [expert_count * hidden]u16 = undefined;
        var out: [hidden]u16 = undefined;
        for (0..expert_count) |e| {
            scalarProjection(m13, e, 0, 2, x, gate[e * intermediate ..][0..intermediate]);
            scalarProjection(m13, e, 1, 2, x, up[e * intermediate ..][0..intermediate]);
            for (0..intermediate) |j| {
                const raw = value(gate[e * intermediate + j]);
                const gc = gate_cap * @as(f32, @floatCast(std.math.tanh(raw / gate_cap)));
                const uc = up_cap * @as(f32, @floatCast(std.math.tanh(value(up[e * intermediate + j]) / up_cap)));
                const sigmoid: f32 = 1 / (1 + @exp(-raw));
                act[e * intermediate + j] = core.bf16_round.bits(gc * sigmoid * uc);
            }
            scalarProjection(m2, e, 0, 1, act[e * intermediate ..][0..intermediate], down[e * hidden ..][0..hidden]);
        }
        // Routing is slot 0 -> expert 1 (+3/4), slot 1 -> expert 0 (-3/8).
        for (&out, 0..) |*o, col| {
            var total: f32 = 0;
            total += -0.375 * value(down[col]);
            total += 0.75 * value(down[hidden + col]);
            o.* = core.bf16_round.bits(total);
        }
        return out;
    }

    fn model(m13: Matrix, m2: Matrix, x: []const u16) [hidden]u16 {
        var gate: [expert_count * intermediate]u16 = undefined;
        var up: [expert_count * intermediate]u16 = undefined;
        var act: [expert_count * intermediate]u16 = undefined;
        var down: [expert_count * hidden]u16 = undefined;
        var out: [hidden]u16 = undefined;
        for (0..expert_count) |e| {
            fragmentProjection(m13, e, 0, 2, x, gate[e * intermediate ..][0..intermediate], 1);
            fragmentProjection(m13, e, 1, 2, x, up[e * intermediate ..][0..intermediate], 1);
            for (0..intermediate) |j| {
                const raw = value(gate[e * intermediate + j]);
                const gc = gate_cap * @as(f32, @floatCast(std.math.tanh(raw / gate_cap)));
                const uc = up_cap * @as(f32, @floatCast(std.math.tanh(value(up[e * intermediate + j]) / up_cap)));
                const sigmoid: f32 = 1 / (1 + @exp(-raw));
                act[e * intermediate + j] = core.bf16_round.bits(gc * sigmoid * uc);
            }
            fragmentProjection(m2, e, 0, 1, act[e * intermediate ..][0..intermediate], down[e * hidden ..][0..hidden], 1);
        }
        for (&out, 0..) |*o, col| {
            var total: f32 = 0;
            total += -0.375 * value(down[col]);
            total += 0.75 * value(down[hidden + col]);
            o.* = core.bf16_round.bits(total);
        }
        return out;
    }

    fn checkMembers(m13: Matrix, x: []const u16) !void {
        const members = 10;
        var tensor: [members * intermediate]u16 = undefined;
        var scalar: [intermediate]u16 = undefined;
        scalarProjection(m13, 0, 0, 2, x, &scalar);
        fragmentProjection(m13, 0, 0, 2, x, &tensor, members);
        var first_difference: ?usize = null;
        for (tensor, 0..) |got, i| if (got != scalar[i % intermediate]) {
            first_difference = i;
            break;
        };
        try std.testing.expectEqual(@as(?usize, null), first_difference);
    }

    fn check() !void {
        var codes13: [expert_count * 2 * intermediate * hidden / 2]u8 = undefined;
        var scales13: [expert_count * 2 * intermediate * hidden / 16]u8 = undefined;
        var codes2: [expert_count * hidden * intermediate / 2]u8 = undefined;
        var scales2: [expert_count * hidden * intermediate / 16]u8 = undefined;
        for (0..expert_count) |e| {
            fill(&codes13, &scales13, e, 2 * intermediate, hidden, false);
            fill(&codes2, &scales2, e, hidden, intermediate, true);
        }
        const m13: Matrix = .{ .codes = &codes13, .scales = &scales13, .n = 2 * intermediate, .k = hidden };
        const m2: Matrix = .{ .codes = &codes2, .scales = &scales2, .n = hidden, .k = intermediate };
        var x: [hidden]u16 = undefined;
        for (&x, 0..) |*v, i| v.* = core.bf16_round.bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) / 128);
        const got = model(m13, m2, &x);
        const want = reference(m13, m2, &x);
        var first_difference: ?usize = null;
        for (got, want, 0..) |g, w, i| if (g != w) {
            first_difference = i;
            break;
        };
        try std.testing.expectEqual(@as(?usize, null), first_difference);
        try checkMembers(m13, &x);
    }
};

test "one token: m16n8k16 fragment pipeline matches independent BF16 dequantization" {
    try FragmentHostProbe.check();
}

test "modelopt: scratchBytes supports up to 16384 rows, aliases gate+up onto down, and rejects 0 or >16384" {
    try std.testing.expectError(error.BadExperts, scratchBytes(0, 8, 4608, 576));
    try std.testing.expectError(error.BadExperts, scratchBytes(max_prompt_rows + 1, 8, 4608, 576));
    const b2048 = try scratchBytes(2048, 8, 4608, 576);
    const b4096 = try scratchBytes(4096, 8, 4608, 576);
    const b8192 = try scratchBytes(8192, 8, 4608, 576);
    const b16384 = try scratchBytes(16384, 8, 4608, 576);
    try std.testing.expect(b4096 > b2048 and b8192 > b4096 and b16384 > b8192);
    // Must exceed global pre-expansion slab size even for TP1 (8 kv_heads * 16384 * 256 = 32 MiB)
    try std.testing.expect(b4096 >= 8 * 16384 * 256);
    const l8 = layout(0, 8192, 8, 4608, 576);
    try std.testing.expectEqual(@as(usize, 0), l8.down % 16);
    // gate+up alias onto down when hidden >= 2*intermediate (saves 144 MiB @ 8192) and stay disjoint
    try std.testing.expectEqual(l8.down, l8.gate);
    try std.testing.expect(l8.up >= l8.gate + 8192 * 8 * 576 * 2);
    try std.testing.expect(l8.up + 8192 * 8 * 576 * 2 <= l8.down + 8192 * 8 * 4608 * 2);
    // Fallback when hidden < 2*intermediate allocates separate gate+up
    const l_narrow = layout(0, 64, 8, 512, 512);
    try std.testing.expect(l_narrow.gate != l_narrow.down and l_narrow.up != l_narrow.down);
}

test "modelopt RTG1-5: prefill fast-path guards enforce rows>32, !decode, shapes, caps, and alignment" {
    const b = layout(256, 4096, 8, 4608, 576);
    const caps: experts.Caps = .{ .gate = 7.0, .up = 7.0 };
    const nv: Layer = .{
        .format = .nvfp4,
        .experts = 384,
        .w13 = .{ .codes = 256, .scales = 512, .n = 1152, .k = 4608 },
        .w2 = .{ .codes = 1024, .scales = 1280, .n = 4608, .k = 576 },
    };
    const mx: Layer = .{
        .format = .mxfp8,
        .experts = 384,
        .w13 = .{ .codes = 256, .scales = 512, .n = 1152, .k = 4608 },
        .w2 = .{ .codes = 1024, .scales = 1280, .n = 4608, .k = 576 },
    };
    // Happy paths (prefill rows > 32, !decode)
    try std.testing.expect(canFastTcW13(nv, caps, b, 2048, false));
    try std.testing.expect(canFastTcW2(nv, b, 4096, false));
    try std.testing.expect(canFastMxfp8Prefill(mx, caps, 256, 4608, b, 4096, false));

    // Must NEVER activate on decode or rows <= 32
    try std.testing.expect(!canFastTcW13(nv, caps, b, 32, false));
    try std.testing.expect(!canFastTcW13(nv, caps, b, 2048, true));
    try std.testing.expect(!canFastTcW2(nv, b, 32, false));
    try std.testing.expect(!canFastTcW2(nv, b, 2048, true));
    try std.testing.expect(!canFastMxfp8Prefill(mx, caps, 256, 4608, b, 32, false));
    try std.testing.expect(!canFastMxfp8Prefill(mx, caps, 256, 4608, b, 2048, true));

    // Shape, cap, and alignment guardrails fall back cleanly
    var bad_k = nv;
    bad_k.w13.k = 4800; // not divisible by 512
    try std.testing.expect(!canFastTcW13(bad_k, caps, b, 2048, false));
    try std.testing.expect(!canFastTcW13(nv, .{ .gate = 0, .up = 7.0 }, b, 2048, false));
    var bad_w2 = nv;
    bad_w2.w2.k = 768; // != 576
    try std.testing.expect(!canFastTcW2(bad_w2, b, 2048, false));
    var bad_align = nv;
    bad_align.w13.scales = 520; // % 16 != 0
    try std.testing.expect(!canFastTcW13(bad_align, caps, b, 2048, false));
    try std.testing.expect(!canFastMxfp8Prefill(mx, caps, 258, 4608, b, 2048, false)); // x % 16 != 0
    try std.testing.expect(!canFastMxfp8Prefill(mx, .{ .gate = 7.0, .up = 0 }, 256, 4608, b, 2048, false));
    var bad_mx_k = mx;
    bad_mx_k.w2.k = 640; // != 576
    try std.testing.expect(!canFastMxfp8Prefill(bad_mx_k, caps, 256, 4608, b, 2048, false));
}

test "modelopt wide burst: NVFP4 & MXFP8 decode-verify guards enforce rows>32, decode, shapes, caps, outer ptrs, and alignment" {
    const b = layout(256, 256, 8, 4608, 576);
    const caps: experts.Caps = .{ .gate = 7.0, .up = 7.0 };
    const nv: Layer = .{
        .format = .nvfp4,
        .experts = 384,
        .w13 = .{ .codes = 256, .scales = 512, .amax = 768, .denominator = 800, .n = 1152, .k = 4608 },
        .w2 = .{ .codes = 1024, .scales = 1280, .amax = 1536, .denominator = 1568, .n = 4608, .k = 576 },
    };
    const mx: Layer = .{
        .format = .mxfp8,
        .experts = 384,
        .w13 = .{ .codes = 256, .scales = 512, .n = 1152, .k = 4608 },
        .w2 = .{ .codes = 1024, .scales = 1280, .n = 4608, .k = 576 },
    };

    // Happy paths: decode=true, rows in 33..256
    for ([_]usize{ 33, 64, 65, 128, 256 }) |r| {
        try std.testing.expect(canFastNvfp4DecodeVerify(nv, caps, 256, 4608, b, r, true));
        try std.testing.expect(canFastMxfp8DecodeVerify(mx, caps, 256, 4608, b, r, true));
    }

    // Strict invariant: NEVER activate on rows <= 32 (preserves 0-ULP grp_t4/r1 path) or !decode (prefill)
    for ([_]usize{ 1, 8, 16, 32 }) |r| {
        try std.testing.expect(!canFastNvfp4DecodeVerify(nv, caps, 256, 4608, b, r, true));
        try std.testing.expect(!canFastMxfp8DecodeVerify(mx, caps, 256, 4608, b, r, true));
    }
    try std.testing.expect(!canFastNvfp4DecodeVerify(nv, caps, 256, 4608, b, 64, false));
    try std.testing.expect(!canFastMxfp8DecodeVerify(mx, caps, 256, 4608, b, 64, false));
    try std.testing.expect(!canFastNvfp4DecodeVerify(mx, caps, 256, 4608, b, 64, true));
    try std.testing.expect(!canFastMxfp8DecodeVerify(nv, caps, 256, 4608, b, 64, true));

    // Shape, cap, alignment, and outer-scale pointer guardrails fall back cleanly
    var bad_k = nv;
    bad_k.w13.k = 4736; // % 256 != 0
    try std.testing.expect(!canFastNvfp4DecodeVerify(bad_k, caps, 256, 4736, b, 128, true));
    var bad_w2 = nv;
    bad_w2.w2.k = 640; // != 576
    try std.testing.expect(!canFastNvfp4DecodeVerify(bad_w2, caps, 256, 4608, b, 128, true));
    try std.testing.expect(!canFastNvfp4DecodeVerify(nv, .{ .gate = 0, .up = 7.0 }, 256, 4608, b, 128, true));
    try std.testing.expect(!canFastNvfp4DecodeVerify(nv, caps, 258, 4608, b, 128, true)); // x % 16 != 0
    try std.testing.expect(!canFastNvfp4DecodeVerify(nv, caps, 256, 4612, b, 128, true)); // x_stride % 8 != 0
    var bad_sc = nv;
    bad_sc.w2.scales = 1281; // % 2 != 0
    try std.testing.expect(!canFastNvfp4DecodeVerify(bad_sc, caps, 256, 4608, b, 128, true));
    var bad_amax = nv;
    bad_amax.w13.amax = 0;
    try std.testing.expect(!canFastNvfp4DecodeVerify(bad_amax, caps, 256, 4608, b, 128, true));
    var bad_den = nv;
    bad_den.w2.denominator = 0;
    try std.testing.expect(!canFastNvfp4DecodeVerify(bad_den, caps, 256, 4608, b, 128, true));
    var bad_mx = mx;
    bad_mx.w2.k = 512;
    try std.testing.expect(!canFastMxfp8DecodeVerify(bad_mx, caps, 256, 4608, b, 128, true));
}
