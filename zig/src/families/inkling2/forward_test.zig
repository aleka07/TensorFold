//! A call's scratch (forward.Buffers) on a fake driver: every allocation that can fail leaves nothing behind.
const std = @import("std");
const cuda = @import("cuda");
const fw = @import("forward.zig");
const cfg = @import("shape.zig");
const weights = @import("pack_weights.zig");
const shard = @import("shard.zig");

const Fake = struct {
    var made: usize = 0;
    var freed: usize = 0;
    var fail_at: usize = 0; // the allocation (1 for the first) that fails, 0 for none
    var next: u64 = 1 << 20;

    fn alloc(p: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
        if (made + 1 == fail_at) return cuda.abi.error_not_ready;
        made += 1;
        p.* = next;
        next += 1 << 20;
        return 0;
    }
    fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        freed += 1;
        return 0;
    }
    fn fill(_: cuda.abi.DevicePtr, _: u8, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn reset(at: usize) void {
        made = 0;
        freed = 0;
        fail_at = at;
    }
};

test "forward: a call's scratch frees exactly what it made when any one of its allocations fails" {
    const gpa = std.testing.allocator;
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemsetD8_v2 = Fake.fill;
    var w: weights.Weights = .{ .gpa = gpa, .d = &d, .config = try cfg.parse(gpa, @embedFile("fixtures/config.json")), .share = undefined };
    w.share = try shard.Share.of(&w.config, 201088, 0, 2);
    var layer: weights.Layer = undefined;
    layer.experts = .{ .exl3 = .{ .layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = w.config.experts, .dims = w.config.hidden, .width = 1152, .codebook = .mul1 }, .bits = .{ .lo = 4, .hi = 4 } } };
    w.layers = (&layer)[0..1];
    const shape: fw.Shape = .{ .rows = 8, .context = 4096, .heads = 6, .kv = 1 };
    Fake.reset(0);
    var whole = try fw.Buffers.init(gpa, &d, &w, shape, null);
    whole.deinit();
    const total = Fake.made;
    try std.testing.expect(total > 20);
    try std.testing.expectEqual(total, Fake.freed);
    for (1..total + 1) |at| {
        Fake.reset(at);
        try std.testing.expectError(error.NotReady, fw.Buffers.init(gpa, &d, &w, shape, null));
        try std.testing.expectEqual(at - 1, Fake.made);
        try std.testing.expectEqual(Fake.made, Fake.freed);
    }
}

test "forward: Buffers.initWith borrows shared_logits without allocating or double-freeing it" {
    const gpa = std.testing.allocator;
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemsetD8_v2 = Fake.fill;
    var w: weights.Weights = .{ .gpa = gpa, .d = &d, .config = try cfg.parse(gpa, @embedFile("fixtures/config.json")), .share = undefined };
    w.share = try shard.Share.of(&w.config, 201088, 0, 2);
    var layer: weights.Layer = undefined;
    layer.experts = .{ .exl3 = .{ .layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = w.config.experts, .dims = w.config.hidden, .width = 1152, .codebook = .mul1 }, .bits = .{ .lo = 4, .hi = 4 } } };
    w.layers = (&layer)[0..1];
    const shape_d: fw.Shape = .{ .rows = 8, .context = 4096, .heads = 6, .kv = 1, .logit_rows = 32 };
    const shape_p: fw.Shape = .{ .rows = 16, .context = 4096, .heads = 6, .kv = 1, .logit_rows = 32 };
    Fake.reset(0);
    var bd = try fw.Buffers.init(gpa, &d, &w, shape_d, null);
    const after_bd = Fake.made;
    var bp = try fw.Buffers.initWith(gpa, &d, &w, shape_p, bd.parts, bd.logits);
    try std.testing.expect(bp.logits.borrowed);
    try std.testing.expectEqual(bd.logits.ptr, bp.logits.ptr);
    try std.testing.expectEqual(bd.logits.len, bp.logits.len);
    const freed_before = Fake.freed;
    bp.deinit();
    const freed_after_bp = Fake.freed;
    bd.deinit();
    try std.testing.expectEqual(Fake.made, Fake.freed);
    try std.testing.expectEqual(after_bd, Fake.freed - (freed_after_bp - freed_before));
}

test "forward: buildGlobalStripes plans per-item stripes for 4x500 warm-turns and mixed decode+prefill" {
    const kernels = @import("kernels.zig");
    const c: cfg.Config = .{};
    const heads: usize = 12; // TP4
    const group = c.group();
    // Partials capacity at 256K: prompt_rows(2048) * 12 * 16 = 393,216 slots
    const slots: usize = 2048 * heads * 16;

    // 1. 4x500 warm-turns at heterogeneous positions (500, 20000, 120000, 250000): zero cross-slot overlap
    const per_slot: i64 = 1048576;
    const warm_segs = [_]kernels.Seg{
        .{ .row0 = 0, .n = 500, .p0 = 0, .pad = 0, .off = 0 * per_slot },
        .{ .row0 = 500, .n = 500, .p0 = 20000, .pad = 1, .off = 1 * per_slot },
        .{ .row0 = 1000, .n = 500, .p0 = 120000, .pad = 2, .off = 2 * per_slot },
        .{ .row0 = 1500, .n = 500, .p0 = 250000, .pad = 3, .off = 3 * per_slot },
    };
    const wp = try fw.buildGlobalStripes(&c, false, 0, 2000, heads, group, slots, 250499, &warm_segs);
    try std.testing.expectEqual(@as(usize, 4), wp.n_stripes);
    try std.testing.expectEqual(@as(usize, 0), wp.nm);
    for (warm_segs, 0..) |sg, i| {
        try std.testing.expect(!wp.meta[i].allow_split);
        try std.testing.expectEqual(@as(u32, @intCast(sg.row0)), wp.meta[i].row0);
        try std.testing.expectEqual(@as(u32, @intCast(sg.n)), wp.meta[i].rows);
        try std.testing.expectEqual(@as(u32, @intCast(sg.p0 + sg.n - 1)), wp.meta[i].last_pos);
        try std.testing.expectEqual(fw.stride(&c, @intCast(sg.p0 + sg.n - 1)), wp.meta[i].stride);
        // Device stripe seg resets row0=0 (launch offsets qo/tab/sink/gate/att by meta.row0) and preserves slot & off.
        try std.testing.expectEqual(@as(i32, 0), wp.segs[i].row0);
        try std.testing.expectEqual(sg.p0, wp.segs[i].p0);
        try std.testing.expectEqual(sg.pad, wp.segs[i].pad);
        try std.testing.expectEqual(sg.off, wp.segs[i].off);
    }
    // Item 0 (pos 499) keeps minimum stride 5 while item 3 (pos 250499) needs stride 16.
    try std.testing.expectEqual(@as(u32, 5), wp.meta[0].stride);
    try std.testing.expectEqual(@as(u32, 16), wp.meta[3].stride);

    // 2. Mixed piggybacked decode (2 slots: 4 rows at 100K, 8 rows at 240K) + 1 prefill chunk (2036 rows at 900K)
    const mix_segs = [_]kernels.Seg{
        .{ .row0 = 0, .n = 4, .p0 = 100000, .pad = 0, .off = 0 * per_slot },
        .{ .row0 = 4, .n = 8, .p0 = 240000, .pad = 1, .off = 1 * per_slot },
        .{ .row0 = 12, .n = 2036, .p0 = 900000, .pad = 2, .off = 2 * per_slot },
    };
    const mp = try fw.buildGlobalStripes(&c, false, 2, 2048, heads, group, slots, 902035, &mix_segs);
    try std.testing.expect(mp.n_stripes > 3); // 900K prompt stripes into >= 4 sub-stripes
    try std.testing.expectEqual(kernels.tileCount(8, group), mp.nm);
    // Leading 2 stripes are the decode items with allow_split=true
    try std.testing.expect(mp.meta[0].allow_split and mp.meta[0].row0 == 0 and mp.meta[0].rows == 4);
    try std.testing.expect(mp.meta[1].allow_split and mp.meta[1].row0 == 4 and mp.meta[1].rows == 8);
    // Remaining stripes tile the prefill item cleanly from row 12 to row 2048 with allow_split=false
    var covered: u32 = 12;
    for (mp.meta[2..mp.n_stripes], mp.segs[2..mp.n_stripes]) |sm, ds| {
        try std.testing.expect(!sm.allow_split);
        try std.testing.expectEqual(covered, sm.row0);
        try std.testing.expectEqual(@as(i32, 2), ds.pad);
        try std.testing.expectEqual(2 * per_slot, ds.off);
        try std.testing.expectEqual(@as(i32, @intCast(900000 + (covered - 12))), ds.p0);
        covered += sm.rows;
    }
    try std.testing.expectEqual(@as(u32, 2048), covered);

    // 3. Short prompt items (<= split_rows=64) in multi-item passes preserve exact BF16 split attention (allow_split=true),
    // while >64-row items keep prompt4_fp8 (allow_split=false).
    const short_segs = [_]kernels.Seg{
        .{ .row0 = 0, .n = 26, .p0 = 12, .pad = 0, .off = 0 * per_slot },
        .{ .row0 = 26, .n = 56, .p0 = 12, .pad = 1, .off = 1 * per_slot },
        .{ .row0 = 82, .n = 128, .p0 = 12, .pad = 2, .off = 2 * per_slot },
    };
    const sp_plan = try fw.buildGlobalStripes(&c, false, 0, 210, heads, group, slots, 139, &short_segs);
    try std.testing.expectEqual(@as(usize, 3), sp_plan.n_stripes);
    try std.testing.expect(sp_plan.meta[0].allow_split);
    try std.testing.expect(sp_plan.meta[1].allow_split);
    try std.testing.expect(!sp_plan.meta[2].allow_split);
    try std.testing.expectEqual(kernels.tileCount(56, group), sp_plan.nm);
}

test "forward: layoutFull aligns async_conv to 16 bytes for int4 LDG.E.128 even when nt is odd" {
    const kernels = @import("kernels.zig");
    const c: cfg.Config = .{};
    const group = c.group();
    const nt_odd = kernels.tileCount(2562, group);
    try std.testing.expectEqual(@as(usize, 241), nt_odd);
    const l_odd = fw.layoutFull(2562, 1, nt_odd, 0, 0, fw.maxAsyncSlices(2562));
    try std.testing.expectEqual(@as(usize, 0), l_odd.async_conv % 16);
    try std.testing.expectEqual(@as(usize, 0), l_odd.conv % 16);
    try std.testing.expect(l_odd.async_conv >= l_odd.async_segs[1] + 2 * @sizeOf(kernels.Seg));
    for ([_]usize{ 2049, 2050, 2562, 2563, 4096, 4097, 8192 }) |n| {
        const nt = kernels.tileCount(n, group);
        const nas = fw.maxAsyncSlices(n);
        const lay = fw.layoutFull(n, 1, nt, 0, 0, nas);
        try std.testing.expectEqual(@as(usize, 0), lay.async_conv % 16);
    }
    const l_noasync = fw.layoutFull(2562, 1, nt_odd, 0, 0, 0);
    try std.testing.expectEqual(l_noasync.async_segs[1], l_noasync.end);
}

test "forward: canSpPrefill enforces strict fail-closed TP=2 EXL3 RoCE gate and leaves TF_ROCE=0 untouched" {
    const gpa = std.testing.allocator;
    var w: weights.Weights = .{ .gpa = gpa, .d = undefined, .config = try cfg.parse(gpa, @embedFile("fixtures/config.json")), .share = undefined };
    w.share = try shard.Share.of(&w.config, 201088, 0, 2);
    var ex_layer: weights.Layer = undefined;
    ex_layer.experts = .{ .exl3 = .{
        .layer = .{
            .gate = 0,
            .up = 0,
            .down = 0,
            .gate_k2 = 0,
            .up_k2 = 0,
            .down_k2 = 0,
            .suh_g = 0,
            .suh_u = 0,
            .svh_g = 0,
            .svh_u = 0,
            .suh_d = 0,
            .svh_d = 0,
            .experts = 384,
            .dims = 4608,
            .width = 1152,
            .codebook = .mcg,
            .shared_gu_in = true,
            .uniform_k2_gu = 4,
            .uniform_k2_d = 6,
        },
        .bits = .{ .lo = 4, .hi = 6 },
    } };
    w.layers = (&ex_layer)[0..1];

    var fast: cuda.roce.Gather = undefined;
    fast.world = 2;
    fast.rank = 0;
    fast.max_bytes = 2048 * 4608 * 4; // 36 MiB (TP=2 Engine.roceBytes)
    fast.rsag_enabled = false;
    fast.ring = null;

    var grp: cuda.tp_group.Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 2, .fast = &fast };

    var mods: fw.Modules = undefined;
    mods.ops.roce_ar_bf16 = true;
    mods.ops.pre_on = true;
    mods.ops.router_gemm = true;
    mods.ops.mix_rows_pre_v_off = .{ undefined, undefined };
    mods.side.hi = .{ .d = undefined, .handle = null };
    mods.bf16_gemm = @as(@TypeOf(mods.bf16_gemm.?), undefined);
    var fast_ex: @TypeOf(mods.experts.fast.?) = undefined;
    fast_ex.wide = null;
    fast_ex.rot_rows = @as(@TypeOf(fast_ex.rot_rows.?), undefined);
    mods.experts.fast = fast_ex;
    mods.experts.mxfp8 = @as(@TypeOf(mods.experts.mxfp8.?), undefined);

    var bufs: fw.Buffers = .{ .gpa = gpa, .ids = .{ .d = undefined, .ptr = 0, .len = 0 }, .logits = .{ .d = undefined, .ptr = 0, .len = 0 } };
    bufs.async_roce_on = true;
    bufs.sp_prefill_on = true;
    bufs.expert_rows = 8192;
    bufs.parts.slots = 2048 * 24 * 64;
    bufs.pre = @as(@TypeOf(bufs.pre.?), undefined);

    var f: fw.Forward = .{
        .d = undefined,
        .m = &mods,
        .w = &w,
        .b = &bufs,
        .shape = .{ .rows = 8192, .context = 524288, .heads = 24, .kv = 4 },
        .stream = .{ .d = undefined, .handle = null },
        .exchange = .{ .nccl = .{ .lib = undefined, .comm = null, .group = &grp, .ordered = true } },
    };

    const p8192: fw.Plan = .{ .n = 8192, .ni = 1, .nt = 1, .last = 8191, .stride = 16, .async_slices = 4 };
    const p4096: fw.Plan = .{ .n = 4096, .ni = 1, .nt = 1, .last = 4095, .stride = 16, .async_slices = 2 };
    const p3072: fw.Plan = .{ .n = 3072, .ni = 1, .nt = 1, .last = 3071, .stride = 16, .async_slices = 2 };
    const p2054: fw.Plan = .{ .n = 2054, .ni = 1, .nt = 1, .last = 2053, .stride = 16, .async_slices = 2 };
    try std.testing.expect(f.canSpPrefill(p8192));
    try std.testing.expect(f.canSpPrefill(p4096));
    try std.testing.expect(f.canSpPrefill(p3072));
    try std.testing.expect(f.canSpPrefill(p2054));

    // Reject odd n, tiny tail (< 6), single-slice (<= 2048), multi-item, decode, exact, hist, decode_items, TF_ROCE=0, world!=2, flag=0, ModelOpt.
    const p_odd: fw.Plan = .{ .n = 4097, .ni = 1, .nt = 1, .last = 4096, .stride = 16, .async_slices = 3 };
    const p_tiny: fw.Plan = .{ .n = 2052, .ni = 1, .nt = 1, .last = 2051, .stride = 16, .async_slices = 2 };
    const p_1024: fw.Plan = .{ .n = 1024, .ni = 1, .nt = 1, .last = 1023, .stride = 16, .async_slices = 1 };
    const p_ni2: fw.Plan = .{ .n = 8192, .ni = 2, .nt = 1, .last = 8191, .stride = 16, .async_slices = 4 };
    try std.testing.expect(!f.canSpPrefill(p_odd));
    try std.testing.expect(!f.canSpPrefill(p_tiny));
    try std.testing.expect(!f.canSpPrefill(p_1024));
    try std.testing.expect(!f.canSpPrefill(p_ni2));

    f.decode = true;
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.decode = false;
    f.exact_mode = true;
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.exact_mode = false;
    f.decode_items = 1;
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.decode_items = 0;
    f.hist = .{ .base = 0, .rows = 8, .kvw = 512, .hidden = 4608 };
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.hist = null;

    grp.fast = null; // TF_ROCE=0
    try std.testing.expect(!f.canSpPrefill(p8192));
    grp.fast = &fast;

    bufs.sp_prefill_on = false;
    try std.testing.expect(!f.canSpPrefill(p8192));
    bufs.sp_prefill_on = true;

    w.share.world = 4;
    try std.testing.expect(!f.canSpPrefill(p8192));
    w.share.world = 2;

    // Symmetric DSpark TP=2 tap parity gate (Red Gate 2 NOTE-1):
    // - No drafter (taps == null, taps_symmetric == true) allowed regardless of dspark_tp2_on.
    // - Symmetric TP=2 drafter (taps != null, taps_symmetric == true, dspark_tp2_on == true) allowed.
    // - Rank-0-only drafting (taps != null with dspark_tp2_on == false, or taps_symmetric == false on either rank) rejected!
    bufs.dspark_tp2_on = false;
    f.taps = null;
    f.taps_symmetric = true;
    try std.testing.expect(f.canSpPrefill(p8192));
    f.taps = .{ .buf = 0x1000 };
    try std.testing.expect(!f.canSpPrefill(p8192));
    bufs.dspark_tp2_on = true;
    try std.testing.expect(f.canSpPrefill(p8192));
    f.taps_symmetric = false;
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.taps = null;
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.taps_symmetric = true;

    ex_layer.experts = .{ .modelopt = undefined };
    try std.testing.expect(!f.canSpPrefill(p8192));
}
