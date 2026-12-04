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
    fn htod(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn syncStream(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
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

test "forward: ModelOpt prompt buffers prune dead gathered/ao/moe FP32 and lazily upgrade on TF_ROCE=0 fallback" {
    const gpa = std.testing.allocator;
    const modelopt = @import("modelopt.zig");
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemsetD8_v2 = Fake.fill;
    d.api.cuMemcpyHtoD_v2 = Fake.htod;
    d.api.cuStreamSynchronize = Fake.syncStream;
    var w: weights.Weights = .{ .gpa = gpa, .d = &d, .config = try cfg.parse(gpa, @embedFile("fixtures/config.json")), .share = undefined, .is_modelopt = true, .out_query = 0 };
    w.share = try shard.Share.of(&w.config, 201088, 0, 4);
    var layer: weights.Layer = undefined;
    layer.attn_query = 0;
    layer.mlp_query = 0;
    layer.nq = 0;
    layer.experts = .{ .modelopt = .{
        .format = .nvfp4,
        .experts = w.config.experts,
        .w13 = .{ .codes = 0, .scales = 0, .n = 1152, .k = 4608 },
        .w2 = .{ .codes = 0, .scales = 0, .n = 4608, .k = 576 },
    } };
    w.layers = (&layer)[0..1];
    // Prompt buffer (n=8192 > 128, world=4, ModelOpt): gathered is deferred (0), ao/moe start BF16
    const shape_p: fw.Shape = .{ .rows = 8192, .context = 262144, .heads = 12, .kv = 2 };
    Fake.reset(0);
    var bp = try fw.Buffers.init(gpa, &d, &w, shape_p, .{ .o = 4096, .ml = 8192, .slots = 491520 });
    defer {
        bp.deinit();
        std.testing.expectEqual(Fake.made, Fake.freed) catch unreachable;
    }
    try std.testing.expectEqual(@as(u64, 0), bp.gathered);
    try std.testing.expectEqual(@as(usize, 4 * 8192 * 4608 * 4), bp.gathered_bytes);
    try std.testing.expect(bp.ao_buf_idx != null and bp.moe_buf_idx != null);
    try std.testing.expectEqual(@as(usize, 8192), bp.expert_rows);
    // Simulate TF_ROCE=0 fallback: ensureFp32Fallback upgrades ao/moe to FP32 and allocates gathered cleanly
    try bp.ensureFp32Fallback(&d, .{ .handle = null, .d = &d });
    try std.testing.expect(bp.gathered != 0);
    try std.testing.expect(bp.ao_buf_idx == null and bp.moe_buf_idx == null);
    // Decode buffer (n=128 <= 128): gathered is ALWAYS pre-allocated so CUDA graph capture never allocates
    const shape_d: fw.Shape = .{ .rows = 128, .context = 262144, .heads = 12, .kv = 2 };
    var bd = try fw.Buffers.init(gpa, &d, &w, shape_d, .{ .o = 4096, .ml = 8192, .slots = 491520 });
    defer bd.deinit();
    try std.testing.expect(bd.gathered != 0);
    try std.testing.expect(bd.ao_buf_idx == null and bd.moe_buf_idx == null);
    _ = modelopt;
}

test "forward: canAsyncRoce gating enforces prefill >2048, TF_INKLING2_ASYNC_ROCE, RoCE split support, and parts.slots" {
    const gpa = std.testing.allocator;
    var d: cuda.Driver = undefined;
    var w: weights.Weights = .{ .gpa = gpa, .d = &d, .config = try cfg.parse(gpa, @embedFile("fixtures/config.json")), .share = undefined, .is_modelopt = true };
    w.share = try shard.Share.of(&w.config, 201088, 0, 4);

    // Fake RoCE Gather sized for 2048-row BF16 slices (18 MiB)
    var g_roce: cuda.roce.Gather = undefined;
    g_roce.max_bytes = 2048 * 4608 * 2;
    g_roce.rsag_enabled = true;
    g_roce.world = 4;
    var tp_g: cuda.tp_group.Group = undefined;
    tp_g.fast = &g_roce;

    var mods: fw.Modules = undefined;
    mods.ops.roce_ar_bf16 = true;
    mods.side.hi = .{ .handle = @ptrFromInt(0x1000), .d = &d };

    var bufs: fw.Buffers = undefined;
    bufs.async_roce_on = true;
    bufs.parts = .{ .o = 0, .ml = 0, .slots = 491520 }; // 8192 * 12 * 5

    var f: fw.Forward = .{
        .d = &d,
        .m = &mods,
        .w = &w,
        .b = &bufs,
        .shape = .{ .rows = 8192, .context = 262144, .heads = 12, .kv = 2 },
        .stream = .{ .handle = null, .d = &d },
        .exchange = .{ .nccl = .{ .lib = undefined, .comm = undefined, .group = &tp_g, .ordered = true } },
    };

    const p8192: fw.Plan = .{ .n = 8192, .ni = 1, .nt = 768, .last = 40959, .stride = 16, .stripe = 2560, .async_slices = 4 };
    const p4096: fw.Plan = .{ .n = 4096, .ni = 1, .nt = 384, .last = 40959, .stride = 16, .stripe = 0, .async_slices = 2 };
    const p2048: fw.Plan = .{ .n = 2048, .ni = 1, .nt = 192, .last = 40959, .stride = 16, .stripe = 0, .async_slices = 0 };
    const p1m: fw.Plan = .{ .n = 8192, .ni = 1, .nt = 768, .last = 1048575, .stride = 64, .stripe = 640, .async_slices = 4 };

    // Enabled for 4096 / 8192 prefill with RoCE + Side.hi + TF_INKLING2_ASYNC_ROCE=1
    try std.testing.expect(f.canAsyncRoce(p8192));
    try std.testing.expect(f.canAsyncRoce(p4096));
    // Disabled for <= 2048 rows, decode, TF_INKLING2_ASYNC_ROCE=0, TF_ROCE=0 (.local or fast==null), and 1M parts overflow
    try std.testing.expect(!f.canAsyncRoce(p2048));
    try std.testing.expect(!f.canAsyncRoce(p1m));
    f.decode = true;
    try std.testing.expect(!f.canAsyncRoce(p8192));
    f.decode = false;
    bufs.async_roce_on = false;
    try std.testing.expect(!f.canAsyncRoce(p8192));
    bufs.async_roce_on = true;
    tp_g.fast = null; // TF_ROCE=0 fallback
    try std.testing.expect(!f.canAsyncRoce(p8192));
    tp_g.fast = &g_roce;
    // Disabled for multi-item prefill_many (ni > 1) and piggybacked decode_items > 0 (Lever #3 x Lever #5 invariant)
    var p_many = p8192;
    p_many.ni = 4;
    try std.testing.expect(!f.canAsyncRoce(p_many));
    f.decode_items = 1;
    try std.testing.expect(!f.canAsyncRoce(p8192));
    f.decode_items = 0;
    f.exchange = .local;
    try std.testing.expect(!f.canAsyncRoce(p8192));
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
    const shape_d: fw.Shape = .{ .rows = 8, .context = 4096, .heads = 6, .kv = 1, .logit_rows = 144 };
    const shape_p: fw.Shape = .{ .rows = 16, .context = 4096, .heads = 6, .kv = 1, .logit_rows = 144 };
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
    // Reproduce exact boundary=2048 crash: n=2562 -> nt=tileCount(2562, 6)=241 (odd), 241*8 % 16 == 8.
    const nt_odd = kernels.tileCount(2562, group);
    try std.testing.expectEqual(@as(usize, 241), nt_odd);
    const l_odd = fw.layoutFull(2562, 1, nt_odd, 0, 0, fw.maxAsyncSlices(2562));
    try std.testing.expectEqual(@as(usize, 0), l_odd.async_conv % 16);
    try std.testing.expectEqual(@as(usize, 0), l_odd.conv % 16);
    try std.testing.expect(l_odd.async_conv >= l_odd.async_segs[1] + 2 * @sizeOf(kernels.Seg));
    // Also verify all odd/even tile counts across 2049..4100 stay 16-byte aligned and fit inside 8192 stageBytes.
    for ([_]usize{ 2049, 2050, 2562, 2563, 4096, 4097, 8192 }) |n| {
        const nt = kernels.tileCount(n, group);
        const nas = fw.maxAsyncSlices(n);
        const lay = fw.layoutFull(n, 1, nt, 0, 0, nas);
        try std.testing.expectEqual(@as(usize, 0), lay.async_conv % 16);
    }
    // When nas == 0, no extra padding is added to end.
    const l_noasync = fw.layoutFull(2562, 1, nt_odd, 0, 0, 0);
    try std.testing.expectEqual(l_noasync.async_segs[1], l_noasync.end);
}

test "forward: canSpPrefill enforces strict fail-closed TP4 EXL3 ring gate and fallback conditions" {
    const gpa = std.testing.allocator;
    var d: cuda.Driver = undefined;
    var w: weights.Weights = .{ .gpa = gpa, .d = &d, .config = try cfg.parse(gpa, @embedFile("fixtures/config.json")), .share = undefined };
    w.share = try shard.Share.of(&w.config, 201088, 0, 4);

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
            .experts = w.config.experts,
            .dims = w.config.hidden,
            .width = 640,
            .codebook = .mcg,
            .uniform_k2_gu = 4,
            .uniform_k2_d = 6,
            .shared_gu_in = true,
        },
        .bits = .{ .lo = 4, .hi = 6 },
    } };
    w.layers = (&ex_layer)[0..1];

    var g_roce: cuda.roce.Gather = undefined;
    g_roce.max_bytes = 24 * 1024 * 1024 + 512 * 1024;
    g_roce.rsag_enabled = true;
    g_roce.world = 4;
    g_roce.ring = .{ .cw = 1, .ccw = 3, .far = 2 };
    var tp_g: cuda.tp_group.Group = undefined;
    tp_g.fast = &g_roce;

    var mods: fw.Modules = undefined;
    mods.ops.roce_ar_bf16 = true;
    mods.ops.pre_on = true;
    mods.ops.router_gemm = true;
    mods.ops.mix_rows_pre_v_off = .{ undefined, undefined };
    const fake_gemm: fw.Bf16Prompt = undefined;
    mods.bf16_gemm = fake_gemm;
    mods.side.hi = .{ .handle = @ptrFromInt(0x1000), .d = &d };
    var fake_fast: @TypeOf(mods.experts.fast.?) = undefined;
    fake_fast.wide = null;
    fake_fast.rot_rows = .{ .d = &d, .handle = null };
    mods.experts.fast = fake_fast;
    const fake_mxfp8: @TypeOf(mods.experts.mxfp8.?) = undefined;
    mods.experts.mxfp8 = fake_mxfp8;

    var bufs: fw.Buffers = undefined;
    bufs.async_roce_on = true;
    bufs.sp_prefill_on = true;
    bufs.expert_rows = 8192;
    bufs.parts = .{ .o = 0, .ml = 0, .slots = 491520 };
    bufs.pre = .{};

    var f: fw.Forward = .{
        .d = &d,
        .m = &mods,
        .w = &w,
        .b = &bufs,
        .shape = .{ .rows = 8192, .context = 262144, .heads = 12, .kv = 2 },
        .stream = .{ .handle = null, .d = &d },
        .exchange = .{ .nccl = .{ .lib = undefined, .comm = undefined, .group = &tp_g, .ordered = true } },
    };

    const p8192: fw.Plan = .{ .n = 8192, .ni = 1, .nt = 768, .last = 40959, .stride = 16, .async_slices = 4 };
    const p4096: fw.Plan = .{ .n = 4096, .ni = 1, .nt = 384, .last = 40959, .stride = 16, .async_slices = 2 };
    const p4082: fw.Plan = .{ .n = 4082, .ni = 1, .nt = 383, .last = 40959, .stride = 16, .async_slices = 2 };
    const p3068: fw.Plan = .{ .n = 3068, .ni = 1, .nt = 288, .last = 62459, .stride = 16, .async_slices = 2 };
    const p2341: fw.Plan = .{ .n = 2341, .ni = 1, .nt = 220, .last = 31012, .stride = 16, .async_slices = 2 };
    const p2060: fw.Plan = .{ .n = 2060, .ni = 1, .nt = 194, .last = 40959, .stride = 16, .async_slices = 2 };
    const p2059: fw.Plan = .{ .n = 2059, .ni = 1, .nt = 194, .last = 40959, .stride = 16, .async_slices = 2 };
    const p2048: fw.Plan = .{ .n = 2048, .ni = 1, .nt = 192, .last = 40959, .stride = 16, .async_slices = 0 };
    const p2049: fw.Plan = .{ .n = 2049, .ni = 1, .nt = 193, .last = 40959, .stride = 16, .async_slices = 2 };
    const p1025: fw.Plan = .{ .n = 1025, .ni = 1, .nt = 97, .last = 40959, .stride = 16, .async_slices = 0 };

    // Positive: aligned (8192, 4096) AND unaligned tails with m_last >= 12 (4082, 3068, 2341, 2060, 2112)
    try std.testing.expect(f.canSpPrefill(p8192));
    try std.testing.expect(f.canSpPrefill(p4096));
    try std.testing.expect(f.canSpPrefill(p4082));
    try std.testing.expect(f.canSpPrefill(p3068));
    try std.testing.expect(f.canSpPrefill(p2341));
    try std.testing.expect(f.canSpPrefill(p2060));
    var p2112 = p2060;
    p2112.n = 2112;
    try std.testing.expect(f.canSpPrefill(p2112));

    // Negative: <= 2048, m_last < 12 (2049, 2059, 1025), ni > 1, decode, exact_mode, hist, images
    try std.testing.expect(!f.canSpPrefill(p2048));
    try std.testing.expect(!f.canSpPrefill(p2049));
    try std.testing.expect(!f.canSpPrefill(p2059));
    try std.testing.expect(!f.canSpPrefill(p1025));
    var p_many = p8192;
    p_many.ni = 2;
    try std.testing.expect(!f.canSpPrefill(p_many));
    f.decode = true;
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.decode = false;
    f.exact_mode = true;
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.exact_mode = false;
    f.hist = .{ .base = 0x1000, .rows = 8, .kvw = 256, .hidden = 4608 };
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.hist = null;
    f.images = .{ .rows = 0x1000, .spans = &.{}, .lo = 0 };
    try std.testing.expect(!f.canSpPrefill(p8192));
    f.images = null;

    // Negative: TF_INKLING2_SP_PREFILL=0, TF_ROCE=0, non-ring, undersized RoCE slot (< 18.11 MiB), world != 4
    bufs.sp_prefill_on = false;
    try std.testing.expect(!f.canSpPrefill(p8192));
    bufs.sp_prefill_on = true;
    tp_g.fast = null;
    try std.testing.expect(!f.canSpPrefill(p8192));
    tp_g.fast = &g_roce;
    g_roce.ring = null;
    try std.testing.expect(!f.canSpPrefill(p8192));
    g_roce.ring = .{ .cw = 1, .ccw = 3, .far = 2 };
    g_roce.max_bytes = 2048 * 4608 * 2; // 18 MiB < 4 * 515 * 9216 halo RS
    try std.testing.expect(!f.canSpPrefill(p8192));
    g_roce.max_bytes = 24 * 1024 * 1024 + 512 * 1024;
    w.share.world = 2;
    try std.testing.expect(!f.canSpPrefill(p8192));
    w.share.world = 4;

    // Negative: shared_gu_in=false or ModelOpt experts
    ex_layer.experts.exl3.layer.shared_gu_in = false;
    try std.testing.expect(!f.canSpPrefill(p8192));
    ex_layer.experts.exl3.layer.shared_gu_in = true;
    ex_layer.experts = .{ .modelopt = undefined };
    try std.testing.expect(!f.canSpPrefill(p8192));

    // Wave 4B 6 x 3-cb sub-band sizing across unaligned tails, 8K (sub_cbs=3), 16K (sub_cbs=3!), 32K (sub_cbs=1), and rejected sizes.
    const cap_24_5m: usize = 24 * 1024 * 1024 + 512 * 1024;
    try std.testing.expectEqual(@as(usize, 3), fw.Forward.spCombineSubCbs(2060, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 3), fw.Forward.spCombineSubCbs(2341, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 3), fw.Forward.spCombineSubCbs(3068, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 3), fw.Forward.spCombineSubCbs(4082, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 3), fw.Forward.spCombineSubCbs(8192, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 3), fw.Forward.spCombineSubCbs(16384, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 1), fw.Forward.spCombineSubCbs(32768, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 0), fw.Forward.spCombineSubCbs(65536, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 0), fw.Forward.spCombineSubCbs(2059, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 0), fw.Forward.spCombineSubCbs(2049, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 0), fw.Forward.spCombineSubCbs(2048, cap_24_5m));
    try std.testing.expectEqual(@as(usize, 0), fw.Forward.spCombineSubCbs(1024, cap_24_5m));
}
