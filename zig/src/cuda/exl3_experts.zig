//! The EXL3 routed experts (exl3/experts.cu's device code): the group, the grouped GEMMs, the epilogues.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const grouped = @import("grouped.zig");
const exl3 = @import("exl3.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const DType = exl3.DType;
pub const Codebook = exl3.Codebook;
pub const prompt = @import("exl3_prompt.zig");

/// One layer's routed experts (experts.py's Exl3RoutedExperts): per-expert trellis pointers, stacked scales, the clamp.
pub const Layer = struct {
    gate: u64, // int64 [E], one trellis pointer per expert
    up: u64,
    down: u64,
    gate_k2: u64, // int32 [E], half-bits a value (2 * bits)
    up_k2: u64,
    down_k2: u64,
    suh_g: u64, // fp16 [E, D]
    suh_u: u64,
    svh_g: u64, // fp16 [E, I]
    svh_u: u64,
    suh_d: u64, // fp16 [E, I]
    svh_d: u64, // fp16 [E, D]
    experts: usize, // E
    dims: usize, // D (model width)
    width: usize, // I (expert width)
    codebook: Codebook,
    uniform_k2: u32 = 0, // nonzero only when the loader verified this half-bit width for every projection
    uniform_k2_gu: u32 = 0, // nonzero when the loader verified this half-bit width for every gate and up matrix
    uniform_k2_d: u32 = 0, // nonzero when the loader verified this half-bit width for every down matrix
    shared_gu_in: bool = false, // the loader verified one input-scale vector (suh) for every gate and up matrix
    shared_input: bool = false, // the loader verified identical gate/up input scales across every expert
    gu_stride: usize = 0, // gate/up trellis row stride in tiles (0: contiguous per projection)
    limit: f32 = 0, // the SwiGLU clamp (0: none)
    // 0: GLM's bf16 roundings (the route RED-SNOW runs), 1: fp32, 2: SwiGLU-OAI (Grouped only), 3: softcaps
    act_mode: i32 = 0,
    alpha: f32 = 0, // SwiGLU-OAI's sigmoid scale (act_mode 2)
    caps: [2]f32 = .{ 0, 0 }, // the gate and up softcaps (act_mode 3, Inkling 2)
    /// Intra-layer TP4 EXL3 parity mode (Wave 5 W5-1): 0 = uniform width (legacy/TP1/TP2/mul1),
    /// 1 = odd experts are (width - 128) [Ranks 0/1], 2 = even experts are (width - 128) [Ranks 2/3].
    parity_mode: i32 = 0,
};

/// C ABI mirror of `tf_exl3::GroupedArgs` (`zig/kernels/cuda/exl3_grouped.cuh`).
pub const GroupedArgs = extern struct {
    x0: u64,
    x1: u64,
    tp0: u64,
    tp1: u64,
    k2_0: u64,
    k2_1: u64,
    uids: u64,
    ucount: u64,
    members: u64,
    z: u64,
    k: i32,
    n: i32,
    p: i32,
    sk: i32,
    maxm: i32,
    slots: i32,
    nexp_max: i32,
    mats: i32,
    ns: i32,
    standard: i32,
    skip: i32,
};

/// C ABI mirror of `GateUpArgs` (`zig/kernels/cuda/exl3_experts.cu`).
pub const GateUpArgs = extern struct {
    z: u64,
    pick: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    p: i32,
    n: i32,
    sk: i32,
    experts: i32,
    limit: f32,
    act_mode: i32,
};

/// C ABI mirror of `CappedArgs` (`zig/kernels/cuda/exl3_experts.cu`).
pub const CappedArgs = extern struct {
    g: GateUpArgs,
    gate_cap: f32,
    up_cap: f32,
};

comptime {
    std.debug.assert(@sizeOf(GroupedArgs) == 128);
    std.debug.assert(@alignOf(GroupedArgs) == 8);
    std.debug.assert(@offsetOf(GroupedArgs, "x0") == 0);
    std.debug.assert(@offsetOf(GroupedArgs, "x1") == 8);
    std.debug.assert(@offsetOf(GroupedArgs, "tp0") == 16);
    std.debug.assert(@offsetOf(GroupedArgs, "tp1") == 24);
    std.debug.assert(@offsetOf(GroupedArgs, "k2_0") == 32);
    std.debug.assert(@offsetOf(GroupedArgs, "k2_1") == 40);
    std.debug.assert(@offsetOf(GroupedArgs, "uids") == 48);
    std.debug.assert(@offsetOf(GroupedArgs, "ucount") == 56);
    std.debug.assert(@offsetOf(GroupedArgs, "members") == 64);
    std.debug.assert(@offsetOf(GroupedArgs, "z") == 72);
    std.debug.assert(@offsetOf(GroupedArgs, "k") == 80);
    std.debug.assert(@offsetOf(GroupedArgs, "n") == 84);
    std.debug.assert(@offsetOf(GroupedArgs, "p") == 88);
    std.debug.assert(@offsetOf(GroupedArgs, "sk") == 92);
    std.debug.assert(@offsetOf(GroupedArgs, "maxm") == 96);
    std.debug.assert(@offsetOf(GroupedArgs, "slots") == 100);
    std.debug.assert(@offsetOf(GroupedArgs, "nexp_max") == 104);
    std.debug.assert(@offsetOf(GroupedArgs, "mats") == 108);
    std.debug.assert(@offsetOf(GroupedArgs, "ns") == 112);
    std.debug.assert(@offsetOf(GroupedArgs, "standard") == 116);
    std.debug.assert(@offsetOf(GroupedArgs, "skip") == 120);

    std.debug.assert(@sizeOf(GateUpArgs) == 72);
    std.debug.assert(@alignOf(GateUpArgs) == 8);
    std.debug.assert(@offsetOf(GateUpArgs, "z") == 0);
    std.debug.assert(@offsetOf(GateUpArgs, "pick") == 8);
    std.debug.assert(@offsetOf(GateUpArgs, "svh_g") == 16);
    std.debug.assert(@offsetOf(GateUpArgs, "svh_u") == 24);
    std.debug.assert(@offsetOf(GateUpArgs, "suh_d") == 32);
    std.debug.assert(@offsetOf(GateUpArgs, "xd") == 40);
    std.debug.assert(@offsetOf(GateUpArgs, "p") == 48);
    std.debug.assert(@offsetOf(GateUpArgs, "n") == 52);
    std.debug.assert(@offsetOf(GateUpArgs, "sk") == 56);
    std.debug.assert(@offsetOf(GateUpArgs, "experts") == 60);
    std.debug.assert(@offsetOf(GateUpArgs, "limit") == 64);
    std.debug.assert(@offsetOf(GateUpArgs, "act_mode") == 68);

    std.debug.assert(@sizeOf(CappedArgs) == 80);
    std.debug.assert(@alignOf(CappedArgs) == 8);
    std.debug.assert(@offsetOf(CappedArgs, "g") == 0);
    std.debug.assert(@offsetOf(CappedArgs, "gate_cap") == 72);
    std.debug.assert(@offsetOf(CappedArgs, "up_cap") == 76);
}

fn groupedLaunchArgs(a: GroupedArgs, takes_parity: bool, parity_mode: i32) launch_.Args {
    var args: launch_.Args = .{};
    args.add(a);
    if (takes_parity) args.add(parity_mode);
    return args;
}

fn epilogueLaunchArgs(g: GateUpArgs, caps: [2]f32, parity_mode: i32) launch_.Args {
    var args: launch_.Args = .{};
    if (g.act_mode == 3) {
        args.add(CappedArgs{ .g = g, .gate_cap = caps[0], .up_cap = caps[1] });
        if (parity_mode != 0) args.add(parity_mode);
    } else {
        args.add(g);
    }
    return args;
}

/// A grouped projection kernel on GroupedArgs and the output columns a block covers (grid y: n / cols).
/// `pdl`: a dependent launch (cuLaunchKernelEx, programmatic serialization); only for a kernel that waits first.
pub const Proj = struct { f: Function, cols: usize, threads: u32 = 128, pdl: bool = false, swap: bool = false, takes_parity: bool = false }; // swap: grid x the column block, y the item

/// The item plan a call takes: the family's Router, the plan buffer the caller holds, and members an item.
pub const Items = struct {
    router: *const grouped.Router,
    plan: grouped.Plan,
    tile: usize = 16, // 16, or 32 for the 64-column wide kernel (mul1 only)
    gu: ?Proj = null, // 16-member items: gate and up on this kernel instead of the codebook's grouped one
    dn: ?Proj = null, // the same for the down projection
    combine: ?Function = null, // the down epilogue and weighted sum instead of down_combine (same out; wts set)
    rot_rows: ?Function = null, // shared-input rotation (rotates each row once into xg for gate and up)
    g_sk_override: ?u32 = null, // optional gate/up K-split override (<= plan(d, w, true))
};

/// What one projection launches (experts.py default_config): the 8-tile 4-warp K splits, shape-fixed; n % 128 required.
pub fn plan(k: usize, n: usize, gateup: bool) !u32 {
    const cands = [_]usize{ if (gateup) 4 else 1, 2, 1 };
    for (cands) |sk| {
        if (k % (16 * sk * 4) == 0 and n % 128 == 0) return @intCast(sk);
    }
    return error.TileNotBuilt;
}

/// One call's buffers (exl3/experts.py Scratch), laid out in scratch()'s order, each 256-byte aligned.
pub const Scratch = struct {
    xg: u64, // fp16 [P, D], the rotated gate inputs
    xu: u64, // fp16 [P, D], the rotated up inputs
    xd: u64, // fp16 [P, I], the rotated gate and up outputs (the down inputs)
    z: u64, // fp32, gate and up write 2 * sk_gu * P * I partials, down sk_d * P * D
    y: u64, // fp32 [P, D], the per-slot outputs
    ids: u64, // int32 [min(P, E)], distinct routed experts in id order
    count: u64, // int32 [1]
    members: u64, // int32 [min(P, E), rows], row * 32 + slot, -1 after the last member
    rows: usize, // the row capacity the buffers hold
    slots: usize, // slots a row, at most 32
};

/// The byte size of the scratch buffers for a layer and row capacity, or error.TileNotBuilt when plan() fails.
pub fn scratchBytes(l: Layer, rows: usize, slots: usize) !usize {
    return layoutBytes(l, rows, slots, l.dims * 4);
}

/// The decode item plan's scratch: scratchBytes() without y, which the down epilogue writes into `ey` instead.
pub fn fusedBytes(l: Layer, rows: usize, slots: usize) !usize {
    return layoutBytes(l, rows, slots, 0);
}

fn layoutBytes(l: Layer, rows: usize, slots: usize, y_pair: usize) !usize {
    const g_sk = try plan(l.dims, l.width, true);
    const d_sk = try plan(l.width, l.dims, false);
    const p = rows * slots;
    const maxu = @min(p, l.experts);
    return align256(p * l.dims * 2) + align256(p * l.dims * 2) + align256(p * l.width * 2) +
        align256(@max(2 * g_sk * l.width, d_sk * l.dims) * p * 4) + align256(p * y_pair) +
        align256(maxu * 4) + 256 + align256(maxu * rows * 4);
}

fn align256(n: usize) usize {
    return (n + 255) / 256 * 256;
}

/// The pointers into one allocation of scratchBytes(), or error.TileNotBuilt when plan() fails.
pub fn scratch(base: u64, l: Layer, rows: usize, slots: usize) !Scratch {
    return carve(base, l, rows, slots, l.dims * 4);
}

/// The pointers into one allocation of fusedBytes(); y is 0 (the down epilogue writes the caller's `ey` rows).
pub fn fusedScratch(base: u64, l: Layer, rows: usize, slots: usize) !Scratch {
    var sc = try carve(base, l, rows, slots, 0);
    sc.y = 0;
    return sc;
}

fn carve(base: u64, l: Layer, rows: usize, slots: usize, y_pair: usize) !Scratch {
    const p = rows * slots;
    const g_sk = try plan(l.dims, l.width, true);
    const d_sk = try plan(l.width, l.dims, false);
    const maxu = @min(p, l.experts);
    var at = base;
    const take = struct {
        fn f(a: *u64, bytes: usize) u64 {
            const r = a.*;
            a.* = r + align256(bytes);
            return r;
        }
    }.f;
    const xg = take(&at, p * l.dims * 2);
    const xu = take(&at, p * l.dims * 2);
    const xd = take(&at, p * l.width * 2);
    const z = take(&at, @max(2 * g_sk * l.width, d_sk * l.dims) * p * 4);
    const y = take(&at, p * y_pair);
    const ids = take(&at, maxu * 4);
    const count = take(&at, 4);
    const members = take(&at, maxu * rows * 4);
    return .{ .xg = xg, .xu = xu, .xd = xd, .z = z, .y = y, .ids = ids, .count = count, .members = members, .rows = rows, .slots = slots };
}

/// The loaded kernels.
pub const Experts = struct {
    mod: Module,
    group: Function,
    rot_in: Function,
    grouped: [3]Function, // one per codebook
    gateup: Function,
    down_combine: Function,
    wide: Function = undefined, // tf_exl3_grouped_wide_2: 32-member items by 64 columns, mul1
    capped: Function = undefined, // the gate/up epilogue for act_mode 3
    grouped_1_parity: Function = undefined, // parity-aware fallback for core mcg 128-col grouped kernel
    capped_parity: Function = undefined, // parity-aware gate/up epilogue for act_mode 3
    prompt: prompt.Kernels = undefined,
    plan_rotate: Function = undefined,
    plan_finish: Function = undefined,
    plan_finish_after: Function = undefined, // the same, the clamp on silu's output (experts.Layer.after: Ling)

    pub fn load(d: *const Driver) !Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var e: Experts = .{
            .mod = try Module.load(d, kernels.exl3_experts),
            .group = undefined,
            .rot_in = undefined,
            .grouped = undefined,
            .gateup = undefined,
            .down_combine = undefined,
        };
        errdefer e.mod.unload();
        e.prompt = try prompt.Kernels.resolve(e.mod);
        e.plan_rotate = try e.mod.function("tf_exl3_plan_rotate");
        e.plan_finish = try e.mod.function("tf_exl3_plan_finish");
        e.plan_finish_after = try e.mod.function("tf_exl3_plan_finish_after");
        e.group = try e.mod.function("tf_exl3_group");
        try e.group.allowDynamicShared(64 * 1024);
        e.rot_in = try e.mod.function("tf_exl3_experts_rot_in");
        e.grouped = .{
            try e.mod.function("tf_exl3_grouped_0"),
            try e.mod.function("tf_exl3_grouped_1"),
            try e.mod.function("tf_exl3_grouped_2"),
        };
        e.gateup = try e.mod.function("tf_exl3_gateup_epilogue");
        e.wide = try e.mod.function("tf_exl3_grouped_wide_2");
        e.capped = try e.mod.function("tf_exl3_gateup_capped");
        e.grouped_1_parity = try e.mod.function("tf_exl3_grouped_1_parity");
        e.capped_parity = try e.mod.function("tf_exl3_gateup_capped_parity");
        e.down_combine = try e.mod.function("tf_exl3_down_combine");
        return e;
    }

    pub fn unload(e: *Experts) void {
        e.mod.unload();
    }

    /// Per-slot FP32 outputs after the same BF16-up contract; the caller owns its routing-weight reduction.
    pub fn runSlots(e: *const Experts, s: Stream, l: Layer, x: u64, stride: usize, dtype: DType, pick: u64, rows: usize, sc: Scratch) !void {
        try e.run(s, l, x, stride, dtype, pick, 0, rows, 0, sc);
    }

    /// The routed experts of `rows` rows: group, rotate in, grouped gate/up, SwiGLU, grouped down, wts-weighted sum.
    pub fn run(e: *const Experts, s: Stream, l: Layer, x: u64, x_stride: usize, x_dtype: DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch) !void {
        try e.runWith(s, l, x, x_stride, x_dtype, pick, wts, rows, out, sc, 0, null);
    }

    /// run() on an item plan (`it`): the grouped kernels in standard mode, the slot rows in `ey` (0: scratch y).
    pub fn runWith(e: *const Experts, s: Stream, l: Layer, x: u64, x_stride: usize, x_dtype: DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch, ey: u64, it: ?Items) !void {
        const d = l.dims;
        const w = l.width;
        const slots = sc.slots;
        std.debug.assert(rows >= 1 and rows <= sc.rows);
        std.debug.assert(slots >= 1 and slots <= 32);
        std.debug.assert(l.experts >= 1 and l.experts <= 4096);
        // SwiGLU-OAI: Grouped only
        if (l.act_mode != 0 and l.act_mode != 1 and l.act_mode != 3) return error.BadExperts;
        if (l.parity_mode != 0) {
            if ((l.parity_mode != 1 and l.parity_mode != 2) or l.codebook != .mcg or l.act_mode != 3 or l.gu_stride != 0 or w < 256 or w % 128 != 0) return error.BadExperts;
        }
        const g_sk_plan = try plan(d, w, true);
        const g_sk = if (it) |i| (if (i.g_sk_override) |o| @min(o, g_sk_plan) else g_sk_plan) else g_sk_plan;
        const d_sk = try plan(w, d, false);
        if (l.parity_mode != 0 and d_sk != 1) return error.BadExperts;
        const p = rows * slots;
        const maxu = @min(p, l.experts);
        const mt = (rows + 15) / 16;
        const i32d = struct {
            fn f(v: usize) i32 {
                return @intCast(v);
            }
        }.f;
        // An item plan: the picks grouped into 16- or 32-pair items, the grouped kernels in standard mode.
        const items = it != null;
        const tile: usize = if (items) it.?.tile else 16;
        const wide = tile == 32; // 32-pair items take the wide kernel, built for mul1
        if (items and (it.?.plan.members == 0 or it.?.plan.items == 0 or it.?.plan.counts == 0)) return error.TileNotBuilt;
        if ((tile != 16 and !wide) or (wide and l.codebook != .mul1)) return error.TileNotBuilt;
        const nx: usize = if (items) @min(grouped.maxItems(p, l.experts + 1, tile), @min(p, l.experts + 1) + p / tile) else maxu; // grid x and nexp_max
        const mtu: usize = if (items) 1 else mt; // member tiles a program (one item, or ceil(rows/16))
        const uids = if (items) it.?.plan.items else sc.ids;
        const ucount = if (items) it.?.plan.counts else sc.count;
        const members = if (items) it.?.plan.members else sc.members;
        const maxm_a: i32 = if (items) i32d(tile) else i32d(rows);
        const base: Proj = if (wide)
            .{ .f = e.wide, .cols = 64 }
        else if (l.parity_mode != 0)
            .{ .f = e.grouped_1_parity, .cols = 128, .takes_parity = true }
        else
            .{ .f = e.grouped[@backingInt(l.codebook)], .cols = 128 };
        const pg: Proj = if (items and !wide) it.?.gu orelse base else base;
        const pd: Proj = if (items and !wide) it.?.dn orelse base else base;
        if (l.parity_mode != 0 and (!pg.takes_parity or !pd.takes_parity)) return error.BadExperts;
        if (pg.cols == 0 or pd.cols == 0 or w % pg.cols != 0 or d % pd.cols != 0) return error.TileNotBuilt;
        const std_a: i32 = if (items) 1 else 0;
        const skip_a: i32 = if (items) i32d(l.experts) else -1;

        if (items) {
            try it.?.router.route(s, pick, p, l.experts + 1, tile, it.?.plan);
        } else {
            var a: launch_.Args = .{};
            a.add(pick);
            a.add(sc.ids);
            a.add(sc.count);
            a.add(sc.members);
            a.add(i32d(rows));
            a.add(i32d(slots));
            a.add(i32d(l.experts));
            a.add(i32d(rows));
            try launch_.launch(e.group, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1024, .y = 1, .z = 1 }, .shared = @intCast(rows * slots * 4) }, s, &a);
        }

        if (items and it.?.rot_rows != null) {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(i32d(x_stride));
            r.add(@as(i32, @backingInt(x_dtype)));
            r.add(l.suh_g);
            r.add(sc.xg);
            r.add(i32d(d));
            try launch_.launch(it.?.rot_rows.?, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &r);
        } else {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(i32d(x_stride));
            r.add(@as(i32, @backingInt(x_dtype)));
            r.add(pick);
            r.add(l.suh_g);
            r.add(l.suh_u);
            r.add(sc.xg);
            r.add(sc.xu);
            r.add(i32d(d));
            r.add(i32d(slots));
            r.add(i32d(l.experts));
            try launch_.launch(e.rot_in, .{ .grid = .{ .x = @intCast(p), .y = @intCast(d / 128), .z = 2 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &r);
        }

        var g = groupedLaunchArgs(.{
            .x0 = sc.xg,
            .x1 = sc.xu,
            .tp0 = l.gate,
            .tp1 = l.up,
            .k2_0 = l.gate_k2,
            .k2_1 = l.up_k2,
            .uids = uids,
            .ucount = ucount,
            .members = members,
            .z = sc.z,
            .k = i32d(d),
            .n = i32d(w),
            .p = i32d(p),
            .sk = i32d(g_sk),
            .maxm = maxm_a,
            .slots = i32d(slots),
            .nexp_max = i32d(nx),
            .mats = 2,
            .ns = i32d(l.gu_stride),
            .standard = std_a,
            .skip = skip_a,
        }, pg.takes_parity, l.parity_mode);
        const gx: u32 = @intCast(nx);
        const gy: u32 = @intCast(w / pg.cols);
        try launch_.launch(pg.f, .{ .grid = .{ .x = if (pg.swap) gy else gx, .y = if (pg.swap) gx else gy, .z = @intCast(2 * g_sk * mtu) }, .block = .{ .x = pg.threads, .y = 1, .z = 1 }, .pdl = pg.pdl }, s, &g);

        var ep = epilogueLaunchArgs(.{
            .z = sc.z,
            .pick = pick,
            .svh_g = l.svh_g,
            .svh_u = l.svh_u,
            .suh_d = l.suh_d,
            .xd = sc.xd,
            .p = i32d(p),
            .n = i32d(w),
            .sk = i32d(g_sk),
            .experts = i32d(l.experts),
            .limit = l.limit,
            .act_mode = l.act_mode,
        }, l.caps, l.parity_mode);
        const ep_fn = if (l.act_mode == 3) (if (l.parity_mode != 0) e.capped_parity else e.capped) else e.gateup;
        try launch_.launch(ep_fn, .{ .grid = .{ .x = @intCast(p), .y = @intCast(w / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &ep);

        var dn = groupedLaunchArgs(.{
            .x0 = sc.xd,
            .x1 = sc.xd,
            .tp0 = l.down,
            .tp1 = l.down,
            .k2_0 = l.down_k2,
            .k2_1 = l.down_k2,
            .uids = uids,
            .ucount = ucount,
            .members = members,
            .z = sc.z,
            .k = i32d(w),
            .n = i32d(d),
            .p = i32d(p),
            .sk = i32d(d_sk),
            .maxm = maxm_a,
            .slots = i32d(slots),
            .nexp_max = i32d(nx),
            .mats = 1,
            .ns = 0,
            .standard = std_a,
            .skip = skip_a,
        }, pd.takes_parity, l.parity_mode);
        const dx: u32 = @intCast(nx);
        const dy: u32 = @intCast(d / pd.cols);
        try launch_.launch(pd.f, .{ .grid = .{ .x = if (pd.swap) dy else dx, .y = if (pd.swap) dx else dy, .z = @intCast(d_sk * mtu) }, .block = .{ .x = pd.threads, .y = 1, .z = 1 }, .pdl = pd.pdl }, s, &dn);

        var cb: launch_.Args = .{};
        cb.add(sc.z);
        cb.add(pick);
        cb.add(l.svh_d);
        cb.add(if (ey != 0) ey else sc.y); // ey: write the caller's routed slot rows in place (no copy back)
        cb.add(wts);
        cb.add(out);
        cb.add(i32d(p));
        cb.add(i32d(d));
        cb.add(i32d(d_sk));
        cb.add(i32d(l.experts));
        cb.add(i32d(slots));
        const dc = if (wts != 0 and ey == 0) (if (it) |i| i.combine orelse e.down_combine else e.down_combine) else e.down_combine;
        try launch_.launch(dc, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = @intCast(32 * slots), .y = 1, .z = 1 } }, s, &cb);
    }
};

test "the plan matches experts.py's for known shapes" {
    try std.testing.expectEqual(@as(u32, 4), try plan(4096, 2048, true)); // GLM_GATEUP
    try std.testing.expectEqual(@as(u32, 1), try plan(2048, 4096, false)); // GLM_DOWN
    try std.testing.expectEqual(@as(u32, 4), try plan(512, 256, true));
    try std.testing.expectEqual(@as(u32, 1), try plan(256, 512, false));
    try std.testing.expectError(error.TileNotBuilt, plan(300, 256, true));
}

test "the scratch layout is 256-aligned and covered by scratchBytes" {
    const l: Layer = .{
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
        .experts = 9,
        .dims = 512,
        .width = 256,
        .codebook = .mul1,
    };
    const bytes = try scratchBytes(l, 64, 8);
    var buf: [4096]u8 align(256) = undefined;
    const sc = try scratch(@intFromPtr(&buf), l, 64, 8);
    try std.testing.expectEqual(@as(u64, @intFromPtr(&buf)), sc.xg);
    try std.testing.expectEqual(@as(u64, 0), sc.xg % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.xu % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.xd % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.z % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.y % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.ids % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.count % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.members % 256);
    try std.testing.expectEqual(@as(usize, @intFromPtr(&buf) + bytes), sc.members + @as(usize, 9) * 64 * 4);
}

test "GroupedArgs and CappedArgs pack as single struct params with parity_mode at ptrs[1]" {
    const ga: GroupedArgs = .{
        .x0 = 0x1000,
        .x1 = 0x2000,
        .tp0 = 0x3000,
        .tp1 = 0x4000,
        .k2_0 = 0x5000,
        .k2_1 = 0x6000,
        .uids = 0x7000,
        .ucount = 0x8000,
        .members = 0x9000,
        .z = 0xa000,
        .k = 4608,
        .n = 640,
        .p = 8,
        .sk = 1,
        .maxm = 16,
        .slots = 8,
        .nexp_max = 8,
        .mats = 2,
        .ns = 0,
        .standard = 1,
        .skip = 384,
    };
    for ([_]i32{ 0, 1, 2 }) |pm| {
        var g = groupedLaunchArgs(ga, true, pm);
        try std.testing.expectEqual(@as(usize, 2), g.count);
        try std.testing.expectEqual(@as(u16, 128), g.sizes[0]);
        try std.testing.expectEqual(@as(u16, 4), g.sizes[1]);
        const ptrs = g.pointers().?;
        const got_ga = @as(*const GroupedArgs, @ptrCast(@alignCast(ptrs[0].?))).*;
        try std.testing.expectEqual(ga, got_ga);
        const got_pm = @as(*const i32, @ptrCast(@alignCast(ptrs[1].?))).*;
        try std.testing.expectEqual(pm, got_pm);
        try std.testing.expectEqual(@as(?u64, @intCast(pm)), g.integer(1));
    }
    const g_no_parity = groupedLaunchArgs(ga, false, 1);
    try std.testing.expectEqual(@as(usize, 1), g_no_parity.count);
    try std.testing.expectEqual(@as(u16, 128), g_no_parity.sizes[0]);

    const gua: GateUpArgs = .{
        .z = 0xb000,
        .pick = 0xc000,
        .svh_g = 0xd000,
        .svh_u = 0xe000,
        .suh_d = 0xf000,
        .xd = 0x10000,
        .p = 8,
        .n = 640,
        .sk = 1,
        .experts = 384,
        .limit = 0,
        .act_mode = 3,
    };
    const caps = [2]f32{ 20.0, 20.0 };
    for ([_]i32{ 1, 2 }) |pm| {
        var ep = epilogueLaunchArgs(gua, caps, pm);
        try std.testing.expectEqual(@as(usize, 2), ep.count);
        try std.testing.expectEqual(@as(u16, 80), ep.sizes[0]);
        try std.testing.expectEqual(@as(u16, 4), ep.sizes[1]);
        const ptrs = ep.pointers().?;
        const got_ca = @as(*const CappedArgs, @ptrCast(@alignCast(ptrs[0].?))).*;
        try std.testing.expectEqual(gua, got_ca.g);
        try std.testing.expectEqual(caps[0], got_ca.gate_cap);
        try std.testing.expectEqual(caps[1], got_ca.up_cap);
        const got_pm = @as(*const i32, @ptrCast(@alignCast(ptrs[1].?))).*;
        try std.testing.expectEqual(pm, got_pm);
        try std.testing.expectEqual(@as(?u64, @intCast(pm)), ep.integer(1));
    }
    const ep_no_parity = epilogueLaunchArgs(gua, caps, 0);
    try std.testing.expectEqual(@as(usize, 1), ep_no_parity.count);
    try std.testing.expectEqual(@as(u16, 80), ep_no_parity.sizes[0]);

    var gua_std = gua;
    gua_std.act_mode = 0;
    const ep_std = epilogueLaunchArgs(gua_std, caps, 0);
    try std.testing.expectEqual(@as(usize, 1), ep_std.count);
    try std.testing.expectEqual(@as(u16, 72), ep_std.sizes[0]);
}
