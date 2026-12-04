//! Calls the production encoder and its frozen predecessor through the same recording driver.
const std = @import("std");
const cuda = @import("root.zig");
const kda = @import("kda.zig");
const old = @import("kda_pre_shared_test.zig");
const Record = struct {
    id: usize = 0,
    grid: [3]u32 = @splat(0),
    block: [3]u32 = @splat(0),
    shared: u32 = 0,
    stream: usize = 0,
    args: [24]u64 = @splat(0),
};
const Capture = struct {
    var calls: [3]Record = undefined;
    var count: usize = 0;
    var symbols: usize = 0;
    fn get(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
        const names = [_][]const u8{ "chain", "replay", "replay_layers", "prep", "step", "out" };
        inline for (names, 1..) |suffix, id| if (std.mem.eql(u8, std.mem.span(name), "tf_glm_kda_" ++ suffix)) {
            out.* = @ptrFromInt(id);
            symbols += 1;
            return 0;
        };
        return 500;
    }
    fn launch(f: cuda.abi.Function, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const id = @intFromPtr(f);
        const widths: []const u8 = switch (id) {
            1 => &.{ 4, 8, 4, 4, 8, 4, 8, 4, 8, 8, 8, 8, 8, 8, 4, 4, 4, 8, 8, 8, 8, 8, 8 },
            2 => &.{ 4, 8, 8, 8, 8, 8, 4, 8 },
            3 => &.{ 4, 8, 8, 8, 8, 8, 8, 8, 8, 4, 8 },
            4 => &.{ 4, 8, 4, 4, 8, 4, 8, 8, 8, 8, 4, 8, 8, 8, 8, 8 },
            5 => &.{ 4, 8, 8, 8, 8, 8, 8, 4, 8, 8 },
            6 => &.{ 4, 8, 8, 4, 8, 4, 8 },
            else => unreachable,
        };
        var r: Record = .{ .id = id, .grid = .{ gx, gy, gz }, .block = .{ bx, by, bz }, .shared = shared, .stream = @intFromPtr(stream) };
        for (widths, 0..) |width, i| {
            const p: [*]const u8 = @ptrCast(args.?[i].?);
            r.args[i] = if (width == 8) std.mem.readInt(u64, p[0..8], .little) else std.mem.readInt(u32, p[0..4], .little);
        }
        calls[count] = r;
        count += 1;
        return 0;
    }
};
fn cast(comptime T: type, from: anytype) T {
    var to: T = undefined;
    inline for (@typeInfo(T).@"struct".field_names) |name| @field(to, name) = @field(from, name);
    return to;
}
fn equal(expected: []const Record) !void {
    try std.testing.expectEqual(expected.len, Capture.count);
    for (expected, Capture.calls[0..Capture.count]) |a, b| try std.testing.expectEqualDeep(a, b);
}

test "shared KDA: fused, wide, cuts and layered replay preserve every predecessor launch byte" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuModuleGetFunction = Capture.get;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x1234) };
    Capture.symbols = 0;
    const ks = try kda.Kernels.load(.{ .d = &d, .handle = null });
    try std.testing.expectEqual(@as(usize, 6), Capture.symbols);
    try std.testing.expect(!ks.pdl); // a default load launches plain (cuLaunchKernel, as captured below)
    const prev = cast(old.Kernels, ks);
    const s: kda.Saves = .{ .out = 0x100000001, .state_out = 0x200000002, .k = 0x300000003, .v = 0x400000004, .g = 0x500000005, .b = 0x600000006 };
    const w: kda.Wide = .{ .q = 0x700000007, .y = 0x800000008 };
    for ([_]usize{ 1, 21, 22, 32, 64 }) |heads| for ([_]usize{ 1, 3, 8, 16, 63, 64, 65, 70, 2048, 4096 }) |rows| {
        const n = heads * kda.dk;
        const c: kda.Chain = .{ .heads = heads, .p = 0x900000009, .p_stride = 3 * n + 256 + heads + 7, .b_off = 3 * n + 256, .a = 0xa0000000a, .a_stride = n + 9, .g = 0xb0000000b, .g_stride = n + 11, .conv_state = 0xc0000000c, .conv_w = 0xd0000000d, .state_in = 0xe0000000e, .a_log = 0xf0000000f, .dt_bias = 0x1000000010, .norm_w = 0x1100000011, .eps = 1e-6, .lower = -5 };
        for ([_]bool{ false, true }) |wide| {
            Capture.count = 0;
            try old.chain(&prev, stream, cast(old.Chain, c), rows, cast(old.Saves, s), if (wide) cast(old.Wide, w) else null);
            const expected = Capture.calls;
            const count = Capture.count;
            Capture.count = 0;
            try kda.chain(&ks, stream, c, rows, s, if (wide) w else null);
            try equal(expected[0..count]);
        }
        for ([_]usize{ 0, 1, rows - 1, rows }) |keep| {
            Capture.count = 0;
            try old.replay(&prev, stream, c.state_in, s.k, s.v, s.g, s.b, keep, heads, s.state_out);
            const expected = Capture.calls;
            Capture.count = 0;
            try kda.replay(&ks, stream, c.state_in, s.k, s.v, s.g, s.b, keep, heads, s.state_out);
            try equal(expected[0..1]);
            const rp: kda.Replay = .{ .state_in = c.state_in, .state_stride = heads * kda.dk * kda.dv, .k = s.k, .v = s.v, .g = s.g, .b = s.b, .kv_stride = rows * n, .b_stride = rows * heads, .state_out = s.state_out };
            for ([_]usize{ 1, 3, 72 }) |layers| {
                Capture.count = 0;
                try old.replayLayers(&prev, stream, rp, keep, heads, layers);
                const batch = Capture.calls;
                Capture.count = 0;
                try kda.replayLayers(&ks, stream, rp, keep, heads, layers);
                try equal(batch[0..1]);
            }
        }
    };
}

test "shared KDA: malformed geometry refuses before the driver is touched" {
    const ks: kda.Kernels = undefined;
    const stream: cuda.Stream = undefined;
    var c: kda.Chain = .{ .heads = 1, .p = 0, .p_stride = 385, .b_off = 384, .a = 0, .a_stride = 128, .g = 0, .g_stride = 128, .conv_state = 0, .conv_w = 0, .state_in = 0, .a_log = 0, .dt_bias = 0, .norm_w = 0, .eps = 1e-6, .lower = -5 };
    const saves: kda.Saves = undefined;
    Capture.count = 0;
    try std.testing.expectError(error.KdaShape, kda.chain(&ks, stream, c, 0, saves, null));
    c.heads = 0;
    try std.testing.expectError(error.KdaShape, kda.chain(&ks, stream, c, 1, saves, null));
    c.heads = 1;
    c.a_stride = 127;
    try std.testing.expectError(error.KdaShape, kda.chain(&ks, stream, c, 1, saves, null));
    c.a_stride = 128;
    c.b_off = 383;
    try std.testing.expectError(error.KdaShape, kda.chain(&ks, stream, c, 1, saves, null));
    c.b_off = 384;
    c.p_stride = 384;
    try std.testing.expectError(error.KdaShape, kda.chain(&ks, stream, c, 1, saves, null));
    try std.testing.expectError(error.KdaShape, kda.replay(&ks, stream, 0, 0, 0, 0, 0, 1, 0, 0));
    try std.testing.expectError(error.KdaShape, kda.replayLayers(&ks, stream, undefined, 1, 1, 0));
    try std.testing.expectEqual(@as(usize, 0), Capture.count);
}

test "shared KDA: a model's head widths and conv taps other than the kernels' are refused" {
    try kda.geometry(128, 128, 4);
    for ([_][3]usize{ .{ 64, 128, 4 }, .{ 128, 64, 4 }, .{ 256, 256, 4 }, .{ 128, 128, 3 }, .{ 128, 128, 5 }, .{ 0, 0, 0 } }) |g|
        try std.testing.expectError(error.KdaGeometry, kda.geometry(g[0], g[1], g[2]));
}

test "shared KDA: chunkwise WY loads with allowDynamicShared(95872), launches exact 19-arg ABI, and tolerates unsupported smem" {
    const WyCapture = struct {
        var optin_attr: cuda.abi.FunctionAttribute = @enumFromInt(0);
        var optin_bytes: c_int = 0;
        var optin_ok: bool = true;
        var calls: usize = 0;
        var last: Record = .{};

        fn get(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
            const span = std.mem.span(name);
            const names = [_][]const u8{ "chain", "replay", "replay_layers", "prep", "step", "out", "wy_c32_bf16_3t", "fused_prefill" };
            inline for (names, 1..) |suffix, id| if (std.mem.eql(u8, span, "tf_glm_kda_" ++ suffix)) {
                out.* = @ptrFromInt(id);
                return 0;
            };
            return 500;
        }
        fn setAttr(_: cuda.abi.Function, attr: cuda.abi.FunctionAttribute, val: c_int) callconv(.c) cuda.abi.Result {
            optin_attr = attr;
            optin_bytes = val;
            return if (optin_ok) 0 else 1;
        }
        fn errName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "CUDA_ERROR_INVALID_VALUE";
            return 0;
        }
        fn errStr(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "invalid value";
            return 0;
        }
        fn launch(f: cuda.abi.Function, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            const widths = [_]u8{ 4, 8, 4, 4, 8, 4, 8, 4, 8, 8, 8, 8, 8, 8, 4, 4, 4, 8, 8 };
            var r: Record = .{ .id = @intFromPtr(f), .grid = .{ gx, gy, gz }, .block = .{ bx, by, bz }, .shared = shared, .stream = @intFromPtr(stream) };
            for (widths, 0..) |w, i| {
                const p: [*]const u8 = @ptrCast(args.?[i].?);
                r.args[i] = if (w == 8) std.mem.readInt(u64, p[0..8], .little) else std.mem.readInt(u32, p[0..4], .little);
            }
            last = r;
            calls += 1;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuModuleGetFunction = WyCapture.get;
    d.api.cuFuncSetAttribute = WyCapture.setAttr;
    d.api.cuLaunchKernel = WyCapture.launch;
    d.api.cuGetErrorName = WyCapture.errName;
    d.api.cuGetErrorString = WyCapture.errStr;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x5678) };

    WyCapture.optin_ok = true;
    WyCapture.optin_bytes = 0;
    const ks = try kda.Kernels.load(.{ .d = &d, .handle = null });
    try std.testing.expect(ks.wy != null);
    try std.testing.expectEqual(cuda.abi.FunctionAttribute.max_dynamic_shared_size_bytes, WyCapture.optin_attr);
    try std.testing.expectEqual(@as(c_int, 95872), WyCapture.optin_bytes);

    const heads: usize = 32;
    const n = heads * kda.dk;
    const c: kda.Chain = .{
        .heads = heads,
        .p = 0x1111,
        .p_stride = 3 * n + 256 + heads,
        .b_off = 3 * n + 256,
        .a = 0x2222,
        .a_stride = n,
        .g = 0x3333,
        .g_stride = n,
        .conv_state = 0x4444,
        .conv_w = 0x5555,
        .state_in = 0x6666,
        .a_log = 0x7777,
        .dt_bias = 0x8888,
        .norm_w = 0x9999,
        .eps = 1e-5,
        .lower = -5.0,
    };
    for ([_]usize{ 1, 31, 32, 33, 63, 64, 65, 2048, 4096 }) |rows| {
        WyCapture.calls = 0;
        try kda.wy(&ks, stream, c, rows, 0xaaaa, 0xbbbb);
        try std.testing.expectEqual(@as(usize, 1), WyCapture.calls);
        try std.testing.expectEqual(@as(usize, 7), WyCapture.last.id);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, WyCapture.last.grid);
        try std.testing.expectEqual([3]u32{ 512, 1, 1 }, WyCapture.last.block);
        try std.testing.expectEqual(@as(u32, 95872), WyCapture.last.shared);
        try std.testing.expectEqual(@as(u64, heads), WyCapture.last.args[0]);
        try std.testing.expectEqual(@as(u64, 0x1111), WyCapture.last.args[1]);
        try std.testing.expectEqual(@as(u64, 0x6666), WyCapture.last.args[10]);
        try std.testing.expectEqual(@as(u64, rows), WyCapture.last.args[16]);
        try std.testing.expectEqual(@as(u64, 0xaaaa), WyCapture.last.args[17]);
        try std.testing.expectEqual(@as(u64, 0xbbbb), WyCapture.last.args[18]);
    }

    // Smaller-smem device: cuFuncSetAttribute failure leaves wy == null without failing Kernels.load.
    var no_wy = ks;
    no_wy.wy = null;
    try std.testing.expectError(error.FormatNotLoaded, kda.wy(&no_wy, stream, c, 64, 0xaaaa, 0xbbbb));

    // W3-3 (L7b-Exact) bit-exact fused prefill launch ABI
    try std.testing.expect(ks.fused_prefill != null);
    for ([_]usize{ 1, 31, 32, 33, 63, 64, 65, 2048, 4096 }) |rows| {
        WyCapture.calls = 0;
        try kda.fusedPrefill(&ks, stream, c, rows, 0xaaaa, 0xbbbb);
        try std.testing.expectEqual(@as(usize, 1), WyCapture.calls);
        try std.testing.expectEqual(@as(usize, 8), WyCapture.last.id);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, WyCapture.last.grid);
        try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, WyCapture.last.block);
        try std.testing.expectEqual(@as(u32, 0), WyCapture.last.shared);
        try std.testing.expectEqual(@as(u64, heads), WyCapture.last.args[0]);
        try std.testing.expectEqual(@as(u64, rows), WyCapture.last.args[16]);
        try std.testing.expectEqual(@as(u64, 0xaaaa), WyCapture.last.args[17]);
        try std.testing.expectEqual(@as(u64, 0xbbbb), WyCapture.last.args[18]);
    }
    var no_fp = ks;
    no_fp.fused_prefill = null;
    try std.testing.expectError(error.FormatNotLoaded, kda.fusedPrefill(&no_fp, stream, c, 64, 0xaaaa, 0xbbbb));
}

test "shared KDA: batchChain packs up to 16 segment descriptors by value and launches grid=(H, 1, S)" {
    const BatchCap = struct {
        var calls: usize = 0;
        var id: usize = 0;
        var grid: [3]u32 = .{ 0, 0, 0 };
        var block: [3]u32 = .{ 0, 0, 0 };
        var out_ptr: u64 = 0;
        var seg0: kda.BatchSeg = .{};
        var seg7: kda.BatchSeg = .{};

        fn get(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
            const span = std.mem.span(name);
            const names = [_][]const u8{ "chain", "replay", "replay_layers", "prep", "step", "out", "wy_c32_bf16_3t", "fused_prefill", "batch_chain" };
            inline for (names, 1..) |suffix, idx| if (std.mem.eql(u8, span, "tf_glm_kda_" ++ suffix)) {
                out.* = @ptrFromInt(idx);
                return 0;
            };
            return 500;
        }
        fn setAttr(_: cuda.abi.Function, _: cuda.abi.FunctionAttribute, _: c_int) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn launch(f: cuda.abi.Function, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, _: u32, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            calls += 1;
            id = @intFromPtr(f);
            grid = .{ gx, gy, gz };
            block = .{ bx, by, bz };
            const p14: *const u64 = @ptrCast(@alignCast(args.?[14].?));
            out_ptr = p14.*;
            const ps: *const kda.BatchSegs = @ptrCast(@alignCast(args.?[15].?));
            seg0 = ps.seg[0];
            seg7 = ps.seg[7];
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuModuleGetFunction = BatchCap.get;
    d.api.cuFuncSetAttribute = BatchCap.setAttr;
    d.api.cuLaunchKernel = BatchCap.launch;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x7777) };
    const ks = try kda.Kernels.load(.{ .d = &d, .handle = null });
    try std.testing.expect(ks.batch_chain != null);

    const heads: usize = 32;
    const n = heads * kda.dk;
    const common: kda.BatchCommon = .{
        .p = 0x1000,
        .p_stride = 3 * n + 256 + heads,
        .b_off = 3 * n + 256,
        .a = 0x2000,
        .a_stride = n,
        .g = 0x3000,
        .g_stride = n,
        .conv_w = 0x4000,
        .a_log = 0x5000,
        .dt_bias = 0x6000,
        .norm_w = 0x7000,
        .eps = 1e-6,
        .lower = -5.0,
        .heads = heads,
        .out = 0x8888,
    };
    var segs: [8]kda.BatchSeg = undefined;
    for (&segs, 0..) |*sg, i| {
        sg.* = .{
            .conv = 0x10000 + i * 0x100,
            .state_in = 0x20000 + i * 0x100,
            .state_out = 0x30000 + i * 0x100,
            .proj_dst = 0x40000 + i * 0x100,
            .k_save = 0x50000 + i * 0x100,
            .v_save = 0x60000 + i * 0x100,
            .g_save = 0x70000 + i * 0x100,
            .b_save = 0x80000 + i * 0x100,
            .row0 = @intCast(i * 3),
            .rows = 3,
        };
    }
    BatchCap.calls = 0;
    try kda.batchChain(&ks, stream, common, &segs);
    try std.testing.expectEqual(@as(usize, 1), BatchCap.calls);
    try std.testing.expectEqual(@as(usize, 9), BatchCap.id);
    try std.testing.expectEqual([3]u32{ 32, 1, 8 }, BatchCap.grid);
    try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, BatchCap.block);
    try std.testing.expectEqual(@as(u64, 0x8888), BatchCap.out_ptr);
    try std.testing.expectEqual(@as(u64, 0x40000), BatchCap.seg0.proj_dst);
    try std.testing.expectEqual(@as(i32, 21), BatchCap.seg7.row0);
    try std.testing.expectEqual(@as(i32, 3), BatchCap.seg7.rows);

    try std.testing.expectError(error.KdaShape, kda.batchChain(&ks, stream, common, &.{}));
    var too_many: [17]kda.BatchSeg = @splat(.{ .rows = 1 });
    try std.testing.expectError(error.KdaShape, kda.batchChain(&ks, stream, common, &too_many));
    var no_bc = ks;
    no_bc.batch_chain = null;
    try std.testing.expectError(error.FormatNotLoaded, kda.batchChain(&no_bc, stream, common, &segs));
}
