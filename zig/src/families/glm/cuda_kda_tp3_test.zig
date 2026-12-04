//! Real KDA projection dispatch with a recording CUDA driver, including uneven head shares.
const std = @import("std");
const cuda = @import("cuda");
const kda = @import("cuda_kda_block.zig");
const glue = @import("cuda_glue.zig");
const mm = @import("cuda_mm.zig");
const shard = @import("cuda_shard.zig");
const Config = @import("config.zig").Config;
const Capture = struct {
    const Call = struct { id: usize, x: u64, w: u64, ldx: u64, n: u64, k: u64, rows: u64 };
    var calls: [32]Call = undefined;
    var count: usize = 0;
    fn arg(args: ?[*]?*anyopaque, index: usize, wide: bool) u64 {
        const p: [*]const u8 = @ptrCast(args.?[index].?);
        return if (wide) std.mem.readInt(u64, p[0..8], .little) else std.mem.readInt(u32, p[0..4], .little);
    }
    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const id = @intFromPtr(f);
        if (id == 3 or id == 6) return cuda.abi.success;
        const tiled = id == 1 or id == 2;
        const row = id == 5;
        calls[count] = .{
            .id = id,
            .x = arg(args, 0, true),
            .w = arg(args, if (tiled) 2 else 1, true),
            .ldx = arg(args, if (tiled) 1 else if (row) 4 else 5, true),
            .n = arg(args, if (tiled) 8 else if (row) 5 else 6, !tiled),
            .k = arg(args, if (tiled) 9 else if (row) 6 else 7, !tiled),
            .rows = arg(args, if (tiled) 7 else if (row) 3 else 4, !tiled),
        };
        count += 1;
        return cuda.abi.success;
    }
};
fn function(d: *const cuda.Driver, id: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(id) };
}
fn layer(heads: usize, dims: usize) kda.Layer {
    return .{ .proj = .{ .bf16 = 0x100000000 }, .fb = 0x200000000, .gb = 0x300000000, .o = .{ .bf16 = 0x400000000 }, .conv_w = 0, .a_log = 0, .dt_bias = 0, .norm_w = 0, .eps = 1e-6, .lower = -5, .heads = heads, .dims = dims };
}
test "GLM TP3: real KDA projections accept uneven shares and retain aligned tiled dispatch" {
    const c = Config{};
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(Capture.launch);
    d.func_name = null;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var kernels: mm.Kernels = .{ .by_rows = @splat(function(&d, 1)), .prompt = function(&d, 2), .reduce = function(&d, 3), .pdl = false, .packed_rows = undefined, .tile = undefined, .tile_packed = undefined };
    var raw: glue.Kernels = undefined;
    raw.bmm_decode = function(&d, 4);
    raw.bmm_rows = function(&d, 5);
    raw.slice_sum = function(&d, 6);
    const scratch: kda.Scratch = .{ .p = 0x500000000, .ka = 0x600000000, .kg = 0x700000000, .mm_part = 0x800000000, .saves = undefined, .wide = undefined };
    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |world| for (0..world) |rank| {
        const share = try shard.Share.of(&c, rank, world);
        const l = layer(share.kda.len(), c.hidden);
        const width = l.width();
        const aligned = l.heads % 8 == 0;
        if (world == 3) try std.testing.expectEqual(@as(usize, if (rank == 0) 8726 else 8341), width);
        for ([_]usize{ 1, 17, 64, 65, 127, 128, 2066 }) |rows| for ([_]bool{ false, true }) |prompt| {
            Capture.count = 0;
            try kda.project(.{ .glue = &raw, .mm = &kernels, .prompt = prompt }, stream, l, scratch, 0x900000000, c.hidden, rows);
            const weights = [_]u64{ l.proj.bf16, l.fb, l.gb };
            const xs = [_]u64{ 0x900000000, scratch.p + 3 * l.heads * 128 * 2, scratch.p + (3 * l.heads * 128 + 128) * 2 };
            const strides = [_]usize{ c.hidden, width, width };
            const ns = [_]usize{ width, l.heads * 128, l.heads * 128 };
            const ks = [_]usize{ c.hidden, 128, 128 };
            const per: usize = if (aligned and !prompt and rows > 64 and rows < 128) 2 else 1;
            try std.testing.expectEqual(3 * per, Capture.count);
            for (weights, xs, strides, ns, ks) |w, x, stride, n, k| {
                var done: usize = 0;
                var found: usize = 0;
                for (Capture.calls[0..Capture.count]) |call| if (call.w == w) {
                    try std.testing.expectEqual(aligned, call.id == 1 or call.id == 2);
                    try std.testing.expectEqual(x + done * stride * 2, call.x);
                    try std.testing.expectEqual(@as(u64, stride), call.ldx);
                    try std.testing.expectEqual(@as(u64, n), call.n);
                    try std.testing.expectEqual(@as(u64, k), call.k);
                    done += @intCast(call.rows);
                    found += 1;
                };
                try std.testing.expectEqual(rows, done);
                try std.testing.expectEqual(per, found);
            }
        };
    };
}

test "GLM TP3: KDA WY dispatches strictly on prompt flag (G4) and respects TF_GLM_KDA_WY=0 fallback" {
    const Rec = struct {
        var ids: [8]usize = undefined;
        var grids: [8][3]u32 = undefined;
        var blocks: [8]u32 = undefined;
        var shared: [8]u32 = undefined;
        var n: usize = 0;
        fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, smem: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            ids[n] = @intFromPtr(f);
            grids[n] = .{ gx, gy, gz };
            blocks[n] = bx;
            shared[n] = smem;
            n += 1;
            return cuda.abi.success;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Rec.launch;
    d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(Rec.launch);
    d.func_name = null;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const ks: cuda.kda.Kernels = .{
        .chain = function(&d, 10),
        .replay = function(&d, 11),
        .replay_layers = function(&d, 12),
        .prep = function(&d, 13),
        .step = function(&d, 14),
        .out = function(&d, 15),
        .wy = function(&d, 16),
        .fused_prefill = function(&d, 17),
        .pdl = false,
    };
    const l = layer(32, 4096);
    const scratch: kda.Scratch = .{
        .p = 0x10000,
        .ka = 0x20000,
        .kg = 0x30000,
        .saves = .{ .out = 0x40000, .state_out = 0x50000, .k = 0x60000, .v = 0x70000, .g = 0x80000, .b = 0x90000 },
        .wide = .{ .q = 0xa0000, .y = 0xb0000 },
        .mm_part = 0xc0000,
    };

    // Prompt + TF_GLM_KDA_WY=1: WY kernel dispatches for ANY row count (1, 17, 63, 64, 65, 2048, 4096 -> G4)
    for ([_]usize{ 1, 17, 63, 64, 65, 2048, 4096 }) |rows| {
        Rec.n = 0;
        try kda.chainRows(&ks, stream, l, scratch, rows, 0xd0000, 0xe0000, false, true, true);
        try std.testing.expectEqual(@as(usize, 1), Rec.n);
        try std.testing.expectEqual(@as(usize, 16), Rec.ids[0]);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, Rec.grids[0]);
        try std.testing.expectEqual(@as(u32, 512), Rec.blocks[0]);
        try std.testing.expectEqual(@as(u32, 95872), Rec.shared[0]);
    }

    // Prompt + TF_GLM_KDA_WY=0 (default bit-exact): fused_prefill dispatches for ANY row count!
    for ([_]usize{ 1, 17, 63, 64, 65, 2048, 4096 }) |rows| {
        Rec.n = 0;
        try kda.chainRows(&ks, stream, l, scratch, rows, 0xd0000, 0xe0000, false, true, false);
        try std.testing.expectEqual(@as(usize, 1), Rec.n);
        try std.testing.expectEqual(@as(usize, 17), Rec.ids[0]);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, Rec.grids[0]);
        try std.testing.expectEqual(@as(u32, 1024), Rec.blocks[0]);
        try std.testing.expectEqual(@as(u32, 0), Rec.shared[0]);
    }

    // Decode (prompt=false) at rows >= 64: clean fallback to stock 3-kernel prep/step/out (writes k/v/g/b saves)
    Rec.n = 0;
    try kda.chainRows(&ks, stream, l, scratch, 2048, 0xd0000, 0xe0000, false, false, false);
    try std.testing.expectEqual(@as(usize, 3), Rec.n);
    try std.testing.expectEqualSlices(usize, &.{ 13, 14, 15 }, Rec.ids[0..3]);

    // Decode (prompt=false) at rows < 64: wide=false -> chain; wide=true -> prep/step/out
    Rec.n = 0;
    try kda.chainRows(&ks, stream, l, scratch, 8, 0xd0000, 0xe0000, false, false, false);
    try std.testing.expectEqual(@as(usize, 1), Rec.n);
    try std.testing.expectEqual(@as(usize, 10), Rec.ids[0]);

    Rec.n = 0;
    try kda.chainRows(&ks, stream, l, scratch, 8, 0xd0000, 0xe0000, true, false, false);
    try std.testing.expectEqual(@as(usize, 3), Rec.n);
    try std.testing.expectEqualSlices(usize, &.{ 13, 14, 15 }, Rec.ids[0..3]);

    // Smaller-smem device (ks.wy == null): prompt with wy=true falls back cleanly to bit-exact fused_prefill;
    // when fused_prefill == null too, falls back to stock prep/step/out.
    var no_wy = ks;
    no_wy.wy = null;
    Rec.n = 0;
    try kda.chainRows(&no_wy, stream, l, scratch, 2048, 0xd0000, 0xe0000, false, true, true);
    try std.testing.expectEqual(@as(usize, 1), Rec.n);
    try std.testing.expectEqual(@as(usize, 17), Rec.ids[0]);

    no_wy.fused_prefill = null;
    Rec.n = 0;
    try kda.chainRows(&no_wy, stream, l, scratch, 2048, 0xd0000, 0xe0000, false, true, true);
    try std.testing.expectEqual(@as(usize, 3), Rec.n);
    try std.testing.expectEqualSlices(usize, &.{ 13, 14, 15 }, Rec.ids[0..3]);
}
