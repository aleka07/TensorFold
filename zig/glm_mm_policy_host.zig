const std = @import("std");
const cuda = @import("cuda");
const mm = @import("mm");
const kernels: mm.Kernels = .{
    .by_rows = .{ .{ .id = 16 }, .{ .id = 32 }, .{ .id = 64 }, .{ .id = 128 } },
    .packed_rows = @splat(.{ .{ .id = 16 }, .{ .id = 32 }, .{ .id = 64 }, .{ .id = 128 } }),
    .prompt = .{ .id = 512 },
    .reduce = .{ .id = 1024 },
    .tile = .{},
    .tile_packed = @splat(.{}),
    .pdl = false,
};
test "verify and draft windows keep shape-selected split K at every width" {
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 2, 3, 4, 8, 16, 17, 31, 32 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&kernels, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, false);
        try std.testing.expectEqual(@as(usize, 2), cuda.count);
        try std.testing.expectEqual(@as(u32, 4), cuda.configs[0].grid.z);
        try std.testing.expectEqual(@as(u32, 1024), cuda.symbols[1]);
    };
}
test "prompt flag chooses one K slice even for one row, alone or many" {
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 3, 16, 64, 127, 128, 129, 2048 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&kernels, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(@as(u32, 1), cuda.configs[0].grid.z);
        try std.testing.expectEqual(@as(u32, 256), cuda.configs[0].block.x);
    };
}

test "fixed K prompt experiment uses the same shape split across bucket, offset and tail boundaries" {
    var k = kernels;
    k.prompt_fixed_k = true;
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096 + 7 * 2048 * 2, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, true);
        try std.testing.expectEqual(@as(usize, 2 * ((rows + 63) / 64)), cuda.count);
        var i: usize = 0;
        while (i < cuda.count) : (i += 2) {
            try std.testing.expectEqual(@as(u32, 4), cuda.configs[i].grid.z);
            try std.testing.expectEqual(@as(u32, 1024), cuda.symbols[i + 1]);
        }
    };
    try std.testing.expect(!kernels.prompt_fixed_k);
}

test "L7a W8A8 dispatches strictly on prompt && bits == 8 && w8a8 != null regardless of row count (G4)" {
    var k = kernels;
    k.quant_i8 = .{ .id = 2001 };
    k.mm8i_128 = .{ .id = 2002 };
    const sc: mm.W8a8Scratch = .{ .xq = 0x10000, .xa = 0x20000, .exceptional = 0x30000, .max_rows = 4096, .max_k = 8192 };

    // Prompt + bits == 8 + scratch: quant_i8 + mm8i_128 for EVERY row count (1..4096)
    for ([_]usize{ 1, 3, 17, 64, 128, 2048, 4096 }) |rows| {
        cuda.count = 0;
        try mm.matmulWith(&k, .{}, 4096, 4096, .{ .w = 8192, .s = 12288, .n = 12576, .k = 4096, .bits = 8 }, 16384, 32768, rows, false, true, sc);
        try std.testing.expectEqual(@as(usize, 2), cuda.count);
        try std.testing.expectEqual(@as(u32, 2001), cuda.symbols[0]);
        try std.testing.expectEqual(@as(u32, @intCast(rows)), cuda.configs[0].grid.x);
        try std.testing.expectEqual(@as(u32, 16), cuda.configs[0].grid.y); // (4096/64 + 3)/4 = 16
        try std.testing.expectEqual(@as(u32, 128), cuda.configs[0].block.x);
        try std.testing.expectEqual(@as(u32, 2002), cuda.symbols[1]);
        const expected_blocks: u32 = @intCast(((rows + 127) / 128) * ((12576 + 63) / 64));
        try std.testing.expectEqual(expected_blocks, cuda.configs[1].grid.x);
        try std.testing.expectEqual(@as(u32, 256), cuda.configs[1].block.x);
        try std.testing.expectEqual(mm.w8a8_smem, cuda.configs[1].shared);
        try std.testing.expectEqual(@as(u32, 38784), mm.w8a8_smem);
    }

    // Decode (!one) or non-8-bit (4, 6, 16) or null scratch MUST NOT use W8A8
    for ([_]u8{ 4, 6, 16 }) |bits| {
        cuda.count = 0;
        try mm.matmulWith(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, 64, false, true, sc);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expect(cuda.symbols[0] != 2001 and cuda.symbols[0] != 2002);
    }
    cuda.count = 0;
    try mm.matmulWith(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = 8 }, 16384, 32768, 16, false, false, sc);
    try std.testing.expect(cuda.symbols[0] != 2001 and cuda.symbols[0] != 2002);
}
