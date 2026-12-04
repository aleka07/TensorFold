//! Inkling 2's attention plan without a GPU: tiles, chunks, rings, scratch and the launches a fake driver records.
const std = @import("std");
const cuda = @import("cuda");
const k = @import("kernels.zig");
const t = std.testing;

test "inkling2 kernels: tiles cover each segment's (row, head) pairs, a tile never spans two streams" {
    var out: [16]k.Tile = undefined;
    const segs = [_]k.Seg{ .{ .row0 = 0, .n = 11, .p0 = 0, .off = 0 }, .{ .row0 = 11, .n = 1, .p0 = 900, .off = 1 << 20 } };
    const n = try k.tiles(&segs, 6, &out);
    try t.expectEqual(@as(usize, 3), n);
    try t.expectEqual(k.Tile{ .seg = 0, .m0 = 0 }, out[0]);
    try t.expectEqual(k.Tile{ .seg = 0, .m0 = 64 }, out[1]);
    try t.expectEqual(k.Tile{ .seg = 1, .m0 = 0 }, out[2]);
    try t.expectError(error.TooManyTiles, k.tiles(&segs, 6, out[0..2]));
    try t.expectEqual(@as(usize, 192), k.tileCount(2048, 6));
}

test "inkling2 kernels: chunks and scratch at the context targets (1M x 1 and 8 x 128K)" {
    try t.expectEqual(@as(u32, 64), k.chunks(1048575, k.global_chunk));
    try t.expectEqual(@as(u32, 8), k.chunks(131071, k.global_chunk));
    try t.expectEqual(@as(u32, 4), k.chunks(1023, k.sliding_chunk));
    // one decode row at 1M on a rank of 24 heads: 64 chunks of partials, 3.2 MiB
    try t.expectEqual(@as(usize, 24 * 64 * 520), k.partialBytes(1, 24, 64));
    // a 2,048-row prompt chunk at 1M depth: 1.6 GB of partials, 100 MiB of table
    try t.expectEqual(@as(usize, 1635778560), k.partialBytes(2048, 24, 64));
    try t.expectEqual(@as(usize, 100663296), k.tableBytes(2048, 24));
    const s = k.Layer.sliding(1024, 2048);
    try t.expectEqual(@as(u32, 3072), s.ring);
    try t.expect(s.ring % k.tile_keys == 0 and s.ring >= 1024 + 2048 - 1);
    try t.expectEqual(@as(u32, 1048576), k.Layer.global(1048576).ring);
    try t.expectEqual(@as(u32, 131136), k.Layer.global(131073).ring);
}

test "inkling2 kernels: the loader type-checks in a build with kernels" {
    _ = &k.Kernels.load;
    _ = &k.Kernels.unload;
}

const Fake = struct {
    var grids: [8][3]u32 = undefined;
    var blocks: [8]u32 = undefined;
    var shared: [8]u32 = undefined;
    var count: usize = 0;
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sh: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        const i = @intFromPtr(f) - 1;
        grids[i] = .{ gx, gy, gz };
        blocks[i] = bx;
        shared[i] = sh;
        count += 1;
        return 0;
    }
};

test "inkling2 kernels: one decode row at 1M splits 64 chunks into sub-chunks for each of a rank's 4 key heads" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const fun = struct {
        fn of(drv: *const cuda.Driver, i: usize) cuda.Function {
            return .{ .d = drv, .handle = @ptrFromInt(i) };
        }
    };
    const kern: k.Kernels = .{ .mod = .{ .d = &d, .handle = null }, .prep = fun.of(&d, 1), .rel_table = fun.of(&d, 2), .attn = fun.of(&d, 3), .merge = fun.of(&d, 4), .attn_fold = fun.of(&d, 3), .pmod = .{ .d = &d, .handle = null }, .attn_prompt = fun.of(&d, 3), .prep8 = fun.of(&d, 1), .attn8 = fun.of(&d, 3), .attn_fold8 = fun.of(&d, 3), .attn_prompt8 = fun.of(&d, 3), .prep4 = fun.of(&d, 5), .attn4 = fun.of(&d, 6), .attn_fold4 = fun.of(&d, 6), .attn_prompt4 = fun.of(&d, 6), .attn_prompt4_fp8 = fun.of(&d, 6), .expand_kv4_fp8 = fun.of(&d, 6), .attn_prompt4_fp8_preexp = fun.of(&d, 6), .merge4 = fun.of(&d, 7), .prep_conv = .{ fun.of(&d, 1), fun.of(&d, 1), fun.of(&d, 5) }, .prep_conv4_rel = fun.of(&d, 5), .conv_prep = true, .attn_db = .{ fun.of(&d, 3), fun.of(&d, 3), fun.of(&d, 6) }, .attn_db4r = fun.of(&d, 6), .attn_sl_prompt4 = fun.of(&d, 6), .sliding_snap = fun.of(&d, 9), .db = .off };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const r: k.Rows = .{ .rows = 1, .heads = 24, .kv_heads = 4, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 1, .last_pos = 1048575 };
    const l = k.Layer.global(1048576);
    try k.prep(&kern, s, r, l, .{ .qk_clip = 22.6, .rel_clip = 8, .floor = 128000, .alpha = 0.1, .eps = 1e-6 }, .{ 0, 0, 0, 0 }, .{ 0, 0 }, 0, 0, .{ .k = 0, .v = 0 });
    try k.relTable(&kern, s, r, 0, 0, 0);
    const all = 24 * 64 * k.subs;
    try k.attend(&kern, s, r, l, 64, all, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0, null);
    try t.expectError(error.Inkling2Partials, k.attend(&kern, s, r, l, 63, all, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0, null));
    try t.expectEqual(@as(usize, 4), Fake.count);
    try t.expectEqual([3]u32{ 1, 32, 1 }, Fake.grids[0]);
    try t.expectEqual([3]u32{ 24, 1, 1 }, Fake.grids[1]);
    try t.expectEqual([3]u32{ 1, 4, 64 * k.subs }, Fake.grids[2]);
    try t.expectEqual([3]u32{ 24, 1, 1 }, Fake.grids[3]);
    try t.expectEqual([4]u32{ 32, 256, 128, 128 }, Fake.blocks[0..4].*);
    try t.expectEqual([4]u32{ 0, 0, 0, 0 }, Fake.shared[0..4].*);
    // too few partials for every sub-chunk: one block a chunk, its sub-chunks folded inside
    try k.attend(&kern, s, r, l, 64, all - 1, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 1, 4, 64 }, Fake.grids[2]);
    try t.expectEqual(@as(u32, k.prompt_threads), Fake.blocks[2]);
    try t.expectEqual(@as(u32, 98304), Fake.shared[2]);
    // two streams' rows keep the fold kernel; a 2,048-row prompt call takes 96 blocks of 128 pairs a key head
    var two = r;
    two.streams = 2;
    try k.attend(&kern, s, two, l, 64, all - 1, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual(@as(u32, 128), Fake.blocks[2]);
    try t.expectEqual(@as(u32, 0), Fake.shared[2]);
    var prompt = r;
    prompt.rows = 2048;
    try k.attend(&kern, s, prompt, l, 64, 2048 * 24 * 64, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 96, 4, 64 }, Fake.grids[2]);
    try t.expect(!k.split(.{ .rows = 65, .heads = 24, .kv_heads = 4, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 7, .last_pos = 100 }, 1, 1 << 30));
    // int4 caches: their own prep, attention and rotating merge, on the same grids as bf16's
    const four: k.Cache = .{ .k = 0, .v = 0, .ks = 1, .vs = 1, .int4 = true };
    try t.expect(four.scaled() and !four.fp8());
    try t.expect((k.Cache{ .k = 0, .v = 0, .ks = 1, .vs = 1 }).fp8());
    Fake.count = 0;
    try k.prep(&kern, s, r, l, .{ .qk_clip = 22.6, .rel_clip = 8, .floor = 128000, .alpha = 0.1, .eps = 1e-6 }, .{ 0, 0, 0, 0 }, .{ 0, 0 }, 0, 0, four);
    try k.attend(&kern, s, r, l, 64, all, 0, four, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual(@as(usize, 3), Fake.count);
    try t.expectEqual([3]u32{ 1, 32, 1 }, Fake.grids[4]);
    try t.expectEqual([3]u32{ 1, 4, 64 * k.subs }, Fake.grids[5]);
    try t.expectEqual([3]u32{ 24, 1, 1 }, Fake.grids[6]);
    try t.expectEqual([3]u32{ 32, 128, 128 }, Fake.blocks[4..7].*);
    try k.attend(&kern, s, prompt, l, 64, 2048 * 24 * 64, 0, four, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 96, 4, 64 }, Fake.grids[5]);
    try t.expectEqual(@as(u32, k.prompt4_shared), Fake.shared[5]);
    // piggybacked decode stripe (streams = 1, no_prompt = true): takes split/attn_db when partials fit, else attn_fold4 (never prompt4)
    var dec_stripe = r;
    dec_stripe.rows = 4;
    dec_stripe.streams = 1;
    dec_stripe.no_prompt = true;
    try k.attend(&kern, s, dec_stripe, l, 64, 4 * 24 * 64 * k.subs, 0, four, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 1, 4, 64 * k.subs }, Fake.grids[5]);
    try t.expectEqual(@as(u32, 128), Fake.blocks[5]);
    try t.expectEqual(@as(u32, 0), Fake.shared[5]);
    try k.attend(&kern, s, dec_stripe, l, 64, 4 * 24 * 64, 0, four, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 1, 4, 64 }, Fake.grids[5]);
    try t.expectEqual(@as(u32, 128), Fake.blocks[5]);
    try t.expectEqual(@as(u32, 0), Fake.shared[5]);
}

test "inkling2 kernels: a stream's caches are 256 bytes a key head and token" {
    try t.expectEqual(@as(usize, 1048576 * 4 * 256), k.Layer.global(1048576).cacheBytes(4));
    try t.expectEqual(k.Layer.sliding(1024, 2048).cacheBytes(4), 3072 * 4 * 256);
}

test "inkling2 kernels: int4 caches are 72 bytes a key head and token for K (or V), 144 for both" {
    try t.expectEqual(@as(usize, 72), k.code4_bytes + k.scale4_bytes);
    try t.expectEqual(@as(usize, 1048576 * 4 * 72), k.Layer.global(1048576).cacheBytes4(4));
    try t.expectEqual(k.Layer.sliding(1024, 2048).cacheBytes4(4), 3072 * 4 * 72);
    try t.expectEqual(@as(usize, 132), k.Layer.global(1).cacheBytes8(1) / 64);
}

test "inkling2 kernels: sliding partials are a row's window at any depth, a tile's launch a fixed chunk count" {
    const sl = k.Layer.sliding(1024, 1);
    try t.expectEqual(@as(u32, 5), k.slotsFor(sl, 1048576)); // keys pos-1023..pos touch at most 5 chunks of 256
    try t.expectEqual(@as(u32, 6), k.tileChunks(6, sl)); // a tile's 12 rows and their windows: 6 chunks
    try t.expectEqual(@as(u32, 64), k.slotsFor(k.Layer.global(1048576), 1048576));
    try t.expectEqual(@as(u32, 8), k.slotsFor(k.Layer.global(131072), 131072));
}

/// A call's sliding stores as tf_ink2_attn makes them: each slot the merge reads once; returns the old strays.
fn slidingStores(a: std.mem.Allocator, p0: usize, n: usize) !usize {
    const group = 6;
    const l = k.Layer.sliding(1024, 2048);
    const stride: usize = k.slotsFor(l, 1); // 5 below 81,920: a stray store lands on a neighbour (row, head)'s slots
    const count = try a.alloc(u8, n * group * stride);
    defer a.free(count);
    @memset(count, 0);
    var tl: [256]k.Tile = undefined;
    const segs = [_]k.Seg{.{ .row0 = 0, .n = @intCast(n), .p0 = @intCast(p0), .off = 0 }};
    var stray: usize = 0;
    for (tl[0..try k.tiles(&segs, group, &tl)]) |tile| {
        const m0: usize = @intCast(tile.m0);
        const m_last = @min(m0 + 63, n * group - 1);
        const first = p0 + m0 / group;
        const hi = p0 + m_last / group;
        for (0..k.tileChunks(group, l)) |z| {
            const c = k.tileChunk(l, first, z);
            if (c * l.chunk > hi or c * l.chunk + l.chunk - 1 < (first + 1) -| l.window) continue;
            for (m0..m_last + 1) |mr| {
                const pos = p0 + mr / group;
                const raw = @as(isize, @intCast(c)) - @as(isize, @intCast(((pos + 1) -| l.window) / l.chunk));
                if (raw < 0 or raw >= stride) stray += 1;
                const s = k.partialSlot(l, c, pos) orelse continue;
                try t.expect(s < stride);
                count[mr * stride + s] += 1;
            }
        }
    }
    for (0..n * group) |mr| {
        const pos = p0 + mr / group;
        const read = pos / l.chunk - ((pos + 1) -| l.window) / l.chunk + 1; // the merge folds slots 0..read-1
        for (0..stride) |s| try t.expectEqual(@as(u8, @intFromBool(s < read)), count[mr * stride + s]);
    }
    return stray;
}

test "inkling2 kernels: sliding stores stay in their own slots for windows that straddle a chunk edge" {
    const a = t.allocator;
    // the drafted check's long text: 8-row windows at 2,296..2,302 (a window's first keys cross chunk 5's edge)
    try t.expectEqual(@as(usize, 0), try slidingStores(a, 2295, 8));
    try t.expect(try slidingStores(a, 2300, 8) > 0);
    try t.expect(try slidingStores(a, 2296, 8) > 0);
    var p0: usize = 0;
    while (p0 < 4400) : (p0 += 1) for (1..9) |n| {
        _ = try slidingStores(a, p0, n);
    };
    for ([_]usize{ 0, 2048, 4096 }) |at| _ = try slidingStores(a, at, 2048);
}

test "inkling2 kernels: decode attention takes the prefetching kernels by cache kind, and K/V convs fuse into prep" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const fun = struct {
        fn of(drv: *const cuda.Driver, i: usize) cuda.Function {
            return .{ .d = drv, .handle = @ptrFromInt(i) };
        }
    };
    const x = fun.of(&d, 1);
    var kern: k.Kernels = .{ .mod = .{ .d = &d, .handle = null }, .prep = x, .rel_table = fun.of(&d, 2), .attn = x, .merge = fun.of(&d, 4), .attn_fold = x, .pmod = .{ .d = &d, .handle = null }, .attn_prompt = x, .prep8 = x, .attn8 = x, .attn_fold8 = x, .attn_prompt8 = x, .prep4 = x, .attn4 = x, .attn_fold4 = x, .attn_prompt4 = x, .attn_prompt4_fp8 = x, .expand_kv4_fp8 = x, .attn_prompt4_fp8_preexp = x, .merge4 = fun.of(&d, 4), .prep_conv = .{ fun.of(&d, 5), fun.of(&d, 6), fun.of(&d, 7) }, .prep_conv4_rel = fun.of(&d, 7), .conv_prep = true, .attn_db = .{ fun.of(&d, 8), fun.of(&d, 3), fun.of(&d, 3) }, .attn_db4r = fun.of(&d, 3), .attn_sl_prompt4 = fun.of(&d, 3), .sliding_snap = fun.of(&d, 9), .db = .auto, .sms = 48 };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const r: k.Rows = .{ .rows = 2, .heads = 24, .kv_heads = 4, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 2, .last_pos = 70000, .streams = 2 };
    const l = k.Layer.global(131072);
    const all = 2 * 24 * 8 * k.subs;
    const q16: k.Cache = .{ .k = 0, .v = 0 };
    const q8: k.Cache = .{ .k = 0, .v = 0, .ks = 1, .vs = 1 };
    const q4: k.Cache = .{ .k = 0, .v = 0, .ks = 1, .vs = 1, .int4 = true };
    // auto: a bf16 global split call (2 x 4 x 128 blocks) keeps the synchronous kernel; fp8 and int4 prefetch
    try k.attend(&kern, s, r, l, 8, all, 0, q16, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 2, 4, 8 * k.subs }, Fake.grids[0]);
    try t.expectEqual(@as(u32, 0), Fake.shared[0]);
    Fake.grids[2] = .{ 0, 0, 0 };
    try k.attend(&kern, s, r, l, 8, all, 0, q8, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 2, 4, 8 * k.subs }, Fake.grids[2]); // attn_db8 (handle 3), no dynamic shared memory
    try t.expectEqual(@as(u32, 0), Fake.shared[2]);
    Fake.grids[2] = .{ 0, 0, 0 };
    try k.attend(&kern, s, r, l, 8, all, 0, q4, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 2, 4, 8 * k.subs }, Fake.grids[2]);
    // sliding: bf16 prefetches while the grid fits a block a multiprocessor (2 x 4 x 6 = 48 here), fp8 does not
    const sl = k.Layer.sliding(1024, 2);
    try k.attend(&kern, s, r, sl, k.slotsFor(sl, 1), all, 0, q16, 0, 0, 0, 0, 0, 0, null);
    try t.expectEqual([3]u32{ 2, 4, 6 }, Fake.grids[7]);
    try t.expectEqual(@as(u32, k.db_shared), Fake.shared[7]);
    try t.expect(k.db_shared <= 99 * 1024); // GB10's opt-in limit a block
    try t.expect(!k.prefetches(&kern, q8, false, .{ .x = 2, .y = 4, .z = 6 }) and k.prefetches(&kern, q8, true, .{ .x = 2, .y = 4, .z = 6 }));
    try t.expect(k.prefetches(&kern, q4, false, .{ .x = 2, .y = 4, .z = 6 }));
    try t.expect(!k.prefetches(&kern, q16, false, .{ .x = 3, .y = 4, .z = 6 }));
    kern.db = .on;
    try t.expect(k.prefetches(&kern, q16, true, .{ .x = 2, .y = 4, .z = 128 }) and k.prefetches(&kern, q8, false, .{ .x = 1, .y = 1, .z = 1 }));
    kern.db = .off;
    try t.expect(!k.prefetches(&kern, q4, true, .{ .x = 1, .y = 1, .z = 1 }));
    // conv + prep: one launch a cache kind over every row's heads and both K/V halves
    const c: k.Prep = .{ .qk_clip = 22.6, .rel_clip = 8, .floor = 8192, .alpha = 0.1, .eps = 1e-6 };
    const cp: k.ConvPrep = .{ .segs = 0, .n_streams = 2, .state_stride = 3 * 512, .k_state = 0, .v_state = 0, .k_w = 0, .v_w = 0 };
    for ([_]k.Cache{ .{ .k = 0, .v = 0 }, .{ .k = 0, .v = 0, .ks = 1, .vs = 1 }, .{ .k = 0, .v = 0, .ks = 1, .vs = 1, .int4 = true } }, 4..) |kv, i| {
        try k.prepConv(&kern, s, r, l, c, .{ 0, 0, 0, 0 }, .{ 0, 0 }, 0, 0, kv, cp);
        try t.expectEqual([3]u32{ 2, 24 + 2 * 4, 1 }, Fake.grids[i]);
        try t.expectEqual(@as(u32, 32), Fake.blocks[i]);
    }
    try t.expect(k.convPreps(&kern, k.conv_prep_rows) and !k.convPreps(&kern, k.conv_prep_rows + 1));
    var wide = r;
    wide.rows = k.conv_prep_rows + 1;
    try t.expectError(error.Inkling2ConvPrep, k.prepConv(&kern, s, wide, l, c, .{ 0, 0, 0, 0 }, .{ 0, 0 }, 0, 0, .{ .k = 0, .v = 0 }, cp));
    kern.conv_prep = false;
    try t.expect(!k.convPreps(&kern, 1));
    try t.expectEqual(@as(usize, 88), @sizeOf(k.ConvPrep)); // attention.cu's ConvPrep
}
