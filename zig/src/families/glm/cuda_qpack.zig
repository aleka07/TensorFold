//! Packed dense linears (glm_mm's tile_packed input): bf16 rows as symmetric 4, 6 or 8-bit codes with fp16 scales.

const std = @import("std");

fn bf16Value(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// x rounded to the nearest integer, halves to even.
fn roundEven(x: f32) f32 {
    const f = @floor(x);
    const d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return if (@mod(f, 2) == 0) f else f + 1;
}

/// Maximum worker threads used for parallel CPU packing (bounded to avoid oversubscription on Grace).
pub const max_threads: usize = 16;

/// Minimum element count before spawning worker threads (keeps tiny matrices overhead-free).
const parallel_min_elems: usize = 65536;

/// Choose worker thread count for an [n, k] matrix (clamped to [1, min(max_threads, n)]).
pub fn defaultThreads(n: usize, k: usize) usize {
    if (n < 2 or n * k < parallel_min_elems) return 1;
    const cpus = std.Thread.getCpuCount() catch 1;
    return @max(1, @min(max_threads, cpus, n));
}

/// bf16 rows [n, k] -> symmetric ``bits``-bit codes + 2^(bits-1), absmax fp16 scales per 64 (halves to even).
pub fn quantize(bits: u8, src: []const u16, n: usize, k: usize, words: []u32, scales: []u16) void {
    quantizeWithThreads(bits, src, n, k, words, scales, defaultThreads(n, k));
}

/// Single-threaded reference implementation over all rows [0, n).
pub fn quantizeSingle(bits: u8, src: []const u16, n: usize, k: usize, words: []u32, scales: []u16) void {
    quantizeRange(bits, src, k, words, scales, 0, n);
}

/// Parallel row-partitioned quantization with up to `threads` workers (bounded by `max_threads` and `n`).
/// Calls the exact same per-row rounding logic as `quantizeSingle` on disjoint output slices.
pub fn quantizeWithThreads(bits: u8, src: []const u16, n: usize, k: usize, words: []u32, scales: []u16, threads: usize) void {
    if (n == 0 or k == 0) return;
    const w = @max(1, @min(threads, max_threads, n));
    if (w == 1) {
        quantizeRange(bits, src, k, words, scales, 0, n);
        return;
    }
    var spawned: [max_threads]?std.Thread = @splat(null);
    for (1..w) |t| {
        const lo = n * t / w;
        const hi = n * (t + 1) / w;
        spawned[t] = std.Thread.spawn(.{}, quantizeRange, .{ bits, src, k, words, scales, lo, hi }) catch null;
    }
    quantizeRange(bits, src, k, words, scales, 0, n / w);
    for (spawned[1..w], 1..) |thread, t| {
        if (thread) |th| {
            th.join();
        } else {
            const lo = n * t / w;
            const hi = n * (t + 1) / w;
            quantizeRange(bits, src, k, words, scales, lo, hi);
        }
    }
}

fn quantizeRange(bits: u8, src: []const u16, k: usize, words: []u32, scales: []u16, row_lo: usize, row_hi: usize) void {
    const half: i32 = @as(i32, 1) << @intCast(bits - 1);
    const qmax: f32 = @floatFromInt(half - 1);
    const wpc: usize = bits / 2;
    const groups = k / 64;
    for (row_lo..row_hi) |r| {
        const row = src[r * k ..][0..k];
        for (0..groups) |g| {
            var amax: f32 = 0;
            for (row[g * 64 ..][0..64]) |h| amax = @max(amax, @abs(bf16Value(h)));
            const s16: f16 = @floatCast(amax / qmax);
            scales[r * groups + g] = @bitCast(s16);
            const sc: f32 = s16;
            for (0..4) |c| {
                var q: [16]u32 = undefined;
                for (0..16) |i| {
                    const v = bf16Value(row[g * 64 + c * 16 + i]);
                    const t: i32 = if (sc == 0) 0 else @intFromFloat(@max(-qmax, @min(qmax, roundEven(v / sc))));
                    q[i] = @intCast(t + half);
                }
                pack(bits, &q, words[((r * groups + g) * 4 + c) * wpc ..][0..wpc]);
            }
        }
    }
}

fn pack(bits: u8, q: *const [16]u32, out: []u32) void {
    @memset(out, 0);
    switch (bits) {
        4 => for (0..16) |i| {
            out[i / 8] |= q[i] << @intCast(4 * (i % 8));
        },
        8 => for (0..16) |i| {
            out[i / 4] |= q[i] << @intCast(8 * (i % 4));
        },
        else => {
            for (0..15) |i| out[i / 5] |= q[i] << @intCast(6 * (i % 5));
            for (0..3) |j| out[j] |= ((q[15] >> @intCast(2 * j)) & 3) << 30;
        },
    }
}

test "packed rows: values and scales round trip (4, 6, 8 bits)" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const n = 3;
    const k = 128;
    var src: [n * k]u16 = undefined;
    for (&src) |*h| h.* = @truncate(@as(u32, @bitCast(prng.random().floatNorm(f32) * 0.02)) >> 16);
    src[5] = 0; // a zero inside a group
    for ([_]u8{ 4, 6, 8 }) |bits| {
        const words = try gpa.alloc(u32, n * k * @as(usize, bits) / 32);
        defer gpa.free(words);
        var scales: [n * k / 64]u16 = undefined;
        quantize(bits, &src, n, k, words, &scales);
        const half: i32 = @as(i32, 1) << @intCast(bits - 1);
        const qmax: f32 = @floatFromInt(half - 1);
        const wpc: usize = bits / 2;
        for (0..n * k / 16) |c| {
            const p = words[c * wpc ..][0..wpc];
            for (0..16) |i| {
                const raw: u32 = switch (bits) {
                    4 => (p[i / 8] >> @intCast(4 * (i % 8))) & 15,
                    8 => (p[i / 4] >> @intCast(8 * (i % 4))) & 255,
                    else => if (i < 15) (p[i / 5] >> @intCast(6 * (i % 5))) & 63 else (p[0] >> 30) | ((p[1] >> 30) << 2) | ((p[2] >> 30) << 4),
                };
                const sc: f32 = @as(f16, @bitCast(scales[c / 4]));
                const got = @as(f32, @floatFromInt(@as(i32, @intCast(raw)) - half)) * sc;
                const want = bf16Value(src[c * 16 + i]);
                try std.testing.expect(@abs(got - want) <= sc * 0.5 + 1e-7);
                try std.testing.expect(@abs(@as(f32, @floatFromInt(@as(i32, @intCast(raw)) - half))) <= qmax);
            }
        }
    }
}

fn toBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate(bits >> 16);
}

test "parallel qpack: bit-for-bit identical codes, scales, and q6 high bits vs single-threaded on zeros, negatives, ties, and FP16 subnormals" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_CAFE);
    // Test ragged row counts including a matrix above parallel_min_elems so default quantize() spawns workers.
    for ([_][2]usize{ .{ 1, 128 }, .{ 17, 256 }, .{ 131, 512 }, .{ 257, 256 } }) |shape| {
        const n = shape[0];
        const k = shape[1];
        const src = try gpa.alloc(u16, n * k);
        defer gpa.free(src);
        for (src) |*h| h.* = toBf16(prng.random().floatNorm(f32) * 0.25);

        // Inject edge-case groups into row 0 (and last row when n > 1):
        for ([_]usize{ 0, n - 1 }) |row_idx| {
            const base = row_idx * k;
            // Group 0: all zeros + negative zeros (sc == 0)
            @memset(src[base .. base + 64], 0x0000);
            src[base + 15] = 0x8000; // -0.0 in bf16
            src[base + 31] = 0x8000;
            if (k >= 128) {
                // Group 1: exact ties (0.5, 1.5, 2.5, -0.5, -1.5, -2.5, max at 7.0 -> sc=1.0 for q4, etc.)
                // and index 15 (q6 high-bit element) set to negative extreme
                const g1 = src[base + 64 .. base + 128];
                @memset(g1, 0);
                g1[0] = toBf16(7.0); // amax = 7.0 -> q4 sc = 1.0 exact
                g1[1] = toBf16(0.5);
                g1[2] = toBf16(1.5);
                g1[3] = toBf16(2.5);
                g1[4] = toBf16(3.5);
                g1[5] = toBf16(-0.5);
                g1[6] = toBf16(-1.5);
                g1[7] = toBf16(-2.5);
                g1[8] = toBf16(-3.5);
                g1[15] = toBf16(-7.0); // q6 16th code distributed across top 2 bits of 3 words
                g1[31] = toBf16(6.5);
                g1[47] = toBf16(-6.5);
                g1[63] = toBf16(4.5);
            }
            if (k >= 256) {
                // Group 2: FP16 subnormal scale (amax / qmax in [2^-24, 2^-14))
                const g2 = src[base + 128 .. base + 192];
                for (g2, 0..) |*h, idx| {
                    const sign: f32 = if (idx % 2 == 0) 1.0 else -1.0;
                    h.* = toBf16(sign * 1.0e-5 * @as(f32, @floatFromInt((idx % 16) + 1)) / 16.0);
                }
                // Group 3: FP16 scale underflow to 0 (amax / qmax < 2^-25 -> s16 == 0.0 -> sc == 0)
                const g3 = src[base + 192 .. base + 256];
                for (g3, 0..) |*h, idx| {
                    const sign: f32 = if (idx % 2 == 0) 1.0 else -1.0;
                    h.* = toBf16(sign * 1.0e-12);
                }
            }
        }

        for ([_]u8{ 4, 6, 8 }) |bits| {
            const nw = n * k * @as(usize, bits) / 32;
            const ns = n * (k / 64);
            const ref_w = try gpa.alloc(u32, nw);
            defer gpa.free(ref_w);
            const ref_s = try gpa.alloc(u16, ns);
            defer gpa.free(ref_s);
            const par_w = try gpa.alloc(u32, nw);
            defer gpa.free(par_w);
            const par_s = try gpa.alloc(u16, ns);
            defer gpa.free(par_s);

            quantizeSingle(bits, src, n, k, ref_w, ref_s);

            for ([_]usize{ 2, 7, 16 }) |threads| {
                @memset(par_w, 0xAAAA_AAAA);
                @memset(par_s, 0x5555);
                quantizeWithThreads(bits, src, n, k, par_w, par_s, threads);
                try std.testing.expectEqualSlices(u32, ref_w, par_w);
                try std.testing.expectEqualSlices(u16, ref_s, par_s);
            }
            @memset(par_w, 0xDEAD_BEEF);
            @memset(par_s, 0xBEEF);
            quantize(bits, src, n, k, par_w, par_s);
            try std.testing.expectEqualSlices(u32, ref_w, par_w);
            try std.testing.expectEqualSlices(u16, ref_s, par_s);
        }
    }
}
