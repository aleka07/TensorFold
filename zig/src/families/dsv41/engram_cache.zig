//! Engram rows kept in host memory: a set-associative cache of packed records by row id, shared by every reader
//! thread. It holds the bytes a read returned, so a hit is the row a read would give.
const std = @import("std");

pub const Cache = struct {
    rec: usize,
    ways: usize,
    sets: usize,
    keys: []u64, // a way's row id + 1 (0: empty)
    data: []u8, // [sets * ways] records
    next: []u8, // each set's next way to fill
    locks: []std.atomic.Value(u32), // one a set
    hits: std.atomic.Value(u64) = .init(0),
    misses: std.atomic.Value(u64) = .init(0),

    /// About `bytes` of records of `rec` bytes, `ways` a set (bytes too few for one set: error.CacheTooSmall).
    pub fn init(gpa: std.mem.Allocator, bytes: usize, rec: usize, ways: usize) !Cache {
        if (rec == 0 or ways == 0 or ways > 255) return error.BadCache;
        const sets = bytes / rec / ways;
        if (sets == 0) return error.CacheTooSmall;
        const keys = try gpa.alloc(u64, sets * ways);
        errdefer gpa.free(keys);
        const data = try gpa.alloc(u8, sets * ways * rec);
        errdefer gpa.free(data);
        const next = try gpa.alloc(u8, sets);
        errdefer gpa.free(next);
        const locks = try gpa.alloc(std.atomic.Value(u32), sets);
        @memset(keys, 0);
        @memset(next, 0);
        @memset(locks, .init(0));
        return .{ .rec = rec, .ways = ways, .sets = sets, .keys = keys, .data = data, .next = next, .locks = locks };
    }

    pub fn deinit(c: *Cache, gpa: std.mem.Allocator) void {
        gpa.free(c.keys);
        gpa.free(c.data);
        gpa.free(c.next);
        gpa.free(c.locks);
        c.* = undefined;
    }

    fn lock(c: *Cache, s: usize) void {
        while (c.locks[s].cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }

    fn unlock(c: *Cache, s: usize) void {
        c.locks[s].store(0, .release);
    }

    /// Row `id`'s record into `out` (rec bytes) when held.
    pub fn get(c: *Cache, id: u64, out: []u8) bool {
        const s: usize = @intCast(id % c.sets);
        c.lock(s);
        defer c.unlock(s);
        for (0..c.ways) |w| {
            const k = s * c.ways + w;
            if (c.keys[k] == id + 1) {
                @memcpy(out[0..c.rec], c.data[k * c.rec ..][0..c.rec]);
                _ = c.hits.fetchAdd(1, .monotonic);
                return true;
            }
        }
        _ = c.misses.fetchAdd(1, .monotonic);
        return false;
    }

    /// Row `id`'s record (rec bytes) kept, over the set's oldest fill (a row held already stays as it is).
    pub fn put(c: *Cache, id: u64, row: []const u8) void {
        const s: usize = @intCast(id % c.sets);
        c.lock(s);
        defer c.unlock(s);
        for (0..c.ways) |i| if (c.keys[s * c.ways + i] == id + 1) return;
        const w: usize = c.next[s] % c.ways;
        c.next[s] = @intCast((w + 1) % c.ways);
        const k = s * c.ways + w;
        @memcpy(c.data[k * c.rec ..][0..c.rec], row[0..c.rec]);
        c.keys[k] = id + 1;
    }
};

test "a cached record is the one put, and a full set gives up its oldest fill" {
    const a = std.testing.allocator;
    var c = try Cache.init(a, 2 * 2 * 4, 4, 2); // two sets of two ways
    defer c.deinit(a);
    var out: [4]u8 = undefined;
    try std.testing.expect(!c.get(6, &out));
    c.put(6, &.{ 1, 2, 3, 4 });
    try std.testing.expect(c.get(6, &out));
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, &out);
    c.put(6, &.{ 9, 9, 9, 9 }); // held already: unchanged
    try std.testing.expect(c.get(6, &out));
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, &out);
    // set 0 holds 6; 8 and 10 fill it again, the first over 6
    c.put(8, &.{ 5, 5, 5, 5 });
    c.put(10, &.{ 7, 7, 7, 7 });
    try std.testing.expect(!c.get(6, &out));
    try std.testing.expect(c.get(8, &out) and c.get(10, &out));
    try std.testing.expectEqual(@as(u64, 4), c.hits.load(.monotonic));
    try std.testing.expectError(error.CacheTooSmall, Cache.init(a, 7, 4, 2));
}

/// L4c: thread-safe fixed-cap 8-way set-associative true-LRU cache of unpacked FP8 Engram rows (row_w + row_s bytes),
/// charging data + keys + age + locks strictly within the byte budget (0 B disk).
pub const LruCache = struct {
    pub const ways: usize = 8;

    row_w: usize,
    row_s: usize,
    rec: usize,
    sets: usize,
    keys: []u64, // row id + 1 (0 = empty)
    data: []u8, // [sets * ways * rec] contiguous [row_w, row_s]
    age: []u8, // [sets * ways] exact LRU rank 0..ways-1 (0 = MRU, ways-1 = LRU)
    locks: []std.atomic.Value(u32), // per-set spinlock
    hits: std.atomic.Value(u64) = .init(0),
    misses: std.atomic.Value(u64) = .init(0),

    pub fn bytesPerSet(rec: usize) usize {
        return ways * (rec + @sizeOf(u64) + @sizeOf(u8)) + @sizeOf(std.atomic.Value(u32));
    }

    /// Total heap bytes allocated across data, keys, age, and locks.
    pub fn totalBytes(c: *const LruCache) usize {
        return c.sets * bytesPerSet(c.rec);
    }

    /// Allocate a fixed-cap LRU cache whose total memory (data + metadata) is strictly `<= max_bytes`.
    pub fn init(gpa: std.mem.Allocator, max_bytes: usize, row_w: usize, row_s: usize) !LruCache {
        const rec = row_w + row_s;
        if (rec == 0) return error.BadCache;
        const sets = max_bytes / bytesPerSet(rec);
        if (sets == 0) return error.CacheTooSmall;
        const keys = try gpa.alloc(u64, sets * ways);
        errdefer gpa.free(keys);
        const data = try gpa.alloc(u8, sets * ways * rec);
        errdefer gpa.free(data);
        const age = try gpa.alloc(u8, sets * ways);
        errdefer gpa.free(age);
        const locks = try gpa.alloc(std.atomic.Value(u32), sets);
        @memset(keys, 0);
        for (0..sets) |s| {
            for (0..ways) |w| age[s * ways + w] = @intCast(w);
        }
        @memset(locks, .init(0));
        return .{
            .row_w = row_w,
            .row_s = row_s,
            .rec = rec,
            .sets = sets,
            .keys = keys,
            .data = data,
            .age = age,
            .locks = locks,
        };
    }

    pub fn deinit(c: *LruCache, gpa: std.mem.Allocator) void {
        gpa.free(c.keys);
        gpa.free(c.data);
        gpa.free(c.age);
        gpa.free(c.locks);
        c.* = undefined;
    }

    fn lock(c: *LruCache, s: usize) void {
        while (c.locks[s].cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }

    fn unlock(c: *LruCache, s: usize) void {
        c.locks[s].store(0, .release);
    }

    fn touchLocked(c: *LruCache, s: usize, w: usize) void {
        const base = s * ways;
        const prev = c.age[base + w];
        if (prev == 0) return;
        for (0..ways) |i| {
            if (c.age[base + i] < prev) c.age[base + i] += 1;
        }
        c.age[base + w] = 0;
    }

    /// Look up `id`; on hit copies `row_w` into `out_w` and `row_s` into `out_s` and marks MRU.
    pub fn getSplit(c: *LruCache, id: u64, out_w: []u8, out_s: []u8) bool {
        const s: usize = @intCast(id % c.sets);
        c.lock(s);
        defer c.unlock(s);
        const base = s * ways;
        for (0..ways) |w| {
            const k = base + w;
            if (c.keys[k] == id + 1) {
                const src = c.data[k * c.rec ..][0..c.rec];
                @memcpy(out_w[0..c.row_w], src[0..c.row_w]);
                @memcpy(out_s[0..c.row_s], src[c.row_w..c.rec]);
                c.touchLocked(s, w);
                _ = c.hits.fetchAdd(1, .monotonic);
                return true;
            }
        }
        _ = c.misses.fetchAdd(1, .monotonic);
        return false;
    }

    /// Insert or refresh `id` with `(w_bytes, s_bytes)`, evicting the empty slot or true LRU way.
    pub fn putSplit(c: *LruCache, id: u64, w_bytes: []const u8, s_bytes: []const u8) void {
        const s: usize = @intCast(id % c.sets);
        c.lock(s);
        defer c.unlock(s);
        const base = s * ways;
        var victim: usize = 0;
        var found_empty = false;
        var oldest_age: u8 = 0;
        for (0..ways) |w| {
            const k = base + w;
            if (c.keys[k] == id + 1) {
                c.touchLocked(s, w);
                return;
            }
            if (!found_empty) {
                if (c.keys[k] == 0) {
                    victim = w;
                    found_empty = true;
                } else if (c.age[k] >= oldest_age) {
                    oldest_age = c.age[k];
                    victim = w;
                }
            }
        }
        const kv = base + victim;
        const dst = c.data[kv * c.rec ..][0..c.rec];
        @memcpy(dst[0..c.row_w], w_bytes[0..c.row_w]);
        @memcpy(dst[c.row_w..c.rec], s_bytes[0..c.row_s]);
        c.keys[kv] = id + 1;
        c.touchLocked(s, victim);
    }
};

test "L4c LruCache enforces strict byte budget, evicts true LRU, and preserves split w/s bytes" {
    const a = std.testing.allocator;
    const budget = 3 * LruCache.bytesPerSet(12) + 50; // enough for exactly 3 sets
    var c = try LruCache.init(a, budget, 10, 2);
    defer c.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), c.sets);
    try std.testing.expect(c.totalBytes() <= budget);

    // Fill set 0 (ids 0, 3, 6, 9, 12, 15, 18, 21) -> all 8 ways full
    var w: [10]u8 = undefined;
    var sc: [2]u8 = undefined;
    for (0..8) |i| {
        const id: u64 = i * 3;
        @memset(&w, @intCast(10 + i));
        @memset(&sc, @intCast(100 + i));
        c.putSplit(id, &w, &sc);
    }
    // Touch id=0 (making it MRU; id=3 becomes the LRU victim!)
    var got_w: [10]u8 = undefined;
    var got_s: [2]u8 = undefined;
    try std.testing.expect(c.getSplit(0, &got_w, &got_s));
    try std.testing.expectEqual(@as(u8, 10), got_w[0]);
    try std.testing.expectEqual(@as(u8, 100), got_s[0]);

    // Insert 9th key into set 0 (id=24): must evict id=3 (LRU), NOT id=0!
    @memset(&w, 99);
    @memset(&sc, 222);
    c.putSplit(24, &w, &sc);
    try std.testing.expect(!c.getSplit(3, &got_w, &got_s));
    try std.testing.expect(c.getSplit(0, &got_w, &got_s));
    try std.testing.expect(c.getSplit(24, &got_w, &got_s));
    try std.testing.expectEqual(@as(u8, 99), got_w[9]);
    try std.testing.expectEqual(@as(u8, 222), got_s[1]);
    try std.testing.expectError(error.CacheTooSmall, LruCache.init(a, LruCache.bytesPerSet(12) - 1, 10, 2));
}
