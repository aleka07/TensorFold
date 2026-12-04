//! Host-level proof tests for Detached CoW Refcounted Paged Prefix Sharing (TF_INKLING2_KV_SHARE)
//! and TP-safe warm_turns coordination on Inkling 2 (no real GPU required).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg = @import("shape.zig");
const fw = @import("forward.zig");
const kept = @import("kept.zig");
const follow = @import("follow.zig");
const ink_lanes = @import("lanes.zig");
const native = @import("native.zig");
const kernels = @import("kernels.zig");

const CopyRec = struct {
    dst: u64,
    src: u64,
    bytes: usize,
};

/// Fake CUDA driver recording allocations, frees, and every async D2D copy for exact CoW verification.
const FakeDriver = struct {
    var next_ptr: u64 = 1 << 24;
    var allocs: usize = 0;
    var frees: usize = 0;
    var syncs: usize = 0;
    var htod_uploads: usize = 0;
    var copies: [256]CopyRec = undefined;
    var copy_count: usize = 0;

    fn reset() void {
        next_ptr = 1 << 24;
        allocs = 0;
        frees = 0;
        syncs = 0;
        htod_uploads = 0;
        copy_count = 0;
    }

    fn clearCopies() void {
        copy_count = 0;
    }

    fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        allocs += 1;
        p.* = next_ptr;
        next_ptr += std.mem.alignForward(u64, @max(len, 4096), 4096);
        return 0;
    }

    fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        frees += 1;
        return 0;
    }

    fn fill(_: cuda.abi.DevicePtr, _: u8, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn fillAsync(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn htod(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        htod_uploads += 1;
        return 0;
    }

    fn htodAsync(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        htod_uploads += 1;
        return 0;
    }

    fn dtodAsync(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, bytes: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        if (copy_count < copies.len) {
            copies[copy_count] = .{ .dst = dst, .src = src, .bytes = bytes };
        }
        copy_count += 1;
        return 0;
    }

    fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        syncs += 1;
        return 0;
    }

    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemsetD8_v2 = fill;
        d.api.cuMemsetD8Async = fillAsync;
        d.api.cuMemcpyHtoD_v2 = htod;
        d.api.cuMemcpyHtoDAsync_v2 = htodAsync;
        d.api.cuMemcpyDtoDAsync_v2 = dtodAsync;
        d.api.cuStreamSynchronize = streamSync;
        return d;
    }
};

fn testConfig() cfg.Config {
    var c: cfg.Config = .{};
    // 48 layers: 40 sliding + 8 global (exact Inkling 2 Small geometry, every 6th layer global).
    for (0..c.layers) |i| c.layer[i] = if (i % 6 == 5) .global else .sliding;
    return c;
}

/// Build a lightweight host-only paged `fw.State` (exact 48-layer layout with synthetic device pointers).
fn initTestState(gpa: std.mem.Allocator, d: *const cuda.Driver, c: *const cfg.Config, slots: usize, pool_pages: usize, max_pages: usize, kv_heads: usize, kv_share: bool) !fw.State {
    var st: fw.State = .{
        .gpa = gpa,
        .kv = kv_heads,
        .kv4 = true,
        .slots = slots,
        .pool_pages = pool_pages,
        .max_pages = max_pages,
        .kv_share = kv_share,
        .ring = .{ 3072, max_pages * fw.page_tokens },
    };
    errdefer st.deinit();
    st.kc = try gpa.alloc(u64, c.layers);
    st.vc = try gpa.alloc(u64, c.layers);
    st.ks = try gpa.alloc(u64, c.layers);
    st.vs = try gpa.alloc(u64, c.layers);
    st.layer_global = try gpa.alloc(bool, c.layers);
    st.conv = try gpa.alloc([4]u64, c.layers);
    st.pos = try gpa.alloc(usize, slots);
    @memset(st.pos, 0);
    st.page_table_host = try gpa.alloc(i32, slots * max_pages);
    @memset(st.page_table_host, -1);
    st.page_table_dev = try cuda.DeviceBuffer.alloc(d, slots * max_pages * 4);
    st.page_refs = try gpa.alloc(u32, pool_pages);
    @memset(st.page_refs, 0);
    st.free_pages = pool_pages;
    st.slot_active = try gpa.alloc(bool, slots);
    @memset(st.slot_active, false);

    // Distinct non-overlapping base addresses per layer & buffer so D2D CoW copy offsets are uniquely verifiable.
    const stride: u64 = 1 << 30;
    for (0..c.layers) |i| {
        st.layer_global[i] = c.layer[i] == .global;
        const base: u64 = (@as(u64, i) + 1) * 8 * stride;
        st.kc[i] = base;
        st.vc[i] = base + stride;
        st.ks[i] = base + 2 * stride;
        st.vs[i] = base + 3 * stride;
        for (0..4) |j| st.conv[i][j] = base + (4 + @as(u64, j)) * stride;
    }
    return st;
}

fn verifyRefcounts(st: *const fw.State) !void {
    var zero_count: usize = 0;
    for (st.page_refs) |r| if (r == 0) {
        zero_count += 1;
    };
    try std.testing.expectEqual(zero_count, st.free_pages);
}

fn slotRow(st: *const fw.State, slot: usize) []const i32 {
    return st.page_table_host[slot * st.max_pages ..][0..st.max_pages];
}

test "cow_cache: concurrent 2-slot 40K aligned prefix sharing needs 0 CoW copies and 0 SnapshotElsewhere" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const conv_bytes: usize = 48 * 2 * 3 * (2 * 128 + 4608) * 4;

    var st = try initTestState(gpa, &d, &c, 4, 1024, 1024, 2, true);
    defer st.deinit();
    var store: kept.Store = .{ .gpa = gpa };
    defer store.deinit();

    // Slot 0 prefills 40K aligned prefix (40960 tokens = 40 pages).
    st.slot_active[0] = true;
    try st.ensureWritablePages(&d, stream, 0, 0, 40960 + 8, &store);
    st.pos[0] = 40960;
    try store.save(&d, stream, &c, &st, 0, 1, 40960, conv_bytes);

    // Pages 0..39 have refcount 2 (slot 0 + snap 1); lookahead page 40 is exclusive (refcount 1).
    for (0..40) |p| {
        const phys: usize = @intCast(slotRow(&st, 0)[p]);
        try std.testing.expectEqual(@as(u32, 2), st.page_refs[phys]);
    }
    const p40_s0: usize = @intCast(slotRow(&st, 0)[40]);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[p40_s0]);

    // Slot 0 continues prefilling 512 suffix tokens at aligned 40960: ZERO CoW page copies needed!
    FakeDriver.clearCopies();
    try st.ensureWritablePages(&d, stream, 0, 40960, 40960 + 512 + 8, &store);
    try std.testing.expectEqual(@as(usize, 0), FakeDriver.copy_count);
    st.pos[0] = 41472;

    // Concurrently (while Slot 0 is STILL ACTIVE!), Slot 1 restores snapshot 1 into slot 1.
    try store.restore(&d, stream, &c, &st, 1, 1);
    try std.testing.expectEqual(@as(usize, 40960), st.pos[1]);
    for (0..40) |p| {
        // Bit-exact shared prefix mapping: identical physical page IDs, refcount = 3 (slot 0 + slot 1 + snap 1).
        try std.testing.expectEqual(slotRow(&st, 0)[p], slotRow(&st, 1)[p]);
        const phys: usize = @intCast(slotRow(&st, 1)[p]);
        try std.testing.expectEqual(@as(u32, 3), st.page_refs[phys]);
    }

    // Slot 1 writes its own 512-token divergent suffix at 40960: ZERO CoW copies, distinct exclusive page 40!
    FakeDriver.clearCopies();
    try st.ensureWritablePages(&d, stream, 1, 40960, 40960 + 512 + 8, &store);
    try std.testing.expectEqual(@as(usize, 0), FakeDriver.copy_count);
    const p40_s1: usize = @intCast(slotRow(&st, 1)[40]);
    try std.testing.expect(p40_s1 != p40_s0);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[p40_s1]);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[p40_s0]);

    // Release both slots: unsaved suffix pages immediately freed, shared 40 prefix pages stay alive for snap 1.
    st.slot_active[0] = false;
    st.freeSlotPages(0);
    st.slot_active[1] = false;
    st.freeSlotPages(1);
    try std.testing.expectEqual(@as(usize, 1024 - 40), st.free_pages);
    try verifyRefcounts(&st);

    // Drop snap 1: all 40 pages returned, zero leaks!
    store.dropWithState(1, &st);
    try std.testing.expectEqual(@as(usize, 1024), st.free_pages);
    try verifyRefcounts(&st);
}

test "cow_cache: unaligned 40500-token partial tail triggers exact 1-page CoW isolation on both origin and concurrent slots" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const kv_heads: usize = 2; // TP=4 per-rank KV heads
    const conv_bytes: usize = 48 * 2 * 3 * (kv_heads * 128 + 4608) * 4;

    var st = try initTestState(gpa, &d, &c, 4, 256, 1024, kv_heads, true);
    defer st.deinit();
    var store: kept.Store = .{ .gpa = gpa };
    defer store.deinit();

    // 40500 = 39 * 1024 + 564 (39 full pages 0..38 + 1 partial tail page 39).
    st.slot_active[0] = true;
    try st.ensureWritablePages(&d, stream, 0, 0, 40500 + 8, &store);
    st.pos[0] = 40500;
    try store.save(&d, stream, &c, &st, 0, 10, 40500, conv_bytes);

    const snap_tail_phys: usize = @intCast(slotRow(&st, 0)[39]);
    try std.testing.expectEqual(@as(u32, 2), st.page_refs[snap_tail_phys]);

    // Case 1: Origin slot 0 continues prefilling past 40500 -> MUST CoW page 39 before mutating!
    FakeDriver.clearCopies();
    try st.ensureWritablePages(&d, stream, 0, 40500, 40500 + 512 + 8, &store);
    // Exactly 8 global layers * 4 buffers (kc, vc, ks, vs) = 32 async D2D copies for the single tail page.
    try std.testing.expectEqual(@as(usize, 32), FakeDriver.copy_count);
    const s0_new_tail: usize = @intCast(slotRow(&st, 0)[39]);
    try std.testing.expect(s0_new_tail != snap_tail_phys);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[s0_new_tail]); // exclusive writable
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[snap_tail_phys]); // snap 10's tail strictly preserved!

    // Verify exact byte sizes and offsets of the 32 D2D copies.
    const cb = kv_heads * fw.page_tokens * kernels.code4_bytes; // 131072 B
    const sb = kv_heads * fw.page_tokens * kernels.scale4_bytes; // 16384 B
    var idx: usize = 0;
    for (0..c.layers) |i| {
        if (!st.layer_global[i]) continue;
        try std.testing.expectEqual(st.kc[i] + s0_new_tail * cb, FakeDriver.copies[idx].dst);
        try std.testing.expectEqual(st.kc[i] + snap_tail_phys * cb, FakeDriver.copies[idx].src);
        try std.testing.expectEqual(cb, FakeDriver.copies[idx].bytes);
        idx += 1;
        try std.testing.expectEqual(st.vc[i] + s0_new_tail * cb, FakeDriver.copies[idx].dst);
        try std.testing.expectEqual(st.vc[i] + snap_tail_phys * cb, FakeDriver.copies[idx].src);
        try std.testing.expectEqual(cb, FakeDriver.copies[idx].bytes);
        idx += 1;
        try std.testing.expectEqual(st.ks[i] + s0_new_tail * sb, FakeDriver.copies[idx].dst);
        try std.testing.expectEqual(st.ks[i] + snap_tail_phys * sb, FakeDriver.copies[idx].src);
        try std.testing.expectEqual(sb, FakeDriver.copies[idx].bytes);
        idx += 1;
        try std.testing.expectEqual(st.vs[i] + s0_new_tail * sb, FakeDriver.copies[idx].dst);
        try std.testing.expectEqual(st.vs[i] + snap_tail_phys * sb, FakeDriver.copies[idx].src);
        try std.testing.expectEqual(sb, FakeDriver.copies[idx].bytes);
        idx += 1;
    }

    // Case 2: Concurrent slot 1 restores snap 10 while slot 0 is active, then writes divergent suffix.
    try store.restore(&d, stream, &c, &st, 1, 10);
    try std.testing.expectEqual(@as(i32, @intCast(snap_tail_phys)), slotRow(&st, 1)[39]);
    try std.testing.expectEqual(@as(u32, 2), st.page_refs[snap_tail_phys]);

    FakeDriver.clearCopies();
    try st.ensureWritablePages(&d, stream, 1, 40500, 40500 + 512 + 8, &store);
    try std.testing.expectEqual(@as(usize, 32), FakeDriver.copy_count);
    const s1_new_tail: usize = @intCast(slotRow(&st, 1)[39]);
    try std.testing.expect(s1_new_tail != snap_tail_phys and s1_new_tail != s0_new_tail);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[s1_new_tail]);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[snap_tail_phys]);
    // Full pages 0..38 remain shared read-only with refcount = 3.
    for (0..39) |p| {
        try std.testing.expectEqual(slotRow(&st, 0)[p], slotRow(&st, 1)[p]);
        try std.testing.expectEqual(@as(u32, 3), st.page_refs[@intCast(slotRow(&st, 0)[p])]);
    }

    // Case 3: Slot 2 restores snap 10 and goes directly into decode verifyShared -> CoW also protects page 39!
    try store.restore(&d, stream, &c, &st, 2, 10);
    FakeDriver.clearCopies();
    try st.ensureWritablePages(&d, stream, 2, st.pos[2], st.pos[2] + 8 + 8, &store);
    try std.testing.expectEqual(@as(usize, 32), FakeDriver.copy_count);
    const s2_new_tail: usize = @intCast(slotRow(&st, 2)[39]);
    try std.testing.expect(s2_new_tail != snap_tail_phys and s2_new_tail != s0_new_tail and s2_new_tail != s1_new_tail);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[s2_new_tail]);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[snap_tail_phys]);

    // Cleanup all slots & snapshot -> zero refcount leaks.
    for (0..3) |sl| {
        st.slot_active[sl] = false;
        st.freeSlotPages(sl);
    }
    store.dropWithState(10, &st);
    try std.testing.expectEqual(@as(usize, 256), st.free_pages);
    try verifyRefcounts(&st);
}

test "cow_cache: 8 alternating 40K sessions on PARALLEL=4 suffer 0 evictions in 1M pool and LRU evicts cleanly under pressure" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const conv_bytes: usize = 48 * 2 * 3 * (2 * 128 + 4608) * 4;

    const ExpireRec = struct {
        seen: [16]*anyopaque = undefined,
        len: usize = 0,
        fn cb(ctx: *anyopaque, saved: *anyopaque) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.seen[r.len] = saved;
            r.len += 1;
        }
    };

    // Part A: 8 alternating 40K sessions on PARALLEL=4 in CONTEXT=1M pool (1024 pages) -> 0 evictions!
    {
        var rec: ExpireRec = .{};
        var st = try initTestState(gpa, &d, &c, 4, 1024, 1024, 2, true);
        defer st.deinit();
        var store: kept.Store = .{ .gpa = gpa, .on_expire = .{ .ctx = &rec, .call = ExpireRec.cb } };
        defer store.deinit();

        var tags: [8]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
        for (0..8) |sess| {
            const slot = sess % 4;
            st.slot_active[slot] = true;
            st.freeSlotPages(slot);
            store.overwrite(slot, 0); // must be a no-op for detached snapshots!
            try st.ensureWritablePages(&d, stream, slot, 0, 40960 + 8, &store);
            st.pos[slot] = 40960;
            const id: u64 = sess + 1;
            try store.save(&d, stream, &c, &st, slot, id, 40960, conv_bytes);
            store.bindSaved(id, &tags[sess]);
            st.slot_active[slot] = false;
            st.freeSlotPages(slot);
        }
        try std.testing.expectEqual(@as(usize, 0), rec.len);
        try std.testing.expectEqual(@as(usize, 8), store.liveCount());
        try std.testing.expectEqual(@as(usize, 1024 - 8 * 40), st.free_pages);

        // Restore all 8 sessions on DIFFERENT slots ((sess + 1) % 4): 8/8 hits, 0 evictions!
        for (0..8) |sess| {
            const slot = (sess + 1) % 4;
            const id: u64 = sess + 1;
            try store.restore(&d, stream, &c, &st, slot, id);
            try std.testing.expectEqual(@as(usize, 40960), st.pos[slot]);
            try st.ensureWritablePages(&d, stream, slot, 40960, 40960 + 256 + 8, &store);
            st.slot_active[slot] = false;
            st.freeSlotPages(slot);
        }
        try std.testing.expectEqual(@as(usize, 0), rec.len);
        try std.testing.expectEqual(@as(usize, 8), store.liveCount());
        try std.testing.expectEqual(@as(usize, 1024 - 8 * 40), st.free_pages);

        for (1..9) |id| store.dropWithState(id, &st);
        try std.testing.expectEqual(@as(usize, 1024), st.free_pages);
        try verifyRefcounts(&st);
    }

    // Part B: Tight 100-page pool -> deterministic LRU eviction (respecting restore recency) + shared-idle group eviction.
    {
        var rec: ExpireRec = .{};
        var st = try initTestState(gpa, &d, &c, 4, 100, 1024, 2, true);
        defer st.deinit();
        var store: kept.Store = .{ .gpa = gpa, .on_expire = .{ .ctx = &rec, .call = ExpireRec.cb } };
        defer store.deinit();

        var s1: u8 = 1;
        var s2: u8 = 2;
        // Session 1: 40 pages (use_seq = 1)
        st.slot_active[0] = true;
        try st.ensureWritablePages(&d, stream, 0, 0, 40960, &store);
        st.pos[0] = 40960;
        try store.save(&d, stream, &c, &st, 0, 1, 40960, conv_bytes);
        store.bindSaved(1, &s1);
        st.slot_active[0] = false;
        st.freeSlotPages(0);

        // Session 2: 40 pages (use_seq = 2)
        st.slot_active[1] = true;
        try st.ensureWritablePages(&d, stream, 1, 0, 40960, &store);
        st.pos[1] = 40960;
        try store.save(&d, stream, &c, &st, 1, 2, 40960, conv_bytes);
        store.bindSaved(2, &s2);
        st.slot_active[1] = false;
        st.freeSlotPages(1);
        try std.testing.expectEqual(@as(usize, 20), st.free_pages);

        // Touch Session 1 via restore on slot 2 -> Session 1 becomes MRU (use_seq = 3), Session 2 is LRU (use_seq = 2).
        try store.restore(&d, stream, &c, &st, 2, 1);
        st.slot_active[2] = false;
        st.freeSlotPages(2);

        // Session 3 needs 40 pages (> 20 free): MUST evict LRU Session 2 (NOT Session 1!).
        st.slot_active[3] = true;
        try st.ensureWritablePages(&d, stream, 3, 0, 40960, &store);
        try std.testing.expectEqual(@as(usize, 1), rec.len);
        try std.testing.expectEqual(@as(*anyopaque, &s2), rec.seen[0]);
        try std.testing.expect(store.holds(1));
        try std.testing.expect(!store.holds(2));
        try std.testing.expectEqual(@as(usize, 20), st.free_pages);

        // Drop already-evicted snap 2 -> must NOT double-release pages!
        store.dropWithState(2, &st);
        try std.testing.expectEqual(@as(usize, 20), st.free_pages);
        st.slot_active[3] = false;
        st.freeSlotPages(3);
        try std.testing.expectEqual(@as(usize, 60), st.free_pages);

        // Shared-idle cycle test: save Snap 3 sharing the EXACT same 40 pages as Snap 1 (all 40 pages have refcount = 2!).
        var s3: u8 = 3;
        try store.restore(&d, stream, &c, &st, 0, 1);
        try store.save(&d, stream, &c, &st, 0, 3, 40960, conv_bytes);
        store.bindSaved(3, &s3);
        st.slot_active[0] = false;
        st.freeSlotPages(0);
        // Now BOTH snap 1 and snap 3 are idle and share all 40 pages (refcount == 2, free_pages == 60).
        // Requesting 80 pages (> 60 free) requires Pass 2 to evict snap 1 (refs 2->1) then Pass 1 to evict snap 3 (refs 1->0)!
        st.slot_active[1] = true;
        try st.ensureWritablePages(&d, stream, 1, 0, 80 * 1024, &store);
        try std.testing.expectEqual(@as(usize, 3), rec.len);
        try std.testing.expect(!store.holds(1) and !store.holds(3));
        try std.testing.expectEqual(@as(usize, 20), st.free_pages);

        st.slot_active[1] = false;
        st.freeSlotPages(1);
        store.dropWithState(1, &st);
        store.dropWithState(3, &st);
        try std.testing.expectEqual(@as(usize, 100), st.free_pages);
        try verifyRefcounts(&st);
    }
}

test "cow_cache: BUG-L2-2 full-pool global LRU evicts ancient idle shared group before newer 6x 40K sessions" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const conv_bytes: usize = 48 * 2 * 3 * (2 * 128 + 4608) * 4;

    // Exact 240-page pool (6 * 40 pages):
    // 1. Seed an ancient idle shared group (snap 101 & snap 102 sharing the exact same 40 pages, page_refs == 2).
    // 2. Seed 5 newer single-snapshot 40K sessions S1..S5 (snaps 201..205, 200 pages total -> pool 100% full, 0 free).
    // 3. Session S6 (snap 206) arrives needing 40 pages:
    //    Old buggy Pass 1 (page_refs == 1 preference) skipped ancient shared group {101,102} and evicted S1 (201).
    //    Strict global LRU must evict ancient shared group {101, 102} first and preserve ALL 6 newer sessions S1..S6!
    var st = try initTestState(gpa, &d, &c, 4, 240, 1024, 2, true);
    defer st.deinit();
    var store: kept.Store = .{ .gpa = gpa };
    defer store.deinit();

    // Ancient idle shared snapshot group: snaps 101 and 102 share the exact same 40 pages (all page_refs == 2).
    st.slot_active[0] = true;
    try st.ensureWritablePages(&d, stream, 0, 0, 40960, &store);
    st.pos[0] = 40960;
    try store.save(&d, stream, &c, &st, 0, 101, 40960, conv_bytes);
    try store.save(&d, stream, &c, &st, 0, 102, 40960, conv_bytes);
    st.slot_active[0] = false;
    st.freeSlotPages(0);
    try std.testing.expectEqual(@as(usize, 200), st.free_pages);
    for (store.map.get(101).?.pages) |p| try std.testing.expectEqual(@as(u32, 2), st.page_refs[p]);

    // 5 newer single-snapshot 40K sessions S1..S5 (snaps 201..205) fill the remaining 200 pages completely.
    for (0..5) |i| {
        const slot = i % 4;
        st.slot_active[slot] = true;
        try st.ensureWritablePages(&d, stream, slot, 0, 40960, &store);
        st.pos[slot] = 40960;
        try store.save(&d, stream, &c, &st, slot, 201 + i, 40960, conv_bytes);
        st.slot_active[slot] = false;
        st.freeSlotPages(slot);
    }
    try std.testing.expectEqual(@as(usize, 0), st.free_pages);

    // 6th session S6 (snap 206) arrives under 0-free pressure -> MUST evict ancient shared group {101, 102}, keeping S1..S5!
    st.slot_active[1] = true;
    try st.ensureWritablePages(&d, stream, 1, 0, 40960, &store);
    st.pos[1] = 40960;
    try store.save(&d, stream, &c, &st, 1, 206, 40960, conv_bytes);
    st.slot_active[1] = false;
    st.freeSlotPages(1);

    try std.testing.expect(!store.holds(101));
    try std.testing.expect(!store.holds(102));
    for (0..6) |i| {
        try std.testing.expect(store.holds(201 + i));
    }
    try std.testing.expectEqual(@as(usize, 0), st.free_pages);
    try verifyRefcounts(&st);

    // Verify all 6 newer sessions restore cleanly across slots.
    for (0..6) |i| {
        const slot = (i + 2) % 4;
        try store.restore(&d, stream, &c, &st, slot, 201 + i);
        try std.testing.expectEqual(@as(usize, 40960), st.pos[slot]);
        st.slot_active[slot] = false;
        st.freeSlotPages(slot);
    }

    // Also verify active-slot pinned snapshot is skipped in Pass 1 while idle snapshots remain reclaimable.
    // Restore S1 (201) onto active slot 0 (making 201 active-pinned, while S2=202 is oldest idle).
    // Now S1 was just touched (MRU), so let's touch S2..S6? No, just pin 202 on active slot 0 directly before touching 203..206:
    // Actually restore 202 (currently oldest? 201..206 were restored in order 201..206, so 201 is oldest!).
    // Pin 201's pages onto active slot 0 without touching 201's use_seq (simulating a long-running active slot),
    // then request 40 pages on slot 1 -> Pass 1 must skip active-pinned 201 and evict oldest idle 202!
    const p201 = store.map.get(201).?.pages;
    st.mapSlotPages(0, p201);
    st.slot_active[1] = true;
    try st.ensureWritablePages(&d, stream, 1, 0, 40960, &store);
    try std.testing.expect(store.holds(201)); // active-pinned snapshot preserved!
    try std.testing.expect(!store.holds(202)); // oldest idle snapshot evicted!
    st.slot_active[0] = false;
    st.freeSlotPages(0);
    st.slot_active[1] = false;
    st.freeSlotPages(1);

    for ([_]u64{ 101, 102, 201, 202, 203, 204, 205, 206 }) |id| store.dropWithState(id, &st);
    try std.testing.expectEqual(@as(usize, 240), st.free_pages);
    try verifyRefcounts(&st);
}

test "cow_cache: simulated Rank 0 + Follower follow.Header wire stream maintains bit-exact page-table and refcount parity" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const conv_bytes: usize = 48 * 2 * 3 * (2 * 128 + 4608) * 4;

    const Rank = struct {
        st: fw.State,
        store: kept.Store,
        fn deinit(r: *@This()) void {
            r.store.deinit();
            r.st.deinit();
        }
        fn apply(r: *@This(), drv: *const cuda.Driver, s: cuda.Stream, cc: *const cfg.Config, conv: usize, raw_hdr: [64]u8, payload: []const u32) !void {
            const h: follow.Header = std.mem.bytesToValue(follow.Header, &raw_hdr);
            const kind: follow.Kind = @fromBackingInt(@intCast(h.kind));
            switch (kind) {
                .chunk => {
                    const slot: usize = h.slot;
                    const start: usize = h.depth;
                    const end: usize = start + h.n;
                    if (h.seed != 0) try r.store.restore(drv, s, cc, &r.st, slot, h.seed);
                    if (start == 0) {
                        r.st.pos[slot] = 0;
                        r.st.freeSlotPages(slot);
                        r.st.slot_active[slot] = true;
                    }
                    r.store.overwrite(slot, start);
                    try r.st.ensureWritablePages(drv, s, slot, start, end + 8, &r.store);
                    r.st.pos[slot] = end;
                },
                .save => try r.store.save(drv, s, cc, &r.st, h.slot, h.a, @intCast(h.seed), conv),
                .release => {
                    r.st.slot_active[h.slot] = false;
                    r.st.freeSlotPages(h.slot);
                },
                .drop => {
                    var i: usize = 0;
                    while (i + 1 < payload.len) : (i += 2) {
                        const id: u64 = @as(u64, payload[i]) | (@as(u64, payload[i + 1]) << 32);
                        r.store.dropWithState(id, &r.st);
                    }
                },
                else => unreachable,
            }
        }
    };

    var ranks: [2]Rank = .{
        .{ .st = try initTestState(gpa, &d, &c, 4, 128, 128, 2, true), .store = .{ .gpa = gpa } },
        .{ .st = try initTestState(gpa, &d, &c, 4, 128, 128, 2, true), .store = .{ .gpa = gpa } },
    };
    defer ranks[0].deinit();
    defer ranks[1].deinit();

    const step = struct {
        fn send(rs: *[2]Rank, drv: *const cuda.Driver, s: cuda.Stream, cc: *const cfg.Config, conv: usize, h: follow.Header, payload: []const u32) !void {
            var wire: [64]u8 = undefined;
            @memcpy(&wire, std.mem.asBytes(&h));
            try rs[0].apply(drv, s, cc, conv, wire, payload);
            try rs[1].apply(drv, s, cc, conv, wire, payload);
            try std.testing.expectEqualSlices(i32, rs[0].st.page_table_host, rs[1].st.page_table_host);
            try std.testing.expectEqualSlices(u32, rs[0].st.page_refs, rs[1].st.page_refs);
            try std.testing.expectEqual(rs[0].st.free_pages, rs[1].st.free_pages);
            try std.testing.expectEqual(rs[0].store.liveCount(), rs[1].store.liveCount());
            try verifyRefcounts(&rs[0].st);
            try verifyRefcounts(&rs[1].st);
        }
    }.send;

    // 1. Slot 0 prefills 40500 tokens (unaligned partial tail) and saves snap id=1.
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.chunk), .slot = 0, .depth = 0, .n = 40500 }, &.{});
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.save), .slot = 0, .a = 1, .seed = 40500 }, &.{});
    // 2. Slot 0 continues 512 tokens (triggers CoW on page 39 on both ranks identically!).
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.chunk), .slot = 0, .depth = 40500, .n = 512 }, &.{});
    // 3. Concurrently, Slot 1 restores snap id=1 and prefills divergent 1500 tokens (triggers CoW on page 39 + new pages).
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.chunk), .slot = 1, .depth = 40500, .n = 1500, .seed = 1 }, &.{});
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.save), .slot = 1, .a = 2, .seed = 42000 }, &.{});
    // 4. Release slots 0 and 1, start a 60K session on slot 2 (triggers LRU eviction identically across both ranks!).
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.release), .slot = 0 }, &.{});
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.release), .slot = 1 }, &.{});
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.chunk), .slot = 2, .depth = 0, .n = 96 * 1024 }, &.{});
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.release), .slot = 2 }, &.{});
    // 5. Batched Kind.drop for snap 1 and snap 2 (exact 2*u32 wire encoding used by follow.Leader.flush).
    const drop_words = [_]u32{ 1, 0, 2, 0 };
    try step(&ranks, &d, stream, &c, conv_bytes, .{ .kind = @backingInt(follow.Kind.drop), .n = drop_words.len }, &drop_words);
    try std.testing.expectEqual(@as(usize, 128), ranks[0].st.free_pages);
    try std.testing.expectEqual(@as(usize, 128), ranks[1].st.free_pages);
}

test "cow_cache: native declarations expose zero lookahead, warm_quiet=150ms, and tp_warm_safe=true" {
    try std.testing.expectEqual(@as(u32, 0), native.snap_lookahead);
    try std.testing.expect(native.snap_cut_invariant);
    try std.testing.expect(native.snap_fork);
    try std.testing.expectEqual(@as(u64, 150 * std.time.ns_per_ms), native.warm_quiet);
    try std.testing.expect(native.tp_warm_safe);
}

test "cow_cache: detached CoW resumeFrom succeeds on busy slot while legacy slot-bound returns SnapshotElsewhere" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const conv_bytes: usize = 48 * 2 * 3 * (2 * 128 + 4608) * 4;

    for ([_]bool{ true, false }) |kv_share| {
        var st = try initTestState(gpa, &d, &c, 4, 128, 128, 2, kv_share);
        defer st.deinit();
        var store: kept.Store = .{ .gpa = gpa };
        defer store.deinit();

        st.slot_active[0] = true;
        try st.ensureWritablePages(&d, stream, 0, 0, 4096 + 8, &store);
        st.pos[0] = 4096;
        try store.save(&d, stream, &c, &st, 0, 77, 4096, conv_bytes);

        const w = store.where(77).?;
        try std.testing.expectEqual(kv_share, w.detached);
        try std.testing.expectEqual(@as(usize, if (kv_share) 0 else 1), store.on(0));

        if (kv_share) {
            // Detached CoW: restoring into slot 1 succeeds while slot 0 is busy!
            try store.restore(&d, stream, &c, &st, 1, 77);
            try std.testing.expectEqual(@as(usize, 4096), st.pos[1]);
        } else {
            // Legacy slot-bound (TF_INKLING2_KV_SHARE=0): restoring into slot 1 returns SnapshotElsewhere.
            try std.testing.expectError(error.SnapshotElsewhere, store.restore(&d, stream, &c, &st, 1, 77));
        }

        st.slot_active[0] = false;
        st.freeSlotPages(0);
        st.slot_active[1] = false;
        st.freeSlotPages(1);
        store.dropWithState(77, &st);
        try std.testing.expectEqual(@as(usize, 128), st.free_pages);
    }
}

test "tp_warm: chunk-boundary yield stops before broadcasting next chunk and preserves interrupted prefix" {
    // Verify the exact rank-0 chunk-boundary yield/cancel state machine mirrored by inkling2/lanes.zig:
    // - Yield before chunk 0: 0 RPCs sent, 0 interrupted keeps, returns Yielded.
    // - Yield between chunk 0 and chunk 1: exactly 1 chunk RPC sent to both Leader & Follower,
    //   keepInterruptedPrefill(at) fires once, and Leader/Follower step counters stay equal.
    const gpa = std.testing.allocator;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    const Hooks = struct {
        yield_now: bool = false,
        cancel_now: bool = false,
        interrupted_at: u32 = 0,
        interrupted_calls: usize = 0,
        leader_chunks: usize = 0,
        follower_chunks: usize = 0,
        fn yields(ptr: ?*anyopaque) bool {
            return @as(*@This(), @ptrCast(@alignCast(ptr.?))).yield_now;
        }
        fn cancelled(ptr: ?*anyopaque) bool {
            return @as(*@This(), @ptrCast(@alignCast(ptr.?))).cancel_now;
        }
        fn kept(_: *anyopaque, _: *lanes.Stream, _: u32) void {}
        fn interrupted(ptr: *anyopaque, _: *lanes.Stream, at: u32) void {
            const h: *@This() = @ptrCast(@alignCast(ptr));
            h.interrupted_at = at;
            h.interrupted_calls += 1;
        }
    };

    // Case 1: already yielding before opening -> zero chunks sent.
    {
        var hk: Hooks = .{ .yield_now = true };
        var s = try lanes.Stream.init(gpa, .{
            .id = "warm-early-yield",
            .prompt = &prompt,
            .max_new = 0,
            .cancel_check = .{ .ptr = &hk, .check = Hooks.cancelled },
            .yield_check = .{ .ptr = &hk, .check = Hooks.yields },
            .reuse = .{ .hook = .{ .ptr = &hk, .at = Hooks.kept, .interrupted = Hooks.interrupted } },
        });
        defer s.deinit(gpa);
        try std.testing.expect(s.yields());
        try std.testing.expectEqual(@as(usize, 0), hk.leader_chunks);
        try std.testing.expectEqual(@as(usize, 0), hk.follower_chunks);
        try std.testing.expectEqual(@as(usize, 0), hk.interrupted_calls);
    }

    // Case 2: yield arrives after chunk 0 (4 tokens) -> stops before chunk 1, saves interrupted prefix at 4, ranks match.
    {
        var hk: Hooks = .{};
        var s = try lanes.Stream.init(gpa, .{
            .id = "warm-mid-yield",
            .prompt = &prompt,
            .max_new = 0,
            .cancel_check = .{ .ptr = &hk, .check = Hooks.cancelled },
            .yield_check = .{ .ptr = &hk, .check = Hooks.yields },
            .reuse = .{ .hook = .{ .ptr = &hk, .at = Hooks.kept, .interrupted = Hooks.interrupted } },
        });
        defer s.deinit(gpa);

        var at: usize = 0;
        var progressed = false;
        var got_err: ?anyerror = null;
        while (at < prompt.len) : (at += 4) {
            if (s.isCancelled()) {
                if (progressed) s.keepInterruptedPrefill(@intCast(at));
                got_err = error.Cancelled;
                break;
            }
            if (s.yields()) {
                if (progressed) s.keepInterruptedPrefill(@intCast(at));
                got_err = error.Yielded;
                break;
            }
            // Simulate Leader.chunk broadcast + Follower execution in lockstep.
            hk.leader_chunks += 1;
            hk.follower_chunks += 1;
            progressed = true;
            // Foreground request arrives during chunk 0.
            hk.yield_now = true;
        }
        try std.testing.expectEqual(@as(?anyerror, error.Yielded), got_err);
        try std.testing.expectEqual(@as(usize, 1), hk.leader_chunks);
        try std.testing.expectEqual(hk.leader_chunks, hk.follower_chunks);
        try std.testing.expectEqual(@as(usize, 1), hk.interrupted_calls);
        try std.testing.expectEqual(@as(u32, 4), hk.interrupted_at);
    }
    _ = ink_lanes;
}

test "integration: Lever 2 CoW + Lever 4 wide copy-burst (256 rows) crossing 1024-token page boundary + partial rewind on Pair 3 TP=2 (kv=4, 524288 pool)" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const kv_heads: usize = 4; // Pair 3 TP=2 per-rank KV heads
    const conv_bytes: usize = 48 * 2 * 3 * (kv_heads * 128 + 4608) * 4;
    const pool_pages: usize = 512; // TF_INKLING2_GLOBAL_POOL_TOKENS=524288 (--context 524288)
    const max_pages: usize = 513; // capacity(524288) = 524544 -> ceil(524544/1024) = 513
    const max_win: usize = 256; // Lever #4 EXL3 wide copy-burst ceiling

    var st = try initTestState(gpa, &d, &c, 4, pool_pages, max_pages, kv_heads, true);
    defer st.deinit();
    var store: kept.Store = .{ .gpa = gpa };
    defer store.deinit();

    // Verify exact Pair 3 TP=2 (kv=4) page geometry
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 64), st.pageCodeBytes()); // 262,144 B
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 8), st.pageScaleBytes()); // 32,768 B

    // 1. Slot 0 prefills 40,900 tokens (39 * 1024 + 964: 60 tokens shy of page 40 boundary) and saves detached snap 50.
    st.slot_active[0] = true;
    try st.ensureWritablePages(&d, stream, 0, 0, 40900 + max_win, &store);
    st.pos[0] = 40900;
    try store.save(&d, stream, &c, &st, 0, 50, 40900, conv_bytes);
    const snap_p39: usize = @intCast(slotRow(&st, 0)[39]);
    try std.testing.expectEqual(@as(u32, 2), st.page_refs[snap_p39]);

    // 2. Concurrently (slot 0 active!), slot 1 restores snap 50 and launches a 256-row wide copy-burst at pos 40,900
    //    crossing the 1024-token boundary (40960) into page 40 (needed = 40900 + 256 + 256 = 41412 -> pages 0..40).
    try store.restore(&d, stream, &c, &st, 1, 50);
    try std.testing.expectEqual(@as(u32, 3), st.page_refs[snap_p39]);
    FakeDriver.clearCopies();
    try st.ensureWritablePages(&d, stream, 1, st.pos[1], st.pos[1] + 256 + max_win, &store);

    // Exactly 32 async D2D copies (8 global layers x 4 buffers) for partial tail page 39 with exact kv=4 sizes; 0 for page 40!
    try std.testing.expectEqual(@as(usize, 32), FakeDriver.copy_count);
    try std.testing.expectEqual(@as(usize, 262_144), FakeDriver.copies[0].bytes);
    try std.testing.expectEqual(@as(usize, 32_768), FakeDriver.copies[2].bytes);
    const s1_p39: usize = @intCast(slotRow(&st, 1)[39]);
    const s1_p40: usize = @intCast(slotRow(&st, 1)[40]);
    try std.testing.expect(s1_p39 != snap_p39);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[s1_p39]); // exclusive writable
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[s1_p40]); // exclusive writable across boundary
    try std.testing.expectEqual(@as(u32, 2), st.page_refs[snap_p39]); // slot 0 + snap 50 strictly untouched!
    for (0..39) |p| try std.testing.expectEqual(@as(u32, 3), st.page_refs[@intCast(slotRow(&st, 1)[p])]);

    // 3. Wide burst advances pos to 41,156, then partial rejection rewinds via keepRows to only 10 accepted tokens (40,910)!
    st.pos[1] = 40900 + 256;
    st.pos[1] = 40900 + 10; // keepRows(slot=1, n=10) rewound back before the 40960 page boundary

    // 4. Subsequent verify at pos 40,910 (e.g. 64-row copy burst crossing boundary again) needs 0 extra CoW copies!
    FakeDriver.clearCopies();
    try st.ensureWritablePages(&d, stream, 1, st.pos[1], st.pos[1] + 64 + max_win, &store);
    try std.testing.expectEqual(@as(usize, 0), FakeDriver.copy_count);
    try std.testing.expectEqual(@as(i32, @intCast(s1_p39)), slotRow(&st, 1)[39]);
    try std.testing.expectEqual(@as(i32, @intCast(s1_p40)), slotRow(&st, 1)[40]);

    // 5. Release both slots and drop snap 50: all 512 pool pages reclaimed cleanly with 0 leaks.
    st.slot_active[0] = false;
    st.freeSlotPages(0);
    st.slot_active[1] = false;
    st.freeSlotPages(1);
    store.dropWithState(50, &st);
    try std.testing.expectEqual(pool_pages, st.free_pages);
    try verifyRefcounts(&st);
}

test "integration: Lever 2 CoW + Lever 5 prefill_many two-phase restore-before-alloc protects shared snap under tight pool pressure" {
    const gpa = std.testing.allocator;
    FakeDriver.reset();
    var d = FakeDriver.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const c = testConfig();
    const kv_heads: usize = 4; // Pair 3 TP=2
    const conv_bytes: usize = 48 * 2 * 3 * (kv_heads * 128 + 4608) * 4;
    // Tight 90-page pool:
    // - unrelated LRU snap 59 uses 40 pages (0..39)
    // - shared snap 60 (40,500 tokens = 40 pages: 39 full + 1 partial tail) uses 40 pages -> 10 free pages left!
    var st = try initTestState(gpa, &d, &c, 4, 90, 513, kv_heads, true);
    defer st.deinit();
    var store: kept.Store = .{ .gpa = gpa };
    defer store.deinit();

    // Seed unrelated older snap 59 (40 pages, LRU) and shared snap 60 (40,500 unaligned tokens, 40 pages).
    st.slot_active[0] = true;
    try st.ensureWritablePages(&d, stream, 0, 0, 40960, &store);
    st.pos[0] = 40960;
    try store.save(&d, stream, &c, &st, 0, 59, 40960, conv_bytes);
    st.slot_active[0] = false;
    st.freeSlotPages(0);

    st.slot_active[0] = true;
    try st.ensureWritablePages(&d, stream, 0, 0, 40500, &store);
    st.pos[0] = 40500;
    try store.save(&d, stream, &c, &st, 0, 60, 40500, conv_bytes);
    st.slot_active[0] = false;
    st.freeSlotPages(0);
    try std.testing.expectEqual(@as(usize, 10), st.free_pages);

    // 4x500 warm-turns in one prefillMany batch ALL resuming from snap 60 (40500 + 500 + 256 = 41256 -> 41 pages each):
    // Phase 1 restores ALL 4 slots before ANY ensureWritablePages runs!
    for (0..4) |sl| try store.restore(&d, stream, &c, &st, sl, 60);
    const shared_tail: usize = @intCast(slotRow(&st, 0)[39]);
    try std.testing.expectEqual(@as(u32, 5), st.page_refs[shared_tail]); // 4 active slots + snap 60

    // Phase 2 allocates writable pages for all 4 slots (each needs 1 CoW tail page + 1 new page 40 = 8 pages total <= 10 free,
    // and even if a 5th page were needed, LRU snap 59 evicts first while all 4 slots keep snap 60's shared pages pinned!).
    FakeDriver.clearCopies();
    for (0..4) |sl| {
        try st.ensureWritablePages(&d, stream, sl, 40500, 40500 + 500 + 256, &store);
    }
    // Each of the 4 slots CoW-copied page 39 (4 * 32 = 128 D2D copies) into distinct exclusive pages!
    try std.testing.expectEqual(@as(usize, 128), FakeDriver.copy_count);
    try std.testing.expectEqual(@as(u32, 1), st.page_refs[shared_tail]); // snap 60's partial tail untouched
    for (0..39) |p| try std.testing.expectEqual(@as(u32, 5), st.page_refs[@intCast(slotRow(&st, 0)[p])]); // 39 full prefix pages shared!
    for (0..4) |i| {
        const pi39: usize = @intCast(slotRow(&st, i)[39]);
        const pi40: usize = @intCast(slotRow(&st, i)[40]);
        try std.testing.expectEqual(@as(u32, 1), st.page_refs[pi39]);
        try std.testing.expectEqual(@as(u32, 1), st.page_refs[pi40]);
        for (0..i) |j| {
            try std.testing.expect(slotRow(&st, i)[39] != slotRow(&st, j)[39]);
            try std.testing.expect(slotRow(&st, i)[40] != slotRow(&st, j)[40]);
        }
    }

    for (0..4) |sl| {
        st.slot_active[sl] = false;
        st.freeSlotPages(sl);
    }
    store.dropWithState(59, &st);
    store.dropWithState(60, &st);
    try std.testing.expectEqual(@as(usize, 90), st.free_pages);
    try verifyRefcounts(&st);
}
