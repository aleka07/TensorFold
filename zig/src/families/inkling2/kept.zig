//! Kept prompt states: a slot's sliding rings and conv states copied out; global rows are either refcounted
//! detached pool pages (TF_INKLING2_KV_SHARE=1 with paged int4 KV pool) or slot-bound (legacy mode).
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("shape.zig");
const fw = @import("forward.zig");

/// One kept state: its copied sliding+conv buffer (null once expired/evicted), its retained global KV page IDs
/// when detached (`detached == true`), its deterministic LRU sequence, and its bound `prompt_cache.Saved` handle.
const Snap = struct {
    slot: usize,
    at: usize,
    buf: ?cuda.DeviceBuffer,
    pages: []u32 = &.{},
    use_seq: u64 = 0,
    detached: bool = false,
    saved: ?*anyopaque = null,
};

/// Notification sent to core's prompt_cache.Store when an overwritten slot invalidates a kept snapshot.
pub const Expire = struct { ctx: *anyopaque, call: *const fn (*anyopaque, *anyopaque) void };

/// Maximum sliding rows a compact snapshot holds: the live sliding window (`c.window`, 1024), clamped to `st.ring[0]`.
pub fn windowRows(c: *const cfg.Config, st: *const fw.State) usize {
    if (c.window == 0) return st.ring[0];
    return @min(@as(usize, c.window), st.ring[0]);
}

/// Live sliding rows stored for a snapshot at committed length `at`: `min(at, windowRows(c, st))`.
pub fn compactRows(c: *const cfg.Config, st: *const fw.State, at: usize) usize {
    return @min(at, windowRows(c, st));
}

/// Contiguous ring-buffer span decomposition for the `rows` live positions `[at - rows, at) mod ring`.
/// Span 0 covers `[start0, start0 + len0)`; when the window wraps past `ring`, Span 1 covers `[0, len1)`.
pub const RingSpans = struct {
    start0: usize,
    len0: usize,
    len1: usize,
};

pub fn slidingSpans(ring: usize, at: usize, rows: usize) RingSpans {
    if (rows == 0 or ring == 0) return .{ .start0 = 0, .len0 = 0, .len1 = 0 };
    std.debug.assert(rows <= ring and rows <= at);
    const start_ring = (at - rows) % ring;
    const len0 = @min(rows, ring - start_ring);
    return .{ .start0 = start_ring, .len0 = len0, .len1 = rows - len0 };
}

fn codeRowBytes(c: *const cfg.Config, st: *const fw.State) usize {
    if (st.kv4) return @import("kernels.zig").code4_bytes;
    return @as(usize, c.head_dim) * @as(usize, if (st.kv8) 1 else 2);
}

fn scaleRowBytes(st: *const fw.State) usize {
    if (st.kv4) return @import("kernels.zig").scale4_bytes;
    return if (st.kv8) 4 else 0;
}

/// Compact snapshot bytes for `rows` sliding rows per head (plus conv states).
pub fn bytesForRows(c: *const cfg.Config, st: *const fw.State, rows: usize, conv: usize) u64 {
    const per_layer: u64 = 2 * @as(u64, st.kv) * rows * (codeRowBytes(c, st) + scaleRowBytes(st));
    var total: u64 = conv;
    for (0..c.layers) |i| {
        if (c.layer[i] == .sliding) total += per_layer;
    }
    return total;
}

/// Worst-case bytes a compact kept state takes on this rank: `min(window, st.ring[0])` live sliding rows per head, then conv states.
pub fn bytes(c: *const cfg.Config, st: *const fw.State, conv: usize) u64 {
    return bytesForRows(c, st, windowRows(c, st), conv);
}

/// Exact bytes a compact kept state at committed length `at` allocates: `min(at, window, st.ring[0])` sliding rows, then conv states.
pub fn bytesAt(c: *const cfg.Config, st: *const fw.State, at: usize, conv: usize) u64 {
    return bytesForRows(c, st, compactRows(c, st, at), conv);
}

/// States by id (the same ids on every rank); detached snapshots own refcounted global pool pages.
pub const Store = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(u64, Snap) = .empty,
    clock: u64 = 0,
    on_expire: ?Expire = null,

    pub fn deinit(s: *Store) void {
        s.on_expire = null;
        var it = s.map.valueIterator();
        while (it.next()) |x| {
            if (x.buf) |*b| b.free();
            if (x.pages.len > 0) s.gpa.free(x.pages);
        }
        s.map.deinit(s.gpa);
    }

    pub fn unbindExpire(s: *Store) void {
        s.on_expire = null;
    }

    /// Associate a saved snapshot id with its prompt-cache `Saved` handle so expiry notifies the host store.
    pub fn bindSaved(s: *Store, id: u64, saved: *anyopaque) void {
        if (s.map.getPtr(id)) |x| x.saved = saved;
    }

    /// The slot of snapshot `id` (even if overwritten), for legacy page reclamation on `dropState`.
    pub fn slotOf(s: *const Store, id: u64) ?usize {
        const x = s.map.get(id) orelse return null;
        return x.slot;
    }

    /// The slot's state at `at` copied under `id`. In detached CoW mode (`st.kv_share`), retains the slot's
    /// global KV page IDs in the refcounted pool so any slot can later restore this prefix without `SnapshotElsewhere`.
    pub fn save(s: *Store, d: *const cuda.Driver, stream: cuda.Stream, c: *const cfg.Config, st: *fw.State, slot: usize, id: u64, at: usize, conv: usize) !void {
        if (s.map.contains(id)) return error.BadKeep;
        var pages: []u32 = &.{};
        errdefer if (pages.len > 0) s.gpa.free(pages);
        if (st.kv_share) {
            const n_pages = (at + fw.page_tokens - 1) / fw.page_tokens;
            pages = try s.gpa.alloc(u32, n_pages);
            try st.slotPages(slot, at, pages);
        }
        var buf = try cuda.DeviceBuffer.alloc(d, bytesAt(c, st, at, conv));
        errdefer buf.free();
        try copy(d, stream, c, st, slot, at, buf.ptr, buf.len, true);
        try stream.synchronize();
        s.clock += 1;
        try s.map.put(s.gpa, id, .{
            .slot = slot,
            .at = at,
            .buf = buf,
            .pages = pages,
            .use_seq = s.clock,
            .detached = st.kv_share,
        });
        if (st.kv_share) st.retainPages(pages);
    }

    /// State `id` back into `slot`: copies sliding rings and conv states, sets `st.pos[slot] = at`, and for
    /// detached CoW snapshots maps its refcounted global KV pages into `slot` (regardless of origin slot).
    pub fn restore(s: *Store, d: *const cuda.Driver, stream: cuda.Stream, c: *const cfg.Config, st: *fw.State, slot: usize, id: u64) !void {
        const x = s.map.getPtr(id) orelse return error.SnapshotStale;
        const buf = x.buf orelse return error.SnapshotStale;
        if (!x.detached and x.slot != slot) return error.SnapshotElsewhere;
        try copy(d, stream, c, st, slot, x.at, buf.ptr, buf.len, false);
        if (x.detached) st.mapSlotPages(slot, x.pages);
        st.pos[slot] = x.at;
        s.clock += 1;
        x.use_seq = s.clock;
    }

    /// A pass on `slot` from `from` rewrites its rows past it: slot-bound states that need them expire (detached
    /// CoW snapshots own their own refcounted global pages and are never invalidated by slot reuse).
    pub fn overwrite(s: *Store, slot: usize, from: usize) void {
        var it = s.map.valueIterator();
        while (it.next()) |x| if (!x.detached and x.slot == slot and x.at > from) {
            if (x.buf) |*b| {
                b.free();
                x.buf = null;
            }
            if (x.saved) |saved| {
                x.saved = null;
                if (s.on_expire) |cb| cb.call(cb.ctx, saved);
            }
        };
    }

    fn pagePinnedByActiveSlot(st: *const fw.State, logical_p: usize, phys: u32) bool {
        if (logical_p >= st.max_pages) return false;
        const target: i32 = @intCast(phys);
        for (0..st.slots) |sl| {
            if (!st.slot_active[sl]) continue;
            if (st.page_table_host[sl * st.max_pages + logical_p] == target) return true;
        }
        return false;
    }

    fn hasNonActivePage(st: *const fw.State, pages: []const u32) bool {
        for (pages, 0..) |phys, p| {
            if (!pagePinnedByActiveSlot(st, p, phys)) return true;
        }
        return false;
    }

    /// Deterministically evict one LRU detached snapshot to reclaim global pool pages across all TP ranks.
    /// Pass 1 picks strictly by global LRU `(use_seq, id)` among live detached snapshots that hold at least
    /// one page not currently mapped by an active slot (so ancient idle shared snapshot groups are broken and
    /// reclaimed before newer sessions, instead of preferring `page_refs == 1`). Pass 2 falls back to strict
    /// global LRU among all live detached snapshots if every snapshot is fully pinned by active slots (allowing
    /// in-place CoW refcount release when the pool is full).
    pub fn evictLru(s: *Store, st: *fw.State, stream: cuda.Stream) bool {
        var best_id: ?u64 = null;
        var best_seq: u64 = std.math.maxInt(u64);
        var pass: usize = 0;
        while (pass < 2 and best_id == null) : (pass += 1) {
            var it = s.map.iterator();
            while (it.next()) |entry| {
                const x = entry.value_ptr;
                if (!x.detached or x.buf == null or x.pages.len == 0) continue;
                if (pass == 0 and !hasNonActivePage(st, x.pages)) continue;
                const id = entry.key_ptr.*;
                if (best_id == null or x.use_seq < best_seq or (x.use_seq == best_seq and id < best_id.?)) {
                    best_id = id;
                    best_seq = x.use_seq;
                }
            }
        }
        const victim_id = best_id orelse return false;
        const x = s.map.getPtr(victim_id).?;
        stream.synchronize() catch {};
        if (x.buf) |*b| {
            b.free();
            x.buf = null;
        }
        if (x.pages.len > 0) {
            st.releasePages(x.pages);
            s.gpa.free(x.pages);
            x.pages = &.{};
        }
        if (x.saved) |saved| {
            x.saved = null;
            if (s.on_expire) |cb| cb.call(cb.ctx, saved);
        }
        return true;
    }

    /// Drop snapshot `id` and release any retained detached global pages back to `st`.
    pub fn dropWithState(s: *Store, id: u64, st: ?*fw.State) void {
        const kv = s.map.fetchRemove(id) orelse return;
        if (kv.value.buf) |b| {
            var bb = b;
            bb.free();
        }
        if (kv.value.pages.len > 0) {
            if (st) |state| state.releasePages(kv.value.pages);
            s.gpa.free(kv.value.pages);
        }
    }

    pub fn drop(s: *Store, id: u64) void {
        s.dropWithState(id, null);
    }

    /// Whether `id` is kept and still valid.
    pub fn holds(s: *const Store, id: u64) bool {
        const x = s.map.get(id) orelse return false;
        return x.buf != null;
    }

    /// The slot, position, and detached status of a valid state `id`.
    pub fn where(s: *const Store, id: u64) ?struct { slot: usize, at: usize, detached: bool } {
        const x = s.map.get(id) orelse return null;
        if (x.buf == null) return null;
        return .{ .slot = x.slot, .at = x.at, .detached = x.detached };
    }

    /// Valid slot-bound (non-detached) states on `slot` (a fresh pass there ends them all).
    pub fn on(s: *const Store, slot: usize) usize {
        var n: usize = 0;
        var it = s.map.valueIterator();
        while (it.next()) |x| n += @intFromBool(!x.detached and x.slot == slot and x.buf != null);
        return n;
    }

    /// Total valid (non-expired) states kept in this store.
    pub fn liveCount(s: *const Store) usize {
        var n: usize = 0;
        var it = s.map.valueIterator();
        while (it.next()) |x| n += @intFromBool(x.buf != null);
        return n;
    }
};

/// Pack (out=true) or unpack (out=false) one sliding KV plane's live window `[at - rows, at) mod ring`
/// across all `kv` heads using 1 (non-wrapping) or 2 (wrap-around) exact D2D spans per head.
fn copyPlane(
    d: *const cuda.Driver,
    stream: cuda.Stream,
    base: u64,
    slot: usize,
    kv: usize,
    ring: usize,
    row_bytes: usize,
    spans: RingSpans,
    buf: u64,
    off: *u64,
    out: bool,
) !void {
    const head_stride = ring * row_bytes;
    const slot_base = base + slot * kv * head_stride;
    const b0 = spans.len0 * row_bytes;
    const b1 = spans.len1 * row_bytes;
    for (0..kv) |h| {
        const head_base = slot_base + h * head_stride;
        if (b0 > 0) {
            const ring_ptr = head_base + spans.start0 * row_bytes;
            try move(d, stream, if (out) buf + off.* else ring_ptr, if (out) ring_ptr else buf + off.*, b0);
            off.* += b0;
        }
        if (b1 > 0) {
            const ring_ptr = head_base;
            try move(d, stream, if (out) buf + off.* else ring_ptr, if (out) ring_ptr else buf + off.*, b1);
            off.* += b1;
        }
    }
}

/// The slot's compact live sliding window (`min(at, window)`) and conv states to (`out=true`) or from (`out=false`) `buf`.
fn copy(d: *const cuda.Driver, stream: cuda.Stream, c: *const cfg.Config, st: *const fw.State, slot: usize, at: usize, buf: u64, buf_len: usize, out: bool) !void {
    const rows = compactRows(c, st, at);
    const spans = slidingSpans(st.ring[0], at, rows);
    const cb = codeRowBytes(c, st);
    const sb = scaleRowBytes(st);
    var off: u64 = 0;
    if (rows > 0) {
        for (0..c.layers) |i| {
            if (c.layer[i] != .sliding) continue;
            for ([_]u64{ st.kc[i], st.vc[i] }) |base| {
                try copyPlane(d, stream, base, slot, st.kv, st.ring[0], cb, spans, buf, &off, out);
            }
            if (sb > 0) {
                for ([_]u64{ st.ks[i], st.vs[i] }) |base| {
                    try copyPlane(d, stream, base, slot, st.kv, st.ring[0], sb, spans, buf, &off, out);
                }
            }
        }
    }
    for (st.conv) |cv| for (cv, 0..) |base, j| {
        const n = 3 * (if (j < 2) st.kv * c.head_dim else @as(usize, c.hidden)) * 4;
        const src = base + slot * n;
        try move(d, stream, if (out) buf + off else src, if (out) src else buf + off, n);
        off += n;
    };
    if (off != buf_len) return error.BadKeep;
}

fn move(d: *const cuda.Driver, stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
}

test "kept: compact 1024-row sliding snapshots achieve >=4x VRAM reduction over 4096/8192/9216 rings" {
    var c: cfg.Config = .{};
    for (0..c.layers) |i| c.layer[i] = if (i % 6 == 5) .global else .sliding;
    try std.testing.expectEqual(@as(u32, 1024), c.window);

    // BF16 at ring=3072: 40 layers x K&V x 4 heads x 1024 rows x 256 B = 80 MiB (vs 240 MiB full ring = 3x).
    const st_bf16: fw.State = .{ .gpa = std.testing.allocator, .ring = .{ 3072, 1048576 }, .kv = 4 };
    try std.testing.expectEqual(@as(u64, 80 << 20) + 7, bytes(&c, &st_bf16, 7));

    // KV4 at ring=4096, 5120, 8192, 9216: exact 4x, 5x, 8x, 9x sliding KV reduction (23.59 MiB vs 94.37..212.34 MiB).
    const expected_1024_kv4: u64 = 40 * 2 * 4 * 1024 * (@import("kernels.zig").code4_bytes + @import("kernels.zig").scale4_bytes);
    for ([_]struct { ring: usize, ratio: u64 }{
        .{ .ring = 4096, .ratio = 4 },
        .{ .ring = 5120, .ratio = 5 },
        .{ .ring = 8192, .ratio = 8 },
        .{ .ring = 9216, .ratio = 9 },
    }) |tc| {
        const st: fw.State = .{ .gpa = std.testing.allocator, .ring = .{ tc.ring, 524288 }, .kv = 4, .kv4 = true };
        const full_ring_bytes = bytesForRows(&c, &st, tc.ring, 0);
        const compact_bytes = bytes(&c, &st, 0);
        try std.testing.expectEqual(expected_1024_kv4, compact_bytes);
        try std.testing.expectEqual(tc.ratio, full_ring_bytes / compact_bytes);
        try std.testing.expect(full_ring_bytes >= 4 * compact_bytes);
        // Sub-window prefix at=512 allocates only 512 rows (half of 1024-row max).
        try std.testing.expectEqual(expected_1024_kv4 / 2, bytesAt(&c, &st, 512, 0));
    }
}

test "kept: compact sliding snapshot save/restore is 0-ULP bit-exact across wrap-around at 512..40000" {
    const gpa = std.testing.allocator;
    // Host-backed fake CUDA memory so save/restore execute real byte copies across multi-head KV rings and convs.
    const HostMem = struct {
        var alloc_gpa: std.mem.Allocator = undefined;
        var regions: std.AutoHashMapUnmanaged(u64, []u8) = .empty;

        fn init(a: std.mem.Allocator) void {
            alloc_gpa = a;
            regions = .empty;
        }
        fn deinit() void {
            var it = regions.valueIterator();
            while (it.next()) |s| alloc_gpa.free(s.*);
            regions.deinit(alloc_gpa);
        }
        fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
            const slice = alloc_gpa.alloc(u8, @max(len, 1)) catch return 2;
            @memset(slice, 0);
            const addr: u64 = @intFromPtr(slice.ptr);
            regions.put(alloc_gpa, addr, slice) catch {
                alloc_gpa.free(slice);
                return 2;
            };
            p.* = addr;
            return 0;
        }
        fn free(p: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            if (regions.fetchRemove(p)) |kv| alloc_gpa.free(kv.value);
            return 0;
        }
        fn dtod(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            if (len == 0) return 0;
            const d_ptr: [*]u8 = @ptrFromInt(dst);
            const s_ptr: [*]const u8 = @ptrFromInt(src);
            @memcpy(d_ptr[0..len], s_ptr[0..len]);
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn driver() cuda.Driver {
            var d: cuda.Driver = undefined;
            d.api.cuMemAlloc_v2 = alloc;
            d.api.cuMemFree_v2 = free;
            d.api.cuMemcpyDtoDAsync_v2 = dtod;
            d.api.cuStreamSynchronize = sync;
            return d;
        }
    };

    HostMem.init(gpa);
    defer HostMem.deinit();
    var d = HostMem.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Small 3-layer geometry (2 sliding + 1 global), window=1024, hidden=128, kv=2, 2 slots.
    var c: cfg.Config = .{ .layers = 3, .hidden = 128, .head_dim = 128, .window = 1024 };
    c.layer[0] = .sliding;
    c.layer[1] = .global;
    c.layer[2] = .sliding;
    const conv_bytes: usize = 3 * 2 * 3 * (2 * 128 + 128) * 4;

    const ats = [_]usize{ 512, 1024, 4096, 5500, 8192, 9216, 9500, 40000 };
    const configs = [_]struct { ring: usize, kv4: bool, kv8: bool }{
        .{ .ring = 3072, .kv4 = true, .kv8 = false }, // at=40000 wraps [2112..3072) + [0..64)
        .{ .ring = 5120, .kv4 = true, .kv8 = false }, // pass_rows=4096: at=5500 wraps [4476..5120) + [0..380)
        .{ .ring = 9216, .kv4 = true, .kv8 = false }, // pass_rows=8192: at=9500 wraps [8476..9216) + [0..284)
        .{ .ring = 4096, .kv4 = false, .kv8 = true }, // kv8
        .{ .ring = 4096, .kv4 = false, .kv8 = false }, // bf16
    };

    for (configs) |cfg_case| {
        const ring = cfg_case.ring;
        var st: fw.State = .{
            .gpa = gpa,
            .ring = .{ ring, 65536 },
            .kv = 2,
            .kv4 = cfg_case.kv4,
            .kv8 = cfg_case.kv8,
            .slots = 2,
        };
        st.kc = try gpa.alloc(u64, c.layers);
        st.vc = try gpa.alloc(u64, c.layers);
        st.ks = try gpa.alloc(u64, c.layers);
        st.vs = try gpa.alloc(u64, c.layers);
        st.conv = try gpa.alloc([4]u64, c.layers);
        st.pos = try gpa.alloc(usize, 2);
        st.layer_global = try gpa.alloc(bool, c.layers);
        defer {
            for (0..c.layers) |i| {
                if (st.kc[i] != 0) _ = HostMem.free(st.kc[i]);
                if (st.vc[i] != 0) _ = HostMem.free(st.vc[i]);
                if (st.ks[i] != 0) _ = HostMem.free(st.ks[i]);
                if (st.vs[i] != 0) _ = HostMem.free(st.vs[i]);
                for (0..4) |j| _ = HostMem.free(st.conv[i][j]);
            }
            gpa.free(st.kc);
            gpa.free(st.vc);
            gpa.free(st.ks);
            gpa.free(st.vs);
            gpa.free(st.conv);
            gpa.free(st.pos);
            gpa.free(st.layer_global);
        }
        @memset(st.kc, 0);
        @memset(st.vc, 0);
        @memset(st.ks, 0);
        @memset(st.vs, 0);
        @memset(st.pos, 0);

        const cb = codeRowBytes(&c, &st);
        const sb = scaleRowBytes(&st);
        for (0..c.layers) |i| {
            st.layer_global[i] = c.layer[i] == .global;
            if (c.layer[i] == .sliding) {
                try d.check(HostMem.alloc(&st.kc[i], 2 * st.kv * ring * cb), "alloc");
                try d.check(HostMem.alloc(&st.vc[i], 2 * st.kv * ring * cb), "alloc");
                if (sb > 0) {
                    try d.check(HostMem.alloc(&st.ks[i], 2 * st.kv * ring * sb), "alloc");
                    try d.check(HostMem.alloc(&st.vs[i], 2 * st.kv * ring * sb), "alloc");
                }
            }
            for (0..4) |j| {
                const n = 3 * (if (j < 2) st.kv * c.head_dim else @as(usize, c.hidden)) * 4;
                try d.check(HostMem.alloc(&st.conv[i][j], 2 * n), "alloc");
            }
        }

        var store: Store = .{ .gpa = gpa };
        defer store.deinit();

        const ByteGen = struct {
            fn val(layer: usize, plane: usize, head: usize, pos: usize, b: usize) u8 {
                var x: u64 = (layer +% 1) *% 0x9e3779b97f4a7c15;
                x ^= (plane +% 3) *% 0xbf58476d1ce4e5b9;
                x ^= (head +% 5) *% 0x94d049bb133111eb;
                x ^= (pos +% 7) *% 0x2545f4914f6cdd1d;
                x ^= @as(u64, b) *% 0x100000001b3;
                return @truncate((x >> 24) ^ x);
            }
        };

        for (ats, 1..) |at, id| {
            // Fill slot 0 with deterministic position-tagged bytes for every live position [at - min(at, ring), at)
            // and unique conv bytes; fill slot 1 (restore target) with poison 0xA5.
            const live_fill = @min(at, ring);
            const start_fill = at - live_fill;
            for (0..c.layers) |i| {
                if (c.layer[i] == .sliding) {
                    const planes = [_]struct { base: u64, rb: usize }{
                        .{ .base = st.kc[i], .rb = cb },
                        .{ .base = st.vc[i], .rb = cb },
                        .{ .base = st.ks[i], .rb = sb },
                        .{ .base = st.vs[i], .rb = sb },
                    };
                    for (planes, 0..) |pl, pi| {
                        if (pl.rb == 0) continue;
                        const slot_bytes = st.kv * ring * pl.rb;
                        const s0_ptr: [*]u8 = @ptrFromInt(pl.base);
                        const s1_ptr: [*]u8 = @ptrFromInt(pl.base + slot_bytes);
                        @memset(s0_ptr[0..slot_bytes], 0x5A);
                        @memset(s1_ptr[0..slot_bytes], 0xA5);
                        for (0..st.kv) |h| {
                            for (start_fill..at) |pos| {
                                const r = pos % ring;
                                const off = (h * ring + r) * pl.rb;
                                for (0..pl.rb) |b| s0_ptr[off + b] = ByteGen.val(i, pi, h, pos, b);
                            }
                        }
                    }
                }
                for (0..4) |j| {
                    const n = 3 * (if (j < 2) st.kv * c.head_dim else @as(usize, c.hidden)) * 4;
                    const s0_ptr: [*]u8 = @ptrFromInt(st.conv[i][j]);
                    const s1_ptr: [*]u8 = @ptrFromInt(st.conv[i][j] + n);
                    for (0..n) |b| s0_ptr[b] = ByteGen.val(i, 10 + j, 0, at, b);
                    @memset(s1_ptr[0..n], 0xA5);
                }
            }
            st.pos[0] = at;
            try store.save(&d, stream, &c, &st, 0, id, at, conv_bytes);
            // Verify allocated buffer size equals compact bytesAt (<= bytes, >= 4x smaller on 4096..9216 rings).
            const snap = store.map.getPtr(id).?;
            try std.testing.expectEqual(bytesAt(&c, &st, at, conv_bytes), snap.buf.?.len);
            // Mark detached for cross-slot restore onto poisoned slot 1.
            snap.detached = true;
            // Overwrite slot 0 with poison too to prove restore reads exclusively from compact snapshot.
            for (0..c.layers) |i| if (c.layer[i] == .sliding) {
                const s0_k: [*]u8 = @ptrFromInt(st.kc[i]);
                @memset(s0_k[0 .. st.kv * ring * cb], 0xEE);
            };
            try store.restore(&d, stream, &c, &st, 1, id);
            try std.testing.expectEqual(at, st.pos[1]);

            // Verify 0-ULP bit-exact restore for EVERY live window position [at - min(at, 1024), at) at its exact pos % ring.
            const live_win = compactRows(&c, &st, at);
            const win_lo = at - live_win;
            for (0..c.layers) |i| {
                if (c.layer[i] == .sliding) {
                    const planes = [_]struct { base: u64, rb: usize }{
                        .{ .base = st.kc[i], .rb = cb },
                        .{ .base = st.vc[i], .rb = cb },
                        .{ .base = st.ks[i], .rb = sb },
                        .{ .base = st.vs[i], .rb = sb },
                    };
                    for (planes, 0..) |pl, pi| {
                        if (pl.rb == 0) continue;
                        const slot_bytes = st.kv * ring * pl.rb;
                        const s1_ptr: [*]const u8 = @ptrFromInt(pl.base + slot_bytes);
                        for (0..st.kv) |h| {
                            for (win_lo..at) |pos| {
                                const r = pos % ring;
                                const off = (h * ring + r) * pl.rb;
                                for (0..pl.rb) |b| {
                                    try std.testing.expectEqual(ByteGen.val(i, pi, h, pos, b), s1_ptr[off + b]);
                                }
                            }
                        }
                    }
                }
                for (0..4) |j| {
                    const n = 3 * (if (j < 2) st.kv * c.head_dim else @as(usize, c.hidden)) * 4;
                    const s1_ptr: [*]const u8 = @ptrFromInt(st.conv[i][j] + n);
                    for (0..n) |b| try std.testing.expectEqual(ByteGen.val(i, 10 + j, 0, at, b), s1_ptr[b]);
                }
            }
            store.drop(id);
        }
    }
}

test "kept: overwrite notifies on_expire for invalidated snapshots past from and preserves earlier ones" {
    var store: Store = .{ .gpa = std.testing.allocator };
    defer store.deinit();
    var expired_count: usize = 0;
    var expired_ptrs: [2]?*anyopaque = .{ null, null };
    const Ctx = struct {
        count: *usize,
        ptrs: *[2]?*anyopaque,
        fn call(ctx: *anyopaque, saved: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ptrs[self.count.*] = saved;
            self.count.* += 1;
        }
    };
    var ctx: Ctx = .{ .count = &expired_count, .ptrs = &expired_ptrs };
    store.on_expire = .{ .ctx = &ctx, .call = Ctx.call };
    var tag_keep: u8 = 1;
    var tag_stale: u8 = 2;
    try store.map.put(store.gpa, 10, .{ .slot = 0, .at = 2048, .buf = null, .saved = &tag_keep });
    try store.map.put(store.gpa, 11, .{ .slot = 0, .at = 4096, .buf = null, .saved = &tag_stale });
    store.overwrite(0, 2048);
    try std.testing.expectEqual(@as(usize, 1), expired_count);
    try std.testing.expectEqual(@as(?*anyopaque, &tag_stale), expired_ptrs[0]);
    store.overwrite(0, 0);
    try std.testing.expectEqual(@as(usize, 2), expired_count);
    try std.testing.expectEqual(@as(?*anyopaque, &tag_keep), expired_ptrs[1]);
}

test "kept: unbindExpire and deinit clear on_expire so no dangling callback fires" {
    var store: Store = .{ .gpa = std.testing.allocator };
    var fired: usize = 0;
    const Ctx = struct {
        fired: *usize,
        fn call(ctx: *anyopaque, _: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.fired.* += 1;
        }
    };
    var ctx: Ctx = .{ .fired = &fired };
    store.on_expire = .{ .ctx = &ctx, .call = Ctx.call };
    var tag: u8 = 7;
    try store.map.put(store.gpa, 42, .{ .slot = 0, .at = 2048, .buf = null, .saved = &tag });
    store.unbindExpire();
    try std.testing.expect(store.on_expire == null);
    store.overwrite(0, 0);
    try std.testing.expectEqual(@as(usize, 0), fired);
    store.on_expire = .{ .ctx = &ctx, .call = Ctx.call };
    store.deinit();
    try std.testing.expect(store.on_expire == null);
}
