//! Kept prompt states: a slot's sliding rings and conv states copied out; global rows are either refcounted
//! detached pool pages (TF_INKLING2_KV_SHARE=1 with paged int4 KV pool) or slot-bound (legacy mode).
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("shape.zig");
const fw = @import("forward.zig");
const kernels = @import("kernels.zig");

/// Alignment for boundary zero-fill on sliding ring unpack (matches attention.cu sliding_chunk = 256, multiple of tile_keys = 64).
pub const chunk_pad_align: usize = kernels.sliding_chunk;

/// Compact sliding-window rows retained per sliding layer snapshot: at most the sliding window (1024).
pub fn snapRows(c: *const cfg.Config, st: *const fw.State) usize {
    return @min(st.ring[0], @as(usize, c.window));
}

/// Geometry of a compact sliding-window snapshot pack or unpack at position `at` in a ring of length `ring`.
/// On pack: copies `[lo_keep, at)` (`keep_rows = min(at, snap_rows)`).
/// On unpack: restores `[lo_keep, at)` at exact `pos % ring` slots and zero-fills chunk-aligned padding
/// `[lo_keep - pad_left, lo_keep)` and `[at, at + pad_right)`, clamped so `pad_left + keep_rows + pad_right <= ring`
/// (guarantees injective `u -> (r_start0 + u) % ring` with zero collision against live rows).
pub const SpanPlan = struct {
    snap_rows: usize,
    keep_rows: usize,
    lo_keep: usize,
    pad_left: usize,
    pad_right: usize,
    r_start0: usize,

    pub fn totalRows(p: SpanPlan, pack: bool) usize {
        return if (pack) p.keep_rows else (p.pad_left + p.keep_rows + p.pad_right);
    }
};

pub fn planSpan(ring: usize, window: usize, at: usize, pack: bool) SpanPlan {
    const snap_rows = @min(ring, window);
    const keep_rows = @min(at, snap_rows);
    const lo_keep = at - keep_rows;
    if (pack) {
        return .{
            .snap_rows = snap_rows,
            .keep_rows = keep_rows,
            .lo_keep = lo_keep,
            .pad_left = 0,
            .pad_right = 0,
            .r_start0 = if (ring > 0) lo_keep % ring else 0,
        };
    }
    const free_slots = ring - keep_rows;
    const pad_left = @min(lo_keep & (chunk_pad_align - 1), free_slots);
    const raw_right = chunk_pad_align - (at & (chunk_pad_align - 1));
    const pad_right = @min(raw_right, free_slots - pad_left);
    const start_pos = lo_keep - pad_left;
    return .{
        .snap_rows = snap_rows,
        .keep_rows = keep_rows,
        .lo_keep = lo_keep,
        .pad_left = pad_left,
        .pad_right = pad_right,
        .r_start0 = if (ring > 0) start_pos % ring else 0,
    };
}

/// Callback into prompt_cache.Store.expired(saved); runs on engine thread (flag-only, no alloc/drop/peer cmd).
pub const Expire = struct {
    ctx: *anyopaque,
    call: *const fn (*anyopaque, *anyopaque) void,
};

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

/// Bytes a state takes on this rank: every sliding layer's compact window-sized K and V snapshot, then its conv states.
pub fn bytes(c: *const cfg.Config, st: *const fw.State, conv: usize) u64 {
    var total: u64 = conv;
    const rb = ringBytes(c, st);
    const sb = scaleBytes(c, st);
    for (0..c.layers) |i| {
        if (c.layer[i] == .sliding) total += 2 * (rb + sb);
    }
    return total;
}

fn ringBytes(c: *const cfg.Config, st: *const fw.State) usize {
    const rows = snapRows(c, st);
    if (st.kv4) return st.kv * rows * c.head_dim / 2;
    return st.kv * rows * c.head_dim * @as(usize, if (st.kv8) 1 else 2);
}

fn scaleBytes(c: *const cfg.Config, st: *const fw.State) usize {
    const rows = snapRows(c, st);
    if (st.kv4) return st.kv * rows * kernels.scale4_bytes;
    return if (st.kv8) st.kv * rows * 4 else 0;
}

fn codeRowBytes(c: *const cfg.Config, st: *const fw.State) usize {
    if (st.kv4) return c.head_dim / 2;
    return c.head_dim * @as(usize, if (st.kv8) 1 else 2);
}

fn scaleRowBytes(st: *const fw.State) usize {
    if (st.kv4) return kernels.scale4_bytes;
    return if (st.kv8) 4 else 0;
}

fn kvKind(st: *const fw.State) u32 {
    if (st.kv4) return 2;
    return if (st.kv8) 1 else 0;
}

/// States by id (the same ids on every rank); detached snapshots own refcounted global pool pages.
pub const Store = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(u64, Snap) = .empty,
    clock: u64 = 0,
    on_expire: ?Expire = null,
    sliding_snap: ?cuda.Function = null,
    layer_table: ?cuda.DeviceBuffer = null,
    layer_table_key: u64 = 0,
    layer_table_n: usize = 0,

    pub fn deinit(s: *Store) void {
        s.on_expire = null;
        if (s.layer_table) |*lt| {
            lt.free();
            s.layer_table = null;
        }
        s.layer_table_key = 0;
        s.layer_table_n = 0;
        var it = s.map.valueIterator();
        while (it.next()) |x| {
            if (x.buf) |*b| b.free();
            if (x.pages.len > 0) s.gpa.free(x.pages);
        }
        s.map.deinit(s.gpa);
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
        var buf = try cuda.DeviceBuffer.alloc(d, bytes(c, st, conv));
        errdefer buf.free();
        try s.copy(d, stream, c, st, slot, at, buf.ptr, true);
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
        try s.copy(d, stream, c, st, slot, x.at, buf.ptr, false);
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
    /// Upload (once per live State) the compact device table of sliding-layer base pointers for `tf_ink2_sliding_snap`.
    fn ensureLayerTable(s: *Store, d: *const cuda.Driver, c: *const cfg.Config, st: *const fw.State) !struct { ptr: u64, n: usize } {
        var ptrs: [cfg.max_layers]kernels.SlidingLayerPtrs = undefined;
        var n: usize = 0;
        var key: u64 = 0;
        for (0..c.layers) |i| {
            if (c.layer[i] != .sliding) continue;
            if (n == 0) key = st.kc[i] ^ (st.vc[i] >> 1);
            ptrs[n] = .{ .kc = st.kc[i], .vc = st.vc[i], .ks = st.ks[i], .vs = st.vs[i] };
            n += 1;
        }
        if (n == 0) return .{ .ptr = 0, .n = 0 };
        if (s.layer_table != null and s.layer_table_key == key and s.layer_table_n == n) {
            return .{ .ptr = s.layer_table.?.ptr, .n = n };
        }
        if (s.layer_table) |*old| old.free();
        s.layer_table = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(ptrs[0..n]));
        s.layer_table_key = key;
        s.layer_table_n = n;
        return .{ .ptr = s.layer_table.?.ptr, .n = n };
    }

    /// The slot's compact sliding-window KV rows and conv states to (`out = true`) or from (`out = false`) `buf`.
    fn copy(s: *Store, d: *const cuda.Driver, stream: cuda.Stream, c: *const cfg.Config, st: *const fw.State, slot: usize, at: usize, buf: u64, out: bool) !void {
        const plan = planSpan(st.ring[0], c.window, at, out);
        if (s.sliding_snap) |snap_fn| {
            const tbl = try s.ensureLayerTable(d, c, st);
            try kernels.slidingSnap(
                snap_fn,
                stream,
                tbl.ptr,
                buf,
                tbl.n,
                st.kv,
                st.ring[0],
                plan.snap_rows,
                slot,
                kvKind(st),
                plan.keep_rows,
                plan.pad_left,
                plan.pad_right,
                plan.r_start0,
                out,
            );
        } else {
            try copySlidingHostFallback(d, stream, c, st, slot, buf, plan, out);
        }
        var off: u64 = bytes(c, st, 0);
        for (st.conv) |cv| for (cv, 0..) |base, j| {
            const n = 3 * (if (j < 2) st.kv * c.head_dim else @as(usize, c.hidden)) * 4;
            const src = base + slot * n;
            try move(d, stream, if (out) buf + off else src, if (out) src else buf + off, n);
            off += n;
        };
    }
};

/// Host-only test fallback (when no CUDA module is loaded, e.g. FakeDriver): compact per-head 1-2 span D2D copies
/// plus chunk-aligned zero-fill on unpack, matching `tf_ink2_sliding_snap` byte for byte.
fn copySlidingHostFallback(
    d: *const cuda.Driver,
    stream: cuda.Stream,
    c: *const cfg.Config,
    st: *const fw.State,
    slot: usize,
    buf: u64,
    plan: SpanPlan,
    out: bool,
) !void {
    const ring = st.ring[0];
    const crb = codeRowBytes(c, st);
    const srb = scaleRowBytes(st);
    const lcb: u64 = st.kv * plan.snap_rows * crb;
    const lsb: u64 = st.kv * plan.snap_rows * srb;
    const layer_stride: u64 = 2 * (lcb + lsb);
    const code_zero: u8 = if (st.kv4) 0x88 else 0x00;

    var sl_off: u64 = 0;
    for (0..c.layers) |i| {
        if (c.layer[i] != .sliding) continue;
        for ([_]struct { base: u64, snap: u64, rb: usize, zero: u8, active: bool }{
            .{ .base = st.kc[i], .snap = buf + sl_off, .rb = crb, .zero = code_zero, .active = true },
            .{ .base = st.vc[i], .snap = buf + sl_off + lcb, .rb = crb, .zero = code_zero, .active = true },
            .{ .base = st.ks[i], .snap = buf + sl_off + 2 * lcb, .rb = srb, .zero = 0, .active = srb > 0 },
            .{ .base = st.vs[i], .snap = buf + sl_off + 2 * lcb + lsb, .rb = srb, .zero = 0, .active = srb > 0 },
        }) |plane| {
            if (!plane.active) continue;
            for (0..st.kv) |h| {
                const ring_head = plane.base + (slot * st.kv + h) * ring * plane.rb;
                const snap_head = plane.snap + h * plan.snap_rows * plane.rb;
                if (plan.keep_rows > 0) {
                    const r0 = plan.lo_keep % ring;
                    const first = @min(plan.keep_rows, ring - r0);
                    try move(
                        d,
                        stream,
                        if (out) snap_head else ring_head + r0 * plane.rb,
                        if (out) ring_head + r0 * plane.rb else snap_head,
                        first * plane.rb,
                    );
                    const second = plan.keep_rows - first;
                    if (second > 0) {
                        try move(
                            d,
                            stream,
                            if (out) snap_head + first * plane.rb else ring_head,
                            if (out) ring_head else snap_head + first * plane.rb,
                            second * plane.rb,
                        );
                    }
                }
                if (!out) {
                    if (plan.pad_left > 0) try zeroRingSpan(d, stream, ring_head, ring, (plan.lo_keep - plan.pad_left) % ring, plan.pad_left, plane.rb, plane.zero);
                    if (plan.pad_right > 0) try zeroRingSpan(d, stream, ring_head, ring, (plan.lo_keep + plan.keep_rows) % ring, plan.pad_right, plane.rb, plane.zero);
                }
            }
        }
        sl_off += layer_stride;
    }
}

fn zeroRingSpan(d: *const cuda.Driver, stream: cuda.Stream, ring_head: u64, ring: usize, r0: usize, count: usize, rb: usize, val: u8) !void {
    const first = @min(count, ring - r0);
    try fill8(d, stream, ring_head + r0 * rb, val, first * rb);
    const second = count - first;
    if (second > 0) try fill8(d, stream, ring_head, val, second * rb);
}

fn fill8(d: *const cuda.Driver, stream: cuda.Stream, dst: u64, val: u8, n: usize) !void {
    try d.check(d.api.cuMemsetD8Async(dst, val, n, stream.handle), "cuMemsetD8Async");
}

fn move(d: *const cuda.Driver, stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
}

test "kept: compact window-sized snapshot bytes across bf16, TP4 int4, and TP2 int4" {
    var c: cfg.Config = .{};
    for (0..c.layers) |i| c.layer[i] = if (i % 6 == 5) .global else .sliding;

    // BF16 kv=4, ring=3072: compact 1024-row snapshot = 40 * 2 * 4 * 1024 * 128 * 2 = 80 MiB (vs 240 MiB full ring).
    const st_bf16: fw.State = .{ .gpa = std.testing.allocator, .ring = .{ 3072, 1048576 }, .kv = 4 };
    try std.testing.expectEqual(@as(u64, 80 << 20) + 7, bytes(&c, &st_bf16, 7));

    // Ring 2 TP4 int4 (kv=2, conv=5,603,328 B): 11.25 MiB sliding + 5.34375 MiB conv = 16.59375 MiB regardless of pass_rows (ring=9216 or 17408).
    const conv_tp4: usize = 48 * 2 * 3 * (2 * 128 + 4608) * 4;
    try std.testing.expectEqual(@as(usize, 5_603_328), conv_tp4);
    for ([_]usize{ 3072, 9216, 17408 }) |ring| {
        const st_tp4: fw.State = .{ .gpa = std.testing.allocator, .ring = .{ ring, 1048576 }, .kv = 2, .kv4 = true };
        try std.testing.expectEqual(@as(u64, 11_796_480 + conv_tp4), bytes(&c, &st_tp4, conv_tp4));
    }

    // Pair 3 TP2 int4 (kv=4, conv=5,898,240 B): 22.50 MiB sliding + 5.625 MiB conv = 28.125 MiB regardless of pass_rows (ring=5120 or 9216).
    const conv_tp2: usize = 48 * 2 * 3 * (4 * 128 + 4608) * 4;
    try std.testing.expectEqual(@as(usize, 5_898_240), conv_tp2);
    for ([_]usize{ 3072, 5120, 9216 }) |ring| {
        const st_tp2: fw.State = .{ .gpa = std.testing.allocator, .ring = .{ ring, 1048576 }, .kv = 4, .kv4 = true };
        try std.testing.expectEqual(@as(u64, 23_592_960 + conv_tp2), bytes(&c, &st_tp2, conv_tp2));
    }
}

test "kept: planSpan covers wrap-around boundaries and guarantees collision-free chunk-aligned unpack padding" {
    const rings = [_]usize{ 1024, 3072, 5120, 9216, 17408 };
    const ats = [_]usize{ 1, 63, 64, 255, 256, 500, 512, 1023, 1024, 1025, 3072, 4096, 9216, 9280, 17408, 37000, 40000, 40500, 100000 };
    for (rings) |ring| {
        for (ats) |at| {
            const p = planSpan(ring, 1024, at, true);
            const u = planSpan(ring, 1024, at, false);
            try std.testing.expectEqual(@min(at, 1024), p.keep_rows);
            try std.testing.expectEqual(p.keep_rows, u.keep_rows);
            try std.testing.expectEqual(at - p.keep_rows, p.lo_keep);
            try std.testing.expectEqual(p.lo_keep, u.lo_keep);
            try std.testing.expectEqual(@as(usize, 0), p.pad_left);
            try std.testing.expectEqual(@as(usize, 0), p.pad_right);
            // Total unpack span never exceeds ring (proves injective u -> (r_start0 + u) % ring).
            try std.testing.expect(u.pad_left + u.keep_rows + u.pad_right <= ring);
            // Whenever ring has >= 512 spare rows (every production ring >= 1536), both boundaries are 256-chunk aligned!
            if (ring >= 1024 + 2 * chunk_pad_align) {
                try std.testing.expectEqual(@as(usize, 0), (u.lo_keep - u.pad_left) % chunk_pad_align);
                try std.testing.expectEqual(@as(usize, 0), (at + u.pad_right) % chunk_pad_align);
                try std.testing.expect(u.pad_right >= 1 and u.pad_right <= chunk_pad_align);
            }
        }
    }
}

test "kept: GPU path dispatches exactly 1 sliding_snap kernel launch per save/restore (cross-slot & wrap-around)" {
    const Fake = struct {
        var next_ptr: u64 = 1 << 20;
        var launches: usize = 0;
        var last_grid: [3]u32 = .{ 0, 0, 0 };
        var last_block: [3]u32 = .{ 0, 0, 0 };
        var last_args: [13]u64 = @splat(0);
        var dtod_calls: usize = 0;

        fn reset() void {
            next_ptr = 1 << 20;
            launches = 0;
            last_grid = .{ 0, 0, 0 };
            last_block = .{ 0, 0, 0 };
            last_args = @splat(0);
            dtod_calls = 0;
        }
        fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
            p.* = next_ptr;
            next_ptr += std.mem.alignForward(u64, @max(len, 4096), 4096);
            return 0;
        }
        fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn htod(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn dtod(_: cuda.abi.DevicePtr, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            dtod_calls += 1;
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn launch(
            _: cuda.abi.Function,
            gx: u32,
            gy: u32,
            gz: u32,
            bx: u32,
            by: u32,
            bz: u32,
            _: u32,
            _: cuda.abi.Stream,
            params: ?[*]?*anyopaque,
            _: ?[*]?*anyopaque,
        ) callconv(.c) cuda.abi.Result {
            launches += 1;
            last_grid = .{ gx, gy, gz };
            last_block = .{ bx, by, bz };
            if (params) |pp| {
                // args 0,1 are u64 pointers; args 2..12 are c_int (i32)
                for (0..2) |i| last_args[i] = @as(*const u64, @ptrCast(@alignCast(pp[i].?))).*;
                for (2..13) |i| last_args[i] = @intCast(@as(*const c_int, @ptrCast(@alignCast(pp[i].?))).*);
            }
            return 0;
        }
    };

    Fake.reset();
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemcpyHtoD_v2 = Fake.htod;
    d.api.cuMemcpyDtoDAsync_v2 = Fake.dtod;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuLaunchKernel = Fake.launch;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    var c: cfg.Config = .{};
    for (0..c.layers) |i| c.layer[i] = if (i % 6 == 5) .global else .sliding;

    const gpa = std.testing.allocator;
    var st: fw.State = .{ .gpa = gpa, .ring = .{ 9216, 1048576 }, .kv = 2, .kv4 = true, .slots = 4 };
    st.kc = try gpa.alloc(u64, c.layers);
    st.vc = try gpa.alloc(u64, c.layers);
    st.ks = try gpa.alloc(u64, c.layers);
    st.vs = try gpa.alloc(u64, c.layers);
    st.conv = try gpa.alloc([4]u64, c.layers);
    st.pos = try gpa.alloc(usize, 4);
    @memset(st.pos, 0);
    defer st.deinit();
    for (0..c.layers) |i| {
        st.kc[i] = (@as(u64, i) + 1) << 28;
        st.vc[i] = ((@as(u64, i) + 1) << 28) + (1 << 26);
        st.ks[i] = ((@as(u64, i) + 1) << 28) + (2 << 26);
        st.vs[i] = ((@as(u64, i) + 1) << 28) + (3 << 26);
        for (0..4) |j| st.conv[i][j] = ((@as(u64, i) + 1) << 28) + ((4 + @as(u64, j)) << 26);
    }

    var store: Store = .{
        .gpa = gpa,
        .sliding_snap = .{ .d = &d, .handle = @ptrFromInt(1) },
    };
    defer store.deinit();

    const conv_bytes: usize = 48 * 2 * 3 * (2 * 128 + 4608) * 4;
    // Save slot 0 at at = 40000 (ring = 9216): 1 single kernel launch (grid 16 x 40 x 4, block 128), plus 192 conv copies.
    try store.save(&d, stream, &c, &st, 0, 42, 40000, conv_bytes);
    try std.testing.expectEqual(@as(usize, 1), Fake.launches);
    try std.testing.expectEqual([3]u32{ 16, 40, 4 }, Fake.last_grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, Fake.last_block);
    try std.testing.expectEqual(@as(u64, 40), Fake.last_args[2]); // n_sliding
    try std.testing.expectEqual(@as(u64, 2), Fake.last_args[3]); // kv_heads
    try std.testing.expectEqual(@as(u64, 9216), Fake.last_args[4]); // ring
    try std.testing.expectEqual(@as(u64, 1024), Fake.last_args[5]); // snap_rows
    try std.testing.expectEqual(@as(u64, 0), Fake.last_args[6]); // slot 0
    try std.testing.expectEqual(@as(u64, 2), Fake.last_args[7]); // int4
    try std.testing.expectEqual(@as(u64, 1024), Fake.last_args[8]); // keep_rows
    try std.testing.expectEqual(@as(u64, 0), Fake.last_args[9]); // pad_left
    try std.testing.expectEqual(@as(u64, 0), Fake.last_args[10]); // pad_right
    try std.testing.expectEqual(@as(u64, (40000 - 1024) % 9216), Fake.last_args[11]); // r_start0 = 2112
    try std.testing.expectEqual(@as(u64, 1), Fake.last_args[12]); // pack = 1
    try std.testing.expectEqual(@as(usize, 48 * 4), Fake.dtod_calls); // ONLY conv copies; 0 sliding D2D copies!

    // Restore into slot 0 at at = 40000: 1 single kernel launch with pad_left=64, pad_right=192 -> total 1280 rows (20 blocks).
    Fake.dtod_calls = 0;
    try store.restore(&d, stream, &c, &st, 0, 42);
    try std.testing.expectEqual(@as(usize, 2), Fake.launches);
    try std.testing.expectEqual([3]u32{ 20, 40, 4 }, Fake.last_grid);
    try std.testing.expectEqual(@as(u64, 1024), Fake.last_args[8]); // keep_rows
    try std.testing.expectEqual(@as(u64, 64), Fake.last_args[9]); // pad_left
    try std.testing.expectEqual(@as(u64, 192), Fake.last_args[10]); // pad_right
    try std.testing.expectEqual(@as(u64, (38976 - 64) % 9216), Fake.last_args[11]); // r_start0 = 2048
    try std.testing.expectEqual(@as(u64, 0), Fake.last_args[12]); // pack = 0
    try std.testing.expectEqual(@as(usize, 48 * 4), Fake.dtod_calls);
    try std.testing.expectEqual(@as(usize, 40000), st.pos[0]);
}

test "kept: overwrite fires on_expire once per invalidated snapshot without touching earlier marks or other slots" {
    const Rec = struct {
        seen: [8]*anyopaque = undefined,
        len: usize = 0,
        fn cb(ctx: *anyopaque, saved: *anyopaque) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.seen[r.len] = saved;
            r.len += 1;
        }
    };
    var rec: Rec = .{};
    var store: Store = .{ .gpa = std.testing.allocator, .on_expire = .{ .ctx = &rec, .call = Rec.cb } };
    defer store.deinit();

    var s1: u8 = 1;
    var s2: u8 = 2;
    var s3: u8 = 3;
    var s4: u8 = 4;
    try store.map.put(store.gpa, 101, .{ .slot = 0, .at = 64, .buf = null });
    try store.map.put(store.gpa, 102, .{ .slot = 0, .at = 128, .buf = null });
    try store.map.put(store.gpa, 103, .{ .slot = 0, .at = 256, .buf = null });
    try store.map.put(store.gpa, 201, .{ .slot = 1, .at = 256, .buf = null });
    store.bindSaved(101, &s1);
    store.bindSaved(102, &s2);
    store.bindSaved(103, &s3);
    store.bindSaved(201, &s4);
    try std.testing.expectEqual(@as(?usize, 0), store.slotOf(102));
    try std.testing.expectEqual(@as(?usize, 1), store.slotOf(201));

    // Overwrite slot 0 from position 64: expires 102 (at=128) and 103 (at=256), preserves 101 (at=64) and slot 1's 201.
    store.overwrite(0, 64);
    try std.testing.expectEqual(@as(usize, 2), rec.len);
    const has_s2 = rec.seen[0] == @as(*anyopaque, &s2) or rec.seen[1] == @as(*anyopaque, &s2);
    const has_s3 = rec.seen[0] == @as(*anyopaque, &s3) or rec.seen[1] == @as(*anyopaque, &s3);
    try std.testing.expect(has_s2 and has_s3);

    // Second overwrite from 0 expires 101 once and NEVER double-fires 102 or 103.
    store.overwrite(0, 0);
    try std.testing.expectEqual(@as(usize, 3), rec.len);
    try std.testing.expectEqual(@as(*anyopaque, &s1), rec.seen[2]);

    // Repeating overwrite(0, 0) is a complete no-op; dropping 201 removes it before any slot-1 overwrite.
    store.overwrite(0, 0);
    try std.testing.expectEqual(@as(usize, 3), rec.len);
    store.drop(201);
    try std.testing.expect(store.slotOf(201) == null);
    store.overwrite(1, 0);
    try std.testing.expectEqual(@as(usize, 3), rec.len);
}
