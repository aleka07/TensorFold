//! A compact prefix of a rank's committed GLM state; live sequence addresses and kernel layouts stay fixed.
const std = @import("std");
const State = @import("cuda_state.zig").State;
const page_rows = @import("cuda_state.zig").page_rows;
const Config = @import("config.zig").Config;
const cache = @import("cuda_dsa_block.zig");
const sparse = @import("cuda_sparse.zig");

const walk = @import("core").state_walk.Device;

/// TF_GLM_KV_LIVE_HALF=1 (checked by cuda_ranks): a keep holds the live KDA half alone; a disk image must name it.
pub fn liveHalfEnabled() bool {
    return std.mem.eql(u8, @import("profile").lookup("TF_GLM_KV_LIVE_HALF") orelse return false, "1");
}

/// The half a plan keeps: `on` with every KDA layer on the same half gives that half; otherwise both (null).
pub fn halfOf(cur: []const u1, layers: usize, on: bool) ?u1 {
    if (!on or layers == 0 or cur.len != layers) return null;
    const h = cur[0];
    for (cur) |b| if (b != h) return null;
    return h;
}

/// `len` bytes from `live`, or on a paged sequence's pages `span` bytes a page `page` bytes apart, from byte `from`.
pub const Part = walk.Part;
pub const Plan = struct {
    pub const max_parts = 5 * (@import("config.zig").max_layers + 1) + 2;
    parts: [max_parts]Part = undefined,
    part_lat: [max_parts]bool = @splat(false), // sharded (TF_GLM_KV_SHARD): true for a latent cache part (`lids`)
    count: usize = 0,
    len: usize = 0,
    ids: []const u32 = &.{}, // a paged sequence's pages in row order
    lids: []const u32 = &.{}, // sharded: its latent pages in row order (this rank's, cuda_kv_shard.latentIds)
    sizing: bool = false, // `size`: the rows counted, not read, so no page need be mapped
    shared: usize = 0, // a paged sequence's first pages a page-sharing store holds: their rows stay on them
    half: ?u1 = null, // TF_GLM_KV_LIVE_HALF: the KDA half the plan carries (null: both, the arena head whole)
    latent: bool = true, // the latent codes and scales are parts (sharded: only where this rank keeps them)

    /// The state at `at`; past `shared` pages only, on a paged sequence whose first pages the store holds.
    pub fn init(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize) !Plan {
        return make(st, c, at, head, shared, false, halfOf(st.cur, st.kda_layers, liveHalfEnabled()), true);
    }

    /// A restore's plan: the kept state's own `cur` bits say which half it carries (the slot's may differ by now).
    pub fn initFor(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, cur: []const u1) !Plan {
        return make(st, c, at, head, shared, false, halfOf(cur, st.kda_layers, liveHalfEnabled()), true);
    }

    /// `initFor` with or without the DSA caches' latent codes and scales (`latent`: a sharded state off its home rank
    /// holds every other part; cuda_snapshots).
    pub fn initSharded(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, cur: []const u1, latent: bool) !Plan {
        return make(st, c, at, head, shared, false, halfOf(cur, st.kda_layers, liveHalfEnabled()), latent);
    }

    /// The plan with a given half (tests and tools): both halves for null.
    pub fn withHalf(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, half: ?u1) !Plan {
        return make(st, c, at, head, shared, false, half, true);
    }

    /// A prefix's bytes at `at`, rows to `capacity` counted held or not (a paged sequence holds its request's alone).
    pub fn size(st: *const State, c: *const Config, capacity: usize, at: usize, head: ?usize, shared: usize) !usize {
        return sizeSharded(st, c, capacity, at, head, shared, true);
    }

    /// `size` with or without the latent codes and scales (`initSharded`'s `latent`).
    pub fn sizeSharded(st: *const State, c: *const Config, capacity: usize, at: usize, head: ?usize, shared: usize, latent: bool) !usize {
        var whole = st.*;
        whole.capacity = capacity;
        return (try make(&whole, c, at, head, shared, true, halfOf(st.cur, st.kda_layers, liveHalfEnabled()), latent)).len;
    }

    fn make(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, sizing: bool, half: ?u1, latent: bool) !Plan {
        if (at > st.capacity or st.caches.len > @import("config.zig").max_layers) return error.SnapshotShape;
        if (st.rings.len != 2 * (st.caches.len + 1)) return error.SnapshotShape;
        if (shared > 0 and (st.table == 0 or shared * page_rows > at)) return error.SnapshotShape; // pages below `at` only
        var p: Plan = .{ .ids = st.pages, .lids = st.lpages, .sizing = sizing, .shared = shared, .half = half, .latent = latent };
        // a paged sequence's caches are its pages: its fields up to them end at its first ring
        const first = if (st.table != 0) st.rings[0] else if (st.caches.len > 0) st.caches[0].lc else st.mtp_caches.lc;
        if (first < st.arena.buf.ptr) return error.SnapshotShape;
        if (half) |h| {
            // the arena head in two parts around the dead half: [start, dead) and [dead + len, first)
            const len = try std.math.mul(usize, st.kda_layers, st.rec_layer);
            const dead = st.rec + @as(u64, 1 - h) * len;
            if (dead < st.arena.buf.ptr or dead > first or first - dead < len) return error.SnapshotShape;
            try p.add(st, st.arena.buf.ptr, @intCast(dead - st.arena.buf.ptr));
            try p.add(st, dead + len, @intCast(first - (dead + len)));
        } else try p.add(st, st.arena.buf.ptr, @intCast(first - st.arena.buf.ptr));
        for (st.caches, 0..) |x, j| try p.rows(st, c, x, j, at);
        if (head) |n| {
            if (!st.head or n > st.capacity) return error.SnapshotShape;
            try p.rows(st, c, st.mtp_caches, st.caches.len, n);
        }
        if (st.mtp_pos_dev < st.arena.buf.ptr or st.mtp_pos_dev - st.arena.buf.ptr > st.arena.buf.len)
            return error.SnapshotShape;
        const end = if (st.table != 0) st.table else st.arena.buf.ptr + st.arena.buf.len; // its table stays its own
        if (end < st.mtp_pos_dev) return error.SnapshotShape;
        try p.add(st, st.mtp_pos_dev, @intCast(end - st.mtp_pos_dev));
        return p;
    }

    fn rows(p: *Plan, st: *const State, c: *const Config, x: cache.Caches, j: usize, at: usize) !void {
        const latent = try std.math.mul(usize, at, @as(usize, c.kv_lora) * @as(usize, if (x.ls == 0) 2 else 1));
        const ring = try std.math.mul(usize, @min(at, st.ring_rows), st.ring_row);
        const pooled = try std.math.mul(usize, @min(at / sparse.pool + 2, x.pk_rows), @as(usize, c.i_dim) * 2);
        const latent_row = @as(usize, c.kv_lora) * @as(usize, if (x.ls == 0) 2 else 1);
        if (p.latent) {
            try p.addLatent(st, x, x.lc, latent, page_rows * latent_row, x.lps);
            // E4M3 scales: beside the codes in the arena, or on pages a part's 512 after its codes
            if (x.ls != 0) try p.addLatent(st, x, x.ls, try std.math.mul(usize, at, @sizeOf(f32)), page_rows * @sizeOf(f32), x.lps);
        }
        try p.add(st, st.rings[2 * j], ring);
        try p.add(st, st.rings[2 * j + 1], ring);
        try p.addCache(st, x, x.pk, pooled, page_rows / sparse.pool * @as(usize, c.i_dim) * 2, if (x.pks != 0) x.pks else x.ps);
    }

    /// A cache's rows: in the arena, or on the sequence's pages, `span` bytes a page (past the store's `shared`).
    fn addCache(p: *Plan, st: *const State, x: cache.Caches, live: u64, len: usize, span: usize, page: u64) !void {
        if (x.pt == 0) return p.add(st, live, len);
        const from = @min(len, p.shared * span);
        if (len == from) return;
        if ((!p.sizing and (len - 1) / span >= p.ids.len) or p.count == p.parts.len) return error.SnapshotShape;
        p.len = try std.math.add(usize, p.len, len - from);
        p.parts[p.count] = .{ .live = live, .len = len - from, .span = span, .page = page, .from = from };
        p.count += 1;
    }

    /// A cache's latent codes or scales: `addCache`, and sharded (a latent table of its own) on its latent pages.
    fn addLatent(p: *Plan, st: *const State, x: cache.Caches, live: u64, len: usize, span: usize, lps: u64) !void {
        if (x.lpt == 0) return p.addCache(st, x, live, len, span, x.ps);
        const from = @min(len, p.shared * span);
        if (len == from) return;
        if ((!p.sizing and (len - 1) / span >= p.lids.len) or p.count == p.parts.len) return error.SnapshotShape;
        p.len = try std.math.add(usize, p.len, len - from);
        p.parts[p.count] = .{ .live = live, .len = len - from, .span = span, .page = lps, .from = from };
        p.part_lat[p.count] = true;
        p.count += 1;
    }

    /// Where a part's bytes from `done` on sit, as many as lie in a row there.
    pub fn piece(p: *const Plan, part: Part, done: usize) Part {
        return walk.piece(p.ids, part, done);
    }

    /// `piece` for part index `i`, using `lids` when `part_lat[i]` is set (TF_GLM_KV_SHARD).
    pub fn pieceAt(p: *const Plan, i: usize, done: usize) Part {
        return walk.piece(if (p.part_lat[i]) p.lids else p.ids, p.parts[i], done);
    }

    fn add(p: *Plan, st: *const State, live: u64, len: usize) !void {
        if (len == 0) return;
        if (live < st.arena.buf.ptr) return error.SnapshotShape;
        const off = live - st.arena.buf.ptr;
        if (off > st.arena.buf.len or len > st.arena.buf.len - off or p.count == p.parts.len)
            return error.SnapshotShape;
        p.len = try std.math.add(usize, p.len, len);
        p.parts[p.count] = .{ .live = live, .len = len };
        p.count += 1;
    }
};
