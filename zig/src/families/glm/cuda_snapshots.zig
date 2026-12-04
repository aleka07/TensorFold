//! Prompt-sized snapshots on each rank; the existing chunk grid and the live sequence's layout do not change.
const std = @import("std");
const cuda = @import("cuda");
const types = @import("cuda_engine_types.zig");
pub const pages = @import("cuda_snapshot_pages.zig");
pub const layout = @import("cuda_snapshot_layout.zig");
const kv_keep = @import("cuda_kv_shard_keep.zig");
const kvs = @import("cuda_kv_shard.zig");

/// TF_GLM_KV_SHARD: which ranks hold the bound stream's latent rows (null: unsharded, or the switch off).
fn holdOf(e: anytype) ?kvs.Hold {
    return if (e.settings.kv_shard.on) e.cur.st.hold else null;
}

pub const Setup = struct { ptr: *anyopaque, run: *const fn (*anyopaque, u64) anyerror!void };

pub fn prepare(e: anytype, budget: u64) !void {
    if (e.snap_pages != null or e.snaps.count() != 0) return error.SnapshotCacheMade;
    const count = std.math.cast(u32, budget / pages.page) orelse return error.SnapshotBudget;
    try e.snaps.ensureTotalCapacity(e.gpa, count);
    try e.dropped.ensureTotalCapacity(e.gpa, @as(usize, count) + 1);
    e.snap_pages = try pages.Pool.init(e.gpa, e.d, budget, try pages.onHost());
}

/// A failed allocation still joins the startup agreement, so a peer never waits for a missing participant.
pub fn agree(e: anytype, budget: u64) !void {
    var failed: ?anyerror = null;
    e.prepareSnapshots(budget) catch |err| {
        failed = err;
    };
    if (try e.shared(if (failed != null) 1 else 0) > 0) return failed orelse error.PeerSnapshotCache;
}

pub fn bytes(e: anytype, at: usize) u64 {
    const head: ?usize = if (e.mtp_body) @min(e.capacity, std.math.add(usize, at, @import("cuda_state.zig").window_rows) catch return std.math.maxInt(u64)) else null;
    // a paged sequence holds its request's rows: its prefix is counted to the capacity, in a window's bytes
    const n = layout.Plan.size(&e.cur.st, &e.c, e.capacity, at, head, heldPages(e, at)) catch return std.math.maxInt(u64);
    return pages.rounded(n) catch std.math.maxInt(u64);
}

pub fn keep(e: anytype) !u64 {
    if (e.next_snap > std.math.maxInt(u32)) return error.SnapshotIdLimit;
    const id = e.next_snap;
    try keepAs(e, id);
    e.next_snap += 1;
    e.announce = id;
    return id;
}

pub fn keepAs(e: anytype, id: u64) !void {
    if (e.snaps.contains(id)) return error.StateKept;
    if (e.cur.st.pending != 0 or (e.mtp_body and e.cur.st.mtp_len > e.cur.st.pos + @import("cuda_state.zig").window_rows))
        return error.NotAtMark;
    const pool = if (e.snap_pages) |*p| p else return error.NoSnapshotCache;
    const hold = holdOf(e);
    const head = if (e.mtp_body) e.cur.st.mtp_len else null;
    const shared = heldPages(e, e.cur.st.pos);
    // TF_GLM_KV_SHARD: the latent rows on their owner's copy alone; every rank leases the whole state's bytes
    const own = kv_keep.keepsLatent(hold, e.share.rank);
    const plan = try layout.Plan.initSharded(&e.cur.st, &e.c, e.cur.st.pos, head, shared, e.cur.st.cur, own);
    const latent_bytes = if (own) 0 else (try layout.Plan.initSharded(&e.cur.st, &e.c, e.cur.st.pos, head, shared, e.cur.st.cur, true)).len - plan.len;
    var lease = try pool.take(plan.len + latent_bytes);
    errdefer {
        cuda.completion.drain(e.d, e.stream, "a failed GLM snapshot copy did not drain");
        pool.give(&lease);
    }
    const cur = try e.gpa.dupe(u1, e.cur.st.cur);
    errdefer e.gpa.free(cur);
    try pool.move(e.stream, &lease, &plan, true);
    try e.stream.synchronize();
    e.snaps.putAssumeCapacityNoClobber(id, .{ .lease = lease, .len = plan.len, .pos = e.cur.st.pos, .mtp_len = e.cur.st.mtp_len, .cur = cur, .bases = .{ e.cur.st.base, e.cur.st.mtp_base }, .shared = plan.shared, .home = if (hold) |h| h.owner else null });
}

pub fn restore(e: anytype, id: u64) !void {
    const s = e.snaps.getPtr(id) orelse return error.NoKeptState;
    const pool = if (e.snap_pages) |*p| p else return error.NoSnapshotCache;
    const hold = holdOf(e);
    const home: ?u8 = if (e.settings.kv_shard.on) s.home else null;
    const own = if (home) |h| h == e.share.rank else true; // this rank's copy holds the latent rows
    // the kept state's own parity picks the half a live-half keep carries; the slot's dead half stays as it is
    const plan = try layout.Plan.initSharded(&e.cur.st, &e.c, s.pos, if (e.mtp_body) s.mtp_len else null, s.shared, s.cur, own);
    if (plan.len != s.len) return error.SnapshotSize;
    errdefer cuda.completion.drain(e.d, e.stream, "a failed GLM snapshot restore did not drain");
    try pool.moveParts(e.stream, &s.lease, &plan, false, !own or kv_keep.restoresLatent(home, hold, e.share.rank));
    // TF_GLM_KV_SHARD: the latent rows to the rank that holds the new stream's rows but not the state's copy of them
    switch (kv_keep.carry(home, hold, e.share.rank)) {
        .none => {},
        .send => try carrySend(e, s, &plan),
        .recv => try carryRecv(e, s),
    }
    try e.cur.st.restoreHost(e.stream, s.pos, s.mtp_len, s.cur, s.bases);
    e.cur.in_head = 0;
    try e.stream.synchronize();
}

/// The latent parts' lengths of `plan`, in order (a carry's pieces are cut from them alike on both ranks).
fn latentLens(plan: *const layout.Plan, out: []usize) []usize {
    var n: usize = 0;
    for (plan.parts[0..plan.count], 0..) |part, i| if (plan.part_lat[i]) {
        out[n] = part.len;
        n += 1;
    };
    return out[0..n];
}

/// The home rank's side of a carry: each latent part of its copy, a piece at a time, into the staging buffer and to
/// the peer (`plan`: its copy's whole layout, the parts at their offsets in the lease).
fn carrySend(e: anytype, s: *const types.Snap, plan: *const layout.Plan) !void {
    const stage = (e.kv_stage orelse return error.KvShardRoom).ptr;
    var offs: [layout.Plan.max_parts]usize = undefined;
    var lens: [layout.Plan.max_parts]usize = undefined;
    var off: usize = 0;
    var n: usize = 0;
    for (plan.parts[0..plan.count], 0..) |part, i| {
        if (plan.part_lat[i]) {
            offs[n] = off;
            lens[n] = part.len;
            n += 1;
        }
        off += part.len;
    }
    const cut = try kv_keep.pieces(e.gpa, lens[0..n], kv_keep.piece_bytes);
    defer e.gpa.free(cut);
    const peer: c_int = @intCast(1 - e.share.rank);
    var sent: u64 = 0;
    for (cut) |x| {
        try e.snap_pages.?.copyOut(e.stream, &s.lease, offs[x[0]] + x[1], stage, x[2]);
        try e.lib.check(e.lib.api.ncclSend(stage, x[2], .u8, peer, e.comm, e.stream.handle), "ncclSend");
        sent += x[2];
    }
    if (e.kv_ctx.counts) |c| {
        c.carries += 1;
        c.carry_bytes += sent;
    }
}

/// The other rank's side: its live sequence's latent parts at the state's position (its own pages or a twin's), a
/// piece at a time from the peer into the staging buffer and on into the rows.
fn carryRecv(e: anytype, s: *const types.Snap) !void {
    const stage = (e.kv_stage orelse return error.KvShardRoom).ptr;
    const live = try layout.Plan.initSharded(&e.cur.st, &e.c, s.pos, if (e.mtp_body) s.mtp_len else null, s.shared, s.cur, true);
    var buf: [layout.Plan.max_parts]usize = undefined;
    const lens = latentLens(&live, &buf);
    var part_idx: [layout.Plan.max_parts]usize = undefined;
    var n: usize = 0;
    for (0..live.count) |i| if (live.part_lat[i]) {
        part_idx[n] = i;
        n += 1;
    };
    const cut = try kv_keep.pieces(e.gpa, lens, kv_keep.piece_bytes);
    defer e.gpa.free(cut);
    const peer: c_int = @intCast(1 - e.share.rank);
    for (cut) |x| {
        try e.lib.check(e.lib.api.ncclRecv(stage, x[2], .u8, peer, e.comm, e.stream.handle), "ncclRecv");
        var done: usize = 0;
        while (done < x[2]) {
            const at = live.pieceAt(part_idx[x[0]], x[1] + done);
            const len = @min(at.len, x[2] - done);
            try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(at.live, stage + done, len, e.stream.handle), "cuMemcpyDtoDAsync");
            done += len;
        }
    }
}

/// The pages below `at` the shared prompt store holds (TF_KV_SHARE): a kept state's copy leaves them out.
fn heldPages(e: anytype, at: usize) usize {
    return if (e.share_pages) at / @import("cuda_state.zig").page_rows else 0;
}

pub fn holds(e: anytype, id: u64) bool {
    return e.snaps.contains(id);
}

pub fn drop(e: anytype, id: u64) void {
    var kv = e.snaps.fetchRemove(id) orelse return;
    free(e, &kv.value);
    if (e.share.rank == 0 and e.announce == id) {
        e.announce = 0; // the store failed to publish this keep, so no follower has it yet
        return;
    }
    if (e.share.rank == 0 and e.share.world > 1) e.dropped.appendAssumeCapacity(@intCast(id));
}

pub fn free(e: anytype, s: *types.Snap) void {
    e.snap_pages.?.give(&s.lease);
    e.gpa.free(s.cur);
}

/// Odd words release an evicted id before an even word announces its replacement; an idle gate still sends one word.
pub fn gate(e: anytype) !void {
    const leader = e.share.rank == 0;
    var dropped: usize = 0;
    while (true) {
        const word: u64 = if (!leader) 0 else if (dropped < e.dropped.items.len)
            2 * @as(u64, e.dropped.items[dropped]) + 1
        else
            2 * e.announce;
        const shared = try e.shared(@floatFromInt(word));
        if (!std.math.isFinite(shared) or shared < 0 or shared > 2 * @as(f64, std.math.maxInt(u32)) + 1 or @floor(shared) != shared)
            return error.BadSnapshotControl;
        const got: u64 = @intFromFloat(shared);
        if (got & 1 != 0) {
            if (leader) dropped += 1 else e.dropState(got / 2);
            continue;
        }
        if (leader) {
            e.dropped.clearRetainingCapacity();
            e.announce = 0;
        } else if (got > 0) try e.keepAs(got / 2);
        return;
    }
}

/// After all ranks agree to cancel, publish the last completed state before any rank releases or rebinds its slot.
pub fn interrupted(e: anytype, marks: ?types.Marks, at: u32) !void {
    if (marks) |m| if (m.interrupted) |save_prefix| save_prefix(m.ctx, at);
    try gate(e);
}
