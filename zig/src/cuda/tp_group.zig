//! A tensor-parallel group over NCCL (NCCL_COMM_ID; rows in rank order); small gathers by RoCE where asked (roce.zig).
const std = @import("std");
const nccl = @import("nccl.zig");
const driver = @import("driver.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");
const roce = @import("roce.zig");
const p2p_report = @import("p2p_report.zig");
const abi = @import("abi.zig");

const Stream = stream_.Stream;

/// Three ranks or more: a wire a family borrows for small all-gathers (fabric/tp's multirank RoCE), every rank or none.
pub const Multi = struct {
    ctx: *anyopaque,
    fits: *const fn (ctx: *anyopaque, bytes: usize) bool,
    gather: *const fn (ctx: *anyopaque, s: abi.Stream, mine: abi.DevicePtr, all: abi.DevicePtr, bytes: usize) anyerror!void,
    check: *const fn (ctx: *anyopaque) anyerror!void, // a failed gather's error, as Group.check reports it
    abort: *const fn (ctx: *anyopaque) void, // its device waits give up, as NCCL's do on Group.abort
    deinit: *const fn (ctx: *anyopaque) void,
};

pub const Group = struct {
    lib: nccl.Library,
    comm: nccl.Comm,
    rank: usize,
    world: usize,
    aborted: std.atomic.Value(bool) = .init(false),
    fast: ?*roce.Gather = null, // the ranks' small all-gathers by RoCE writes (openRoce), when every rank brought it up
    multi: ?Multi = null, // three ranks or more: small all-gathers on a borrowed wire, set once every rank's probe agreed
    ring_topo: bool = false, // physical 4-node switchless ring detected (tracked independently of live RoCE init)
    direct_p2p_confirmed: bool = false, // all-to-all direct P2P connectivity positively confirmed across all ranks

    /// Rank `rank` of `world` (NCCL opened at run time; NCCL_COMM_ID names rank 0's address, every rank the same).
    pub fn open(d: *const driver.Driver, rank: usize, world: usize) !Group {
        if (std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
        var lib = try nccl.Library.open();
        errdefer lib.close();
        try lib.requireSupportedVersion();
        var diag = p2p_report.begin(rank, world);
        defer diag.end();
        var id: nccl.UniqueId = undefined;
        try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
        var comm: nccl.Comm = null;
        try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(world), id, @intCast(rank)), "ncclCommInitRank");
        p2p_report.afterInit(&diag, .{ .lib = &lib, .comm = comm, .d = d, .later = true });
        return .{ .lib = lib, .comm = comm, .rank = rank, .world = world };
    }

    pub fn close(g: *Group) void {
        p2p_report.ready(); // a transport line still owed is reported before the communicator goes
        g.closeWires();
        g.destroyComm();
        g.lib.close();
        g.* = undefined;
    }

    /// The RoCE wires beside NCCL: two ranks' gathers, or a borrowed one.
    fn closeWires(g: *Group) void {
        if (g.fast) |f| f.deinit();
        g.fast = null;
        if (g.multi) |m| m.deinit(m.ctx);
        g.multi = null;
    }

    /// Once only, and never after an abort: an owner's unwind and its abort share `aborted`.
    pub fn destroyComm(g: *Group) void {
        if (!g.aborted.swap(true, .acq_rel)) _ = g.lib.api.ncclCommDestroy(g.comm);
    }

    pub fn abort(g: *Group) void {
        if (g.multi) |m| m.abort(m.ctx);
        if (!g.aborted.swap(true, .acq_rel)) _ = g.lib.api.ncclCommAbort(g.comm);
    }

    /// Gathers up to `max_bytes` a rank go by RoCE writes if every rank asks (roce.wanted) and reaches all; else NCCL.
    pub fn openRoce(g: *Group, gpa: std.mem.Allocator, io: std.Io, d: *const driver.Driver, s: Stream, max_bytes: usize) !void {
        if (g.world < 2 or g.fast != null) return;
        if (g.world > roce.max_world) {
            if (g.rank == 0) std.log.info("RoCE all-gather: {d} ranks; this path carries at most {d}, NCCL carries every gather", .{ g.world, roce.max_world });
            return;
        }
        var topo: roce.Gather.TopoReport = .{};
        g.fast = try roce.Gather.init(gpa, io, d, g, s, roce.wanted(g.world), max_bytes, &topo);
        if (topo.ring) {
            g.ring_topo = true;
            g.direct_p2p_confirmed = false;
            if (g.fast == null and g.rank == 0) {
                std.log.info("RoCE all-gather: 4-node switchless ring topology detected (RoCE inactive); keeping ring-safe collectives", .{});
            }
        } else if (topo.direct_confirmed) {
            g.direct_p2p_confirmed = true;
        } else if (g.world >= 4 and g.rank == 0) {
            std.log.info("RoCE all-gather: direct all-to-all P2P topology unconfirmed at world={d}; failing closed to ring-safe collectives", .{g.world});
        }
    }

    /// A failed RoCE gather's error (its rows hold nothing valid): call it after a synchronize that reads a gather.
    pub fn check(g: *const Group) !void {
        if (g.fast) |f| try f.check();
        if (g.multi) |m| try m.check(m.ctx);
    }

    /// `bytes` at `mine` from every rank into `all` in rank order (world * bytes there), on `s`.
    pub fn allGather(g: *const Group, s: Stream, mine: u64, all: u64, bytes: usize) !void {
        if (g.fast) |f| if (f.fits(bytes)) return f.gather(s.handle, mine, all, bytes);
        if (g.multi) |m| if (m.fits(m.ctx, bytes)) return m.gather(m.ctx, s.handle, mine, all, bytes);
        try g.call(g.lib.api.ncclAllGather(mine, all, bytes, .u8, g.comm, s.handle), "ncclAllGather");
    }

    /// Whether this group must avoid non-neighbor P2P ncclSend/ncclRecv (ring-safe collectives only).
    /// Fails CLOSED for world >= 4: returns true unless direct all-to-all P2P connectivity is positively confirmed.
    pub fn isRing(g: *const Group) bool {
        if (g.ring_topo) return true;
        if (g.fast) |f| if (f.ring != null) return true;
        if (g.world >= 4 and !g.direct_p2p_confirmed) return true;
        return false;
    }

    /// Whether one-round BF16 RoCE all-reduce of `bf16_bytes` is available on this group (sliced if > slot cap).
    pub fn canRoceAllReduce(g: *const Group, bf16_bytes: usize) bool {
        if (g.fast) |f| return f.fitsAllReduce(bf16_bytes);
        return false;
    }

    /// Whether a single BF16 RoCE all-reduce slice of `bf16_bytes` supports split-phase stage + wait_reduce.
    pub fn canSplitRoceAllReduce(g: *const Group, bf16_bytes: usize) bool {
        if (g.fast) |f| return f.canSplitAllReduce(bf16_bytes);
        return false;
    }

    /// One-round BF16 RoCE all-reduce of `bf16_bytes` from `in` into `out` (may alias), on `s`.
    pub fn allReduceBf16(g: *const Group, s: Stream, in: u64, out: u64, bf16_bytes: usize) !void {
        return g.fast.?.allReduceBf16(s.handle, in, out, bf16_bytes);
    }

    /// One-round BF16 RoCE all-reduce forced onto the single-round path (bypassing RS+AG), on `s`.
    pub fn allReduceBf16OneRound(g: *const Group, s: Stream, in: u64, out: u64, bf16_bytes: usize) !void {
        return g.fast.?.allReduceBf16OneRound(s.handle, in, out, bf16_bytes);
    }

    /// Background-stream BF16 RoCE all-reduce capped at low CTA count so concurrent main-stream compute retains SMs.
    pub fn allReduceBf16LowCta(g: *const Group, s: Stream, in: u64, out: u64, bf16_bytes: usize) !void {
        return g.fast.?.allReduceBf16LowCta(s.handle, in, out, bf16_bytes);
    }

    /// Split-phase BF16 RoCE all-reduce Phase 1 (stage + doorbell, non-spinning) on `s`.
    pub fn allReduceBf16Stage(g: *const Group, s: Stream, in: u64, out: u64, bf16_bytes: usize) !void {
        return g.fast.?.allReduceBf16Stage(s.handle, in, out, bf16_bytes);
    }

    /// Split-phase BF16 RoCE all-reduce Phase 2 (wait + reduce + epoch advance, low CTA) on `s`.
    pub fn allReduceBf16WaitReduce(g: *const Group, s: Stream, in: u64, out: u64, bf16_bytes: usize) !void {
        return g.fast.?.allReduceBf16WaitReduce(s.handle, in, out, bf16_bytes);
    }

    /// One-round FP32->BF16 RoCE all-reduce of `2 * bf16_bytes` FP32 at `in` into `bf16_bytes` BF16 at `out`, on `s`.
    pub fn allReduceF32ToBf16(g: *const Group, s: Stream, in: u64, out: u64, bf16_bytes: usize) !void {
        return g.fast.?.allReduceF32ToBf16(s.handle, in, out, bf16_bytes);
    }

    /// Whether the spin-hiding fused RoCE+conv+mix mega-kernel (r == 1, C == 4608, non-RSAG) is available.
    pub fn canRoceConvMixC4608(g: *const Group) bool {
        if (g.fast) |f| return f.fitsAllReduce(4608 * 2) and !f.canUseRsag(4608 * 2);
        return false;
    }

    /// Spin-hiding fused RoCE BF16 all-reduce + static-tap conv + AttnRes mix (r == 1, C == 4608, nb <= 8).
    pub fn allReduceConvMixC4608(g: *const Group, s: Stream, cm: roce.Gather.ConvMixArgs, nq: usize) !void {
        return g.fast.?.allReduceConvMixC4608(s.handle, cm, nq);
    }

    /// Whether the multi-row spin-hiding fused RoCE+conv+mix kernel (r = 2..8, C == 4608, non-RSAG) is available.
    pub fn canRoceConvMixC4608Mr(g: *const Group, n_rows: usize) bool {
        if (n_rows < 2 or n_rows > 8) return false;
        const bytes = n_rows * 4608 * 2;
        if (g.fast) |f| return f.fitsAllReduce(bytes) and bytes <= f.maxSliceBytes() and !f.canUseRsag(bytes);
        return false;
    }

    /// Multi-row spin-hiding fused RoCE BF16 all-reduce + static-tap conv + AttnRes mix (r = 2..8, C == 4608, nb <= 8).
    pub fn allReduceConvMixC4608Mr(g: *const Group, s: Stream, cm: roce.Gather.ConvMixMrArgs, n_streams: usize, nq: usize) !void {
        return g.fast.?.allReduceConvMixC4608Mr(s.handle, cm, n_streams, nq);
    }

    /// Maximum single-launch RoCE slice bytes (0 if RoCE is inactive).
    pub fn maxRoceSliceBytes(g: *const Group) usize {
        if (g.fast) |f| return f.maxSliceBytes();
        return 0;
    }

    /// Background-stream (Side.hi) RoCE all-gather (low CTA count).
    pub fn gatherRoceLowCta(g: *const Group, s: Stream, mine: u64, all: u64, bytes: usize) !void {
        return g.fast.?.gatherLowCta(s.handle, mine, all, bytes);
    }

    /// Split-phase RoCE all-gather Phase 1 (stage + stock doorbell).
    pub fn gatherRoceStage(g: *const Group, s: Stream, mine: u64, bytes: usize) !void {
        return g.fast.?.gatherStage(s.handle, mine, bytes);
    }

    /// Split-phase RoCE all-gather Phase 2 (wait + gather in rank order + advance K_EPOCH).
    pub fn gatherRoceWait(g: *const Group, s: Stream, mine: u64, all: u64, bytes: usize, low_cta: bool) !void {
        return g.fast.?.gatherWait(s.handle, mine, all, bytes, low_cta);
    }

    /// TP=2 Split-phase RS-only with 0-RTT +3-row causal overlap halo — Phase 1 (stage).
    pub fn rsBf16HaloStageTp2(g: *const Group, s: Stream, in: u64, row_packs: usize, q_rows: usize, halo_rows: usize) !void {
        return g.fast.?.rsBf16HaloStageTp2(s.handle, in, row_packs, q_rows, halo_rows);
    }

    /// TP=2 Split-phase RS-only with 0-RTT +3-row causal overlap halo — Phase 2 (wait + reduce + advance K_EPOCH).
    pub fn rsBf16HaloWaitReduceTp2(
        g: *const Group,
        s: Stream,
        in: u64,
        out: u64,
        out_row_stride_packs: usize,
        col0_packs: usize,
        row_packs: usize,
        q_rows: usize,
        halo_rows: usize,
        low_cta: bool,
    ) !void {
        return g.fast.?.rsBf16HaloWaitReduceTp2(s.handle, in, out, out_row_stride_packs, col0_packs, row_packs, q_rows, halo_rows, low_cta);
    }

    /// TP=2 Split-phase Half-BW MoE input AG(Xq + Xsc + pick + wts) — Phase 1 (stage).
    pub fn agXqStageTp2(g: *const Group, s: Stream, args: roce.Gather.AgXqTp2Args) !void {
        return g.fast.?.agXqStageTp2(s.handle, args);
    }

    /// TP=2 Split-phase Half-BW MoE input AG(Xq + Xsc + pick + wts) — Phase 2 (wait + unpack + advance K_EPOCH).
    pub fn agXqWaitUnpackTp2(g: *const Group, s: Stream, args: roce.Gather.AgXqTp2Args, low_cta: bool) !void {
        return g.fast.?.agXqWaitUnpackTp2(s.handle, args, low_cta);
    }

    /// TP=2 Multi-slice Band RS-only with +3-row causal halos — Phase 1 (stage + stock doorbell).
    pub fn rsBandStageTp2(g: *const Group, s: Stream, in: u64, row_packs: usize, n_rows: usize, sl_start: usize, sl_count: usize, low_cta: bool) !void {
        return g.fast.?.rsBandStageTp2(s.handle, in, row_packs, n_rows, sl_start, sl_count, low_cta);
    }

    /// TP=2 Multi-slice Band RS-only with +3-row causal halos — Phase 2 (wait + reduce + advance K_EPOCH).
    pub fn rsBandWaitReduceTp2(
        g: *const Group,
        s: Stream,
        in: u64,
        out: u64,
        out_row_stride_packs: usize,
        col0_packs: usize,
        row_packs: usize,
        n_rows: usize,
        sl_start: usize,
        sl_count: usize,
        low_cta: bool,
    ) !void {
        return g.fast.?.rsBandWaitReduceTp2(s.handle, in, out, out_row_stride_packs, col0_packs, row_packs, n_rows, sl_start, sl_count, low_cta);
    }

    /// Split-phase Band BF16 all-reduce Phase 1 (stage).
    pub fn allReduceBf16BandStage(g: *const Group, s: Stream, in: u64, bytes: usize) !void {
        return g.fast.?.allReduceBf16BandStage(s.handle, in, bytes);
    }

    /// Split-phase Band BF16 all-reduce Phase 2 (wait + canonical reduce into strided `out[:, col0_packs..)`).
    pub fn allReduceBf16BandWaitReduce(
        g: *const Group,
        s: Stream,
        in: u64,
        out: u64,
        out_row_stride_packs: usize,
        col0_packs: usize,
        row_packs: usize,
        n_rows: usize,
        low_cta: bool,
    ) !void {
        return g.fast.?.allReduceBf16BandWaitReduce(s.handle, in, out, out_row_stride_packs, col0_packs, row_packs, n_rows, low_cta);
    }

    /// A call's result: once the group is aborted, a failure ends as Aborted, not at lib.check's fatal stop.
    fn call(g: *const Group, res: nccl.Result, what: []const u8) !void {
        if (res != 0 and g.aborted.load(.acquire)) return error.Aborted;
        try g.lib.check(res, what);
    }

    /// `bytes` at `ptr` to rank `peer`, on `s` (its matching recv takes the same count).
    pub fn send(g: *const Group, s: Stream, ptr: u64, bytes: usize, peer: usize) !void {
        try g.call(g.lib.api.ncclSend(ptr, bytes, .u8, @intCast(peer), g.comm, s.handle), "ncclSend");
    }

    /// `bytes` from rank `peer` into `ptr`, on `s`.
    pub fn recv(g: *const Group, s: Stream, ptr: u64, bytes: usize, peer: usize) !void {
        try g.call(g.lib.api.ncclRecv(ptr, bytes, .u8, @intCast(peer), g.comm, s.handle), "ncclRecv");
    }

    /// Rank 0 and rank `peer` connect both ways with one small exchange (`ptr`: 128 bytes, 64 out and 64 in).
    pub fn connect(g: *const Group, s: Stream, ptr: u64, peer: usize) !void {
        try g.lib.check(g.lib.api.ncclGroupStart(), "ncclGroupStart");
        const posted: anyerror!void = post: {
            g.send(s, ptr, 64, peer) catch |err| break :post err;
            g.recv(s, ptr + 64, 64, peer) catch |err| break :post err;
            break :post {};
        };
        try g.lib.check(g.lib.api.ncclGroupEnd(), "ncclGroupEnd"); // the group closes on every path
        try posted;
        try s.synchronize();
    }

    pub fn benchmarkShape(g: *const Group) !nccl.Shape {
        const actual = try g.lib.shape(g.comm);
        if (actual.world != g.world or actual.rank != g.rank) return error.BadWorld;
        return actual;
    }
    pub const benchmarkGather = gather;

    /// Every rank's `mine` in rank order into `out` (world of them), waited for.
    pub fn gather(g: *const Group, comptime T: type, d: *const driver.Driver, s: Stream, mine: T, out: []T) !void {
        if (out.len != g.world) return error.BadWorld;
        const size = @sizeOf(T);
        var dev = try memory.DeviceBuffer.alloc(d, size * g.world);
        defer dev.free();
        try dev.uploadAsync(g.rank * size, std.mem.asBytes(&mine), s.handle);
        try g.allGather(s, dev.ptr + g.rank * size, dev.ptr, size);
        try s.synchronize();
        try g.check();
        try dev.download(0, std.mem.sliceAsBytes(out));
    }
};

test "three ranks send a gather the borrowed wire fits down it and the rest to NCCL; its check, abort and close follow" {
    const Fake = struct {
        var gathers: usize = 0;
        var nccl_gathers: usize = 0;
        var checks: usize = 0;
        var aborts: usize = 0;
        var deinits: usize = 0;
        var failing = false;
        fn fits(_: *anyopaque, bytes: usize) bool {
            return bytes <= 8192;
        }
        fn gather(_: *anyopaque, _: abi.Stream, _: abi.DevicePtr, _: abi.DevicePtr, _: usize) anyerror!void {
            gathers += 1;
        }
        fn check(_: *anyopaque) anyerror!void {
            checks += 1;
            if (failing) return error.PeerFailed;
        }
        fn abort(_: *anyopaque) void {
            aborts += 1;
        }
        fn deinit(_: *anyopaque) void {
            deinits += 1;
        }
        fn allGather(_: abi.DevicePtr, _: abi.DevicePtr, _: usize, _: nccl.DataType, _: nccl.Comm, _: abi.Stream) callconv(.c) nccl.Result {
            nccl_gathers += 1;
            return 0;
        }
        fn commAbort(_: nccl.Comm) callconv(.c) nccl.Result {
            return 0;
        }
    };
    var ctx: u8 = 0;
    var group: Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 3, .multi = .{ .ctx = &ctx, .fits = Fake.fits, .gather = Fake.gather, .check = Fake.check, .abort = Fake.abort, .deinit = Fake.deinit } };
    group.lib.api.ncclAllGather = Fake.allGather;
    group.lib.api.ncclCommAbort = Fake.commAbort;
    const s: Stream = .{ .d = undefined, .handle = null };
    try group.allGather(s, 0, 0, 8192);
    try group.allGather(s, 0, 0, 8193);
    try std.testing.expectEqual(@as(usize, 1), Fake.gathers);
    try std.testing.expectEqual(@as(usize, 1), Fake.nccl_gathers);
    try group.check();
    Fake.failing = true;
    try std.testing.expectError(error.PeerFailed, group.check());
    group.abort();
    try std.testing.expectEqual(@as(usize, 1), Fake.aborts);
    group.closeWires();
    try std.testing.expectEqual(@as(usize, 1), Fake.deinits);
    try std.testing.expect(group.multi == null);
}

test "an aborted two-rank communicator is not destroyed a second time" {
    const Fake = struct {
        var aborts: usize = 0;
        var destroys: usize = 0;
        fn abort(_: nccl.Comm) callconv(.c) nccl.Result {
            aborts += 1;
            return 0;
        }
        fn destroy(_: nccl.Comm) callconv(.c) nccl.Result {
            destroys += 1;
            return 0;
        }
    };
    var group: Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 2 };
    group.lib.api.ncclCommAbort = Fake.abort;
    group.lib.api.ncclCommDestroy = Fake.destroy;
    group.abort();
    group.abort();
    group.destroyComm();
    try std.testing.expectEqual(@as(usize, 1), Fake.aborts);
    try std.testing.expectEqual(@as(usize, 0), Fake.destroys);
}

test "benchmark group: communicator count and rank refuse stored placement hints that disagree" {
    const Fake = struct {
        var fail_count = false;
        fn count(_: nccl.Comm, out: *c_int) callconv(.c) nccl.Result {
            if (fail_count) return 1;
            out.* = 4;
            return 0;
        }
        fn rank(_: nccl.Comm, out: *c_int) callconv(.c) nccl.Result {
            out.* = 2;
            return 0;
        }
    };
    var g: Group = .{ .lib = undefined, .comm = null, .rank = 2, .world = 4 };
    g.lib.api.ncclCommCount = Fake.count;
    g.lib.api.ncclCommUserRank = Fake.rank;
    try std.testing.expectEqual(nccl.Shape{ .world = 4, .rank = 2 }, try g.benchmarkShape());
    g.world = 8;
    try std.testing.expectError(error.BadWorld, g.benchmarkShape());
    g.world = 4;
    g.rank = 0;
    try std.testing.expectError(error.BadWorld, g.benchmarkShape());
    g.rank = 2;
    Fake.fail_count = true;
    defer Fake.fail_count = false;
    try std.testing.expectError(error.NcclFailed, g.benchmarkShape());
}

test "isRing fails closed at world >= 4 unless direct P2P is positively confirmed, even with TF_ROCE=0" {
    // Unknown topology at world == 4 (e.g. TF_ROCE=0, 0 HCAs, unreadable GID, or openRoce skipped) -> fails CLOSED
    try std.testing.expect(!roce.asked(4, "0"));
    var g: Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 4 };
    try std.testing.expect(g.fast == null);
    try std.testing.expect(g.isRing());

    // Positively confirmed direct all-to-all mesh (e.g. switched cluster) -> allows direct ordered exchange
    g.direct_p2p_confirmed = true;
    try std.testing.expect(!g.isRing());

    // Physical ring detected always forces ring-safe collectives even if fast transport is null
    g.ring_topo = true;
    try std.testing.expect(g.isRing());

    // world >= 4 (e.g. world == 8) also fails closed when unconfirmed
    var g8: Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 8 };
    try std.testing.expect(g8.isRing());

    // world < 4 keeps direct exchange enabled by default
    var g2: Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 2 };
    try std.testing.expect(!g2.isRing());
}
