//! A group's small all-gathers as one-shot RoCE writes after b12x's RoCEnante (local-inference-lab/b12x, Apache-2.0).

const std = @import("std");
const platform = @import("sys");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const launch = @import("launch.zig");
const tp_group = @import("tp_group.zig");
const Stream = @import("stream.zig").Stream;
const kernels = @import("kernels.zig");
const nap = @import("roce_nap.zig");
const verbs = @import("roce_verbs.zig");
const layout = @import("roce_layout.zig");
const roce_pairs = @import("roce_pairs.zig");
const Layout = layout.Layout;
const slots = layout.slots;
const flag_stride = layout.flag_stride;
pub const max_world = layout.max_world;
pub const mbox_max_payload = layout.mbox_max_payload;
pub const peerIndex = layout.peerIndex;
pub const senderOf = layout.senderOf;
pub const firstUnreachable = layout.firstUnreachable;

const max_peers = max_world - 1;
const send_depth = 256;
const min_inline_data: u32 = 16; // minimum QP inline capacity required for 12B flags, 8B tail/ACKs, and 4B probes
const cq_drain_batch: u32 = 8; // lazy CQ drain cadence (also drains on backpressure watermark and idle)
const port_num: u8 = 1;
const threads = 512;
const max_blocks = 32; // the largest grid; smaller shards launch fewer (a power of two)
const classes = 6; // grid size classes 1, 2, 4, 8, 16, 32 (each its own arrival counters, matches roce_gather.cu K_CLASSES)
const idle_spins: u64 = 20_000_000; // doorbell polls before the proxy naps between them (a model's gaps are short)
const mbox_idle_spins: u64 = 2_000_000; // host mailbox spin iterations before napping
const mbox_flush_timeout_ns: u64 = 500 * std.time.ns_per_ms; // bounded wait for follower terminal ACKs on Kind.end
const mbox_drain_timeout_ns: u64 = 2000 * std.time.ns_per_ms; // bounded wait for proxy CQ drain on flush
const spin_limit: u32 = 100_000_000; // the kernel's flag polls before it gives up and poisons the exchange
const probe_naps: u32 = 250_000; // 20 us naps a connect probe waits for every peer's token (about 5 s) before refusing

comptime {
    std.debug.assert((@as(usize, 1) << (classes - 1)) == max_blocks);
    // counters buffer allocates 64 u32s: [epoch, poison, stage[0..classes], tail[0..classes], rsag_gen, 5*classes rsag barriers (15..44), conv-mix n=2..8 stage/tail barriers (45..58)]
    std.debug.assert(15 + 5 * classes == 45 and 59 <= 64);
}

/// Advance a collective u32 sequence skipping 0 on wrap (1..0xFFFFFFFF -> 1); matches roce_gather.cu next_seq_u32.
fn nextSeq(prev: u32) u32 {
    const n = prev +% 1;
    return if (n == 0) 1 else n;
}

/// Modular ordering on the non-zero u32 sequence ring (1..0xFFFFFFFF -> 1): true iff `a` precedes `b`.
fn seqBefore(a: u32, b: u32) bool {
    return @as(i32, @bitCast(a -% b)) < 0;
}

/// Advance a 30-bit non-zero RS+AG generation counter (1..0x3FFFFFFF -> 1); matches roce_gather.cu next_rgen_u30.
fn nextRgen(prev: u32) u32 {
    const n = (prev +% 1) & 0x3fff_ffff;
    return if (n == 0) 1 else n;
}

/// Modular ordering on the 30-bit RS+AG generation ring: true iff `a` precedes `b`.
fn rgenBefore(a: u32, b: u32) bool {
    return ((a -% b) & 0x3fff_ffff) >= 0x2000_0000;
}

const GridClass = struct { grid: u32, klass: i32 };

/// Max CTAs for background Side.hi wait_reduce / overlapped collectives (8/48 SMs on GB10 -> +1.78% Main slowdown, 0.24 ms reduce).
const max_async_blocks: u32 = 8;

/// Choose the power-of-two grid size (1..max_blocks) and arrival-counter class (0..classes-1) for `bytes`.
/// Payloads <= 16 KiB (<= 1024 packs) always map to grid=1, klass=0 (single-stripe decode path unchanged).
fn gridFor(bytes: usize) GridClass {
    const packs = bytes / 16;
    const need = @max(1, std.math.divCeil(usize, packs, 2 * threads) catch unreachable);
    const grid: u32 = @intCast(@min(std.math.ceilPowerOfTwo(usize, need) catch max_blocks, max_blocks));
    const klass: i32 = @intCast(std.math.log2_int(u32, grid));
    return .{ .grid = grid, .klass = klass };
}

/// Grid choice capped at `max_ctas` (0 = full `gridFor`, else rounded down to power of two in 1..max_blocks)
/// so hidden Side.hi collectives take only 2-4 SMs while exposed tails retain 8 SMs.
fn gridForAsyncCap(bytes: usize, max_ctas: u32) GridClass {
    const gc = gridFor(bytes);
    if (max_ctas == 0) return gc;
    const cap: u32 = @min(std.math.floorPowerOfTwo(u32, max_ctas), max_blocks);
    const grid = @min(gc.grid, cap);
    return .{ .grid = grid, .klass = @intCast(std.math.log2_int(u32, grid)) };
}

/// Grid choice capped at `max_async_blocks` for Side.hi overlapped wait_reduce / async collectives.
fn gridForAsync(bytes: usize) GridClass {
    return gridForAsyncCap(bytes, max_async_blocks);
}

fn monotonicNs() u64 {
    if (@import("builtin").os.tag == .windows) return 0;
    var ts: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub const Error = error{ VerbsUnavailable, NoHca, HcaFailed, PeerRefused, PeerUnreachable, ProxyFailed, ExchangeTimedOut, Misaligned };

/// Whether TF_ROCE's `value` asks for this path at `world` ranks: two unless it is 0, three or more only when it is 1.
pub fn asked(world: usize, value: ?[]const u8) bool {
    const v = value orelse return world < 3;
    return if (world < 3) !std.mem.eql(u8, v, "0") else std.mem.eql(u8, v, "1");
}

/// TF_ROCE for `world` ranks (every rank must ask alike): 0 keeps NCCL; two ranks default on, three or more need 1.
pub fn wanted(world: usize) bool {
    return asked(world, if (std.c.getenv("TF_ROCE")) |v| std.mem.span(v) else null);
}

/// Every rank's `mine` in rank order: the values cross the group's communicator (an NCCL all-gather).
fn exchange(comptime T: type, group: *const tp_group.Group, d: *const Driver, s: Stream, mine: T, all: *[max_world]T) ![]T {
    const out = all[0..group.world];
    try group.gather(T, d, s, mine, out);
    return out;
}

/// What a rank tells the others to connect: its region, per HCA its key, address and port, per peer its queue pairs.
const Blob = extern struct {
    ok: u32,
    n_hca: u32,
    slot_bytes: u64,
    max_bytes: u64, // the largest shard this rank would send this way (every rank uses the smallest)
    addr: u64,
    rkey: [verbs.max_hcas]u32,
    mtu: [verbs.max_hcas]u32,
    lid: [verbs.max_hcas]u16,
    gid: [verbs.max_hcas][16]u8,
    qpn: [verbs.max_hcas][max_peers]u32,
};

const Hca = struct {
    ctx: ?*verbs.Context = null,
    pd: ?*verbs.Pd = null,
    mr: ?*verbs.Mr = null,
    cq: ?*verbs.Cq = null,
    qp: [max_peers]?*verbs.Qp = @splat(null), // one RC queue pair a peer, by peerIndex
    gid: [16]u8 = @splat(0),
    gid_index: c_int = 0,
    lid: u16 = 0,
    mtu: u32 = 0,
    max_inline: u32 = 16, // negotiated max inline payload supported by this HCA's QPs
    outstanding: u32 = 0, // signalled writes posted on this HCA's queue pairs and not yet drained
};

const ProxyState = struct {
    relay_done: [verbs.max_hcas][slots]u32 = @splat(@splat(0)), // per-slot last relayed seq for each stock AG stripe (0..stripes)
    rsag_active_mask: u4 = 0, // bit `slot` set while RS+AG / RS-only / AG-only ops on `slot` are in flight (0 on pure decode)
    rsag_slot_rgen: [slots]u32 = @splat(0),
    rsag_slot_done: [slots]u16 = @splat(0), // 12 bits: 0..3 local (P1_0, P1_1, P2_0, P2_1), 4..11 relays (chunk*4 + rk)
    rsag_slot_want: [slots]u16 = @splat(layout.rsag_done_rsag), // expected completion mask: 0x0FFF / 0x0333 / 0x0CCC
    rsag_p1_1_tag: [slots]u32 = @splat(0), // per-slot last processed C_RSAG_P1_1[slot] doorbell tag ((rgen << 2) | slot)
    rsag_p2_0_tag: [slots]u32 = @splat(0), // per-slot last processed C_RSAG_P2_0[slot] doorbell tag
    rsag_p2_1_tag: [slots]u32 = @splat(0), // per-slot last processed C_RSAG_P2_1[slot] doorbell tag
    rsag_relay_done: [layout.rsag_chunks][4][slots]u32 = @splat(@splat(@splat(0))), // [chunk][rk 0..3][slot] -> last relayed rgen
    mbox_tx_sent: u64 = 0, // rank 0: last mbox_tx seq posted to direct peers
    mbox_relay_seq: u64 = 0, // ring relay rank (rg.ccw == 0): last mbox_rx seq relayed to rg.cw
    mbox_ack_sent: u64 = 0, // follower: last mbox_ack_tx seq sent toward rank 0
    mbox_ack_relayed: u64 = 0, // ring ack relay rank (rg.cw == 0): last far-rank ack relayed to rank 0
    mbox_flush_acked: u64 = 0, // last mbox_flush_req satisfied with all CQs drained
    posted_since_drain: u32 = 0,

    fn activateRsagSlot(st: *ProxyState, slot: usize, rgen: u32, mode: u32) void {
        if (st.rsag_slot_rgen[slot] != rgen) {
            st.rsag_slot_rgen[slot] = rgen;
            st.rsag_slot_done[slot] = 0;
            st.rsag_slot_want[slot] = layout.rsagDoneMask(mode);
        }
        st.rsag_active_mask |= @as(u4, 1) << @as(u2, @intCast(slot));
    }

    fn markRsagDone(st: *ProxyState, slot: usize, rgen: u32, mode: u32, bit: u4) void {
        st.activateRsagSlot(slot, rgen, mode);
        st.rsag_slot_done[slot] |= @as(u16, 1) << bit;
        if ((st.rsag_slot_done[slot] & st.rsag_slot_want[slot]) == st.rsag_slot_want[slot]) {
            st.rsag_active_mask &= ~(@as(u4, 1) << @as(u2, @intCast(slot)));
        }
    }
};

pub const Gather = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    lib: platform.DynLib,
    api: verbs.Api,
    rank: u8,
    world: u8,
    hcas: [verbs.max_hcas]Hca = @splat(.{}),
    n_hca: u32 = 0,
    layout: Layout,
    region: memory.HostBuffer,
    region_dev: abi.DevicePtr,
    counters: memory.DeviceBuffer,
    module: Module,
    f: Function,
    f_ar_bf16: Function,
    f_ar_bf16_stage: Function,
    f_ar_bf16_wait_reduce: Function,
    f_ar_f32_bf16: Function,
    f_rsag_bf16: Function,
    f_rsag_bf16_stage: Function,
    f_rsag_bf16_wait_reduce: Function,
    f_rsag_f32_bf16: Function,
    f_ar_cm_nq1: Function,
    f_ar_cm_nq3: Function,
    f_rs_halo_stage: Function,
    f_rs_halo_wait_reduce: Function,
    f_ag_bytes: Function,
    f_ag_rows: Function,
    f_ag_bytes_stage: Function,
    f_ag_bytes_wait_gather: Function,
    f_ag_xq_stage: Function,
    f_ag_xq_wait_unpack: Function,
    f_rs_direct_doorbell: Function,
    f_rs_band_wait_reduce: Function,
    rsag_enabled: bool = false,
    max_bytes: usize,
    peer_addr: [max_peers]u64 = @splat(0), // by peerIndex
    peer_rkey: [max_peers][verbs.max_hcas]u32 = @splat(@splat(0)), // by peerIndex, then stripe
    plan: roce_pairs.Plan = .{}, // the HCA pair under each stripe to each peer, one rule on every rank (roce_pairs.zig)
    ring: ?roce_pairs.Ring = null, // non-null on a 4-node switchless ring (2-hop zero-copy relay for `far`)
    last_seq: u32 = 0,
    running: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    err: [256]u8 = @splat(0),
    gathers: u64 = 0,
    // Host-only RoCE control mailbox (follow.zig <= 384 B control envelopes, zero GPU sync):
    mbox_tx_seq: std.atomic.Value(u64) = .init(0), // rank 0 main -> proxy
    mbox_tx_done: std.atomic.Value(u64) = .init(0), // rank 0 proxy -> main
    mbox_relay_done: std.atomic.Value(u64) = .init(0), // ring relay rank (rg.ccw == 0) proxy -> main
    mbox_ack_tx: std.atomic.Value(u64) = .init(0), // follower main -> proxy
    mbox_ack_done: std.atomic.Value(u64) = .init(0), // follower proxy -> main (own ACK posted)
    mbox_ack_relay_done: std.atomic.Value(u64) = .init(0), // ring ACK relay rank (rg.cw == 0) proxy -> main
    mbox_flush_req: std.atomic.Value(u64) = .init(0), // main -> proxy: request CQ drain of all outstanding WRs
    mbox_flush_ack: std.atomic.Value(u64) = .init(0), // proxy -> main: CQ drain completed with 0 outstanding WRs
    mbox_next_tx: u64 = 0, // rank 0 main thread only
    mbox_min_acked: u64 = 0, // rank 0 main thread only
    mbox_rx_seq: u64 = 0, // follower main thread only

    /// Arguments for the spin-hiding fused RoCE-allreduce + conv + AttnRes mix kernel (r in 1..8, C == 4608, nb <= 8).
    /// Layout matches `RoceConvMixArgs` in `zig/kernels/cuda/roce_gather.cu` byte-for-byte.
    pub const ConvMixArgs = extern struct {
        ar_in: u64,
        blocks_base: u64,
        bx: u64,
        resid: u64,
        conv_state: u64,
        conv_w: u64,
        conv_hist: u64,
        conv_segs: u64,
        mix_query: u64,
        mix_norm0: u64,
        mix_norm1: u64,
        mix_norm2: u64,
        mix_out: u64,
        nb_before: i32,
        boundary: i32,
        mode: i32,
        eps: f32,
        rows: i32 = 1,
        n_streams: i32 = 1,
    };
    pub const conv_mix_smem_bytes: u32 = 96048;

    /// Arguments for Half-BW MoE input AG(Xq + Xsc + pick + wts) in global row order.
    /// Layout matches `RoceAgXqArgs` in `zig/kernels/cuda/roce_gather.cu` byte-for-byte.
    pub const AgXqArgs = extern struct {
        xq_in: u64,
        xsc_in: u64,
        pick_in: u64,
        wts_in: u64,
        xq_out: u64,
        xsc_out: u64,
        pick_out: u64,
        wts_out: u64,
        row_packs: i32,
        m_sub_sp: i32,
        sl_start: i32,
        n_total: i32,
    };

    pub const TopoReport = struct {
        ring: bool = false,
        direct_confirmed: bool = false,
    };

    /// Every rank's exchange, or null on every rank (a rank with no RDMA path to a peer fails the probe).
    /// Populates `topo_out` from exchanged HCA GIDs even when TF_ROCE=0 or RoCE init fails; unknown topologies
    /// leave `direct_confirmed = false` so `world >= 4` callers fail closed to ring-safe collectives.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, group: *const tp_group.Group, s: Stream, want: bool, max_bytes: usize, topo_out: *TopoReport) !?*Gather {
        topo_out.* = .{};
        if (group.world < 2) return error.PeerRefused;
        if (group.world > max_world) {
            std.log.err("RoCE all-gather: {d} ranks; this path carries at most {d}", .{ group.world, max_world });
            return error.PeerRefused;
        }
        const g = try gpa.create(Gather);
        var mine: Blob = std.mem.zeroes(Blob);
        const ok = want and blk: {
            g.setup(gpa, io, d, @intCast(group.rank), @intCast(group.world), max_bytes) catch |e| {
                std.log.warn("RoCE all-gather: {s} ({s}); NCCL carries every gather", .{ @errorName(e), std.mem.sliceTo(&g.err, 0) });
                break :blk false;
            };
            break :blk true;
        };
        if (ok) {
            g.blob(&mine);
        } else if (group.world >= 4) {
            // Probe physical HCA IPv4 GIDs from sysfs so topology is checked even when TF_ROCE=0
            // or RoCE setup fails; if probing returns 0, `direct_confirmed` stays false (fail closed).
            mine.n_hca = verbs.probeGids(io, gpa, &mine.gid);
        }
        var blobs: [max_world]Blob = undefined;
        const all = exchange(Blob, group, d, s, mine, &blobs) catch |e| {
            if (ok) g.teardown();
            gpa.destroy(g);
            return e;
        };
        if (group.world >= 4) {
            const topo = roce_pairs.topology(all, group.rank);
            topo_out.ring = topo.ring != null;
            topo_out.direct_confirmed = topo.direct_confirmed;
        }
        var every = ok;
        var all_rsag = ok;
        var caps: [max_world]u64 = undefined;
        for (all, 0..) |b, r| {
            if (b.ok == 0 or b.n_hca != mine.n_hca or b.slot_bytes != mine.slot_bytes) every = false;
            if ((b.ok & 2) == 0) all_rsag = false;
            caps[r] = b.max_bytes;
        }
        if (!every) {
            if (ok) g.teardown();
            gpa.destroy(g);
            return null;
        }
        g.max_bytes = agreedCap(caps[0..group.world]); // one cap for fits on every rank
        const connected = blk: {
            g.connect(all) catch |e| {
                std.log.warn("RoCE all-gather: {s} ({s}); NCCL carries every gather", .{ @errorName(e), std.mem.sliceTo(&g.err, 0) });
                break :blk false;
            };
            break :blk true;
        };
        g.rsag_enabled = all_rsag and g.world == 4 and g.ring != null;
        // every rank's queue pairs are ready to receive before any rank's probe write leaves
        var words: [max_world]u32 = undefined;
        const ready = exchange(u32, group, d, s, @intFromBool(connected), &words) catch |e| {
            g.teardown();
            gpa.destroy(g);
            return e;
        };
        if (!connected or std.mem.indexOfScalar(u32, ready, 0) != null) {
            g.teardown();
            gpa.destroy(g);
            return null;
        }
        // the connect probe: a token to every peer on every HCA, our writes completed and every peer's token in
        const reached: u32 = blk: {
            g.probe() catch |e| {
                std.log.err("RoCE all-gather: {s} ({s})", .{ @errorName(e), std.mem.sliceTo(&g.err, 0) });
                break :blk 0;
            };
            break :blk 1;
        };
        const verdicts = exchange(u32, group, d, s, reached, &words) catch |e| {
            g.teardown();
            gpa.destroy(g);
            return e;
        };
        if (std.mem.indexOfScalar(u32, verdicts, 0)) |r| { // every rank or none, as for every other failure above
            g.teardown();
            gpa.destroy(g);
            std.log.warn("RoCE all-gather: rank {d} has no RDMA path to every other rank (its log names the peer and the HCA); NCCL carries every gather. Every rank must reach every other: on a switch or a cable the same HCA index, on a switchless mesh the HCA on each peer's /24 (TF_ROCE_HCA naming one function a port); a ring of four has none. TF_ROCE=0 keeps this quiet", .{r});
            return null;
        }
        g.startProxy() catch |e| {
            g.teardown();
            gpa.destroy(g);
            return e;
        };
        if (g.ring) |rg| {
            std.log.info("RoCE all-gather (switchless ring): {d} ranks, {d} HCA(s), {d} stripe(s) a peer, cw={d} ccw={d} far={d}, shards up to {d} KiB by 2-hop RDMA writes, rsag={s}", .{ g.world, g.n_hca, g.plan.stripes, rg.cw, rg.ccw, rg.far, g.max_bytes >> 10, if (g.rsag_enabled) "on" else "off" });
        } else {
            // Direct all-to-all RDMA probe succeeded on every rank without ring relay.
            topo_out.direct_confirmed = true;
            std.log.info("RoCE all-gather: {d} ranks, {d} HCA(s), {d} stripe(s) a peer, shards up to {d} KiB by RDMA writes", .{ g.world, g.n_hca, g.plan.stripes, g.max_bytes >> 10 });
        }
        return g;
    }

    fn fail(g: *Gather, comptime fmt: []const u8, args: anytype) void {
        _ = std.fmt.bufPrint(g.err[0 .. g.err.len - 1], fmt, args) catch {};
    }

    fn setup(g: *Gather, gpa: std.mem.Allocator, io: std.Io, d: *const Driver, rank: u8, world: u8, max_bytes: usize) !void {
        const rsag_want = platform.environment.read(bool, "TF_ROCE_RSAG", true) catch true;
        g.* = .{ .gpa = gpa, .d = d, .lib = undefined, .api = undefined, .rank = rank, .world = world, .layout = .of(max_bytes, world), .region = undefined, .region_dev = 0, .counters = undefined, .module = undefined, .f = undefined, .f_ar_bf16 = undefined, .f_ar_bf16_stage = undefined, .f_ar_bf16_wait_reduce = undefined, .f_ar_f32_bf16 = undefined, .f_rsag_bf16 = undefined, .f_rsag_bf16_stage = undefined, .f_rsag_bf16_wait_reduce = undefined, .f_rsag_f32_bf16 = undefined, .f_ar_cm_nq1 = undefined, .f_ar_cm_nq3 = undefined, .f_rs_halo_stage = undefined, .f_rs_halo_wait_reduce = undefined, .f_ag_bytes = undefined, .f_ag_rows = undefined, .f_ag_bytes_stage = undefined, .f_ag_bytes_wait_gather = undefined, .f_ag_xq_stage = undefined, .f_ag_xq_wait_unpack = undefined, .f_rs_direct_doorbell = undefined, .f_rs_band_wait_reduce = undefined, .rsag_enabled = rsag_want and world == 4, .max_bytes = max_bytes };
        g.lib = platform.DynLib.open("libibverbs.so.1") catch return platform.optional_libraries.unavailable(.verbs);
        errdefer g.lib.close();
        const info = @typeInfo(verbs.Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(g.api, name) = g.lib.lookup(T, name) orelse return @import("sys").optional_libraries.unavailable(.verbs);
        }
        var names: [verbs.max_hcas][64]u8 = undefined;
        var lens: [verbs.max_hcas]usize = undefined;
        g.n_hca = try verbs.resolveHcas(io, try verbs.hcaSetting(), &names, &lens);
        g.region = try memory.HostBuffer.allocMapped(d, g.layout.total);
        errdefer g.region.free();
        @memset(g.region.bytes, 0);
        g.region_dev = try g.region.device();
        g.counters = try memory.DeviceBuffer.alloc(d, 64 * 4);
        errdefer g.counters.free();
        const zeros: [64 * 4]u8 = @splat(0);
        try g.counters.upload(0, &zeros);
        g.module = try Module.load(d, kernels.roce_gather);
        errdefer g.module.unload();
        g.f = try g.module.function("roce_gather");
        g.f_ar_bf16 = try g.module.function("roce_allreduce_bf16");
        g.f_ar_bf16_stage = try g.module.function("roce_ar_bf16_stage");
        g.f_ar_bf16_wait_reduce = try g.module.function("roce_ar_bf16_wait_reduce");
        g.f_ar_f32_bf16 = try g.module.function("roce_allreduce_f32_to_bf16");
        g.f_rsag_bf16 = try g.module.function("roce_rsag_bf16");
        g.f_rsag_bf16_stage = try g.module.function("roce_rsag_bf16_stage");
        g.f_rsag_bf16_wait_reduce = try g.module.function("roce_rsag_bf16_wait_reduce");
        g.f_rsag_f32_bf16 = try g.module.function("roce_rsag_f32_to_bf16");
        g.f_ar_cm_nq1 = try g.module.function("roce_ar_conv_mix_c4608_nq1");
        try g.f_ar_cm_nq1.allowDynamicShared(conv_mix_smem_bytes);
        g.f_ar_cm_nq3 = try g.module.function("roce_ar_conv_mix_c4608_nq3");
        try g.f_ar_cm_nq3.allowDynamicShared(conv_mix_smem_bytes);
        g.f_rs_halo_stage = try g.module.function("roce_rs_bf16_halo_stage");
        g.f_rs_halo_wait_reduce = try g.module.function("roce_rs_bf16_halo_wait_reduce");
        g.f_ag_bytes = try g.module.function("roce_ag_bytes");
        g.f_ag_rows = try g.module.function("roce_ag_rows");
        g.f_ag_bytes_stage = try g.module.function("roce_ag_bytes_stage");
        g.f_ag_bytes_wait_gather = try g.module.function("roce_ag_bytes_wait_gather");
        g.f_ag_xq_stage = try g.module.function("roce_ag_xq_stage");
        g.f_ag_xq_wait_unpack = try g.module.function("roce_ag_xq_wait_unpack");
        g.f_rs_direct_doorbell = try g.module.function("roce_rs_direct_doorbell");
        g.f_rs_band_wait_reduce = try g.module.function("roce_rs_band_wait_reduce");
        errdefer g.closeHcas();
        for (0..g.n_hca) |h| try g.openHca(io, gpa, h, names[h][0..lens[h]]);
    }

    fn closeHcas(g: *Gather) void {
        for (&g.hcas) |*x| {
            for (x.qp) |maybe| if (maybe) |q| {
                _ = g.api.ibv_destroy_qp(q);
            };
            if (x.cq) |q| _ = g.api.ibv_destroy_cq(q);
            if (x.mr) |m| _ = g.api.ibv_dereg_mr(m);
            if (x.pd) |p| _ = g.api.ibv_dealloc_pd(p);
            if (x.ctx) |c| _ = g.api.ibv_close_device(c);
            x.* = .{};
        }
    }

    fn openHca(g: *Gather, io: std.Io, gpa: std.mem.Allocator, h: usize, name: []const u8) !void {
        const a = &g.api;
        var num: c_int = 0;
        const list = a.ibv_get_device_list(&num) orelse return error.NoHca;
        defer a.ibv_free_device_list(list);
        var dev: ?*verbs.Device = null;
        for (0..@intCast(num)) |i| {
            const n = a.ibv_get_device_name(list[i].?) orelse continue;
            if (std.mem.eql(u8, std.mem.span(n), name)) dev = list[i];
        }
        const hca = &g.hcas[h];
        hca.ctx = a.ibv_open_device(dev orelse {
            g.fail("RDMA device {s} not found", .{name});
            return error.NoHca;
        }) orelse return error.HcaFailed;
        var port: verbs.PortAttr = std.mem.zeroes(verbs.PortAttr);
        if (a.ibv_query_port(hca.ctx.?, port_num, &port) != 0) return error.HcaFailed;
        if (std.mem.readInt(u32, port.bytes[0..4], .little) != verbs.port_active) {
            g.fail("{s} port 1 is not active", .{name});
            return error.NoHca;
        }
        hca.mtu = std.mem.readInt(u32, port.bytes[8..12], .little);
        hca.lid = std.mem.readInt(u16, port.bytes[34..36], .little);
        const gid_set = @import("sys").getenv("TF_ROCE_GID_INDEX") != null; // set: the index named, else the table searched
        hca.gid_index = try verbs.gidIndex(io, gpa, name, gid_set);
        if (a.ibv_query_gid(hca.ctx.?, port_num, hca.gid_index, &hca.gid) != 0) return error.HcaFailed;
        hca.pd = a.ibv_alloc_pd(hca.ctx.?) orelse return error.HcaFailed;
        hca.mr = a.ibv_reg_mr(hca.pd.?, g.region.bytes.ptr, g.region.bytes.len, verbs.access_local_write | verbs.access_remote_write) orelse {
            g.fail("{s}: registering the pinned region failed", .{name});
            return error.HcaFailed;
        };
        // one completion queue an HCA: post() keeps at most send_depth / 4 signalled chains (= send_depth / 2 WRs) outstanding
        hca.cq = a.ibv_create_cq(hca.ctx.?, send_depth, null, null, 0) orelse return error.HcaFailed;
        try g.createPeerQps(hca, name);
    }

    /// Create one RC QP per peer on `hca`, negotiating max_inline_data and failing cleanly if < 16 B.
    fn createPeerQps(g: *Gather, hca: *Hca, name: []const u8) !void {
        const a = &g.api;
        const inline_tries = [_]u32{ 512, 256, 64, min_inline_data };
        for (0..g.world - 1) |p| { // one RC queue pair a peer, every peer's writes on their own connection
            var created: ?*verbs.Qp = null;
            var actual_inline: u32 = 0;
            for (inline_tries) |want_inline| {
                var attr: verbs.QpInitAttr = .{ .send_cq = hca.cq, .recv_cq = hca.cq, .qp_type = verbs.qpt_rc, .cap = .{ .max_send_wr = send_depth, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = want_inline } };
                if (a.ibv_create_qp(hca.pd.?, &attr)) |q| {
                    created = q;
                    actual_inline = attr.cap.max_inline_data;
                    break;
                }
            }
            hca.qp[p] = created orelse return error.HcaFailed;
            if (actual_inline < min_inline_data) {
                g.fail("{s}: QP max_inline_data {d} < {d} required for inline flags/ACKs", .{ name, actual_inline, min_inline_data });
                return error.HcaFailed;
            }
            hca.max_inline = if (p == 0) actual_inline else @min(hca.max_inline, actual_inline);
            var init_attr: verbs.QpAttr = .{ .qp_state = verbs.qps_init, .port_num = port_num, .qp_access_flags = verbs.access_remote_write };
            if (a.ibv_modify_qp(hca.qp[p].?, &init_attr, verbs.qp_state | verbs.qp_pkey_index | verbs.qp_port | verbs.qp_access_flags) != 0) return error.HcaFailed;
        }
    }

    fn blob(g: *Gather, b: *Blob) void {
        b.ok = if (g.rsag_enabled) 3 else 1;
        b.n_hca = g.n_hca;
        b.slot_bytes = g.layout.slot_bytes;
        b.max_bytes = g.max_bytes;
        b.addr = @intFromPtr(g.region.bytes.ptr);
        for (0..g.n_hca) |h| {
            const x = &g.hcas[h];
            b.rkey[h] = x.mr.?.rkey;
            b.mtu[h] = x.mtu;
            b.lid[h] = x.lid;
            b.gid[h] = x.gid;
            for (0..g.world - 1) |p| b.qpn[h][p] = x.qp[p].?.qp_num;
        }
    }

    /// Every stripe's queue pair to its peer's (the one that peer opened toward this rank on its end of the pair).
    fn connect(g: *Gather, all: []const Blob) !void {
        const topo = roce_pairs.topology(all, g.rank);
        g.plan = topo.plan;
        g.ring = topo.ring;
        for (0..g.world) |r| if (r != g.rank) {
            const p = peerIndex(g.rank, r);
            const me = peerIndex(r, g.rank); // this rank's number in that peer's list
            const peer = &all[r];
            g.peer_addr[p] = peer.addr;
            const n_stripes = g.plan.pairs[r].n;
            for (g.plan.pairs[r].mine[0..n_stripes], g.plan.pairs[r].theirs[0..n_stripes], 0..) |h, t, s| {
                const x = &g.hcas[h];
                g.peer_rkey[p][s] = peer.rkey[t];
                var rtr: verbs.QpAttr = .{ .qp_state = verbs.qps_rtr, .path_mtu = @min(peer.mtu[t], x.mtu), .dest_qp_num = peer.qpn[t][me], .max_dest_rd_atomic = 1, .min_rnr_timer = 12, .ah_attr = .{ .is_global = 1, .dlid = peer.lid[t], .port_num = port_num, .grh = .{ .dgid = peer.gid[t], .sgid_index = @intCast(x.gid_index), .hop_limit = 64 } } };
                if (g.api.ibv_modify_qp(x.qp[p].?, &rtr, verbs.qp_state | verbs.qp_av | verbs.qp_path_mtu | verbs.qp_dest_qpn | verbs.qp_rq_psn | verbs.qp_max_dest_rd_atomic | verbs.qp_min_rnr_timer) != 0) {
                    g.fail("HCA {d}: the queue pair toward rank {d} refused RTR", .{ h, r });
                    return error.PeerRefused;
                }
                var rts: verbs.QpAttr = .{ .qp_state = verbs.qps_rts, .timeout = 14, .retry_cnt = 7, .rnr_retry = 7, .max_rd_atomic = 1 };
                if (g.api.ibv_modify_qp(x.qp[p].?, &rts, verbs.qp_state | verbs.qp_timeout | verbs.qp_retry_cnt | verbs.qp_rnr_retry | verbs.qp_sq_psn | verbs.qp_max_qp_rd_atomic) != 0) {
                    g.fail("HCA {d}: the queue pair toward rank {d} refused RTS", .{ h, r });
                    return error.PeerRefused;
                }
            }
        };
    }

    /// The connect probe: this rank's token written into each direct peer's ctrl on every stripe, then each completion.
    fn probe(g: *Gather) !void {
        const c = g.ctrl();
        var token: u32 = @as(u32, g.rank) + 1;
        for (0..g.world) |r| if (r != g.rank and g.plan.pairs[r].n > 0) {
            const p = peerIndex(g.rank, r);
            const me = peerIndex(r, g.rank);
            for (0..g.plan.pairs[r].n) |s| {
                const x = &g.hcas[g.plan.pairs[r].mine[s]];
                var sge: verbs.Sge = .{ .addr = @intFromPtr(&token), .length = 4, .lkey = 0 };
                var wr: verbs.SendWr = .{ .wr_id = r, .sg_list = &sge, .num_sge = 1, .opcode = verbs.wr_rdma_write, .send_flags = verbs.send_signaled | verbs.send_inline, .remote_addr = g.peer_addr[p] + g.layout.ctrl + 4 * (layout.c_probe + me * verbs.max_hcas + s), .rkey = g.peer_rkey[p][s] };
                var bad: ?*verbs.SendWr = null;
                const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[p].?, &wr, &bad);
                if (rc != 0) {
                    g.fail("ibv_post_send (probe to rank {d}): {d}", .{ r, rc });
                    return error.ProxyFailed;
                }
                x.outstanding += 1;
            }
        };
        var naps: u32 = 0;
        while (true) {
            var pending: u32 = 0;
            for (0..g.n_hca) |h| {
                g.drain(h) catch return error.PeerUnreachable; // g.err names the HCA and the write's rank (wr_id)
                pending += g.hcas[h].outstanding;
            }
            var missing: ?usize = null;
            var missing_hca: usize = 0;
            for (0..g.world) |r| if (r != g.rank and g.plan.pairs[r].n > 0) {
                const p = peerIndex(g.rank, r);
                for (0..g.plan.pairs[r].n) |s| if (@atomicLoad(u32, &c[layout.c_probe + p * verbs.max_hcas + s], .acquire) != r + 1) {
                    missing = r;
                    missing_hca = g.plan.pairs[r].mine[s];
                };
            };
            if (pending == 0 and missing == null) return;
            if (naps >= probe_naps) {
                if (missing) |r| g.fail("rank {d}: no token from rank {d} on HCA {d} after about 5 s (no RDMA path between them?)", .{ g.rank, r, missing_hca }) else g.fail("rank {d}: {d} probe write(s) never completed", .{ g.rank, pending });
                return error.PeerUnreachable;
            }
            nap.pause();
            naps += 1;
        }
    }

    fn startProxy(g: *Gather) !void {
        g.running.store(true, .release);
        g.thread = try std.Thread.spawn(.{}, proxy, .{g});
    }

    fn ctrl(g: *Gather) [*]u32 {
        return @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.ctrl));
    }

    fn mboxAckPtr(g: *Gather, rank: usize) *u64 {
        return @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.mboxAckAt(rank)));
    }

    fn drain(g: *Gather, h: usize) !void {
        const x = &g.hcas[h];
        if (x.outstanding == 0) return;
        var wc: [32]verbs.Wc = undefined;
        while (x.outstanding > 0) {
            const n = verbs.opsCall(verbs.PollCq, x.ctx.?, verbs.ops_poll_cq)(x.cq.?, wc.len, &wc);
            if (n < 0) return error.ProxyFailed;
            if (n == 0) break;
            for (wc[0..@intCast(n)]) |w| {
                if (w.status != 0) {
                    const why = g.api.ibv_wc_status_str(w.status) orelse "?";
                    g.fail("RDMA write on HCA {d} to rank {d} failed: {s} (vendor 0x{x}, seq {d})", .{ h, w.wr_id, std.mem.span(why), w.vendor_err, g.last_seq });
                    return error.ProxyFailed;
                }
                x.outstanding -= 1;
            }
            if (n < wc.len) break;
        }
    }

    fn drainAll(g: *Gather) !void {
        for (0..g.n_hca) |h| {
            if (g.hcas[h].outstanding > 0) try g.drain(h);
        }
    }

    /// One sequence's shard to every direct peer: single full-width stripe for <= 16 KiB, else striped across rails.
    /// Does not immediately poll CQs (lazy batched CQ draining runs in proxyStep). Returns count of WRs posted.
    fn post(g: *Gather, seq: u32, nbytes: u32) !u32 {
        if (nbytes == 0 or nbytes % 16 != 0 or nbytes > g.layout.slot_bytes) {
            g.fail("bad shard size {d} at seq {d}", .{ nbytes, seq });
            return error.ProxyFailed;
        }
        const slot: usize = seq & (slots - 1);
        const peers: u32 = @as(u32, g.world) - 1;
        const base = @intFromPtr(g.region.bytes.ptr);
        const packs = nbytes / 16;
        const eff_stripes = layout.effectiveStripes(g.plan.stripes, nbytes);
        const flag_payload: [3]u32 = .{ seq, nbytes, seq };
        var offset: u64 = 0;
        var posted: u32 = 0;
        for (0..eff_stripes) |s| {
            for (0..g.n_hca) |h| if (roce_pairs.uses(&g.plan, s, h)) while (g.hcas[h].outstanding + peers > send_depth / 4) {
                try g.drain(h);
                if (!g.running.load(.monotonic)) return error.ProxyFailed;
            };
            var n = packs / eff_stripes;
            if (s < packs % eff_stripes) n += 1;
            const bytes: u32 = n * 16;
            for (0..g.world) |r| if (r != g.rank and s < g.plan.pairs[r].n) {
                const p = peerIndex(g.rank, r);
                const me = peerIndex(r, g.rank);
                const x = &g.hcas[g.plan.pairs[r].mine[s]];
                std.debug.assert(x.max_inline >= 12);
                const data_inline: u32 = if (bytes <= x.max_inline) verbs.send_inline else 0;
                var flag_sge: verbs.Sge = .{ .addr = @intFromPtr(&flag_payload), .length = 12, .lkey = 0 };
                var flag: verbs.SendWr = .{ .wr_id = r, .sg_list = &flag_sge, .num_sge = 1, .opcode = verbs.wr_rdma_write, .send_flags = verbs.send_signaled | verbs.send_inline, .remote_addr = g.peer_addr[p] + g.layout.flagAt(slot, me, s, g.plan.stripes), .rkey = g.peer_rkey[p][s] };
                var data_sge: verbs.Sge = .{ .addr = base + g.layout.send + slot * g.layout.slot_bytes + offset, .length = bytes, .lkey = x.mr.?.lkey };
                var data: verbs.SendWr = .{ .wr_id = r, .next = &flag, .sg_list = &data_sge, .num_sge = 1, .opcode = verbs.wr_rdma_write, .send_flags = data_inline, .remote_addr = g.peer_addr[p] + g.layout.recvAt(slot, me) + offset, .rkey = g.peer_rkey[p][s] };
                var bad: ?*verbs.SendWr = null;
                const first: *verbs.SendWr = if (bytes != 0) &data else &flag;
                const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[p].?, first, &bad);
                if (rc != 0) {
                    g.fail("ibv_post_send (to rank {d}): {d}", .{ r, rc });
                    return error.ProxyFailed;
                }
                x.outstanding += 1;
                posted += 1;
            };
            offset += bytes;
        }
        return posted;
    }

    /// Zero-copy relay of stripe `st` of `src`'s shard (already landed in our recv slot) to `dst` (where `src` is `dst`'s far peer).
    /// Handles both single-stripe (<= 16 KiB, st == 0) and dual-stripe (> 16 KiB) layouts without immediate CQ polling.
    fn postRelay(g: *Gather, seq: u32, nbytes: u32, src: u8, dst: u8, st: usize) !void {
        if (nbytes == 0 or nbytes % 16 != 0 or nbytes > g.layout.slot_bytes) {
            g.fail("bad relay shard size {d} at seq {d} from rank {d}", .{ nbytes, seq, src });
            return error.ProxyFailed;
        }
        const eff_stripes = layout.effectiveStripes(g.plan.stripes, nbytes);
        if (st >= eff_stripes) {
            g.fail("unexpected relay stripe {d} for {d}B (eff_stripes={d}) at seq {d}", .{ st, nbytes, eff_stripes, seq });
            return error.ProxyFailed;
        }
        const slot: usize = seq & (slots - 1);
        const dst_p = peerIndex(g.rank, dst);
        const src_p = peerIndex(g.rank, src);
        const src_at_dst = peerIndex(dst, src);
        const h = g.plan.pairs[dst].mine[st];
        const x = &g.hcas[h];
        while (x.outstanding + 2 > send_depth / 4) {
            try g.drain(h);
            if (!g.running.load(.monotonic)) return error.ProxyFailed;
        }
        const packs = nbytes / 16;
        const base_packs = packs / eff_stripes;
        const rem = packs % eff_stripes;
        const n = base_packs + @intFromBool(st < rem);
        const bytes: u32 = n * 16;
        const offset: u64 = (@as(u64, st) * base_packs + @min(@as(u64, st), rem)) * 16;
        const base = @intFromPtr(g.region.bytes.ptr);
        const flag_payload: [3]u32 = .{ seq, nbytes, seq };
        std.debug.assert(x.max_inline >= 12);
        const data_inline: u32 = if (bytes <= x.max_inline) verbs.send_inline else 0;
        var flag_sge: verbs.Sge = .{ .addr = @intFromPtr(&flag_payload), .length = 12, .lkey = 0 };
        var flag: verbs.SendWr = .{
            .wr_id = dst,
            .sg_list = &flag_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = verbs.send_signaled | verbs.send_inline,
            .remote_addr = g.peer_addr[dst_p] + g.layout.flagAt(slot, src_at_dst, st, g.plan.stripes),
            .rkey = g.peer_rkey[dst_p][st],
        };
        var data_sge: verbs.Sge = .{
            .addr = base + g.layout.recvAt(slot, src_p) + offset,
            .length = bytes,
            .lkey = x.mr.?.lkey,
        };
        var data: verbs.SendWr = .{
            .wr_id = dst,
            .next = &flag,
            .sg_list = &data_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = data_inline,
            .remote_addr = g.peer_addr[dst_p] + g.layout.recvAt(slot, src_at_dst) + offset,
            .rkey = g.peer_rkey[dst_p][st],
        };
        var bad: ?*verbs.SendWr = null;
        const first: *verbs.SendWr = if (bytes != 0) &data else &flag;
        const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[dst_p].?, first, &bad);
        if (rc != 0) {
            g.fail("ibv_post_send (relay rank {d} -> rank {d} stripe {d}): {d}", .{ src, dst, st, rc });
            return error.ProxyFailed;
        }
        x.outstanding += 1;
    }

    /// Which link stripe carries RS+AG CCW traffic: stripe 1 on dual-rail rings (4 HCAs, 100% unidirectional per HCA,
    /// balancing both PCIe Gen5 x4 rails), else stripe 0 on single-rail rings (2 HCAs).
    fn rsagCcwStripe(g: *const Gather) usize {
        return if (g.plan.stripes >= 2) 1 else 0;
    }

    /// Post a 2-stage (4-WR) RC RDMA WRITE chain on one neighbor QP:
    /// [data1 -> flag1(16B inline, unsignaled) -> data2 -> flag2(16B inline, signaled)] in a single doorbell & CQE.
    fn postRsagTwoStage(
        g: *Gather,
        dst: u8,
        st: usize,
        src1: u64,
        dst1: u64,
        len1: u32,
        flag1_off: usize,
        src2: u64,
        dst2: u64,
        len2: u32,
        flag2_off: usize,
        flag_payload: *const [4]u32,
    ) !void {
        const dst_p = peerIndex(g.rank, dst);
        const h = g.plan.pairs[dst].mine[st];
        const x = &g.hcas[h];
        // Each chain holds up to 4 WRs; capping signaled chains at send_depth / 8 (= 32) bounds SQ occupancy <= 50%.
        while (x.outstanding + 2 > send_depth / 8) {
            try g.drain(h);
            if (!g.running.load(.monotonic)) return error.ProxyFailed;
        }
        std.debug.assert(x.max_inline >= 16);
        const rkey = g.peer_rkey[dst_p][st];
        const lkey = x.mr.?.lkey;
        const rbase = g.peer_addr[dst_p];

        var f2_sge: verbs.Sge = .{ .addr = @intFromPtr(flag_payload), .length = 16, .lkey = 0 };
        var f2_wr: verbs.SendWr = .{
            .wr_id = dst,
            .sg_list = &f2_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = verbs.send_signaled | verbs.send_inline,
            .remote_addr = rbase + flag2_off,
            .rkey = rkey,
        };
        var d2_sge: verbs.Sge = .{ .addr = src2, .length = len2, .lkey = lkey };
        var d2_wr: verbs.SendWr = .{
            .wr_id = dst,
            .next = &f2_wr,
            .sg_list = &d2_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = if (len2 <= x.max_inline) verbs.send_inline else 0,
            .remote_addr = rbase + dst2,
            .rkey = rkey,
        };
        var f1_sge: verbs.Sge = .{ .addr = @intFromPtr(flag_payload), .length = 16, .lkey = 0 };
        var f1_wr: verbs.SendWr = .{
            .wr_id = dst,
            .next = &d2_wr,
            .sg_list = &f1_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = verbs.send_inline,
            .remote_addr = rbase + flag1_off,
            .rkey = rkey,
        };
        var d1_sge: verbs.Sge = .{ .addr = src1, .length = len1, .lkey = lkey };
        var d1_wr: verbs.SendWr = .{
            .wr_id = dst,
            .next = &f1_wr,
            .sg_list = &d1_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = if (len1 <= x.max_inline) verbs.send_inline else 0,
            .remote_addr = rbase + dst1,
            .rkey = rkey,
        };
        var bad: ?*verbs.SendWr = null;
        const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[dst_p].?, &d1_wr, &bad);
        if (rc != 0) {
            g.fail("ibv_post_send (RS+AG to rank {d} st {d}): {d}", .{ dst, st, rc });
            return error.ProxyFailed;
        }
        x.outstanding += 1;
    }

    /// RS+AG Phase 1 local TX for `chunk` (0 or 1): posts transit half (0.125*N_c) FIRST so hop-2 relay overlaps
    /// directly behind the neighbor's direct quarter (0.25*N_c) with zero NIC pipeline bubble. Total local TX = 0.75*N_c.
    fn postRsagP1(g: *Gather, seq: u32, nbytes: u32, rgen: u32, chunk: usize) !u32 {
        const rg = g.ring orelse {
            g.fail("RS+AG requested without ring topology at seq {d}", .{seq});
            return error.ProxyFailed;
        };
        if (nbytes < 256 or nbytes % 128 != 0 or nbytes > g.layout.slot_bytes or rgen == 0) {
            g.fail("bad RS+AG P1 shard size {d} (rgen {d}) at seq {d}", .{ nbytes, rgen, seq });
            return error.ProxyFailed;
        }
        const slot: usize = seq & (slots - 1);
        const ch = layout.rsagChunk(nbytes, chunk);
        const base = @intFromPtr(g.region.bytes.ptr);
        const send_c = base + g.layout.send + slot * g.layout.slot_bytes + ch.base;
        const flag_payload: [4]u32 = .{ seq, nbytes | layout.rsag_mode_rsag, rgen, seq };
        const me_at_cw = peerIndex(rg.cw, g.rank);
        const me_at_ccw = peerIndex(rg.ccw, g.rank);
        const half_u32: u32 = @intCast(ch.half);
        const quarter_u32: u32 = @intCast(ch.quarter);

        // CW (stripe 0): S[far]_hi -> cw transit [Q..Q+H), then S[cw] -> cw direct [0..Q)
        try g.postRsagTwoStage(
            rg.cw,
            0,
            send_c + @as(usize, rg.far) * ch.quarter,
            g.layout.recvAt(slot, me_at_cw) + ch.base + ch.quarter,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_transit_cw),
            send_c + @as(usize, rg.cw) * ch.quarter,
            g.layout.recvAt(slot, me_at_cw) + ch.base,
            quarter_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_direct_cw),
            &flag_payload,
        );
        // CCW (stripe 1 on dual-rail): S[far]_lo -> ccw transit [Q+H..2Q), then S[ccw] -> ccw direct [0..Q)
        try g.postRsagTwoStage(
            rg.ccw,
            g.rsagCcwStripe(),
            send_c + @as(usize, rg.far) * ch.quarter + ch.half,
            g.layout.recvAt(slot, me_at_ccw) + ch.base + ch.quarter + ch.half,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_transit_ccw),
            send_c + @as(usize, rg.ccw) * ch.quarter,
            g.layout.recvAt(slot, me_at_ccw) + ch.base,
            quarter_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_direct_ccw),
            &flag_payload,
        );
        return 2;
    }

    /// RS+AG Phase 2 local TX for `chunk` (0 or 1): broadcasts own reduced quarter S[rank] (0.25*N_c) in both
    /// directions, sending the relayed half FIRST (hi on CW, lo on CCW) so hop-2 relay hides behind the 2nd half.
    /// Total local TX = 0.50*N_c (0.25*N_c CW + 0.25*N_c CCW).
    fn postRsagP2(g: *Gather, seq: u32, nbytes: u32, rgen: u32, chunk: usize) !u32 {
        const rg = g.ring orelse {
            g.fail("RS+AG P2 requested without ring topology at seq {d}", .{seq});
            return error.ProxyFailed;
        };
        if (nbytes < 256 or nbytes % 128 != 0 or nbytes > g.layout.slot_bytes or rgen == 0) {
            g.fail("bad RS+AG P2 shard size {d} (rgen {d}) at seq {d}", .{ nbytes, rgen, seq });
            return error.ProxyFailed;
        }
        const slot: usize = seq & (slots - 1);
        const ch = layout.rsagChunk(nbytes, chunk);
        const base = @intFromPtr(g.region.bytes.ptr);
        const own_c = base + g.layout.send + slot * g.layout.slot_bytes + ch.base + @as(usize, g.rank) * ch.quarter;
        const flag_payload: [4]u32 = .{ seq, nbytes | layout.rsag_mode_rsag, rgen, seq };
        const me_at_cw = peerIndex(rg.cw, g.rank);
        const me_at_ccw = peerIndex(rg.ccw, g.rank);
        const half_u32: u32 = @intCast(ch.half);

        // CW (stripe 0): S[rank]_hi -> cw [2Q..2Q+H) (keep + relay CW), then S[rank]_lo -> cw [2Q+H..3Q)
        try g.postRsagTwoStage(
            rg.cw,
            0,
            own_c,
            g.layout.recvAt(slot, me_at_cw) + ch.base + 2 * ch.quarter,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_transit_cw),
            own_c + ch.half,
            g.layout.recvAt(slot, me_at_cw) + ch.base + 2 * ch.quarter + ch.half,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_direct_cw),
            &flag_payload,
        );
        // CCW (stripe 1 on dual-rail): S[rank]_lo -> ccw [2Q+H..3Q) (keep + relay CCW), then S[rank]_hi -> ccw [2Q..2Q+H)
        try g.postRsagTwoStage(
            rg.ccw,
            g.rsagCcwStripe(),
            own_c + ch.half,
            g.layout.recvAt(slot, me_at_ccw) + ch.base + 2 * ch.quarter + ch.half,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_transit_ccw),
            own_c,
            g.layout.recvAt(slot, me_at_ccw) + ch.base + 2 * ch.quarter,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_direct_ccw),
            &flag_payload,
        );
        return 2;
    }

    /// Decoupled RS-only Phase 1 local TX for `chunk` (0 or 1): contiguous quarters Q = nbytes / 4 (0.50N/rail total).
    /// Posts transit half (0.125*N_c) FIRST into neighbor recv [Q + off .. Q + off + half) so hop-2 relay hides
    /// behind the neighbor's direct quarter (0.25*N_c) into [off .. off + len).
    fn postRsOnlyP1(g: *Gather, seq: u32, nbytes: u32, rgen: u32, chunk: usize) !u32 {
        const rg = g.ring orelse {
            g.fail("RS-only requested without ring topology at seq {d}", .{seq});
            return error.ProxyFailed;
        };
        if (nbytes < 256 or nbytes % 128 != 0 or nbytes > g.layout.slot_bytes or rgen == 0) {
            g.fail("bad RS-only P1 size {d} (rgen {d}) at seq {d}", .{ nbytes, rgen, seq });
            return error.ProxyFailed;
        }
        const slot: usize = seq & (slots - 1);
        const q_bytes: usize = nbytes / 4;
        const ch = layout.contigChunk(q_bytes, chunk);
        const base = @intFromPtr(g.region.bytes.ptr);
        const send_slot = base + g.layout.send + slot * g.layout.slot_bytes;
        const flag_payload: [4]u32 = .{ seq, nbytes | layout.rsag_mode_rs_only, rgen, seq };
        const me_at_cw = peerIndex(rg.cw, g.rank);
        const me_at_ccw = peerIndex(rg.ccw, g.rank);
        const half_u32: u32 = @intCast(ch.half);
        const len_u32: u32 = @intCast(ch.len);

        // CW (stripe 0): S[far]_lo -> cw transit [Q + off .. Q + off + half), then S[cw] -> cw direct [off .. off + len)
        try g.postRsagTwoStage(
            rg.cw,
            0,
            send_slot + @as(usize, rg.far) * q_bytes + ch.off,
            g.layout.recvAt(slot, me_at_cw) + q_bytes + ch.off,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_transit_cw),
            send_slot + @as(usize, rg.cw) * q_bytes + ch.off,
            g.layout.recvAt(slot, me_at_cw) + ch.off,
            len_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_direct_cw),
            &flag_payload,
        );
        // CCW (stripe 1 on dual-rail): S[far]_hi -> ccw transit [Q + off + half .. Q + off + len), then S[ccw] -> ccw direct [off .. off + len)
        try g.postRsagTwoStage(
            rg.ccw,
            g.rsagCcwStripe(),
            send_slot + @as(usize, rg.far) * q_bytes + ch.off + ch.half,
            g.layout.recvAt(slot, me_at_ccw) + q_bytes + ch.off + ch.half,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_transit_ccw),
            send_slot + @as(usize, rg.ccw) * q_bytes + ch.off,
            g.layout.recvAt(slot, me_at_ccw) + ch.off,
            len_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p1_direct_ccw),
            &flag_payload,
        );
        return 2;
    }

    /// Decoupled AG-only Phase 2 local TX for `chunk` (0 or 1): broadcasts own contiguous shard (`shard_bytes`)
    /// in both directions, sending the relayed half FIRST so hop-2 relay hides behind the 2nd half (0.375N/rail total).
    fn postAgOnlyP2(g: *Gather, seq: u32, shard_bytes: u32, rgen: u32, chunk: usize) !u32 {
        const rg = g.ring orelse {
            g.fail("AG-only requested without ring topology at seq {d}", .{seq});
            return error.ProxyFailed;
        };
        if (shard_bytes < 64 or shard_bytes % 32 != 0 or shard_bytes > g.layout.slot_bytes or rgen == 0) {
            g.fail("bad AG-only P2 shard size {d} (rgen {d}) at seq {d}", .{ shard_bytes, rgen, seq });
            return error.ProxyFailed;
        }
        const slot: usize = seq & (slots - 1);
        const ch = layout.contigChunk(shard_bytes, chunk);
        const base = @intFromPtr(g.region.bytes.ptr);
        const own_c = base + g.layout.send + slot * g.layout.slot_bytes + ch.off;
        const flag_payload: [4]u32 = .{ seq, shard_bytes | layout.rsag_mode_ag_only, rgen, seq };
        const me_at_cw = peerIndex(rg.cw, g.rank);
        const me_at_ccw = peerIndex(rg.ccw, g.rank);
        const half_u32: u32 = @intCast(ch.half);

        // CW (stripe 0): own[off..+half) -> cw [off..+half) (keep + relay CW), then own[off+half..+len) -> cw [off+half..+len)
        try g.postRsagTwoStage(
            rg.cw,
            0,
            own_c,
            g.layout.recvAt(slot, me_at_cw) + ch.off,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_transit_cw),
            own_c + ch.half,
            g.layout.recvAt(slot, me_at_cw) + ch.off + ch.half,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_direct_cw),
            &flag_payload,
        );
        // CCW (stripe 1 on dual-rail): own[off+half..+len) -> ccw [off+half..+len) (keep + relay CCW), then own[off..+half) -> ccw [off..+half)
        try g.postRsagTwoStage(
            rg.ccw,
            g.rsagCcwStripe(),
            own_c + ch.half,
            g.layout.recvAt(slot, me_at_ccw) + ch.off + ch.half,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_transit_ccw),
            own_c,
            g.layout.recvAt(slot, me_at_ccw) + ch.off,
            half_u32,
            g.layout.rsagFlagAt(slot, chunk, layout.rf_p2_direct_ccw),
            &flag_payload,
        );
        return 2;
    }

    /// Zero-copy hop-2 relay for RS+AG, RS-only, and AG-only (`rk`: 0=P1_CW, 1=P1_CCW, 2=P2_CW, 3=P2_CCW).
    /// `word` is `nbytes | mode` from transit flag word [1].
    fn postRsagRelay(g: *Gather, seq: u32, word: u32, rgen: u32, chunk: usize, rk: usize) !void {
        const rg = g.ring orelse return error.ProxyFailed;
        const mode = word & layout.rsag_mode_mask;
        const nbytes = word & layout.rsag_nbytes_mask;
        const is_cw = (rk == 0 or rk == 2);
        const is_p2 = (rk >= 2);
        if (rgen == 0 or nbytes > g.layout.slot_bytes) {
            g.fail("bad RS+AG relay word 0x{x} (rgen {d}) at seq {d}", .{ word, rgen, seq });
            return error.ProxyFailed;
        }
        var half_bytes: usize = 0;
        var src_off: usize = 0;
        var dst_off: usize = 0;
        switch (mode) {
            layout.rsag_mode_rsag => {
                if (nbytes < 256 or nbytes % 128 != 0) {
                    g.fail("bad RS+AG relay size {d} at seq {d}", .{ nbytes, seq });
                    return error.ProxyFailed;
                }
                const ch = layout.rsagChunk(nbytes, chunk);
                half_bytes = ch.half;
                src_off = ch.base + if (!is_p2)
                    (if (is_cw) ch.quarter else ch.quarter + ch.half)
                else
                    (if (is_cw) 2 * ch.quarter else 2 * ch.quarter + ch.half);
                dst_off = ch.base + if (!is_p2)
                    (if (is_cw) 0 else ch.half)
                else
                    (if (is_cw) 2 * ch.quarter else 2 * ch.quarter + ch.half);
            },
            layout.rsag_mode_rs_only => {
                if (is_p2 or nbytes < 256 or nbytes % 128 != 0) {
                    g.fail("bad RS-only relay rk {d} size {d} at seq {d}", .{ rk, nbytes, seq });
                    return error.ProxyFailed;
                }
                const q_bytes: usize = nbytes / 4;
                const ch = layout.contigChunk(q_bytes, chunk);
                half_bytes = ch.half;
                src_off = q_bytes + ch.off + (if (is_cw) @as(usize, 0) else ch.half);
                dst_off = ch.off + (if (is_cw) @as(usize, 0) else ch.half);
            },
            layout.rsag_mode_ag_only => {
                if (!is_p2 or nbytes < 64 or nbytes % 32 != 0) {
                    g.fail("bad AG-only relay rk {d} size {d} at seq {d}", .{ rk, nbytes, seq });
                    return error.ProxyFailed;
                }
                const ch = layout.contigChunk(nbytes, chunk);
                half_bytes = ch.half;
                src_off = ch.off + (if (is_cw) @as(usize, 0) else ch.half);
                dst_off = src_off;
            },
            else => {
                g.fail("corrupt RS+AG relay mode 0x{x} at seq {d}", .{ word, seq });
                return error.ProxyFailed;
            },
        }
        const slot: usize = seq & (slots - 1);
        const src: u8 = if (is_cw) rg.ccw else rg.cw;
        const dst: u8 = if (is_cw) rg.cw else rg.ccw;
        const st: usize = if (is_cw) 0 else g.rsagCcwStripe();
        const src_p = peerIndex(g.rank, src);
        const dst_p = peerIndex(g.rank, dst);
        const src_at_dst = peerIndex(dst, src); // src is dst's far peer
        const h = g.plan.pairs[dst].mine[st];
        const x = &g.hcas[h];
        while (x.outstanding + 2 > send_depth / 8) {
            try g.drain(h);
            if (!g.running.load(.monotonic)) return error.ProxyFailed;
        }
        std.debug.assert(x.max_inline >= 16);
        const base = @intFromPtr(g.region.bytes.ptr);
        const flag_kind: usize = switch (rk) {
            0 => layout.rf_p1_relay_cw,
            1 => layout.rf_p1_relay_ccw,
            2 => layout.rf_p2_relay_cw,
            3 => layout.rf_p2_relay_ccw,
            else => unreachable,
        };
        const flag_payload: [4]u32 = .{ seq, word, rgen, seq };
        const half_u32: u32 = @intCast(half_bytes);
        var flag_sge: verbs.Sge = .{ .addr = @intFromPtr(&flag_payload), .length = 16, .lkey = 0 };
        var flag_wr: verbs.SendWr = .{
            .wr_id = dst,
            .sg_list = &flag_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = verbs.send_signaled | verbs.send_inline,
            .remote_addr = g.peer_addr[dst_p] + g.layout.rsagFlagAt(slot, chunk, flag_kind),
            .rkey = g.peer_rkey[dst_p][st],
        };
        var data_sge: verbs.Sge = .{
            .addr = base + g.layout.recvAt(slot, src_p) + src_off,
            .length = half_u32,
            .lkey = x.mr.?.lkey,
        };
        var data_wr: verbs.SendWr = .{
            .wr_id = dst,
            .next = &flag_wr,
            .sg_list = &data_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = if (half_u32 <= x.max_inline) verbs.send_inline else 0,
            .remote_addr = g.peer_addr[dst_p] + g.layout.recvAt(slot, src_at_dst) + dst_off,
            .rkey = g.peer_rkey[dst_p][st],
        };
        var bad: ?*verbs.SendWr = null;
        const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[dst_p].?, &data_wr, &bad);
        if (rc != 0) {
            g.fail("ibv_post_send (RS+AG relay rk {d} c {d} -> rank {d}): {d}", .{ rk, chunk, dst, rc });
            return error.ProxyFailed;
        }
        x.outstanding += 1;
    }

    fn serviceRsagDoorbell(g: *Gather, st: *ProxyState, c: [*]const u32, ctrl_base: usize, last_tags: *[slots]u32, phase: u8, chunk: usize, done_bit: u4) !bool {
        var did = false;
        for (0..slots) |slot| {
            if ((st.rsag_active_mask & (@as(u4, 1) << @as(u2, @intCast(slot)))) == 0) continue;
            const tag = @atomicLoad(u32, &c[ctrl_base + slot], .acquire);
            if (tag == 0 or tag == last_tags[slot]) continue;
            const tag_slot: usize = tag & (slots - 1);
            const rgen: u32 = tag >> 2;
            const slot_gen = @atomicLoad(u32, &c[layout.c_rsag_gen + slot], .acquire);
            const word = @atomicLoad(u32, &c[layout.c_nbytes + slot], .acquire);
            const s = @atomicLoad(u32, &c[layout.c_rsag_seq + slot], .acquire);
            const mode = word & layout.rsag_mode_mask;
            const mode_ok = if (phase == 1)
                (mode == layout.rsag_mode_rsag or mode == layout.rsag_mode_rs_only)
            else
                (mode == layout.rsag_mode_rsag or mode == layout.rsag_mode_ag_only);
            if (tag_slot != slot or rgen == 0 or slot_gen != rgen or !mode_ok or s == 0) {
                g.fail("corrupt RS+AG doorbell tag 0x{x} (slot {d}, gen {d}, word 0x{x}, seq {d})", .{ tag, slot, slot_gen, word, s });
                return error.ProxyFailed;
            }
            // Keep chunk-1 doorbells strictly ordered after their c_seq chunk-0 post (prevents early-relay activation from
            // firing AG-only P2(1) or RS/RS+AG P1(1) ahead of c_seq P2(0)/P1(0)).
            if (chunk == 1 and phase == 1) {
                if (st.rsag_slot_rgen[slot] != rgen or (st.rsag_slot_done[slot] & 1) == 0) continue;
            } else if (chunk == 1 and phase == 2 and mode == layout.rsag_mode_ag_only) {
                if (st.rsag_slot_rgen[slot] != rgen or (st.rsag_slot_done[slot] & (@as(u16, 1) << 2)) == 0) continue;
            }
            const nbytes = word & layout.rsag_nbytes_mask;
            const posted = if (phase == 1)
                (if (mode == layout.rsag_mode_rs_only) try g.postRsOnlyP1(s, nbytes, rgen, chunk) else try g.postRsagP1(s, nbytes, rgen, chunk))
            else
                (if (mode == layout.rsag_mode_ag_only) try g.postAgOnlyP2(s, nbytes, rgen, chunk) else try g.postRsagP2(s, nbytes, rgen, chunk));
            last_tags[slot] = tag;
            st.markRsagDone(slot, rgen, mode, done_bit);
            st.posted_since_drain += posted;
            did = true;
        }
        return did;
    }

    /// Rank 0 proxy: RDMA-write control mailbox slot `slot` to every direct peer (CW+CCW on ring, all peers on mesh)
    /// as a 2-WR RC chain: WR 1 writes [0..400) (head+len+payload), WR 2 commits the 8B inline tail at [400..408)
    /// strictly after WR 1 completes on the RC QP (1 doorbell, <= 2 SQ WRs, 1 CQE).
    fn postMboxTx(g: *Gather, slot: usize) !u32 {
        const base = @intFromPtr(g.region.bytes.ptr);
        const peers: u32 = @as(u32, g.world) - 1;
        var posted: u32 = 0;
        for (0..g.world) |r| if (r != g.rank and g.plan.pairs[r].n > 0) {
            const p = peerIndex(g.rank, r);
            const h = g.plan.pairs[r].mine[0];
            const x = &g.hcas[h];
            while (x.outstanding + peers > send_depth / 4) {
                try g.drain(h);
                if (!g.running.load(.monotonic)) return error.ProxyFailed;
            }
            std.debug.assert(x.max_inline >= 12);
            const src_base = base + g.layout.mboxTxAt(slot);
            const dst_base = g.peer_addr[p] + g.layout.mboxRxAt(slot);
            const body_inline: u32 = if (layout.mbox_tail_off <= x.max_inline) verbs.send_inline else 0;
            var tail_sge: verbs.Sge = .{ .addr = src_base + layout.mbox_tail_off, .length = 8, .lkey = x.mr.?.lkey };
            var tail_wr: verbs.SendWr = .{
                .wr_id = r,
                .sg_list = &tail_sge,
                .num_sge = 1,
                .opcode = verbs.wr_rdma_write,
                .send_flags = verbs.send_signaled | verbs.send_inline,
                .remote_addr = dst_base + layout.mbox_tail_off,
                .rkey = g.peer_rkey[p][0],
            };
            var body_sge: verbs.Sge = .{ .addr = src_base, .length = layout.mbox_tail_off, .lkey = x.mr.?.lkey };
            var body_wr: verbs.SendWr = .{
                .wr_id = r,
                .next = &tail_wr,
                .sg_list = &body_sge,
                .num_sge = 1,
                .opcode = verbs.wr_rdma_write,
                .send_flags = body_inline,
                .remote_addr = dst_base,
                .rkey = g.peer_rkey[p][0],
            };
            var bad: ?*verbs.SendWr = null;
            const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[p].?, &body_wr, &bad);
            if (rc != 0) {
                g.fail("ibv_post_send (mbox to rank {d}): {d}", .{ r, rc });
                return error.ProxyFailed;
            }
            x.outstanding += 1;
            posted += 1;
        };
        return posted;
    }

    /// Ring relay proxy (`rg.ccw == 0`): forward control mailbox slot `slot` from mbox_rx to `dst` (`rg.cw`)
    /// using the same 2-WR RC chain ([0..400) body -> [400..408) 8B inline tail commit).
    fn postMboxRelay(g: *Gather, slot: usize, dst: u8) !void {
        const base = @intFromPtr(g.region.bytes.ptr);
        const dst_p = peerIndex(g.rank, dst);
        const h = g.plan.pairs[dst].mine[0];
        const x = &g.hcas[h];
        while (x.outstanding + 2 > send_depth / 4) {
            try g.drain(h);
            if (!g.running.load(.monotonic)) return error.ProxyFailed;
        }
        std.debug.assert(x.max_inline >= 12);
        const src_base = base + g.layout.mboxRxAt(slot);
        const dst_base = g.peer_addr[dst_p] + g.layout.mboxRxAt(slot);
        const body_inline: u32 = if (layout.mbox_tail_off <= x.max_inline) verbs.send_inline else 0;
        var tail_sge: verbs.Sge = .{ .addr = src_base + layout.mbox_tail_off, .length = 8, .lkey = x.mr.?.lkey };
        var tail_wr: verbs.SendWr = .{
            .wr_id = dst,
            .sg_list = &tail_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = verbs.send_signaled | verbs.send_inline,
            .remote_addr = dst_base + layout.mbox_tail_off,
            .rkey = g.peer_rkey[dst_p][0],
        };
        var body_sge: verbs.Sge = .{ .addr = src_base, .length = layout.mbox_tail_off, .lkey = x.mr.?.lkey };
        var body_wr: verbs.SendWr = .{
            .wr_id = dst,
            .next = &tail_wr,
            .sg_list = &body_sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = body_inline,
            .remote_addr = dst_base,
            .rkey = g.peer_rkey[dst_p][0],
        };
        var bad: ?*verbs.SendWr = null;
        const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[dst_p].?, &body_wr, &bad);
        if (rc != 0) {
            g.fail("ibv_post_send (mbox relay to rank {d}): {d}", .{ dst, rc });
            return error.ProxyFailed;
        }
        x.outstanding += 1;
    }

    /// Follower proxy: send 8-byte inline credit ACK toward rank 0 (direct if neighbor/mesh, or via rg.cw if ring far rank).
    fn postMboxAck(g: *Gather, ack_seq: u64) !void {
        const dst: usize = if (g.ring) |rg| (if (rg.far == 0) rg.cw else 0) else 0;
        const dst_p = peerIndex(g.rank, dst);
        const h = g.plan.pairs[dst].mine[0];
        const x = &g.hcas[h];
        while (x.outstanding + 2 > send_depth / 4) {
            try g.drain(h);
            if (!g.running.load(.monotonic)) return error.ProxyFailed;
        }
        std.debug.assert(x.max_inline >= 12);
        @atomicStore(u64, g.mboxAckPtr(g.rank), ack_seq, .release);
        const base = @intFromPtr(g.region.bytes.ptr);
        var sge: verbs.Sge = .{ .addr = base + g.layout.mboxAckAt(g.rank), .length = 8, .lkey = x.mr.?.lkey };
        var wr: verbs.SendWr = .{
            .wr_id = dst,
            .sg_list = &sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = verbs.send_signaled | verbs.send_inline,
            .remote_addr = g.peer_addr[dst_p] + g.layout.mboxAckAt(g.rank),
            .rkey = g.peer_rkey[dst_p][0],
        };
        var bad: ?*verbs.SendWr = null;
        const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[dst_p].?, &wr, &bad);
        if (rc != 0) {
            g.fail("ibv_post_send (mbox ack to rank {d}): {d}", .{ dst, rc });
            return error.ProxyFailed;
        }
        x.outstanding += 1;
    }

    /// Ring ACK relay proxy (`rg.cw == 0`): forward far rank's 8-byte inline credit ACK to rank 0.
    fn postMboxAckRelay(g: *Gather, src_rank: usize) !void {
        const dst: usize = 0;
        const dst_p = peerIndex(g.rank, dst);
        const h = g.plan.pairs[dst].mine[0];
        const x = &g.hcas[h];
        while (x.outstanding + 2 > send_depth / 4) {
            try g.drain(h);
            if (!g.running.load(.monotonic)) return error.ProxyFailed;
        }
        std.debug.assert(x.max_inline >= 12);
        const base = @intFromPtr(g.region.bytes.ptr);
        var sge: verbs.Sge = .{ .addr = base + g.layout.mboxAckAt(src_rank), .length = 8, .lkey = x.mr.?.lkey };
        var wr: verbs.SendWr = .{
            .wr_id = dst,
            .sg_list = &sge,
            .num_sge = 1,
            .opcode = verbs.wr_rdma_write,
            .send_flags = verbs.send_signaled | verbs.send_inline,
            .remote_addr = g.peer_addr[dst_p] + g.layout.mboxAckAt(src_rank),
            .rkey = g.peer_rkey[dst_p][0],
        };
        var bad: ?*verbs.SendWr = null;
        const rc = verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[dst_p].?, &wr, &bad);
        if (rc != 0) {
            g.fail("ibv_post_send (mbox ack relay rank {d} -> 0): {d}", .{ src_rank, rc });
            return error.ProxyFailed;
        }
        x.outstanding += 1;
    }

    /// One iteration of the proxy hot loop:
    /// 1. Poll incoming 1-hop ring relays (RS+AG transit + stock stripes + control mailbox) FIRST for sub-us hop-2 forwarding.
    /// 2. Service local control mailbox TX / ACK / ACK-relay.
    /// 3. Poll RS+AG Phase-2 doorbells, primary GPU collective doorbell (c_seq), and RS+AG Phase-1 chunk-1 doorbell.
    /// 4. Lazily batch CQ drains every `cq_drain_batch` posted ops (with backpressure drain inside post* helpers).
    fn proxyStep(g: *Gather, st: *ProxyState) !bool {
        var did_work = false;

        // 1. Poll incoming ring relays FIRST so hop-2 forwards launch immediately before local work or CQ drains.
        if (g.ring) |rg| {
            // 1a. RS+AG / RS-only / AG-only hop-2 transit relays (4-cacheline fast probe when idle so <=16 KiB decode has near-zero overhead).
            if (g.rsag_enabled) {
                const transit_kinds = [4]usize{ layout.rf_p1_transit_cw, layout.rf_p1_transit_ccw, layout.rf_p2_transit_cw, layout.rf_p2_transit_ccw };
                if (st.rsag_active_mask == 0) {
                    const next_slot: usize = nextSeq(g.last_seq) & (slots - 1);
                    inline for (transit_kinds, 0..) |kind, rk| {
                        const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(next_slot, 0, kind)));
                        const f3 = @atomicLoad(u32, &fptr[3], .acquire);
                        if (f3 != 0) {
                            const f2 = @atomicLoad(u32, &fptr[2], .acquire);
                            const f1 = @atomicLoad(u32, &fptr[1], .acquire);
                            const f0 = @atomicLoad(u32, &fptr[0], .acquire);
                            if (f0 == f3 and f2 != 0 and f2 != st.rsag_relay_done[0][rk][next_slot]) {
                                st.activateRsagSlot(next_slot, f2, f1 & layout.rsag_mode_mask);
                            }
                        }
                    }
                }
                if (st.rsag_active_mask != 0) {
                    for (0..layout.rsag_chunks) |chunk| {
                        for (transit_kinds, 0..) |kind, rk| {
                            while (true) {
                                var best_seq: u32 = 0;
                                var best_rgen: u32 = 0;
                                var best_slot: usize = 0;
                                var best_word: u32 = 0;
                                var found = false;
                                for (0..slots) |slot| {
                                    const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot, chunk, kind)));
                                    // Strict reverse-order acquire loads against ascending PCIe TLP writes [0]->[1]->[2]->[3]:
                                    // guarantees f0 == f3 can never pair an old seq with a newly overwritten rgen/word.
                                    const f3 = @atomicLoad(u32, &fptr[3], .acquire);
                                    if (f3 == 0) continue;
                                    const f2 = @atomicLoad(u32, &fptr[2], .acquire);
                                    const f1 = @atomicLoad(u32, &fptr[1], .acquire);
                                    const f0 = @atomicLoad(u32, &fptr[0], .acquire);
                                    if (f0 != f3) continue;
                                    if (f2 == 0 or f2 == st.rsag_relay_done[chunk][rk][slot]) continue;
                                    if (!found or rgenBefore(f2, best_rgen)) {
                                        found = true;
                                        best_seq = f3;
                                        best_rgen = f2;
                                        best_slot = slot;
                                        best_word = f1;
                                    }
                                }
                                if (!found) break;
                                try g.postRsagRelay(best_seq, best_word, best_rgen, chunk, rk);
                                st.rsag_relay_done[chunk][rk][best_slot] = best_rgen;
                                st.markRsagDone(best_slot, best_rgen, best_word & layout.rsag_mode_mask, @intCast(4 + chunk * 4 + rk));
                                st.posted_since_drain += 1;
                                did_work = true;
                            }
                        }
                    }
                }
            }
            // 1b. Stock AG ring relays (stripes 0..stripes): unified 4-slot modular scan handles arbitrary interleaving
            // of single-stripe <=16 KiB decode, dual-stripe AG, and RS+AG seqs across 0xFFFFFFFF -> 1 wrap.
            var stripe: usize = 0;
            while (stripe < g.plan.stripes) : (stripe += 1) {
                const src: u8 = if (stripe % 2 == 0) rg.ccw else rg.cw;
                const dst: u8 = if (stripe % 2 == 0) rg.cw else rg.ccw;
                const src_p = peerIndex(g.rank, src);
                while (true) {
                    var best_seq: u32 = 0;
                    var best_slot: usize = 0;
                    var best_nbytes: u32 = 0;
                    var found = false;
                    for (0..slots) |slot| {
                        const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.flagAt(slot, src_p, stripe, g.plan.stripes)));
                        const f2 = @atomicLoad(u32, &fptr[2], .acquire);
                        if (f2 == 0 or f2 == st.relay_done[stripe][slot]) continue;
                        const f1 = @atomicLoad(u32, &fptr[1], .acquire);
                        const f0 = @atomicLoad(u32, &fptr[0], .acquire);
                        if (f0 != f2) continue;
                        if (!found or seqBefore(f2, best_seq)) {
                            found = true;
                            best_seq = f2;
                            best_slot = slot;
                            best_nbytes = f1;
                        }
                    }
                    if (!found) break;
                    try g.postRelay(best_seq, best_nbytes, src, dst, stripe);
                    st.relay_done[stripe][best_slot] = best_seq;
                    st.posted_since_drain += 1;
                    did_work = true;
                }
            }
            // 1c. Incoming control mailbox forward relay (only the rank whose ccw == 0 relays to cw == far).
            if (rg.ccw == 0) {
                while (true) {
                    const next_m = st.mbox_relay_seq + 1;
                    const slot: usize = @intCast(next_m & (layout.mbox_slots - 1));
                    const base = g.region.bytes.ptr + g.layout.mboxRxAt(slot);
                    const head_p: *const u64 = @ptrCast(@alignCast(base));
                    const tail_p: *const u64 = @ptrCast(@alignCast(base + layout.mbox_tail_off));
                    if (@atomicLoad(u64, tail_p, .acquire) != next_m) break;
                    if (@atomicLoad(u64, head_p, .acquire) != next_m) break;
                    try g.postMboxRelay(slot, rg.cw);
                    st.mbox_relay_seq = next_m;
                    g.mbox_relay_done.store(next_m, .release);
                    st.posted_since_drain += 1;
                    did_work = true;
                }
            }
        }

        // 2. Host-only control mailbox TX (rank 0) and credit ACKs / ACK relay (followers).
        if (g.rank == 0) {
            const tx_target = g.mbox_tx_seq.load(.acquire);
            while (st.mbox_tx_sent < tx_target) {
                const next_m = st.mbox_tx_sent + 1;
                const slot: usize = @intCast(next_m & (layout.mbox_slots - 1));
                const posted = try g.postMboxTx(slot);
                st.mbox_tx_sent = next_m;
                g.mbox_tx_done.store(next_m, .release);
                st.posted_since_drain += posted;
                did_work = true;
            }
        } else {
            const ack_target = g.mbox_ack_tx.load(.acquire);
            if (ack_target > st.mbox_ack_sent) {
                try g.postMboxAck(ack_target);
                st.mbox_ack_sent = ack_target;
                g.mbox_ack_done.store(ack_target, .release);
                st.posted_since_drain += 1;
                did_work = true;
            }
            if (g.ring) |rg| if (rg.cw == 0) {
                const far_ack = @atomicLoad(u64, g.mboxAckPtr(rg.ccw), .acquire);
                if (far_ack > st.mbox_ack_relayed) {
                    try g.postMboxAckRelay(rg.ccw);
                    st.mbox_ack_relayed = far_ack;
                    g.mbox_ack_relay_done.store(far_ack, .release);
                    st.posted_since_drain += 1;
                    did_work = true;
                }
            };
        }

        // 3. Poll GPU collective doorbells: RS+AG Phase-2 continuations first (unblock peers), then primary c_seq, then P1(1).
        const c = g.ctrl();
        if (g.rsag_enabled and st.rsag_active_mask != 0) {
            if (try g.serviceRsagDoorbell(st, c, layout.c_rsag_p2_1, &st.rsag_p2_1_tag, 2, 1, 3)) did_work = true;
            if (try g.serviceRsagDoorbell(st, c, layout.c_rsag_p2_0, &st.rsag_p2_0_tag, 2, 0, 2)) did_work = true;
        }
        const seq = @atomicLoad(u32, &c[layout.c_seq], .acquire);
        if (seq != g.last_seq) {
            did_work = true;
            var steps: u32 = 0;
            var probe_s = g.last_seq;
            var seen_slots: u4 = 0;
            var slot_collision = false;
            while (probe_s != seq and steps < slots) {
                probe_s = nextSeq(probe_s);
                const bit: u4 = @as(u4, 1) << @as(u2, @truncate(probe_s & (slots - 1)));
                if ((seen_slots & bit) != 0) {
                    slot_collision = true;
                    break;
                }
                seen_slots |= bit;
                steps += 1;
            }
            if (probe_s != seq or slot_collision) {
                g.fail("the doorbell skipped or wrapped onto an in-flight slot (last {d}, now {d})", .{ g.last_seq, seq });
                return error.ProxyFailed;
            }
            var s = g.last_seq;
            for (0..steps) |_| {
                s = nextSeq(s);
                const slot: usize = s & (slots - 1);
                const word = @atomicLoad(u32, &c[layout.c_nbytes + slot], .acquire);
                const mode = word & layout.rsag_mode_mask;
                const nbytes = word & layout.rsag_nbytes_mask;
                const posted = switch (mode) {
                    layout.rsag_mode_stock => try g.post(s, nbytes),
                    layout.rsag_mode_rsag => blk: {
                        if (!g.rsag_enabled) {
                            g.fail("RS+AG doorbell fired while rsag_enabled=false at seq {d}", .{s});
                            return error.ProxyFailed;
                        }
                        const rgen = @atomicLoad(u32, &c[layout.c_rsag_gen + slot], .acquire);
                        const p = try g.postRsagP1(s, nbytes, rgen, 0);
                        st.markRsagDone(slot, rgen, mode, 0);
                        break :blk p;
                    },
                    layout.rsag_mode_rs_only => blk: {
                        if (!g.rsag_enabled) {
                            g.fail("RS-only doorbell fired while rsag_enabled=false at seq {d}", .{s});
                            return error.ProxyFailed;
                        }
                        const rgen = @atomicLoad(u32, &c[layout.c_rsag_gen + slot], .acquire);
                        const p = try g.postRsOnlyP1(s, nbytes, rgen, 0);
                        st.markRsagDone(slot, rgen, mode, 0);
                        break :blk p;
                    },
                    layout.rsag_mode_ag_only => blk: {
                        if (!g.rsag_enabled) {
                            g.fail("AG-only doorbell fired while rsag_enabled=false at seq {d}", .{s});
                            return error.ProxyFailed;
                        }
                        const rgen = @atomicLoad(u32, &c[layout.c_rsag_gen + slot], .acquire);
                        const p = try g.postAgOnlyP2(s, nbytes, rgen, 0);
                        st.markRsagDone(slot, rgen, mode, 2);
                        break :blk p;
                    },
                    else => unreachable,
                };
                g.last_seq = s;
                st.posted_since_drain += posted;
            }
        }
        if (g.rsag_enabled and st.rsag_active_mask != 0) {
            if (try g.serviceRsagDoorbell(st, c, layout.c_rsag_p1_1, &st.rsag_p1_1_tag, 1, 1, 1)) did_work = true;
            if (try g.serviceRsagDoorbell(st, c, layout.c_rsag_p2_1, &st.rsag_p2_1_tag, 2, 1, 3)) did_work = true;
        }

        // 4. Lazy batched CQ drain (plus immediate drain when mboxFlush requests completion confirmation).
        const flush_req = g.mbox_flush_req.load(.acquire);
        const want_flush = flush_req > st.mbox_flush_acked;
        if (st.posted_since_drain >= cq_drain_batch or want_flush) {
            try g.drainAll();
            st.posted_since_drain = 0;
            if (want_flush) {
                var rem: u32 = 0;
                for (0..g.n_hca) |h| rem += g.hcas[h].outstanding;
                const mbox_caught_up = if (g.rank == 0)
                    st.mbox_tx_sent >= g.mbox_tx_seq.load(.acquire)
                else
                    st.mbox_ack_sent >= g.mbox_ack_tx.load(.acquire);
                if (rem == 0 and mbox_caught_up) {
                    st.mbox_flush_acked = flush_req;
                    g.mbox_flush_ack.store(flush_req, .release);
                }
            }
        }
        return did_work;
    }

    /// The proxy: spins on ring relays, host control mailbox, and the GPU doorbell.
    fn proxy(g: *Gather) void {
        pinProxy();
        var idle: u64 = 0;
        var st: ProxyState = .{};
        while (g.running.load(.monotonic)) {
            const did_work = g.proxyStep(&st) catch {
                g.failed.store(true, .release);
                return;
            };
            if (!did_work) {
                idle += 1;
                if (idle % 64 == 0) {
                    g.drainAll() catch {
                        g.failed.store(true, .release);
                        return;
                    };
                    st.posted_since_drain = 0;
                }
                if (idle >= idle_spins) {
                    nap.pause();
                } else {
                    std.atomic.spinLoopHint();
                }
            } else {
                idle = 0;
            }
        }
        // Final drain before exit so queued mailbox envelopes (e.g. Kind.end) complete cleanly on the wire.
        var flush_naps: u32 = 0;
        while (flush_naps < 2500) : (flush_naps += 1) {
            g.drainAll() catch {
                g.failed.store(true, .release);
                break;
            };
            var rem: u32 = 0;
            for (0..g.n_hca) |h| rem += g.hcas[h].outstanding;
            if (rem == 0) break;
            nap.pause();
        }
    }

    /// Rank 0 host-only control mailbox broadcast (<= 384 B, zero GPU sync). Uses credit-based flow control over 16 slots.
    pub fn mboxSend(g: *Gather, payload: []const u8) !void {
        if (g.rank != 0 or payload.len > layout.mbox_max_payload) return error.ProxyFailed;
        if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
        const next_seq = g.mbox_next_tx + 1;
        if (next_seq - g.mbox_min_acked > layout.mbox_slots) {
            var spins: u64 = 0;
            while (true) {
                if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
                var min_ack: u64 = std.math.maxInt(u64);
                for (1..g.world) |r| {
                    const a = @atomicLoad(u64, g.mboxAckPtr(r), .acquire);
                    if (a < min_ack) min_ack = a;
                }
                g.mbox_min_acked = min_ack;
                if (next_seq - min_ack <= layout.mbox_slots) break;
                spins += 1;
                if (spins >= mbox_idle_spins) {
                    nap.pause();
                } else {
                    std.atomic.spinLoopHint();
                }
            }
        }
        const slot: usize = @intCast(next_seq & (layout.mbox_slots - 1));
        const dst = g.region.bytes[g.layout.mboxTxAt(slot)..][0..layout.mbox_slot_bytes];
        std.mem.writeInt(u64, dst[0..8], next_seq, .little);
        std.mem.writeInt(u32, dst[8..12], @intCast(payload.len), .little);
        std.mem.writeInt(u32, dst[12..16], 0, .little);
        if (payload.len > 0) @memcpy(dst[layout.mbox_payload_off..][0..payload.len], payload);
        std.mem.writeInt(u64, dst[layout.mbox_tail_off..][0..8], next_seq, .little);
        g.mbox_next_tx = next_seq;
        g.mbox_tx_seq.store(next_seq, .release);
    }

    /// Request the proxy thread to drain all outstanding CQ completions and propagate any CQ error.
    fn mboxDrainCqs(g: *Gather) !void {
        if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
        const req = g.mbox_flush_req.fetchAdd(1, .acq_rel) + 1;
        const t0 = monotonicNs();
        var spins: u64 = 0;
        var naps: u32 = 0;
        while (g.mbox_flush_ack.load(.acquire) < req) {
            if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
            spins += 1;
            if (spins >= mbox_idle_spins) {
                nap.pause();
                naps += 1;
                const elapsed = if (t0 != 0) monotonicNs() -| t0 else @as(u64, naps) * 20_000;
                if (elapsed >= mbox_drain_timeout_ns) {
                    g.fail("mboxFlush: CQ drain timed out waiting for proxy completions", .{});
                    return error.ProxyFailed;
                }
            } else {
                std.atomic.spinLoopHint();
            }
        }
    }

    /// Wait until all posted mailbox WRs have drained from CQs (propagating any CQ error) and, on teardown
    /// (e.g. Kind.end), followers emit an immediate terminal ACK while rank 0 waits boundedly (<= 500 ms)
    /// for all followers' terminal ACKs before returning; propagates error.ExchangeTimedOut on ACK timeout.
    pub fn mboxFlush(g: *Gather) !void {
        return g.mboxFlushWithTimeout(mbox_flush_timeout_ns);
    }

    fn mboxFlushWithTimeout(g: *Gather, ack_timeout_ns: u64) !void {
        var spins: u64 = 0;
        if (g.rank == 0) {
            while (g.mbox_tx_done.load(.acquire) < g.mbox_next_tx) {
                if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
                spins += 1;
                if (spins >= mbox_idle_spins) nap.pause() else std.atomic.spinLoopHint();
            }
            try g.mboxDrainCqs();
            if (g.mbox_next_tx > 0) {
                const t0 = monotonicNs();
                var ack_spins: u64 = 0;
                var ack_naps: u32 = 0;
                while (true) {
                    if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
                    var min_ack: u64 = std.math.maxInt(u64);
                    for (1..g.world) |r| {
                        const a = @atomicLoad(u64, g.mboxAckPtr(r), .acquire);
                        if (a < min_ack) min_ack = a;
                    }
                    g.mbox_min_acked = min_ack;
                    if (min_ack >= g.mbox_next_tx) break;
                    ack_spins += 1;
                    if (ack_spins >= 1000) {
                        nap.pause();
                        ack_naps += 1;
                        const elapsed = if (t0 != 0) monotonicNs() -| t0 else @as(u64, ack_naps) * 20_000;
                        if (elapsed >= ack_timeout_ns) {
                            g.fail("mboxFlush: timed out waiting for follower terminal ACKs (sent {d}, min_acked {d})", .{ g.mbox_next_tx, min_ack });
                            g.mboxDrainCqs() catch {};
                            return error.ExchangeTimedOut;
                        }
                    } else {
                        std.atomic.spinLoopHint();
                    }
                }
                try g.mboxDrainCqs();
            }
        } else {
            // Followers send an immediate terminal ACK regardless of the 4-message batch interval.
            if (g.mbox_rx_seq > 0) {
                g.mbox_ack_tx.store(g.mbox_rx_seq, .release);
            }
            if (g.ring) |rg| if (rg.ccw == 0) {
                while (g.mbox_relay_done.load(.acquire) < g.mbox_rx_seq) {
                    if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
                    spins += 1;
                    if (spins >= mbox_idle_spins) nap.pause() else std.atomic.spinLoopHint();
                }
            };
            spins = 0;
            while (g.mbox_ack_done.load(.acquire) < g.mbox_rx_seq) {
                if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
                spins += 1;
                if (spins >= mbox_idle_spins) nap.pause() else std.atomic.spinLoopHint();
            }
            try g.mboxDrainCqs();
            // On a 4-rank ring, the ACK relay rank (rg.cw == 0) waits boundedly to forward far rank's terminal ACK.
            if (g.ring) |rg| if (rg.cw == 0 and g.mbox_rx_seq > 0) {
                const t0 = monotonicNs();
                var rel_spins: u64 = 0;
                var rel_naps: u32 = 0;
                while (g.mbox_ack_relay_done.load(.acquire) < g.mbox_rx_seq) {
                    if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
                    rel_spins += 1;
                    if (rel_spins >= 1000) {
                        nap.pause();
                        rel_naps += 1;
                        const elapsed = if (t0 != 0) monotonicNs() -| t0 else @as(u64, rel_naps) * 20_000;
                        if (elapsed >= ack_timeout_ns) {
                            g.fail("mboxFlush: timed out waiting to relay far-rank terminal ACK (rx {d}, relayed {d})", .{ g.mbox_rx_seq, g.mbox_ack_relay_done.load(.acquire) });
                            g.mboxDrainCqs() catch {};
                            return error.ExchangeTimedOut;
                        }
                    } else {
                        std.atomic.spinLoopHint();
                    }
                }
                try g.mboxDrainCqs();
            };
        }
    }

    /// Follower host-only control mailbox receive (<= 384 B, zero GPU sync). Returns received payload length.
    pub fn mboxRecv(g: *Gather, out: []u8) !usize {
        if (g.rank == 0) return error.ProxyFailed;
        const next_seq = g.mbox_rx_seq + 1;
        const slot: usize = @intCast(next_seq & (layout.mbox_slots - 1));
        const base = g.region.bytes.ptr + g.layout.mboxRxAt(slot);
        const head_p: *const u64 = @ptrCast(@alignCast(base));
        const tail_p: *const u64 = @ptrCast(@alignCast(base + layout.mbox_tail_off));
        var spins: u64 = 0;
        while (true) {
            if (@atomicLoad(u64, tail_p, .acquire) == next_seq and @atomicLoad(u64, head_p, .acquire) == next_seq) break;
            if (g.failed.load(.acquire) or !g.running.load(.acquire)) return error.ProxyFailed;
            spins += 1;
            if (spins >= mbox_idle_spins) {
                nap.pause();
            } else {
                std.atomic.spinLoopHint();
            }
        }
        const msg_len = std.mem.readInt(u32, base[8..12], .little);
        if (msg_len > layout.mbox_max_payload or msg_len > out.len) return error.ProxyFailed;
        if (msg_len > 0) @memcpy(out[0..msg_len], base[layout.mbox_payload_off..][0..msg_len]);
        g.mbox_rx_seq = next_seq;
        if (next_seq % layout.mbox_ack_every == 0) {
            g.mbox_ack_tx.store(next_seq, .release);
        }
        return msg_len;
    }

    /// The cap every rank tests in ``fits``: the smallest of theirs, which each rank's slot holds.
    fn agreedCap(caps: []const u64) usize {
        var cap = caps[0];
        for (caps[1..]) |c| cap = @min(cap, c);
        return @intCast(cap);
    }

    /// Whether a gather of ``bytes`` a rank goes this way: the size alone decides, so every rank picks the same path.
    pub fn fits(g: *const Gather, bytes: usize) bool {
        return bytes > 0 and bytes <= g.max_bytes and bytes % 16 == 0;
    }

    /// Largest 16-byte-aligned payload slice one RoCE all-reduce launch can carry (bounded by the agreed slot cap).
    pub fn maxSliceBytes(g: *const Gather) usize {
        return g.max_bytes & ~@as(usize, 15);
    }

    /// Whether one-round BF16 RoCE all-reduce (sliced into <= maxSliceBytes chunks when larger) handles ``bytes``.
    pub fn fitsAllReduce(g: *const Gather, bytes: usize) bool {
        return bytes > 0 and bytes % 16 == 0 and g.maxSliceBytes() > 0;
    }

    /// Whether a single all-reduce slice of ``bytes`` uses bit-exact 1.75N 2-chunk pipelined Direct RS+AG
    /// (4-node switchless rings, >= 512 KiB, 128B-aligned; leaves <= 16 KiB / <= 32-row decode untouched).
    pub fn canUseRsag(g: *const Gather, bytes: usize) bool {
        return g.rsag_enabled and g.world == 4 and g.ring != null and
            bytes >= layout.rsag_min_bytes and bytes % 128 == 0 and bytes <= g.maxSliceBytes();
    }

    /// Whether a single all-reduce slice of ``bytes`` can run split-phase (`allReduceBf16Stage` + `allReduceBf16WaitReduce`).
    pub fn canSplitAllReduce(g: *const Gather, bytes: usize) bool {
        return bytes > 0 and bytes % 16 == 0 and bytes <= g.maxSliceBytes();
    }

    /// Whether decoupled RS-only (1.00N, 0.50N/rail) and AG-only (0.75N, 0.375N/rail) collectives are available
    /// (4-node switchless rings with RS+AG enabled).
    pub fn canDecoupledRsAg(g: *const Gather) bool {
        return g.rsag_enabled and g.world == 4 and g.ring != null;
    }

    /// Byte size of one rank's packed Half-BW AG(Xq + Xsc + pick + wts) shard for `m_sub_sp` SP rows.
    pub fn agXqShardBytes(row_packs: usize, m_sub_sp: usize) usize {
        const xq_packs = m_sub_sp * row_packs;
        const xsc_pad_packs = ((m_sub_sp + 255) & ~@as(usize, 255)) >> 4;
        return (xq_packs + xsc_pad_packs + 4 * m_sub_sp) * 16;
    }

    /// Every rank's ``bytes`` from ``send`` into ``recv`` in rank order (as ncclAllGather); misaligned is an error.
    pub fn gather(g: *Gather, stream: abi.Stream, send: abi.DevicePtr, recv: abi.DevicePtr, bytes: usize) !void {
        return g.launchOp(g.f, stream, send, recv, bytes, g.layout.flags, gridFor(bytes));
    }

    /// One-round BF16 all-reduce of ``bytes`` (16B-aligned) from ``in`` into ``out`` (may alias ``in``).
    /// Payloads larger than maxSliceBytes() loop in deterministic <= maxSliceBytes() slices (zero extra pinned RAM).
    /// Large slices (>= 512 KiB, 128B-aligned) on 4-node switchless rings take bit-exact 1.75N Direct RS+AG.
    pub fn allReduceBf16(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, bytes: usize) !void {
        return g.allReduceBf16WithGrid(stream, in, out, bytes, false, false);
    }

    /// One-round BF16 all-reduce forced onto the single-round direct path (skipping 2-phase RS+AG), used for
    /// mid-size payloads (e.g. DSpark B=8 576 KiB <= 1.5 MiB) where 1-round AG avoids RS+AG latency overhead.
    pub fn allReduceBf16OneRound(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, bytes: usize) !void {
        return g.allReduceBf16WithGrid(stream, in, out, bytes, false, true);
    }

    /// Background-stream (Side.hi) BF16 all-reduce capped at `max_async_blocks` CTAs so concurrent main-stream compute keeps SMs.
    pub fn allReduceBf16LowCta(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, bytes: usize) !void {
        return g.allReduceBf16WithGrid(stream, in, out, bytes, true, false);
    }

    fn allReduceBf16WithGrid(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, bytes: usize, low_cta: bool, force_one_round: bool) !void {
        const chunk = g.maxSliceBytes();
        if (bytes == 0 or bytes % 16 != 0 or chunk == 0) return error.Misaligned;
        var off: usize = 0;
        while (off < bytes) {
            const step = @min(bytes - off, chunk);
            const gc = if (low_cta) gridForAsync(step) else gridFor(step);
            if (!force_one_round and g.canUseRsag(step)) {
                try g.launchOp(g.f_rsag_bf16, stream, in + off, out + off, step, g.layout.rsag_flags, gc);
            } else {
                try g.launchOp(g.f_ar_bf16, stream, in + off, out + off, step, g.layout.flags, gc);
            }
            off += step;
        }
    }

    /// Split-phase BF16 all-reduce Phase 1 (main stream): stages ``bytes`` (<= maxSliceBytes) and rings proxy doorbell, returning immediately.
    pub fn allReduceBf16Stage(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, bytes: usize) !void {
        if (!g.canSplitAllReduce(bytes)) return error.Misaligned;
        const gc = gridFor(bytes);
        if (g.canUseRsag(bytes)) {
            try g.launchOp(g.f_rsag_bf16_stage, stream, in, out, bytes, g.layout.rsag_flags, gc);
        } else {
            try g.launchOp(g.f_ar_bf16_stage, stream, in, out, bytes, g.layout.flags, gc);
        }
    }

    /// Split-phase BF16 all-reduce Phase 2 (Side.hi stream, after stage event): waits RDMA flags, canonically reduces into ``out``, advances epoch.
    pub fn allReduceBf16WaitReduce(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, bytes: usize) !void {
        if (!g.canSplitAllReduce(bytes)) return error.Misaligned;
        const gc = gridForAsync(bytes);
        if (g.canUseRsag(bytes)) {
            try g.launchOp(g.f_rsag_bf16_wait_reduce, stream, in, out, bytes, g.layout.rsag_flags, gc);
        } else {
            try g.launchOp(g.f_ar_bf16_wait_reduce, stream, in, out, bytes, g.layout.flags, gc);
        }
    }

    /// One-round FP32->BF16 all-reduce: rounds ``2 * bf16_bytes`` of FP32 at ``in`` while staging, sums to BF16 at ``out``.
    /// Payloads larger than maxSliceBytes() loop in deterministic <= maxSliceBytes() slices (zero extra pinned RAM).
    /// Large slices (>= 512 KiB, 128B-aligned) on 4-node switchless rings take bit-exact 1.75N Direct RS+AG.
    pub fn allReduceF32ToBf16(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, bf16_bytes: usize) !void {
        const chunk = g.maxSliceBytes();
        if (bf16_bytes == 0 or bf16_bytes % 16 != 0 or chunk == 0) return error.Misaligned;
        var off: usize = 0;
        while (off < bf16_bytes) {
            const step = @min(bf16_bytes - off, chunk);
            const gc = gridFor(step);
            if (g.canUseRsag(step)) {
                try g.launchOp(g.f_rsag_f32_bf16, stream, in + off * 2, out + off, step, g.layout.rsag_flags, gc);
            } else {
                try g.launchOp(g.f_ar_f32_bf16, stream, in + off * 2, out + off, step, g.layout.flags, gc);
            }
            off += step;
        }
    }

    /// Spin-hiding fused RoCE BF16 all-reduce + static-tap conv + AttnRes mix (r in 1..8, C == 4608, nb <= 8).
    /// Must only be called when `fitsAllReduce(rows * 9216)` and `!canUseRsag(rows * 9216)` and `nq` in {1, 3}.
    pub fn allReduceConvMixC4608(g: *Gather, stream: abi.Stream, cm: ConvMixArgs, nq: usize) !void {
        comptime std.debug.assert(@sizeOf(ConvMixArgs) == 128);
        if (nq != 1 and nq != 3) return error.Misaligned;
        if (cm.rows < 1 or cm.rows > 8 or cm.n_streams < 1 or cm.n_streams > 8) return error.Misaligned;
        const bytes: usize = @as(usize, @intCast(cm.rows)) * 4608 * 2;
        if (!g.fitsAllReduce(bytes) or g.canUseRsag(bytes)) return error.Misaligned;
        if (cm.ar_in % 16 != 0 or cm.blocks_base % 16 != 0 or cm.bx % 16 != 0 or cm.resid % 16 != 0 or cm.mix_out % 16 != 0) return error.Misaligned;
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(cm);
        a.add(@as(i32, g.rank));
        a.add(base + g.layout.recv);
        a.add(base + g.layout.flags);
        a.add(base + g.layout.send);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(spin_limit);
        a.add(@as(i32, @intCast(g.plan.stripes)));
        a.add(@as(i32, g.world));
        const func = if (nq == 3) g.f_ar_cm_nq3 else g.f_ar_cm_nq1;
        const grid_x: u32 = std.math.ceilPowerOfTwoAssert(u32, @intCast(cm.rows));
        try launch.launch(func, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 768 }, .shared = conv_mix_smem_bytes }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// Decoupled RS-only with 0-RTT causal overlap halo — Phase 1 (stage + ring RS_ONLY doorbell). Supports arbitrary m_sl >= 4*halo.
    pub fn rsBf16HaloStage(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, row_packs: usize, m_sl: usize, halo_rows: usize) !void {
        if (!g.canDecoupledRsAg() or in % 16 != 0 or m_sl < 4 or m_sl < 4 * halo_rows) return error.Misaligned;
        const q_max = (m_sl + 3) / 4;
        const q_packs = (q_max + halo_rows) * row_packs;
        const total_bytes = 4 * q_packs * 16;
        if (q_packs < 4 or (q_packs & 1) != 0 or total_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridFor(total_bytes);
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(in);
        a.add(@as(i32, @intCast(row_packs)));
        a.add(@as(i32, @intCast(m_sl)));
        a.add(@as(i32, @intCast(halo_rows)));
        a.add(@as(i32, g.rank));
        a.add(base + g.layout.send);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(gc.klass);
        a.add(@as(i32, g.world));
        try launch.launch(g.f_rs_halo_stage, .{ .grid = .{ .x = gc.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// Decoupled RS-only with 0-RTT causal overlap halo — Phase 2 (wait + canonical (0+1+2+3) FP32->BF16 reduce + advance epoch).
    /// `async_ctas` caps the Side.hi grid (0 = full `gridFor`, else 2/4/8 CTAs).
    pub fn rsBf16HaloWaitReduce(
        g: *Gather,
        stream: abi.Stream,
        in: abi.DevicePtr,
        out: abi.DevicePtr,
        out_row_stride_packs: usize,
        row_packs: usize,
        m_sl: usize,
        halo_rows: usize,
        async_ctas: u32,
    ) !void {
        if (!g.canDecoupledRsAg() or in % 16 != 0 or out % 16 != 0 or out_row_stride_packs < row_packs or m_sl < 4 or m_sl < 4 * halo_rows) return error.Misaligned;
        const q_max = (m_sl + 3) / 4;
        const q_packs = (q_max + halo_rows) * row_packs;
        const total_bytes = 4 * q_packs * 16;
        if (q_packs < 4 or (q_packs & 1) != 0 or total_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridForAsyncCap(total_bytes, async_ctas);
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(i32, @intCast(out_row_stride_packs)));
        a.add(@as(i32, @intCast(row_packs)));
        a.add(@as(i32, @intCast(m_sl)));
        a.add(@as(i32, @intCast(halo_rows)));
        a.add(@as(i32, g.rank));
        a.add(base + g.layout.recv);
        a.add(base + g.layout.rsag_flags);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(gc.klass);
        a.add(spin_limit);
        a.add(@as(i32, g.world));
        try launch.launch(g.f_rs_halo_wait_reduce, .{ .grid = .{ .x = gc.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// Monolithic decoupled AG-only (0.75N, 0.375N/rail): gathers each rank's contiguous `shard_bytes` into rank order.
    pub fn agBytes(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, shard_bytes: usize, async_ctas: u32) !void {
        if (!g.canDecoupledRsAg() or shard_bytes < 64 or shard_bytes % 32 != 0 or shard_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridForAsyncCap(shard_bytes, async_ctas);
        return g.launchOp(g.f_ag_bytes, stream, in, out, shard_bytes, g.layout.rsag_flags, gc);
    }

    /// Monolithic block-distributed decoupled AG-only for arbitrary `m_sl >= 4`: gathers every rank's real rows
    /// contiguously into `out[0 .. m_sl * row_packs)` with zero OOB reads/writes.
    pub fn agRows(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, row_packs: usize, m_sl: usize, async_ctas: u32) !void {
        if (!g.canDecoupledRsAg() or in % 16 != 0 or out % 16 != 0 or row_packs == 0 or m_sl < 4) return error.Misaligned;
        const q_max = (m_sl + 3) / 4;
        const shard_packs = q_max * row_packs;
        const shard_bytes = shard_packs * 16;
        if (shard_bytes < 64 or shard_bytes % 32 != 0 or shard_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridForAsyncCap(shard_bytes, async_ctas);
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(i32, @intCast(row_packs)));
        a.add(@as(i32, @intCast(m_sl)));
        a.add(@as(i32, g.rank));
        a.add(base + g.layout.recv);
        a.add(base + g.layout.rsag_flags);
        a.add(base + g.layout.send);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(gc.klass);
        a.add(spin_limit);
        a.add(@as(i32, g.world));
        try launch.launch(g.f_ag_rows, .{ .grid = .{ .x = gc.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// Split-phase decoupled AG-only Phase 1 (stage + ring AG_ONLY doorbell).
    pub fn agBytesStage(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, shard_bytes: usize) !void {
        if (!g.canDecoupledRsAg() or shard_bytes < 64 or shard_bytes % 32 != 0 or shard_bytes > g.maxSliceBytes()) return error.Misaligned;
        return g.launchOp(g.f_ag_bytes_stage, stream, in, in, shard_bytes, g.layout.rsag_flags, gridFor(shard_bytes));
    }

    /// Split-phase decoupled AG-only Phase 2 (wait + gather in rank order + advance epoch).
    pub fn agBytesWaitGather(g: *Gather, stream: abi.Stream, in: abi.DevicePtr, out: abi.DevicePtr, shard_bytes: usize, async_ctas: u32) !void {
        if (!g.canDecoupledRsAg() or shard_bytes < 64 or shard_bytes % 32 != 0 or shard_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridForAsyncCap(shard_bytes, async_ctas);
        return g.launchOp(g.f_ag_bytes_wait_gather, stream, in, out, shard_bytes, g.layout.rsag_flags, gc);
    }

    /// Split-phase Half-BW MoE input AG(Xq + Xsc + pick + wts) Phase 1 (stage local SP shard + ring AG_ONLY doorbell).
    pub fn agXqStage(g: *Gather, stream: abi.Stream, args: AgXqArgs) !void {
        comptime std.debug.assert(@sizeOf(AgXqArgs) == 80);
        if (!g.canDecoupledRsAg() or args.row_packs <= 0 or args.m_sub_sp <= 0 or (args.m_sub_sp & 31) != 0) return error.Misaligned;
        if (args.xq_in % 16 != 0 or args.xsc_in % 16 != 0 or args.pick_in % 16 != 0 or args.wts_in % 16 != 0) return error.Misaligned;
        const shard_bytes = agXqShardBytes(@intCast(args.row_packs), @intCast(args.m_sub_sp));
        if (shard_bytes < 64 or shard_bytes % 32 != 0 or shard_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridFor(shard_bytes);
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(args);
        a.add(base + g.layout.send);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(gc.klass);
        a.add(@as(i32, g.world));
        try launch.launch(g.f_ag_xq_stage, .{ .grid = .{ .x = gc.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// Split-phase Half-BW MoE input AG(Xq + Xsc + pick + wts) Phase 2 (wait + unpack to global row order + advance epoch).
    pub fn agXqWaitUnpack(g: *Gather, stream: abi.Stream, args: AgXqArgs, async_ctas: u32) !void {
        comptime std.debug.assert(@sizeOf(AgXqArgs) == 80);
        if (!g.canDecoupledRsAg() or args.row_packs <= 0 or args.m_sub_sp <= 0 or (args.m_sub_sp & 31) != 0) return error.Misaligned;
        if (args.xq_in % 16 != 0 or args.xsc_in % 16 != 0 or args.pick_in % 16 != 0 or args.wts_in % 16 != 0 or
            args.xq_out % 16 != 0 or args.xsc_out % 16 != 0 or args.pick_out % 16 != 0 or args.wts_out % 16 != 0) return error.Misaligned;
        const shard_bytes = agXqShardBytes(@intCast(args.row_packs), @intCast(args.m_sub_sp));
        if (shard_bytes < 64 or shard_bytes % 32 != 0 or shard_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridForAsyncCap(shard_bytes, async_ctas);
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(args);
        a.add(@as(i32, g.rank));
        a.add(base + g.layout.recv);
        a.add(base + g.layout.rsag_flags);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(gc.klass);
        a.add(spin_limit);
        a.add(@as(i32, g.world));
        try launch.launch(g.f_ag_xq_wait_unpack, .{ .grid = .{ .x = gc.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// GPU device pointer to the RoCE pinned `send` ring base (used by direct-to-send `combine_band_bf16_sp_direct`).
    pub fn sendBasePtr(g: *const Gather) u64 {
        return g.region_dev + g.layout.send;
    }

    /// Stride in bytes between consecutive `send[slot]` slots.
    pub fn slotBytes(g: *const Gather) usize {
        return g.layout.slot_bytes;
    }

    /// GPU device pointer to `counters` (`K_EPOCH = 0`, `K_POISON = 1`) for slot/poison lookup by direct-to-send producers.
    pub fn countersPtr(g: *const Gather) u64 {
        return g.counters.ptr;
    }

    /// GPU device pointer to pinned `ctrl` (`C_SEQ = 0`) for race-free pipelined next-slot lookup while Side.hi finishes `seq`.
    pub fn ctrlPtr(g: *const Gather) u64 {
        return g.region_dev + g.layout.ctrl;
    }

    /// Direct-to-send RS-only Phase 1 doorbell: flushes GPU stores written directly into `send[slot]` and rings P1(0)+P1(1).
    pub fn rsDirectDoorbell(g: *Gather, stream: abi.Stream, total_bytes: usize) !void {
        if (!g.canDecoupledRsAg() or total_bytes < 256 or total_bytes % 128 != 0 or total_bytes > g.maxSliceBytes()) return error.Misaligned;
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(@as(i32, @intCast(total_bytes)));
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(@as(i32, g.world));
        try launch.launch(g.f_rs_direct_doorbell, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// Direct-to-send band-pipelined RS-only Phase 2: waits RDMA flags, canonically reduces `send[slot][rank]` + 3 peers
    /// in `recv[slot]`, scatters multi-slice +3-row causal halo rows into `out[:, col0_packs .. col0_packs + sub_row_packs)`,
    /// and advances `K_RSAG_GEN` + `K_EPOCH`. `q_last` is this rank's real row count in the final slice (`sl = num_slices - 1`).
    pub fn rsBandWaitReduce(
        g: *Gather,
        stream: abi.Stream,
        out: abi.DevicePtr,
        out_row_stride_packs: usize,
        col0_packs: usize,
        sub_row_packs: usize,
        q_tot_ext: usize,
        q_last: usize,
        num_slices: usize,
        async_ctas: u32,
    ) !void {
        if (!g.canDecoupledRsAg() or out % 16 != 0 or sub_row_packs == 0 or col0_packs + sub_row_packs > out_row_stride_packs) return error.Misaligned;
        const q_packs = q_tot_ext * sub_row_packs;
        const total_bytes = 4 * q_packs * 16;
        if (q_packs < 4 or (q_packs & 1) != 0 or total_bytes > g.maxSliceBytes()) return error.Misaligned;
        const gc = gridForAsyncCap(total_bytes, async_ctas);
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(out);
        a.add(@as(i32, @intCast(out_row_stride_packs)));
        a.add(@as(i32, @intCast(col0_packs)));
        a.add(@as(i32, @intCast(sub_row_packs)));
        a.add(@as(i32, @intCast(q_tot_ext)));
        a.add(@as(i32, @intCast(q_last)));
        a.add(@as(i32, @intCast(num_slices)));
        a.add(@as(i32, g.rank));
        a.add(base + g.layout.recv);
        a.add(base + g.layout.rsag_flags);
        a.add(base + g.layout.send);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(gc.klass);
        a.add(spin_limit);
        a.add(@as(i32, g.world));
        try launch.launch(g.f_rs_band_wait_reduce, .{ .grid = .{ .x = gc.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    fn launchOp(g: *Gather, func: Function, stream: abi.Stream, send: abi.DevicePtr, recv: abi.DevicePtr, bytes: usize, flags_off: usize, gc: GridClass) !void {
        if (send % 16 != 0 or recv % 16 != 0) return error.Misaligned;
        const packs = bytes / 16;
        const base = g.region_dev;
        var a: launch.Args = .{};
        a.add(send);
        a.add(recv);
        a.add(@as(i32, @intCast(packs)));
        a.add(@as(i32, g.rank));
        a.add(base + g.layout.recv);
        a.add(base + flags_off);
        a.add(base + g.layout.send);
        a.add(base + g.layout.ctrl);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(gc.klass);
        a.add(spin_limit);
        a.add(@as(i32, @intCast(g.plan.stripes)));
        a.add(@as(i32, g.world));
        try launch.launch(func, .{ .grid = .{ .x = gc.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

    /// An error if a wait timed out on the GPU or the proxy failed (the host checks after a synchronize).
    pub fn check(g: *Gather) !void {
        const c = g.ctrl();
        const bad = @atomicLoad(u32, &c[layout.c_error], .acquire);
        if (bad == 0 and !g.failed.load(.acquire)) return;
        std.log.err("RoCE all-gather failed (sequence {d}, stripe {d}, rank {d}): {s}", .{ bad, c[layout.c_hca], c[layout.c_peer], std.mem.sliceTo(&g.err, 0) });
        return error.ProxyFailed;
    }

    fn teardown(g: *Gather) void {
        if (g.running.swap(false, .acq_rel)) if (g.thread) |t| t.join();
        g.closeHcas();
        g.module.unload();
        g.counters.free();
        g.region.free();
        g.lib.close();
    }

    pub fn deinit(g: *Gather) void {
        g.teardown();
        g.gpa.destroy(g);
    }
};

fn readCpuCapacity(cpu: u32) ?u32 {
    if (@import("builtin").os.tag != .linux) return null;
    var path_buf: [64]u8 = undefined;
    const s_path = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/sys/devices/system/cpu/cpu{d}/cpu_capacity", .{cpu}) catch return null;
    path_buf[s_path.len] = 0;
    const fd = std.c.open(@ptrCast(&path_buf), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [32]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const s = std.mem.trim(u8, buf[0..@intCast(n)], " \t\r\n");
    return std.fmt.parseInt(u32, s, 10) catch null;
}

fn pinProxy() void {
    if (@import("builtin").os.tag != .linux) return;
    const want = platform.environment.read(bool, "TF_ROCE_PIN", true) catch true;
    if (!want) return;
    var cpu: ?u32 = null;
    if (std.c.getenv("TF_ROCE_CPU")) |v| {
        const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        if (s.len > 0) cpu = std.fmt.parseInt(u32, s, 10) catch null;
    }
    if (cpu == null) {
        var best_cap: u32 = 0;
        var best_cpu: ?u32 = null;
        for (0..256) |i| {
            const c = readCpuCapacity(@intCast(i)) orelse continue;
            if (c >= best_cap) {
                best_cap = c;
                best_cpu = @intCast(i);
            }
        }
        cpu = best_cpu;
    }
    const target = cpu orelse return;
    if (target >= @sizeOf(std.os.linux.cpu_set_t) * 8) return;
    var set: std.os.linux.cpu_set_t = @splat(0);
    set[target / @bitSizeOf(usize)] |= @as(usize, 1) << @intCast(target % @bitSizeOf(usize));
    std.os.linux.sched_setaffinity(0, &set) catch |err| {
        std.log.warn("roce: could not pin proxy thread to CPU {d}: {}", .{ target, err });
        return;
    };
    std.log.info("roce: pinned proxy thread to CPU {d}", .{target});
}

test "RoCE gather: every rank agrees one cap" {
    // 511 KiB and 512 KiB round to the same slot; a 512 KiB shard must take the same path on every rank
    try std.testing.expectEqual(Layout.of(511 << 10, 2).slot_bytes, Layout.of(512 << 10, 2).slot_bytes);
    const a = Gather.agreedCap(&.{ 511 << 10, 512 << 10 });
    const b = Gather.agreedCap(&.{ 512 << 10, 511 << 10 });
    try std.testing.expectEqual(a, b);
    try std.testing.expectEqual(@as(usize, 511 << 10), a);
    // four ranks: the smallest, wherever it sits
    try std.testing.expectEqual(@as(usize, 64 << 10), Gather.agreedCap(&.{ 4096 << 10, 512 << 10, 64 << 10, 4096 << 10 }));
}

test "RoCE gather: two ranks keep the two-rank region, byte for byte" {
    for ([_]usize{ 16, 4096, 64 << 10, 512 << 10, 4096 << 10 }) |max_bytes| {
        const l = Layout.of(max_bytes, 2);
        // the layout before any world: recv[2][s], flags[2][verbs.max_hcas], send[2][s], ctrl
        const s = std.mem.alignForward(usize, max_bytes, 4096);
        try std.testing.expectEqual(@as(usize, 0), l.recv);
        try std.testing.expectEqual(slots * s, l.flags);
        try std.testing.expectEqual(slots * s + slots * verbs.max_hcas * flag_stride, l.send);
        try std.testing.expectEqual(l.send + slots * s, l.ctrl);
        try std.testing.expectEqual(l.ctrl + layout.ctrl_bytes, l.mbox_tx);
        try std.testing.expectEqual(l.ctrl + layout.ctrl_bytes + layout.mbox_bytes, l.total);
        for (0..slots) |slot| {
            try std.testing.expectEqual(slot * s, l.recvAt(slot, 0));
            for (0..2) |h| try std.testing.expectEqual(l.flags + (slot * 2 + h) * flag_stride, l.flagAt(slot, 0, h, 2));
        }
    }
}

test "RoCE gather: four ranks' slots and flags never overlap and sit in the sender's rank order" {
    const l = Layout.of(16 << 10, 4);
    try std.testing.expectEqual(@as(usize, 3), l.peers);
    try std.testing.expectEqual(slots * 3 * l.slot_bytes, l.flags);
    try std.testing.expect(l.flags + slots * 3 * verbs.max_hcas * flag_stride == l.send);
    for (0..4) |rank| {
        for (0..4) |r| if (r != rank) {
            const p = peerIndex(rank, r);
            try std.testing.expect(p < 3);
            try std.testing.expectEqual(r, senderOf(rank, p));
            // what rank r writes here lands where this rank reads peer p: the same number on both sides
            try std.testing.expectEqual(p, peerIndex(rank, senderOf(rank, p)));
        };
        // the three peers of a rank are numbered 0, 1, 2 without a gap
        var seen: [3]bool = @splat(false);
        for (0..4) |r| if (r != rank) {
            seen[peerIndex(rank, r)] = true;
        };
        for (seen) |x| try std.testing.expect(x);
    }
    for (0..slots) |slot| for (0..3) |p| {
        const at = l.recvAt(slot, p);
        try std.testing.expect(at + l.slot_bytes <= l.flags);
        for (0..3) |q| if (q != p) try std.testing.expect(l.recvAt(slot, q) >= at + l.slot_bytes or l.recvAt(slot, q) + l.slot_bytes <= at);
        for (0..2) |h| {
            const f = l.flagAt(slot, p, h, 2);
            try std.testing.expect(f >= l.flags and f + flag_stride <= l.send);
        }
    };
    try std.testing.expect(l.mbox_tx >= l.ctrl + layout.ctrl_bytes);
    try std.testing.expect(l.mbox_rx >= l.mbox_tx + layout.mbox_slots * layout.mbox_slot_bytes);
    try std.testing.expect(l.mbox_ack >= l.mbox_rx + layout.mbox_slots * layout.mbox_slot_bytes);
    try std.testing.expectEqual(l.mbox_ack + max_world * flag_stride, l.rsag_flags);
    try std.testing.expectEqual(l.rsag_flags + layout.rsag_flags_bytes, l.total);
    for (0..slots) |slot| for (0..layout.rsag_chunks) |chunk| for (0..layout.rsag_flags_per_chunk) |kind| {
        const f = l.rsagFlagAt(slot, chunk, kind);
        try std.testing.expect(f >= l.rsag_flags and f + flag_stride <= l.total);
    };
    try std.testing.expect(@sizeOf(Blob) % 8 == 0);
}

// In-process 4-rank dual-rail switchless Ring 2 fake-verbs harness for testing proxy reorder,
// single-stripe <=16 KiB + dual-stripe >16 KiB mixed sequences, lazy CQ drains, and host control mailbox.
const FakeRing4 = struct {
    const FakeCtx = extern struct {
        pad0: [verbs.ops_poll_cq]u8 = @splat(0),
        poll_cq: verbs.PollCq = &fakePollCq,
        pad1: [verbs.ops_post_send - verbs.ops_poll_cq - @sizeOf(verbs.PollCq)]u8 = @splat(0),
        post_send: verbs.PostSend = &fakePostSend,
    };

    const FakeCq = struct {
        cq: verbs.Cq,
        mu: std.atomic.Mutex = .unlocked,
        q: [send_depth]verbs.Wc = undefined,
        head: usize = 0,
        tail: usize = 0,
        polls: std.atomic.Value(u64) = .init(0),
        inject_err: std.atomic.Value(u32) = .init(0),
    };

    const FakeQp = struct {
        qp: verbs.Qp,
        cq_wrap: *FakeCq,
        posts: std.atomic.Value(u64) = .init(0),
        wrs: std.atomic.Value(u64) = .init(0),
        inline_wrs: std.atomic.Value(u64) = .init(0),
        bytes_sent: std.atomic.Value(u64) = .init(0),
        data_bytes_sent: std.atomic.Value(u64) = .init(0), // excludes inline flag WRs (<= 16B)
        last_chain_wrs: std.atomic.Value(u32) = .init(0),
        last_wr0_len: std.atomic.Value(u32) = .init(0),
        last_wr0_flags: std.atomic.Value(u32) = .init(0),
        last_wr1_len: std.atomic.Value(u32) = .init(0),
        last_wr1_flags: std.atomic.Value(u32) = .init(0),
        last_wr_order: *std.atomic.Value(u64),
        is_relay_log: *[64]u8,
        log_idx: *std.atomic.Value(usize),
        rank: u8,
    };

    ctx: FakeCtx = .{},
    cqs: [4][4]FakeCq = undefined,
    qps: [4][4][3]FakeQp = undefined,
    mrs: [4][4]verbs.Mr = undefined,
    regions: [4][]align(4096) u8 = undefined,
    gathers: [4]Gather = undefined,
    order_seq: std.atomic.Value(u64) = .init(0),
    event_log: [64]u8 = @splat(0),
    event_len: std.atomic.Value(usize) = .init(0),

    fn fakeWcStatusStr(_: u32) callconv(.c) ?[*:0]const u8 {
        return "FAKE_WC_ERROR";
    }

    fn fakePostSend(qp_raw: *verbs.Qp, first: *verbs.SendWr, _: *?*verbs.SendWr) callconv(.c) c_int {
        const qp: *FakeQp = @fieldParentPtr("qp", qp_raw);
        _ = qp.posts.fetchAdd(1, .monotonic);
        var cur: ?*verbs.SendWr = first;
        var chain_idx: u32 = 0;
        var wr0_len: u32 = 0;
        var wr0_flags: u32 = 0;
        var wr1_len: u32 = 0;
        var wr1_flags: u32 = 0;
        while (cur) |wr| {
            const sge = wr.sg_list.?;
            if (chain_idx == 0) {
                wr0_len = sge.length;
                wr0_flags = wr.send_flags;
            } else if (chain_idx == 1) {
                wr1_len = sge.length;
                wr1_flags = wr.send_flags;
            }
            chain_idx += 1;
            _ = qp.wrs.fetchAdd(1, .monotonic);
            _ = qp.bytes_sent.fetchAdd(sge.length, .monotonic);
            // Data WRs write into recv/mbox (never 12B/16B inline flag-only writes with lkey==0).
            if (sge.lkey != 0) _ = qp.data_bytes_sent.fetchAdd(sge.length, .monotonic);
            if (wr.send_flags & verbs.send_inline != 0) _ = qp.inline_wrs.fetchAdd(1, .monotonic);
            if (sge.length > 0) {
                const src: [*]const u8 = @ptrFromInt(sge.addr);
                const dst: [*]u8 = @ptrFromInt(wr.remote_addr);
                // Byte-ordered copy matching RDMA WRITE PCIe TLP ascending write order.
                for (0..sge.length) |i| {
                    @atomicStore(u8, &dst[i], src[i], .release);
                }
            }
            if (wr.send_flags & verbs.send_signaled != 0) {
                const cqw = qp.cq_wrap;
                while (!cqw.mu.tryLock()) std.atomic.spinLoopHint();
                defer cqw.mu.unlock();
                const err_code = cqw.inject_err.swap(0, .acq_rel);
                cqw.q[cqw.tail % send_depth] = .{
                    .wr_id = wr.wr_id,
                    .status = err_code,
                    .opcode = 0,
                    .vendor_err = if (err_code != 0) 0xde else 0,
                    ._rest = @splat(0),
                };
                cqw.tail += 1;
            }
            cur = wr.next;
        }
        qp.last_wr0_len.store(wr0_len, .monotonic);
        qp.last_wr0_flags.store(wr0_flags, .monotonic);
        qp.last_wr1_len.store(wr1_len, .monotonic);
        qp.last_wr1_flags.store(wr1_flags, .monotonic);
        qp.last_chain_wrs.store(chain_idx, .release);
        const idx = qp.log_idx.fetchAdd(1, .monotonic);
        if (idx < qp.is_relay_log.len) {
            // Tag: 'R' if payload came from recv region (relay), 'S' if from send region (local post)
            qp.is_relay_log[idx] = @intCast(first.wr_id);
        }
        return 0;
    }

    fn fakePollCq(cq_raw: *verbs.Cq, max_n: c_int, out: [*]verbs.Wc) callconv(.c) c_int {
        const cqw: *FakeCq = @fieldParentPtr("cq", cq_raw);
        _ = cqw.polls.fetchAdd(1, .monotonic);
        while (!cqw.mu.tryLock()) std.atomic.spinLoopHint();
        defer cqw.mu.unlock();
        var got: usize = 0;
        const cap: usize = @intCast(max_n);
        while (got < cap and cqw.head < cqw.tail) {
            out[got] = cqw.q[cqw.head % send_depth];
            cqw.head += 1;
            got += 1;
        }
        return @intCast(got);
    }

    fn init(self: *FakeRing4, gpa: std.mem.Allocator, max_bytes: usize) !void {
        const Rec = struct { n_hca: u32 = 4, gid: [verbs.max_hcas][16]u8 = @splat(@splat(0)) };
        const gid = struct {
            fn f(a: u8, b: u8, c: u8, d: u8) [16]u8 {
                return .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a, b, c, d };
            }
        }.f;
        // Exact Ring 2 dual-rail 4-HCA /24 topology (gx10-14, gx10-12, gx10-4, gx10-13)
        const ring4 = [4]Rec{
            .{ .gid = .{ gid(192, 168, 193, 11), gid(192, 168, 191, 12), gid(192, 168, 194, 11), gid(192, 168, 192, 12) } },
            .{ .gid = .{ gid(192, 168, 193, 12), gid(192, 168, 195, 11), gid(192, 168, 194, 12), gid(192, 168, 196, 11) } },
            .{ .gid = .{ gid(192, 168, 195, 12), gid(192, 168, 197, 11), gid(192, 168, 196, 12), gid(192, 168, 198, 11) } },
            .{ .gid = .{ gid(192, 168, 191, 11), gid(192, 168, 197, 12), gid(192, 168, 192, 11), gid(192, 168, 198, 12) } },
        };
        try self.initWithRecords(gpa, max_bytes, &ring4);
    }

    fn initWithRecords(self: *FakeRing4, gpa: std.mem.Allocator, max_bytes: usize, ring4: anytype) !void {
        self.* = .{};
        const lay = Layout.of(max_bytes, 4);
        for (0..4) |r| {
            self.regions[r] = try gpa.alignedAlloc(u8, .fromByteUnits(4096), lay.total);
            @memset(self.regions[r], 0);
        }
        const ctx_ptr: *verbs.Context = @ptrCast(&self.ctx);
        for (0..4) |r| {
            const topo = roce_pairs.topology(ring4, r);
            var g = &self.gathers[r];
            g.* = .{
                .gpa = gpa,
                .d = undefined,
                .lib = undefined,
                .api = undefined,
                .rank = @intCast(r),
                .world = 4,
                .n_hca = ring4[r].n_hca,
                .layout = lay,
                .region = .{ .d = undefined, .bytes = self.regions[r] },
                .region_dev = 0,
                .counters = undefined,
                .module = undefined,
                .f = undefined,
                .f_ar_bf16 = undefined,
                .f_ar_bf16_stage = undefined,
                .f_ar_bf16_wait_reduce = undefined,
                .f_ar_f32_bf16 = undefined,
                .f_rsag_bf16 = undefined,
                .f_rsag_bf16_stage = undefined,
                .f_rsag_bf16_wait_reduce = undefined,
                .f_rsag_f32_bf16 = undefined,
                .f_ar_cm_nq1 = undefined,
                .f_ar_cm_nq3 = undefined,
                .f_rs_halo_stage = undefined,
                .f_rs_halo_wait_reduce = undefined,
                .f_ag_bytes = undefined,
                .f_ag_rows = undefined,
                .f_ag_bytes_stage = undefined,
                .f_ag_bytes_wait_gather = undefined,
                .f_ag_xq_stage = undefined,
                .f_ag_xq_wait_unpack = undefined,
                .f_rs_direct_doorbell = undefined,
                .f_rs_band_wait_reduce = undefined,
                .rsag_enabled = true,
                .max_bytes = max_bytes,
                .plan = topo.plan,
                .ring = topo.ring,
            };
            g.api.ibv_wc_status_str = &fakeWcStatusStr;
            g.running.store(true, .release);
            for (0..ring4[r].n_hca) |h| {
                self.cqs[r][h] = .{ .cq = .{ .context = ctx_ptr } };
                self.mrs[r][h] = .{ .context = ctx_ptr, .pd = undefined, .addr = self.regions[r].ptr, .length = lay.total, .handle = 1, .lkey = 1, .rkey = 1 };
                g.hcas[h] = .{
                    .ctx = ctx_ptr,
                    .mr = &self.mrs[r][h],
                    .cq = &self.cqs[r][h].cq,
                    .max_inline = 512,
                };
                for (0..3) |p| {
                    self.qps[r][h][p] = .{
                        .qp = .{ .context = ctx_ptr, .qp_context = null, .pd = undefined, .send_cq = &self.cqs[r][h].cq, .recv_cq = &self.cqs[r][h].cq, .srq = null, .handle = 1, .qp_num = 1 },
                        .cq_wrap = &self.cqs[r][h],
                        .last_wr_order = &self.order_seq,
                        .is_relay_log = &self.event_log,
                        .log_idx = &self.event_len,
                        .rank = @intCast(r),
                    };
                    g.hcas[h].qp[p] = &self.qps[r][h][p].qp;
                }
            }
            for (0..4) |peer| if (peer != r) {
                const p = peerIndex(r, peer);
                g.peer_addr[p] = @intFromPtr(self.regions[peer].ptr);
                for (0..4) |s| g.peer_rkey[p][s] = 1;
            };
        }
    }

    fn deinit(self: *FakeRing4, gpa: std.mem.Allocator) void {
        for (0..4) |r| gpa.free(self.regions[r]);
    }

    fn totalPosts(self: *const FakeRing4, r: usize) u64 {
        var sum: u64 = 0;
        for (0..4) |h| for (0..3) |p| {
            sum += self.qps[r][h][p].posts.load(.monotonic);
        };
        return sum;
    }

    fn totalPolls(self: *const FakeRing4, r: usize) u64 {
        var sum: u64 = 0;
        for (0..4) |h| sum += self.cqs[r][h].polls.load(.monotonic);
        return sum;
    }
};

test "RoCE ring proxy: single-stripe <=16KiB uses 3 doorbells/rank, mixes cleanly with dual-stripe >16KiB across slot wraps, and batches CQ drains" {
    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 64 << 10);
    defer ring.deinit(gpa);

    var states: [4]ProxyState = @splat(.{});
    // Mix single-stripe (<= 16 KiB) and dual-stripe (> 16 KiB) across 16 seqs (4 full wraps of slots=4)
    const sizes = [_]u32{ 9216, 32, 18432, 9216, 16384, 16400, 9216, 36864, 9216, 9216, 64, 32768, 16384, 16400, 9216, 24576 };
    for (sizes, 1..) |nbytes, seq_u| {
        const seq: u32 = @intCast(seq_u);
        const slot: usize = seq & (slots - 1);
        const before_posts = [4]u64{ ring.totalPosts(0), ring.totalPosts(1), ring.totalPosts(2), ring.totalPosts(3) };
        const before_polls = ring.totalPolls(0);

        // Stage unique deterministic bytes per (rank, seq) into send[slot] and ring GPU doorbell.
        for (0..4) |r| {
            const g = &ring.gathers[r];
            const send_buf = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes];
            for (send_buf, 0..) |*b, idx| b.* = @truncate((r * 73 +% seq * 19 +% idx * 7) & 0xff);
            const c = g.ctrl();
            @atomicStore(u32, &c[layout.c_nbytes + slot], nbytes, .release);
            @atomicStore(u32, &c[layout.c_seq], seq, .release);
        }
        // Drive all 4 proxies until idle (2 passes suffice: hop-1 post + hop-2 relay).
        for (0..6) |_| {
            var any = false;
            for (0..4) |r| {
                if (try ring.gathers[r].proxyStep(&states[r])) any = true;
            }
            if (!any) break;
        }
        // Verify exact doorbell counts: 3 per rank for <= 16 KiB (single-stripe), 6 per rank for > 16 KiB (dual-stripe).
        const want_posts: u64 = if (nbytes <= layout.single_stripe_max) 3 else 6;
        for (0..4) |r| {
            try std.testing.expectEqual(want_posts, ring.totalPosts(r) - before_posts[r]);
        }
        // On seq=1 (9216 B, 3 posts < cq_drain_batch=8), lazy CQ drain must NOT have polled CQs yet!
        if (seq == 1) {
            try std.testing.expectEqual(@as(u64, 0), ring.totalPolls(0) - before_polls);
        }
        // Verify every rank received EVERY peer's exact bytes and matching active stripe flags!
        const eff = layout.effectiveStripes(2, nbytes);
        for (0..4) |dst| {
            const gd = &ring.gathers[dst];
            for (0..4) |src| if (src != dst) {
                const p = peerIndex(dst, src);
                for (0..eff) |st| {
                    const fptr: [*]const u32 = @ptrCast(@alignCast(gd.region.bytes.ptr + gd.layout.flagAt(slot, p, st, 2)));
                    try std.testing.expectEqual(seq, fptr[0]);
                    try std.testing.expectEqual(nbytes, fptr[1]);
                    try std.testing.expectEqual(seq, fptr[2]);
                }
                const got = gd.region.bytes[gd.layout.recvAt(slot, p)..][0..nbytes];
                for (got, 0..) |b, idx| {
                    const want: u8 = @truncate((src * 73 +% seq * 19 +% idx * 7) & 0xff);
                    try std.testing.expectEqual(want, b);
                }
            };
        }
    }
    // Verify lazy CQ drain actually drained completions and explicit CQ error reporting catches errors.
    for (0..4) |r| try ring.gathers[r].drainAll();
    try std.testing.expect(ring.totalPolls(0) > 0);
    // Inject a CQ error on rank 0 HCA 0 and confirm drainAll surfaces ProxyFailed.
    ring.cqs[0][0].inject_err.store(12, .release);
    const seq_err: u32 = sizes.len + 1;
    const c0 = ring.gathers[0].ctrl();
    @atomicStore(u32, &c0[layout.c_nbytes + (seq_err & (slots - 1))], 64, .release);
    @atomicStore(u32, &c0[layout.c_seq], seq_err, .release);
    _ = try ring.gathers[0].proxyStep(&states[0]);
    try std.testing.expectError(error.ProxyFailed, ring.gathers[0].drainAll());
}

test "RoCE ring proxy: polls incoming relay before local doorbell when both are ready" {
    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 16 << 10);
    defer ring.deinit(gpa);

    // Pre-populate rank 1 with BOTH an incoming relay flag from rank 0 (ccw) AND a local GPU doorbell for rank 1.
    const g1 = &ring.gathers[1];
    const p0_at_1 = peerIndex(1, 0);
    const fptr: [*]u32 = @ptrCast(@alignCast(g1.region.bytes.ptr + g1.layout.flagAt(1, p0_at_1, 0, 2)));
    fptr[0] = 1;
    fptr[1] = 64;
    fptr[2] = 1;
    const c1 = g1.ctrl();
    c1[layout.c_nbytes + 1] = 64;
    c1[layout.c_seq] = 1;

    ring.event_len.store(0, .release);
    var st1: ProxyState = .{};
    try std.testing.expect(try g1.proxyStep(&st1));
    // First RDMA write must be the relay to rank 2 (rg.cw), BEFORE local sends to rank 0 and rank 2.
    try std.testing.expectEqual(@as(usize, 3), ring.event_len.load(.acquire));
    try std.testing.expectEqual(@as(u8, 2), ring.event_log[0]); // relay to cw=2 first!
    try std.testing.expectEqual(@as(u8, 0), ring.event_log[1]); // then local post to rank 0
    try std.testing.expectEqual(@as(u8, 2), ring.event_log[2]); // then local post to rank 2
}

test "RoCE control mailbox: 4-rank switchless ring delivers 64 messages across 4 slot wraps with 1-hop relay and credit ACKs" {
    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 16 << 10);
    defer ring.deinit(gpa);

    // Start real proxy threads on all 4 ranks (using fake-verbs in-memory RDMA).
    var threads_arr: [4]std.Thread = undefined;
    for (0..4) |r| {
        threads_arr[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
    }
    defer {
        for (0..4) |r| ring.gathers[r].running.store(false, .release);
        for (0..4) |r| threads_arr[r].join();
    }

    const total_msgs: usize = 64; // 4 full wraps of mbox_slots=16 -> exercises credit flow control & ACK relay!
    const Worker = struct {
        fn followRank(g: *Gather) !void {
            var buf: [layout.mbox_max_payload]u8 = undefined;
            for (0..total_msgs) |m| {
                const want_len: usize = 64 + ((m * 13) % 81) * 4;
                const got_len = try g.mboxRecv(&buf);
                try std.testing.expectEqual(want_len, got_len);
                for (buf[0..got_len], 0..) |b, i| {
                    const want: u8 = @truncate((m * 41 +% i * 17 +% 3) & 0xff);
                    try std.testing.expectEqual(want, b);
                }
            }
            try g.mboxFlush();
        }
    };

    var follower_threads: [3]std.Thread = undefined;
    for (1..4) |r| {
        follower_threads[r - 1] = try std.Thread.spawn(.{}, Worker.followRank, .{&ring.gathers[r]});
    }

    var tx_buf: [layout.mbox_max_payload]u8 = undefined;
    for (0..total_msgs) |m| {
        const len: usize = 64 + ((m * 13) % 81) * 4;
        for (tx_buf[0..len], 0..) |*b, i| b.* = @truncate((m * 41 +% i * 17 +% 3) & 0xff);
        try ring.gathers[0].mboxSend(tx_buf[0..len]);
    }
    try ring.gathers[0].mboxFlush();
    for (0..3) |i| follower_threads[i].join();

    // Confirm inline writes were used for mailbox messages and ACKs (max_inline = 512 >= 400).
    var total_inline: u64 = 0;
    for (0..4) |r| for (0..4) |h| for (0..3) |p| {
        total_inline += ring.qps[r][h][p].inline_wrs.load(.monotonic);
    };
    try std.testing.expect(total_inline >= total_msgs * 6);
}

test "RoCE control mailbox: 2-WR chained commit writes 400B body before 8B inline tail (both inline and DMA body)" {
    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 16 << 10);
    defer ring.deinit(gpa);

    var states: [4]ProxyState = @splat(.{});
    // Case 1: max_inline = 512 >= 400 -> WR1 is 400B inline unsignaled, WR2 is 8B inline signaled (1 doorbell).
    var msg1: [64]u8 = undefined;
    for (&msg1, 0..) |*b, i| b.* = @truncate(i * 11 +% 5);
    try ring.gathers[0].mboxSend(&msg1);
    const posts_before = ring.totalPosts(0);
    try std.testing.expect(try ring.gathers[0].proxyStep(&states[0]));
    // Rank 0 posts to 2 direct neighbors (1 doorbell each = 2 posts total).
    try std.testing.expectEqual(@as(u64, 2), ring.totalPosts(0) - posts_before);
    for ([_]usize{ 1, 3 }) |peer| {
        const p = peerIndex(0, peer);
        const h = ring.gathers[0].plan.pairs[peer].mine[0];
        const qp = &ring.qps[0][h][p];
        try std.testing.expectEqual(@as(u32, 2), qp.last_chain_wrs.load(.acquire));
        try std.testing.expectEqual(@as(u32, layout.mbox_tail_off), qp.last_wr0_len.load(.monotonic));
        try std.testing.expectEqual(verbs.send_inline, qp.last_wr0_flags.load(.monotonic));
        try std.testing.expectEqual(@as(u32, 8), qp.last_wr1_len.load(.monotonic));
        try std.testing.expectEqual(verbs.send_signaled | verbs.send_inline, qp.last_wr1_flags.load(.monotonic));
    }
    // Rank 1 relays to Rank 2 (far) with a 2-WR chain when max_inline = 64 < 400 (WR1 DMA via MR lkey, WR2 inline).
    for (0..4) |h| ring.gathers[1].hcas[h].max_inline = 64;
    try std.testing.expect(try ring.gathers[1].proxyStep(&states[1]));
    {
        const p2 = peerIndex(1, 2);
        const h = ring.gathers[1].plan.pairs[2].mine[0];
        const qp = &ring.qps[1][h][p2];
        try std.testing.expectEqual(@as(u32, 2), qp.last_chain_wrs.load(.acquire));
        try std.testing.expectEqual(@as(u32, layout.mbox_tail_off), qp.last_wr0_len.load(.monotonic));
        try std.testing.expectEqual(@as(u32, 0), qp.last_wr0_flags.load(.monotonic)); // DMA from MR, unsignaled
        try std.testing.expectEqual(@as(u32, 8), qp.last_wr1_len.load(.monotonic));
        try std.testing.expectEqual(verbs.send_signaled | verbs.send_inline, qp.last_wr1_flags.load(.monotonic));
    }
    // All 3 followers receive exact payload.
    for (1..4) |r| {
        var out: [layout.mbox_max_payload]u8 = undefined;
        const n = try ring.gathers[r].mboxRecv(&out);
        try std.testing.expectEqual(@as(usize, 64), n);
        try std.testing.expectEqualSlices(u8, &msg1, out[0..n]);
    }
}

test "RoCE ring proxy: handles seq wrap across 0x80000000 (stripe-1 skip) and 0xFFFFFFFF -> 1 (zero skip)" {
    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 64 << 10);
    defer ring.deinit(gpa);

    // Part A: Stripe-1 dual-stripe relay after > 2^31 single-stripe decodes must NOT skip when f2 -% relay_done is negative as i32.
    var states: [4]ProxyState = @splat(.{});
    const seq_a: u32 = 0x8000_000E; // slot = 2; 0x8000000E -% 10 = 0x80000004 (negative i32!)
    const dual_a: u32 = 36864; // > single_stripe_max (32 KiB) -> dual-stripe
    for (0..4) |r| {
        ring.gathers[r].last_seq = seq_a - 1;
        states[r].relay_done[0][seq_a & (slots - 1)] = 10; // old stripe-0 seq in same slot > 2^31 earlier
        states[r].relay_done[1][seq_a & (slots - 1)] = 10; // old stripe-1 seq in same slot > 2^31 earlier
        const send_buf = ring.gathers[r].region.bytes[ring.gathers[r].layout.send + (seq_a & (slots - 1)) * ring.gathers[r].layout.slot_bytes ..][0..dual_a];
        for (send_buf, 0..) |*b, idx| b.* = @truncate((r * 53 +% idx * 3 +% 1) & 0xff);
        const c = ring.gathers[r].ctrl();
        @atomicStore(u32, &c[layout.c_nbytes + (seq_a & (slots - 1))], dual_a, .release);
        @atomicStore(u32, &c[layout.c_seq], seq_a, .release);
    }
    for (0..6) |_| {
        var any = false;
        for (0..4) |r| if (try ring.gathers[r].proxyStep(&states[r])) {
            any = true;
        };
        if (!any) break;
    }
    for (0..4) |dst| {
        const gd = &ring.gathers[dst];
        for (0..4) |src| if (src != dst) {
            const p = peerIndex(dst, src);
            for (0..2) |st| {
                const fptr: [*]const u32 = @ptrCast(@alignCast(gd.region.bytes.ptr + gd.layout.flagAt(seq_a & (slots - 1), p, st, 2)));
                try std.testing.expectEqual(seq_a, fptr[0]);
                try std.testing.expectEqual(dual_a, fptr[1]);
                try std.testing.expectEqual(seq_a, fptr[2]);
            }
            const got = gd.region.bytes[gd.layout.recvAt(seq_a & (slots - 1), p)..][0..dual_a];
            for (got, 0..) |b, idx| {
                try std.testing.expectEqual(@as(u8, @truncate((src * 53 +% idx * 3 +% 1) & 0xff)), b);
            }
        };
    }

    // Part B: Wrap across 0xFFFFFFFE -> 0xFFFFFFFF -> 1 -> 2 (skipping 0) mixing single-stripe and dual-stripe.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), nextSeq(0xFFFF_FFFE));
    try std.testing.expectEqual(@as(u32, 1), nextSeq(0xFFFF_FFFF));
    try std.testing.expectEqual(@as(u32, 2), nextSeq(1));
    states = @splat(.{});
    for (0..4) |r| {
        ring.gathers[r].last_seq = 0xFFFF_FFFD;
        try ring.gathers[r].drainAll();
    }
    const wrap_seqs = [_]u32{ 0xFFFF_FFFE, 0xFFFF_FFFF, 1, 2 };
    const wrap_sizes = [_]u32{ 9216, 18432, 9216, 18432 };
    for (wrap_seqs, wrap_sizes) |seq, nbytes| {
        const slot: usize = seq & (slots - 1);
        for (0..4) |r| {
            const g = &ring.gathers[r];
            const send_buf = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes];
            for (send_buf, 0..) |*b, idx| b.* = @truncate((r * 37 +% seq *% 13 +% idx * 5) & 0xff);
            const c = g.ctrl();
            @atomicStore(u32, &c[layout.c_nbytes + slot], nbytes, .release);
            @atomicStore(u32, &c[layout.c_seq], seq, .release);
        }
        for (0..6) |_| {
            var any = false;
            for (0..4) |r| if (try ring.gathers[r].proxyStep(&states[r])) {
                any = true;
            };
            if (!any) break;
        }
        const eff = layout.effectiveStripes(2, nbytes);
        for (0..4) |dst| {
            const gd = &ring.gathers[dst];
            for (0..4) |src| if (src != dst) {
                const p = peerIndex(dst, src);
                for (0..eff) |st| {
                    const fptr: [*]const u32 = @ptrCast(@alignCast(gd.region.bytes.ptr + gd.layout.flagAt(slot, p, st, 2)));
                    try std.testing.expectEqual(seq, fptr[0]);
                    try std.testing.expectEqual(nbytes, fptr[1]);
                    try std.testing.expectEqual(seq, fptr[2]);
                }
                const got = gd.region.bytes[gd.layout.recvAt(slot, p)..][0..nbytes];
                for (got, 0..) |b, idx| {
                    try std.testing.expectEqual(@as(u8, @truncate((src * 37 +% seq *% 13 +% idx * 5) & 0xff)), b);
                }
            };
        }
    }
}

test "RoCE control mailbox: Kind.end terminal ACK flush drains CQs on non-multiple-of-4 seq and propagates CQ errors" {
    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 16 << 10);
    defer ring.deinit(gpa);

    var threads_arr: [4]std.Thread = undefined;
    for (0..4) |r| {
        threads_arr[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
    }
    defer {
        for (0..4) |r| ring.gathers[r].running.store(false, .release);
        for (0..4) |r| threads_arr[r].join();
    }

    // Send 5 messages (5 % 4 != 0): message 5 acts as Kind.end; followers must ACK seq 5 immediately in mboxFlush.
    const total_msgs: usize = 5;
    const Worker = struct {
        fn followRank(g: *Gather) !void {
            var buf: [layout.mbox_max_payload]u8 = undefined;
            for (0..total_msgs) |m| {
                const n = try g.mboxRecv(&buf);
                try std.testing.expectEqual(@as(usize, 64), n);
                try std.testing.expectEqual(@as(u8, @intCast(m + 1)), buf[0]);
            }
            try g.mboxFlush();
        }
    };
    var follower_threads: [3]std.Thread = undefined;
    for (1..4) |r| {
        follower_threads[r - 1] = try std.Thread.spawn(.{}, Worker.followRank, .{&ring.gathers[r]});
    }
    var msg: [64]u8 = @splat(0);
    for (0..total_msgs) |m| {
        msg[0] = @intCast(m + 1);
        try ring.gathers[0].mboxSend(&msg);
    }
    try ring.gathers[0].mboxFlush();
    for (0..3) |i| follower_threads[i].join();

    // Rank 0 must have received terminal ACK == 5 from EVERY follower (including far rank 2 via rank 3 ACK relay).
    for (1..4) |r| {
        try std.testing.expectEqual(@as(u64, total_msgs), @atomicLoad(u64, ring.gathers[0].mboxAckPtr(r), .acquire));
    }
    // Every HCA on every rank must have drained to 0 outstanding WRs.
    for (0..4) |r| for (0..4) |h| {
        try std.testing.expectEqual(@as(u32, 0), ring.gathers[r].hcas[h].outstanding);
    };

    // Inject a CQ error on rank 0 HCA 0, send one more message, and confirm mboxFlush propagates ProxyFailed!
    ring.cqs[0][0].inject_err.store(12, .release);
    msg[0] = 99;
    try ring.gathers[0].mboxSend(&msg);
    try std.testing.expectError(error.ProxyFailed, ring.gathers[0].mboxFlush());
}

test "RoCE openHca: rejects QPs with negotiated max_inline_data < 16 cleanly" {
    const FakeVerbs = struct {
        var fake_inline: u32 = 8;
        var dummy_qp: verbs.Qp = undefined;
        fn createQp(_: *verbs.Pd, attr: *verbs.QpInitAttr) callconv(.c) ?*verbs.Qp {
            attr.cap.max_inline_data = fake_inline;
            return &dummy_qp;
        }
        fn modifyQp(_: *verbs.Qp, _: *verbs.QpAttr, _: c_int) callconv(.c) c_int {
            return 0;
        }
    };
    var g: Gather = undefined;
    g.world = 4;
    g.err = @splat(0);
    g.api.ibv_create_qp = &FakeVerbs.createQp;
    g.api.ibv_modify_qp = &FakeVerbs.modifyQp;
    var dummy_pd_mem: u64 = 0;
    const dummy_pd: *verbs.Pd = @ptrCast(&dummy_pd_mem);
    var dummy_cq: verbs.Cq = undefined;

    for ([_]u32{ 0, 8, 12, 15 }) |bad_inline| {
        FakeVerbs.fake_inline = bad_inline;
        var hca: Hca = .{ .pd = dummy_pd, .cq = &dummy_cq };
        try std.testing.expectError(error.HcaFailed, g.createPeerQps(&hca, "rocep1s0f0"));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&g.err, 0), "max_inline_data") != null);
    }
    for ([_]u32{ 16, 64, 512 }) |good_inline| {
        FakeVerbs.fake_inline = good_inline;
        var hca: Hca = .{ .pd = dummy_pd, .cq = &dummy_cq };
        try g.createPeerQps(&hca, "rocep1s0f0");
        try std.testing.expectEqual(good_inline, hca.max_inline);
    }
}

test "RoCE K_CLASSES=6 gridFor & sliced allReduce capacity preserve <= 16 KiB decode and scale to 32 CTAs" {
    // <= 16 KiB decode path stays strictly grid=1, klass=0
    for ([_]usize{ 16, 64, 9216, 16384 }) |b| {
        const gc = gridFor(b);
        try std.testing.expectEqual(@as(u32, 1), gc.grid);
        try std.testing.expectEqual(@as(i32, 0), gc.klass);
    }
    try std.testing.expectEqual(GridClass{ .grid = 2, .klass = 1 }, gridFor(16384 + 16));
    try std.testing.expectEqual(GridClass{ .grid = 4, .klass = 2 }, gridFor(4 * 16384));
    try std.testing.expectEqual(GridClass{ .grid = 8, .klass = 3 }, gridFor(8 * 16384));
    try std.testing.expectEqual(GridClass{ .grid = 16, .klass = 4 }, gridFor(16 * 16384));
    try std.testing.expectEqual(GridClass{ .grid = 32, .klass = 5 }, gridFor(32 * 16384));
    // 18 MiB (2048 x 4608 BF16) saturates 32 CTAs (klass=5 < classes=6)
    const gc18 = gridFor(2048 * 4608 * 2);
    try std.testing.expectEqual(@as(u32, 32), gc18.grid);
    try std.testing.expectEqual(@as(i32, 5), gc18.klass);

    var g: Gather = undefined;
    g.max_bytes = 2048 * 4608 * 2; // 18 MiB
    try std.testing.expect(g.fits(g.max_bytes));
    try std.testing.expect(!g.fits(4096 * 4608 * 2)); // allGather stays capped at slot size
    try std.testing.expect(g.fitsAllReduce(4096 * 4608 * 2)); // 36 MiB BF16 all-reduce slices cleanly
    try std.testing.expect(g.fitsAllReduce(2049 * 4608 * 2)); // 2048 + 1 row tail slices cleanly
    try std.testing.expect(!g.fitsAllReduce(0));
    try std.testing.expect(!g.fitsAllReduce(24));
    try std.testing.expectEqual(@as(usize, 2048 * 4608 * 2), g.maxSliceBytes());
}

test "RoCE RT2-4: 0xFFFFFFFF wrap ordering and doorbell wrap-slot collision fail closed" {
    try std.testing.expect(seqBefore(0xFFFF_FFFF, 1));
    try std.testing.expect(!seqBefore(1, 0xFFFF_FFFF));
    try std.testing.expect(seqBefore(0xFFFF_FFFE, 0xFFFF_FFFF));
    try std.testing.expect(seqBefore(0xFFFF_FFFE, 1));

    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 16 << 10);
    defer ring.deinit(gpa);

    // 3-step batch across wrap: 0xFFFFFFFD -> {0xFFFFFFFE (slot 2), 0xFFFFFFFF (slot 3), 1 (slot 1)} has distinct slots -> OK
    var st0: ProxyState = .{};
    const g0 = &ring.gathers[0];
    g0.last_seq = 0xFFFF_FFFD;
    const c0 = g0.ctrl();
    c0[layout.c_nbytes + 2] = 64;
    c0[layout.c_nbytes + 3] = 64;
    c0[layout.c_nbytes + 1] = 64;
    @atomicStore(u32, &c0[layout.c_seq], 1, .release);
    try std.testing.expect(try g0.proxyStep(&st0));
    try std.testing.expectEqual(@as(u32, 1), g0.last_seq);

    // 4-step batch across wrap: 0xFFFFFFFC -> {0xFFFFFFFD (slot 1), 0xFFFFFFFE (slot 2), 0xFFFFFFFF (slot 3), 1 (slot 1)} collides on slot 1 -> ProxyFailed
    g0.last_seq = 0xFFFF_FFFC;
    @atomicStore(u32, &c0[layout.c_seq], 1, .release);
    try std.testing.expectError(error.ProxyFailed, g0.proxyStep(&st0));
}

test "RoCE RT2-5: mboxFlush propagates error.ExchangeTimedOut on rank 0 and ring ACK relay timeout" {
    const gpa = std.testing.allocator;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, 16 << 10);
    defer ring.deinit(gpa);

    var threads_arr: [4]std.Thread = undefined;
    for (0..4) |r| {
        threads_arr[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
    }
    defer {
        for (0..4) |r| ring.gathers[r].running.store(false, .release);
        for (0..4) |r| threads_arr[r].join();
    }

    // Send 1 message from rank 0 without any follower calling mboxRecv/mboxFlush -> rank 0 ACK wait times out
    var msg: [64]u8 = @splat(0x5a);
    try ring.gathers[0].mboxSend(&msg);
    try std.testing.expectError(error.ExchangeTimedOut, ring.gathers[0].mboxFlushWithTimeout(5 * std.time.ns_per_ms));

    // Rank 3 (ring ACK relay, rg.cw == 0) receives msg 1 while far rank 2 never ACKs -> rank 3 relay ACK wait times out
    var out: [layout.mbox_max_payload]u8 = undefined;
    const got = try ring.gathers[3].mboxRecv(&out);
    try std.testing.expectEqual(@as(usize, 64), got);
    try std.testing.expectError(error.ExchangeTimedOut, ring.gathers[3].mboxFlushWithTimeout(5 * std.time.ns_per_ms));
}

fn testBf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn testF32ToBf16Rn(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

/// Exact canonical stock FP32 rank-ordered (0, 1, 2, 3) BF16 all-reduce reference (matches roce_gather.cu reduce_bf16x8).
fn testRefAllReduceBf16(inputs: [4][]const u16, out: []u16) void {
    for (out, 0..) |*dst, idx| {
        var acc: f32 = 0.0;
        inline for (0..4) |r| acc += testBf16ToF32(inputs[r][idx]);
        dst.* = testF32ToBf16Rn(acc);
    }
}

/// Simulate one GPU rank executing `roce_rsag_bf16` against a live `Gather.proxy` thread (exact 2-chunk pipeline).
fn simGpuRsagBf16(g: *Gather, seq: u32, rgen: u32, in_u16: []const u16, out_u16: []u16) !void {
    const nbytes: u32 = @intCast(in_u16.len * 2);
    const slot: usize = seq & (slots - 1);
    const rtag: u32 = (rgen << 2) | @as(u32, @intCast(slot));
    const c0 = layout.rsagChunk(nbytes, 0);
    const c1 = layout.rsagChunk(nbytes, 1);
    const send_slot = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes];
    const in_bytes = std.mem.sliceAsBytes(in_u16);
    const out_bytes = std.mem.sliceAsBytes(out_u16);
    const ctrl_p = g.ctrl();

    // Step 1: Stage chunk 0 peer quarters (skip own quarter) -> ring C_SEQ with RSAG_NBYTES_FLAG.
    for (0..4) |q| if (q != g.rank) {
        const off = c0.base + q * c0.quarter;
        @memcpy(send_slot[off..][0..c0.quarter], in_bytes[off..][0..c0.quarter]);
    };
    @atomicStore(u32, &ctrl_p[layout.c_nbytes + slot], nbytes | layout.rsag_nbytes_flag, .release);
    @atomicStore(u32, &ctrl_p[layout.c_rsag_seq + slot], seq, .release);
    @atomicStore(u32, &ctrl_p[layout.c_rsag_gen + slot], rgen, .release);
    @atomicStore(u32, &ctrl_p[layout.c_seq], seq, .release);

    // Step 2: Stage chunk 1 peer quarters -> ring C_RSAG_P1_1.
    for (0..4) |q| if (q != g.rank) {
        const off = c1.base + q * c1.quarter;
        @memcpy(send_slot[off..][0..c1.quarter], in_bytes[off..][0..c1.quarter]);
    };
    @atomicStore(u32, &ctrl_p[layout.c_rsag_p1_1 + slot], rtag, .release);

    // Helper: wait 4 RS+AG flags (kind_base .. kind_base + 3) for (slot, chunk, seq).
    const wait4 = struct {
        fn run(gg: *Gather, sl: usize, chunk: usize, kind_base: usize, want_seq: u32) !void {
            var spins: u64 = 0;
            for (0..4) |k| {
                const fptr: [*]const u32 = @ptrCast(@alignCast(gg.region.bytes.ptr + gg.layout.rsagFlagAt(sl, chunk, kind_base + k)));
                while (@atomicLoad(u32, &fptr[3], .acquire) != want_seq or @atomicLoad(u32, &fptr[0], .acquire) != want_seq) {
                    if (gg.failed.load(.acquire)) return error.ProxyFailed;
                    spins += 1;
                    if (spins > 200_000_000) return error.ExchangeTimedOut;
                    std.atomic.spinLoopHint();
                }
            }
        }
    }.run;

    // Steps 3 & 4: Wait P1(chunk), canonically reduce own quarter (rank 0..3 order) into out & send_slot, ring P2(chunk).
    const chunks = [2]layout.RsagChunk{ c0, c1 };
    const p2_words = [2]usize{ layout.c_rsag_p2_0 + slot, layout.c_rsag_p2_1 + slot };
    for (chunks, p2_words, 0..) |ch, p2_word, ci| {
        try wait4(g, slot, ci, 0, seq);
        const own_off = ch.base + @as(usize, g.rank) * ch.quarter;
        const n_elem = ch.quarter / 2;
        const own_in: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, in_bytes[own_off..][0..ch.quarter]));
        const own_out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_bytes[own_off..][0..ch.quarter]));
        const own_send: []u16 = @alignCast(std.mem.bytesAsSlice(u16, send_slot[own_off..][0..ch.quarter]));
        var peer_slices: [3][]const u16 = undefined;
        for (0..3) |p| {
            const p_off = g.layout.recvAt(slot, p) + ch.base;
            peer_slices[p] = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[p_off..][0..ch.quarter]));
        }
        for (0..n_elem) |i| {
            var acc: f32 = 0.0;
            for (0..4) |r| {
                const v = if (r == g.rank) own_in[i] else peer_slices[peerIndex(g.rank, r)][i];
                acc += testBf16ToF32(v);
            }
            const res = testF32ToBf16Rn(acc);
            own_out[i] = res;
            own_send[i] = res;
        }
        @atomicStore(u32, &ctrl_p[p2_word], rtag, .release);
    }

    // Steps 5 & 6: Wait P2(chunk), gather peers' reduced quarters from recv[slot][p][base + 2Q .. +3Q] into out.
    for (chunks, 0..) |ch, ci| {
        try wait4(g, slot, ci, 4, seq);
        for (0..3) |p| {
            const r = senderOf(g.rank, p);
            const src_off = g.layout.recvAt(slot, p) + ch.base + 2 * ch.quarter;
            const dst_off = ch.base + r * ch.quarter;
            @memcpy(out_bytes[dst_off..][0..ch.quarter], g.region.bytes[src_off..][0..ch.quarter]);
        }
    }
}

/// Simulate one GPU rank executing stock `roce_allreduce_bf16` against a live `Gather.proxy` thread.
fn simGpuStockArBf16(g: *Gather, seq: u32, in_u16: []const u16, out_u16: []u16) !void {
    const nbytes: u32 = @intCast(in_u16.len * 2);
    const slot: usize = seq & (slots - 1);
    const send_slot = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes];
    @memcpy(send_slot, std.mem.sliceAsBytes(in_u16));
    const ctrl_p = g.ctrl();
    @atomicStore(u32, &ctrl_p[layout.c_nbytes + slot], nbytes, .release);
    @atomicStore(u32, &ctrl_p[layout.c_seq], seq, .release);

    const eff = layout.effectiveStripes(g.plan.stripes, nbytes);
    var spins: u64 = 0;
    for (0..3) |p| for (0..eff) |st| {
        const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.flagAt(slot, p, st, g.plan.stripes)));
        while (@atomicLoad(u32, &fptr[2], .acquire) != seq or @atomicLoad(u32, &fptr[0], .acquire) != seq) {
            if (g.failed.load(.acquire)) return error.ProxyFailed;
            spins += 1;
            if (spins > 200_000_000) return error.ExchangeTimedOut;
            std.atomic.spinLoopHint();
        }
    };
    var peer_slices: [3][]const u16 = undefined;
    for (0..3) |p| {
        const p_off = g.layout.recvAt(slot, p);
        peer_slices[p] = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[p_off..][0..nbytes]));
    }
    for (0..in_u16.len) |i| {
        var acc: f32 = 0.0;
        for (0..4) |r| {
            const v = if (r == g.rank) in_u16[i] else peer_slices[peerIndex(g.rank, r)][i];
            acc += testBf16ToF32(v);
        }
        out_u16[i] = testF32ToBf16Rn(acc);
    }
}

test "RoCE RS+AG: canUseRsag gating preserves <=16KiB/32-row decode, handles odd rows and tail fallback" {
    var g: Gather = undefined;
    g.world = 4;
    g.ring = .{ .cw = 1, .ccw = 3, .far = 2 };
    g.max_bytes = 2048 * 4608 * 2; // 18 MiB
    g.rsag_enabled = true;

    // Decode & small payloads (< 512 KiB) MUST stay on stock path untouched!
    for ([_]usize{ 16, 64, 9216, 16384, 32 * 4608 * 2, layout.rsag_min_bytes - 128 }) |b| {
        try std.testing.expect(!g.canUseRsag(b));
    }
    // Non-multiple-of-128 tail payloads MUST fall back cleanly to stock AG!
    for ([_]usize{ layout.rsag_min_bytes + 16, layout.rsag_min_bytes + 48, layout.rsag_min_bytes + 64, layout.rsag_min_bytes + 112 }) |b| {
        try std.testing.expect(!g.canUseRsag(b));
    }
    // Large prefill payloads (>= 512 KiB, 128B-aligned, <= maxSliceBytes) use RS+AG, including odd row counts!
    for ([_]usize{ layout.rsag_min_bytes, layout.rsag_min_bytes + 128, 65 * 4608 * 2, 129 * 4608 * 2, 1025 * 4608 * 2, 2048 * 4608 * 2 }) |b| {
        try std.testing.expect(g.canUseRsag(b));
    }
    // > maxSliceBytes (e.g. 4096 rows) slices into <= 18 MiB chunks in allReduce*, so single-slice check is false.
    try std.testing.expect(!g.canUseRsag(2049 * 4608 * 2));
    try std.testing.expect(!g.canUseRsag(4096 * 4608 * 2));

    // Runtime opt-out (TF_ROCE_RSAG=0), non-ring mesh, or world != 4 disable RS+AG cleanly.
    g.rsag_enabled = false;
    try std.testing.expect(!g.canUseRsag(2048 * 4608 * 2));
    g.rsag_enabled = true;
    g.ring = null;
    try std.testing.expect(!g.canUseRsag(2048 * 4608 * 2));
    g.ring = .{ .cw = 1, .ccw = 3, .far = 2 };
    g.world = 2;
    try std.testing.expect(!g.canUseRsag(2048 * 4608 * 2));

    // Verify rgen modular ordering across 30-bit wrap (0x3FFFFFFF -> 1).
    try std.testing.expectEqual(@as(u32, 1), nextRgen(0x3fff_ffff));
    try std.testing.expect(rgenBefore(0x3fff_ffff, 1));
    try std.testing.expect(!rgenBefore(1, 0x3fff_ffff));
    try std.testing.expect(rgenBefore(0x3fff_fffe, 2));
}

test "RoCE RS+AG: 1.75N wire symmetry (0.875N CW + 0.875N CCW), 0 bit diffs on adversarial [2^30, 1, -2^30, 1], permuted ring, and 2-HCA ring" {
    const gpa = std.testing.allocator;
    const Rec = struct { n_hca: u32 = 4, gid: [verbs.max_hcas][16]u8 = @splat(@splat(0)) };
    const gid = struct {
        fn f(a: u8, b: u8, c: u8, d: u8) [16]u8 {
            return .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a, b, c, d };
        }
    }.f;
    // Test 3 topologies: (0) canonical Ring 2 4-HCA, (1) permuted cabling 0-2-1-3-0 4-HCA, (2) single-rail 2-HCA ring.
    const topo_recs = [3][4]Rec{
        .{
            .{ .gid = .{ gid(192, 168, 193, 11), gid(192, 168, 191, 12), gid(192, 168, 194, 11), gid(192, 168, 192, 12) } },
            .{ .gid = .{ gid(192, 168, 193, 12), gid(192, 168, 195, 11), gid(192, 168, 194, 12), gid(192, 168, 196, 11) } },
            .{ .gid = .{ gid(192, 168, 195, 12), gid(192, 168, 197, 11), gid(192, 168, 196, 12), gid(192, 168, 198, 11) } },
            .{ .gid = .{ gid(192, 168, 191, 11), gid(192, 168, 197, 12), gid(192, 168, 192, 11), gid(192, 168, 198, 12) } },
        },
        .{
            // Cycle 0 - 2 - 1 - 3 - 0 (non-canonical rank permutation!)
            .{ .gid = .{ gid(10, 50, 1, 1), gid(10, 50, 4, 2), gid(10, 51, 1, 1), gid(10, 51, 4, 2) } },
            .{ .gid = .{ gid(10, 50, 2, 2), gid(10, 50, 3, 1), gid(10, 51, 2, 2), gid(10, 51, 3, 1) } },
            .{ .gid = .{ gid(10, 50, 1, 2), gid(10, 50, 2, 1), gid(10, 51, 1, 2), gid(10, 51, 2, 1) } },
            .{ .gid = .{ gid(10, 50, 3, 2), gid(10, 50, 4, 1), gid(10, 51, 3, 2), gid(10, 51, 4, 1) } },
        },
        .{
            // Single-rail 2-HCA ring (stripes == 1)
            .{ .n_hca = 2, .gid = .{ gid(10, 60, 0, 1), gid(10, 60, 3, 2), @splat(0), @splat(0) } },
            .{ .n_hca = 2, .gid = .{ gid(10, 60, 0, 2), gid(10, 60, 1, 1), @splat(0), @splat(0) } },
            .{ .n_hca = 2, .gid = .{ gid(10, 60, 1, 2), gid(10, 60, 2, 1), @splat(0), @splat(0) } },
            .{ .n_hca = 2, .gid = .{ gid(10, 60, 2, 2), gid(10, 60, 3, 1), @splat(0), @splat(0) } },
        },
    };

    const nbytes: usize = 65536; // 64 KiB -> 32768 BF16 elements (all 4 quarters & 8 eighths richly populated)
    const n_elem = nbytes / 2;
    var inputs_buf: [4][]u16 = undefined;
    var outputs_buf: [4][]u16 = undefined;
    for (0..4) |r| {
        inputs_buf[r] = try gpa.alloc(u16, n_elem);
        outputs_buf[r] = try gpa.alloc(u16, n_elem);
    }
    defer for (0..4) |r| {
        gpa.free(inputs_buf[r]);
        gpa.free(outputs_buf[r]);
    };
    const ref_out = try gpa.alloc(u16, n_elem);
    defer gpa.free(ref_out);

    // Populate adversarial non-associative FP vectors + signed zeros + PRNG BF16 across ALL 4 quarters of BOTH chunks!
    const adv = [6][4]u16{
        .{ 0x4e80, 0x3f80, 0xce80, 0x3f80 }, // [ 2^30,  1.0, -2^30,  1.0] -> canonical rank order MUST yield 1.0 (0x3f80)!
        .{ 0x3f80, 0x4e80, 0x3f80, 0xce80 }, // [  1.0, 2^30,   1.0, -2^30] -> canonical MUST yield 0.0!
        .{ 0x4e80, 0xce80, 0x3f80, 0x3f80 }, // [ 2^30,-2^30,   1.0,  1.0] -> canonical MUST yield 2.0 (0x4000)!
        .{ 0x8000, 0x8000, 0x8000, 0x8000 }, // [-0.0, -0.0, -0.0, -0.0] -> 0.0 + (-0.0) = +0.0
        .{ 0x0001, 0x3f80, 0xbf80, 0x0001 }, // subnormals + cancellation
        .{ 0x4780, 0x3c00, 0xc780, 0x3c00 }, // [65536, 0.0078125, -65536, 0.0078125] -> non-associative
    };
    var prng = std.Random.DefaultPrng.init(0x175a_beef_cafe_0101);
    const rng = prng.random();
    for (0..n_elem) |i| {
        if (i % 16 < 6) {
            const pat = adv[i % 16];
            for (0..4) |r| inputs_buf[r][i] = pat[r];
        } else {
            for (0..4) |r| {
                const raw: f32 = (@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -2048, 2048)))) * 0.0625;
                inputs_buf[r][i] = testF32ToBf16Rn(raw);
            }
        }
    }
    testRefAllReduceBf16(.{ inputs_buf[0], inputs_buf[1], inputs_buf[2], inputs_buf[3] }, ref_out);
    // Sanity check that our adversarial element 0 really catches non-canonical order: MUST be 1.0 (0x3f80)!
    try std.testing.expectEqual(@as(u16, 0x3f80), ref_out[0]);

    for (topo_recs, 0..) |recs, topo_idx| {
        var ring: FakeRing4 = undefined;
        try ring.initWithRecords(gpa, nbytes, &recs);
        defer ring.deinit(gpa);

        var proxies: [4]std.Thread = undefined;
        for (0..4) |r| proxies[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
        defer {
            for (0..4) |r| ring.gathers[r].running.store(false, .release);
            for (0..4) |r| proxies[r].join();
        }

        const Worker = struct {
            fn run(g: *Gather, inp: []const u16, outp: []u16) !void {
                try simGpuRsagBf16(g, 1, 1, inp, outp);
            }
        };
        var gpu_threads: [4]std.Thread = undefined;
        for (0..4) |r| {
            @memset(outputs_buf[r], 0xdead);
            gpu_threads[r] = try std.Thread.spawn(.{}, Worker.run, .{ &ring.gathers[r], inputs_buf[r], outputs_buf[r] });
        }
        for (0..4) |r| gpu_threads[r].join();

        // 1. Verify 0 BIT DIFFS across ALL 4 ranks vs canonical stock reference!
        for (0..4) |r| {
            try std.testing.expectEqualSlices(u16, ref_out, outputs_buf[r]);
        }

        // 2. Verify EXACT 1.75N data wire volume per rank (0.875N CW + 0.875N CCW) and unidirectional HCAs on dual-rail!
        const want_cw: u64 = (nbytes * 7) / 8; // 0.875 * N
        const want_ccw: u64 = (nbytes * 7) / 8; // 0.875 * N
        for (0..4) |r| {
            const g = &ring.gathers[r];
            const rg = g.ring.?;
            const cw_p = peerIndex(r, rg.cw);
            const ccw_p = peerIndex(r, rg.ccw);
            const cw_h = g.plan.pairs[rg.cw].mine[0];
            const ccw_h = g.plan.pairs[rg.ccw].mine[g.rsagCcwStripe()];
            const cw_bytes = ring.qps[r][cw_h][cw_p].data_bytes_sent.load(.acquire);
            const ccw_bytes = ring.qps[r][ccw_h][ccw_p].data_bytes_sent.load(.acquire);
            try std.testing.expectEqual(want_cw, cw_bytes);
            try std.testing.expectEqual(want_ccw, ccw_bytes);
            var total_data: u64 = 0;
            for (0..g.n_hca) |h| for (0..3) |p| {
                total_data += ring.qps[r][h][p].data_bytes_sent.load(.acquire);
            };
            try std.testing.expectEqual(want_cw + want_ccw, total_data); // EXACTLY 1.750 * N!
            // On 4-HCA dual-rail topologies, the 2 RX-only HCAs must transmit 0 bytes!
            if (topo_idx < 2) {
                for (0..4) |h| if (h != cw_h and h != ccw_h) {
                    for (0..3) |p| try std.testing.expectEqual(@as(u64, 0), ring.qps[r][h][p].data_bytes_sent.load(.acquire));
                };
            }
        }
    }
}

test "RoCE RS+AG: odd-K 128B splits and odd row counts (65, 129, 1025, 2049-slice) produce 0 bit diffs vs stock AG" {
    const gpa = std.testing.allocator;
    // Test odd-K (bytes % 256 == 128, asymmetric k0 = k1 + 1) AND real Inkling2 odd-row geometries (65 rows = 599,040 B)!
    const max_test_bytes: usize = 65 * 4608 * 2; // 599,040 B (>= 512 KiB!)
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, max_test_bytes);
    defer ring.deinit(gpa);

    var proxies: [4]std.Thread = undefined;
    for (0..4) |r| proxies[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
    defer {
        for (0..4) |r| ring.gathers[r].running.store(false, .release);
        for (0..4) |r| proxies[r].join();
    }

    // Odd-K (384 B, 640 B, 2176 B) + real 65-row Inkling2 prefill (599,040 B) + 1-row tail (9216 B stock AG)
    const cases = [_]struct { bytes: usize, is_rsag: bool }{
        .{ .bytes = 128 * 3, .is_rsag = true }, // K=3 -> k0=2, k1=1 (asymmetric!)
        .{ .bytes = 128 * 5, .is_rsag = true }, // K=5 -> k0=3, k1=2
        .{ .bytes = 128 * 17, .is_rsag = true }, // K=17 -> k0=9, k1=8
        .{ .bytes = 65 * 4608 * 2, .is_rsag = true }, // 65 rows (599,040 B)
        .{ .bytes = 9216, .is_rsag = false }, // 2049-row tail (1 row -> stock single-stripe)
    };
    var inputs: [4][]u16 = undefined;
    var outputs: [4][]u16 = undefined;
    for (0..4) |r| {
        inputs[r] = try gpa.alloc(u16, max_test_bytes / 2);
        outputs[r] = try gpa.alloc(u16, max_test_bytes / 2);
    }
    defer for (0..4) |r| {
        gpa.free(inputs[r]);
        gpa.free(outputs[r]);
    };
    const ref_out = try gpa.alloc(u16, max_test_bytes / 2);
    defer gpa.free(ref_out);

    var seq: u32 = 0;
    var rgen: u32 = 0;
    for (cases) |tc| {
        seq = nextSeq(seq);
        if (tc.is_rsag) rgen = nextRgen(rgen);
        const n_elem = tc.bytes / 2;
        for (0..4) |r| {
            for (0..n_elem) |i| {
                // Mix adversarial [2^30, 1, -2^30, 1] at every quarter boundary + deterministic BF16 elsewhere
                if (i % 64 == 0) {
                    const pat = [4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 };
                    inputs[r][i] = pat[r];
                } else {
                    const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 29 +% i * 11 +% seq * 7) % 199)) - 99)) * 0.125;
                    inputs[r][i] = testF32ToBf16Rn(v);
                }
            }
            @memset(outputs[r][0..n_elem], 0);
        }
        testRefAllReduceBf16(.{ inputs[0][0..n_elem], inputs[1][0..n_elem], inputs[2][0..n_elem], inputs[3][0..n_elem] }, ref_out[0..n_elem]);

        const Runner = struct {
            fn go(g: *Gather, s: u32, rg: u32, rsag: bool, inp: []const u16, outp: []u16) !void {
                if (rsag) try simGpuRsagBf16(g, s, rg, inp, outp) else try simGpuStockArBf16(g, s, inp, outp);
            }
        };
        var threads_arr: [4]std.Thread = undefined;
        for (0..4) |r| {
            threads_arr[r] = try std.Thread.spawn(.{}, Runner.go, .{ &ring.gathers[r], seq, rgen, tc.is_rsag, inputs[r][0..n_elem], outputs[r][0..n_elem] });
        }
        for (0..4) |r| threads_arr[r].join();
        for (0..4) |r| try std.testing.expectEqualSlices(u16, ref_out[0..n_elem], outputs[r][0..n_elem]);
    }
}

test "RoCE RS+AG: 200-iter multi-threaded mixed decode/prefill + 0xFFFFFFFC..4 epoch wrap + 30-bit rgen wrap stress test" {
    const gpa = std.testing.allocator;
    const max_bytes: usize = 32768;
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, max_bytes);
    defer ring.deinit(gpa);

    // Phase A: 200 back-to-back mixed collectives (single-stripe decode, dual-stripe AG, and RS+AG) under 4 live proxies + 4 concurrent skewed GPU threads!
    var proxies: [4]std.Thread = undefined;
    for (0..4) |r| proxies[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
    defer {
        for (0..4) |r| ring.gathers[r].running.store(false, .release);
        for (0..4) |r| proxies[r].join();
    }

    const total_iters: usize = 200;
    const schedule = [5]struct { bytes: usize, rsag: bool }{
        .{ .bytes = 9216, .rsag = false }, // decode single-stripe (1 row)
        .{ .bytes = 32768, .rsag = true }, // prefill RS+AG (even K)
        .{ .bytes = 16384, .rsag = false }, // decode boundary single-stripe
        .{ .bytes = 18432, .rsag = false }, // > 16 KiB dual-stripe stock AG
        .{ .bytes = 128 * 13, .rsag = true }, // odd-K RS+AG (k0=7, k1=6)
    };

    const Shared = struct {
        ring_p: *FakeRing4,
        fail_count: std.atomic.Value(u32) = .init(0),
        fn rankWorker(self: *@This(), r: usize) void {
            var in_buf: [max_bytes / 2]u16 = undefined;
            var out_buf: [max_bytes / 2]u16 = undefined;
            var seq: u32 = 0;
            var rgen: u32 = 0;
            for (0..total_iters) |iter| {
                const sc = schedule[iter % schedule.len];
                seq = nextSeq(seq);
                if (sc.rsag) rgen = nextRgen(rgen);
                const n_elem = sc.bytes / 2;
                // Deterministic per-(rank, iter, idx) BF16 pattern with intentional skew on (iter + r) % 4 == 0
                if ((iter + r) % 4 == 0) std.Thread.yield() catch {};
                for (0..n_elem) |i| {
                    if (i == 0 or i == n_elem - 1) {
                        const pat = [4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 };
                        in_buf[i] = pat[r];
                    } else {
                        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 17 +% iter * 13 +% i * 5) % 127)) - 63)) * 0.25;
                        in_buf[i] = testF32ToBf16Rn(v);
                    }
                }
                @memset(out_buf[0..n_elem], 0xbeef);
                const res = if (sc.rsag)
                    simGpuRsagBf16(&self.ring_p.gathers[r], seq, rgen, in_buf[0..n_elem], out_buf[0..n_elem])
                else
                    simGpuStockArBf16(&self.ring_p.gathers[r], seq, in_buf[0..n_elem], out_buf[0..n_elem]);
                if (res) |_| {
                    // Independently verify canonical reference for every single element on every single iteration!
                    for (0..n_elem) |i| {
                        var acc: f32 = 0.0;
                        for (0..4) |rk| {
                            const b: u16 = if (i == 0 or i == n_elem - 1)
                                ([4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 })[rk]
                            else
                                testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((rk * 17 +% iter * 13 +% i * 5) % 127)) - 63)) * 0.25);
                            acc += testBf16ToF32(b);
                        }
                        if (out_buf[i] != testF32ToBf16Rn(acc)) {
                            _ = self.fail_count.fetchAdd(1, .acq_rel);
                            return;
                        }
                    }
                } else |_| {
                    _ = self.fail_count.fetchAdd(1, .acq_rel);
                    return;
                }
            }
        }
    };
    var shared: Shared = .{ .ring_p = &ring };
    var workers: [4]std.Thread = undefined;
    for (0..4) |r| workers[r] = try std.Thread.spawn(.{}, Shared.rankWorker, .{ &shared, r });
    for (0..4) |r| workers[r].join();
    try std.testing.expectEqual(@as(u32, 0), shared.fail_count.load(.acquire));

    // Phase B: Synchronous epoch wrap around 0xFFFFFFFC..0x00000004 + 30-bit rgen wrap around 0x3FFFFFFE..2
    // PLUS same-seq (seq=1) after 2^32 - 1 intervening decode calls (distinct rgen) anti-aliasing check!
    var ring_w: FakeRing4 = undefined;
    try ring_w.init(gpa, max_bytes);
    defer ring_w.deinit(gpa);
    var states: [4]ProxyState = @splat(.{});
    for (0..4) |r| ring_w.gathers[r].last_seq = 0xFFFF_FFFB;

    const wrap_seq = [_]u32{ 0xFFFF_FFFC, 0xFFFF_FFFD, 0xFFFF_FFFE, 0xFFFF_FFFF, 1, 2, 3, 4 };
    const wrap_rsag = [_]bool{ true, false, true, true, false, true, true, false };
    var rg_cur: u32 = 0x3fff_fffd;
    var w_in: [4][4096]u16 = undefined;
    var w_out: [4][4096]u16 = undefined;
    var w_ref: [4096]u16 = undefined;

    for (wrap_seq, wrap_rsag) |s, is_rsag| {
        const nbytes: usize = if (is_rsag) 8192 else 4096;
        const n_elem = nbytes / 2;
        if (is_rsag) rg_cur = nextRgen(rg_cur);
        const slot: usize = s & (slots - 1);
        for (0..4) |r| {
            for (0..n_elem) |i| {
                w_in[r][i] = if (i == 0) ([4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 })[r] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((r * 23 +% (s & 255) * 7 +% i) % 97)) - 48)) * 0.5);
            }
        }
        testRefAllReduceBf16(.{ w_in[0][0..n_elem], w_in[1][0..n_elem], w_in[2][0..n_elem], w_in[3][0..n_elem] }, w_ref[0..n_elem]);

        if (!is_rsag) {
            for (0..4) |r| {
                const g = &ring_w.gathers[r];
                @memcpy(g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes], std.mem.sliceAsBytes(w_in[r][0..n_elem]));
                const cp = g.ctrl();
                @atomicStore(u32, &cp[layout.c_nbytes + slot], @intCast(nbytes), .release);
                @atomicStore(u32, &cp[layout.c_seq], s, .release);
            }
            for (0..8) |_| {
                var any = false;
                for (0..4) |r| if (try ring_w.gathers[r].proxyStep(&states[r])) {
                    any = true;
                };
                if (!any) break;
            }
            for (0..4) |r| {
                try simGpuStockArBf16(&ring_w.gathers[r], s, w_in[r][0..n_elem], w_out[r][0..n_elem]);
                try std.testing.expectEqualSlices(u16, w_ref[0..n_elem], w_out[r][0..n_elem]);
            }
        } else {
            const c0 = layout.rsagChunk(nbytes, 0);
            const c1 = layout.rsagChunk(nbytes, 1);
            const rtag: u32 = (rg_cur << 2) | @as(u32, @intCast(slot));
            // Phase 1 stage + doorbells
            for (0..4) |r| {
                const g = &ring_w.gathers[r];
                const send_s = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes];
                @memcpy(send_s, std.mem.sliceAsBytes(w_in[r][0..n_elem]));
                const cp = g.ctrl();
                @atomicStore(u32, &cp[layout.c_nbytes + slot], @as(u32, @intCast(nbytes)) | layout.rsag_nbytes_flag, .release);
                @atomicStore(u32, &cp[layout.c_rsag_seq + slot], s, .release);
                @atomicStore(u32, &cp[layout.c_rsag_gen + slot], rg_cur, .release);
                @atomicStore(u32, &cp[layout.c_seq], s, .release);
                @atomicStore(u32, &cp[layout.c_rsag_p1_1 + slot], rtag, .release);
            }
            for (0..10) |_| {
                var any = false;
                for (0..4) |r| if (try ring_w.gathers[r].proxyStep(&states[r])) {
                    any = true;
                };
                if (!any) break;
            }
            // Local canonical reduce + Phase 2 doorbells
            for (0..4) |r| {
                const g = &ring_w.gathers[r];
                const send_s = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes];
                const out_b = std.mem.sliceAsBytes(w_out[r][0..n_elem]);
                const in_b = std.mem.sliceAsBytes(w_in[r][0..n_elem]);
                for ([_]layout.RsagChunk{ c0, c1 }, [_]usize{ layout.c_rsag_p2_0 + slot, layout.c_rsag_p2_1 + slot }, 0..) |ch, p2w, ci| {
                    for (0..4) |k| {
                        const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot, ci, k)));
                        try std.testing.expectEqual(s, fptr[3]);
                        try std.testing.expectEqual(s, fptr[0]);
                    }
                    const own_off = ch.base + r * ch.quarter;
                    const own_in: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, in_b[own_off..][0..ch.quarter]));
                    const own_out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_b[own_off..][0..ch.quarter]));
                    const own_send: []u16 = @alignCast(std.mem.bytesAsSlice(u16, send_s[own_off..][0..ch.quarter]));
                    for (0..ch.quarter / 2) |i| {
                        var acc: f32 = 0.0;
                        for (0..4) |rk| {
                            const v = if (rk == r) own_in[i] else blk: {
                                const p = peerIndex(r, rk);
                                const ps: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[g.layout.recvAt(slot, p) + ch.base ..][0..ch.quarter]));
                                break :blk ps[i];
                            };
                            acc += testBf16ToF32(v);
                        }
                        const res = testF32ToBf16Rn(acc);
                        own_out[i] = res;
                        own_send[i] = res;
                    }
                    @atomicStore(u32, &g.ctrl()[p2w], rtag, .release);
                }
            }
            for (0..10) |_| {
                var any = false;
                for (0..4) |r| if (try ring_w.gathers[r].proxyStep(&states[r])) {
                    any = true;
                };
                if (!any) break;
            }
            // Verify Phase 2 flags + gather + rsag_active_mask returned cleanly to 0!
            for (0..4) |r| {
                const g = &ring_w.gathers[r];
                const out_b = std.mem.sliceAsBytes(w_out[r][0..n_elem]);
                for ([_]layout.RsagChunk{ c0, c1 }, 0..) |ch, ci| {
                    for (4..8) |k| {
                        const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot, ci, k)));
                        try std.testing.expectEqual(s, fptr[3]);
                        try std.testing.expectEqual(s, fptr[0]);
                    }
                    for (0..3) |p| {
                        const rk = senderOf(r, p);
                        @memcpy(out_b[ch.base + rk * ch.quarter ..][0..ch.quarter], g.region.bytes[g.layout.recvAt(slot, p) + ch.base + 2 * ch.quarter ..][0..ch.quarter]);
                    }
                }
                try std.testing.expectEqualSlices(u16, w_ref[0..n_elem], w_out[r][0..n_elem]);
                try std.testing.expectEqual(@as(u4, 0), states[r].rsag_active_mask);
            }
        }
    }
    // Verify 30-bit rgen actually wrapped cleanly across 0x3FFFFFFE -> 0x3FFFFFFF -> 1 -> 2 -> 3!
    try std.testing.expectEqual(@as(u32, 3), rg_cur);
}

test "RoCE split-phase async: gridForAsync caps at 8 CTAs, stage+wait_reduce bit-exact across odd rows (128, 129, 255, 1024)" {
    // 1. Verify gridForAsync leaves small payloads unchanged and caps large payloads at max_async_blocks (8 CTAs).
    try std.testing.expectEqual(GridClass{ .grid = 1, .klass = 0 }, gridForAsync(9216));
    try std.testing.expectEqual(GridClass{ .grid = 1, .klass = 0 }, gridForAsync(16384));
    try std.testing.expectEqual(GridClass{ .grid = 4, .klass = 2 }, gridForAsync(64 * 1024));
    try std.testing.expectEqual(GridClass{ .grid = 8, .klass = 3 }, gridForAsync(512 * 1024));
    try std.testing.expectEqual(GridClass{ .grid = 8, .klass = 3 }, gridForAsync(2048 * 4608 * 2));
    try std.testing.expectEqual(GridClass{ .grid = 2, .klass = 1 }, gridForAsyncCap(2048 * 4608 * 2, 2));
    try std.testing.expectEqual(GridClass{ .grid = 4, .klass = 2 }, gridForAsyncCap(2048 * 4608 * 2, 4));
    try std.testing.expectEqual(GridClass{ .grid = 8, .klass = 3 }, gridForAsyncCap(2048 * 4608 * 2, 8));
    try std.testing.expectEqual(gridFor(2048 * 4608 * 2), gridForAsyncCap(2048 * 4608 * 2, 0));
    try std.testing.expectEqual(GridClass{ .grid = 32, .klass = 5 }, gridFor(2048 * 4608 * 2));

    // 2. Verify canSplitAllReduce gating.
    var g_gate: Gather = undefined;
    g_gate.max_bytes = 2048 * 4608 * 2;
    try std.testing.expect(!g_gate.canSplitAllReduce(0));
    try std.testing.expect(!g_gate.canSplitAllReduce(24));
    try std.testing.expect(g_gate.canSplitAllReduce(128 * 4608 * 2));
    try std.testing.expect(g_gate.canSplitAllReduce(2048 * 4608 * 2));
    try std.testing.expect(!g_gate.canSplitAllReduce(2049 * 4608 * 2));

    // 3. Simulate split-phase (Main stream stage -> event -> Side.hi wait_reduce) across 4 ranks & live proxies
    //    covering odd/aligned row counts (128, 129, 255 rows at H=4608) + interleaved decode (1 row).
    const gpa = std.testing.allocator;
    const max_test_bytes: usize = 255 * 4608 * 2; // 2,350,080 B (>= 512 KiB, 128B aligned)
    var ring: FakeRing4 = undefined;
    try ring.init(gpa, max_test_bytes);
    defer ring.deinit(gpa);

    var proxies: [4]std.Thread = undefined;
    for (0..4) |r| proxies[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
    defer {
        for (0..4) |r| ring.gathers[r].running.store(false, .release);
        for (0..4) |r| proxies[r].join();
    }

    const row_cases = [_]struct { rows: usize, rsag: bool }{
        .{ .rows = 128, .rsag = true },
        .{ .rows = 1, .rsag = false }, // interleaved decode
        .{ .rows = 129, .rsag = true },
        .{ .rows = 255, .rsag = true },
        .{ .rows = 16, .rsag = false }, // small stock split-phase
    };
    var inputs: [4][]u16 = undefined;
    var outputs: [4][]u16 = undefined;
    for (0..4) |r| {
        inputs[r] = try gpa.alloc(u16, max_test_bytes / 2);
        outputs[r] = try gpa.alloc(u16, max_test_bytes / 2);
    }
    defer for (0..4) |r| {
        gpa.free(inputs[r]);
        gpa.free(outputs[r]);
    };
    const ref_out = try gpa.alloc(u16, max_test_bytes / 2);
    defer gpa.free(ref_out);

    var seq: u32 = 0;
    var rgen: u32 = 0;
    for (row_cases) |tc| {
        seq = nextSeq(seq);
        if (tc.rsag) rgen = nextRgen(rgen);
        const nbytes = tc.rows * 4608 * 2;
        const n_elem = nbytes / 2;
        for (0..4) |r| {
            for (0..n_elem) |i| {
                if (i % 128 == 0) {
                    const pat = [4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 }; // adversarial non-associative
                    inputs[r][i] = pat[r];
                } else {
                    const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 31 +% i * 7 +% seq * 19) % 211)) - 105)) * 0.125;
                    inputs[r][i] = testF32ToBf16Rn(v);
                }
            }
            @memset(outputs[r][0..n_elem], 0xdead);
        }
        testRefAllReduceBf16(.{ inputs[0][0..n_elem], inputs[1][0..n_elem], inputs[2][0..n_elem], inputs[3][0..n_elem] }, ref_out[0..n_elem]);

        // Phase 1 (Main stream): stage + ring doorbell ONLY, return immediately while RDMA runs in background!
        for (0..4) |r| {
            const g = &ring.gathers[r];
            const slot: usize = seq & (slots - 1);
            const send_slot = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nbytes];
            const in_bytes = std.mem.sliceAsBytes(inputs[r][0..n_elem]);
            const ctrl_p = g.ctrl();
            if (tc.rsag) {
                const c0 = layout.rsagChunk(nbytes, 0);
                const c1 = layout.rsagChunk(nbytes, 1);
                const rtag: u32 = (rgen << 2) | @as(u32, @intCast(slot));
                for (0..4) |q| if (q != r) {
                    const off = c0.base + q * c0.quarter;
                    @memcpy(send_slot[off..][0..c0.quarter], in_bytes[off..][0..c0.quarter]);
                };
                @atomicStore(u32, &ctrl_p[layout.c_nbytes + slot], @as(u32, @intCast(nbytes)) | layout.rsag_nbytes_flag, .release);
                @atomicStore(u32, &ctrl_p[layout.c_rsag_seq + slot], seq, .release);
                @atomicStore(u32, &ctrl_p[layout.c_rsag_gen + slot], rgen, .release);
                @atomicStore(u32, &ctrl_p[layout.c_seq], seq, .release);
                for (0..4) |q| if (q != r) {
                    const off = c1.base + q * c1.quarter;
                    @memcpy(send_slot[off..][0..c1.quarter], in_bytes[off..][0..c1.quarter]);
                };
                @atomicStore(u32, &ctrl_p[layout.c_rsag_p1_1 + slot], rtag, .release);
            } else {
                @memcpy(send_slot, in_bytes);
                @atomicStore(u32, &ctrl_p[layout.c_nbytes + slot], @intCast(nbytes), .release);
                @atomicStore(u32, &ctrl_p[layout.c_seq], seq, .release);
            }
        }

        // Phase 2 (Side.hi stream): wait flags + canonical reduce + P2 broadcast/gather in separate worker threads!
        const WaitReduce = struct {
            fn run(g: *Gather, s: u32, rg: u32, is_rsag: bool, inp: []const u16, outp: []u16) !void {
                const nb: usize = inp.len * 2;
                const slot: usize = s & (slots - 1);
                const ctrl_p = g.ctrl();
                if (!is_rsag) {
                    const eff = layout.effectiveStripes(g.plan.stripes, nb);
                    var spins: u64 = 0;
                    for (0..3) |p| for (0..eff) |st| {
                        const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.flagAt(slot, p, st, g.plan.stripes)));
                        while (@atomicLoad(u32, &fptr[2], .acquire) != s or @atomicLoad(u32, &fptr[0], .acquire) != s) {
                            if (g.failed.load(.acquire)) return error.ProxyFailed;
                            spins += 1;
                            if (spins > 200_000_000) return error.ExchangeTimedOut;
                            std.atomic.spinLoopHint();
                        }
                    };
                    var peer_slices: [3][]const u16 = undefined;
                    for (0..3) |p| peer_slices[p] = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[g.layout.recvAt(slot, p) ..][0..nb]));
                    for (0..inp.len) |i| {
                        var acc: f32 = 0.0;
                        for (0..4) |rk| acc += testBf16ToF32(if (rk == g.rank) inp[i] else peer_slices[peerIndex(g.rank, rk)][i]);
                        outp[i] = testF32ToBf16Rn(acc);
                    }
                    return;
                }
                const c0 = layout.rsagChunk(nb, 0);
                const c1 = layout.rsagChunk(nb, 1);
                const rtag: u32 = (rg << 2) | @as(u32, @intCast(slot));
                const send_slot = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nb];
                const in_b = std.mem.sliceAsBytes(inp);
                const out_b = std.mem.sliceAsBytes(outp);
                const wait4 = struct {
                    fn go(gg: *Gather, sl: usize, chunk: usize, kind_base: usize, want_seq: u32) !void {
                        var spins: u64 = 0;
                        for (0..4) |k| {
                            const fptr: [*]const u32 = @ptrCast(@alignCast(gg.region.bytes.ptr + gg.layout.rsagFlagAt(sl, chunk, kind_base + k)));
                            while (@atomicLoad(u32, &fptr[3], .acquire) != want_seq or @atomicLoad(u32, &fptr[0], .acquire) != want_seq) {
                                if (gg.failed.load(.acquire)) return error.ProxyFailed;
                                spins += 1;
                                if (spins > 200_000_000) return error.ExchangeTimedOut;
                                std.atomic.spinLoopHint();
                            }
                        }
                    }
                }.go;
                const chunks = [2]layout.RsagChunk{ c0, c1 };
                const p2w = [2]usize{ layout.c_rsag_p2_0 + slot, layout.c_rsag_p2_1 + slot };
                for (chunks, p2w, 0..) |ch, pw, ci| {
                    try wait4(g, slot, ci, 0, s);
                    const own_off = ch.base + @as(usize, g.rank) * ch.quarter;
                    const own_in: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, in_b[own_off..][0..ch.quarter]));
                    const own_out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_b[own_off..][0..ch.quarter]));
                    const own_send: []u16 = @alignCast(std.mem.bytesAsSlice(u16, send_slot[own_off..][0..ch.quarter]));
                    var ps: [3][]const u16 = undefined;
                    for (0..3) |p| ps[p] = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[g.layout.recvAt(slot, p) + ch.base ..][0..ch.quarter]));
                    for (0..ch.quarter / 2) |i| {
                        var acc: f32 = 0.0;
                        for (0..4) |rk| acc += testBf16ToF32(if (rk == g.rank) own_in[i] else ps[peerIndex(g.rank, rk)][i]);
                        const res = testF32ToBf16Rn(acc);
                        own_out[i] = res;
                        own_send[i] = res;
                    }
                    @atomicStore(u32, &ctrl_p[pw], rtag, .release);
                }
                for (chunks, 0..) |ch, ci| {
                    try wait4(g, slot, ci, 4, s);
                    for (0..3) |p| {
                        const rk = senderOf(g.rank, p);
                        @memcpy(out_b[ch.base + rk * ch.quarter ..][0..ch.quarter], g.region.bytes[g.layout.recvAt(slot, p) + ch.base + 2 * ch.quarter ..][0..ch.quarter]);
                    }
                }
            }
        };
        var side_threads: [4]std.Thread = undefined;
        for (0..4) |r| {
            side_threads[r] = try std.Thread.spawn(.{}, WaitReduce.run, .{ &ring.gathers[r], seq, rgen, tc.rsag, inputs[r][0..n_elem], outputs[r][0..n_elem] });
        }
        for (0..4) |r| side_threads[r].join();
        for (0..4) |r| try std.testing.expectEqualSlices(u16, ref_out[0..n_elem], outputs[r][0..n_elem]);
    }
}

test "RoCE Part 3 overlap: 4-slice o_proj + 4-slice MoE split-phase async pipeline preserves strict seq/rgen ordering and 0 bit diffs" {
    const gpa = std.testing.allocator;
    // Simulate 4 micro-slices per o_proj + 4 micro-slices per MoE (8 overlapped RS+AG slices) + 1 interleaved decode
    // with main thread computing slice sl+1 concurrently while Side.hi thread executes wait_reduce(sl), joined by
    // ev_done strictly before stage(sl+1) — exact forward.zig Part 3 synchronization protocol!
    const slice_rows: usize = 128; // scaled 16x vs 2048 rows: 128 * 4608 * 2 = 1,179,648 B (>= 512 KiB RS+AG)
    const slice_bytes: usize = slice_rows * 4608 * 2;
    const slice_elems: usize = slice_bytes / 2;
    const n_slices: usize = 4;

    var ring: FakeRing4 = undefined;
    try ring.init(gpa, slice_bytes);
    defer ring.deinit(gpa);

    var proxies: [4]std.Thread = undefined;
    for (0..4) |r| proxies[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
    defer {
        for (0..4) |r| ring.gathers[r].running.store(false, .release);
        for (0..4) |r| proxies[r].join();
    }

    var buf_ao: [4][]u16 = undefined;
    var buf_moe: [4][]u16 = undefined;
    const ref_ao: []u16 = try gpa.alloc(u16, n_slices * slice_elems);
    const ref_moe: []u16 = try gpa.alloc(u16, n_slices * slice_elems);
    defer gpa.free(ref_ao);
    defer gpa.free(ref_moe);
    for (0..4) |r| {
        buf_ao[r] = try gpa.alloc(u16, n_slices * slice_elems);
        buf_moe[r] = try gpa.alloc(u16, n_slices * slice_elems);
    }
    defer for (0..4) |r| {
        gpa.free(buf_ao[r]);
        gpa.free(buf_moe[r]);
    };

    // Deterministic per-slice inputs (with adversarial non-associative BF16 quadruples)
    for (0..4) |r| {
        for (0..n_slices * slice_elems) |i| {
            const adv = [4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 };
            buf_ao[r][i] = if (i % 256 == 0) adv[r] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((r * 19 +% i * 3) % 131)) - 65)) * 0.125);
            buf_moe[r][i] = if (i % 256 == 0) adv[r] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((r * 29 +% i * 5) % 137)) - 68)) * 0.125);
        }
    }
    testRefAllReduceBf16(.{ buf_ao[0], buf_ao[1], buf_ao[2], buf_ao[3] }, ref_ao);
    testRefAllReduceBf16(.{ buf_moe[0], buf_moe[1], buf_moe[2], buf_moe[3] }, ref_moe);

    const Pipe = struct {
        ring_p: *FakeRing4,
        ao: *[4][]u16,
        moe: *[4][]u16,
        fail: std.atomic.Value(u32) = .init(0),

        fn sideWaitReduce(g: *Gather, s: u32, rg: u32, slice: []u16) !void {
            const nb: usize = slice.len * 2;
            const slot: usize = s & (slots - 1);
            const c0 = layout.rsagChunk(nb, 0);
            const c1 = layout.rsagChunk(nb, 1);
            const rtag: u32 = (rg << 2) | @as(u32, @intCast(slot));
            const send_slot = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nb];
            const b = std.mem.sliceAsBytes(slice);
            const ctrl_p = g.ctrl();
            const chunks = [2]layout.RsagChunk{ c0, c1 };
            const p2w = [2]usize{ layout.c_rsag_p2_0 + slot, layout.c_rsag_p2_1 + slot };
            for (chunks, p2w, 0..) |ch, pw, ci| {
                for (0..4) |k| {
                    const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot, ci, k)));
                    var spins: u64 = 0;
                    while (@atomicLoad(u32, &fptr[3], .acquire) != s or @atomicLoad(u32, &fptr[0], .acquire) != s) {
                        if (g.failed.load(.acquire)) return error.ProxyFailed;
                        spins += 1;
                        if (spins > 200_000_000) return error.ExchangeTimedOut;
                        std.atomic.spinLoopHint();
                    }
                }
                const own_off = ch.base + @as(usize, g.rank) * ch.quarter;
                const own_io: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b[own_off..][0..ch.quarter]));
                const own_send: []u16 = @alignCast(std.mem.bytesAsSlice(u16, send_slot[own_off..][0..ch.quarter]));
                var ps: [3][]const u16 = undefined;
                for (0..3) |p| ps[p] = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[g.layout.recvAt(slot, p) + ch.base ..][0..ch.quarter]));
                for (0..ch.quarter / 2) |i| {
                    var acc: f32 = 0.0;
                    for (0..4) |rk| acc += testBf16ToF32(if (rk == g.rank) own_io[i] else ps[peerIndex(g.rank, rk)][i]);
                    const res = testF32ToBf16Rn(acc);
                    own_io[i] = res;
                    own_send[i] = res;
                }
                @atomicStore(u32, &ctrl_p[pw], rtag, .release);
            }
            for (chunks, 0..) |ch, ci| {
                for (4..8) |k| {
                    const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot, ci, k)));
                    var spins: u64 = 0;
                    while (@atomicLoad(u32, &fptr[3], .acquire) != s or @atomicLoad(u32, &fptr[0], .acquire) != s) {
                        if (g.failed.load(.acquire)) return error.ProxyFailed;
                        spins += 1;
                        if (spins > 200_000_000) return error.ExchangeTimedOut;
                        std.atomic.spinLoopHint();
                    }
                }
                for (0..3) |p| {
                    const rk = senderOf(g.rank, p);
                    @memcpy(b[ch.base + rk * ch.quarter ..][0..ch.quarter], g.region.bytes[g.layout.recvAt(slot, p) + ch.base + 2 * ch.quarter ..][0..ch.quarter]);
                }
            }
        }

        fn stageRsag(g: *Gather, s: u32, rg: u32, slice: []const u16) void {
            const nb: usize = slice.len * 2;
            const slot: usize = s & (slots - 1);
            const c0 = layout.rsagChunk(nb, 0);
            const c1 = layout.rsagChunk(nb, 1);
            const rtag: u32 = (rg << 2) | @as(u32, @intCast(slot));
            const send_slot = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..nb];
            const in_b = std.mem.sliceAsBytes(slice);
            const ctrl_p = g.ctrl();
            for (0..4) |q| if (q != g.rank) {
                const off = c0.base + q * c0.quarter;
                @memcpy(send_slot[off..][0..c0.quarter], in_b[off..][0..c0.quarter]);
            };
            @atomicStore(u32, &ctrl_p[layout.c_nbytes + slot], @as(u32, @intCast(nb)) | layout.rsag_nbytes_flag, .release);
            @atomicStore(u32, &ctrl_p[layout.c_rsag_seq + slot], s, .release);
            @atomicStore(u32, &ctrl_p[layout.c_rsag_gen + slot], rg, .release);
            @atomicStore(u32, &ctrl_p[layout.c_seq], s, .release);
            for (0..4) |q| if (q != g.rank) {
                const off = c1.base + q * c1.quarter;
                @memcpy(send_slot[off..][0..c1.quarter], in_b[off..][0..c1.quarter]);
            };
            @atomicStore(u32, &ctrl_p[layout.c_rsag_p1_1 + slot], rtag, .release);
        }

        fn runRank(self: *@This(), r: usize) void {
            const g = &self.ring_p.gathers[r];
            var seq: u32 = 0;
            var rgen: u32 = 0;
            // Two phases per layer: o_proj (4 slices) then MoE (4 slices), overlapping compute(sl) with wait_reduce(sl-1)!
            for ([_][]u16{ self.ao[r], self.moe[r] }) |buf| {
                var side_thread: ?std.Thread = null;
                for (0..n_slices) |sl| {
                    // Simulate main-stream Dense+Attn+o_proj (or combineSlice) for slice sl running BEFORE waiting on ev_done(sl-1)
                    if (sl > 0) std.Thread.yield() catch {};
                    const slice = buf[sl * slice_elems ..][0..slice_elems];
                    // s.wait(ev_done): join previous Side.hi wait_reduce strictly before staging slice sl (advances K_EPOCH/K_RSAG_GEN)
                    if (side_thread) |th| {
                        th.join();
                        side_thread = null;
                    }
                    seq = nextSeq(seq);
                    rgen = nextRgen(rgen);
                    stageRsag(g, seq, rgen, slice);
                    // Launch wait_reduce(sl) asynchronously on Side.hi
                    side_thread = std.Thread.spawn(.{}, struct {
                        fn go(gg: *Gather, s_i: u32, rg_i: u32, sl_b: []u16, fail_p: *std.atomic.Value(u32)) void {
                            sideWaitReduce(gg, s_i, rg_i, sl_b) catch {
                                _ = fail_p.fetchAdd(1, .acq_rel);
                            };
                        }
                    }.go, .{ g, seq, rgen, slice, &self.fail }) catch {
                        _ = self.fail.fetchAdd(1, .acq_rel);
                        return;
                    };
                }
                if (side_thread) |th| th.join();
            }
        }
    };

    var pipe: Pipe = .{ .ring_p = &ring, .ao = &buf_ao, .moe = &buf_moe };
    var ranks: [4]std.Thread = undefined;
    for (0..4) |r| ranks[r] = try std.Thread.spawn(.{}, Pipe.runRank, .{ &pipe, r });
    for (0..4) |r| ranks[r].join();
    try std.testing.expectEqual(@as(u32, 0), pipe.fail.load(.acquire));
    for (0..4) |r| {
        try std.testing.expectEqualSlices(u16, ref_ao, buf_ao[r]);
        try std.testing.expectEqualSlices(u16, ref_moe, buf_moe[r]);
    }
}

test "RoCE decoupled RS-only & AG-only: 1.00N/0.75N wire symmetry, 0x0333/0x0CCC active_mask clear, early AG relay, and mixed wrap stress" {
    const gpa = std.testing.allocator;
    const max_bytes: usize = 64 * 1024;

    // 1. Synchronous single-step verification of exact completion masks (0x0333 / 0x0CCC -> rsag_active_mask == 0),
    //    exact wire symmetry (1.00N = 0.50N CW + 0.50N CCW for RS-only; 0.75N = 0.375N CW + 0.375N CCW for AG-only),
    //    and early AG-only relay wake from idle (rsag_active_mask == 0) with P2(0) strictly before P2(1).
    {
        var ring: FakeRing4 = undefined;
        try ring.init(gpa, max_bytes);
        defer ring.deinit(gpa);
        var states: [4]ProxyState = @splat(.{});

        // 1a. RS-only: nbytes = 65536 (Q = 16384 B/rank), adversarial non-associative BF16 across all 4 quarters
        const rs_bytes: usize = 65536;
        const rs_q: usize = rs_bytes / 4;
        const rs_elems: usize = rs_bytes / 2;
        const rs_q_elems: usize = rs_q / 2;
        var rs_in: [4][]u16 = undefined;
        for (0..4) |r| {
            rs_in[r] = try gpa.alloc(u16, rs_elems);
            for (0..rs_elems) |i| {
                const adv = [4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 };
                rs_in[r][i] = if (i % 64 == 0) adv[r] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((r * 29 +% i * 7) % 199)) - 99)) * 0.125);
            }
        }
        defer for (0..4) |r| gpa.free(rs_in[r]);
        const rs_ref = try gpa.alloc(u16, rs_elems);
        defer gpa.free(rs_ref);
        testRefAllReduceBf16(.{ rs_in[0], rs_in[1], rs_in[2], rs_in[3] }, rs_ref);

        const seq_rs: u32 = 1;
        const rgen_rs: u32 = 1;
        const slot_rs: usize = seq_rs & (slots - 1);
        const rtag_rs: u32 = (rgen_rs << 2) | @as(u32, @intCast(slot_rs));
        for (0..4) |r| {
            const g = &ring.gathers[r];
            const send_s = g.region.bytes[g.layout.send + slot_rs * g.layout.slot_bytes ..][0..rs_bytes];
            @memcpy(send_s, std.mem.sliceAsBytes(rs_in[r]));
            const cp = g.ctrl();
            @atomicStore(u32, &cp[layout.c_nbytes + slot_rs], @as(u32, @intCast(rs_bytes)) | layout.rsag_mode_rs_only, .release);
            @atomicStore(u32, &cp[layout.c_rsag_seq + slot_rs], seq_rs, .release);
            @atomicStore(u32, &cp[layout.c_rsag_gen + slot_rs], rgen_rs, .release);
            @atomicStore(u32, &cp[layout.c_seq], seq_rs, .release);
            @atomicStore(u32, &cp[layout.c_rsag_p1_1 + slot_rs], rtag_rs, .release);
        }
        for (0..12) |_| {
            var any = false;
            for (0..4) |r| if (try ring.gathers[r].proxyStep(&states[r])) {
                any = true;
            };
            if (!any) break;
        }
        for (0..4) |r| {
            const g = &ring.gathers[r];
            // Completion mask 0x0333 MUST clear rsag_active_mask back to 0!
            try std.testing.expectEqual(@as(u4, 0), states[r].rsag_active_mask);
            try std.testing.expectEqual(layout.rsag_done_rs_only, states[r].rsag_slot_done[slot_rs]);
            // Verify P1 flags arrived for both chunks and canonical reduce matches stock reference (0 bit diffs)!
            for (0..2) |ci| for (0..4) |k| {
                const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot_rs, ci, k)));
                try std.testing.expectEqual(seq_rs, fptr[3]);
                try std.testing.expectEqual(seq_rs, fptr[0]);
            };
            var ps: [3][]const u16 = undefined;
            for (0..3) |p| ps[p] = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[g.layout.recvAt(slot_rs, p)..][0..rs_q]));
            const own_in = rs_in[r][r * rs_q_elems ..][0..rs_q_elems];
            const own_ref = rs_ref[r * rs_q_elems ..][0..rs_q_elems];
            for (0..rs_q_elems) |i| {
                var acc: f32 = 0.0;
                for (0..4) |rk| acc += testBf16ToF32(if (rk == r) own_in[i] else ps[peerIndex(r, rk)][i]);
                try std.testing.expectEqual(own_ref[i], testF32ToBf16Rn(acc));
            }
            // Verify EXACT 1.00N wire volume: 0.50N CW + 0.50N CCW, 0 on RX-only HCAs!
            const rg = g.ring.?;
            const cw_h = g.plan.pairs[rg.cw].mine[0];
            const ccw_h = g.plan.pairs[rg.ccw].mine[g.rsagCcwStripe()];
            const cw_bytes = ring.qps[r][cw_h][peerIndex(r, rg.cw)].data_bytes_sent.load(.acquire);
            const ccw_bytes = ring.qps[r][ccw_h][peerIndex(r, rg.ccw)].data_bytes_sent.load(.acquire);
            try std.testing.expectEqual(@as(u64, rs_bytes / 2), cw_bytes);
            try std.testing.expectEqual(@as(u64, rs_bytes / 2), ccw_bytes);
            for (0..4) |h| if (h != cw_h and h != ccw_h) {
                for (0..3) |p| try std.testing.expectEqual(@as(u64, 0), ring.qps[r][h][p].data_bytes_sent.load(.acquire));
            };
        }

        // 1b. AG-only with intentional early-relay skew (Rank 0 posts first so Rank 1/3 receive P2 transit while
        //     rsag_active_mask == 0, AND Rank 1 already has both c_seq + c_rsag_p2_1 written):
        //     Verify idle probe wakes, P2(0) stays ordered before P2(1), exact 0.75N wire volume (0.375N/rail),
        //     exact byte-for-byte gather on all 4 ranks, and 0x0CCC clears rsag_active_mask to 0!
        const ag_shard: usize = 16384 + 32; // odd-K 32B-aligned shard (asymmetric k0 = k1 + 1!)
        const ag_total_n: usize = 4 * ag_shard;
        var before_cw: [4]u64 = undefined;
        var before_ccw: [4]u64 = undefined;
        for (0..4) |r| {
            const g = &ring.gathers[r];
            const rg = g.ring.?;
            before_cw[r] = ring.qps[r][g.plan.pairs[rg.cw].mine[0]][peerIndex(r, rg.cw)].data_bytes_sent.load(.acquire);
            before_ccw[r] = ring.qps[r][g.plan.pairs[rg.ccw].mine[g.rsagCcwStripe()]][peerIndex(r, rg.ccw)].data_bytes_sent.load(.acquire);
        }
        const seq_ag: u32 = 2;
        const rgen_ag: u32 = 2;
        const slot_ag: usize = seq_ag & (slots - 1);
        const rtag_ag: u32 = (rgen_ag << 2) | @as(u32, @intCast(slot_ag));
        for (0..4) |r| {
            const g = &ring.gathers[r];
            const send_s = g.region.bytes[g.layout.send + slot_ag * g.layout.slot_bytes ..][0..ag_shard];
            for (send_s, 0..) |*b, idx| b.* = @truncate((r * 71 +% idx * 13 +% 7) & 0xff);
        }
        // Step Rank 0 ONLY first so Rank 1 & Rank 3 get early P2 transit flags while idle (rsag_active_mask == 0)!
        {
            const cp0 = ring.gathers[0].ctrl();
            @atomicStore(u32, &cp0[layout.c_nbytes + slot_ag], @as(u32, @intCast(ag_shard)) | layout.rsag_mode_ag_only, .release);
            @atomicStore(u32, &cp0[layout.c_rsag_seq + slot_ag], seq_ag, .release);
            @atomicStore(u32, &cp0[layout.c_rsag_gen + slot_ag], rgen_ag, .release);
            @atomicStore(u32, &cp0[layout.c_seq], seq_ag, .release);
            @atomicStore(u32, &cp0[layout.c_rsag_p2_1 + slot_ag], rtag_ag, .release);
            try std.testing.expect(try ring.gathers[0].proxyStep(&states[0]));
        }
        // Step Rank 1 BEFORE Rank 1's own doorbell fires -> idle probe must detect early P2 transit and relay it!
        try std.testing.expectEqual(@as(u4, 0), states[1].rsag_active_mask);
        try std.testing.expect(try ring.gathers[1].proxyStep(&states[1]));
        try std.testing.expect(states[1].rsag_active_mask != 0);
        try std.testing.expectEqual(layout.rsag_done_ag_only, states[1].rsag_slot_want[slot_ag]);
        // Now ring Ranks 1..3 doorbells (both c_seq and c_rsag_p2_1 ready simultaneously) and drive to completion.
        for (1..4) |r| {
            const cp = ring.gathers[r].ctrl();
            @atomicStore(u32, &cp[layout.c_nbytes + slot_ag], @as(u32, @intCast(ag_shard)) | layout.rsag_mode_ag_only, .release);
            @atomicStore(u32, &cp[layout.c_rsag_seq + slot_ag], seq_ag, .release);
            @atomicStore(u32, &cp[layout.c_rsag_gen + slot_ag], rgen_ag, .release);
            @atomicStore(u32, &cp[layout.c_seq], seq_ag, .release);
            @atomicStore(u32, &cp[layout.c_rsag_p2_1 + slot_ag], rtag_ag, .release);
        }
        for (0..12) |_| {
            var any = false;
            for (0..4) |r| if (try ring.gathers[r].proxyStep(&states[r])) {
                any = true;
            };
            if (!any) break;
        }
        for (0..4) |r| {
            const g = &ring.gathers[r];
            try std.testing.expectEqual(@as(u4, 0), states[r].rsag_active_mask);
            try std.testing.expectEqual(layout.rsag_done_ag_only, states[r].rsag_slot_done[slot_ag]);
            for (0..2) |ci| for (4..8) |k| {
                const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot_ag, ci, k)));
                try std.testing.expectEqual(seq_ag, fptr[3]);
                try std.testing.expectEqual(seq_ag, fptr[0]);
            };
            for (0..3) |p| {
                const src = senderOf(r, p);
                const got = g.region.bytes[g.layout.recvAt(slot_ag, p)..][0..ag_shard];
                for (got, 0..) |b, idx| {
                    try std.testing.expectEqual(@as(u8, @truncate((src * 71 +% idx * 13 +% 7) & 0xff)), b);
                }
            }
            const rg = g.ring.?;
            const d_cw = ring.qps[r][g.plan.pairs[rg.cw].mine[0]][peerIndex(r, rg.cw)].data_bytes_sent.load(.acquire) - before_cw[r];
            const d_ccw = ring.qps[r][g.plan.pairs[rg.ccw].mine[g.rsagCcwStripe()]][peerIndex(r, rg.ccw)].data_bytes_sent.load(.acquire) - before_ccw[r];
            try std.testing.expectEqual(@as(u64, (ag_total_n * 3) / 8), d_cw); // 0.375 * N CW
            try std.testing.expectEqual(@as(u64, (ag_total_n * 3) / 8), d_ccw); // 0.375 * N CCW
        }
    }

    // 2. Multi-threaded live-proxy stress: 80 back-to-back mixed collectives cycling RS-only, AG-only, RS+AG,
    //    and stock decode across slot wraps + 0xFFFFFFFC..4 epoch wrap + 0x3FFFFFFE..3 rgen wrap!
    {
        var ring: FakeRing4 = undefined;
        try ring.init(gpa, max_bytes);
        defer ring.deinit(gpa);
        for (0..4) |r| ring.gathers[r].last_seq = 0xFFFF_FFFB;

        var proxies: [4]std.Thread = undefined;
        for (0..4) |r| proxies[r] = try std.Thread.spawn(.{}, Gather.proxy, .{&ring.gathers[r]});
        defer {
            for (0..4) |r| ring.gathers[r].running.store(false, .release);
            for (0..4) |r| proxies[r].join();
        }

        const Kind = enum { rs_only, rs_direct, ag_only, rsag, stock };
        const pattern = [_]struct { kind: Kind, bytes: usize }{
            .{ .kind = .rs_only, .bytes = 128 * 131 }, // odd-K RS-only
            .{ .kind = .ag_only, .bytes = 4096 + 32 }, // odd-K AG-only
            .{ .kind = .rs_direct, .bytes = 128 * 99 }, // Band 0 direct-to-send RS-only (C_SEQ + C_RSAG_P1_1 back-to-back)
            .{ .kind = .rs_direct, .bytes = 128 * 99 }, // Band 1 direct-to-send RS-only
            .{ .kind = .rs_direct, .bytes = 128 * 99 }, // Band 2 direct-to-send RS-only
            .{ .kind = .stock, .bytes = 9216 }, // 1-row decode
            .{ .kind = .rsag, .bytes = 16384 }, // full RS+AG
            .{ .kind = .ag_only, .bytes = 9216 }, // AG-only
            .{ .kind = .rs_only, .bytes = 32768 }, // even-K RS-only
            .{ .kind = .stock, .bytes = 18432 }, // dual-stripe stock AG
        };

        const Shared = struct {
            ring_p: *FakeRing4,
            fail: std.atomic.Value(u32) = .init(0),

            fn wait4(g: *Gather, slot: usize, ci: usize, base_k: usize, seq: u32) !void {
                var spins: u64 = 0;
                for (0..4) |k| {
                    const fptr: [*]const u32 = @ptrCast(@alignCast(g.region.bytes.ptr + g.layout.rsagFlagAt(slot, ci, base_k + k)));
                    while (@atomicLoad(u32, &fptr[3], .acquire) != seq or @atomicLoad(u32, &fptr[0], .acquire) != seq) {
                        if (g.failed.load(.acquire)) return error.ProxyFailed;
                        spins += 1;
                        if (spins > 200_000_000) return error.ExchangeTimedOut;
                        std.atomic.spinLoopHint();
                    }
                }
            }

            fn worker(self: *@This(), r: usize) void {
                const g = &self.ring_p.gathers[r];
                var seq: u32 = 0xFFFF_FFFB;
                var rgen: u32 = 0x3fff_fffc;
                var in_u16: [max_bytes / 2]u16 = undefined;
                var out_u16: [max_bytes / 2]u16 = undefined;
                for (0..80) |iter| {
                    const step = pattern[iter % pattern.len];
                    seq = nextSeq(seq);
                    if (step.kind != .stock) rgen = nextRgen(rgen);
                    const slot: usize = seq & (slots - 1);
                    const rtag: u32 = (rgen << 2) | @as(u32, @intCast(slot));
                    if ((iter + r) % 3 == 0) std.Thread.yield() catch {};

                    switch (step.kind) {
                        .stock, .rsag => {
                            const ne = step.bytes / 2;
                            for (0..ne) |i| {
                                in_u16[i] = if (i == 0) ([4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 })[r] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((r * 17 +% iter * 11 +% i) % 101)) - 50)) * 0.25);
                            }
                            const res = if (step.kind == .rsag)
                                simGpuRsagBf16(g, seq, rgen, in_u16[0..ne], out_u16[0..ne])
                            else
                                simGpuStockArBf16(g, seq, in_u16[0..ne], out_u16[0..ne]);
                            if (res) |_| {
                                for (0..ne) |i| {
                                    var acc: f32 = 0.0;
                                    for (0..4) |rk| {
                                        const v = if (i == 0) ([4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 })[rk] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((rk * 17 +% iter * 11 +% i) % 101)) - 50)) * 0.25);
                                        acc += testBf16ToF32(v);
                                    }
                                    if (out_u16[i] != testF32ToBf16Rn(acc)) {
                                        _ = self.fail.fetchAdd(1, .acq_rel);
                                        return;
                                    }
                                }
                            } else |_| {
                                _ = self.fail.fetchAdd(1, .acq_rel);
                                return;
                            }
                        },
                        .rs_only, .rs_direct => {
                            const ne = step.bytes / 2;
                            const q_bytes = step.bytes / 4;
                            const qe = q_bytes / 2;
                            for (0..ne) |i| {
                                in_u16[i] = if (i % 32 == 0) ([4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 })[r] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((r * 19 +% iter * 13 +% i) % 97)) - 48)) * 0.25);
                            }
                            const send_s = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..step.bytes];
                            const in_b = std.mem.sliceAsBytes(in_u16[0..ne]);
                            const cp = g.ctrl();
                            if (step.kind == .rs_direct) {
                                // Direct-to-send pattern: write ALL 4 quarters (incl. own) into send[slot], then ring C_SEQ + C_RSAG_P1_1 back-to-back.
                                @memcpy(send_s, in_b);
                                @atomicStore(u32, &cp[layout.c_nbytes + slot], @as(u32, @intCast(step.bytes)) | layout.rsag_mode_rs_only, .release);
                                @atomicStore(u32, &cp[layout.c_rsag_seq + slot], seq, .release);
                                @atomicStore(u32, &cp[layout.c_rsag_gen + slot], rgen, .release);
                                @atomicStore(u32, &cp[layout.c_seq], seq, .release);
                                @atomicStore(u32, &cp[layout.c_rsag_p1_1 + slot], rtag, .release);
                            } else {
                                const c0 = layout.contigChunk(q_bytes, 0);
                                const c1 = layout.contigChunk(q_bytes, 1);
                                for (0..4) |q| if (q != r) @memcpy(send_s[q * q_bytes + c0.off ..][0..c0.len], in_b[q * q_bytes + c0.off ..][0..c0.len]);
                                @atomicStore(u32, &cp[layout.c_nbytes + slot], @as(u32, @intCast(step.bytes)) | layout.rsag_mode_rs_only, .release);
                                @atomicStore(u32, &cp[layout.c_rsag_seq + slot], seq, .release);
                                @atomicStore(u32, &cp[layout.c_rsag_gen + slot], rgen, .release);
                                @atomicStore(u32, &cp[layout.c_seq], seq, .release);
                                for (0..4) |q| if (q != r) @memcpy(send_s[q * q_bytes + c1.off ..][0..c1.len], in_b[q * q_bytes + c1.off ..][0..c1.len]);
                                @atomicStore(u32, &cp[layout.c_rsag_p1_1 + slot], rtag, .release);
                            }
                            wait4(g, slot, 0, 0, seq) catch {
                                _ = self.fail.fetchAdd(1, .acq_rel);
                                return;
                            };
                            wait4(g, slot, 1, 0, seq) catch {
                                _ = self.fail.fetchAdd(1, .acq_rel);
                                return;
                            };
                            const own_from_send: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, send_s[r * q_bytes ..][0..q_bytes]));
                            var ps: [3][]const u16 = undefined;
                            for (0..3) |p| ps[p] = @alignCast(std.mem.bytesAsSlice(u16, g.region.bytes[g.layout.recvAt(slot, p)..][0..q_bytes]));
                            for (0..qe) |i| {
                                const gi = r * qe + i;
                                var acc: f32 = 0.0;
                                var ref_acc: f32 = 0.0;
                                for (0..4) |rk| {
                                    const v = if (rk == r) (if (step.kind == .rs_direct) own_from_send[i] else in_u16[gi]) else ps[peerIndex(r, rk)][i];
                                    const rv = if (gi % 32 == 0) ([4]u16{ 0x4e80, 0x3f80, 0xce80, 0x3f80 })[rk] else testF32ToBf16Rn(@as(f32, @floatFromInt(@as(i32, @intCast((rk * 19 +% iter * 13 +% gi) % 97)) - 48)) * 0.25);
                                    acc += testBf16ToF32(v);
                                    ref_acc += testBf16ToF32(rv);
                                }
                                if (testF32ToBf16Rn(acc) != testF32ToBf16Rn(ref_acc)) {
                                    _ = self.fail.fetchAdd(1, .acq_rel);
                                    return;
                                }
                            }
                        },
                        .ag_only => {
                            const sb = step.bytes;
                            const send_s = g.region.bytes[g.layout.send + slot * g.layout.slot_bytes ..][0..sb];
                            const c0 = layout.contigChunk(sb, 0);
                            for (0..c0.len) |idx| send_s[idx] = @truncate((r * 59 +% iter * 23 +% idx * 3) & 0xff);
                            const cp = g.ctrl();
                            @atomicStore(u32, &cp[layout.c_nbytes + slot], @as(u32, @intCast(sb)) | layout.rsag_mode_ag_only, .release);
                            @atomicStore(u32, &cp[layout.c_rsag_seq + slot], seq, .release);
                            @atomicStore(u32, &cp[layout.c_rsag_gen + slot], rgen, .release);
                            @atomicStore(u32, &cp[layout.c_seq], seq, .release);
                            for (c0.len..sb) |idx| send_s[idx] = @truncate((r * 59 +% iter * 23 +% idx * 3) & 0xff);
                            @atomicStore(u32, &cp[layout.c_rsag_p2_1 + slot], rtag, .release);
                            wait4(g, slot, 0, 4, seq) catch {
                                _ = self.fail.fetchAdd(1, .acq_rel);
                                return;
                            };
                            wait4(g, slot, 1, 4, seq) catch {
                                _ = self.fail.fetchAdd(1, .acq_rel);
                                return;
                            };
                            for (0..3) |p| {
                                const src = senderOf(r, p);
                                const got = g.region.bytes[g.layout.recvAt(slot, p)..][0..sb];
                                for (got, 0..) |b, idx| {
                                    const want: u8 = @truncate((src * 59 +% iter * 23 +% idx * 3) & 0xff);
                                    if (b != want) {
                                        _ = self.fail.fetchAdd(1, .acq_rel);
                                        return;
                                    }
                                }
                            }
                        },
                    }
                }
            }
        };
        var sh: Shared = .{ .ring_p = &ring };
        var workers: [4]std.Thread = undefined;
        for (0..4) |r| workers[r] = try std.Thread.spawn(.{}, Shared.worker, .{ &sh, r });
        for (0..4) |r| workers[r].join();
        try std.testing.expectEqual(@as(u32, 0), sh.fail.load(.acquire));
    }
}

test "RoCE ConvMixArgs r=1..8 ABI, power-of-2 grid launch, and stripe threshold" {
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(Gather.ConvMixArgs));
    try std.testing.expect(Gather.conv_mix_smem_bytes == 96048 and Gather.conv_mix_smem_bytes <= 99 * 1024);
    // Single-stripe threshold (<=32 KiB) keeps r=1..3 on 1 stripe and r=4..8 on 2 stripes
    for ([_]usize{ 1, 2, 3 }) |r| {
        try std.testing.expectEqual(@as(u32, 1), layout.effectiveStripes(2, r * 4608 * 2));
    }
    for ([_]usize{ 4, 5, 6, 7, 8 }) |r| {
        try std.testing.expectEqual(@as(u32, 2), layout.effectiveStripes(2, r * 4608 * 2));
    }
    // Verify ceilPowerOfTwo grid sizing across r=1..8
    const want_gx = [_]u32{ 1, 2, 4, 4, 8, 8, 8, 8 };
    for (1..9) |r| {
        try std.testing.expectEqual(want_gx[r - 1], std.math.ceilPowerOfTwoAssert(u32, @intCast(r)));
    }
}
