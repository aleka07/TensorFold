//! libibverbs for the RoCE all-gather (rdma-core's verbs.h ABI, offsets checked) and the HCA and GID lookups.
const std = @import("std");

pub const max_hcas = 4;

// -- libibverbs (the ABI of rdma-core's verbs.h; offsets checked against its headers) ---------------------------------
pub const Device = opaque {};
pub const Context = opaque {};
pub const Pd = opaque {};
pub const Cq = extern struct { context: *Context };
pub const Mr = extern struct { context: *Context, pd: *Pd, addr: ?*anyopaque, length: usize, handle: u32, lkey: u32, rkey: u32 };
pub const Qp = extern struct { context: *Context, qp_context: ?*anyopaque, pd: *Pd, send_cq: *Cq, recv_cq: *Cq, srq: ?*anyopaque, handle: u32, qp_num: u32 };
pub const QpCap = extern struct { max_send_wr: u32 = 0, max_recv_wr: u32 = 0, max_send_sge: u32 = 0, max_recv_sge: u32 = 0, max_inline_data: u32 = 0 };
pub const QpInitAttr = extern struct { qp_context: ?*anyopaque = null, send_cq: ?*Cq = null, recv_cq: ?*Cq = null, srq: ?*anyopaque = null, cap: QpCap = .{}, qp_type: c_int = 0, sq_sig_all: c_int = 0 };
pub const GlobalRoute = extern struct { dgid: [16]u8 = @splat(0), flow_label: u32 = 0, sgid_index: u8 = 0, hop_limit: u8 = 0, traffic_class: u8 = 0 };
pub const AhAttr = extern struct { grh: GlobalRoute = .{}, dlid: u16 = 0, sl: u8 = 0, src_path_bits: u8 = 0, static_rate: u8 = 0, is_global: u8 = 0, port_num: u8 = 0 };
pub const QpAttr = extern struct {
    qp_state: u32 = 0,
    cur_qp_state: u32 = 0,
    path_mtu: u32 = 0,
    path_mig_state: u32 = 0,
    qkey: u32 = 0,
    rq_psn: u32 = 0,
    sq_psn: u32 = 0,
    dest_qp_num: u32 = 0,
    qp_access_flags: u32 = 0,
    cap: QpCap = .{},
    ah_attr: AhAttr = .{},
    alt_ah_attr: AhAttr = .{},
    pkey_index: u16 = 0,
    alt_pkey_index: u16 = 0,
    en_sqd_async_notify: u8 = 0,
    sq_draining: u8 = 0,
    max_rd_atomic: u8 = 0,
    max_dest_rd_atomic: u8 = 0,
    min_rnr_timer: u8 = 0,
    port_num: u8 = 0,
    timeout: u8 = 0,
    retry_cnt: u8 = 0,
    rnr_retry: u8 = 0,
    alt_port_num: u8 = 0,
    alt_timeout: u8 = 0,
    rate_limit: u32 = 0,
    _tail: u32 = 0,
};
pub const Sge = extern struct { addr: u64, length: u32, lkey: u32 };
pub const SendWr = extern struct {
    wr_id: u64 = 0,
    next: ?*SendWr = null,
    sg_list: ?*Sge = null,
    num_sge: c_int = 0,
    opcode: u32 = 0,
    send_flags: u32 = 0,
    imm_data: u32 = 0,
    remote_addr: u64 = 0,
    rkey: u32 = 0,
    _tail: [128 - 52]u8 = @splat(0),
};
pub const Wc = extern struct { wr_id: u64, status: u32, opcode: u32, vendor_err: u32, _rest: [48 - 20]u8 };
pub const PortAttr = extern struct { bytes: [56]u8 align(8) };

comptime {
    std.debug.assert(@sizeOf(QpInitAttr) == 64 and @offsetOf(QpInitAttr, "cap") == 32 and @offsetOf(QpInitAttr, "qp_type") == 52);
    std.debug.assert(@sizeOf(AhAttr) == 32 and @offsetOf(AhAttr, "dlid") == 24 and @offsetOf(AhAttr, "port_num") == 30);
    std.debug.assert(@sizeOf(QpAttr) == 144 and @offsetOf(QpAttr, "ah_attr") == 56 and @offsetOf(QpAttr, "pkey_index") == 120);
    std.debug.assert(@offsetOf(QpAttr, "rnr_retry") == 132 and @offsetOf(QpAttr, "qp_access_flags") == 32);
    std.debug.assert(@sizeOf(SendWr) == 128 and @offsetOf(SendWr, "remote_addr") == 40 and @offsetOf(SendWr, "rkey") == 48);
    std.debug.assert(@sizeOf(Wc) == 48 and @offsetOf(Mr, "lkey") == 36 and @offsetOf(Qp, "qp_num") == 52);
}

// struct ibv_context's ops: the two calls verbs.h inlines
pub const ops_poll_cq = 96;
pub const ops_post_send = 208;
pub const PollCq = *const fn (*Cq, c_int, [*]Wc) callconv(.c) c_int;
pub const PostSend = *const fn (*Qp, *SendWr, *?*SendWr) callconv(.c) c_int;

pub const wr_rdma_write = 0;
pub const send_signaled = 2;
pub const send_inline = 8;
pub const qpt_rc = 2;
pub const qps_init = 1;
pub const qps_rtr = 2;
pub const qps_rts = 3;
pub const port_active = 4;
pub const access_local_write = 1;
pub const access_remote_write = 2;
pub const qp_state = 1;
pub const qp_access_flags = 8;
pub const qp_pkey_index = 16;
pub const qp_port = 32;
pub const qp_av = 128;
pub const qp_path_mtu = 256;
pub const qp_timeout = 512;
pub const qp_retry_cnt = 1024;
pub const qp_rnr_retry = 2048;
pub const qp_rq_psn = 4096;
pub const qp_max_qp_rd_atomic = 8192;
pub const qp_min_rnr_timer = 32768;
pub const qp_sq_psn = 65536;
pub const qp_max_dest_rd_atomic = 131072;
pub const qp_dest_qpn = 1048576;

pub const Api = struct {
    ibv_get_device_list: *const fn (?*c_int) callconv(.c) ?[*]?*Device,
    ibv_free_device_list: *const fn ([*]?*Device) callconv(.c) void,
    ibv_get_device_name: *const fn (*Device) callconv(.c) ?[*:0]const u8,
    ibv_open_device: *const fn (*Device) callconv(.c) ?*Context,
    ibv_close_device: *const fn (*Context) callconv(.c) c_int,
    ibv_query_port: *const fn (*Context, u8, *PortAttr) callconv(.c) c_int,
    ibv_query_gid: *const fn (*Context, u8, c_int, *[16]u8) callconv(.c) c_int,
    ibv_alloc_pd: *const fn (*Context) callconv(.c) ?*Pd,
    ibv_dealloc_pd: *const fn (*Pd) callconv(.c) c_int,
    ibv_reg_mr: *const fn (*Pd, ?*anyopaque, usize, c_int) callconv(.c) ?*Mr,
    ibv_dereg_mr: *const fn (*Mr) callconv(.c) c_int,
    ibv_create_cq: *const fn (*Context, c_int, ?*anyopaque, ?*anyopaque, c_int) callconv(.c) ?*Cq,
    ibv_destroy_cq: *const fn (*Cq) callconv(.c) c_int,
    ibv_create_qp: *const fn (*Pd, *QpInitAttr) callconv(.c) ?*Qp,
    ibv_destroy_qp: *const fn (*Qp) callconv(.c) c_int,
    ibv_modify_qp: *const fn (*Qp, *QpAttr, c_int) callconv(.c) c_int,
    ibv_wc_status_str: *const fn (u32) callconv(.c) ?[*:0]const u8,
};

pub fn opsCall(comptime T: type, ctx: *Context, offset: usize) T {
    const slot: *const T = @ptrFromInt(@intFromPtr(ctx) + offset);
    return slot.*;
}

/// TF_ROCE_HCA through platform/environment.zig (past `max_hcas` names refused by name), else NCCL's NCCL_IB_HCA.
pub fn hcaSetting() !?[*:0]const u8 {
    if (try @import("sys").environment.list("TF_ROCE_HCA")) |own| return own.ptr;
    return std.c.getenv("NCCL_IB_HCA");
}

/// The HCAs to stripe over: positive list from TF_ROCE_HCA or NCCL_IB_HCA without "=" prefixes or ":port" suffixes.
/// Refuses "^" exclude syntax (call `resolveHcas` so sysfs is enumerated and excluded devices are filtered out).
pub fn hcaNames(given: ?[*:0]const u8, names: *[max_hcas][64]u8, lens: *[max_hcas]usize) !u32 {
    const raw = given orelse return error.NoHca;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (trimmed.len == 0 or trimmed[0] == '^' or std.mem.startsWith(u8, trimmed, "=^")) return error.NoHca;
    var n: u32 = 0;
    var it = std.mem.tokenizeScalar(u8, trimmed, ',');
    while (it.next()) |w| {
        const tw = std.mem.trim(u8, w, " \t\r\n");
        if (tw.len == 0) continue;
        if (tw[0] == '^' or std.mem.startsWith(u8, tw, "=^")) return error.NoHca;
        if (n == max_hcas) break;
        var s = std.mem.trimStart(u8, tw, "=");
        if (std.mem.indexOfScalar(u8, s, ':')) |c| s = s[0..c];
        if (s.len == 0 or s.len > 63) continue;
        @memcpy(names[n][0..s.len], s);
        lens[n] = s.len;
        n += 1;
    }
    if (n == 0) return error.NoHca;
    return n;
}

fn excludedBy(cand: []const u8, patterns: []const u8, global_exact: bool) bool {
    var it = std.mem.tokenizeScalar(u8, patterns, ',');
    while (it.next()) |w| {
        var s = std.mem.trim(u8, w, " \t\r\n");
        if (s.len > 0 and s[0] == '^') s = s[1..];
        const exact = global_exact or (s.len > 0 and s[0] == '=');
        s = std.mem.trimStart(u8, s, "=");
        if (std.mem.indexOfScalar(u8, s, ':')) |c| s = s[0..c];
        if (s.len == 0) continue;
        if (exact) {
            if (std.mem.eql(u8, cand, s)) return true;
        } else {
            if (std.mem.startsWith(u8, cand, s)) return true;
        }
    }
    return false;
}

fn hcaNameLess(a: []const u8, b: []const u8) bool {
    if (std.ascii.lessThanIgnoreCase(a, b)) return true;
    if (std.ascii.lessThanIgnoreCase(b, a)) return false;
    return std.mem.order(u8, a, b) == .lt;
}

/// Resolve HCAs from `given` (TF_ROCE_HCA / NCCL_IB_HCA), enumerating `sysfs_dir` when `given` is unset/empty
/// or uses NCCL `^` exclude syntax (`^hca0,hca1`, `^=hca0:1`, `=^hca0`).
pub fn resolveHcasInDir(io: std.Io, sysfs_dir: []const u8, given: ?[*:0]const u8, names: *[max_hcas][64]u8, lens: *[max_hcas]usize) !u32 {
    var exclude = false;
    var global_exact = false;
    var patterns: []const u8 = "";
    if (given) |raw| {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (trimmed.len > 0) {
            if (std.mem.startsWith(u8, trimmed, "=^") or std.mem.startsWith(u8, trimmed, "^=")) {
                exclude = true;
                global_exact = true;
                patterns = trimmed[2..];
            } else if (trimmed[0] == '^') {
                exclude = true;
                patterns = trimmed[1..];
            } else {
                return hcaNames(raw, names, lens);
            }
        }
    }
    var dir = std.Io.Dir.cwd().openDir(io, sysfs_dir, .{ .iterate = true }) catch return error.NoHca;
    defer dir.close(io);
    const max_scan = 64;
    var found: [max_scan][64]u8 = undefined;
    var found_len: [max_scan]usize = undefined;
    var count: usize = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.name.len == 0 or entry.name.len > 63) continue;
        if (count == max_scan) break;
        @memcpy(found[count][0..entry.name.len], entry.name);
        found_len[count] = entry.name.len;
        count += 1;
    }
    if (count == 0) return error.NoHca;
    // Sort case-insensitively (exact tie-break) so lowercase rocep1s0f* is not shadowed by uppercase roceP2p1s0f*.
    var i: usize = 1;
    while (i < count) : (i += 1) {
        var j = i;
        while (j > 0 and hcaNameLess(found[j][0..found_len[j]], found[j - 1][0..found_len[j - 1]])) : (j -= 1) {
            const tmp = found[j];
            const tmp_l = found_len[j];
            found[j] = found[j - 1];
            found_len[j] = found_len[j - 1];
            found[j - 1] = tmp;
            found_len[j - 1] = tmp_l;
        }
    }
    var n: u32 = 0;
    for (0..count) |k| {
        const cand = found[k][0..found_len[k]];
        if (exclude and excludedBy(cand, patterns, global_exact)) continue;
        if (n == max_hcas) break;
        @memcpy(names[n][0..cand.len], cand);
        lens[n] = cand.len;
        n += 1;
    }
    if (n == 0) return error.NoHca;
    return n;
}

/// Resolve HCAs using `/sys/class/infiniband` when `given` is unset or uses `^` exclude syntax.
pub fn resolveHcas(io: std.Io, given: ?[*:0]const u8, names: *[max_hcas][64]u8, lens: *[max_hcas]usize) !u32 {
    return resolveHcasInDir(io, "/sys/class/infiniband", given, names, lens);
}

/// The HCA's RoCE v2 IPv4 GID under `sysfs_dir` (`TF_ROCE_GID_INDEX` overrides when `set`).
pub fn gidIndexInDir(io: std.Io, gpa: std.mem.Allocator, sysfs_dir: []const u8, name: []const u8, set: bool) !c_int {
    if (set) return @import("sys").environment.read(c_int, "TF_ROCE_GID_INDEX", 0);
    const cwd = std.Io.Dir.cwd();
    var i: c_int = 0;
    while (i < 16) : (i += 1) {
        var pbuf: [256]u8 = undefined;
        const tpath = try std.fmt.bufPrint(&pbuf, "{s}/{s}/ports/1/gid_attrs/types/{d}", .{ sysfs_dir, name, i });
        const t = cwd.readFileAlloc(io, tpath, gpa, .limited(64)) catch continue;
        defer gpa.free(t);
        if (!std.mem.startsWith(u8, t, "RoCE v2")) continue;
        const gpath = try std.fmt.bufPrint(&pbuf, "{s}/{s}/ports/1/gids/{d}", .{ sysfs_dir, name, i });
        const gid = cwd.readFileAlloc(io, gpath, gpa, .limited(64)) catch continue;
        defer gpa.free(gid);
        if (std.mem.startsWith(u8, gid, "0000:0000:0000:0000:0000:ffff:")) return i;
    }
    return error.NoHca;
}

/// The HCA's RoCE v2 IPv4 GID (TF_ROCE_GID_INDEX overrides): its index differs between hosts' tables.
pub fn gidIndex(io: std.Io, gpa: std.mem.Allocator, name: []const u8, set: bool) !c_int {
    return gidIndexInDir(io, gpa, "/sys/class/infiniband", name, set);
}

/// Parse a sysfs GID text line (`0000:0000:...:c0a8:c10b`) into 16 big-endian bytes, or null if malformed.
pub fn parseGid(raw: []const u8) ?[16]u8 {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    var out: [16]u8 = undefined;
    var it = std.mem.splitScalar(u8, s, ':');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i >= 8 or part.len != 4) return null;
        const v = std.fmt.parseInt(u16, part, 16) catch return null;
        out[2 * i] = @intCast(v >> 8);
        out[2 * i + 1] = @intCast(v & 0xff);
    }
    if (i != 8) return null;
    return out;
}

/// Probe HCAs' RoCE v2 IPv4 GIDs directly from `sysfs_dir` without opening libibverbs or allocating MRs.
/// Enumerates `sysfs_dir` when `given` is null or uses `^` exclude syntax. Returns 0 on any read/parse failure.
pub fn probeGidsInDir(io: std.Io, gpa: std.mem.Allocator, sysfs_dir: []const u8, given: ?[*:0]const u8, gid_set: bool, out: *[max_hcas][16]u8) u32 {
    var names: [max_hcas][64]u8 = undefined;
    var lens: [max_hcas]usize = undefined;
    const n = resolveHcasInDir(io, sysfs_dir, given, &names, &lens) catch return 0;
    const cwd = std.Io.Dir.cwd();
    for (0..n) |h| {
        const name = names[h][0..lens[h]];
        const idx = gidIndexInDir(io, gpa, sysfs_dir, name, gid_set) catch return 0;
        var pbuf: [256]u8 = undefined;
        const gpath = std.fmt.bufPrint(&pbuf, "{s}/{s}/ports/1/gids/{d}", .{ sysfs_dir, name, idx }) catch return 0;
        const text = cwd.readFileAlloc(io, gpath, gpa, .limited(64)) catch return 0;
        defer gpa.free(text);
        out[h] = parseGid(text) orelse return 0;
    }
    return n;
}

/// Probe configured (or sysfs-discovered) HCAs' RoCE v2 IPv4 GIDs without opening libibverbs or allocating MRs.
/// Returns the number of HCAs populated (0 if unavailable or any resolved HCA fails to read).
pub fn probeGids(io: std.Io, gpa: std.mem.Allocator, out: *[max_hcas][16]u8) u32 {
    const setting = hcaSetting() catch return 0;
    const gid_set = @import("sys").getenv("TF_ROCE_GID_INDEX") != null;
    return probeGidsInDir(io, gpa, "/sys/class/infiniband", setting, gid_set, out);
}

test "parseGid: decodes sysfs IPv4-mapped RoCE v2 GIDs and rejects malformed input" {
    const got = parseGid("0000:0000:0000:0000:0000:ffff:c0a8:c10b\n").?;
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 168, 193, 11 }, &got);
    try std.testing.expectEqual(@as(?[16]u8, null), parseGid("0000:0000:ffff"));
    try std.testing.expectEqual(@as(?[16]u8, null), parseGid("0000:0000:0000:0000:0000:ffff:zzzz:c10b"));
}

test "resolveHcasInDir and probeGidsInDir: handles 0 HCAs, unreadable GIDs, unset env, and ^ exclude syntax" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [128]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var gids: [max_hcas][16]u8 = @splat(@splat(0));
    var names: [max_hcas][64]u8 = undefined;
    var lens: [max_hcas]usize = undefined;

    // 1. 0 HCAs in sysfs -> fails closed (0 returned)
    try std.testing.expectEqual(@as(u32, 0), probeGidsInDir(io, gpa, root, null, false, &gids));
    try std.testing.expectError(error.NoHca, hcaNames("^rocep1s0f0", &names, &lens));
    try std.testing.expectError(error.NoHca, hcaNames("=^rocep1s0f0", &names, &lens));

    // Populate 3 fake HCAs: rocep1s0f0 (.193.11), rocep1s0f1 (.191.12), roceP2p1s0f0 (.194.11)
    const addHca = struct {
        fn run(d: std.Io.Dir, io_: std.Io, hca: []const u8, gtype: []const u8, gval: ?[]const u8) !void {
            var p: [128]u8 = undefined;
            try d.createDirPath(io_, try std.fmt.bufPrint(&p, "{s}/ports/1/gid_attrs/types", .{hca}));
            try d.createDirPath(io_, try std.fmt.bufPrint(&p, "{s}/ports/1/gids", .{hca}));
            try d.writeFile(io_, .{ .sub_path = try std.fmt.bufPrint(&p, "{s}/ports/1/gid_attrs/types/3", .{hca}), .data = gtype });
            if (gval) |v| {
                try d.writeFile(io_, .{ .sub_path = try std.fmt.bufPrint(&p, "{s}/ports/1/gids/3", .{hca}), .data = v });
            }
        }
    }.run;
    try addHca(tmp.dir, io, "rocep1s0f0", "RoCE v2\n", "0000:0000:0000:0000:0000:ffff:c0a8:c10b\n");
    try addHca(tmp.dir, io, "rocep1s0f1", "RoCE v2\n", "0000:0000:0000:0000:0000:ffff:c0a8:bf0c\n");
    try addHca(tmp.dir, io, "roceP2p1s0f0", "RoCE v2\n", "0000:0000:0000:0000:0000:ffff:c0a8:c20b\n");

    // 2. Unset TF_ROCE_HCA / NCCL_IB_HCA (given == null) enumerates sysfs in case-insensitive sorted order
    // so lowercase rocep1s0f* is not shadowed by uppercase roceP2p1s0f*.
    try std.testing.expectEqual(@as(u32, 3), probeGidsInDir(io, gpa, root, null, false, &gids));
    // Case-insensitive: "rocep1s0f0" (.193) < "rocep1s0f1" (.191) < "roceP2p1s0f0" (.194)
    try std.testing.expectEqual(@as(u8, 193), gids[0][14]);
    try std.testing.expectEqual(@as(u8, 191), gids[1][14]);
    try std.testing.expectEqual(@as(u8, 194), gids[2][14]);
    // Exact tie-break when case-insensitive keys match: uppercase 'P' < lowercase 'p'
    try std.testing.expect(hcaNameLess("roceP1s0f0", "rocep1s0f0"));
    try std.testing.expect(!hcaNameLess("rocep1s0f0", "roceP1s0f0"));
    try std.testing.expect(hcaNameLess("rocep1s0f0", "roceP2p1s0f0"));
    try std.testing.expect(!hcaNameLess("roceP2p1s0f0", "rocep1s0f0"));

    // 3. NCCL `^` prefix exclude syntax (`^roceP2` excludes roceP2p1s0f0, keeping the two rocep1s0* HCAs)
    try std.testing.expectEqual(@as(u32, 2), probeGidsInDir(io, gpa, root, "^roceP2", false, &gids));
    try std.testing.expectEqual(@as(u8, 193), gids[0][14]);
    try std.testing.expectEqual(@as(u8, 191), gids[1][14]);

    // 4. NCCL `^=` exact exclude syntax (`^=rocep1s0f0:1,roceP2p1s0f0`) keeps only rocep1s0f1
    try std.testing.expectEqual(@as(u32, 1), probeGidsInDir(io, gpa, root, "^=rocep1s0f0:1,roceP2p1s0f0", false, &gids));
    try std.testing.expectEqual(@as(u8, 191), gids[0][14]);

    // 5. Excluding all HCAs (`^roce`) fails closed (returns 0)
    try std.testing.expectEqual(@as(u32, 0), probeGidsInDir(io, gpa, root, "^roce", false, &gids));

    // 6. Unreadable GID on a configured/discovered HCA fails closed (returns 0)
    try addHca(tmp.dir, io, "roce_broken", "RoCE v2\n", null);
    try std.testing.expectEqual(@as(u32, 0), probeGidsInDir(io, gpa, root, null, false, &gids));
    try std.testing.expectEqual(@as(u32, 0), probeGidsInDir(io, gpa, root, "rocep1s0f0,roce_broken", false, &gids));
    // Excluding the broken HCA recovers the remaining 3 valid HCAs
    try std.testing.expectEqual(@as(u32, 3), probeGidsInDir(io, gpa, root, "^roce_broken", false, &gids));
}
