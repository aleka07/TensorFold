//! Which HCA carries each stripe to each peer on `roce.zig`'s path: `roce_pair_rule.zig`'s /24 rule, agreed by all.
const std = @import("std");
const verbs = @import("roce_verbs.zig");
const layout = @import("roce_layout.zig");
const pair_rule = @import("roce_pair_rule.zig");

pub const max_hcas = verbs.max_hcas;
pub const max_world = layout.max_world;
const rule = pair_rule.Rule(max_hcas, max_world);

const Pairs = rule.Pairs;
const pairsOf = rule.pairsOf;
const plan = rule.plan;
const sameNet = pair_rule.sameNet;

/// Every peer's pairs by rank (this rank's unused), each peer with `stripes` of them: the kernel's flags a peer.
pub const Plan = rule.Plan;

/// A four-rank switchless ring: direct /24 cables to `cw` and `ccw`, and 2-hop relay to `far` via both neighbors.
pub const Ring = struct {
    cw: u8,
    ccw: u8,
    far: u8,
};

pub const Topology = struct {
    plan: Plan,
    ring: ?Ring = null,
    /// True only when direct all-to-all /24 connectivity was positively confirmed across every rank.
    direct_confirmed: bool = false,
};

/// Whether stripe `s` leaves on our HCA `h` toward any peer (`post` makes room on that HCA first).
pub fn uses(p: *const Plan, s: usize, h: usize) bool {
    for (p.pairs) |pp| if (s < pp.n and pp.mine[s] == h) return true;
    return false;
}

/// Every rank's topology from every rank's GIDs: direct /24 mesh if all reach all, else 4-node switchless ring, else unknown fallback.
pub fn topology(all: anytype, me: usize) Topology {
    const direct_ok = blk: {
        for (0..all.len) |r| _ = planOf(all, r) catch break :blk false;
        break :blk true;
    };
    if (direct_ok) return .{ .plan = planOf(all, me) catch unreachable, .ring = null, .direct_confirmed = true };
    if (ringTopology(all, me)) |rt| return rt else |_| {}
    return .{ .plan = sameNumbered(all.len, me, all[me].n_hca), .ring = null, .direct_confirmed = false };
}

/// Every rank's plan from every rank's GIDs: the /24 pairs when they hold on every rank, else the same-numbered HCAs.
pub fn agreed(all: anytype, me: usize) Plan {
    for (0..all.len) |r| _ = planOf(all, r) catch return sameNumbered(all.len, me, all[me].n_hca);
    return planOf(all, me) catch unreachable;
}

/// Detect a 4-node switchless ring (2 direct /24 neighbors per rank, 1 opposite far peer) with canonical orientation.
fn ringTopology(all: anytype, me: usize) error{BadRecord}!Topology {
    if (all.len != 4) return error.BadRecord;
    const n_hca = all[0].n_hca;
    if (n_hca == 0 or n_hca > max_hcas or n_hca % 2 != 0) return error.BadRecord;
    const stripes = n_hca / 2;
    for (all) |*b| {
        if (b.n_hca != n_hca) return error.BadRecord;
        for (b.gid[0..n_hca]) |g| if (!v4(g)) return error.BadRecord;
    }
    var adj: [4][4]Pairs = @splat(@splat(.{}));
    var far_of: [4]usize = @splat(99);
    var deg: [4]usize = @splat(0);
    for (0..4) |a| {
        var used: [max_hcas]bool = @splat(false);
        for (0..4) |b| if (a != b) {
            const pp = pairsOf(all[a].gid[0..n_hca], all[b].gid[0..n_hca]);
            adj[a][b] = pp;
            if (pp.n == stripes) {
                deg[a] += 1;
                for (pp.mine[0..pp.n]) |h| used[h] = true;
            } else if (pp.n == 0) {
                far_of[a] = b;
            } else {
                return error.BadRecord;
            }
        };
        if (deg[a] != 2 or far_of[a] >= 4) return error.BadRecord;
        for (used[0..n_hca]) |u| if (!u) return error.BadRecord;
    }
    for (0..4) |a| {
        if (far_of[far_of[a]] != a) return error.BadRecord;
        for (0..4) |b| if (a != b) {
            if (adj[a][b].n != adj[b][a].n) return error.BadRecord;
            for (0..adj[a][b].n) |s| {
                var matched = false;
                for (0..adj[b][a].n) |k| {
                    if (adj[b][a].mine[k] == adj[a][b].theirs[s] and adj[b][a].theirs[k] == adj[a][b].mine[s]) {
                        matched = true;
                        break;
                    }
                }
                if (!matched) return error.BadRecord;
            }
        };
    }
    var n0: usize = 99;
    var n1: usize = 99;
    for (1..4) |b| if (adj[0][b].n == stripes) {
        if (n0 == 99) n0 = b else n1 = b;
    };
    if (n0 == 99 or n1 == 99) return error.BadRecord;
    const ring_order = [4]usize{ 0, n0, far_of[0], n1 };
    if (adj[ring_order[1]][ring_order[2]].n != stripes or adj[ring_order[3]][ring_order[2]].n != stripes) return error.BadRecord;
    var pos: usize = 0;
    for (ring_order, 0..) |r, idx| if (r == me) {
        pos = idx;
    };
    const cw = ring_order[(pos + 1) % 4];
    const far = ring_order[(pos + 2) % 4];
    const ccw = ring_order[(pos + 3) % 4];

    var out: Plan = .{ .stripes = stripes };
    for ([_]usize{ cw, ccw }) |nbr| {
        if (me < nbr) {
            out.pairs[nbr] = adj[me][nbr];
        } else {
            const ref = adj[nbr][me];
            out.pairs[nbr].n = ref.n;
            for (0..ref.n) |s| {
                out.pairs[nbr].mine[s] = ref.theirs[s];
                out.pairs[nbr].theirs[s] = ref.mine[s];
            }
        }
    }
    return .{
        .plan = out,
        .ring = .{ .cw = @intCast(cw), .ccw = @intCast(ccw), .far = @intCast(far) },
    };
}

/// Rank `me`'s /24 plan from `all[r].gid[0..all[r].n_hca]`; refused unless every GID is IPv4 (RoCE v2) and it holds.
fn planOf(all: anytype, me: usize) error{BadRecord}!Plan {
    if (all.len > max_world) return error.BadRecord;
    var per: [max_world]Pairs = @splat(.{});
    for (all, 0..) |*b, r| {
        if (b.n_hca == 0 or b.n_hca > max_hcas) return error.BadRecord;
        for (b.gid[0..b.n_hca]) |g| if (!v4(g)) return error.BadRecord;
        if (r != me) per[r] = pairsOf(all[me].gid[0..all[me].n_hca], b.gid[0..b.n_hca]);
    }
    return plan(per[0..all.len], me, all[me].n_hca);
}

/// A GID carrying an IPv4 address (::ffff:a.b.c.d), the only kind whose /24 the rule can read.
fn v4(g: [16]u8) bool {
    return std.mem.allEqual(u8, g[0..10], 0) and g[10] == 0xff and g[11] == 0xff;
}

/// The layout this path always used: every peer's stripe h from our HCA h to its HCA h.
pub fn sameNumbered(world: usize, me: usize, n_hca: u32) Plan {
    var out: Plan = .{ .stripes = n_hca };
    for (0..world) |r| if (r != me) {
        out.pairs[r].n = n_hca;
        for (0..n_hca) |h| {
            out.pairs[r].mine[h] = @intCast(h);
            out.pairs[r].theirs[h] = @intCast(h);
        }
    };
    return out;
}

const t = std.testing;

/// What a rank's record brings to the plan (`roce.zig`'s Blob carries the same two fields).
const Rec = struct { n_hca: u32 = 2, gid: [max_hcas][16]u8 = @splat(@splat(0)) };

fn gid(a: u8, b: u8, c: u8, d: u8) [16]u8 {
    return .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a, b, c, d };
}

fn rec2(g0: [16]u8, g1: [16]u8) Rec {
    return .{ .n_hca = 2, .gid = .{ g0, g1, @splat(0), @splat(0) } };
}

fn rec4(g0: [16]u8, g1: [16]u8, g2: [16]u8, g3: [16]u8) Rec {
    return .{ .n_hca = 4, .gid = .{ g0, g1, g2, g3 } };
}

fn expectSameNumbered(all: []const Rec) !void {
    for (0..all.len) |me| try t.expectEqualDeep(sameNumbered(all.len, me, all[me].n_hca), agreed(all, me));
}

// HCA 0 is port 0's function, HCA 1 port 1's; cables 0-1, 1-2 and 2-0 are each their own /24 (third octet 20, 21, 22)
const tri = [3]Rec{
    rec2(gid(10, 41, 22, 1), gid(10, 41, 20, 1)),
    rec2(gid(10, 41, 20, 2), gid(10, 41, 21, 2)),
    rec2(gid(10, 41, 21, 3), gid(10, 41, 22, 3)),
};

test "a switch, two rails and two ranks on cables keep the same-numbered HCAs: queue pairs, flags and kernel stride" {
    var sw: [4]Rec = undefined;
    for (&sw, 0..) |*r, i| r.* = rec2(gid(192, 0, 2, @intCast(10 + 2 * i)), gid(192, 0, 2, @intCast(11 + 2 * i)));
    try expectSameNumbered(&sw);
    var rails: [4]Rec = undefined;
    for (&rails, 0..) |*r, i| r.* = rec2(gid(198, 51, 100, @intCast(10 + i)), gid(198, 51, 101, @intCast(10 + i)));
    try expectSameNumbered(&rails);
    try expectSameNumbered(&.{ rec2(gid(10, 9, 0, 1), gid(10, 9, 1, 1)), rec2(gid(10, 9, 0, 2), gid(10, 9, 1, 2)) });
    const one = [2]Rec{ .{ .n_hca = 1, .gid = .{ gid(10, 9, 0, 1), @splat(0), @splat(0), @splat(0) } }, .{ .n_hca = 1, .gid = .{ gid(10, 9, 0, 2), @splat(0), @splat(0), @splat(0) } } };
    try expectSameNumbered(&one);
    // stripes equal n_hca and stripe h is HCA h, so the flag offsets and the kernel's stride are the old ones
    const p = agreed(&sw, 1);
    const l = layout.Layout.of(64 << 10, 4);
    try t.expectEqual(@as(u32, 2), p.stripes);
    for (0..4) |r| if (r != 1) for (0..p.stripes) |s| {
        const q = layout.peerIndex(1, r);
        try t.expectEqual(l.flagAt(1, q, p.pairs[r].mine[s], 2), l.flagAt(1, q, s, p.stripes));
    };
    for (0..2) |s| for (0..2) |h| try t.expectEqual(s == h, uses(&p, s, h));
}

test "a switchless triangle of GB10s, the same names everywhere, each cable a port 0 to a port 1: a stripe a peer" {
    for (0..3) |me| {
        // the same-numbered layout cannot connect it: some peer's same-numbered HCA is on another cable
        const old = sameNumbered(3, me, 2);
        var crossed = false;
        for (0..3) |r| if (r != me) for (0..2) |s| {
            crossed = crossed or !sameNet(tri[me].gid[old.pairs[r].mine[s]], tri[r].gid[old.pairs[r].theirs[s]]);
        };
        try t.expect(crossed);
        const p = agreed(&tri, me);
        try t.expectEqual(@as(u32, 1), p.stripes);
        for (0..3) |r| if (r != me) {
            const s = p.pairs[r];
            try t.expect(sameNet(tri[me].gid[s.mine[0]], tri[r].gid[s.theirs[0]]));
            // the peer's plan uses the same cable from its end
            const back = agreed(&tri, r).pairs[me];
            try t.expectEqual(s.mine[0], back.theirs[0]);
            try t.expectEqual(s.theirs[0], back.mine[0]);
        };
        // stripe 0 leaves on both HCAs, one peer each
        try t.expect(uses(&p, 0, 0) and uses(&p, 0, 1));
    }
}

test "a 4-node switchless ring (both single-rail 2-HCA and dual-rail 4-HCA) resolves to a canonical ring topology" {
    // 2-HCA single-rail ring
    var ring2: [4]Rec = undefined;
    for (&ring2, 0..) |*r, i| r.* = rec2(gid(10, 41, @intCast(i), 1), gid(10, 41, @intCast((i + 3) % 4), 2));
    for (0..4) |me| {
        const topo = topology(&ring2, me);
        try t.expect(topo.ring != null);
        const rg = topo.ring.?;
        try t.expectEqual(@as(u32, 1), topo.plan.stripes);
        try t.expectEqual(@as(u8, @intCast((me + 1) % 4)), rg.cw);
        try t.expectEqual(@as(u8, @intCast((me + 3) % 4)), rg.ccw);
        try t.expectEqual(@as(u8, @intCast((me + 2) % 4)), rg.far);
        try t.expectEqual(@as(u32, 0), topo.plan.pairs[rg.far].n);
    }

    // 4-HCA dual-rail Ring 2 topology (exact subnets of gx10-14, gx10-12, gx10-4, gx10-13)
    const ring4 = [4]Rec{
        // rank 0 (gx10-14): f0=.193.11, f1=.191.12, P2f0=.194.11, P2f1=.192.12
        rec4(gid(192, 168, 193, 11), gid(192, 168, 191, 12), gid(192, 168, 194, 11), gid(192, 168, 192, 12)),
        // rank 1 (gx10-12): f0=.193.12, f1=.195.11, P2f0=.194.12, P2f1=.196.11
        rec4(gid(192, 168, 193, 12), gid(192, 168, 195, 11), gid(192, 168, 194, 12), gid(192, 168, 196, 11)),
        // rank 2 (gx10-4):  f0=.195.12, f1=.197.11, P2f0=.196.12, P2f1=.198.11
        rec4(gid(192, 168, 195, 12), gid(192, 168, 197, 11), gid(192, 168, 196, 12), gid(192, 168, 198, 11)),
        // rank 3 (gx10-13): f0=.191.11, f1=.197.12, P2f0=.192.11, P2f1=.198.12
        rec4(gid(192, 168, 191, 11), gid(192, 168, 197, 12), gid(192, 168, 192, 11), gid(192, 168, 198, 12)),
    };
    for (0..4) |me| {
        const topo = topology(&ring4, me);
        try t.expect(topo.ring != null);
        const rg = topo.ring.?;
        try t.expectEqual(@as(u32, 2), topo.plan.stripes);
        try t.expectEqual(@as(u8, @intCast((me + 1) % 4)), rg.cw);
        try t.expectEqual(@as(u8, @intCast((me + 3) % 4)), rg.ccw);
        try t.expectEqual(@as(u8, @intCast((me + 2) % 4)), rg.far);
        try t.expectEqual(@as(u32, 0), topo.plan.pairs[rg.far].n);
        for ([_]usize{ rg.cw, rg.ccw }) |nbr| {
            const p = topo.plan.pairs[nbr];
            const back = topology(&ring4, nbr).plan.pairs[me];
            try t.expectEqual(@as(u32, 2), p.n);
            for (0..2) |s| {
                try t.expect(sameNet(ring4[me].gid[p.mine[s]], ring4[nbr].gid[p.theirs[s]]));
                // Stripe s agrees on both ends of the link!
                try t.expectEqual(p.mine[s], back.theirs[s]);
                try t.expectEqual(p.theirs[s], back.mine[s]);
            }
        }
    }

    // rank 0 reaches both peers on its own cables, but ranks 1 and 2 share none: rank 0 alone must not pair by /24
    const lone = [3]Rec{
        rec2(gid(10, 7, 1, 1), gid(10, 7, 2, 1)),
        rec2(gid(10, 7, 1, 2), gid(10, 7, 3, 2)),
        rec2(gid(10, 7, 2, 3), gid(10, 7, 4, 3)),
    };
    _ = try planOf(&lone, 0);
    try t.expectError(error.BadRecord, planOf(&lone, 1));
    try expectSameNumbered(&lone);
    // the triangle again, with one GID that is not IPv4 (TF_ROCE_GID_INDEX naming another entry): no /24 to read
    var six = tri;
    six[2].gid[1][10] = 0;
    try expectSameNumbered(&six);
}

test "TF_ROCE_HCA past max_hcas names is refused by name instead of cut, and NCCL_IB_HCA is left to NCCL" {
    const environment = @import("sys").environment;
    try t.expectEqual(@as(u64, max_hcas), environment.rule("TF_ROCE_HCA").max);
    try t.expectEqual(@as(?u64, 4), try environment.parse("TF_ROCE_HCA", "rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1"));
    try t.expectError(error.InvalidEnvironment, environment.parse("TF_ROCE_HCA", "a,b,c,d,e"));
    var names: [max_hcas][64]u8 = undefined;
    var lens: [max_hcas]usize = undefined;
    try t.expectEqual(@as(u32, 4), try verbs.hcaNames("a,b,c,d,e", &names, &lens));
}

test "topology direct_confirmed fails closed on 0 HCAs, unreadable/non-IPv4 GIDs, and 4-node rings" {
    // 0 HCAs (e.g. sysfs probe returned 0 / ^ excluded all HCAs) -> direct_confirmed MUST be false
    const empty = [4]Rec{ .{ .n_hca = 0 }, .{ .n_hca = 0 }, .{ .n_hca = 0 }, .{ .n_hca = 0 } };
    for (0..4) |me| {
        const topo = topology(&empty, me);
        try t.expect(!topo.direct_confirmed);
        try t.expect(topo.ring == null);
    }
    // Partial failure: 1 rank has 0 HCAs or non-IPv4 GID -> direct_confirmed MUST be false
    var partial: [4]Rec = undefined;
    for (&partial, 0..) |*r, i| r.* = rec2(gid(192, 0, 2, @intCast(10 + 2 * i)), gid(192, 0, 2, @intCast(11 + 2 * i)));
    try t.expect(topology(&partial, 0).direct_confirmed);
    partial[2].n_hca = 0;
    try t.expect(!topology(&partial, 0).direct_confirmed);
    partial[2] = rec2(gid(192, 0, 2, 14), .{ 0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 });
    try t.expect(!topology(&partial, 0).direct_confirmed);
    // 4-node switchless ring -> ring != null and direct_confirmed == false
    var ring2: [4]Rec = undefined;
    for (&ring2, 0..) |*r, i| r.* = rec2(gid(10, 41, @intCast(i), 1), gid(10, 41, @intCast((i + 3) % 4), 2));
    for (0..4) |me| {
        const topo = topology(&ring2, me);
        try t.expect(topo.ring != null);
        try t.expect(!topo.direct_confirmed);
    }
}
