//! A round's windows (Python `_plan_window`, `_copy_proposal`, `_allocate`): forced, copied or drafted rows.
const std = @import("std");
const accept = @import("accept.zig");
const alloc = @import("allocate.zig");
const be = @import("backend.zig");
const depth = @import("depth.zig");
const fill = @import("fill.zig");
const shape = @import("shape.zig");
const ev = @import("events.zig");
const trail = @import("trail.zig");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const Value = ev.Value;
const f = ev.f;

pub const Kind = enum { forced, copy, head, fill, grammar, none };

/// One stream's window as planned, then as allocated (Python's plan lists).
pub const Plan = struct {
    stream: *Stream,
    position: u64, // the stream's cache length when the round started
    kind: Kind,
    held: u32 = 0, // head drafts the backend holds
    tokens: []const u32 = &.{}, // drafts known on the host (forced, copied, tree)
    forced: []const u32 = &.{},
    parents: ?[]const i32 = null, // a tree's drafts' parents
    branch_from: u32 = 0, // the first row of suffix-match branches (0: none; lanes/fill.zig)
    tried: bool = false, // the planner read the head's chain back to graft branches
    lanes: ?*const shape.Shape = null, // the held drafts' tree shape (each lane's depth and rank)
    masks: []const u32 = &.{}, // structured output: the rows' allowed-token bits (constrain)
    grammar_from: u32 = 0, // the first row the grammar drafted itself (0: none)

    pub fn count(p: Plan) usize {
        return p.held + p.tokens.len;
    }
};

/// Forced tokens first, then a copied continuation, then the head's drafts (Python `_plan_window`).
pub fn plan(e: *Engine, s: *Stream, copied: ?[]const u32) !Plan {
    const a = e.arena.allocator();
    var p: Plan = .{ .stream = s, .position = s.cache_len, .kind = .none };
    const queued = s.next;
    s.next = null;
    defer if (queued) |q| {
        if (q.tokens) |t| e.gpa.free(t);
        if (q.parents) |parents| e.gpa.free(parents);
    };
    if (s.force.items.len > 0) {
        s.copy_cache.invalidate();
        const width: usize = if (s.drafts) @min(e.cfg.base_width, e.cfg.batch_rows) else 1;
        const take = @min(width - 1, s.force.items.len);
        const forced = try a.dupe(u32, s.force.items[0..take]);
        s.force.replaceRangeAssumeCapacity(0, take, &.{});
        p.kind = .forced;
        p.forced = forced;
        p.tokens = forced;
    } else {
        var copy: []const u32 = &.{};
        if (copied) |c| {
            s.copy_cache.invalidate();
            copy = c;
        } else if (s.drafts) copy = try copyProposalCached(e, s, true) else s.copy_cache.invalidate();
        if (copy.len > 0) {
            p.kind = .copy;
            p.tokens = try a.dupe(u32, copy);
        } else if (s.drafts and queued != null) {
            const q = queued.?;
            if (q.tokens) |t| {
                p.tokens = try a.dupe(u32, t);
                if (q.parents) |parents| {
                    if (!accept.isChain(parents)) p.parents = try a.dupe(i32, parents);
                }
            } else {
                p.held = q.count;
                if (s.lanes) |*l| {
                    // a held tree is a lone stream's (shared rounds verify chains); a chain's lanes are observed too
                    if (q.parents) |parents| {
                        if (e.alone) p.parents = try a.dupe(i32, parents) else p.held = 0;
                    }
                    if (p.held > 0) p.lanes = l;
                }
            }
            if (p.count() > 0) p.kind = .head;
        }
    }
    if (e.cfg.fill_lanes > 0 and s.drafts and p.kind != .forced and (p.parents == null or p.lanes != null)) try fillLanes(e, s, &p);
    try trail.event(e, &.{ f("ev", trail.str("plan")), f("stream", trail.str(s.id)), f("kind", trail.str(@tagName(p.kind))), f("n", trail.int(p.count())), f("tree", .{ .bool = p.parents != null }) });
    return p;
}

/// Suffix-match branches grafted onto the planned drafts, up to cfg.fill_lanes rows.
fn fillLanes(e: *Engine, s: *Stream, p: *Plan) !void {
    const a = e.arena.allocator();
    const first = p.count();
    const room = @min(@as(usize, e.cfg.fill_lanes) -| (1 + first), s.graft_room orelse std.math.maxInt(u32));
    if (room == 0) return;
    const found = try fill.suffixCandidates(a, s.context.items, 16, e.cfg.fill_match, room, 8);
    if (found.len == 0 or (s.graft_hit < e.cfg.fill_floor and s.rounds % 8 != 0)) return;
    // the trunk's lanes: the drafts in order for a chain, a tree's rank-0 path from the pending row
    var trunk_lanes: [shape.max_depth * shape.ranks * 4]usize = undefined;
    const levels = if (p.lanes) |l| shape.chainLanes(l.*, &trunk_lanes) else first;
    if (p.lanes == null) {
        for (trunk_lanes[0..first], 0..) |*x, k| x.* = k;
    }
    const trunk = try headTrunk(e, s, p.*, levels) orelse return;
    p.tried = p.held > 0;
    const b = try fill.graft(a, trunk, found, room);
    if (b.tokens.len == 0) return;
    const parents = try a.alloc(i32, first + b.tokens.len);
    if (p.parents) |held| {
        @memcpy(parents[0..first], held);
    } else {
        for (parents[0..first], 0..) |*q, k| q.* = @as(i32, @intCast(k)) - 1;
    }
    // a graft's parent: the pending row, a trunk level (that level's lane), or one of its own rows (after the drafts)
    for (parents[first..], b.parents) |*q, g| q.* = if (g < 0) -1 else if (g < levels) @intCast(trunk_lanes[@intCast(g)]) else @intCast(first + @as(usize, @intCast(g)) - levels);
    p.tokens = if (p.held > 0) b.tokens else try std.mem.concat(a, u32, &.{ p.tokens, b.tokens });
    p.parents = parents;
    p.branch_from = @intCast(1 + first);
    if (p.kind == .none) p.kind = .fill;
}

/// The planned drafts' trunk of `levels` lanes: host drafts as they are, held ones with the head's ranks (null: unread).
fn headTrunk(e: *Engine, s: *Stream, p: Plan, levels: usize) !?fill.Trunk {
    if (p.held == 0) return .{ .tokens = p.tokens };
    const a = e.arena.allocator();
    const read = e.backend.vtable.alternatives orelse return null;
    const alts = try a.alloc(be.Alternative, levels);
    if (try read(e.backend.ptr, s, alts) < levels) return null;
    const chain = try a.alloc(u32, levels);
    const others = try a.alloc([3]u32, levels);
    for (alts, chain, others) |x, *t, *o| {
        t.* = x.tokens[0];
        o.* = x.tokens[1..4].*;
    }
    return .{ .tokens = chain, .others = others };
}

/// Width cap for a copy proposal: solo unmasked streams may ramp up to `max_copy`, while shared or grammar-constrained
/// streams stay strictly bounded by `family_width - 1`.
fn copyWidth(e: *const Engine, s: *const Stream) u32 {
    const base_max = e.cfg.family_width -| 1;
    if (s.grammar != null) return @min(e.cfg.first_copy, base_max);
    return if (e.alone) (s.copy_width orelse e.cfg.first_copy) else @min(e.cfg.first_copy, base_max);
}

/// Single-probe cached copy proposal: probes `SuffixLookup.propose()` at most once per round state so lookahead
/// probes (depth.zig / headDepth) and planning never double-mutate the proposer's silence counter or proposal counts.
/// Cache invalidates cleanly on any context, pending, grammar, mode, forced, draft_room, alone, admission_epoch,
/// width, or proposer change. When `consume` is true, duplicates the cached slice into the round arena and clears cache.
pub fn copyProposalCached(e: *Engine, s: *Stream, consume: bool) ![]const u32 {
    const p = s.proposer orelse {
        s.copy_cache.invalidate();
        return &.{};
    };
    if (e.cfg.max_copy == 0 or s.force.items.len > 0) {
        s.copy_cache.invalidate();
        return &.{};
    }
    const width = copyWidth(e, s);
    const room = s.draftRoom();
    const c = &s.copy_cache;
    const hit = c.valid and
        c.context_len == s.context.items.len and
        c.pending == s.pending and
        c.grammar == s.grammar and
        c.mode == s.mode and
        c.forced == (s.force.items.len > 0) and
        c.draft_room == room and
        c.alone == e.alone and
        c.admission_epoch == e.admission_epoch and
        c.width == width and
        c.proposer == p.ptr;
    if (!hit) {
        c.invalidate();
        const copied = p.propose(s.context.items, @min(@as(i64, width), room - 1)) catch return &.{};
        if (copied.len >= 2 and p.lastMatch() >= e.cfg.enter_match) {
            try c.tokens.appendSlice(e.gpa, copied);
        }
        c.valid = true;
        c.context_len = s.context.items.len;
        c.pending = s.pending;
        c.grammar = s.grammar;
        c.mode = s.mode;
        c.forced = s.force.items.len > 0;
        c.draft_room = room;
        c.alone = e.alone;
        c.admission_epoch = e.admission_epoch;
        c.width = width;
        c.proposer = p.ptr;
    }
    if (consume) {
        const out = if (c.tokens.items.len > 0) try e.arena.allocator().dupe(u32, c.tokens.items) else &.{};
        c.invalidate();
        return out;
    }
    return c.tokens.items;
}

/// Copied spans backed by `enter_match` matching tokens (Python `_copy_proposal`), cached once per round.
pub fn copyProposal(e: *Engine, s: *Stream) ![]const u32 {
    return copyProposalCached(e, s, false);
}

pub fn copyAhead(ptr: *anyopaque, w: *const depth.Who) bool {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    const s: *Stream = @ptrCast(@alignCast(w.stream.?));
    const copied = copyProposalCached(e, s, false) catch return false;
    return copied.len > 0;
}

pub fn probe(e: *Engine) depth.Probe {
    return .{ .ptr = e, .copy = copyAhead };
}

pub fn who(e: *const Engine, s: *Stream) depth.Who {
    return .{
        .state = &s.depth,
        .draft_room = s.draftRoom(),
        .finished = s.finished,
        .forced = s.force.items.len > 0,
        .suppress_copy_pass = e.alone and e.cfg.suppress_copy_pass and s.grammar == null and s.force.items.len == 0,
        .granted = s.granted,
        .gain = s.gain,
        .gain_at = s.gain_at,
        .stream = s,
    };
}

/// Trim draft prefixes by landing probability to the shared width with the most expected tokens a ms.
pub fn allocate(e: *Engine, plans: []Plan) !void {
    const a = e.arena.allocator();
    const fixed = try a.alloc(u32, plans.len);
    const probs = try a.alloc([]const f64, plans.len);
    for (plans, fixed, probs) |p, *fx, *pr| {
        const n = p.count();
        if (p.kind == .forced or n == 0) {
            fx.* = 1 + @as(u32, @intCast(if (p.kind == .forced) n else 0));
            pr.* = &.{};
        } else if (p.kind == .copy) {
            fx.* = 1;
            pr.* = try alloc.chainProbabilities(a, &.{e.cfg.copy_rate}, n);
        } else {
            fx.* = 1;
            pr.* = try nodeChances(e, p.stream, n);
        }
    }
    const counts = try alloc.allocateRows(a, fixed, probs, &e.cfg.shared_costs, e.rule.overheadMs(plans.len), @max(plans.len, e.cfg.batch_rows), e.rule.draft_row_ms, plans.len);
    for (plans, probs, counts) |*p, chances, c| {
        if (p.kind == .head) {
            p.stream.granted = c;
            var g: f64 = 0.0;
            p.stream.gain_at[0] = 0.0;
            for (chances[0..@min(c, chances.len)], 1..) |x, j| {
                g += x;
                if (j < p.stream.gain_at.len) p.stream.gain_at[j] = g;
            }
            p.stream.gain = g;
        }
        if (chances.len == 0 or c == chances.len) continue;
        if (c == 0) {
            p.kind = .none;
            p.held = 0;
            p.tokens = &.{};
            p.parents = null;
        } else if (p.parents) |parents| {
            const tree = try accept.sanitizeTree(a, p.tokens, parents, c);
            p.tokens = tree.tokens;
            p.parents = tree.parents;
        } else if (p.held > 0) {
            p.held = c;
        } else p.tokens = p.tokens[0..c];
    }
    const rows = try a.alloc(Value, plans.len);
    for (rows, plans) |*r, p| {
        const pair = try a.alloc(Value, 2);
        pair[0] = trail.str(@tagName(p.kind));
        pair[1] = trail.int(p.count());
        r.* = .{ .list = pair };
    }
    try trail.event(e, &.{ f("ev", trail.str("alloc")), f("plans", .{ .list = rows }) });
}

/// The head's chance for each held draft, else chain chances from the stream's per-depth acceptance.
pub fn nodeChances(e: *Engine, s: *Stream, n: usize) ![]const f64 {
    const a = e.arena.allocator();
    if (e.cfg.node_probabilities) {
        if (e.backend.vtable.probabilities) |chances| {
            const out = try a.alloc(f64, n);
            if (try chances(e.backend.ptr, s, out)) return out;
        }
    }
    return alloc.chainProbabilities(a, try e.rule.rates(who(e, s)), n);
}

/// Structured output: the rows an accepted path can use, each row's bits, and the grammar's drafts after a lone chain.
pub fn constrain(e: *Engine, p: *Plan) !void {
    const g = p.stream.grammar orelse return;
    const a = e.arena.allocator();
    if (p.held > 0) {
        // the held drafts (a chain or a tree, in window order) come back as host tokens, grafts after them
        const read = e.backend.vtable.held orelse return error.HeldDraftsUnreadable;
        const held = try a.alloc(u32, p.held);
        try read(e.backend.ptr, p.stream, held);
        p.tokens = try std.mem.concat(a, u32, &.{ held, p.tokens });
        p.held = 0;
    }
    const rows = try a.alloc(u32, 1 + p.tokens.len);
    rows[0] = p.stream.pending.?;
    @memcpy(rows[1..], p.tokens);
    const grows = p.stream.drafts and p.kind != .forced and e.alone;
    const room = if (grows) @max(rows.len, e.cfg.family_width) else rows.len;
    const w = try g.window(a, rows, try accept.rowParents(a, rows.len, p.parents), p.kind == .forced, room);
    p.masks = w.masks;
    if (w.rows.len == rows.len and w.extra.len == 0) return;
    if (w.rows.len < rows.len) p.lanes = null; // the tree shape no longer matches the rows
    const kept = try a.alloc(u32, w.rows.len - 1 + w.extra.len);
    for (kept[0 .. w.rows.len - 1], w.rows[1..]) |*t, r| t.* = rows[r];
    @memcpy(kept[w.rows.len - 1 ..], w.extra);
    p.tokens = kept;
    if (w.extra.len > 0) p.grammar_from = @intCast(w.rows.len);
    if (p.parents != null) {
        const parents = try a.alloc(i32, kept.len);
        for (parents, w.parents[1..]) |*q, r| q.* = r - 1;
        p.parents = if (accept.isChain(parents)) null else parents;
    }
    if (p.branch_from > 0) {
        var below: u32 = 0;
        for (w.rows) |r| below += @intFromBool(r < p.branch_from);
        p.branch_from = below;
    }
    if (p.kind != .forced and w.rows.len == 1) p.kind = if (w.extra.len > 0) .grammar else .none;
}

/// The window's rows, parents and keyed positions, ready for the backend.
pub fn build(e: *Engine, p: Plan, early: bool) !be.Window {
    const a = e.arena.allocator();
    const rows = 1 + p.count();
    const parents = try accept.rowParents(a, rows, p.parents);
    const ds = try accept.depths(a, parents);
    const positions = try a.alloc(u64, rows);
    for (positions, ds) |*x, d| x.* = p.position + 1 + d;
    return .{ .stream = p.stream, .pending = p.stream.pending.?, .held = p.held, .tokens = p.tokens, .parents = if (p.parents != null) parents else null, .positions = positions, .early = early, .copy = p.kind == .copy, .masks = p.masks };
}

pub fn rowParents(e: *Engine, w: be.Window) ![]const i32 {
    if (w.parents) |p| return p;
    return accept.rowParents(e.arena.allocator(), w.rows(), null);
}

/// The rows' tokens: the pending one, then the drafts (held drafts as the backend read them back).
pub fn tokens(e: *Engine, w: be.Window, o: be.Verified) ![]u32 {
    const out = try e.arena.allocator().alloc(u32, w.rows());
    out[0] = w.pending;
    @memcpy(out[1 .. 1 + w.held], o.drafts[0..w.held]);
    @memcpy(out[1 + w.held ..], w.tokens);
    return out;
}
