//! Piggybacked decode-in-prefill continuous batching: advance active decode windows inside a prefill chunk pass.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Outcome = @import("engine.zig").Outcome;
const Stream = @import("stream.zig").Stream;
const LogRow = @import("logprob.zig").Row;
const be = @import("backend.zig");
const win = @import("windows.zig");
const depth = @import("depth.zig");
const open = @import("open.zig");
const lone_costs = @import("lone_costs.zig");
const ev = @import("events.zig");
const trail = @import("trail.zig");
const Plan = win.Plan;
const f = ev.f;
const str = trail.str;
const int = trail.int;

/// Whether the backend can piggyback live decode windows onto a chunked prefill step.
pub fn canPiggyback(e: *const Engine) bool {
    return e.backend.vtable.prefill_with_verify != null;
}

/// One chunk of `s`'s prompt pass co-batched with live decode streams' verify windows; true once `s` is opened.
/// Falls back cleanly to separate decode verify + chunked prefill on `error.PiggybackRefused`, without losing drafts.
pub fn fillStepWithDecode(e: *Engine, s: *Stream, first: bool, hook: ?be.Committed, max_rows: u32) !bool {
    const pwv = e.backend.vtable.prefill_with_verify orelse return open.fillStreamCommitted(e, s, first, hook, max_rows);
    if (s.promptOnly() or s.images.len > 0) return open.fillStreamCommitted(e, s, first, hook, max_rows);

    _ = e.arena.reset(.retain_capacity);
    const a = e.arena.allocator();

    // Collect live, runnable decode streams (never paused or already finished).
    var live: std.ArrayList(*Stream) = .empty;
    for (e.live.items) |d| {
        if (!d.finished and !d.paused) try live.append(a, d);
    }
    if (live.items.len == 0) return open.fillStreamCommitted(e, s, first, hook, max_rows);

    // Land any pipelined in-flight tokens before synchronous verify (same contract as Engine.step).
    var landed_any = false;
    for (live.items) |d| {
        if (d.inflight != null) {
            try e.landInflight(d);
            landed_any = true;
        }
    }
    if (landed_any) {
        var kept: usize = 0;
        for (live.items) |d| {
            if (d.finished) continue;
            live.items[kept] = d;
            kept += 1;
        }
        live.shrinkRetainingCapacity(kept);
        if (live.items.len == 0) {
            try trail.resolve(e);
            try e.sweep();
            return open.fillStreamCommitted(e, s, first, hook, max_rows);
        }
    }

    // Check cancellation before planning windows (win.plan consumes s.next and s.force).
    if (s.isCancelled()) {
        e.backend.release(s);
        return error.Cancelled;
    }

    if (first) try trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) });
    try trail.event(e, &.{ f("ev", str("step")), f("index", int(e.steps)) });
    e.steps += 1;

    try e.late.flush(e, Engine.askDrafts);

    const chosen: []*Stream = if (live.items.len > 1 and e.cfg.family_streams) blk: {
        const picked = try e.takeTurns(live.items);
        e.shared_rounds += 1;
        for (picked) |d| d.served = e.shared_rounds;
        break :blk picked;
    } else live.items[0..1];

    e.alone = chosen.len == 1;
    if (!e.alone) for (chosen) |d| {
        d.shared_round = true;
    };

    const plans = try a.alloc(Plan, chosen.len);
    for (chosen, plans) |d, *p| p.* = try win.plan(e, d, null);
    if (plans.len == 1) {
        if (plans[0].kind == .head and (e.cfg.node_probabilities or e.trim != null or lone_costs.enabled(e, plans[0])))
            try win.allocate(e, plans);
        try win.constrain(e, &plans[0]);
    } else {
        try win.allocate(e, plans);
        try @import("grammar_parallel.zig").constrain(e, plans);
    }

    const windows = try a.alloc(be.Window, plans.len);
    const out = try a.alloc(be.Verified, plans.len);
    for (plans, windows, out) |p, *w, *o| {
        w.* = try win.build(e, p, false);
        o.* = .{
            .sampled = try a.alloc(u32, w.rows()),
            .drafts = try a.alloc(u32, w.rows() - 1),
            .rows = if (p.stream.logprobs != null) try a.alloc(LogRow, w.rows()) else &.{},
        };
    }

    const done = pwv(e.backend.ptr, s, max_rows, windows, out) catch |err| switch (err) {
        error.PiggybackRefused => {
            // Backend left all state untouched; finish the planned decode round normally so no drafts/forced tokens are lost,
            // then run the prefill chunk separately.
            try e.backend.verify(windows, out);
            try finishDecoded(e, plans, windows, out);
            return open.fillStreamCommitted(e, s, false, hook, max_rows);
        },
        error.Cancelled, error.LaneMemory => {
            // Prefill failed before forward launched; preserve already-planned decode windows by running them cleanly.
            try e.backend.verify(windows, out);
            try finishDecoded(e, plans, windows, out);
            if (err == error.Cancelled) e.backend.release(s);
            return err;
        },
        else => return err,
    };

    // Piggybacked forward succeeded: conclude, draft, keep, and sweep the decode windows (without timing pollution).
    try finishDecoded(e, plans, windows, out);

    if (!done) return false;
    try open.openedCommitted(e, s, .rule, hook);
    return true;
}

/// Conclude, draft, rollback (`keep`), and sweep decode windows without feeding mixed prefill timing into decode cost rules.
fn finishDecoded(e: *Engine, plans: []const Plan, windows: []const be.Window, out: []const be.Verified) !void {
    const a = e.arena.allocator();
    const outcomes = try a.alloc(Outcome, plans.len);
    const paths = try a.alloc([]const u32, plans.len);
    for (plans, windows, out, outcomes, paths) |p, w, o, *oc, *path| {
        const tokens = try win.tokens(e, w, o);
        oc.* = try e.conclude(p.stream, p, o.sampled, o.rows, tokens, try win.rowParents(e, w), w.positions);
        path.* = oc.path;
        const rows: u32 = @intCast(w.rows());
        p.stream.min_rows = if (p.stream.min_rows == 0) rows else @min(p.stream.min_rows, rows);
    }

    if (plans.len == 1) {
        const d = plans[0].stream;
        if (e.cfg.family_mtp and d.drafts) {
            var w = win.who(d);
            const depth_want: u32 = @intCast(try e.rule.headDepth(&w, null, win.probe(e)));
            try e.askDrafts(&.{.{
                .stream = d,
                .follow = outcomes[0].follow,
                .rows = outcomes[0].path,
                .start = plans[0].position,
                .position = d.cache_len + 1,
                .depth = depth_want,
            }});
        }
    } else {
        const sampled = win.anySampled(plans);
        var heads: std.ArrayList(usize) = .empty;
        for (plans, 0..) |p, i| {
            if (e.cfg.family_mtp and p.stream.drafts) try heads.append(a, i);
        }
        const whos = try a.alloc(depth.Who, heads.items.len);
        for (whos, heads.items) |*w, i| w.* = win.who(plans[i].stream);
        const budgets = try a.alloc(i64, heads.items.len);
        if (e.cfg.allocate_shared_drafts)
            try @import("shared_drafts.zig").budgets(e, plans, heads.items, budgets)
        else if (e.cfg.plain_guard)
            try e.rule.budgetsFor(whos, win.probe(e), sampled, budgets, plans.len)
        else
            try e.rule.budgets(whos, win.probe(e), sampled, budgets);
        const ids = try a.alloc(ev.Value, heads.items.len);
        for (ids, heads.items) |*id, i| id.* = str(plans[i].stream.id);
        try trail.event(e, &.{ f("ev", str("budgets")), f("streams", .{ .list = ids }), f("depths", .{ .i64s = budgets }) });
        if (heads.items.len > 0 and e.cfg.draft_streams) {
            const requests = try a.alloc(be.DraftRequest, heads.items.len);
            for (requests, heads.items, budgets) |*r, i, d| {
                const s = plans[i].stream;
                r.* = .{
                    .stream = s,
                    .follow = outcomes[i].follow,
                    .rows = outcomes[i].path,
                    .start = plans[i].position,
                    .position = s.cache_len + 1,
                    .depth = @intCast(d),
                };
            }
            try e.askDrafts(requests);
        } else {
            for (heads.items, budgets) |i, d| {
                const s = plans[i].stream;
                var w = win.who(s);
                const depth_want: u32 = @intCast(try e.rule.headDepth(&w, d, win.probe(e)));
                try e.askDrafts(&.{.{
                    .stream = s,
                    .follow = outcomes[i].follow,
                    .rows = outcomes[i].path,
                    .start = plans[i].position,
                    .position = s.cache_len + 1,
                    .depth = depth_want,
                }});
            }
        }
    }

    try e.backend.keep(windows, paths);
    if (e.backend.round_observer != null) e.backend.observed(paths);
    try trail.resolve(e);
    try e.sweep();
    try trail.state(e);
}
