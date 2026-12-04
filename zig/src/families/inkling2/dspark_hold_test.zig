//! Host unit tests for Wave 2 G1.1 (0119): fixed-block hold-cost subtraction (no double-charge),
//! block_ms invariance, filler-lane zero-hold reporting, residual clamping, and shared_plain_wait_most cap.
const std = @import("std");
const t = std.testing;
const lanes = @import("lanes");
const be = lanes.backend;
const dr = lanes.drafter;
const drafted = lanes.drafted;
const fake = lanes.fake;
const depth = lanes.depth;
const hold_price = lanes.hold_price;
const Engine = lanes.Engine;
const Config = lanes.Config;
const Stream = lanes.Stream;

const HoldClock = struct {
    target: fake.Fake,
    costs: []const lanes.config.Cost,
    hold_costs: []const hold_price.HoldCost,
    sampled_hold_costs: []const hold_price.HoldCost,
    true_fixed: f64 = 1.5,
    runtime_skew: f64 = 0.0,
    last_hold_ms: f64 = 0.0,
    last_held_streams: u32 = 0,
    last_held_depth: u32 = 0,

    fn self(ptr: *anyopaque) *@This() {
        return @ptrCast(@alignCast(ptr));
    }
    fn clock(c: *@This()) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }
    fn start(ptr: *anyopaque) void {
        const c = self(ptr);
        c.last_hold_ms = 0;
        c.last_held_streams = 0;
        c.last_held_depth = 0;
    }
    fn forwardMs(c: *const @This(), rows: usize) f64 {
        var best: f64 = 44.0;
        for (c.costs) |item| {
            if (item.width == rows) return item.ms;
            if (item.width <= rows) best = item.ms;
        }
        return best;
    }
    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c = self(ptr);
        return c.forwardMs(c.target.last_rows) + c.true_fixed + c.last_hold_ms + c.runtime_skew;
    }
    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const target: *fake.Fake = @ptrCast(@alignCast(ptr));
        const c: *@This() = @fieldParentPtr("target", target);
        var hs: u32 = 0;
        var hd: u32 = 0;
        var any_sampled = false;
        for (requests) |r| {
            if (r.stream.sampling != null) any_sampled = true;
            if (r.depth > 0) {
                hs += 1;
                hd = @max(hd, r.depth);
            }
        }
        c.last_held_streams = hs;
        c.last_held_depth = hd;
        if (hs > 0 and hd > 0) {
            const tbl = if (any_sampled and c.sampled_hold_costs.len > 0) c.sampled_hold_costs else c.hold_costs;
            c.last_hold_ms = hold_price.holdMs(tbl, hs, @intCast(hd));
        } else {
            c.last_hold_ms = 0;
        }
        try target.backend().vtable.draft(ptr, requests);
    }
    fn lastHold(ptr: *anyopaque) be.HoldReport {
        const target: *fake.Fake = @ptrCast(@alignCast(ptr));
        const c: *@This() = @fieldParentPtr("target", target);
        return .{ .streams = c.last_held_streams, .depth = c.last_held_depth };
    }
};

const table_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 24.0 },
    .{ .width = 2, .ms = 32.0 },
    .{ .width = 3, .ms = 38.0 },
    .{ .width = 4, .ms = 44.0 },
    .{ .width = 8, .ms = 56.0 },
    .{ .width = 12, .ms = 66.0 },
    .{ .width = 16, .ms = 75.0 },
    .{ .width = 20, .ms = 84.0 },
    .{ .width = 32, .ms = 108.0 },
};

const table_holds = [_]hold_price.HoldCost{
    .{ .streams = 1, .depth = 1, .ms = 3.2 },
    .{ .streams = 1, .depth = 2, .ms = 3.5 },
    .{ .streams = 1, .depth = 4, .ms = 4.0 },
    .{ .streams = 1, .depth = 7, .ms = 4.5 },
    .{ .streams = 2, .depth = 1, .ms = 4.2 },
    .{ .streams = 2, .depth = 2, .ms = 4.6 },
    .{ .streams = 2, .depth = 4, .ms = 5.2 },
    .{ .streams = 2, .depth = 7, .ms = 5.8 },
    .{ .streams = 4, .depth = 1, .ms = 5.4 },
    .{ .streams = 4, .depth = 2, .ms = 6.0 },
    .{ .streams = 4, .depth = 4, .ms = 6.6 },
    .{ .streams = 4, .depth = 7, .ms = 7.2 },
};

const table_sampled_holds = [_]hold_price.HoldCost{
    .{ .streams = 1, .depth = 1, .ms = 3.4 },
    .{ .streams = 1, .depth = 7, .ms = 5.2 },
    .{ .streams = 4, .depth = 1, .ms = 6.0 },
    .{ .streams = 4, .depth = 2, .ms = 6.8 },
    .{ .streams = 4, .depth = 4, .ms = 7.8 },
    .{ .streams = 4, .depth = 7, .ms = 8.8 },
};

test "G1.1 hold double-charge fix: block_ms invariant, s=4 grants survive, plain & residual clamp" {
    const a = t.allocator;
    var cfg = try Config.init(a, .{
        .exact_width = 8,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .allocate_shared_drafts = true,
        .fixed_draft_block = true,
        .drafts = 7,
        .draft_prior = &.{ 0.72, 0.65, 0.55, 0.45, 0.40, 0.35, 0.30 },
        .mtp_step_ms = 4.5 / 7.0,
        .draft_streams = true,
        .plain_guard = true,
        .hidden_rows = true,
        .batch_rows = 32,
        .max_streams = 8,
        .draft_probabilities = true,
        .granted_depth = true,
        .window_costs = &table_costs,
        .shared_costs = &table_costs,
        .hold_costs = &table_holds,
        .sampled_hold_costs = &table_sampled_holds,
        .shared_plain_wait_most = 16,
    }, 8, 7);
    defer cfg.deinit(a);

    var hc: HoldClock = .{
        .target = .{ .gpa = a, .head_accepts = 2 },
        .costs = &table_costs,
        .hold_costs = &table_holds,
        .sampled_hold_costs = &table_sampled_holds,
        .true_fixed = 1.5,
    };
    defer hc.target.deinit();
    var backend = hc.target.backend();
    var vt = backend.vtable.*;
    vt.draft = HoldClock.draft;
    vt.last_hold = HoldClock.lastHold;
    backend.vtable = &vt;

    var e = Engine.init(a, &cfg, backend, hc.clock());
    defer e.deinit();

    // 1. Seed a plain round at s=4 (0 hold executed -> plain residual = true_fixed = 1.5 ms).
    const plain_head = e.rule.heldMs(.{}, &.{ 0, 0, 0, 0 }, false, true);
    try t.expectEqual(@as(f64, 0.0), plain_head);
    try e.rule.observeShared(4, 4, 44.0 + 1.5, false, plain_head, true, false);

    // 2. Observe a drafted round at s=4 (rows=12, 4 streams held at depth=2 -> hold_B4_d2 = 6.0 ms).
    //    Check block_ms invariance: (fixed + head - plain) equals (old_fixed + old_head - plain)!
    const hold_b4_d2 = hold_price.holdMs(&table_holds, 4, 2); // 6.0 ms
    const raw_ms = 66.0 + 1.5 + hold_b4_d2; // forward(12) + true_fixed + hold_B4_d2
    const old_head = e.rule.pricedHeadMs(&.{ 2, 2, 2, 2 }); // legacy (4.5/7)*2 = 1.2857 ms
    const new_head = e.rule.heldMs(.{ .streams = 4, .depth = 2 }, &.{ 2, 2, 2, 2 }, false, true);
    try t.expectApproxEqAbs(hold_b4_d2, new_head, 1e-9);
    const old_block_ms = (raw_ms - 66.0 - old_head) + old_head - 1.5;
    try e.rule.observeShared(4, 12, raw_ms, false, new_head, false, false);
    const sp = e.rule.sharedPrice(4, false).?;
    try t.expectApproxEqAbs(@as(f64, 1.5), sp.plain, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 1.5), sp.fixed, 1e-9); // NO hold_B4 leak into fixed!
    try t.expectApproxEqAbs(hold_b4_d2, sp.head, 1e-9);
    try t.expectApproxEqAbs(old_block_ms, sp.fixed + sp.head - sp.plain, 1e-9); // block_ms EXACTLY invariant!
    try t.expectApproxEqAbs(@as(f64, 1.5), e.rule.fixedMs(4, false), 1e-9); // observeOverhead also free of leak!

    // 3. payHoldsFor at s=4 MUST grant drafts with plausible acceptance (not double-charged!).
    var states: [4]?depth.State = @splat(null);
    defer for (&states) |*st| if (st.*) |*s| s.deinit(a);
    var whos: [4]depth.Who = undefined;
    for (&whos, &states) |*w, *st| {
        w.* = .{ .state = st, .draft_room = 64, .finished = false, .forced = false, .granted = 2, .gain = 1.15 };
    }
    var out = [_]i64{ 3, 3, 3, 3 };
    try e.rule.payHoldsFor(&whos, false, &out, 4);
    var kept_streams: usize = 0;
    for (out) |d| kept_streams += @intFromBool(d > 0);
    try t.expect(kept_streams >= 2);

    // 4. Sampled bucket uses sampled_hold_costs when observing and pricing.
    const samp_head = e.rule.heldMs(.{ .streams = 4, .depth = 7 }, &.{ 7, 7, 7, 7 }, true, true);
    try t.expectApproxEqAbs(@as(f64, 8.8), samp_head, 1e-9);

    // 5. Residual clamp >= 0 when runtime overlap/skew makes ms - forward < hold_ms.
    try e.rule.observeShared(4, 12, 66.0 + hold_b4_d2 - 0.8, false, hold_b4_d2, false, false);
    try t.expect(e.rule.sharedPrice(4, false).?.fixed >= 0.0);

    // 6. End-to-end 4-stream shared rounds with HoldClock advance: fixed stays clean and drafts keep running.
    var streams: [4]Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(a);
    for (&streams, 0..) |*s, idx| {
        s.* = try Stream.init(a, .{ .id = "s", .prompt = &.{ 1, @intCast(idx + 2), 3 }, .max_new = 64 });
        made += 1;
        try e.addStream(s);
    }
    var drafted_rounds: usize = 0;
    for (0..8) |_| {
        try e.step();
        if (hc.last_held_streams > 0) drafted_rounds += 1;
    }
    try t.expect(drafted_rounds >= 4);
    try t.expect(e.rule.fixedMs(4, false) <= 2.0);
}

test "G1.1 filler-lane Drafted round reports zero actual holds and shared_plain_wait_most caps s>=2 only" {
    const a = t.allocator;
    // Filler-lane check through Drafted wrapper: a stream without absorbed rows (`!lane.rows`) becomes a filler,
    // so Drafted.draft must report lastHold = {0, 0} and NOT subtract hold_B!
    const MockDrafter = struct {
        holds_seen: usize = 0,
        fn self(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn taps(_: *anyopaque) []const u32 {
            return &.{0};
        }
        fn facts(_: *anyopaque) dr.Facts {
            return .{ .depth = 7, .step_ms = 0.64, .fixed_block = true, .batched = true, .hold_costs = &table_holds, .shared_plain_wait_most = 16 };
        }
        fn open(_: *anyopaque, _: *Stream) anyerror!void {}
        fn absorb(_: *anyopaque, _: []const dr.Absorb) anyerror!void {}
        fn hold(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
            self(ptr).holds_seen += items.len;
        }
        fn held(_: *anyopaque, _: []const *Stream, _: []const []u32) anyerror!void {}
        fn release(_: *anyopaque, _: *Stream) void {}
        fn drafter(m: *@This()) dr.Drafter {
            return .{ .ptr = m, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
        }
    };
    var target: fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var mock: MockDrafter = .{};
    var wrap = try drafted.Drafted.init(a, target.backend(), mock.drafter());
    defer wrap.deinit();
    const b = wrap.backend();

    // Stream whose whole prompt was restored from cache (s.cached == prompt_len after prefill):
    // Drafted.draft sees `r.stream.cached > last` so lane.rows stays false -> filler lane!
    var s = try Stream.init(a, .{ .id = "restored", .prompt = &.{ 1, 2, 3 }, .max_new = 16 });
    defer s.deinit(a);
    try b.prefill(&s);
    s.cached = @intCast(s.prompt_len);
    // Request depth=4 with rows=null (first token after whole-prompt restore): lane.rows stays false -> filler!
    try b.draft(&.{.{ .stream = &s, .follow = &.{}, .first = .{ .value = 5 }, .rows = null, .start = 0, .position = 4, .depth = 4 }});
    try t.expectEqual(@as(usize, 0), mock.holds_seen);
    const rep = b.lastHold().?;
    try t.expectEqual(@as(u32, 0), rep.streams);
    try t.expectEqual(@as(u32, 0), rep.depth);

    // shared_plain_wait_most = 16 caps shared backoff at 16 while lone stays 128.
    var cfg = try Config.init(a, wrap.facts(.{ .exact_width = 8, .window_costs = &table_costs, .shared_costs = &table_costs }), 8, 7);
    defer cfg.deinit(a);
    try t.expectEqual(@as(u64, 128), cfg.k.plain_wait_most);
    try t.expectEqual(@as(u64, 16), cfg.k.shared_plain_wait_most);
    var rule: depth.Rule = .{
        .gpa = a,
        .k = cfg.k,
        .prior = cfg.depth_prior,
        .most_drafts = 7,
        .family_costs = &cfg.family_costs,
        .shared_costs = &cfg.shared_costs,
        .mtp_step_ms = cfg.mtp_step_ms,
        .plain_guard = true,
        .node_probabilities = true,
        .granted_depth = true,
        .batch_rows = 32,
        .batched_heads = true,
    };
    defer rule.deinit();
    try t.expectEqual(@as(f64, 0.0), rule.heldMs(rep, &.{4}, false, true));

    var st_shared: ?depth.State = null;
    defer if (st_shared) |*st| st.deinit(a);
    var st_lone: ?depth.State = null;
    defer if (st_lone) |*st| st.deinit(a);
    const no_copy: depth.Probe = .{ .ptr = &rule, .copy = struct {
        fn f(_: *anyopaque, _: *const depth.Who) bool {
            return false;
        }
    }.f };
    const w_shared: depth.Who = .{ .state = &st_shared, .draft_room = 64, .finished = false, .forced = false, .granted = 0, .shared = true };
    const w_lone: depth.Who = .{ .state = &st_lone, .draft_room = 64, .finished = false, .forced = false, .granted = 0, .shared = false };
    for (0..64) |_| {
        _ = try rule.headDepth(&w_shared, null, no_copy);
        _ = try rule.headDepth(&w_lone, null, no_copy);
    }
    try t.expectEqual(@as(u64, 16), st_shared.?.wait.?);
    try t.expect(st_lone.?.wait.? > 16);
}
