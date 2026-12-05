//! The round loop on the fake target: drafted == one-token rounds, shared rounds == solo, greedy and sampled.
const std = @import("std");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Sampling = @import("sampling.zig").Sampling;
const grammar = @import("grammar.zig");

const gpa = std.testing.allocator;

const Case = struct {
    prompt: []const u32,
    max_new: u32 = 40,
    sampling: ?Sampling = null,
    drafts: bool = true,
    think_budget: u32 = 0,
    classes: ?Classes = null, // structured output under this test grammar
    eos: []const u32 = &.{96},
};

/// A test grammar: `length` tokens, the i-th of class i % 3 (any but 96 when `free`), then 96; it starts after `after`.
const Classes = struct {
    length: u32 = 12,
    after: ?u32 = null,
    free: bool = false,
    spell: bool = false, // the i-th token is want(i) alone, so the grammar drafts the rest of its text itself
    at: u32 = 0,
    done: bool = false,

    fn rules(c: *Classes) grammar.Rules {
        return .{ .ptr = c, .vtable = &.{ .accept = acceptFn, .rollback = rollbackFn, .terminated = terminatedFn, .fill = fillFn, .drafts = draftsFn, .free = freeFn } };
    }

    fn cast(ptr: *anyopaque) *Classes {
        return @ptrCast(@alignCast(ptr));
    }

    fn allows(c: *const Classes, t: u32) bool {
        if (c.done) return false;
        if (c.at == c.length) return t == 96;
        if (c.spell) return t == want(c.at);
        return t != 96 and (c.free or t % 3 == c.at % 3);
    }

    fn acceptFn(ptr: *anyopaque, t: u32) anyerror!bool {
        const c = cast(ptr);
        if (!c.allows(t)) return false;
        if (c.at == c.length) c.done = true else c.at += 1;
        return true;
    }

    fn rollbackFn(ptr: *anyopaque, n: usize) anyerror!void {
        const c = cast(ptr);
        for (0..n) |_| {
            if (c.done) c.done = false else c.at -= 1;
        }
    }

    fn terminatedFn(ptr: *anyopaque) bool {
        return cast(ptr).done;
    }

    fn fillFn(ptr: *anyopaque, words: []u32) anyerror!void {
        const c = cast(ptr);
        @memset(words, 0);
        for (0..fake.vocab) |t| if (c.allows(@intCast(t))) {
            words[t / 32] |= @as(u32, 1) << @intCast(t % 32);
        };
    }

    fn want(i: u32) u32 {
        return (5 + 7 * i) % 89;
    }

    fn draftsFn(ptr: *anyopaque, out: []u32) anyerror!usize {
        const c = cast(ptr);
        if (!c.spell or c.done) return 0;
        var n: usize = 0;
        while (n < out.len and c.at + n < c.length) : (n += 1) out[n] = want(c.at + @as(u32, @intCast(n)));
        return n;
    }

    fn freeFn(_: *anyopaque) void {}
};

fn model() !Config {
    var costs: [16]@import("config.zig").Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    return Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true }, 16, 15);
}

/// Every case's emitted tokens, the cases admitted together and stepped until done.
fn run(cases: []const Case) ![][]u32 {
    var cfg = try model();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    const classes = try gpa.alloc(Classes, cases.len);
    defer gpa.free(classes);
    const constraints = try gpa.alloc(grammar.Constraint, cases.len);
    defer gpa.free(constraints);
    for (cases, streams, proposers, classes, constraints) |c, *s, *p, *g, *k| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        if (c.classes) |given| {
            g.* = given;
            k.* = .init(g.rules(), (fake.vocab + 31) / 32, given.after);
        }
        s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = c.eos, .sampling = c.sampling, .drafts = c.drafts, .proposer = p.proposer(), .think_budget = c.think_budget, .think_close = &.{ 90, 91, 92 }, .think_end = 91 , .grammar = if (c.classes != null) k else null });
    }
    defer for (streams, proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return out;
}

fn free(runs: [][]u32) void {
    for (runs) |r| gpa.free(r);
    gpa.free(runs);
}

const GuardCase = struct {
    prompt: []const u32,
    max_new: u32 = 400,
    drafts: bool = true,
    think_budget: u32 = 0,
    loop_guard: bool = true,
    think_open: ?bool = null,
    cycle_after: usize = 70,
    pattern: []const u32 = &.{ 11, 12, 13 },
    answer_cycles: bool = false,
};

const GuardOut = struct {
    emitted: []u32,
    reason: sm.Reason,
    period: ?u32,
    finished: bool,
};

fn runGuard(cases: []const GuardCase, step_limit: usize) ![]GuardOut {
    var cfg = try model();
    defer cfg.deinit(gpa);
    const c = cases[0];
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = c.cycle_after, .probe_prompt = c.prompt.len, .pattern = c.pattern, .answer_cycles = c.answer_cycles };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    for (cases, streams, proposers) |item, *s, *p| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try sm.Stream.init(gpa, .{ .id = "guard", .prompt = item.prompt, .max_new = item.max_new, .eos = &.{96}, .drafts = item.drafts, .proposer = p.proposer(), .think_budget = item.think_budget, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .think_open = item.think_open, .loop_guard = item.loop_guard });
    }
    defer for (streams, proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    var steps: usize = 0;
    while (engine.activeCount() > 0 and steps < step_limit) : (steps += 1) try engine.step();
    const out = try gpa.alloc(GuardOut, cases.len);
    for (out, streams) |*result, *s| result.* = .{ .emitted = try gpa.dupe(u32, s.emitted()), .reason = s.reason, .period = s.loop_period, .finished = s.finished };
    return out;
}

fn freeGuard(runs: []GuardOut) void {
    for (runs) |run_result| gpa.free(run_result.emitted);
    gpa.free(runs);
}

const p1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
const p2 = [_]u32{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9 };

test "drafted rounds commit the one-token decode, greedy and sampled" {
    for ([_]?Sampling{ null, .{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 } }) |s| {
        const drafted = try run(&.{.{ .prompt = &p1, .sampling = s }});
        defer free(drafted);
        const plain = try run(&.{.{ .prompt = &p1, .sampling = s, .drafts = false }});
        defer free(plain);
        try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
        // and the fake target's own decode
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, &p1);
        for (drafted[0]) |t| {
            try std.testing.expectEqual(fake.next(history.items, s, history.items.len), t);
            try history.append(gpa, t);
        }
    }
}

test "shared rounds commit what each stream commits alone" {
    const sampled: Sampling = .{ .seed = 9, .temperature = 1.0, .top_k = 0, .top_p = 0.9 };
    const together = try run(&.{ .{ .prompt = &p1 }, .{ .prompt = &p2, .sampling = sampled, .max_new = 30 } });
    defer free(together);
    const one = try run(&.{.{ .prompt = &p1 }});
    defer free(one);
    const two = try run(&.{.{ .prompt = &p2, .sampling = sampled, .max_new = 30 }});
    defer free(two);
    try std.testing.expectEqualSlices(u32, one[0], together[0]);
    try std.testing.expectEqualSlices(u32, two[0], together[1]);
}

test "the thinking budget's forced close is the same drafted, plain and shared" {
    const drafted = try run(&.{.{ .prompt = &p2, .think_budget = 9 }});
    defer free(drafted);
    const plain = try run(&.{.{ .prompt = &p2, .think_budget = 9, .drafts = false }});
    defer free(plain);
    const shared = try run(&.{ .{ .prompt = &p2, .think_budget = 9 }, .{ .prompt = &p1, .drafts = false } });
    defer free(shared);
    try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
    try std.testing.expectEqualSlices(u32, plain[0], shared[0]);
    try std.testing.expectEqual(@as(u32, 90), drafted[0][8]);
}

test "the loop guard matches drafted and plain, reports its period, and answers after close" {
    const plain = try runGuard(&.{.{ .prompt = &p2, .drafts = false }}, 5000);
    defer freeGuard(plain);
    const drafted = try runGuard(&.{.{ .prompt = &p2 }}, 5000);
    defer freeGuard(drafted);
    try std.testing.expectEqualSlices(u32, plain[0].emitted, drafted[0].emitted);
    try std.testing.expectEqual(@as(?u32, 3), drafted[0].period);
    try std.testing.expect(plain[0].finished and plain[0].reason == .stop);
    try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92, 40, 41, 42, 96 }, plain[0].emitted[329..]);

    const off = try runGuard(&.{.{ .prompt = &p2, .loop_guard = false, .think_open = true }}, 5000);
    defer freeGuard(off);
    try std.testing.expect(off[0].finished and off[0].reason == .length and off[0].emitted.len == 400);
}

test "a cycle in the answer does not refire or reclose" {
    const plain = try runGuard(&.{.{ .prompt = &p2, .drafts = false, .max_new = 800, .answer_cycles = true }}, 5000);
    defer freeGuard(plain);
    const drafted = try runGuard(&.{.{ .prompt = &p2, .max_new = 800, .answer_cycles = true }}, 5000);
    defer freeGuard(drafted);
    try std.testing.expectEqualSlices(u32, plain[0].emitted, drafted[0].emitted);
    try std.testing.expectEqual(@as(?u32, 3), plain[0].period);
    try std.testing.expect(plain[0].finished and plain[0].reason == .length);
    var close_count: usize = 0;
    for (plain[0].emitted) |token| close_count += @intFromBool(token == 90);
    try std.testing.expectEqual(@as(usize, 1), close_count);
}

/// Every emitted token from the grammar's start on is one the test grammar allows, and it ends at its stop token.
fn expectInGrammar(emitted: []const u32, classes: Classes) !void {
    var g = classes;
    var active = g.after == null;
    for (emitted) |t| {
        if (!active) {
            active = t == g.after.?;
            continue;
        }
        try std.testing.expect(g.allows(t));
        _ = try Classes.acceptFn(&g, t);
    }
    try std.testing.expect(g.done);
}

test "structured output: drafted rounds commit the one-token decode, every token inside the grammar" {
    for ([_]?Sampling{ null, .{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 } }) |s| {
        const drafted = try run(&.{.{ .prompt = &p1, .sampling = s, .classes = .{} }});
        defer free(drafted);
        const plain = try run(&.{.{ .prompt = &p1, .sampling = s, .drafts = false, .classes = .{} }});
        defer free(plain);
        try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
        try expectInGrammar(drafted[0], .{});
    }
}

test "structured output: shared rounds with grammar and plain streams commit what each commits alone" {
    const sampled: Sampling = .{ .seed = 9, .temperature = 1.0, .top_k = 0, .top_p = 0.9 };
    const cases = [_]Case{ .{ .prompt = &p1, .classes = .{ .length = 20 } }, .{ .prompt = &p2, .sampling = sampled, .max_new = 30 }, .{ .prompt = &p2, .sampling = sampled, .classes = .{ .length = 7 } } };
    const together = try run(&cases);
    defer free(together);
    for (cases, together) |c, got| {
        const alone = try run(&.{c});
        defer free(alone);
        try std.testing.expectEqualSlices(u32, alone[0], got);
        if (c.classes) |g| try expectInGrammar(got, g);
    }
}

test "structured output: with thinking the grammar starts after the think end, through a forced close" {
    const c: Case = .{ .prompt = &p2, .think_budget = 9, .classes = .{ .after = 91 } };
    const drafted = try run(&.{c});
    defer free(drafted);
    var plain_case = c;
    plain_case.drafts = false;
    const plain = try run(&.{plain_case});
    defer free(plain);
    try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
    try std.testing.expectEqualSlices(u32, &.{ 90, 91 }, drafted[0][8..10]); // the close ends at the think end
    try expectInGrammar(drafted[0], .{ .after = 91 });
}

test "structured output: the grammar's stop token ends a reply that ignores eos" {
    const out = try run(&.{.{ .prompt = &p1, .eos = &.{}, .max_new = 200, .classes = .{ .length = 5 } }});
    defer free(out);
    try std.testing.expectEqual(@as(usize, 6), out[0].len);
    try expectInGrammar(out[0], .{ .length = 5 });
}

test "structured output: held head drafts come back as host tokens, so a grammar stream drafts every round" {
    for ([_]?Sampling{ null, .{ .seed = 3, .temperature = 0.9, .top_k = 0, .top_p = 0.9 } }) |sampling| {
        var cfg = try model();
        defer cfg.deinit(gpa);
        var target: fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        var p = try SuffixLookup.init(gpa, .{ .min_match = 1000 }); // no copies: every draft is the head's
        defer p.deinit();
        var g: Classes = .{ .length = 60, .free = true };
        var k: grammar.Constraint = .init(g.rules(), (fake.vocab + 31) / 32, null);
        var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &p1, .max_new = 80, .eos = &.{96}, .sampling = sampling, .proposer = p.proposer(), .think_close = &.{ 90, 91, 92 }, .think_end = 91, .grammar = &k });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        while (engine.activeCount() > 0) try engine.step();
        try expectInGrammar(s.emitted(), .{ .length = 60, .free = true });
        // the fake head misses one draft in five: a grammar that takes them all keeps well over a token a round
        try std.testing.expect(s.drafted >= 2 * s.rounds and 2 * s.emitted().len > 3 * s.rounds);
    }
}

test "structured output: where the grammar spells its own text, its drafts fill the window and drafted == plain" {
    for ([_]?Sampling{ null, .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 0.9 } }) |sampling| {
        const c: Case = .{ .prompt = &p1, .sampling = sampling, .max_new = 80, .classes = .{ .length = 50, .spell = true } };
        var plain_case = c;
        plain_case.drafts = false;
        const plain = try run(&.{plain_case});
        defer free(plain);
        var cfg = try model();
        defer cfg.deinit(gpa);
        var target: fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        var p = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        defer p.deinit();
        var g: Classes = c.classes.?;
        var k: grammar.Constraint = .init(g.rules(), (fake.vocab + 31) / 32, null);
        var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = &.{96}, .sampling = sampling, .proposer = p.proposer(), .think_close = &.{ 90, 91, 92 }, .think_end = 91, .grammar = &k });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        while (engine.activeCount() > 0) try engine.step();
        try std.testing.expectEqualSlices(u32, plain[0], s.emitted());
        try expectInGrammar(s.emitted(), c.classes.?);
        // the head's guesses are wrong here; the grammar's own drafts land every round, a window's worth at a time
        try std.testing.expect(s.emitted().len > 4 * s.rounds);
    }
}

/// Counting wrapper over SuffixLookup to assert single-probe stability and zero rejected tokens in history.
const CountingProposer = struct {
    inner: *SuffixLookup,
    calls: usize = 0,
    saw_rejected: bool = false,
    expected_prefix: []const u32 = &.{},

    fn proposer(c: *CountingProposer) @import("proposer.zig").Proposer {
        return .{ .ptr = c, .vtable = &.{ .propose = proposeFn, .last_match = lastMatchFn, .observe = observeFn } };
    }

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const c: *CountingProposer = @ptrCast(@alignCast(ptr));
        c.calls += 1;
        if (c.expected_prefix.len > 0) {
            if (context.len > c.expected_prefix.len or !std.mem.eql(u32, context, c.expected_prefix[0..context.len])) {
                c.saw_rejected = true;
            }
        }
        return c.inner.propose(context, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const c: *CountingProposer = @ptrCast(@alignCast(ptr));
        return c.inner.last_match;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const c: *CountingProposer = @ptrCast(@alignCast(ptr));
        c.inner.observe(proposed, accepted) catch {};
    }
};

/// Deterministic script backend for testing L3 copy ramp, mismatch reset, pass suppression, and width caps.
const ScriptTarget = struct {
    const be = @import("backend.zig");
    gpa: std.mem.Allocator,
    script: []const u32, // emitted tokens (indexed from 0 = first token after prompt)
    prompt_len: usize,
    window_rows: std.ArrayList(usize) = .empty,
    copy_flags: std.ArrayList(bool) = .empty,
    draft_depths: std.ArrayList(u32) = .empty,
    held_count: std.AutoHashMapUnmanaged(*sm.Stream, u32) = .empty,
    first_tok: u32 = 0,

    fn deinit(t: *ScriptTarget) void {
        t.window_rows.deinit(t.gpa);
        t.copy_flags.deinit(t.gpa);
        t.draft_depths.deinit(t.gpa);
        t.held_count.deinit(t.gpa);
    }

    fn backend(t: *ScriptTarget) be.Backend {
        return .{ .ptr = t, .vtable = &.{
            .prefill = prefillFn,
            .first = firstFn,
            .first_masked = firstMaskedFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .held = heldFn,
            .release = releaseFn,
        } };
    }

    fn of(ptr: *anyopaque) *ScriptTarget {
        return @ptrCast(@alignCast(ptr));
    }

    fn at(t: *const ScriptTarget, pos: u64) u32 {
        if (pos < t.prompt_len) return 0;
        const idx: usize = @intCast(pos - t.prompt_len);
        return if (idx < t.script.len) t.script[idx] else 96;
    }

    fn prefillFn(_: *anyopaque, _: *sm.Stream) anyerror!void {}

    fn firstFn(ptr: *anyopaque, _: *sm.Stream, position: u64) anyerror!u64 {
        const t = of(ptr);
        t.first_tok = t.at(position);
        return 1;
    }

    fn firstMaskedFn(ptr: *anyopaque, s: *sm.Stream, position: u64, _: []const u32) anyerror!u64 {
        return firstFn(ptr, s, position);
    }

    fn queueFn(_: *anyopaque, _: *sm.Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, _: u64) anyerror!u32 {
        return of(ptr).first_tok;
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const t = of(ptr);
        for (windows, out) |w, *o| {
            try t.window_rows.append(t.gpa, w.rows());
            try t.copy_flags.append(t.gpa, w.copy);
            for (0..w.held) |j| o.drafts[j] = 88; // intentionally wrong head draft so only copies accept
            for (w.tokens, 0..) |tok, j| o.drafts[w.held + j] = tok;
            for (w.positions, 0..) |pos, r| o.sampled[r] = t.at(pos);
        }
    }

    fn keepFn(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const t = of(ptr);
        for (requests) |r| {
            try t.draft_depths.append(t.gpa, r.depth);
            try t.held_count.put(t.gpa, r.stream, r.depth);
        }
    }

    fn heldFn(ptr: *anyopaque, s: *sm.Stream, out: []u32) anyerror!void {
        _ = ptr;
        _ = s;
        @memset(out, 88);
    }

    fn releaseFn(ptr: *anyopaque, s: *sm.Stream) void {
        _ = of(ptr).held_count.remove(s);
    }
};

fn dsv41CopyCfg(copy_width: u32, suppress: bool) !Config {
    var costs: [6]@import("config.zig").Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 10.0 + 0.5 * @as(f64, @floatFromInt(w)) };
    return Config.init(gpa, .{
        .exact_width = 6,
        .copy_width = copy_width,
        .suppress_copy_pass = suppress,
        .gpu_tokens = false,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 5,
        .window_costs = &costs,
        .mtp_step_ms = 0.5,
        .hidden_rows = true,
        .batch_rows = 48,
        .max_streams = 8,
        .draft_streams = true,
    }, 48, 47);
}

test "L3 solo copy width ramps 6 -> 12 -> 16, resets to 6 on mismatch, suppresses head pass, and never leaks rejected tokens" {
    var cfg = try dsv41CopyCfg(16, true);
    defer cfg.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 6), cfg.family_width);
    try std.testing.expectEqual(@as(u32, 16), cfg.copy_rows);
    try std.testing.expectEqual(@as(u32, 5), cfg.first_copy);
    try std.testing.expectEqual(@as(u32, 15), cfg.max_copy);
    try std.testing.expectEqual(@as(u32, 5), cfg.most_drafts);

    // Prompt has 80 distinct tokens [10..89], then repeats the 8-token anchor [10..17].
    // Target emits tokens [18..72] verbatim (55 matches -> 6, 12, 16, 16), then diverges at token 73 (91 instead of 73),
    // then matches anchor [20..27] followed by [28..40] so the next copy window after mismatch starts back at 6 rows!
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    for (10..90) |v| try prompt.append(gpa, @intCast(v));
    for (10..18) |v| try prompt.append(gpa, @intCast(v)); // 8-token anchor matching start of prompt

    var script: std.ArrayList(u32) = .empty;
    defer script.deinit(gpa);
    // First token drawn at prefill: 18 (matches prompt[8])
    for (18..73) |v| try script.append(gpa, @intCast(v)); // 55 verbatim tokens
    // Mismatch right in the middle of a 16-row copy window, followed by anchor [20..27] and continuation [28..45]
    try script.append(gpa, 95); // breaks match
    for (20..46) |v| try script.append(gpa, @intCast(v));

    var full_expected: std.ArrayList(u32) = .empty;
    defer full_expected.deinit(gpa);
    try full_expected.appendSlice(gpa, prompt.items);
    try full_expected.appendSlice(gpa, script.items);

    var target: ScriptTarget = .{ .gpa = gpa, .script = script.items, .prompt_len = prompt.items.len };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();

    var lookup = try SuffixLookup.init(gpa, .{ .min_match = 6 });
    defer lookup.deinit();
    var cp: CountingProposer = .{ .inner = &lookup, .expected_prefix = full_expected.items };

    var s = try sm.Stream.init(gpa, .{
        .id = "copy-ramp",
        .prompt = prompt.items,
        .max_new = @intCast(script.items.len),
        .eos = &.{96},
        .proposer = cp.proposer(),
    });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();

    // Exact token parity and zero rejected tokens ever seen by SuffixLookup
    try std.testing.expectEqualSlices(u32, script.items, s.emitted());
    try std.testing.expect(!cp.saw_rejected);

    // Observe the copy windows in order: must ramp 6 -> 12 -> 16 -> 16, then after mismatch reset back to 6!
    var copy_widths: std.ArrayList(usize) = .empty;
    defer copy_widths.deinit(gpa);
    for (target.window_rows.items, target.copy_flags.items) |w, is_copy| {
        if (is_copy) try copy_widths.append(gpa, w);
    }
    try std.testing.expect(copy_widths.items.len >= 5);
    try std.testing.expectEqual(@as(usize, 6), copy_widths.items[0]);
    try std.testing.expectEqual(@as(usize, 12), copy_widths.items[1]);
    try std.testing.expectEqual(@as(usize, 16), copy_widths.items[2]);
    try std.testing.expectEqual(@as(usize, 16), copy_widths.items[3]);
    // After mismatch, the next copy window resets to 6 rows!
    var saw_reset = false;
    for (copy_widths.items[4..]) |w| {
        if (w == 6) {
            saw_reset = true;
            break;
        }
    }
    try std.testing.expect(saw_reset);

    // Pass suppression: during solo copy hits, draft depth == 0 (suppressed)
    var suppressed_count: usize = 0;
    for (target.draft_depths.items) |d| {
        if (d == 0) suppressed_count += 1;
    }
    try std.testing.expect(suppressed_count >= 4);

    // Single-probe invariant: total propose() calls <= rounds + 1 (1 at first plan + at most 1 per round)
    try std.testing.expect(cp.calls <= s.rounds + 1);
}

test "L3 silence-counter stability: single propose() per round under silence in both solo and shared rounds" {
    var cfg = try dsv41CopyCfg(16, true);
    defer cfg.deinit(gpa);

    // Prompt has [10..29] then anchor [10..17]; script[0]=18 completes match [10..18] so Round 1 proposes [19..23],
    // while script[1..]=50.. disagrees -> observe(5, 0) sets silent_for = 10 on Round 1.
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    for (10..30) |v| try prompt.append(gpa, @intCast(v));
    for (10..18) |v| try prompt.append(gpa, @intCast(v));

    var script: [30]u32 = undefined;
    script[0] = 18;
    for (script[1..], 0..) |*t, i| t.* = @intCast(50 + (i % 30));

    // Solo case: 6 rounds -> Round 1 triggers silent_for = 10, then 5 subsequent rounds + end-of-round-6 probe = 6 ticks.
    {
        var target: ScriptTarget = .{ .gpa = gpa, .script = &script, .prompt_len = prompt.items.len };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();

        var lookup = try SuffixLookup.init(gpa, .{ .min_match = 6, .window = 1, .silence_rounds = 10 });
        defer lookup.deinit();
        var cp: CountingProposer = .{ .inner = &lookup };

        var s = try sm.Stream.init(gpa, .{
            .id = "silence-solo",
            .prompt = prompt.items,
            .max_new = 12,
            .eos = &.{96},
            .proposer = cp.proposer(),
        });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        for (0..6) |_| if (engine.activeCount() > 0) try engine.step();
        // Round 1 proposes once (triggers silent_for=10), then probes once per round end -> 6 silence ticks, silent_for == 4.
        // Without caching, headDepth + plan would tick silence 2x per round (hitting 0!).
        try std.testing.expectEqual(@as(i64, 6), lookup.silenced_rounds);
        try std.testing.expectEqual(@as(i64, 4), lookup.silent_for);
        try std.testing.expectEqual(@as(usize, 7), cp.calls);
    }

    // Shared case (2 streams): depth.zig:310,312 calls headDepth twice + plan once -> must STILL only tick silence ONCE per round!
    {
        var shared_cfg = try dsv41CopyCfg(16, true);
        defer shared_cfg.deinit(gpa);
        shared_cfg.node_probabilities = true;

        var target: ScriptTarget = .{ .gpa = gpa, .script = &script, .prompt_len = prompt.items.len };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &shared_cfg, target.backend(), clock.clock());
        defer engine.deinit();

        var l1 = try SuffixLookup.init(gpa, .{ .min_match = 6, .window = 1, .silence_rounds = 10 });
        defer l1.deinit();
        var cp1: CountingProposer = .{ .inner = &l1 };
        var l2 = try SuffixLookup.init(gpa, .{ .min_match = 6, .window = 1, .silence_rounds = 10 });
        defer l2.deinit();
        var cp2: CountingProposer = .{ .inner = &l2 };

        var s1 = try sm.Stream.init(gpa, .{ .id = "s1", .prompt = prompt.items, .max_new = 12, .eos = &.{96}, .proposer = cp1.proposer() });
        defer s1.deinit(gpa);
        var s2 = try sm.Stream.init(gpa, .{ .id = "s2", .prompt = prompt.items, .max_new = 12, .eos = &.{96}, .proposer = cp2.proposer() });
        defer s2.deinit(gpa);
        try engine.addStream(&s1);
        try engine.addStream(&s2);
        for (0..4) |_| if (engine.activeCount() > 0) try engine.step();
        // Without caching, 3 calls/round (2 in budgets + 1 in plan) would burn 10+ silence ticks in 4 rounds!
        try std.testing.expectEqual(@as(i64, 4), l1.silenced_rounds);
        try std.testing.expectEqual(@as(i64, 6), l1.silent_for);
        try std.testing.expectEqual(@as(usize, 5), cp1.calls);
    }
}

test "L3 admission change invalidates solo 16-row copy cache and clamps shared round <= 6 rows" {
    var cfg = try dsv41CopyCfg(16, true);
    defer cfg.deinit(gpa);

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    for (10..80) |v| try prompt.append(gpa, @intCast(v));
    for (10..18) |v| try prompt.append(gpa, @intCast(v));

    var script: std.ArrayList(u32) = .empty;
    defer script.deinit(gpa);
    for (18..75) |v| try script.append(gpa, @intCast(v));

    var target: ScriptTarget = .{ .gpa = gpa, .script = script.items, .prompt_len = prompt.items.len };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();

    var p1_l = try SuffixLookup.init(gpa, .{ .min_match = 6 });
    defer p1_l.deinit();
    var s1 = try sm.Stream.init(gpa, .{ .id = "s1", .prompt = prompt.items, .max_new = 50, .eos = &.{96}, .proposer = p1_l.proposer() });
    defer s1.deinit(gpa);
    try engine.addStream(&s1);
    // Step 1 (6 rows) and Step 2 (12 rows) solo -> end of Step 2 caches a 16-row (15 draft) solo copy proposal!
    try engine.step();
    try engine.step();
    try std.testing.expect(s1.copy_cache.valid);
    try std.testing.expectEqual(@as(usize, 15), s1.copy_cache.tokens.items.len);

    // Now admit a second stream before Step 3! Admission epoch increments, alone becomes false.
    var p2_l = try SuffixLookup.init(gpa, .{ .min_match = 6 });
    defer p2_l.deinit();
    var s2 = try sm.Stream.init(gpa, .{ .id = "s2", .prompt = prompt.items, .max_new = 10, .eos = &.{96}, .proposer = p2_l.proposer() });
    defer s2.deinit(gpa);
    try engine.addStream(&s2);

    const before_windows = target.window_rows.items.len;
    try engine.step(); // Shared round: BOTH streams must be strictly <= 6 rows!
    for (target.window_rows.items[before_windows..]) |rows| {
        try std.testing.expect(rows <= 6);
    }
}

test "L3 grammar and forced windows stay strictly <= 6 rows when copy_width = 16" {
    var cfg = try dsv41CopyCfg(16, true);
    defer cfg.deinit(gpa);

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    for (10..70) |v| try prompt.append(gpa, @intCast(v));
    for (10..18) |v| try prompt.append(gpa, @intCast(v));

    var script: std.ArrayList(u32) = .empty;
    defer script.deinit(gpa);
    for (18..55) |v| try script.append(gpa, @intCast(v));

    // Grammar-constrained solo stream with verbatim copy match: must never exceed 6 rows!
    {
        var target: ScriptTarget = .{ .gpa = gpa, .script = script.items, .prompt_len = prompt.items.len };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();

        var lookup = try SuffixLookup.init(gpa, .{ .min_match = 6 });
        defer lookup.deinit();
        var g: Classes = .{ .length = 35, .free = true };
        var k: grammar.Constraint = .init(g.rules(), (fake.vocab + 31) / 32, null);
        var s = try sm.Stream.init(gpa, .{
            .id = "gram",
            .prompt = prompt.items,
            .max_new = 35,
            .eos = &.{96},
            .proposer = lookup.proposer(),
            .grammar = &k,
        });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        while (engine.activeCount() > 0) try engine.step();
        for (target.window_rows.items) |rows| try std.testing.expect(rows <= 6);
    }

    // Forced close tokens (10 forced tokens): must stay <= base_width = 6 rows!
    {
        var target: ScriptTarget = .{ .gpa = gpa, .script = script.items, .prompt_len = prompt.items.len };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();

        const close = [_]u32{ 90, 91, 92, 93, 94, 90, 91, 92, 93, 94 };
        var s = try sm.Stream.init(gpa, .{
            .id = "forced",
            .prompt = prompt.items,
            .max_new = 25,
            .eos = &.{96},
            .think_budget = 2,
            .think_close = &close,
            .think_end = 99,
        });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        while (engine.activeCount() > 0) try engine.step();
        for (target.window_rows.items) |rows| try std.testing.expect(rows <= 6);
    }
}
