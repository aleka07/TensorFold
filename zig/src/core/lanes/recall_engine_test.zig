//! Recall in the round loop on the fake target: copies and grafts from a populated record change no token.
const std = @import("std");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const recall = @import("recall.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Proposer = @import("proposer.zig").Proposer;
const win = @import("windows.zig");
const Sampling = @import("sampling.zig").Sampling;

const gpa = std.testing.allocator;

const Case = struct { prompt: []const u32, max_new: u32 = 120, sampling: ?Sampling = null, drafts: bool = true };

const Opts = struct { lone_copies: bool = true, fill_lanes: u32 = 0, own_copies: bool = true, copies: bool = true };

const Out = struct {
    emitted: [][]u32,
    rounds: u64 = 0,
    proposals: u64 = 0, // Recall's copies offered, and their ids landed
    accepted: u64 = 0,
    recall_kept: u64 = 0, // graft rows kept, all sources

    fn deinit(o: Out) void {
        for (o.emitted) |e| gpa.free(e);
        gpa.free(o.emitted);
    }
};

fn model(o: Opts) !Config {
    var costs: [16]@import("config.zig").Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    var cfg = try Config.init(gpa, .{
        .exact_width = 16,
        .gpu_tokens = true,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 4,
        .window_costs = &costs,
        .mtp_step_ms = 0.5,
        .hidden_rows = true,
        .batch_rows = 32,
        .max_streams = 8,
        .draft_streams = true,
        .lone_copies = o.lone_copies,
    }, 16, 15);
    cfg.fill_lanes = o.fill_lanes;
    if (!o.copies) cfg.max_copy = 0; // no copy windows: the head's chain every round, grafts beside it
    return cfg;
}

/// Every case admitted together and stepped until done, each stream reading `shared` when given.
fn run(cases: []const Case, shared: ?*recall.Shared, o: Opts) !Out {
    var cfg = try model(o);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .ranked = o.fill_lanes > 0 };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    const readers = try gpa.alloc(recall.Reader, cases.len);
    defer gpa.free(readers);
    for (cases, streams, proposers, readers) |c, *s, *p, *r| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        r.* = .{ .gpa = gpa, .shared = shared orelse undefined };
        s.* = try sm.Stream.init(gpa, .{
            .id = "s",
            .prompt = c.prompt,
            .max_new = c.max_new,
            .eos = &.{96},
            .sampling = c.sampling,
            .drafts = c.drafts,
            .proposer = if (o.own_copies) p.proposer() else null,
            .recall = if (shared != null) r else null,
        });
    }
    defer for (streams, proposers, readers) |*s, *p, *r| {
        s.deinit(gpa);
        p.deinit();
        r.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    var out: Out = .{ .emitted = try gpa.alloc([]u32, cases.len) };
    for (out.emitted, streams, readers) |*e, *s, r| {
        e.* = try gpa.dupe(u32, s.emitted());
        out.rounds += s.rounds;
        out.proposals += r.proposals;
        out.accepted += r.accepted;
        out.recall_kept += s.branch_accepted;
    }
    return out;
}

fn prompt(comptime n: usize, seed: u32) [n]u32 {
    var out: [n]u32 = undefined;
    var x: u32 = seed;
    for (&out) |*t| {
        x = x *% 1103515245 +% 12345;
        t.* = (x >> 16) % 90; // under the eos id 96
    }
    return out;
}

/// The record as the server writes it: the prompt, then its last 32 ids with the reply.
fn remember(shared: *recall.Shared, p: []const u32, reply: []const u32) !void {
    try shared.record.add(p);
    var seg: std.ArrayList(u32) = .empty;
    defer seg.deinit(gpa);
    try seg.appendSlice(gpa, p[p.len -| 32..]);
    try seg.appendSlice(gpa, reply);
    try shared.record.add(seg.items);
}

fn newShared() !recall.Shared {
    return .{ .io = std.testing.io, .record = try recall.Record.init(gpa, 16) };
}

test "a repeated request copies its earlier reply from the record: the same tokens, fewer rounds, greedy and sampled" {
    const p = prompt(40, 7);
    for ([_]?Sampling{ null, .{ .seed = 99, .temperature = 0.8 } }) |sampling| {
        const plain = try run(&.{.{ .prompt = &p, .sampling = sampling, .drafts = false }}, null, .{});
        defer plain.deinit();
        const before = try run(&.{.{ .prompt = &p, .sampling = sampling }}, null, .{});
        defer before.deinit();
        try std.testing.expectEqualSlices(u32, plain.emitted[0], before.emitted[0]);
        var shared = try newShared();
        defer shared.record.deinit();
        try remember(&shared, &p, plain.emitted[0]);
        const with = try run(&.{.{ .prompt = &p, .sampling = sampling }}, &shared, .{});
        defer with.deinit();
        try std.testing.expectEqualSlices(u32, plain.emitted[0], with.emitted[0]);
        try std.testing.expect(with.accepted > 0 and with.rounds < before.rounds);
    }
}

test "a lone stream whose family keeps context copies off still takes Recall's when they pay, exactly" {
    const p = prompt(48, 3);
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, .{ .lone_copies = false });
    defer plain.deinit();
    const before = try run(&.{.{ .prompt = &p }}, null, .{ .lone_copies = false });
    defer before.deinit();
    var shared = try newShared();
    defer shared.record.deinit();
    try remember(&shared, &p, plain.emitted[0]);
    const with = try run(&.{.{ .prompt = &p }}, &shared, .{ .lone_copies = false });
    defer with.deinit();
    try std.testing.expectEqualSlices(u32, plain.emitted[0], with.emitted[0]);
    try std.testing.expect(with.accepted > 0 and with.rounds < before.rounds);
}

test "concurrent streams reading one record each equal their one-token reply" {
    const ps = [_][40]u32{ prompt(40, 11), prompt(40, 12), prompt(40, 13) };
    var shared = try newShared();
    defer shared.record.deinit();
    var plains: [3][]u32 = undefined;
    var outs: [3]Out = undefined;
    for (&ps, &plains, &outs) |*p, *x, *o| {
        o.* = try run(&.{.{ .prompt = p, .drafts = false }}, null, .{});
        x.* = o.emitted[0];
        try remember(&shared, p, x.*);
    }
    defer for (outs) |o| o.deinit();
    const together = try run(&.{ .{ .prompt = &ps[0] }, .{ .prompt = &ps[1] }, .{ .prompt = &ps[2] } }, &shared, .{});
    defer together.deinit();
    for (plains, together.emitted) |want, got| try std.testing.expectEqualSlices(u32, want, got);
    try std.testing.expect(together.accepted > 0);
}

test "a hostile record of near-miss continuations changes no token, and its bands back off" {
    const p = prompt(40, 21);
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, .{});
    defer plain.deinit();
    const reply = plain.emitted[0];
    var shared = try newShared();
    defer shared.record.deinit();
    var seg: std.ArrayList(u32) = .empty;
    defer seg.deinit(gpa);
    var j: usize = reply.len - 12;
    while (j > 0) { // the true text to j, a wrong id, then the truth: the newest match always misses at once
        j -= 1;
        seg.clearRetainingCapacity();
        try seg.appendSlice(gpa, &p);
        try seg.appendSlice(gpa, reply[0..j]);
        try seg.append(gpa, (reply[j] + 1) % 90);
        try seg.appendSlice(gpa, reply[j + 1 .. j + 12]);
        try shared.record.add(seg.items);
    }
    const alone: Opts = .{ .own_copies = false }; // Recall's copies only, so every one of them meets the hostile record
    const before = try run(&.{.{ .prompt = &p }}, null, alone);
    defer before.deinit();
    const with = try run(&.{.{ .prompt = &p }}, &shared, alone);
    defer with.deinit();
    try std.testing.expectEqualSlices(u32, reply, with.emitted[0]);
    try std.testing.expectEqual(@as(u64, 0), with.accepted);
    try std.testing.expect(with.proposals <= 6 and with.rounds <= before.rounds + 2); // a few misses, then priced out
    try std.testing.expect(shared.rates.rate(recall.bands.len - 1) < 0.7); // its matches are all 64 ids long
    const again = try run(&.{.{ .prompt = &p }}, &shared, alone); // a later request meets the backed-off band
    defer again.deinit();
    try std.testing.expectEqualSlices(u32, reply, again.emitted[0]);
    try std.testing.expect(again.proposals < with.proposals and again.rounds <= before.rounds + 1);
}

test "Recall's continuations graft beside the head's chain and keep the reply's tokens" {
    const p = prompt(40, 31);
    const o: Opts = .{ .fill_lanes = 12, .copies = false };
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, o);
    defer plain.deinit();
    const before = try run(&.{.{ .prompt = &p }}, null, o);
    defer before.deinit();
    try std.testing.expectEqualSlices(u32, plain.emitted[0], before.emitted[0]);
    var shared = try newShared();
    defer shared.record.deinit();
    try remember(&shared, &p, plain.emitted[0]);
    const with = try run(&.{.{ .prompt = &p }}, &shared, o);
    defer with.deinit();
    try std.testing.expectEqualSlices(u32, plain.emitted[0], with.emitted[0]);
    try std.testing.expect(with.recall_kept > before.recall_kept and with.rounds < before.rounds);
}

/// A proposer that gives `out` whatever the context, its match always 0; `priced`: Proposer.VTable.priced.
const Stub = struct {
    out: []const u32,
    priced: bool,

    fn propose(ptr: *anyopaque, _: []const u32, max_draft: i64) anyerror![]const u32 {
        const x: *Stub = @ptrCast(@alignCast(ptr));
        return x.out[0..@min(x.out.len, @as(usize, @intCast(@max(0, max_draft))))];
    }
    fn lastMatch(_: *anyopaque) i64 {
        return 0;
    }
    fn proposer(x: *Stub) Proposer {
        const plain: Proposer.VTable = .{ .propose = propose, .last_match = lastMatch };
        const priced: Proposer.VTable = .{ .propose = propose, .last_match = lastMatch, .priced = true };
        return .{ .ptr = x, .vtable = if (x.priced) &priced else &plain };
    }
};

/// A shared round's copy for a stream of `p` drafting with `stub`, a record continuing `p` (tokens gpa-owned).
fn copyWith(stub: *Stub, shared: *recall.Shared, p: []const u32) !win.Copy {
    var cfg = try model(.{});
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var r: recall.Reader = .{ .gpa = gpa, .shared = shared };
    defer r.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = p, .max_new = 16, .eos = &.{96}, .proposer = stub.proposer(), .recall = &r });
    defer s.deinit(gpa);
    engine.alone = false;
    const c = try win.copyProposal(&engine, &s);
    return .{ .tokens = try gpa.dupe(u32, c.tokens), .recalled = c.recalled };
}

test "a priced proposer's copy is taken as it gives it, and its none stands: no gate, no Recall in its place" {
    const p = prompt(40, 5);
    const plain = try run(&.{.{ .prompt = &p, .drafts = false }}, null, .{});
    defer plain.deinit();
    var shared = try newShared();
    defer shared.record.deinit();
    try remember(&shared, &p, plain.emitted[0]);
    var unpriced: Stub = .{ .out = &.{}, .priced = false };
    const fallback = try copyWith(&unpriced, &shared, &p);
    defer gpa.free(fallback.tokens);
    try std.testing.expect(fallback.recalled and fallback.tokens.len >= 2); // an unpriced none: Recall's copy instead
    var none: Stub = .{ .out = &.{}, .priced = true };
    const kept_none = try copyWith(&none, &shared, &p);
    defer gpa.free(kept_none.tokens);
    try std.testing.expect(!kept_none.recalled and kept_none.tokens.len == 0);
    var one: Stub = .{ .out = &.{plain.emitted[0][0]}, .priced = true }; // one token, no match: under every gate
    const kept_one = try copyWith(&one, &shared, &p);
    defer gpa.free(kept_one.tokens);
    try std.testing.expect(!kept_one.recalled);
    try std.testing.expectEqualSlices(u32, one.out, kept_one.tokens);
}

test "wide copy-burst escalates 32->64->128->256 via cross-request Recall, resets on mismatch, and never fires under confident_match=24" {
    const p = prompt(40, 77);
    const pat = prompt(600, 1234); // non-periodic 600-token realistic code/prose sequence
    const total_new: u32 = 540;
    for ([_]?Sampling{ null, .{ .seed = 42, .temperature = 0.7, .top_k = 20 } }) |sampling| {
        const cycle: ?usize = if (sampling == null) 0 else null;
        // Inkling-2 Lever #4 wide copy-burst model config: first_copy_rows=32, exact_width=256, copy_match=24, DSpark drafts=7
        var burst_cfg = try Config.init(gpa, .{
            .exact_width = 256,
            .first_copy_rows = 32,
            .copy_drafts = true,
            .copy_guard = false,
            .copy_match = 24,
            .copy_first = true,
            .gpu_tokens = false,
            .mtp = true,
            .speculate = true,
            .speculate_early = false,
            .drafts = 7,
            .mtp_step_ms = 0.5,
            .hidden_rows = true,
            .batch_rows = 256,
            .max_streams = 16,
            .draft_streams = true,
        }, 256, 255);
        defer burst_cfg.deinit(gpa);

        // 1. Plain reference (drafts = false; eos=999 > fake.vocab so full 540-token escalation ladder runs)
        var target_plain: fake.Fake = .{ .gpa = gpa, .cycle_after = cycle, .probe_prompt = p.len, .pattern = &pat };
        defer target_plain.deinit();
        var clock0: fake.FixedClock = .{};
        var eng0 = Engine.init(gpa, &burst_cfg, target_plain.backend(), clock0.clock());
        defer eng0.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "plain", .prompt = &p, .max_new = total_new, .eos = &.{999}, .sampling = sampling, .drafts = false });
        defer s0.deinit(gpa);
        try eng0.addStream(&s0);
        while (eng0.activeCount() > 0) try eng0.step();

        // 2. Novel prose with empty Recall and no >=24 suffix match: every verify window stays <= 8 rows (zero regression)
        var shared = try newShared();
        defer shared.record.deinit();
        {
            var target_novel: fake.Fake = .{ .gpa = gpa, .cycle_after = cycle, .probe_prompt = p.len, .pattern = &pat };
            defer target_novel.deinit();
            var clock_n: fake.FixedClock = .{};
            var eng_n = Engine.init(gpa, &burst_cfg, target_novel.backend(), clock_n.clock());
            defer eng_n.deinit();
            var prop_n = try SuffixLookup.init(gpa, .{ .min_match = 4 });
            defer prop_n.deinit();
            var r_n: recall.Reader = .{ .gpa = gpa, .shared = &shared };
            defer r_n.deinit();
            // Seed a short 18-token match (< confident_match 24): must NOT trigger a Recall copy burst
            var short_seg: [28]u32 = undefined;
            @memcpy(short_seg[0..18], p[p.len - 18 ..]);
            @memcpy(short_seg[18..28], s0.emitted()[0..10]);
            try shared.record.add(&short_seg);
            var s_n = try sm.Stream.init(gpa, .{
                .id = "novel",
                .prompt = &p,
                .max_new = 40,
                .eos = &.{999},
                .sampling = sampling,
                .drafts = true,
                .proposer = prop_n.proposer(),
                .recall = &r_n,
            });
            defer s_n.deinit(gpa);
            var widths_n: std.ArrayList(usize) = .empty;
            defer widths_n.deinit(gpa);
            try eng_n.addStream(&s_n);
            while (eng_n.activeCount() > 0) {
                try eng_n.step();
                try widths_n.append(gpa, target_novel.last_rows);
            }
            try std.testing.expectEqualSlices(u32, s0.emitted()[0..40], s_n.emitted());
            try std.testing.expectEqual(@as(u64, 0), r_n.proposals);
            for (widths_n.items) |w_rows| try std.testing.expect(w_rows <= 8);
        }

        // 3. Cross-request Recall with >= 24-token match: escalates 32 -> 64 -> 128 -> 256 rows and matches plain bit-for-bit!
        try remember(&shared, &p, s0.emitted());
        {
            var target_burst: fake.Fake = .{ .gpa = gpa, .cycle_after = cycle, .probe_prompt = p.len, .pattern = &pat };
            defer target_burst.deinit();
            var clock_b: fake.FixedClock = .{};
            var eng_b = Engine.init(gpa, &burst_cfg, target_burst.backend(), clock_b.clock());
            defer eng_b.deinit();
            var prop_b = try SuffixLookup.init(gpa, .{ .min_match = 4 });
            defer prop_b.deinit();
            var r_b: recall.Reader = .{ .gpa = gpa, .shared = &shared };
            defer r_b.deinit();
            var s_b = try sm.Stream.init(gpa, .{
                .id = "burst",
                .prompt = &p,
                .max_new = total_new,
                .eos = &.{999},
                .sampling = sampling,
                .drafts = true,
                .proposer = prop_b.proposer(),
                .recall = &r_b,
            });
            defer s_b.deinit(gpa);
            var widths_b: std.ArrayList(usize) = .empty;
            defer widths_b.deinit(gpa);
            try eng_b.addStream(&s_b);
            while (eng_b.activeCount() > 0) {
                try eng_b.step();
                try widths_b.append(gpa, target_burst.last_rows);
            }
            try std.testing.expectEqualSlices(u32, s0.emitted(), s_b.emitted());
            // Verify exact adaptive ladder 32 -> 64 -> 128 -> 256 appeared in verify windows
            try std.testing.expect(widths_b.items.len >= 4);
            try std.testing.expectEqual(@as(usize, 32), widths_b.items[0]);
            try std.testing.expectEqual(@as(usize, 64), widths_b.items[1]);
            try std.testing.expectEqual(@as(usize, 128), widths_b.items[2]);
            try std.testing.expectEqual(@as(usize, 256), widths_b.items[3]);
            try std.testing.expect(s_b.rounds <= 6);
            try std.testing.expect(r_b.accepted >= 500);
        }

        // 4. Mid-burst mismatch resets burst width back to 32 (and leaving copy mode resets copy_width = null)
        var corrupted = try gpa.dupe(u32, s0.emitted());
        defer gpa.free(corrupted);
        corrupted[40] = (corrupted[40] + 1) % 90; // force mismatch inside the 64-row second burst (32 accepted + mismatch at +8)
        var shared_miss = try newShared();
        defer shared_miss.record.deinit();
        try remember(&shared_miss, &p, corrupted);
        {
            var target_m: fake.Fake = .{ .gpa = gpa, .cycle_after = cycle, .probe_prompt = p.len, .pattern = &pat };
            defer target_m.deinit();
            var clock_m: fake.FixedClock = .{};
            var eng_m = Engine.init(gpa, &burst_cfg, target_m.backend(), clock_m.clock());
            defer eng_m.deinit();
            var prop_m = try SuffixLookup.init(gpa, .{ .min_match = 4 });
            defer prop_m.deinit();
            var r_m: recall.Reader = .{ .gpa = gpa, .shared = &shared_miss };
            defer r_m.deinit();
            var s_m = try sm.Stream.init(gpa, .{
                .id = "miss",
                .prompt = &p,
                .max_new = 120,
                .eos = &.{999},
                .sampling = sampling,
                .drafts = true,
                .proposer = prop_m.proposer(),
                .recall = &r_m,
            });
            defer s_m.deinit(gpa);
            var widths_m: std.ArrayList(usize) = .empty;
            defer widths_m.deinit(gpa);
            try eng_m.addStream(&s_m);
            while (eng_m.activeCount() > 0) {
                try eng_m.step();
                try widths_m.append(gpa, target_m.last_rows);
            }
            try std.testing.expectEqualSlices(u32, s0.emitted()[0..120], s_m.emitted());
            // Round 0: 32 rows (100% accept -> escalates to 64); Round 1: 64 rows (mismatches -> resets width, falls back to <= 8)
            try std.testing.expectEqual(@as(usize, 32), widths_m.items[0]);
            try std.testing.expectEqual(@as(usize, 64), widths_m.items[1]);
            try std.testing.expect(widths_m.items[2] <= 8);
            try std.testing.expect(s_m.copy_width == null);
        }

        // 5. Same-request SuffixLookup (no Recall) also escalates 32 -> 64 -> 128 -> 256 with bit-exact parity!
        if (sampling == null) {
            var copy_prompt: [600 + 32]u32 = undefined;
            @memcpy(copy_prompt[0..600], &pat);
            @memcpy(copy_prompt[600..632], pat[0..32]);
            const follow_pat = pat[32..];

            var t_c0: fake.Fake = .{ .gpa = gpa, .cycle_after = 0, .probe_prompt = copy_prompt.len, .pattern = follow_pat };
            defer t_c0.deinit();
            var c_c0: fake.FixedClock = .{};
            var e_c0 = Engine.init(gpa, &burst_cfg, t_c0.backend(), c_c0.clock());
            defer e_c0.deinit();
            var s_c0 = try sm.Stream.init(gpa, .{ .id = "sc0", .prompt = &copy_prompt, .max_new = total_new, .eos = &.{999}, .sampling = null, .drafts = false });
            defer s_c0.deinit(gpa);
            try e_c0.addStream(&s_c0);
            while (e_c0.activeCount() > 0) try e_c0.step();

            var t_c1: fake.Fake = .{ .gpa = gpa, .cycle_after = 0, .probe_prompt = copy_prompt.len, .pattern = follow_pat };
            defer t_c1.deinit();
            var c_c1: fake.FixedClock = .{};
            var e_c1 = Engine.init(gpa, &burst_cfg, t_c1.backend(), c_c1.clock());
            defer e_c1.deinit();
            var prop_c1 = try SuffixLookup.init(gpa, .{ .min_match = 4 });
            defer prop_c1.deinit();
            var s_c1 = try sm.Stream.init(gpa, .{ .id = "sc1", .prompt = &copy_prompt, .max_new = total_new, .eos = &.{999}, .sampling = null, .drafts = true, .proposer = prop_c1.proposer() });
            defer s_c1.deinit(gpa);
            var widths_c: std.ArrayList(usize) = .empty;
            defer widths_c.deinit(gpa);
            try e_c1.addStream(&s_c1);
            while (e_c1.activeCount() > 0) {
                try e_c1.step();
                try widths_c.append(gpa, t_c1.last_rows);
            }
            try std.testing.expectEqualSlices(u32, s_c0.emitted(), s_c1.emitted());
            try std.testing.expect(widths_c.items.len >= 4);
            try std.testing.expectEqual(@as(usize, 32), widths_c.items[0]);
            try std.testing.expectEqual(@as(usize, 64), widths_c.items[1]);
            try std.testing.expectEqual(@as(usize, 128), widths_c.items[2]);
            try std.testing.expectEqual(@as(usize, 256), widths_c.items[3]);
        }
    }
}
