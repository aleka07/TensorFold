//! Several queued requests in one prompt pass (a backend with prefill_many): the replies a pass alone would give.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const gpa = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    done: ?Reason = null,
    fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }
    fn wait(b: *Box) !Reason {
        const began = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            const now = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
            if (now - began > 2 * std.time.ns_per_s) return error.RequestTimedOut;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

/// Each reply the fake target's own continuation of its prompt.
fn expectOwn(prompt: []const u32, tokens: []const u32) !void {
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, prompt);
    for (tokens) |t| {
        try std.testing.expectEqual(lanes.fake.next(history.items, null, history.items.len), t);
        try history.append(gpa, t);
    }
}

/// `n` requests queued before the host starts (`sampled`: one the fake refuses), replies checked, batched passes.
const Passes = struct { passes: usize, streams: usize };

fn serve(n: usize, memory_lanes: ?usize, sampled: ?usize) !Passes {
    return serveOn(n, memory_lanes, sampled, false);
}

fn serveOn(n: usize, memory_lanes: ?usize, sampled: ?usize, steps: bool) !Passes {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .memory_lanes = memory_lanes, .refuse_sampled = sampled != null };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, if (steps) target.batchedSteps() else target.batched(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    var prompts: [6][5]u32 = undefined;
    var requests: [6]Request = undefined;
    var boxes: [6]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    const e = host.engine();
    for (0..n) |i| {
        prompts[i] = .{ 2, 7, 1, 8, @intCast(10 + i) };
        requests[i] = .{ .prompt = &prompts[i], .max_tokens = 12 };
        if (sampled == i) requests[i].sampling = .{ .seed = 3, .temperature = 0.7, .top_k = 5 };
        try e.submit(@intCast(i + 1), &requests[i], .{ .ctx = &boxes[i], .event = Box.event });
    }
    try host.start();
    defer host.stop();
    for (0..n) |i| {
        if (sampled == i) {
            try std.testing.expectEqual(Reason.failed, try boxes[i].wait());
            continue;
        }
        try std.testing.expectEqual(Reason.length, try boxes[i].wait());
        try std.testing.expectEqual(@as(usize, 12), boxes[i].tokens.items.len);
        try expectOwn(&prompts[i], boxes[i].tokens.items);
    }
    return .{ .passes = target.many_passes, .streams = target.many_streams };
}

test "queued requests share one prompt pass, each reply the target's own continuation" {
    const r = try serve(4, null, null);
    try std.testing.expectEqual(@as(usize, 1), r.passes);
    try std.testing.expectEqual(@as(usize, 4), r.streams);
}

test "a backend that also fills by chunks: short queued prompts still share one pass" {
    const r = try serveOn(4, null, null, true);
    try std.testing.expectEqual(@as(usize, 1), r.passes);
    try std.testing.expectEqual(@as(usize, 4), r.streams);
}

test "more requests than lanes: the free lanes' prompts in one pass, the rest after" {
    const r = try serve(6, null, null);
    try std.testing.expect(r.passes >= 1);
    try std.testing.expect(r.streams >= 4 and r.streams <= 6);
}

test "a backend without room for them all: they go one at a time, a later pass only as many as fit, same replies" {
    const r = try serve(4, 2, null);
    try std.testing.expect(r.streams <= 2 * r.passes); // the fake refuses a pass past its room: none took more
}

test "one request the backend refuses fails alone: the pass is retried a stream at a time, the others' replies kept" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const r = try serve(4, null, 2);
    try std.testing.expectEqual(@as(usize, 0), r.passes);
}

const LateFailure = struct {
    bad: *lanes.Stream,
    raised: bool = false,

    fn hook(ctx: *anyopaque, s: *lanes.Stream, _: usize) void {
        const f: *LateFailure = @ptrCast(@alignCast(ctx));
        if (s == f.bad) f.raised = true;
    }
    fn check(ctx: *anyopaque) bool {
        const f: *LateFailure = @ptrCast(@alignCast(ctx));
        return f.raised;
    }
};

/// Rollback includes the failing participant, but leaves an already-live stream alone.
fn rollbackLate(yielding: bool) !void {
    for (0..3) |bad| {
        var target: lanes.fake.Fake = .{ .gpa = gpa, .memory_lanes = 4, .prefill_chunks = 2 };
        defer target.deinit();
        const b = target.batched();
        var incumbent = try lanes.Stream.init(gpa, .{ .id = "incumbent", .prompt = &.{ 8, 9 }, .max_new = 1 });
        defer incumbent.deinit(gpa);
        try b.prefill(&incumbent);
        defer b.release(&incumbent);
        var streams: [3]lanes.Stream = undefined;
        var ss: [3]*lanes.Stream = undefined;
        for (&streams, &ss) |*s, *p| {
            s.* = try lanes.Stream.init(gpa, .{ .id = "batch", .prompt = &.{ 1, 2, 3 }, .max_new = 1 });
            p.* = s;
        }
        defer for (&streams) |*s| s.deinit(gpa);
        var fail: LateFailure = .{ .bad = &streams[bad] };
        const check: lanes.stream.CancelCheck = .{ .ptr = &fail, .check = LateFailure.check };
        if (yielding) streams[bad].yield_check = check else streams[bad].cancel_check = check;
        target.prefill_hook = LateFailure.hook;
        target.prefill_hook_ctx = &fail;
        try std.testing.expectError(if (yielding) error.Yielded else error.Cancelled, b.vtable.prefill_many.?(b.ptr, &ss));
        try std.testing.expect(fail.raised);
        try std.testing.expectEqual(@as(usize, 1), target.lanes.count());
        try std.testing.expect(target.lanes.contains(&incumbent));
        target.prefill_hook = null;
        fail.raised = false;
        for (ss) |s| try b.prefill(s);
        try std.testing.expectEqual(@as(usize, 4), target.lanes.count());
        for (ss) |s| b.release(s);
        try std.testing.expectEqual(@as(usize, 1), target.lanes.count());
    }
}

test "a cancelled batch rolls back every participant including the failing stream, preserving an existing lane" {
    try rollbackLate(false);
}

test "a yielded batch rolls back every participant including the failing stream, preserving an existing lane" {
    try rollbackLate(true);
}

const OpenFailure = struct {
    fn bad(s: *lanes.Stream) bool {
        return s.prompt()[4] == 11;
    }
    fn first(ctx: *anyopaque, s: *lanes.Stream, position: u64) !u64 {
        if (bad(s)) return error.GpuFailed;
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ctx));
        return f.backend().first(s, position);
    }
    fn draft(ctx: *anyopaque, requests: []const lanes.backend.DraftRequest) !void {
        for (requests) |r| if (bad(r.stream)) return error.GpuFailed;
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ctx));
        return f.backend().draft(requests);
    }
};

test "a successful prompt batch followed by one first-token or draft error leaves the other replies intact" {
    for ([_]bool{ false, true }) |draft| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 3 }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .memory_lanes = 3 };
        defer target.deinit();
        var table = target.batched().vtable.*;
        if (draft) table.draft = OpenFailure.draft else table.first = OpenFailure.first;
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, .{ .ptr = &target, .vtable = &table }, clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 3 });
        var prompts: [3][5]u32 = undefined;
        var requests: [3]Request = undefined;
        var boxes: [3]Box = @splat(.{});
        defer for (&boxes) |*b| b.tokens.deinit(gpa);
        const e = host.engine();
        for (0..3) |i| {
            prompts[i] = .{ 2, 7, 1, 8, @intCast(10 + i) };
            requests[i] = .{ .prompt = &prompts[i], .max_tokens = 12 };
            try e.submit(@intCast(i + 1), &requests[i], .{ .ctx = &boxes[i], .event = Box.event });
        }
        {
            try host.start();
            defer host.stop();
            for (0..3) |i| {
                try std.testing.expectEqual(if (i == 1) Reason.failed else Reason.length, try boxes[i].wait());
                if (i != 1) {
                    try std.testing.expectEqual(@as(usize, 12), boxes[i].tokens.items.len);
                    try expectOwn(&prompts[i], boxes[i].tokens.items);
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 1), target.many_passes);
        try std.testing.expectEqual(@as(usize, 3), target.many_streams);
        try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
        try std.testing.expectEqual(@as(usize, 0), core.activeCount());
    }
}

const WarmSnaps = struct {
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!@import("prompt_cache.zig").Saved {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return f.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: @import("prompt_cache.zig").Saved) anyerror!void {
        return error.BackendRestores;
    }
    fn drop(ptr: *anyopaque, saved: @import("prompt_cache.zig").Saved) void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        f.drop(saved);
    }
};
const warm_snap_vtable: @import("prompt_cache.zig").Snapshots.VTable = .{
    .bytes = WarmSnaps.bytes,
    .save = WarmSnaps.save,
    .restore = WarmSnaps.restore,
    .drop = WarmSnaps.drop,
};

test "lever5: 4x500 warm-turns pack into 1 prefill_many pass and 6x500 splits cleanly at many_budget=2048" {
    const pc = @import("prompt_cache.zig");
    const prefix_len: usize = 2000;
    const delta_len: usize = 500;
    const full_len = prefix_len + delta_len;
    const prefix = try gpa.alloc(u32, prefix_len);
    defer gpa.free(prefix);
    for (prefix, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % lanes.fake.vocab);

    for ([_]usize{ 4, 6 }) |batch_n| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 2 };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.piggybacked(), clock.clock());
        defer core.deinit();
        var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &warm_snap_vtable }, .{ .planned = true, .grid = 1000 }, 1 << 20);
        defer store.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 8 });
        host.cache = &store;
        host.advertiseCache(&store);
        defer {
            @import("lane_host_end.zig").closeAll(&host);
            host.stop();
        }
        // Seed the prompt cache with the shared 2000-token prefix (history_len = 2000 places the cache mark at 2000).
        const seed_prompt = try gpa.alloc(u32, prefix_len + 4);
        defer gpa.free(seed_prompt);
        @memcpy(seed_prompt[0..prefix_len], prefix);
        @memcpy(seed_prompt[prefix_len..], &[_]u32{ 1, 2, 3, 4 });
        var seed_box: Box = .{};
        defer seed_box.tokens.deinit(gpa);
        const seed_req: Request = .{ .prompt = seed_prompt, .max_tokens = 1, .history_len = prefix_len, .drafts = false };
        try host.engine().submit(100, &seed_req, .{ .ctx = &seed_box, .event = Box.event });
        try std.testing.expect(host.admitOne());
        while (host.filling.items.len > 0) _ = @import("lane_host_fill.zig").step(&host, 0);
        while (core.activeCount() > 0) try core.step();
        @import("lane_host_end.zig").deliverPending(&host);
        try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
        target.many_passes = 0;
        target.many_streams = 0;

        // Queue batch_n concurrent warm-turns (each 2000 cached + 500 uncached delta).
        var prompts = try gpa.alloc([]u32, batch_n);
        defer {
            for (prompts) |p| gpa.free(p);
            gpa.free(prompts);
        }
        var reqs = try gpa.alloc(Request, batch_n);
        defer gpa.free(reqs);
        var boxes = try gpa.alloc(Box, batch_n);
        defer {
            for (boxes) |*b| b.tokens.deinit(gpa);
            gpa.free(boxes);
        }
        for (0..batch_n) |i| {
            prompts[i] = try gpa.alloc(u32, full_len);
            @memcpy(prompts[i][0..prefix_len], prefix);
            for (0..delta_len) |j| prompts[i][prefix_len + j] = @intCast((j + i * 13 + 5) % lanes.fake.vocab);
            reqs[i] = .{ .prompt = prompts[i], .max_tokens = 6, .drafts = false };
            boxes[i] = .{};
            try host.engine().submit(@intCast(i + 1), &reqs[i], .{ .ctx = &boxes[i], .event = Box.event });
        }
        while (host.admitOne()) {}
        while (core.activeCount() > 0 or host.filling.items.len > 0) {
            if (host.filling.items.len > 0) @import("lane_host_fill.zig").run(&host);
            if (core.activeCount() > 0) try core.step();
            @import("lane_host_end.zig").deliverPending(&host);
        }
        // 4x500 = 2000 <= 2048 -> 1 prefill_many pass; 6x500 = 3000 -> 2 passes (4x500 then 2x500)
        const want_passes: usize = if (batch_n == 4) 1 else 2;
        try std.testing.expectEqual(want_passes, target.many_passes);
        try std.testing.expectEqual(batch_n, target.many_streams);
        for (0..batch_n) |i| {
            try std.testing.expectEqual(Reason.length, boxes[i].done.?);
            try std.testing.expectEqual(@as(usize, 6), boxes[i].tokens.items.len);
            try expectOwn(prompts[i], boxes[i].tokens.items);
        }
    }
}

test "lever5: Drafted wrapper forwards prefill_many for 4 concurrent prompts with exact parity" {
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 2, .head_accepts = 2 };
    defer target.deinit();
    var drafter: lanes.drafted_fixture.FakeDrafter = .{ .facts_ = .{ .depth = 4, .step_ms = 0.5 } };
    defer drafter.deinit();
    var wrapped = try lanes.drafted.Drafted.init(gpa, target.piggybacked(), drafter.drafter());
    defer wrapped.deinit();
    const wb = wrapped.backend();
    try std.testing.expect(wb.vtable.prefill_many != null);
    try std.testing.expect(wb.vtable.many_resumes);
    try std.testing.expectEqual(@as(u32, 2048), wb.vtable.many_budget);
    try std.testing.expect(wb.vtable.prefill_with_verify != null);

    var cfg = try lanes.Config.init(gpa, wrapped.facts(lanes.drafted_fixture.base()), 8, 7);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, wb, clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    defer {
        @import("lane_host_end.zig").closeAll(&host);
        host.stop();
    }
    var prompts: [4][16]u32 = undefined;
    var reqs: [4]Request = undefined;
    var boxes: [4]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    for (0..4) |i| {
        for (&prompts[i], 0..) |*t, j| t.* = @intCast((i * 19 + j * 5 + 1) % lanes.fake.vocab);
        reqs[i] = .{ .prompt = &prompts[i], .max_tokens = 12, .drafts = true };
        try host.engine().submit(@intCast(i + 1), &reqs[i], .{ .ctx = &boxes[i], .event = Box.event });
    }
    while (host.admitOne()) {}
    while (core.activeCount() > 0 or host.filling.items.len > 0) {
        if (host.filling.items.len > 0) @import("lane_host_fill.zig").run(&host);
        if (core.activeCount() > 0) try core.step();
        @import("lane_host_end.zig").deliverPending(&host);
    }
    try std.testing.expectEqual(@as(usize, 1), target.many_passes);
    try std.testing.expectEqual(@as(usize, 4), target.many_streams);
    try std.testing.expectEqual(@as(u32, 4), drafter.opens);
    for (0..4) |i| {
        try std.testing.expectEqual(Reason.length, boxes[i].done.?);
        try std.testing.expectEqual(@as(usize, 12), boxes[i].tokens.items.len);
        try expectOwn(&prompts[i], boxes[i].tokens.items);
    }
}

test "lever5: piggybacked decode-in-prefill advances active decoder on every chunk with zero starvation and exact parity" {
    const fill = @import("lane_host_fill.zig");
    const ends = @import("lane_host_end.zig");

    for ([_]bool{ false, true }) |use_drafted| {
        var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 6, .head_accepts = 2 };
        defer target.deinit();
        var drafter: lanes.drafted_fixture.FakeDrafter = .{ .facts_ = .{ .depth = 4, .step_ms = 0.5 } };
        defer drafter.deinit();
        var wrapped = if (use_drafted) try lanes.drafted.Drafted.init(gpa, target.piggybacked(), drafter.drafter()) else undefined;
        defer if (use_drafted) wrapped.deinit();

        const backend = if (use_drafted) wrapped.backend() else target.piggybacked();
        var model = lanes.drafted_fixture.base();
        if (!use_drafted) {
            model.mtp = true;
            model.speculate = true;
            model.drafts = 4;
        }
        var cfg = try lanes.Config.init(gpa, if (use_drafted) wrapped.facts(lanes.drafted_fixture.base()) else model, 8, 7);
        defer cfg.deinit(gpa);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, backend, clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
        defer {
            ends.closeAll(&host);
            host.stop();
        }

        // 1. Admit and open an active decode client first (short prompt -> enters live decode).
        const dec_prompt = [_]u32{ 5, 9, 13, 17, 21, 25, 29, 33 };
        const dec_req: Request = .{ .prompt = &dec_prompt, .max_tokens = 32, .drafts = true };
        var dec_box: Box = .{};
        defer dec_box.tokens.deinit(gpa);
        try host.engine().submit(1, &dec_req, .{ .ctx = &dec_box, .event = Box.event });
        try std.testing.expect(host.admitOne());
        while (host.filling.items.len > 0) _ = fill.step(&host, 0);
        try std.testing.expectEqual(@as(usize, 1), core.activeCount());
        const tokens_before_long = dec_box.tokens.items.len;
        try std.testing.expect(tokens_before_long >= 1);

        // 2. Submit a long multi-chunk prefill (3000 tokens > many_rows=2048 -> chunked fill).
        const long_prompt = try gpa.alloc(u32, 3000);
        defer gpa.free(long_prompt);
        for (long_prompt, 0..) |*t, i| t.* = @intCast((i * 11 + 2) % lanes.fake.vocab);
        const long_req: Request = .{ .prompt = long_prompt, .max_tokens = 10, .drafts = true };
        var long_box: Box = .{};
        defer long_box.tokens.deinit(gpa);
        try host.engine().submit(2, &long_req, .{ .ctx = &long_box, .event = Box.event });
        try std.testing.expect(host.admitOne());
        try std.testing.expectEqual(@as(usize, 1), host.filling.items.len);

        // 3. Drive ONLY fill.step (NO separate core.step!) across every prefill chunk:
        //    the active decode client MUST advance on EVERY single chunk via piggybacking!
        var chunks_run: usize = 0;
        var prev_emitted = dec_box.tokens.items.len;
        while (host.filling.items.len > 0) {
            _ = fill.step(&host, 0);
            chunks_run += 1;
            if (dec_box.done == null) {
                try std.testing.expect(dec_box.tokens.items.len > prev_emitted);
                prev_emitted = dec_box.tokens.items.len;
            }
        }
        try std.testing.expectEqual(@as(usize, 6), chunks_run);
        try std.testing.expect(target.piggyback_passes >= 5);
        try std.testing.expect(target.piggyback_decode_rows > 0);
        // Cut-draft rollback happened inside piggybacked passes (head_accepts = 2 < depth = 4)
        try std.testing.expect(target.keep_calls >= target.piggyback_passes);

        // 4. Finish remaining decode rounds and verify bit-exact parity for both streams.
        while (core.activeCount() > 0) {
            try core.step();
            ends.deliverPending(&host);
        }
        try std.testing.expectEqual(Reason.length, dec_box.done.?);
        try std.testing.expectEqual(@as(usize, 32), dec_box.tokens.items.len);
        try expectOwn(&dec_prompt, dec_box.tokens.items);
        try std.testing.expectEqual(Reason.length, long_box.done.?);
        try std.testing.expectEqual(@as(usize, 10), long_box.tokens.items.len);
        try expectOwn(long_prompt, long_box.tokens.items);
    }
}

test "lever5: PiggybackRefused fallback and mid-prefill cancel preserve decoder drafts and exact parity" {
    const fill = @import("lane_host_fill.zig");
    const ends = @import("lane_host_end.zig");

    for ([_]bool{ false, true }) |do_cancel| {
        var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4, .head_accepts = 2, .refuse_piggyback = !do_cancel };
        defer target.deinit();
        var drafter: lanes.drafted_fixture.FakeDrafter = .{ .facts_ = .{ .depth = 4, .step_ms = 0.5 } };
        defer drafter.deinit();
        var wrapped = try lanes.drafted.Drafted.init(gpa, target.piggybacked(), drafter.drafter());
        defer wrapped.deinit();
        var cfg = try lanes.Config.init(gpa, wrapped.facts(lanes.drafted_fixture.base()), 8, 7);
        defer cfg.deinit(gpa);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
        defer {
            ends.closeAll(&host);
            host.stop();
        }

        const dec_prompt = [_]u32{ 4, 8, 12, 16, 20, 24 };
        const dec_req: Request = .{ .prompt = &dec_prompt, .max_tokens = 24, .drafts = true };
        var dec_box: Box = .{};
        defer dec_box.tokens.deinit(gpa);
        try host.engine().submit(1, &dec_req, .{ .ctx = &dec_box, .event = Box.event });
        try std.testing.expect(host.admitOne());
        while (host.filling.items.len > 0) _ = fill.step(&host, 0);

        const long_prompt = try gpa.alloc(u32, 3000);
        defer gpa.free(long_prompt);
        for (long_prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % lanes.fake.vocab);
        const long_req: Request = .{ .prompt = long_prompt, .max_tokens = 8, .drafts = true };
        var long_box: Box = .{};
        defer long_box.tokens.deinit(gpa);
        try host.engine().submit(2, &long_req, .{ .ctx = &long_box, .event = Box.event });
        try std.testing.expect(host.admitOne());

        var step_i: usize = 0;
        while (host.filling.items.len > 0) : (step_i += 1) {
            if (do_cancel and step_i == 2) host.engine().cancel(2);
            _ = fill.step(&host, 0);
        }
        while (core.activeCount() > 0) {
            try core.step();
            ends.deliverPending(&host);
        }
        try std.testing.expectEqual(Reason.length, dec_box.done.?);
        try std.testing.expectEqual(@as(usize, 24), dec_box.tokens.items.len);
        try expectOwn(&dec_prompt, dec_box.tokens.items);
        if (do_cancel) {
            try std.testing.expectEqual(Reason.cancelled, long_box.done.?);
            try std.testing.expect(target.piggyback_passes >= 2);
        } else {
            try std.testing.expectEqual(Reason.length, long_box.done.?);
            try std.testing.expectEqual(@as(usize, 8), long_box.tokens.items.len);
            try expectOwn(long_prompt, long_box.tokens.items);
            try std.testing.expectEqual(@as(usize, 0), target.piggyback_passes);
        }
    }
}
