//! Keep-side reservations live only through the prompt pass and fallback checkpoints use unclaimed room.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const queue = @import("lane_cache_queue.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const a = std.testing.allocator;

const Mode = enum { reduce, last, prefilled, protect, fallback, fallback_room, fallback_spare, fallback_trim, cancelled, cancelled_protect, cancelled_no_fit, oom };

fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

fn exercise(mode: Mode) !void {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var snapshots = if (mode == .fallback_trim) family.pooled() else family.snapshots();
    var vtable = snapshots.vtable.*;
    const Spare = struct {
        fn held(_: *anyopaque) u64 {
            return 200;
        }
        fn reuses(_: *anyopaque, _: u32) bool {
            return false;
        }
    };
    if (mode == .fallback_spare) {
        vtable.spare = Spare.held;
        snapshots.vtable = &vtable;
    }
    if (mode == .cancelled_no_fit) {
        vtable.reuses = Spare.reuses;
        snapshots.vtable = &vtable;
    }
    var store = pc.Store.init(a, snapshots, .{ .min_prompt = 0, .min_gap = 0 }, switch (mode) {
        .protect, .cancelled_protect, .cancelled_no_fit => 220,
        .fallback, .fallback_spare, .fallback_trim, .cancelled => 320,
        .prefilled => 300,
        else => 600,
    });
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    const other = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 };
    const idle = [_]u32{ 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60 };
    const request: api.Request = .{ .prompt = &words, .history_len = 12, .max_tokens = 1 };
    const next: api.Request = .{ .prompt = &other, .history_len = 16, .max_tokens = 1 };
    var job: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &request, .sink = .{ .ctx = &family, .event = event }, .marks = &.{ 4, 8, 12 }, .cache_promise = .{ .bytes = 324, .slots = 3 } };
    var later: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &next, .sink = .{ .ctx = &family, .event = event } };
    job.stream = try lanes.Stream.init(a, .{ .id = "promise", .prompt = &words, .max_new = 1 });
    defer job.stream.deinit(a);
    try host.admitted.append(a, &job);
    if (mode == .fallback_trim) {
        _ = family.pass(&store, words[0..4], .{});
        try std.testing.expect(store.keepBorn(&words, 4, 4, null, &.{}, &.{}));
        family.spare_bytes = store.budget - store.held;
    }
    if (mode == .protect or mode == .oom or mode == .fallback or mode == .fallback_spare or mode == .cancelled or mode == .cancelled_protect or mode == .cancelled_no_fit) {
        _ = family.pass(&store, other[0..8], .{});
        try std.testing.expect(store.keepBorn(&other, 8, 8, null, &.{}, &.{}));
    }
    switch (mode) {
        .reduce => {
            _ = family.pass(&store, words[0..4], .{});
            queue.keep(&host, &job, &job.stream, 4);
            try std.testing.expectEqual(@as(u64, 220), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 2), job.cache_promise.slots);
        },
        .last => {
            _ = family.pass(&store, words[0..12], .{});
            queue.keep(&host, &job, &job.stream, 12);
            try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 0), job.cache_promise.slots);
        },
        .prefilled => {
            _ = family.pass(&store, words[0..4], .{});
            queue.keep(&host, &job, &job.stream, 4);
            // The backend skipped both later marks; the job still occupies a decode slot at the next admission.
            host.prefilled(&job, 0);
            const found = try queue.lookup(&host, &later);
            defer a.free(found.marks);
            try std.testing.expectEqualSlices(u32, &.{16}, found.marks);
            if (found.entry) |e| store.release(e);
        },
        .protect => {
            _ = family.pass(&store, idle[0..8], .{});
            try std.testing.expect(store.keepBorn(&idle, 8, 8, null, &.{}, &.{}));
            try host.queued.append(a, &later);
            _ = family.pass(&store, words[0..12], .{});
            queue.keep(&host, &job, &job.stream, 12);
            try std.testing.expect(store.find(&other, &.{}, &.{}) != null);
            try std.testing.expect(store.find(&idle, &.{}, &.{}) == null);
            try std.testing.expect(store.find(&words, &.{}, &.{}) != null);
        },
        .fallback, .fallback_room, .fallback_spare, .fallback_trim => {
            job.marks = &.{12};
            job.cache_promise = .{ .bytes = 112, .slots = 1 };
            later.cache_promise = .{ .bytes = 100, .slots = 1 };
            if (mode == .fallback_spare or mode == .fallback_trim) {
                job.cache_promise = .{};
                later.cache_promise = .{};
            }
            const promised = job.cache_promise;
            if (mode != .fallback_spare and mode != .fallback_trim) try host.admitted.append(a, &later);
            if (mode == .fallback_trim) {
                const saved = store.find(&words, &.{}, &.{}).?.saved;
                try snapshots.vtable.restore(snapshots.ptr, null, saved);
                _ = family.pass(&store, words[0..6], .{ .from = 4 });
            } else _ = family.pass(&store, words[0..6], .{});
            const held = store.held;
            queue.keep(&host, &job, &job.stream, 6);
            try std.testing.expectEqual(promised.bytes, job.cache_promise.bytes);
            try std.testing.expectEqual(promised.slots, job.cache_promise.slots);
            try std.testing.expectEqual(@as(u64, 0), store.counts.evicted);
            try std.testing.expectEqual(held + @as(u64, if (mode == .fallback_room) 106 else if (mode == .fallback_trim) 96 else 0), store.held);
        },
        .cancelled_no_fit => {
            _ = family.pass(&store, idle[0..8], .{});
            try std.testing.expect(store.keepBorn(&idle, 8, 8, null, &.{}, &.{}));
            try host.queued.append(a, &later);
            _ = family.pass(&store, words[0..16], .{});
            queue.interrupted(&host, &job, &job.stream, 16);
            try std.testing.expect(store.find(&other, &.{}, &.{}) != null);
            try std.testing.expect(store.find(&idle, &.{}, &.{}) != null);
            try std.testing.expect(store.find(&words, &.{}, &.{}) == null);
            try std.testing.expectEqual(@as(u64, 0), store.counts.evicted);
        },
        .cancelled, .cancelled_protect => {
            job.marks = &.{12};
            job.cache_promise = .{ .bytes = 112, .slots = 1 };
            later.cache_promise = .{ .bytes = if (mode == .cancelled) 100 else 112, .slots = 1 };
            try host.admitted.append(a, &later);
            _ = family.pass(&store, words[0..6], .{});
            queue.interrupted(&host, &job, &job.stream, 6);
            try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 0), job.cache_promise.slots);
            try std.testing.expectEqual(@as(u64, if (mode == .cancelled) 100 else 112), later.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 1), later.cache_promise.slots);
            try std.testing.expect(store.find(&other, &.{}, &.{}) != null);
            try std.testing.expectEqual(mode == .cancelled, store.find(&words, &.{}, &.{}) != null);
            try std.testing.expect(store.held + later.cache_promise.bytes <= store.budget);
            try std.testing.expectEqual(@as(u64, 0), store.counts.evicted);
        },
        .oom => {
            try host.queued.append(a, &later);
            var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
            host.gpa = failing.allocator();
            queue.keep(&host, &job, &job.stream, 12);
            try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 0), job.cache_promise.slots);
            try std.testing.expectEqual(@as(u64, 1), store.counts.failed);
            try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
        },
    }
}

test "queued cache: each kept mark reduces its job's promised bytes and slots" {
    try exercise(.reduce);
}

test "queued cache: the last mark releases every remaining promised byte and slot" {
    try exercise(.last);
}

test "queued cache: a later admission ignores a finished prefill's skipped marks" {
    try exercise(.prefilled);
}

test "queued cache: a keep spares a queued conversation while evicting an idle one" {
    try exercise(.protect);
}

test "queued cache: fallback checkpoints neither evict nor spend either job's promise" {
    try exercise(.fallback);
    try exercise(.fallback_room);
    try exercise(.fallback_spare);
}

test "queued cache: failed queue snapshot releases the abandoned keep promise" {
    try exercise(.oom);
}

test "queued cache: spares: a restored pass keeps its fallback beside trimmable spare storage" {
    try exercise(.fallback_trim);
}

test "queued cache: interrupted retention abandons only its own promise and protects another restore" {
    try exercise(.cancelled);
    try exercise(.cancelled_protect);
    try exercise(.cancelled_no_fit);
}

test "Issue #7 (A+B): lookup OOM records failure, rolls back store state with zero leaks, and next lookup hits" {
    const lane_stream = @import("lane_stream.zig");
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, family.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 1000);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);

    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    _ = family.pass(&store, words[0..4], .{});
    try std.testing.expect(store.keepBorn(&words, 4, 4, null, &.{}, &.{}));
    const entry = store.find(&words, &.{}, &.{}).?;

    const request: api.Request = .{ .prompt = &words, .history_len = 12, .rewind_len = 8, .max_tokens = 1 };
    var queued_job: api.LaneHost.Job = .{ .host = &host, .id = 99, .request = &request, .sink = .{ .ctx = &family, .event = event } };
    try host.queued.append(a, &queued_job);

    // Seed pre-existing rewind state to confirm transactional rollback on OOM at every allocation point.
    store.active_rewind_at = 77;
    store.active_rewind_key = 0xdeadbeef;
    const misses0 = store.counts.misses;

    var saw_failure = false;
    for (0..6) |fail_at| {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_at });
        host.gpa = failing.allocator();
        var job: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &request, .sink = .{ .ctx = &family, .event = event }, .kept0 = 999 };
        const before_failed = store.counts.failed;
        const reuse = lane_stream.kept(&host, &job);
        host.gpa = a;
        if (store.counts.failed == before_failed + 1) {
            saw_failure = true;
            try std.testing.expect(reuse.saved == null);
            try std.testing.expectEqual(@as(u32, 0), reuse.at);
            try std.testing.expectEqual(@as(usize, 0), reuse.marks.len);
            try std.testing.expectEqual(store.counts.kept, job.kept0);
            try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 0), job.cache_promise.slots);
            try std.testing.expectEqual(@as(u32, 77), store.active_rewind_at);
            try std.testing.expectEqual(@as(u64, 0xdeadbeef), store.active_rewind_key);
            try std.testing.expectEqual(misses0, store.counts.misses);
            try std.testing.expectEqual(@as(u32, 0), entry.borrowers);
        } else {
            a.free(job.marks);
            if (job.entry) |e| store.release(e);
            store.active_rewind_at = 77;
            store.active_rewind_key = 0xdeadbeef;
        }
    }
    try std.testing.expect(saw_failure);

    // Immediate next lookup with healthy allocator hits cleanly.
    var ok_job: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &request, .sink = .{ .ctx = &family, .event = event } };
    const reuse = lane_stream.kept(&host, &ok_job);
    defer a.free(ok_job.marks);
    try std.testing.expectEqual(entry.saved, reuse.saved.?);
    try std.testing.expectEqual(@as(u32, 4), reuse.at);
    try std.testing.expectEqual(@as(u32, 1), entry.borrowers);
    store.release(ok_job.entry.?);
}

test "Issue #7 (C): failed planned keep releases mark promise so concurrent job is not starved" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var snapshots = family.snapshots();
    var vtable = snapshots.vtable.*;
    const FailSave = struct {
        fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
            return error.NotAtMark;
        }
    };
    vtable.save = FailSave.save;
    snapshots.vtable = &vtable;

    // Budget 230: job1 promises [4 (104), 12 (112)] = 216; if mark 4 leaked, job2's mark 10 (110) could not fit beside 216.
    var store = pc.Store.init(a, snapshots, .{ .min_prompt = 0, .min_gap = 0 }, 230);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);

    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const other = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36 };
    const req1: api.Request = .{ .prompt = &words, .history_len = 12, .max_tokens = 1 };
    const req2: api.Request = .{ .prompt = &other, .history_len = 10, .max_tokens = 1 };
    var job1: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &req1, .sink = .{ .ctx = &family, .event = event }, .marks = &.{ 4, 12 }, .cache_promise = .{ .bytes = 216, .slots = 2 } };
    var job2: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &req2, .sink = .{ .ctx = &family, .event = event } };
    job1.stream = try lanes.Stream.init(a, .{ .id = "j1", .prompt = &words, .max_new = 1 });
    defer job1.stream.deinit(a);
    try host.admitted.append(a, &job1);

    // Planned keep at mark 4 fails with NotAtMark: its 104 B / 1 slot promise must be released immediately.
    queue.keep(&host, &job1, &job1.stream, 4);
    try std.testing.expectEqual(@as(u64, 112), job1.cache_promise.bytes);
    try std.testing.expectEqual(@as(usize, 1), job1.cache_promise.slots);
    try std.testing.expectEqual(@as(u64, 1), store.counts.failed);

    // Concurrent job2 can now reserve its mark 10 (110 B) in the remaining 230 - 112 = 118 B room.
    const l2 = try queue.lookup(&host, &job2);
    defer a.free(l2.marks);
    try std.testing.expectEqualSlices(u32, &.{10}, l2.marks);
    if (l2.entry) |e| store.release(e);
}

test "Issue #7 (C): zero-net-growth replacement releases reserved mark exactly once" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    // Budget 200: only 1 entry of 104 B fits at a time -> keeping words[0..4] (104 B) evicts idle[0..4] (104 B)
    // with ZERO net byte growth (104 -> 104) and ZERO net entry growth (1 -> 1).
    var store = pc.Store.init(a, family.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 200);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);

    const idle = [_]u32{ 41, 42, 43, 44, 45, 46, 47, 48 };
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    _ = family.pass(&store, idle[0..4], .{});
    try std.testing.expect(store.keepBorn(&idle, 4, 4, null, &.{}, &.{}));
    try std.testing.expectEqual(@as(u64, 104), store.held);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);

    const req: api.Request = .{ .prompt = &words, .history_len = 12, .max_tokens = 1 };
    var job: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &req, .sink = .{ .ctx = &family, .event = event }, .marks = &.{ 4, 12 }, .cache_promise = .{ .bytes = 216, .slots = 2 } };
    job.stream = try lanes.Stream.init(a, .{ .id = "replace", .prompt = &words, .max_new = 1 });
    defer job.stream.deinit(a);
    try host.admitted.append(a, &job);

    _ = family.pass(&store, words[0..4], .{});
    queue.keep(&host, &job, &job.stream, 4);
    try std.testing.expectEqual(@as(u64, 104), store.held);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
    try std.testing.expectEqual(@as(u64, 1), store.counts.evicted);
    // Zero net growth still released mark 4's promise (216 -> 112, 2 -> 1).
    try std.testing.expectEqual(@as(u64, 112), job.cache_promise.bytes);
    try std.testing.expectEqual(@as(usize, 1), job.cache_promise.slots);

    // Repeating keep at the same mark is idempotent (no double-release).
    queue.keep(&host, &job, &job.stream, 4);
    try std.testing.expectEqual(@as(u64, 112), job.cache_promise.bytes);
    try std.testing.expectEqual(@as(usize, 1), job.cache_promise.slots);
}

test "Issue #7 (D): overwrite expiry defers destruction until active borrower drains with zero zombies or UAF" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, family.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 1000);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);

    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    _ = family.pass(&store, words[0..4], .{});
    try std.testing.expect(store.keepBorn(&words, 4, 4, null, &.{}, &.{}));
    try std.testing.expectEqual(@as(usize, 1), family.live);

    const req: api.Request = .{ .prompt = &words, .history_len = 6, .max_tokens = 1 };
    var borrower: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &req, .sink = .{ .ctx = &family, .event = event }, .started = true };
    borrower.stream = try lanes.Stream.init(a, .{ .id = "borrower", .prompt = &words, .max_new = 1 });
    defer borrower.stream.deinit(a);
    const l = try queue.lookup(&host, &borrower);
    defer a.free(l.marks);
    borrower.entry = l.entry;
    const saved = borrower.entry.?.saved;
    try std.testing.expectEqual(@as(u32, 1), borrower.entry.?.borrowers);

    // Backend overwrite notifies store.expired(saved) while borrower is still in flight.
    store.expired(saved);
    store.expired(saved); // idempotent
    store.collectExpired();
    try std.testing.expect(borrower.entry.?.expired);
    try std.testing.expect(store.find(&words, &.{}, &.{}) == null); // hidden from new lookups (no zombie hits)
    try std.testing.expectEqual(@as(u64, 1), store.counts.evicted);
    try std.testing.expectEqual(@as(usize, 1), family.live); // deferred destruction: still alive while borrowed!

    // Borrower observes stale snapshot and reports it -> last borrower drains -> entry destroyed immediately.
    borrower.stream.reuse_failed = true;
    borrower.stream.reuse_error = error.SnapshotStale;
    borrower.reported();
    try std.testing.expectEqual(@as(usize, 0), family.live);
    try std.testing.expectEqual(@as(u64, 0), store.held);
    try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
}

test "Issue #7 (E): two concurrent agents sharing a prefix release SnapshotElsewhere without expiring live snapshot" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, family.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 1000);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);

    const words_a = [_]u32{ 1, 2, 3, 4, 5, 6, 10, 11 };
    const words_b = [_]u32{ 1, 2, 3, 4, 5, 6, 20, 21 };
    _ = family.pass(&store, words_a[0..4], .{});
    try std.testing.expect(store.keepBorn(&words_a, 4, 4, null, &.{}, &.{}));
    const entry = store.find(&words_a, &.{}, &.{}).?;

    const req_a: api.Request = .{ .prompt = &words_a, .history_len = 6, .max_tokens = 1 };
    const req_b: api.Request = .{ .prompt = &words_b, .history_len = 6, .max_tokens = 1 };
    var agent_a: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &req_a, .sink = .{ .ctx = &family, .event = event }, .started = true };
    var agent_b: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &req_b, .sink = .{ .ctx = &family, .event = event }, .started = true };
    agent_a.stream = try lanes.Stream.init(a, .{ .id = "agent-a", .prompt = &words_a, .max_new = 1 });
    defer agent_a.stream.deinit(a);
    agent_b.stream = try lanes.Stream.init(a, .{ .id = "agent-b", .prompt = &words_b, .max_new = 1 });
    defer agent_b.stream.deinit(a);

    const la = try queue.lookup(&host, &agent_a);
    defer a.free(la.marks);
    const lb = try queue.lookup(&host, &agent_b);
    defer a.free(lb.marks);
    agent_a.entry = la.entry;
    agent_b.entry = lb.entry;
    try std.testing.expectEqual(entry, agent_a.entry.?);
    try std.testing.expectEqual(entry, agent_b.entry.?);
    try std.testing.expectEqual(@as(u32, 2), entry.borrowers);

    // Agent A claims Slot 0 and restores cleanly.
    agent_a.stream.cached = 4;
    agent_a.stream.reuse_failed = false;
    agent_a.reported();
    try std.testing.expectEqual(@as(u64, 1), store.counts.hits);
    try std.testing.expectEqual(@as(u32, 1), entry.borrowers);
    try std.testing.expect(!entry.expired);

    // Agent B is routed to Slot 1 because Slot 0 is busy -> SnapshotElsewhere must NOT expire entry!
    agent_b.stream.reuse_failed = true;
    agent_b.stream.reuse_error = error.SnapshotElsewhere;
    agent_b.reported();
    try std.testing.expect(!entry.expired);
    try std.testing.expectEqual(@as(u32, 0), entry.borrowers);
    try std.testing.expectEqual(@as(u64, 0), store.counts.failed);
    try std.testing.expectEqual(@as(u64, 0), store.counts.evicted);
    try std.testing.expectEqual(@as(usize, 1), family.live);

    // Next turn immediately hits the preserved snapshot.
    const next = store.find(&words_b, &.{}, &.{});
    try std.testing.expectEqual(entry, next.?);
}
