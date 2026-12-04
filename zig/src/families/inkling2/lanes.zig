//! Inkling 2's lane backend: a slot per stream, decode rows shared across streams in one forward, chunked prompts.
//! A window holds the pending row and up to seven drafts (a drafter's, as host tokens): its verify backs the slot's
//! conv states up and records every row's conv inputs, so `keep` rolls a cut window back on every rank; rank 0 taps
//! the rows DSpark reads (features).
const std = @import("std");
const lanes = @import("lanes");
const engine = @import("engine.zig");
const follow = @import("follow.zig");
const fw = @import("forward.zig");
const image = @import("image.zig");
const pictures = @import("pictures.zig");
const vision = @import("vision.zig");

const be = lanes.backend;

/// First tokens a handle names.
const ring = 1024;
pub const max_rows = engine.window_rows;

/// Effective prompt chunk row limit: solo (`conc == 1`) runs full `pass_rows`, while concurrent decode
/// (`others_decoding`) applies `interactive_chunk` (default 2048); any non-zero caller cap `max_rows_cap` also applies.
pub fn effectiveChunkLimit(pass_rows: usize, interactive_chunk: usize, others_decoding: bool, max_rows_cap: u32) usize {
    var limit = pass_rows;
    if (others_decoding and interactive_chunk > 0) limit = @min(limit, interactive_chunk);
    if (max_rows_cap > 0) limit = @min(limit, max_rows_cap);
    return @max(1, limit);
}

/// A stream's place in the backend: its slot and its first token.
const Lane = struct {
    slot: u32,
    first: ?u64 = null,
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
    pictures: bool = false, // stream carries images; core's cache_images.zig keys kept states by exact image span+hash
};

const Map = std.AutoHashMapUnmanaged(*const lanes.Stream, Lane);

/// The stream's lane, a new one published only once `chooser.pick` gave its slot: a failed choice leaves no entry.
fn claim(map: *Map, gpa: std.mem.Allocator, s: *const lanes.Stream, chooser: anytype) !*Lane {
    if (map.getPtr(s)) |l| return l;
    const slot = try chooser.pick(s);
    const gop = try map.getOrPut(gpa, s);
    gop.value_ptr.* = .{ .slot = slot };
    return gop.value_ptr;
}

pub const Lanes = struct {
    x: follow.Leader,
    lanes: Map = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    shared: u64 = 0, // forwards that held several streams' windows
    vt: be.Backend.VTable = undefined,

    pub fn deinit(self: *Lanes) void {
        self.lanes.deinit(self.x.e.gpa);
        self.x.deinit();
    }

    pub fn backend(self: *Lanes) be.Backend {
        const many = self.x.e.prefill_many_on;
        const piggy = self.x.e.piggyback_on;
        self.vt = .{
            .prefill = prefillFn,
            .prefill_step = prefillStepFn,
            .cancel_prefill = cancelPrefillFn,
            .prefill_many = if (many) prefillManyFn else null,
            .many_rows = if (many) @intCast(self.x.e.pass_rows) else 0,
            .many_budget = if (many) @intCast(self.x.e.pass_rows) else 0,
            .many_resumes = many,
            .prefill_with_verify = if (piggy) prefillWithVerifyFn else null,
            .first = firstFn,
            .first_row = firstRowFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .release = releaseFn,
            .reports_fill = true,
            .prepare_features = prepareFeaturesFn,
            .features = featuresFn,
            .prefill_features = prefillFeaturesFn,
        };
        return .{ .ptr = self, .vtable = &self.vt };
    }

    /// Round facts: DSpark rounds stay <= window_rows (8), while confident copy/recall bursts escalate
    /// adaptively (32 -> 64 -> 128 -> 256 on EXL3; auto-capped to 32 on ModelOpt NVFP4 for 0-ULP decode parity).
    pub fn facts(self: *const Lanes) lanes.Model {
        const lone = costs.read("TF_INKLING2_LONE_COSTS", &costs.lone);
        const shared = costs.read("TF_INKLING2_SHARED_COSTS", &costs.shared);
        const b = self.x.e.burst;
        return .{
            .window_costs = lone,
            .window_costs_lone = lone.len > 0,
            .shared_costs = shared,
            .copy_drafts = b.copy_drafts,
            // Wide copy-burst escalates 32->64->128->256 beyond lone_costs' 1..8 table, so skip the narrow lone_copy guard when burst is active.
            .copy_guard = b.copy_drafts and !b.copy_burst,
            .copy_match = b.copy_match,
            .exact_width = @intCast(b.max_rows),
            .first_copy_rows = @intCast(b.first_rows),
            .gpu_tokens = false,
            .speculate = false,
            .speculate_early = false,
            .drafts = 0,
            .plain_share = true, // one-row windows of several streams share a forward
            .hidden_rows = true,
            .batch_rows = @intCast(self.x.e.maxBatchRows()),
            .max_streams = engine.max_shared,
        };
    }

    fn of(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    fn take(self: *Lanes, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    fn taken(self: *const Lanes, slot: usize) bool {
        var it = self.lanes.valueIterator();
        while (it.next()) |l| if (l.slot == slot) return true;
        return false;
    }

    /// A free slot: the kept state's when slot-bound and free, else the free one holding the fewest slot-bound states.
    fn pick(self: *const Lanes, s: *const lanes.Stream) !u32 {
        if (s.reuse.saved) |saved| {
            const k: *const follow.Kept = @ptrCast(@alignCast(saved));
            if (self.x.e.states.where(k.id)) |w| if (!w.detached and !self.taken(w.slot)) return @intCast(w.slot);
        }
        var best: ?u32 = null;
        var held: usize = std.math.maxInt(usize);
        for (0..self.x.e.slotCount()) |i| {
            if (self.taken(i)) continue;
            const n = self.x.e.states.on(i);
            if (n < held) {
                held = n;
                best = @intCast(i);
            }
        }
        return best orelse error.NoFreeSlot;
    }

    /// The stream's slot bound.
    fn bind(self: *Lanes, s: *const lanes.Stream) !*Lane {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        try self.x.bind(l.slot);
        return l;
    }

    fn cancelled(ptr: ?*anyopaque) bool {
        return @as(*lanes.Stream, @ptrCast(@alignCast(ptr.?))).isCancelled();
    }

    /// A prompt pass begins: the stream's slot claimed and bound; where it resumes (a kept state in this slot).
    fn opening(self: *Lanes, s: *lanes.Stream) !?follow.Kept {
        const ids = s.prompt();
        if (ids.len + s.max_new + self.x.e.maxWindowRows() >= self.x.e.capacity) return error.PromptTooLong;
        if (s.images.len > 0 and self.x.e.vision == null) return error.NoVision;
        const l = try claim(&self.lanes, self.x.e.gpa, s, self);
        l.fill = null;
        l.first = null;
        l.pictures = s.images.len > 0;
        errdefer _ = self.lanes.remove(s);
        try self.x.bind(l.slot);
        try self.x.begin(s.sampling, s.logprobs);
        s.cached = 0;
        const from = if (s.prompt_logprobs != null) null else self.resumeFrom(s, ids.len, l.slot);
        if (l.pictures) {
            // core's cache_images.zig already keys kept states by every image's exact (at, tokens, gh, gw, hash),
            // so image-bearing conversations can resume and keep safely; only encode images past the resumed prefix.
            var pics: [64]image.Prepared = undefined;
            const spans = try pictures.fromRequest(self.x.e.gpa, ids, s.images, &pics);
            defer self.x.e.gpa.free(spans);
            const resume_at: usize = if (from) |r| r.at else 0;
            var need_pics: [64]image.Prepared = undefined;
            var need_spans: [64]vision.Span = undefined;
            var need_n: usize = 0;
            var row: u32 = 0;
            for (pics[0..s.images.len], spans) |p, sp| {
                if (@as(usize, sp.at) + sp.n <= resume_at) continue;
                need_pics[need_n] = p;
                need_spans[need_n] = .{ .at = sp.at, .n = sp.n, .row = row };
                row += sp.n;
                need_n += 1;
            }
            if (need_n > 0) try self.x.images(need_pics[0..need_n], need_spans[0..need_n]);
        }
        return from;
    }

    /// The stream's kept state, where its pass starts (detached CoW states restore on any free slot).
    fn resumeFrom(self: *Lanes, s: *lanes.Stream, len: usize, slot: u32) ?follow.Kept {
        const saved = s.reuse.saved orelse return null;
        const k: *const follow.Kept = @ptrCast(@alignCast(saved));
        const w = self.x.e.states.where(k.id);
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len or w == null or (!w.?.detached and w.?.slot != slot)) {
            s.reuse_failed = true;
            s.reuse_error = if (k.at == 0 or k.at >= len)
                error.SnapshotNotPrefix
            else if (k.at != s.reuse.at)
                error.SnapshotOutOfStep
            else if (w != null and !w.?.detached and w.?.slot != slot)
                error.SnapshotElsewhere
            else
                error.SnapshotStale;
            return null;
        }
        s.cached = k.at;
        return k.*;
    }

    /// The prompt pass stands at `at` (a chunk start): the store keeps the state there when it marked it.
    fn mark(s: *lanes.Stream, at: usize) void {
        if (at == 0) return;
        const hook = s.reuse.hook orelse return;
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(at)) == null) return;
        hook.at(hook.ptr, s, @intCast(at));
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        return of(ptr).prefillWith(s, null);
    }

    /// The prompt pass whole, `sink` taking each chunk's tapped rows as the chunk is made (Drafted's prefill).
    fn prefillFeaturesFn(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) anyerror!void {
        try validTaps(taps);
        return of(ptr).prefillWith(s, sink);
    }

    fn prefillWith(self: *Lanes, s: *lanes.Stream, sink: ?be.FeatureSink) anyerror!void {
        // Check cancel/yield before claiming a slot or waking sleeping TP followers.
        if (s.isCancelled()) return error.Cancelled;
        if (s.yields()) return error.Yielded;
        const from = try self.opening(s);
        var at: usize = if (from) |r| r.at else 0;
        var resume_id: ?u64 = if (from) |r| r.id else null;
        var progressed = false;
        var rows: usize = engine.prompt_rows;
        while (true) : (at += rows) {
            // Rank 0 decides cancel/yield BEFORE broadcasting Kind.chunk so all TP ranks stay in exact lockstep.
            if (s.isCancelled()) {
                if (progressed) s.keepInterruptedPrefill(@intCast(at));
                if (!progressed) s.cached = 0;
                return error.Cancelled;
            }
            if (s.yields()) {
                if (progressed) s.keepInterruptedPrefill(@intCast(at));
                if (!progressed) s.cached = 0;
                return error.Yielded;
            }
            if (resume_id == null) mark(s, at);
            rows = self.passRows(s, at);
            const done = self.x.chunk(s.prompt(), at, rows, resume_id, .{ .ptr = s, .check = cancelled }) catch |err| {
                if (err == error.Cancelled) {
                    if (progressed) s.keepInterruptedPrefill(@intCast(at));
                    if (!progressed) s.cached = 0;
                }
                return err;
            };
            progressed = true;
            s.fill_at.store(@intCast(@min(s.prompt().len, at + rows)), .monotonic);
            if (sink) |k| {
                const end = @min(s.prompt().len, at + rows);
                try k.take(k.ptr, s, try self.featuresOf(s, at, @intCast(end - at)), at);
            }
            if (done) |first| {
                self.lanes.getPtr(s).?.first = self.take(first);
                return;
            }
            resume_id = null;
        }
    }

    /// One chunk of the stream's prompt pass (other rounds run between); true once the first token is drawn.
    /// When other streams are live decoding (`conc > 1`), caps the chunk to `interactive_chunk` (default 2048) while
    /// keeping `conc == 1` solo prefills at full `pass_rows`.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, max_rows_cap: u32) anyerror!bool {
        const self = of(ptr);
        const going: ?usize = if (self.lanes.getPtr(s)) |l| l.fill else null;
        const from = if (going == null) try self.opening(s) else null;
        const l = self.lanes.getPtr(s).?;
        if (going != null) try self.x.bind(l.slot);
        const at = going orelse if (from) |r| r.at else 0;
        errdefer l.fill = null;
        if (from == null) mark(s, at);
        const limit = effectiveChunkLimit(self.x.e.pass_rows, self.x.e.interactive_chunk, self.othersDecode(s), max_rows_cap);
        const rows = self.passRowsWith(s, at, limit);
        const done = try self.x.chunk(s.prompt(), at, rows, if (from) |r| r.id else null, .{ .ptr = s, .check = cancelled });
        s.fill_at.store(@intCast(@min(s.prompt().len, at + rows)), .monotonic);
        if (done) |first| {
            l.first = self.take(first);
            l.fill = null;
            return true;
        }
        l.fill = at + rows;
        return false;
    }

/// Boundary separating the exact short-prompt tier (`< 128` uncached rows/stream, 0-ULP row-invariant)
/// from the long-prompt MXFP8/FP8 tier (`>= 128` uncached rows/stream).
/// Streams in the same tier batch cleanly in `prefill_many` up to `pass_rows`; mixed short + long batches are
/// rejected so neither tier crosses a numerical boundary vs solo `prefillChunk` (`conc=1 == conc=N` 0-ULP).
pub const prefill_many_min_rows: usize = @import("experts.zig").prompt_from;

/// Pure eligibility check for `prefill_many`: >= 2 streams, all in the same tier (either all `< 128` rows
/// for exact-mode batching or all `>= 128` rows for prompt-tier batching), and total uncached rows <= `pass_rows`.
pub fn prefillManyEligible(deltas: []const usize, pass_rows: usize) bool {
    if (deltas.len < 2 or deltas.len > engine.max_shared) return false;
    const first = deltas[0];
    if (first == 0) return false;
    const all_short = first < prefill_many_min_rows;
    var total: usize = 0;
    for (deltas) |d| {
        if (d == 0) return false;
        if ((d < prefill_many_min_rows) != all_short) return false;
        total += d;
        if (total > pass_rows) return false;
    }
    return true;
}

    /// Several prompts or resumed warm-turns in one Forward.stage pass (up to `pass_rows` total uncached tokens).
    /// Returns `false` with zero side effects if any stream is ineligible or the resolved delta exceeds `pass_rows`.
    fn prefillManyFn(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
        const self = of(ptr);
        if (!self.x.e.prefill_many_on) return false;
        if (ss.len < 2 or ss.len > engine.max_shared) return false;
        const max_win = self.x.e.maxWindowRows();
        for (ss, 0..) |s, i| {
            if (s.images.len > 0 or s.prompt_logprobs != null or s.isCancelled() or s.yields()) return false;
            const len = s.prompt().len;
            if (len == 0 or len + s.max_new + max_win >= self.x.e.capacity) return false;
            if (self.lanes.contains(s)) return false;
            for (ss[0..i]) |prev| if (prev == s) return false;
        }
        var claimed: usize = 0;
        var slots: [engine.max_shared]u32 = undefined;
        var resumed: [engine.max_shared]?follow.Kept = undefined;
        var deltas: [engine.max_shared]usize = undefined;
        var saved_reuse_failed: [engine.max_shared]bool = undefined;
        var saved_reuse_error: [engine.max_shared]?anyerror = undefined;
        var committed = false;
        defer if (!committed) {
            for (ss[0..claimed], 0..) |s, i| {
                _ = self.lanes.remove(s);
                s.cached = 0;
                s.reuse_failed = saved_reuse_failed[i];
                s.reuse_error = saved_reuse_error[i];
            }
        };
        for (ss, 0..) |s, i| {
            saved_reuse_failed[i] = s.reuse_failed;
            saved_reuse_error[i] = s.reuse_error;
            const l = claim(&self.lanes, self.x.e.gpa, s, self) catch |err| switch (err) {
                error.NoFreeSlot => return false,
                else => return err,
            };
            l.* = .{ .slot = l.slot };
            slots[i] = l.slot;
            claimed += 1;
            s.cached = 0;
            resumed[i] = self.resumeFrom(s, s.prompt().len, l.slot);
            const start: usize = if (resumed[i]) |r| r.at else 0;
            if (start >= s.prompt().len) return false;
            deltas[i] = s.prompt().len - start;
        }
        if (!prefillManyEligible(deltas[0..ss.len], self.x.e.pass_rows)) return false;
        var parts: [engine.max_shared]engine.PromptPart = undefined;
        var firsts: [engine.max_shared]u32 = undefined;
        for (ss, 0..) |s, i| {
            try self.x.bind(slots[i]);
            try self.x.begin(s.sampling, s.logprobs);
            const start: usize = if (resumed[i]) |r| r.at else 0;
            const from_id: u64 = if (resumed[i]) |r| r.id else 0;
            parts[i] = .{
                .slot = slots[i],
                .ids = s.prompt()[start..],
                .start = start,
                .total_len = s.prompt().len,
                .from = from_id,
                .first = &firsts[i],
            };
        }
        try self.x.prefillMany(parts[0..ss.len]);
        committed = true;
        for (ss, 0..) |s, i| {
            s.fill_at.store(@intCast(s.prompt().len), .monotonic);
            self.lanes.getPtr(s).?.first = self.take(firsts[i]);
            try self.x.bind(slots[i]);
            mark(s, s.prompt().len);
        }
        return true;
    }

    /// One chunk of `s`'s prompt pass co-batched with live decode windows `windows` in one `Forward.stage` call.
    /// Returns `error.PiggybackRefused` before mutating state if the combination cannot be co-batched safely
    /// (including wide copy-burst windows > `max_rows = 8`, which run cleanly via `verifyShared`).
    fn prefillWithVerifyFn(ptr: *anyopaque, s: *lanes.Stream, max_rows_cap: u32, windows: []const be.Window, out: []be.Verified) anyerror!bool {
        const self = of(ptr);
        if (!self.x.e.piggyback_on) return error.PiggybackRefused;
        if (windows.len == 0 or windows.len > engine.max_shared) return error.PiggybackRefused;
        if (s.images.len > 0 or s.prompt_logprobs != null) return error.PiggybackRefused;

        var parts: [engine.max_shared]engine.Part = undefined;
        var ids: [engine.max_shared][max_rows]u32 = undefined;
        var sampled: [engine.max_shared][max_rows]u32 = undefined;
        var decode_rows: usize = 0;
        for (windows, 0..) |w, k| {
            if (w.parents != null or w.masks.len > 0 or w.held > 0) return error.PiggybackRefused;
            if (w.stream == s) return error.PiggybackRefused;
            const dl = self.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            const rows = w.rows();
            if (rows == 0 or rows > max_rows or decode_rows + rows > engine.shared_rows) return error.PiggybackRefused;
            const pos = self.x.e.st.?.pos[dl.slot];
            for (w.positions, 0..) |p, r| if (p != pos + 1 + r) return error.PositionMismatch;
            ids[k][0] = w.pending;
            @memcpy(ids[k][1..rows], w.tokens);
            parts[k] = .{ .slot = dl.slot, .ids = ids[k][0..rows], .out = sampled[k][0..rows], .lp_out = out[k].rows };
            decode_rows += rows;
        }

        const budget = effectiveChunkLimit(self.x.e.pass_rows, self.x.e.interactive_chunk, true, max_rows_cap);
        if (budget <= decode_rows) return error.PiggybackRefused;
        const pf_cap = budget - decode_rows;
        if (s.isCancelled()) return error.Cancelled;

        const going: ?usize = if (self.lanes.getPtr(s)) |l| l.fill else null;
        const from = if (going == null) try self.opening(s) else null;
        const l = self.lanes.getPtr(s).?;
        if (going != null) try self.x.bind(l.slot);
        const at = going orelse if (from) |r| r.at else 0;
        errdefer l.fill = null;
        if (from == null) mark(s, at);

        const pf_rows = self.passRowsWith(s, at, pf_cap);
        const end = @min(s.prompt().len, at + pf_rows);
        if (end <= at) return error.PiggybackRefused;

        const done = try self.x.prefillWithVerify(l.slot, s.prompt()[at..end], at, s.prompt().len, if (from) |r| r.id else 0, parts[0..windows.len]);
        if (windows.len > 1) self.shared += 1;
        for (out[0..windows.len], parts[0..windows.len]) |*o, p| {
            @memcpy(o.sampled[0..p.ids.len], p.out);
            const d = p.ids.len - 1;
            if (o.drafts.len >= d) @memcpy(o.drafts[0..d], p.ids[1..]);
        }
        s.fill_at.store(@intCast(end), .monotonic);
        if (done) |first| {
            l.first = self.take(first);
            l.fill = null;
            return true;
        }
        l.fill = end;
        return false;
    }

    /// Whether another stream currently holds an active decode lane (`fill == null`).
    fn othersDecode(self: *const Lanes, s: *const lanes.Stream) bool {
        var it = self.lanes.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.* == s) continue;
            if (kv.value_ptr.fill == null) return true;
        }
        return false;
    }

    /// The rows the pass at `at` takes: two grid steps (TF_INKLING2_PROMPT_ROWS=4096) unless the cache marked the
    /// state between them, which only a pass that ends there can keep (mark runs at each pass's start).
    fn passRows(self: *const Lanes, s: *const lanes.Stream, at: usize) usize {
        return self.passRowsWith(s, at, self.x.e.pass_rows);
    }

    fn passRowsWith(self: *const Lanes, s: *const lanes.Stream, at: usize, limit: usize) usize {
        const marks: []const u32 = if (s.reuse.hook != null) s.reuse.marks else &.{};
        if (self.x.e.tail_merge) return engine.tailAt(limit, at, marks, s.prompt_len);
        return engine.passAt(limit, at, marks);
    }

    fn cancelPrefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
        const self = of(ptr);
        const l = self.lanes.getPtr(s) orelse return;
        if (l.fill) |at| if (at > 0) {
            if (self.x.bind(l.slot)) |_| {
                if (self.x.e.pos() == at) s.keepInterruptedPrefill(@intCast(at));
            } else |_| {}
        };
        l.fill = null;
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        if (position != s.prompt_len) return error.PositionMismatch;
        const l = of(ptr).lanes.getPtr(s) orelse return error.UnknownStream;
        return l.first orelse error.NoFirstToken;
    }

    fn firstRowFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!lanes.LogprobRow {
        const self = of(ptr);
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        return self.x.e.firstLogprob(l.slot) orelse error.NoFirstToken;
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        _ = ptr;
        _ = s;
        _ = feed;
        _ = position;
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const self = of(ptr);
        if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
        return self.drawn[handle % ring];
    }

    /// A round's windows in one forward (Engine.verifyShared), one stream or several (up to maxBatchRows).
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = of(ptr);
        if (windows.len > engine.max_shared) return error.WindowTooWide;
        const max_win = self.x.e.maxWindowRows();
        const max_batch = self.x.e.maxBatchRows();
        var parts: [engine.max_shared]engine.Part = undefined;
        var ids_buf: [engine.max_decode_rows]u32 = undefined;
        var sampled_buf: [engine.max_decode_rows]u32 = undefined;
        var row0: usize = 0;
        for (windows, 0..) |w, k| {
            if (w.parents != null) return error.TreesNotBuilt;
            if (w.masks.len > 0) return error.Inkling2NoGrammar;
            const l = try self.bind(w.stream);
            if (w.held > 0) return error.NoHeldDrafts; // drafts reach this target as host tokens (Drafted)
            const rows = w.rows();
            if (rows > max_win or row0 + rows > max_batch) return error.WindowTooWide;
            const pos = self.x.e.pos();
            for (w.positions, 0..) |p, r| if (p != pos + 1 + r) return error.PositionMismatch;
            ids_buf[row0] = w.pending;
            @memcpy(ids_buf[row0 + 1 ..][0 .. rows - 1], w.tokens);
            parts[k] = .{ .slot = l.slot, .ids = ids_buf[row0..][0..rows], .out = sampled_buf[row0..][0..rows], .lp_out = out[k].rows };
            row0 += rows;
        }
        const t0: ?u64 = if (trace()) clockNs() else null;
        try self.x.verifyShared(parts[0..windows.len]);
        if (t0) |t| {
            var total: usize = 0;
            for (parts[0..windows.len]) |p| total += p.ids.len;
            const ns = clockNs() - t;
            std.log.info("verify rows={d} streams={d} ms={d:.3}", .{ total, windows.len, @as(f64, @floatFromInt(ns)) / 1e6 });
        }
        if (windows.len > 1) self.shared += 1;
        for (out[0..windows.len], parts[0..windows.len]) |*o, p| {
            @memcpy(o.sampled[0..p.ids.len], p.out);
            // the drafts this forward verified: the round reads a held window's drafts back from here (win.tokens)
            const d = p.ids.len - 1;
            if (o.drafts.len >= d) @memcpy(o.drafts[0..d], p.ids[1..]);
        }
    }

    /// Each window keeps a prefix of its rows; a cut one rolls back on every rank (its length and conv states).
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const self = of(ptr);
        var cuts: [engine.max_shared][2]u32 = undefined;
        var n: usize = 0;
        for (windows, paths) |w, path| {
            const l = self.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            const rows = w.rows();
            if (path.len == 0 or path.len > rows) return error.Inkling2KeepPath;
            for (path, 0..) |r, i| if (r != i) return error.TreesNotBuilt;
            if (path.len == rows) continue;
            if (n == cuts.len) return error.WindowTooWide;
            cuts[n] = .{ l.slot, @intCast(path.len) };
            n += 1;
        }
        try self.x.keep(cuts[0..n]);
    }

    /// DSpark's taps only (forward.tap_layers): seven layer inputs and the final normed row.
    fn validTaps(taps: []const u32) !void {
        if (!std.mem.eql(u32, taps, &fw.tap_layers)) return error.UnsupportedInkling2Taps;
    }

    /// From now on rank 0 taps its rows for the drafter (before any stream opens).
    fn prepareFeaturesFn(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const self = of(ptr);
        try validTaps(taps);
        if (self.lanes.count() != 0) return error.TapsAfterStreams;
        try self.x.e.prepareTaps();
    }

    fn featuresFn(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        try validTaps(taps);
        return of(ptr).featuresOf(s, start, count);
    }

    /// Cache rows [start, start + count) of the stream's taps on the device (Engine.features says which it holds).
    fn featuresOf(self: *Lanes, s: *lanes.Stream, start: u64, count: u32) !be.Features {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        const rb = fw.tapRowBytes(&self.x.e.c);
        var f: be.Features = .{ .buffer = 0, .rows = count, .row_bytes = @intCast(rb), .space = .device, .dtype = .bf16 };
        if (count == 0) return f;
        f.buffer = try self.x.e.features(l.slot, start, count);
        return f;
    }

    /// No drafter runs here: rounds hold no drafts.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        _ = ptr;
        if (requests.len > 0) return error.NoDraftHead;
    }

    /// The stream left the rounds: its slot is free (its rows stay for the states kept there).
    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = of(ptr);
        const kv = self.lanes.fetchRemove(s) orelse return;
        self.x.release(kv.value.slot) catch |err| std.log.err("releasing slot {d}: {s}", .{ kv.value.slot, @errorName(err) });
        if (self.lanes.count() == 0) self.x.idle() catch |err| std.log.err("the other ranks' idle step: {s}", .{@errorName(err)});
    }
};

test "lanes: a new stream's slot is chosen before its entry exists, and a failed choice leaves no entry" {
    const gpa = std.testing.allocator;
    var map: Map = .empty;
    defer map.deinit(gpa);
    var streams: [3]lanes.Stream = undefined;
    const Chooser = struct {
        map: *const Map,
        next: u32 = 0,
        full: bool = false,
        fn pick(c: *@This(), _: *const lanes.Stream) !u32 {
            if (c.full) return error.NoFreeSlot;
            var it = c.map.valueIterator(); // every entry the scan meets holds a slot already chosen
            while (it.next()) |l| try std.testing.expect(l.slot < c.next);
            c.next += 1;
            return c.next - 1;
        }
    };
    var ch: Chooser = .{ .map = &map };
    try std.testing.expectEqual(@as(u32, 0), (try claim(&map, gpa, &streams[0], &ch)).slot);
    try std.testing.expectEqual(@as(u32, 1), (try claim(&map, gpa, &streams[1], &ch)).slot);
    try std.testing.expectEqual(@as(u32, 0), (try claim(&map, gpa, &streams[0], &ch)).slot);
    ch.full = true;
    try std.testing.expectError(error.NoFreeSlot, claim(&map, gpa, &streams[2], &ch));
    try std.testing.expectEqual(@as(u32, 2), map.count());
    try std.testing.expect(map.get(&streams[2]) == null);
}

test "lanes: detached CoW snapshot resumes on any free slot without SnapshotElsewhere while legacy slot-bound rejects busy slot" {
    const gpa = std.testing.allocator;
    var drv: @import("cuda").Driver = undefined;
    const Fake = struct {
        fn free(_: @import("cuda").abi.DevicePtr) callconv(.c) @import("cuda").abi.Result {
            return 0;
        }
    };
    drv.api.cuMemFree_v2 = Fake.free;

    var e: engine.Engine = undefined;
    e.gpa = gpa;
    e.seqs = try gpa.alloc(@TypeOf(e.seqs[0]), 2);
    defer gpa.free(e.seqs);
    e.states = .{ .gpa = gpa };
    defer e.states.deinit();

    const buf_det: @import("cuda").DeviceBuffer = .{ .d = &drv, .ptr = 0x1000, .len = 64 };
    const buf_leg: @import("cuda").DeviceBuffer = .{ .d = &drv, .ptr = 0x2000, .len = 64 };
    try e.states.map.put(gpa, 1, .{ .slot = 0, .at = 4096, .buf = buf_det, .detached = true });
    try e.states.map.put(gpa, 2, .{ .slot = 0, .at = 4096, .buf = buf_leg, .detached = false });

    var lns: Lanes = .{ .x = .{ .e = &e, .link = null } };
    defer lns.deinit();

    var prompt: [4200]u32 = @splat(7);
    // Occupy slot 0 with an active stream s0.
    var s0 = try lanes.Stream.init(gpa, .{ .id = "s0", .prompt = &prompt, .max_new = 4 });
    defer s0.deinit(gpa);
    try lns.lanes.put(gpa, &s0, .{ .slot = 0 });

    // s1 targets detached snapshot 1 (origin slot 0 is busy): picks slot 1 and resumes cleanly!
    var k1: follow.Kept = .{ .id = 1, .at = 4096 };
    var s1 = try lanes.Stream.init(gpa, .{ .id = "s1", .prompt = &prompt, .max_new = 4, .reuse = .{ .saved = &k1, .at = 4096 } });
    defer s1.deinit(gpa);
    const slot_det = try lns.pick(&s1);
    try std.testing.expectEqual(@as(u32, 1), slot_det);
    const got_det = lns.resumeFrom(&s1, prompt.len, slot_det);
    try std.testing.expect(got_det != null);
    try std.testing.expectEqual(@as(u64, 1), got_det.?.id);
    try std.testing.expect(!s1.reuse_failed);
    try std.testing.expectEqual(@as(usize, 4096), s1.cached);

    // s2 targets legacy slot-bound snapshot 2 (origin slot 0 is busy): picks slot 1, reports SnapshotElsewhere.
    var k2: follow.Kept = .{ .id = 2, .at = 4096 };
    var s2 = try lanes.Stream.init(gpa, .{ .id = "s2", .prompt = &prompt, .max_new = 4, .reuse = .{ .saved = &k2, .at = 4096 } });
    defer s2.deinit(gpa);
    const slot_leg = try lns.pick(&s2);
    try std.testing.expectEqual(@as(u32, 1), slot_leg);
    const got_leg = lns.resumeFrom(&s2, prompt.len, slot_leg);
    try std.testing.expect(got_leg == null);
    try std.testing.expect(s2.reuse_failed);
    try std.testing.expectEqual(@as(?anyerror, error.SnapshotElsewhere), s2.reuse_error);
}

test "lanes: prefillManyEligible packs homogeneous <128 exact batches and >=128 prompt batches while rejecting mixed" {
    // Homogeneous <128-row short prompts batch cleanly in exact_mode (0-ULP conc=1 == conc=N).
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 26, 30 }, 4096));
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 26, 30, 35, 30 }, 4096));
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 56, 30, 35, 30 }, 4096));
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 55, 55, 55, 55, 55, 55, 55, 55 }, 4096));
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 127, 127 }, 4096));
    // Mixed short + long must still reject so neither tier crosses numerical boundaries.
    try std.testing.expect(!Lanes.prefillManyEligible(&.{ 56, 500 }, 4096));
    try std.testing.expect(!Lanes.prefillManyEligible(&.{ 127, 128 }, 4096));
    // Zero-row, single item, or over budget rejected.
    try std.testing.expect(!Lanes.prefillManyEligible(&.{ 0, 30 }, 4096));
    try std.testing.expect(!Lanes.prefillManyEligible(&.{500}, 4096));
    try std.testing.expect(!Lanes.prefillManyEligible(&.{ 2048, 2049 }, 4096));
    // Warm turns >= 128 rows each pack cleanly up to pass_rows.
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 128, 128 }, 4096));
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 500, 500, 500, 500 }, 4096));
    try std.testing.expect(Lanes.prefillManyEligible(&.{ 1024, 1024, 1024, 1024 }, 4096));
}

test "lanes: effectiveChunkLimit keeps solo conc=1 at full pass_rows and bounds conc>1 to interactive_chunk" {
    try std.testing.expectEqual(@as(usize, 4096), effectiveChunkLimit(4096, 2048, false, 0));
    try std.testing.expectEqual(@as(usize, 2048), effectiveChunkLimit(4096, 2048, true, 0));
    try std.testing.expectEqual(@as(usize, 512), effectiveChunkLimit(4096, 2048, true, 512));
    try std.testing.expectEqual(@as(usize, 1024), effectiveChunkLimit(4096, 2048, false, 1024));
    try std.testing.expectEqual(@as(usize, 2048), effectiveChunkLimit(2048, 4096, true, 0));
}

test "lanes: combined backend vtable exposes 0099 first_row + Lever 5 prefill_many + conditional piggyback + Lever 4 facts" {
    var e: engine.Engine = undefined;
    e.pass_rows = 4096;
    e.prefill_many_on = true;
    e.piggyback_on = false;
    e.burst = engine.resolveBurstConfig(false, true, null, null, null);
    var lns: Lanes = .{ .x = .{ .e = &e, .link = null } };
    const b0 = lns.backend();
    try std.testing.expect(b0.vtable.first_row != null);
    try std.testing.expect(b0.vtable.prefill_many != null);
    try std.testing.expect(b0.vtable.many_resumes);
    try std.testing.expectEqual(@as(u32, 4096), b0.vtable.many_rows);
    try std.testing.expectEqual(@as(u32, 4096), b0.vtable.many_budget);
    try std.testing.expect(b0.vtable.prefill_with_verify == null);
    const mf = lns.facts();
    try std.testing.expectEqual(@as(u32, 256), mf.exact_width);
    try std.testing.expectEqual(@as(u32, 32), mf.first_copy_rows);
    try std.testing.expectEqual(@as(u32, 256), mf.batch_rows);

    e.piggyback_on = true;
    const b1 = lns.backend();
    try std.testing.expect(b1.vtable.first_row != null);
    try std.testing.expect(b1.vtable.prefill_with_verify != null);
}

/// TF_INKLING2_VERIFY_TRACE=1: rank 0 logs each verify forward's rows, streams and wall ms (through its sampled rows).
pub fn trace() bool {
    const S = struct {
        var on: ?bool = null;
    };
    if (S.on == null) S.on = @import("sys").environment.read(bool, "TF_INKLING2_VERIFY_TRACE", false) catch false;
    return S.on.?;
}

pub fn clockNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * 1_000_000_000 + @as(u64, @intCast(t.nsec));
}

/// The depth rule's forward costs, measured on this cluster and given as "rows:ms,rows:ms,..." (recipe config):
/// TF_INKLING2_LONE_COSTS a lone stream's window by its rows, TF_INKLING2_SHARED_COSTS a shared forward by its total
/// rows. Unset: none, so the rule prices rows from its own rounds alone.
const costs = struct {
    var lone: [64]lanes.config.Cost = undefined;
    var shared: [64]lanes.config.Cost = undefined;

    fn read(comptime name: [:0]const u8, out: *[64]lanes.config.Cost) []const lanes.config.Cost {
        const raw = std.c.getenv(name) orelse return &.{};
        const text = std.mem.span(raw);
        var n: usize = 0;
        var it = std.mem.tokenizeAny(u8, text, ", ");
        while (it.next()) |pair| {
            const colon = std.mem.indexOfScalar(u8, pair, ':') orelse return bad(name, text);
            const w = std.fmt.parseInt(u32, pair[0..colon], 10) catch return bad(name, text);
            const ms = std.fmt.parseFloat(f64, pair[colon + 1 ..]) catch return bad(name, text);
            if (w == 0 or !(ms > 0) or n == out.len) return bad(name, text);
            out[n] = .{ .width = w, .ms = ms };
            n += 1;
        }
        return out[0..n];
    }

    fn bad(name: []const u8, text: []const u8) []const lanes.config.Cost {
        std.log.warn("inkling2: {s}={s} is not rows:ms pairs; ignored", .{ name, text });
        return &.{};
    }
};
