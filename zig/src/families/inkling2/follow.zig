//! TP over processes: rank 0's Leader sends each step (a header, then ids) by NCCL first; the other ranks `follow`.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine.zig");
const ops = @import("ops.zig");
const sampler = @import("sampler.zig");
const Engine = engine.Engine;
const image = @import("image.zig");
const vision = @import("vision.zig");
const pictures = @import("pictures.zig");
const dspark = @import("dspark.zig");

/// draft: a split DSpark drafter's step (TF_INKLING2_DSPARK_TP2; depth: its dspark.Op, a and ids its words).
/// prefill_many: multi-stream batched prefill/warm-turns; mixed: piggybacked decode windows + prefill chunk.
pub const Kind = enum(u32) { begin = 1, chunk, shared, release, idle, end, save, drop, reserve, images, keep, draft, prefill_many, mixed };

/// Extra metadata words a `prefill_many` or `mixed` payload carries beyond `pass_rows` token ids.
pub const batch_meta_max: usize = 6 * engine.max_shared + 16;

/// Decoded item from a `Kind.prefill_many` follower payload (borrows `ids` from the receive buffer).
pub const DecodedPromptPart = struct {
    slot: u32,
    start: u32,
    total_len: u32,
    from: u64,
    ids: []const u32,
};

/// Decoded decode-window item from a `Kind.mixed` follower payload.
pub const DecodedMixPart = struct {
    slot: u32,
    ids: []const u32,
};

/// Decoded `Kind.mixed` payload: the prefill chunk plus the piggybacked decode windows.
pub const DecodedMixed = struct {
    pf_slot: u32,
    pf_start: u32,
    pf_ids: []const u32,
    parts: []const DecodedMixPart,
};

/// Encode `parts` for `Kind.prefill_many`: 6 metadata words per part (slot, start, len, total_len, from_lo, from_hi)
/// followed by all uncached token ids back to back. Pure host function for unit testing and TP2/TP4 RPC.
pub fn encodePrefillMany(parts: []const engine.PromptPart, out: []u32) ![]const u32 {
    if (parts.len == 0 or parts.len > engine.max_shared) return error.WindowTooWide;
    const meta = 6 * parts.len;
    if (meta > out.len) return error.TooManyIds;
    var at = meta;
    for (parts, 0..) |p, i| {
        if (p.ids.len == 0 or p.start + p.ids.len != p.total_len) return error.BadChunk;
        for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
        if (at + p.ids.len > out.len) return error.TooManyIds;
        out[6 * i + 0] = p.slot;
        out[6 * i + 1] = @intCast(p.start);
        out[6 * i + 2] = @intCast(p.ids.len);
        out[6 * i + 3] = @intCast(p.total_len);
        out[6 * i + 4] = @truncate(p.from);
        out[6 * i + 5] = @truncate(p.from >> 32);
        @memcpy(out[at..][0..p.ids.len], p.ids);
        at += p.ids.len;
    }
    return out[0..at];
}

/// Decode a `Kind.prefill_many` payload into `out[0..k]`.
pub fn decodePrefillMany(k: usize, words: []const u32, out: []DecodedPromptPart) ![]const DecodedPromptPart {
    if (k == 0 or k > engine.max_shared or k > out.len or words.len < 6 * k) return error.BadStep;
    var at = 6 * k;
    for (0..k) |i| {
        const slot = words[6 * i + 0];
        const start = words[6 * i + 1];
        const len = words[6 * i + 2];
        const total_len = words[6 * i + 3];
        const from = @as(u64, words[6 * i + 4]) | (@as(u64, words[6 * i + 5]) << 32);
        if (len == 0 or @as(u64, start) + len != total_len or at + len > words.len) return error.BadStep;
        for (out[0..i]) |q| if (q.slot == slot) return error.BadStep;
        out[i] = .{ .slot = slot, .start = start, .total_len = total_len, .from = from, .ids = words[at..][0..len] };
        at += len;
    }
    if (at != words.len) return error.BadStep;
    return out[0..k];
}

/// Encode a `Kind.mixed` payload: `[pf_slot, pf_start, pf_len]` followed by `(slot, len)` pairs for each decode part,
/// then decode ids, then prefill chunk ids.
pub fn encodeMixed(pf_slot: u32, pf_start: usize, pf_ids: []const u32, parts: []const engine.Part, out: []u32) ![]const u32 {
    if (parts.len == 0 or parts.len > engine.max_shared) return error.WindowTooWide;
    if (pf_ids.len == 0) return error.BadChunk;
    const meta = 3 + 2 * parts.len;
    if (meta > out.len) return error.TooManyIds;
    out[0] = pf_slot;
    out[1] = @intCast(pf_start);
    out[2] = @intCast(pf_ids.len);
    var at = meta;
    var dec_rows: usize = 0;
    for (parts, 0..) |p, i| {
        if (p.ids.len == 0 or p.ids.len > engine.window_rows or dec_rows + p.ids.len > engine.shared_rows) return error.WindowTooWide;
        if (p.slot == pf_slot) return error.SlotTwice;
        for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
        if (at + p.ids.len > out.len) return error.TooManyIds;
        out[3 + 2 * i] = p.slot;
        out[3 + 2 * i + 1] = @intCast(p.ids.len);
        @memcpy(out[at..][0..p.ids.len], p.ids);
        at += p.ids.len;
        dec_rows += p.ids.len;
    }
    if (at + pf_ids.len > out.len) return error.TooManyIds;
    @memcpy(out[at..][0..pf_ids.len], pf_ids);
    at += pf_ids.len;
    return out[0..at];
}

/// Decode a `Kind.mixed` payload into `out_parts[0..k]` and the prefill chunk slice.
pub fn decodeMixed(k: usize, words: []const u32, out_parts: []DecodedMixPart) !DecodedMixed {
    if (k == 0 or k > engine.max_shared or k > out_parts.len or words.len < 3 + 2 * k) return error.BadStep;
    const pf_slot = words[0];
    const pf_start = words[1];
    const pf_len = words[2];
    if (pf_len == 0) return error.BadStep;
    var at = 3 + 2 * k;
    var dec_rows: usize = 0;
    for (0..k) |i| {
        const slot = words[3 + 2 * i];
        const len = words[3 + 2 * i + 1];
        if (len == 0 or len > engine.window_rows or dec_rows + len > engine.shared_rows or at + len > words.len) return error.BadStep;
        if (slot == pf_slot) return error.BadStep;
        for (out_parts[0..i]) |q| if (q.slot == slot) return error.BadStep;
        out_parts[i] = .{ .slot = slot, .ids = words[at..][0..len] };
        at += len;
        dec_rows += len;
    }
    if (at + pf_len != words.len) return error.BadStep;
    return .{ .pf_slot = pf_slot, .pf_start = pf_start, .pf_ids = words[at..][0..pf_len], .parts = out_parts[0..k] };
}

/// One step as it crosses: 64 bytes, then `n` u32 ids. NCCL waits as long as it takes, so a follower idles safely.
pub const Header = extern struct {
    kind: u32,
    n: u32 = 0, // ids that follow
    depth: u32 = 0, // shared: its parts; chunk: where it starts; keep: its (slot, rows) pairs
    flags: u32 = 0, // begin: bit 0 sampled, bit 1 logprobs enabled, bits 8..15 top_logprobs (0..20)
    a: u64 = 0, // chunk: the prompt's length; save: the state's id; reserve: slots
    seed: u64 = 0, // chunk: a kept state's id to resume from (0: none); save: its position
    temperature: f64 = 0,
    top_p: f64 = 0,
    min_p: f64 = 0,
    top_k: u32 = 0,
    slot: u32 = 0, // the stream's slot the step runs on

    comptime {
        std.debug.assert(@sizeOf(Header) == 64);
    }
};

/// Encode Kind.begin flags: bit 0 = sampled, bit 1 = HTTP logprobs enabled, bits 8..15 = top_logprobs (0..20).
pub fn beginFlags(sampled: bool, logprobs: ?u8) u32 {
    var f: u32 = if (sampled) 1 else 0;
    if (logprobs) |k| {
        f |= 2 | (@as(u32, @min(k, 20)) << 8);
    }
    return f;
}

/// Header.flags bit on `Kind.chunk` / `Kind.prefill_many` signaling rank-0-only drafting (asymmetric `f.taps`),
/// so follower ranks decline `canSpPrefill` in lockstep with rank 0.
pub const sp_taps_asymmetric_flag: u32 = 1;

/// Decode optional HTTP logprobs top-k count from Kind.begin Header.flags.
pub fn decodeBeginLogprobs(flags: u32) ?u8 {
    if (flags & 2 == 0) return null;
    return @intCast(@min((flags >> 8) & 0xff, 20));
}

pub const put_ids = 96 - 16;
pub const envelope_bytes = @sizeOf(Header) + put_ids * 4;
/// Ids carried inline by the host-only RoCE control mailbox (fits 8-stream DSpark hold = 88 words <= 96).
pub const mbox_ids = (cuda.roce.mbox_max_payload - @sizeOf(Header)) / 4;

pub const Link = struct {
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    stream: cuda.Stream,
    buf: cuda.DeviceBuffer, // header, then ids
    ids: []u32, // host copy of the last step's ids
    gpa: std.mem.Allocator,
    fast: ?*cuda.roce.Gather = null, // non-null when RoCE is active: carries <= 384B control envelopes with zero GPU sync
    asleep: bool = false, // rank 0: the other ranks sleep on their lines (cuda.tp_watch) until its next step
    trace: bool = false, // TF_INKLING2_LINK_TRACE: every step sent or received, logged
    envelope: bool = true, // TF_INKLING2_LINK_ENVELOPE: one 384B broadcast for header + <= put_ids ids
    count: u64 = 0, // steps sent or received

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, stream: cuda.Stream, max_ids: usize) !Link {
        const cap_ids = @max(max_ids, put_ids);
        var buf = try cuda.DeviceBuffer.alloc(d, 64 + cap_ids * 4);
        errdefer buf.free();
        const trace = @import("sys").environment.read(bool, "TF_INKLING2_LINK_TRACE", false) catch false;
        const envelope = @import("sys").environment.read(bool, "TF_INKLING2_LINK_ENVELOPE", true) catch true;
        return .{ .lib = lib, .comm = comm, .stream = stream, .buf = buf, .ids = try gpa.alloc(u32, max_ids), .gpa = gpa, .trace = trace, .envelope = envelope };
    }

    pub fn deinit(l: *Link) void {
        l.gpa.free(l.ids);
        l.buf.free();
    }

    fn post(l: *Link, bytes: usize) !void {
        try l.lib.check(l.lib.api.ncclBroadcast(l.buf.ptr, l.buf.ptr, bytes, .u8, 0, l.comm, l.stream.handle), "ncclBroadcast");
    }

    /// Rank 0: the step and its ids to every rank (host-only RoCE control mailbox when active, else NCCL broadcast).
    pub fn send(l: *Link, k: *const ops.Kernels, h: Header, ids: []const u32) !void {
        if (ids.len > l.ids.len) return error.TooManyIds;
        var hh = h;
        hh.n = @intCast(ids.len);
        l.note("send", hh, ids);
        if (l.envelope) if (l.fast) |fast| {
            var env: [cuda.roce.mbox_max_payload]u8 align(8) = undefined;
            @memcpy(env[0..64], std.mem.asBytes(&hh));
            const msg_len: usize = if (ids.len <= mbox_ids) blk: {
                if (ids.len > 0) @memcpy(env[64 .. 64 + ids.len * 4], std.mem.sliceAsBytes(ids));
                break :blk 64 + ids.len * 4;
            } else 64;
            try fast.mboxSend(env[0..msg_len]);
            if (ids.len > mbox_ids) {
                try l.buf.uploadAsync(0, std.mem.asBytes(&hh), l.stream.handle);
                try l.buf.uploadAsync(64, std.mem.sliceAsBytes(ids), l.stream.handle);
                try l.post(64 + ids.len * 4);
                try l.stream.synchronize();
            }
            return;
        };
        if (ids.len <= put_ids) {
            var w: ops.Words = undefined;
            @memcpy(w.w[0..16], std.mem.bytesAsSlice(u32, std.mem.asBytes(&hh)));
            @memcpy(w.w[16..][0..ids.len], ids);
            try ops.putWords(k, l.stream, l.buf.ptr, 16 + ids.len, w);
        } else {
            try l.buf.uploadAsync(0, std.mem.asBytes(&hh), l.stream.handle);
            try l.buf.uploadAsync(64, std.mem.sliceAsBytes(ids), l.stream.handle);
        }
        if (l.envelope) {
            try l.post(envelope_bytes);
            if (ids.len > put_ids) {
                try l.post(64 + ids.len * 4);
                try l.stream.synchronize();
            }
            return;
        }
        try l.post(64);
        if (ids.len > 0) try l.post(64 + ids.len * 4);
        if (ids.len > put_ids) try l.stream.synchronize(); // the host ids' upload is done before they change
    }

    /// Other ranks: the next step and its ids (valid until the next receive).
    pub fn receive(l: *Link) !struct { h: Header, ids: []const u32 } {
        if (l.envelope) if (l.fast) |fast| {
            var env: [cuda.roce.mbox_max_payload]u8 align(8) = undefined;
            const got = try fast.mboxRecv(&env);
            if (got < @sizeOf(Header)) return error.BadStep;
            const h: Header = std.mem.bytesToValue(Header, env[0..64]);
            if (h.n > l.ids.len) return error.TooManyIds;
            if (h.n <= mbox_ids) {
                if (got < 64 + h.n * 4) return error.BadStep;
                if (h.n > 0) @memcpy(std.mem.sliceAsBytes(l.ids[0..h.n]), env[64 .. 64 + h.n * 4]);
            } else {
                try l.post(64 + h.n * 4);
                try l.stream.synchronize();
                try l.buf.download(64, std.mem.sliceAsBytes(l.ids[0..h.n]));
            }
            l.note("recv", h, l.ids[0..h.n]);
            return .{ .h = h, .ids = l.ids[0..h.n] };
        };
        if (l.envelope) {
            try l.post(envelope_bytes);
            try l.stream.synchronize();
            var env: [envelope_bytes]u8 align(8) = undefined;
            try l.buf.download(0, &env);
            const h: Header = std.mem.bytesToValue(Header, env[0..64]);
            if (h.n > l.ids.len) return error.TooManyIds;
            if (h.n <= put_ids) {
                if (h.n > 0) @memcpy(std.mem.sliceAsBytes(l.ids[0..h.n]), env[64 .. 64 + h.n * 4]);
            } else {
                try l.post(64 + h.n * 4);
                try l.stream.synchronize();
                try l.buf.download(64, std.mem.sliceAsBytes(l.ids[0..h.n]));
            }
            l.note("recv", h, l.ids[0..h.n]);
            return .{ .h = h, .ids = l.ids[0..h.n] };
        }
        try l.post(64);
        try l.stream.synchronize();
        var h: Header = undefined;
        try l.buf.download(0, std.mem.asBytes(&h));
        if (h.n > l.ids.len) return error.TooManyIds;
        if (h.n > 0) {
            try l.post(64 + h.n * 4);
            try l.stream.synchronize();
            try l.buf.download(64, std.mem.sliceAsBytes(l.ids[0..h.n]));
        }
        l.note("recv", h, l.ids[0..h.n]);
        return .{ .h = h, .ids = l.ids[0..h.n] };
    }

    fn note(l: *Link, what: []const u8, h: Header, ids: []const u32) void {
        l.count += 1;
        if (!l.trace) return;
        const shown = ids[0..@min(ids.len, 12)];
        std.log.info("link {s} #{d}: kind {d} n {d} depth {d} a {d} slot {d} ids {any}", .{ what, l.count, h.kind, h.n, h.depth, h.a, h.slot, shown });
    }
};

/// A kept prompt state: its id (the same on every rank) and the position it stands at.
pub const Kept = struct { id: u64, at: u32 };

/// Rank 0's engine: every step goes to the other ranks first.
pub const Leader = struct {
    e: *Engine,
    link: ?*Link, // null: one rank
    next_id: u64 = 1,
    dropped: std.ArrayList(u64) = .empty, // ids dropped since the other ranks last heard

    pub fn deinit(x: *Leader) void {
        x.dropped.deinit(x.e.gpa);
    }

    fn send(x: *Leader, h: Header, ids: []const u32) !void {
        const l = x.link orelse return;
        if (h.kind != @backingInt(Kind.drop)) try x.flush();
        var hh = h;
        hh.slot = x.e.slot;
        if (l.asleep) {
            cuda.tp_watch.wake();
            l.asleep = false;
        }
        try l.send(&x.e.m.ops, hh, ids);
    }

    /// States rank 0 dropped since the last step, so the other ranks free theirs too.
    fn flush(x: *Leader) anyerror!void {
        const d = &x.dropped;
        while (d.items.len > 0) {
            const n = @min(d.items.len, put_ids / 2);
            var ids: [put_ids]u32 = undefined;
            for (d.items[0..n], 0..) |id, i| ids[2 * i ..][0..2].* = .{ @truncate(id), @truncate(id >> 32) };
            try x.send(.{ .kind = @backingInt(Kind.drop) }, ids[0 .. 2 * n]);
            d.replaceRangeAssumeCapacity(0, n, &.{});
        }
    }

    /// Every rank's caches for `slots` streams.
    pub fn reserve(x: *Leader, slots: usize) !void {
        try x.send(.{ .kind = @backingInt(Kind.reserve), .a = slots }, &.{});
        try x.e.reserve(slots);
    }

    /// The bound slot's state at `at` kept on every rank under one new id.
    pub fn save(x: *Leader, at: usize) !Kept {
        const id = x.next_id;
        x.next_id += 1; // an id is used once, even when this rank's copy then fails
        if (at == 0 or at != x.e.pos()) return error.BadKeep;
        try x.send(.{ .kind = @backingInt(Kind.save), .a = id, .seed = at }, &.{});
        x.e.keepAs(id, at) catch |err| {
            x.drop(id);
            return err;
        };
        return .{ .id = id, .at = @intCast(at) };
    }

    /// A state rank 0's store let go: freed here now, on the other ranks at the next step.
    pub fn drop(x: *Leader, id: u64) void {
        x.e.dropState(id);
        if (x.link != null) x.dropped.append(x.e.gpa, id) catch {};
    }

    /// No stream is left: the other ranks sleep on their lines until the next step instead of spinning in NCCL.
    pub fn idle(x: *Leader) !void {
        const l = x.link orelse return;
        if (l.asleep or !cuda.tp_watch.open()) return;
        try x.send(.{ .kind = @backingInt(Kind.idle) }, &.{});
        l.asleep = true;
    }

    pub fn bind(x: *Leader, slot: u32) !void {
        try x.e.bind(slot);
    }

    pub fn release(x: *Leader, slot: u32) !void {
        try x.e.bind(slot);
        try x.send(.{ .kind = @backingInt(Kind.release) }, &.{});
        x.e.releaseSlot(slot);
    }

    pub fn begin(x: *Leader, s: ?sampler.Sampling, logprobs: ?u8) !void {
        const c = sampler.check(s);
        var h: Header = .{ .kind = @backingInt(Kind.begin), .flags = beginFlags(c != null, logprobs) };
        if (c) |v| {
            h.seed = v.seed;
            h.temperature = v.temperature;
            h.top_p = v.top_p;
            h.min_p = v.min_p;
            h.top_k = v.top_k;
        }
        try x.send(h, &.{});
        x.e.beginWithLogprobs(c, logprobs);
    }

    /// A prompt pass of up to `rows` rows (engine.passAt) on every rank, kept state `from` restored first; the first
    /// token once it ends the prompt. The other ranks take the pass's rows from its ids.
    pub fn chunk(x: *Leader, ids: []const u32, start: usize, rows: usize, from: ?u64, cancel: ?engine.Cancel) !?u32 {
        if (start >= ids.len or rows == 0 or rows > x.e.pass_rows) return error.BadChunk;
        const part = ids[start..@min(ids.len, start + rows)];
        // rank 0's cancel decides before the step goes out: every rank runs a chunk it is sent
        if (cancel) |c| if (c.check(c.ptr)) return error.Cancelled;
        if (from) |id| {
            const w = x.e.states.where(id) orelse return error.SnapshotStale;
            if (w.at != start or (!w.detached and w.slot != x.e.slot)) return error.BadChunk;
        } else if (start != 0 and start != x.e.pos()) return error.BadChunk;
        try x.send(.{ .kind = @backingInt(Kind.chunk), .depth = @intCast(start), .flags = if (x.e.tapsSymmetric()) 0 else sp_taps_asymmetric_flag, .a = ids.len, .seed = from orelse 0 }, part);
        if (from) |id| try x.e.restoreState(id);
        return x.e.prefillChunk(ids, start, rows);
    }

    /// Several streams' rows in one forward on every rank: parts' slots and rows, then ids.
    pub fn verifyShared(x: *Leader, parts: []const engine.Part) !void {
        if (parts.len == 0 or parts.len > engine.max_shared) return error.WindowTooWide;
        const max_win = x.e.maxWindowRows();
        const max_batch = x.e.maxBatchRows();
        var buf: [2 * engine.max_shared + engine.max_decode_rows]u32 = undefined;
        var n: usize = 2 * parts.len;
        var total_rows: usize = 0;
        for (parts, 0..) |p, i| {
            if (p.ids.len == 0 or p.ids.len > max_win or total_rows + p.ids.len > max_batch or n + p.ids.len > buf.len) return error.WindowTooWide;
            for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
            buf[2 * i] = p.slot;
            buf[2 * i + 1] = @intCast(p.ids.len);
            @memcpy(buf[n..][0..p.ids.len], p.ids);
            n += p.ids.len;
            total_rows += p.ids.len;
        }
        try x.send(.{ .kind = @backingInt(Kind.shared), .depth = @intCast(parts.len) }, buf[0..n]);
        try x.e.verifyShared(parts);
    }

    /// Several prompts or resumed warm-turns in one forward on every rank (up to `pass_rows` total tokens).
    pub fn prefillMany(x: *Leader, parts: []const engine.PromptPart) !void {
        if (parts.len == 0 or parts.len > engine.max_shared) return error.WindowTooWide;
        const max_win = x.e.maxWindowRows();
        var total_ids: usize = 0;
        for (parts, 0..) |p, i| {
            if (p.slot >= x.e.seqs.len) return error.Inkling2NoSlot;
            for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
            if (p.ids.len == 0 or p.start + p.ids.len != p.total_len) return error.BadChunk;
            if (p.total_len + max_win >= x.e.capacity) return error.PromptTooLong;
            if (p.from != 0) {
                const w = x.e.states.where(p.from) orelse return error.SnapshotStale;
                if (w.at != p.start or (!w.detached and w.slot != p.slot)) return error.BadChunk;
            } else if (p.start != 0) return error.BadChunk;
            total_ids += p.ids.len;
        }
        if (total_ids == 0 or total_ids > x.e.pass_rows) return error.BadChunk;
        if (x.link != null) {
            const buf = try x.e.gpa.alloc(u32, 6 * parts.len + total_ids);
            defer x.e.gpa.free(buf);
            const payload = try encodePrefillMany(parts, buf);
            try x.send(.{ .kind = @backingInt(Kind.prefill_many), .depth = @intCast(parts.len), .flags = if (x.e.tapsSymmetric()) 0 else sp_taps_asymmetric_flag }, payload);
        }
        try x.e.prefillMany(parts);
    }

    /// One prompt chunk co-batched with live decode windows on every rank.
    pub fn prefillWithVerify(
        x: *Leader,
        pf_slot: u32,
        pf_ids: []const u32,
        pf_start: usize,
        pf_total: usize,
        pf_from: u64,
        parts: []const engine.Part,
    ) !?u32 {
        if (parts.len == 0 or parts.len > engine.max_shared) return error.WindowTooWide;
        const max_win = x.e.maxWindowRows();
        if (pf_slot >= x.e.seqs.len) return error.Inkling2NoSlot;
        if (pf_ids.len == 0 or pf_start + pf_ids.len > pf_total or pf_total + max_win >= x.e.capacity) return error.BadChunk;
        if (pf_from != 0) {
            const w = x.e.states.where(pf_from) orelse return error.SnapshotStale;
            if (w.at != pf_start or (!w.detached and w.slot != pf_slot)) return error.BadChunk;
        } else if (pf_start != 0 and pf_start != x.e.st.?.pos[pf_slot]) return error.BadChunk;
        var dec_rows: usize = 0;
        for (parts) |p| dec_rows += p.ids.len;
        if (dec_rows + pf_ids.len > x.e.pass_rows) return error.BadChunk;
        if (x.link != null) {
            try x.e.bind(pf_slot);
            const buf = try x.e.gpa.alloc(u32, 3 + 2 * parts.len + dec_rows + pf_ids.len);
            defer x.e.gpa.free(buf);
            const payload = try encodeMixed(pf_slot, pf_start, pf_ids, parts, buf);
            try x.send(.{ .kind = @backingInt(Kind.mixed), .depth = @intCast(parts.len), .a = pf_total, .seed = pf_from }, payload);
        }
        return x.e.prefillWithVerify(pf_slot, pf_ids, pf_start, pf_total, pf_from, parts);
    }

    /// Cut windows of the last shared verify, on every rank: each (slot, rows kept) rolls back (Engine.keepRows).
    pub fn keep(x: *Leader, cuts: []const [2]u32) !void {
        if (cuts.len == 0) return;
        if (cuts.len > engine.max_shared) return error.WindowTooWide;
        var buf: [2 * engine.max_shared]u32 = undefined;
        for (cuts, 0..) |c, i| buf[2 * i ..][0..2].* = c;
        try x.send(.{ .kind = @backingInt(Kind.keep), .depth = @intCast(cuts.len) }, buf[0 .. 2 * cuts.len]);
        for (cuts) |c| try x.e.keepRows(c[0], c[1]);
    }

    /// The bound slot's pictures on every rank: their spans go out first, then rank 0 encodes and sends the rows.
    pub fn images(x: *Leader, pics: []const image.Prepared, spans: []const vision.Span) !void {
        var words: [3 * 64]u32 = undefined;
        _ = try pictures.checkSpans(spans, x.e.vision orelse return error.NoVision);
        try x.send(.{ .kind = @backingInt(Kind.images), .depth = @intCast(spans.len) }, try pictures.toWords(spans, &words));
        try x.e.images(pics, spans);
    }

    pub fn end(x: *Leader) !void {
        try x.send(.{ .kind = @backingInt(Kind.end) }, &.{});
        if (x.link) |l| if (l.envelope) if (l.fast) |fast| try fast.mboxFlush();
    }

    /// A split drafter's step (dspark.Op `op`) on the other ranks, before rank 0 runs its own part.
    pub fn draft(x: *Leader, op: u32, a: u64, ids: []const u32) !void {
        try x.send(.{ .kind = @backingInt(Kind.draft), .depth = op, .a = a }, ids);
    }
};

/// What a following rank keeps past its engine: the target's folder and the group, for a split drafter's part.
pub const Ctx = struct {
    dir: []const u8,
    group: ?*const cuda.tp_group.Group = null,
    drafter: ?*dspark.Drafter = null,

    pub fn deinit(c: *Ctx) void {
        if (c.drafter) |d| d.deinit();
        c.drafter = null;
    }
};

/// Rank 0's drafter step here: open this rank's part (its taps on first), or run its part of a step.
fn draftStep(e: *Engine, ctx: *Ctx, h: Header, ids: []const u32) !void {
    const op = std.enums.fromInt(dspark.Op, h.depth) orelse {
        std.log.err("rank {d}: DSpark step op {d} unknown", .{ e.w.share.rank, h.depth });
        return error.BadStep;
    };
    if (op != .open) {
        const d = ctx.drafter orelse { // rank 0 sends steps only to a part that opened
            std.log.err("rank {d}: DSpark {s} before this rank's part opened", .{ e.w.share.rank, @tagName(op) });
            return error.BadStep;
        };
        return d.step(op, h.a, ids);
    }
    if (ctx.drafter != null or h.a > ids.len * 4) {
        std.log.err("rank {d}: DSpark open ({s}, path {d} bytes in {d} words)", .{ e.w.share.rank, if (ctx.drafter != null) "a second" else "bad path", h.a, ids.len });
        return error.BadStep;
    }
    const group = ctx.group orelse return error.BadStep;
    const sp: dspark.Split = .{ .rank = e.w.share.rank, .world = e.w.share.world, .group = group };
    const path = std.mem.sliceAsBytes(ids)[0..h.a];
    e.prepareTaps() catch |err| {
        std.log.err("rank {d}: DSpark taps: {s}", .{ sp.rank, @errorName(err) });
        return dspark.Drafter.refuse(sp, e);
    };
    // a part that fails tells rank 0 (Drafter.init's agree), which drafts alone instead; this rank goes on following
    ctx.drafter = dspark.Drafter.init(e.gpa, e.io, e, ctx.dir, path, sp) catch |err| blk: {
        std.log.warn("rank {d}: DSpark part of {s} not opened ({s}); rank 0 drafts alone", .{ sp.rank, path, @errorName(err) });
        break :blk null;
    };
    if (ctx.drafter != null) e.bp.dspark_tp2_on = true;
}

/// A rank other than 0 runs rank 0's steps until it ends (rank 0 decides cancels before it sends a step).
pub fn follow(e: *Engine, link: *Link, ctx: *Ctx) !void {
    cuda.tp_watch.sleep(e.io);
    while (true) {
        const step = try link.receive();
        const h = step.h;
        const kind: Kind = @fromBackingInt(@intCast(h.kind));
        if (kind == .begin or kind == .chunk or kind == .save or kind == .images) try e.bind(h.slot);
        switch (kind) {
            .reserve => try e.reserve(@intCast(h.a)),
            .begin => e.beginWithLogprobs(
                if (h.flags & 1 != 0) .{ .seed = h.seed, .temperature = h.temperature, .top_p = h.top_p, .min_p = h.min_p, .top_k = h.top_k } else null,
                decodeBeginLogprobs(h.flags),
            ),
            .chunk => {
                // the prompt's ids past this chunk are not needed here: the chunk's own rows carry its positions
                const ids = try e.gpa.alloc(u32, h.a);
                defer e.gpa.free(ids);
                @memset(ids, 0);
                @memcpy(ids[h.depth..][0..step.ids.len], step.ids);
                if (h.seed != 0) try e.restoreState(h.seed);
                e.taps_symmetric = (h.flags & sp_taps_asymmetric_flag) == 0;
                _ = try e.prefillChunk(ids, h.depth, step.ids.len);
            },
            .shared => {
                const k = h.depth;
                if (k == 0 or k > engine.max_shared or step.ids.len < 2 * k) return error.BadStep;
                const max_win = e.maxWindowRows();
                const max_batch = e.maxBatchRows();
                var parts: [engine.max_shared]engine.Part = undefined;
                var outs: [engine.max_decode_rows]u32 = undefined;
                var at: usize = 2 * k;
                var row: usize = 0;
                for (parts[0..k], 0..) |*p, i| {
                    const n = step.ids[2 * i + 1];
                    if (n == 0 or n > max_win or at + n > step.ids.len or row + n > max_batch or row + n > outs.len) return error.BadStep;
                    p.* = .{ .slot = step.ids[2 * i], .ids = step.ids[at..][0..n], .out = outs[row..][0..n] };
                    at += n;
                    row += n;
                }
                try e.verifyShared(parts[0..k]);
            },
            .images => {
                var spans: [64]vision.Span = undefined;
                try e.images(null, try pictures.fromWords(step.ids, &spans));
            },
            .keep => {
                if (step.ids.len != 2 * @as(usize, h.depth)) return error.BadStep;
                var i: usize = 0;
                while (i + 1 < step.ids.len) : (i += 2) try e.keepRows(step.ids[i], step.ids[i + 1]);
            },
            .release => e.releaseSlot(h.slot),
            .save => try e.keepAs(h.a, @intCast(h.seed)),
            .drop => {
                var i: usize = 0;
                while (i + 1 < step.ids.len) : (i += 2) e.dropState(@as(u64, step.ids[i]) | @as(u64, step.ids[i + 1]) << 32);
            },
            .draft => try draftStep(e, ctx, h, step.ids),
            .prefill_many => {
                var dec_buf: [engine.max_shared]DecodedPromptPart = undefined;
                const decoded = try decodePrefillMany(h.depth, step.ids, &dec_buf);
                var parts: [engine.max_shared]engine.PromptPart = undefined;
                var firsts: [engine.max_shared]u32 = undefined;
                for (decoded, 0..) |d, i| {
                    parts[i] = .{ .slot = d.slot, .ids = d.ids, .start = d.start, .total_len = d.total_len, .from = d.from, .first = &firsts[i] };
                }
                e.taps_symmetric = (h.flags & sp_taps_asymmetric_flag) == 0;
                try e.prefillMany(parts[0..decoded.len]);
            },
            .mixed => {
                var dec_buf: [engine.max_shared]DecodedMixPart = undefined;
                const decoded = try decodeMixed(h.depth, step.ids, &dec_buf);
                var parts: [engine.max_shared]engine.Part = undefined;
                var outs: [engine.shared_rows]u32 = undefined;
                var row: usize = 0;
                for (decoded.parts, 0..) |d, i| {
                    parts[i] = .{ .slot = d.slot, .ids = d.ids, .out = outs[row..][0..d.ids.len] };
                    row += d.ids.len;
                }
                _ = try e.prefillWithVerify(decoded.pf_slot, decoded.pf_ids, decoded.pf_start, @intCast(h.a), h.seed, parts[0..decoded.parts.len]);
            },
            .idle => cuda.tp_watch.sleep(e.io),
            .end => {
                if (link.envelope) if (link.fast) |fast| try fast.mboxFlush();
                e.stream.synchronize() catch {};
                return cuda.tp_watch.ended();
            },
        }
    }
}

test "a step's header is 64 bytes and keeps its fields" {
    const h: Header = .{ .kind = @backingInt(Kind.shared), .n = 3, .depth = 2, .flags = 1, .a = 7, .seed = 1 << 62, .temperature = 0.6, .top_p = 0.95, .top_k = 20 };
    var back: Header = undefined;
    @memcpy(std.mem.asBytes(&back), std.mem.asBytes(&h));
    try std.testing.expectEqual(h, back);
}

test "beginFlags and decodeBeginLogprobs round-trip sampled and logprobs top-k cleanly" {
    try std.testing.expectEqual(@as(u32, 0), beginFlags(false, null));
    try std.testing.expectEqual(@as(u32, 1), beginFlags(true, null));
    try std.testing.expectEqual(@as(?u8, null), decodeBeginLogprobs(beginFlags(false, null)));
    try std.testing.expectEqual(@as(?u8, null), decodeBeginLogprobs(beginFlags(true, null)));
    for ([_]u8{ 0, 1, 5, 10, 20 }) |k| {
        for ([_]bool{ false, true }) |sm| {
            const fl = beginFlags(sm, k);
            try std.testing.expectEqual(sm, (fl & 1) != 0);
            try std.testing.expectEqual(@as(?u8, k), decodeBeginLogprobs(fl));
        }
    }
    try std.testing.expectEqual(@as(?u8, 20), decodeBeginLogprobs(beginFlags(false, 99)));
}

test "follow: prefill_many round-trips 4x500 warm-turns with 64-bit snapshot ids and rejects corruption" {
    var tok0: [500]u32 = undefined;
    var tok1: [500]u32 = undefined;
    var tok2: [500]u32 = undefined;
    var tok3: [500]u32 = undefined;
    for (0..500) |i| {
        tok0[i] = @intCast(1000 + i);
        tok1[i] = @intCast(2000 + i);
        tok2[i] = @intCast(3000 + i);
        tok3[i] = @intCast(4000 + i);
    }
    var firsts: [4]u32 = undefined;
    const parts = [_]engine.PromptPart{
        .{ .slot = 0, .ids = &tok0, .start = 0, .total_len = 500, .from = 0, .first = &firsts[0] },
        .{ .slot = 2, .ids = &tok1, .start = 20000, .total_len = 20500, .from = (@as(u64, 0x1234_5678) << 32) | 0x9abc_def1, .first = &firsts[1] },
        .{ .slot = 5, .ids = &tok2, .start = 4096, .total_len = 4596, .from = 42, .first = &firsts[2] },
        .{ .slot = 1, .ids = &tok3, .start = 100000, .total_len = 100500, .from = 9999999999, .first = &firsts[3] },
    };
    var wire: [batch_meta_max + 2048]u32 = undefined;
    const payload = try encodePrefillMany(&parts, &wire);
    try std.testing.expectEqual(@as(usize, 6 * 4 + 2000), payload.len);

    var decoded_buf: [engine.max_shared]DecodedPromptPart = undefined;
    const decoded = try decodePrefillMany(parts.len, payload, &decoded_buf);
    try std.testing.expectEqual(parts.len, decoded.len);
    for (parts, decoded) |want, got| {
        try std.testing.expectEqual(want.slot, got.slot);
        try std.testing.expectEqual(@as(u32, @intCast(want.start)), got.start);
        try std.testing.expectEqual(@as(u32, @intCast(want.total_len)), got.total_len);
        try std.testing.expectEqual(want.from, got.from);
        try std.testing.expectEqualSlices(u32, want.ids, got.ids);
    }
    // Truncation, trailing word, duplicate slot, bad start+len
    try std.testing.expectError(error.BadStep, decodePrefillMany(4, payload[0 .. payload.len - 1], &decoded_buf));
    wire[payload.len] = 77;
    try std.testing.expectError(error.BadStep, decodePrefillMany(4, wire[0 .. payload.len + 1], &decoded_buf));
    const dup = [_]engine.PromptPart{ parts[0], .{ .slot = 0, .ids = &tok1, .start = 0, .total_len = 500, .from = 0, .first = &firsts[1] } };
    try std.testing.expectError(error.SlotTwice, encodePrefillMany(&dup, &wire));
}

test "follow: mixed piggybacked decode+prefill round-trips and enforces slot isolation" {
    var d0_out: [4]u32 = undefined;
    var d1_out: [8]u32 = undefined;
    const d0_ids = [_]u32{ 11, 12, 13, 14 };
    const d1_ids = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28 };
    const parts = [_]engine.Part{
        .{ .slot = 0, .ids = &d0_ids, .out = &d0_out },
        .{ .slot = 3, .ids = &d1_ids, .out = &d1_out },
    };
    var pf_ids: [2036]u32 = undefined;
    for (&pf_ids, 0..) |*x, i| x.* = @intCast(50000 + i);
    var wire: [batch_meta_max + 2048]u32 = undefined;
    const payload = try encodeMixed(7, 4096, &pf_ids, &parts, &wire);
    try std.testing.expectEqual(@as(usize, 3 + 2 * 2 + 12 + 2036), payload.len);

    var dec_buf: [engine.max_shared]DecodedMixPart = undefined;
    const decoded = try decodeMixed(parts.len, payload, &dec_buf);
    try std.testing.expectEqual(@as(u32, 7), decoded.pf_slot);
    try std.testing.expectEqual(@as(u32, 4096), decoded.pf_start);
    try std.testing.expectEqualSlices(u32, &pf_ids, decoded.pf_ids);
    try std.testing.expectEqual(@as(usize, 2), decoded.parts.len);
    try std.testing.expectEqual(@as(u32, 0), decoded.parts[0].slot);
    try std.testing.expectEqualSlices(u32, &d0_ids, decoded.parts[0].ids);
    try std.testing.expectEqual(@as(u32, 3), decoded.parts[1].slot);
    try std.testing.expectEqualSlices(u32, &d1_ids, decoded.parts[1].ids);

    // Slot collision between prefill slot and decode slot must be rejected
    try std.testing.expectError(error.SlotTwice, encodeMixed(3, 0, &pf_ids, &parts, &wire));
    try std.testing.expectError(error.BadStep, decodeMixed(2, payload[0 .. payload.len - 1], &dec_buf));
}
