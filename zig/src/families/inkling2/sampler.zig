//! Sampled draws on main's sample.cu: each rank's bf16 columns broadcast into whole rows, every rank draws the same.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const Span = @import("shard.zig").Span;
const Exchange = @import("forward.zig").Exchange;

pub const Sampling = lanes.Sampling;

/// The request's rule as the engine runs it: null (or temperature 0) decodes greedily.
pub fn check(s: ?Sampling) ?Sampling {
    const x = s orelse return null;
    return if (x.temperature > 0) x else null;
}

pub const Rule = cuda.sample.Rule;

pub fn rule(s: Sampling) Rule {
    return cuda.sample.rule(s);
}

pub const shard_topk_max: u32 = 64;

pub fn isUnfilteredParams(top_k: u32, top_p: f32, min_log: f32) bool {
    return top_k == 0 and (top_p <= 0.0 or top_p >= 1.0) and min_log <= -1.0e20;
}

pub fn isUnfiltered(r: Rule) bool {
    return isUnfilteredParams(r.top_k, r.top_p, r.min_log);
}

pub fn isShardTopK(r: Rule) bool {
    return r.top_k >= 1 and r.top_k <= shard_topk_max;
}

pub fn isShardAdaptive(r: Rule) bool {
    return r.top_k == 0 and !isUnfiltered(r);
}

const ShardWinner = extern struct {
    score: f32,
    key: u32,
    id: u32,
    pad: u32,
};

pub const ShardCand = extern struct {
    key: u32,
    id: u32,
};

pub const ShardAdaptiveRow = extern struct {
    local_max: f32,
    local_z: f32,
    win_score: f32,
    win_key: u32,
    win_id: u32,
    valid_count: u32,
    pad0: u32,
    pad1: u32,
    cands: [shard_topk_max]ShardCand,

    comptime {
        std.debug.assert(@sizeOf(ShardCand) == 8);
        std.debug.assert(@sizeOf(ShardAdaptiveRow) == 544);
        std.debug.assert(@sizeOf(ShardAdaptiveRow) % 16 == 0);
    }
};

fn winnerBeats(a: ShardWinner, b: ShardWinner) bool {
    return a.score > b.score or (a.score == b.score and (a.key > b.key or (a.key == b.key and a.id < b.id)));
}

pub const Sampler = struct {
    d: *const cuda.Driver,
    module: cuda.Module,
    tf_draw: cuda.Function,
    tf_draw_rows: cuda.Function,
    tf_draw_shard_race: cuda.Function,
    tf_draw_shard_topk_local: cuda.Function,
    tf_draw_shard_topk_merge: cuda.Function,
    tf_draw_shard_adapt_local: cuda.Function,
    tf_draw_shard_adapt_merge: cuda.Function,
    tf_logprob_rows: cuda.Function,
    shard_sample: bool = true,
    vocab: usize, // a whole row's columns: every rank's padded span
    rows: usize,
    full: cuda.DeviceBuffer, // bf16 [rows][vocab]: every rank's columns in place
    pack: cuda.DeviceBuffer, // bf16 [world][rows][span]: equal spans' columns, all-gathered in one call
    rule: cuda.DeviceBuffer,
    meta: cuda.DeviceBuffer,
    tok: cuda.DeviceBuffer, // u32 [2 * rows]: sampled tokens, then per-row adaptive fallback flags
    prob: cuda.DeviceBuffer,
    lp_words: cuda.DeviceBuffer, // u32 [rows * lanes.logprob.words]: rank-0 HTTP logprobs scratch (only used when logprobs=true)

    pub fn init(d: *const cuda.Driver, vocab: usize, rows: usize) !Sampler {
        var m = try cuda.Module.load(d, cuda.kernels.sample);
        errdefer m.unload();
        const f = try m.function("tf_draw");
        const f_rows = try m.function("tf_draw_rows");
        const f_shard = try m.function("tf_draw_shard_race");
        const f_topk_local = try m.function("tf_draw_shard_topk_local");
        const f_topk_merge = try m.function("tf_draw_shard_topk_merge");
        const f_adapt_local = try m.function("tf_draw_shard_adapt_local");
        const f_adapt_merge = try m.function("tf_draw_shard_adapt_merge");
        const f_logprob = try m.function("tf_logprob_rows");
        const shard_sample = try @import("sys").environment.read(bool, "TF_INKLING2_SHARD_SAMPLE", true);
        var full = try cuda.DeviceBuffer.alloc(d, rows * vocab * 2);
        errdefer full.free();
        const pack_bytes = @max(rows * vocab * 2, 16 * rows * @sizeOf(ShardAdaptiveRow));
        var pack = try cuda.DeviceBuffer.alloc(d, pack_bytes);
        errdefer pack.free();
        var r = try cuda.DeviceBuffer.alloc(d, @max(1, rows) * @sizeOf(Rule));
        errdefer r.free();
        var meta = try cuda.DeviceBuffer.alloc(d, @max(16, rows * 4));
        errdefer meta.free();
        var tok = try cuda.DeviceBuffer.alloc(d, rows * 8);
        errdefer tok.free();
        var prob = try cuda.DeviceBuffer.alloc(d, rows * 4);
        errdefer prob.free();
        const lp_words = try cuda.DeviceBuffer.alloc(d, @max(1, rows) * lanes.logprob.words * 4);
        return .{
            .d = d,
            .module = m,
            .tf_draw = f,
            .tf_draw_rows = f_rows,
            .tf_draw_shard_race = f_shard,
            .tf_draw_shard_topk_local = f_topk_local,
            .tf_draw_shard_topk_merge = f_topk_merge,
            .tf_draw_shard_adapt_local = f_adapt_local,
            .tf_draw_shard_adapt_merge = f_adapt_merge,
            .tf_logprob_rows = f_logprob,
            .shard_sample = shard_sample,
            .vocab = vocab,
            .rows = rows,
            .full = full,
            .pack = pack,
            .rule = r,
            .meta = meta,
            .tok = tok,
            .prob = prob,
            .lp_words = lp_words,
        };
    }

    pub fn deinit(s: *Sampler) void {
        s.lp_words.free();
        s.prob.free();
        s.tok.free();
        s.meta.free();
        s.rule.free();
        s.pack.free();
        s.full.free();
        s.module.unload();
    }

    /// `rows` rows of `full` (rank `rank`'s columns written) made whole, then drawn: tokens at first, first + 1, ...
    pub fn draw(s: *Sampler, stream: cuda.Stream, exchange: Exchange, spans: []const Span, rank: usize, rows: usize, first: u64, r: Rule, out: []u32) !void {
        std.debug.assert(rows <= s.rows and out.len >= rows and first >= 1);
        switch (exchange) {
            .local => {},
            .nccl => |x| if (!try s.gatherCols(stream, x, spans, rank, rows))
                try x.lib.group(Spread{ .lib = x.lib, .comm = x.comm, .stream = stream, .full = s.full.ptr, .vocab = s.vocab, .spans = spans, .rows = rows }, Spread.post),
        }
        try s.rule.uploadAsync(0, std.mem.asBytes(&r), stream.handle);
        const meta = [4]i32{ @intCast(first - 1), 0, 0, 0 }; // row r keys meta[0] + r + 1
        try s.meta.uploadAsync(0, std.mem.asBytes(&meta), stream.handle);
        var args: cuda.Args = .{};
        args.add(s.full.ptr);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(s.rule.ptr);
        args.add(s.meta.ptr);
        args.add(@as(i32, 0));
        args.add(s.tok.ptr);
        args.add(s.prob.ptr);
        try cuda.launch.launch(s.tf_draw, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try stream.synchronize();
        try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
    }

    /// `rows` rows of `full` (rank `rank`'s columns written) made whole in one gather, then drawn with per-row
    /// rules and metas (row r keys position metas[r] + 1 under rules[r]) in one tf_draw_rows launch and one sync.
    pub fn drawBatch(s: *Sampler, stream: cuda.Stream, exchange: Exchange, spans: []const Span, rank: usize, rows: usize, rules: []const Rule, metas: []const i32, out: []u32) !void {
        std.debug.assert(rows <= s.rows and rules.len >= rows and metas.len >= rows and out.len >= rows);
        switch (exchange) {
            .local => {},
            .nccl => |x| if (!try s.gatherCols(stream, x, spans, rank, rows))
                try x.lib.group(Spread{ .lib = x.lib, .comm = x.comm, .stream = stream, .full = s.full.ptr, .vocab = s.vocab, .spans = spans, .rows = rows }, Spread.post),
        }
        try s.rule.uploadAsync(0, std.mem.sliceAsBytes(rules[0..rows]), stream.handle);
        try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..rows]), stream.handle);
        var args: cuda.Args = .{};
        args.add(s.full.ptr);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(s.rule.ptr);
        args.add(s.meta.ptr);
        args.add(s.tok.ptr);
        try cuda.launch.launch(s.tf_draw_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try stream.synchronize();
        try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
    }

    /// Gather all TP ranks' BF16 logit columns into `s.full` in lockstep, then compute exact raw logprobs
    /// (LSE, picked-token logprob, and top-k alternatives) on rank 0 ONLY via `tf_logprob_rows`.
    /// Never called when `logprobs=false` (zero overhead on normal serving).
    pub fn logprobRows(
        s: *Sampler,
        stream: cuda.Stream,
        exchange: Exchange,
        spans: []const Span,
        rank: usize,
        rows: usize,
        picks: []const u32,
        ks: []const u8,
        out: []lanes.LogprobRow,
    ) !void {
        std.debug.assert(rows > 0 and rows <= s.rows and picks.len >= rows and ks.len >= rows);
        switch (exchange) {
            .local => {},
            .nccl => |x| if (!try s.gatherCols(stream, x, spans, rank, rows))
                try x.lib.group(Spread{ .lib = x.lib, .comm = x.comm, .stream = stream, .full = s.full.ptr, .vocab = s.vocab, .spans = spans, .rows = rows }, Spread.post),
        }
        if (rank != 0) {
            try stream.synchronize();
            return;
        }
        std.debug.assert(out.len >= rows);
        var max_k: u8 = 0;
        for (ks[0..rows]) |k| max_k = @max(max_k, @min(k, lanes.logprob.max_top));
        try s.tok.uploadAsync(0, std.mem.sliceAsBytes(picks[0..rows]), stream.handle);
        var args: cuda.Args = .{};
        args.add(s.full.ptr);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(s.tok.ptr);
        args.add(@as(u32, max_k));
        args.add(@as(u32, 0));
        args.add(s.lp_words.ptr);
        try cuda.launch.launch(s.tf_logprob_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try stream.synchronize();
        var host_words: [32 * lanes.logprob.words]u32 = undefined;
        const total_words = rows * lanes.logprob.words;
        std.debug.assert(total_words <= host_words.len);
        try s.lp_words.download(0, std.mem.sliceAsBytes(host_words[0..total_words]));
        for (0..rows) |r| {
            const w = host_words[r * lanes.logprob.words ..][0..lanes.logprob.words];
            out[r] = lanes.LogprobRow.fromWords(w, picks[r], @min(ks[r], lanes.logprob.max_top));
        }
    }

    /// TP-sharded unfiltered keyed Gumbel-max race directly on this rank's fp32 logits: gathers 16 B/row winners
    /// instead of 201 KB/row bf16 logits (bit-exact vs tf_draw / tf_draw_rows for unfiltered rules).
    pub fn drawShardRace(
        s: *Sampler,
        stream: cuda.Stream,
        exchange: Exchange,
        world: usize,
        rank: usize,
        logits: u64,
        stride: usize,
        n_real: usize,
        col_lo: usize,
        rows: usize,
        rules: []const Rule,
        metas: []const i32,
        own_rule: bool,
        out: []u32,
    ) !void {
        std.debug.assert(rows <= s.rows and out.len >= rows and world >= 1 and world <= 16);
        const slab = rows * @sizeOf(ShardWinner); // 16-byte aligned
        std.debug.assert(world * slab <= s.pack.len);
        const mine = s.pack.ptr + rank * slab;
        if (own_rule) {
            try s.rule.uploadAsync(0, std.mem.sliceAsBytes(rules[0..rows]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..rows]), stream.handle);
        } else {
            try s.rule.uploadAsync(0, std.mem.asBytes(&rules[0]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.asBytes(&metas[0]), stream.handle);
        }
        var args: cuda.Args = .{};
        args.add(logits);
        args.add(@as(u32, @intCast(stride)));
        args.add(@as(u32, @intCast(n_real)));
        args.add(@as(u32, @intCast(col_lo)));
        args.add(s.rule.ptr);
        args.add(s.meta.ptr);
        args.add(@as(i32, @intFromBool(own_rule)));
        args.add(mine);
        try cuda.launch.launch(s.tf_draw_shard_race, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        switch (exchange) {
            .local => {},
            .nccl => |x| if (x.group) |g| try g.allGather(stream, mine, s.pack.ptr, slab) else try x.lib.check(x.lib.api.ncclAllGather(mine, s.pack.ptr, slab, .u8, x.comm, stream.handle), "ncclAllGather"),
        }
        try stream.synchronize();
        var host_buf: [16 * 128]ShardWinner = undefined;
        const winners = host_buf[0 .. world * rows];
        try s.pack.download(0, std.mem.sliceAsBytes(winners));
        for (0..rows) |r| {
            var best = winners[r];
            for (1..world) |q| {
                const cand = winners[q * rows + r];
                if (winnerBeats(cand, best)) best = cand;
            }
            out[r] = best.id;
        }
    }

    /// TP-sharded exact top-K (1 <= top_k <= 64, with any top_p / min_p): each rank extracts its local exact top-K
    /// (slot_k * 8 B/row, 16-byte aligned; 160 B/row/rank at K=20), all-gathers world * slot_k candidates, then merges
    /// and runs the exact keyed Gumbel-max race on GPU (bit-exact vs tf_draw / tf_draw_rows).
    pub fn drawShardTopK(
        s: *Sampler,
        stream: cuda.Stream,
        exchange: Exchange,
        world: usize,
        rank: usize,
        logits: u64,
        stride: usize,
        n_real: usize,
        col_lo: usize,
        rows: usize,
        rules: []const Rule,
        metas: []const i32,
        own_rule: bool,
        max_k: u32,
        out: []u32,
    ) !void {
        std.debug.assert(rows <= s.rows and out.len >= rows and world >= 1 and world <= 16 and max_k >= 1 and max_k <= shard_topk_max);
        const slot_k: usize = (@as(usize, max_k) + 1) & ~@as(usize, 1); // even -> slot_k * 8 is 16-byte aligned
        const slab = rows * slot_k * @sizeOf(ShardCand);
        std.debug.assert(world * slab <= s.pack.len);
        const mine = s.pack.ptr + rank * slab;
        if (own_rule) {
            try s.rule.uploadAsync(0, std.mem.sliceAsBytes(rules[0..rows]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..rows]), stream.handle);
        } else {
            try s.rule.uploadAsync(0, std.mem.asBytes(&rules[0]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.asBytes(&metas[0]), stream.handle);
        }
        var a1: cuda.Args = .{};
        a1.add(logits);
        a1.add(@as(u32, @intCast(stride)));
        a1.add(@as(u32, @intCast(n_real)));
        a1.add(@as(u32, @intCast(col_lo)));
        a1.add(s.rule.ptr);
        a1.add(@as(i32, @intFromBool(own_rule)));
        a1.add(@as(u32, @intCast(slot_k)));
        a1.add(mine);
        try cuda.launch.launch(s.tf_draw_shard_topk_local, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a1);
        switch (exchange) {
            .local => {},
            .nccl => |x| if (x.group) |g| try g.allGather(stream, mine, s.pack.ptr, slab) else try x.lib.check(x.lib.api.ncclAllGather(mine, s.pack.ptr, slab, .u8, x.comm, stream.handle), "ncclAllGather"),
        }
        var a2: cuda.Args = .{};
        a2.add(s.pack.ptr);
        a2.add(@as(u32, @intCast(world)));
        a2.add(@as(u32, @intCast(rows)));
        a2.add(@as(u32, @intCast(slot_k)));
        a2.add(s.rule.ptr);
        a2.add(s.meta.ptr);
        a2.add(@as(i32, @intFromBool(own_rule)));
        a2.add(s.tok.ptr);
        try cuda.launch.launch(s.tf_draw_shard_topk_merge, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a2);
        try stream.synchronize();
        try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
    }

    /// TP-sharded adaptive filtered sampling for top_k == 0 with top_p/min_p (or mixed batches with top_k <= 64 and
    /// unfiltered rows): gathers 544 B/row/rank (local_max, local_z, unfiltered winner, local top-64). Returns true
    /// when every row's exact filtered support fits in global top-64 (away from float32 Z boundary); false triggers
    /// lockstep fallback to gatherCols + tf_draw/tf_draw_rows across all ranks.
    pub fn drawShardAdaptive(
        s: *Sampler,
        stream: cuda.Stream,
        exchange: Exchange,
        world: usize,
        rank: usize,
        logits: u64,
        stride: usize,
        n_real: usize,
        col_lo: usize,
        rows: usize,
        rules: []const Rule,
        metas: []const i32,
        own_rule: bool,
        out: []u32,
    ) !bool {
        std.debug.assert(rows <= s.rows and rows <= 128 and out.len >= rows and world >= 1 and world <= 16);
        const slab = rows * @sizeOf(ShardAdaptiveRow);
        if (world * slab > s.pack.len) return false;
        const mine = s.pack.ptr + rank * slab;
        if (own_rule) {
            try s.rule.uploadAsync(0, std.mem.sliceAsBytes(rules[0..rows]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..rows]), stream.handle);
        } else {
            try s.rule.uploadAsync(0, std.mem.asBytes(&rules[0]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.asBytes(&metas[0]), stream.handle);
        }
        var a1: cuda.Args = .{};
        a1.add(logits);
        a1.add(@as(u32, @intCast(stride)));
        a1.add(@as(u32, @intCast(n_real)));
        a1.add(@as(u32, @intCast(col_lo)));
        a1.add(s.rule.ptr);
        a1.add(s.meta.ptr);
        a1.add(@as(i32, @intFromBool(own_rule)));
        a1.add(mine);
        try cuda.launch.launch(s.tf_draw_shard_adapt_local, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a1);
        switch (exchange) {
            .local => {},
            .nccl => |x| if (x.group) |g| try g.allGather(stream, mine, s.pack.ptr, slab) else try x.lib.check(x.lib.api.ncclAllGather(mine, s.pack.ptr, slab, .u8, x.comm, stream.handle), "ncclAllGather"),
        }
        const fb_ptr = s.tok.ptr + rows * 4;
        var a2: cuda.Args = .{};
        a2.add(s.pack.ptr);
        a2.add(@as(u32, @intCast(world)));
        a2.add(@as(u32, @intCast(rows)));
        a2.add(s.rule.ptr);
        a2.add(s.meta.ptr);
        a2.add(@as(i32, @intFromBool(own_rule)));
        a2.add(s.tok.ptr);
        a2.add(fb_ptr);
        try cuda.launch.launch(s.tf_draw_shard_adapt_merge, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a2);
        try stream.synchronize();
        var host_buf: [2 * 128]u32 = undefined;
        try s.tok.download(0, std.mem.sliceAsBytes(host_buf[0 .. 2 * rows]));
        for (host_buf[rows .. 2 * rows]) |fb| {
            if (fb != 0) return false;
        }
        @memcpy(out[0..rows], host_buf[0..rows]);
        return true;
    }

    /// Equal spans: this rank's columns of every row packed, one all-gather, every other rank's columns put in place
    /// (one collective, not rows * world broadcasts). False when the spans differ or the pack cannot hold them.
    fn gatherCols(s: *Sampler, stream: cuda.Stream, x: Exchange.Nccl, spans: []const Span, rank: usize, rows: usize) !bool {
        const len = spans[0].len();
        for (spans) |sp| if (sp.len() != len) return false;
        const slab = rows * len * 2;
        if (rank >= spans.len or spans.len * slab > s.pack.len) return false;
        const mine = s.pack.ptr + rank * slab;
        try s.copy2d(stream, mine, len * 2, s.full.ptr + spans[rank].lo * 2, s.vocab * 2, len * 2, rows);
        if (x.group) |g| try g.allGather(stream, mine, s.pack.ptr, slab) else try x.lib.check(x.lib.api.ncclAllGather(mine, s.pack.ptr, slab, .u8, x.comm, stream.handle), "ncclAllGather");
        for (spans, 0..) |sp, q| {
            if (q == rank) continue;
            try s.copy2d(stream, s.full.ptr + sp.lo * 2, s.vocab * 2, s.pack.ptr + q * slab, len * 2, len * 2, rows);
        }
        return true;
    }

    fn copy2d(s: *const Sampler, stream: cuda.Stream, dst: u64, dst_pitch: usize, src: u64, src_pitch: usize, width: usize, rows: usize) !void {
        const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = src_pitch, .dst = dst, .dst_pitch = dst_pitch, .width = width, .height = rows };
        try s.d.check(s.d.api.cuMemcpy2DAsync_v2(&p, stream.handle), "cuMemcpy2DAsync");
    }
};

/// Each rank's columns of each row from that rank, in one NCCL group.
const Spread = struct {
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    stream: cuda.Stream,
    full: u64,
    vocab: usize,
    spans: []const Span,
    rows: usize,

    fn post(t: Spread) anyerror!void {
        for (0..t.rows) |row| for (t.spans, 0..) |span, q| {
            const at = t.full + (row * t.vocab + span.lo) * 2;
            try t.lib.check(t.lib.api.ncclBroadcast(at, at, span.len(), .bf16, @intCast(q), t.comm, t.stream.handle), "ncclBroadcast");
        };
    }
};

/// Pure-host reference of distributed top-K merge + top_p / min_p + keyed Gumbel-max (for unit tests).
fn distributedTopKMergeRef(gpa: std.mem.Allocator, shards: []const []const f32, col_los: []const u32, s: Sampling, pos: u32) !u32 {
    const gr = lanes.gpu_rule;
    const r = rule(s);
    const k: usize = @intCast(r.top_k);
    var merged: std.ArrayList(gr.Cand) = .empty;
    defer merged.deinit(gpa);
    for (shards, col_los) |sh, lo| {
        const take = @min(k, sh.len);
        const loc = try gpa.alloc(gr.Cand, take);
        defer gpa.free(loc);
        _ = gr.topCands(sh, r.inv_t, loc);
        for (loc) |c| try merged.append(gpa, .{ .v = c.v, .i = lo + c.i });
    }
    std.mem.sort(gr.Cand, merged.items, {}, gr.better);
    const n = @min(k, merged.items.len);
    const m = merged.items[0].v;
    var norm: f32 = 0.0;
    for (merged.items[0..n]) |c| norm += @exp(c.v - m);
    var keep: usize = n;
    if (r.top_p > 0.0 and r.top_p < 1.0) {
        var cum: f32 = 0.0;
        for (merged.items[0..n], 0..) |c, j| {
            cum += @exp(c.v - m) / norm;
            if (cum >= r.top_p) {
                keep = j + 1;
                break;
            }
        }
    }
    if (r.min_log > -std.math.inf(f32)) {
        const floor_p = m + r.min_log;
        var j: usize = 0;
        while (j < keep and merged.items[j].v >= floor_p) j += 1;
        keep = @max(j, 1);
    }
    var best: usize = 0;
    var best_score = -std.math.inf(f32);
    for (merged.items[0..keep], 0..) |c, j| {
        const score = c.v - @log(-@log(gr.uniform24(r.seed, pos, c.i)));
        if (j == 0 or score > best_score) {
            best = j;
            best_score = score;
        }
    }
    return merged.items[best].i;
}

test "sampler: temperature 0 is greedy, a sampled rule keeps its settings" {
    const s: Sampling = .{ .seed = 1234, .temperature = 0.5, .top_k = 20, .top_p = 0.95 };
    const r = rule(check(s).?);
    try std.testing.expectEqual(@as(f32, 2.0), r.inv_t);
    try std.testing.expectEqual(@as(u32, 20), r.top_k);
    try std.testing.expectEqual(@as(?Sampling, null), check(.{ .seed = 0, .temperature = 0 }));
}

test "sampler: rule routing predicates and struct alignment" {
    try std.testing.expect(isUnfiltered(rule(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.0 })));
    try std.testing.expect(!isShardTopK(rule(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.0 })));
    try std.testing.expect(!isShardAdaptive(rule(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.0 })));

    const r_k20 = rule(.{ .seed = 1, .temperature = 0.7, .top_k = 20, .top_p = 0.95, .min_p = 0.05 });
    try std.testing.expect(!isUnfiltered(r_k20));
    try std.testing.expect(isShardTopK(r_k20));
    try std.testing.expect(!isShardAdaptive(r_k20));

    const r_k64 = rule(.{ .seed = 1, .temperature = 0.7, .top_k = 64, .top_p = 1.0, .min_p = 0.0 });
    try std.testing.expect(isShardTopK(r_k64));
    try std.testing.expect(!isShardTopK(rule(.{ .seed = 1, .temperature = 0.7, .top_k = 65, .top_p = 1.0, .min_p = 0.0 })));

    const r_p95 = rule(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 0.95, .min_p = 0.0 });
    try std.testing.expect(!isUnfiltered(r_p95));
    try std.testing.expect(!isShardTopK(r_p95));
    try std.testing.expect(isShardAdaptive(r_p95));

    const r_minp = rule(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.05 });
    try std.testing.expect(isShardAdaptive(r_minp));
}

test "sampler: distributed top-K merge matches full-vocab gpu_rule bit-for-bit across TP=1/2/4 and ties" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rng = prng.random();
    const V = 256;
    var logits: [V]f32 = undefined;
    for ([_]usize{ 1, 2, 4 }) |world| {
        const span = V / world;
        var shards: [4][]const f32 = undefined;
        var los: [4]u32 = undefined;
        for (0..world) |q| {
            shards[q] = logits[q * span .. (q + 1) * span];
            los[q] = @intCast(q * span);
        }
        for ([_]u32{ 1, 20, 64 }) |k| for ([_]f64{ 0.9, 0.95, 1.0 }) |p| for ([_]f64{ 0.0, 0.05 }) |mp| {
            for (0..4) |mode| {
                for (&logits, 0..) |*l, i| {
                    l.* = switch (mode) {
                        0 => -6.0 * rng.float(f32),
                        1 => @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)))) * -0.5, // heavy ties across shards
                        2 => 0.0, // flat
                        else => if (i == 137) 10.0 else -12.0, // single dominant token
                    };
                }
                const s: Sampling = .{ .seed = 42 + k * 13 + mode, .temperature = 0.7, .top_k = k, .top_p = p, .min_p = mp };
                const want = try lanes.gpu_full.draw(gpa, &logits, s, 17, null);
                const got = try distributedTopKMergeRef(gpa, shards[0..world], los[0..world], s, 17);
                try std.testing.expectEqual(want, got);
            }
        };
    }
}
