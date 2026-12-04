//! One TP rank's Inkling 2 engine: streams by slot, prompt chunks, decode rows (shared, graphed) and their draws.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg = @import("shape.zig");
const shard = @import("shard.zig");
const weights = @import("pack_weights.zig");
const fw = @import("forward.zig");
const ops = @import("ops.zig");
const sampler = @import("sampler.zig");
const kept = @import("kept.zig");
const vision = @import("vision.zig");
const image = @import("image.zig");
const pictures = @import("pictures.zig");
const modelopt = @import("modelopt.zig");

/// Rows a prompt chunk holds (the prompt cache's mark grid) and a stream's window at most: the pending row and
/// seven drafts (DSpark's block_size).
pub const prompt_rows = 2048;
/// TF_INKLING2_PROMPT_ROWS: a prompt pass takes up to 2, 4, or 8 grid steps (4096 / 8192 / 16384) in one forward when
/// no mark the cache keeps falls between them; the grid, the marks and every kept state stay prompt_rows'.
pub const wide_rows = 2 * prompt_rows;
pub const wide8_rows = 4 * prompt_rows;
pub const wide16_rows = 8 * prompt_rows;
pub const window_rows = 8;
/// Logit & target-sampler stripe width (matches ops.q8_tc_rows_max = 32): keeps logit/sampler scratch at 32 rows
/// even during wide 64/128/256-row copy bursts, saving 110.46 MiB/rank on TP=2 (92.05 MiB/rank on TP=4).
pub const logit_stripe = 32;
/// Ring 2 NVFP4 0-ULP auto-cap (ModelOpt NVFP4 decode parity) and Pair 3 EXL3 wide copy-burst cap.
pub const nvfp4_burst_rows = 32;
pub const exl3_burst_rows = 256;
pub const max_decode_rows = 256;
/// Confident suffix match length (tokens) required to enter a wide copy-burst round (zero regression on novel prose).
pub const default_confident_match: u32 = 24;
/// A shared decode forward's streams and standard-width rows at most.
pub const max_shared = 16;
pub const shared_rows = max_shared * window_rows;
/// Default interactive prefill chunk quantum when other streams are actively decoding.
pub const default_interactive_chunk = prompt_rows;

/// One stream's prompt in a batched `prefillMany` call: its slot, uncached delta ids (`prompt[start..total_len]`),
/// start position, full prompt length, optional kept state id to restore first (`from`), and drawn first token output.
pub const PromptPart = struct {
    slot: u32,
    ids: []const u32,
    start: usize,
    total_len: usize,
    from: u64 = 0,
    first: *u32,
};

/// Active prompt-path activation quantization flags used to guard lossless decode-in-prefill piggybacking.
pub const QuantFlags = struct {
    modelopt_tc: bool = false, // TF_INKLING2_PREFILL_TC=1 (NVFP4 FP4-act TC on prompt experts)
    dense_mxfp8: bool = false, // TF_INKLING2_PREFILL_MXFP8=1 on TF_INKLING2_DENSE_FP8=1 prompt projections
    exl3_mxfp8: bool = false, // TF_INKLING2_EXL3_PROMPT_MXFP8=1 on EXL3 prompt experts
};

/// TF_INKLING2_PIGGYBACK_DECODE policy: `auto` enables piggybacking only when prompt activations stay lossless BF16.
pub const PiggybackMode = enum { auto, off, on };

/// Whether the prompt forward path uses lossless BF16 activations (zero FP4/MXFP8 activation quantization).
pub fn isLosslessPromptActivations(q: QuantFlags) bool {
    return !q.modelopt_tc and !q.dense_mxfp8 and !q.exl3_mxfp8;
}

/// Resolve whether decode-in-prefill piggybacking should activate given the user policy and prompt quantization flags.
pub fn resolvePiggyback(mode: PiggybackMode, q: QuantFlags) bool {
    return switch (mode) {
        .off => false,
        .on => true,
        .auto => isLosslessPromptActivations(q),
    };
}

/// Parse the word index returned by `environment.read(?u64, "TF_INKLING2_PIGGYBACK_DECODE", null)`.
pub fn piggybackModeFromWord(idx: ?u64) PiggybackMode {
    return switch (idx orelse 0) {
        1, 3, 5 => .off,
        2, 4, 6 => .on,
        else => .auto,
    };
}

/// Resolved copy-draft / wide copy-burst policy for this checkpoint and environment.
pub const BurstConfig = struct {
    copy_drafts: bool = false,
    copy_burst: bool = false,
    max_rows: usize = window_rows, // per-stream max verification window (8..256)
    first_rows: usize = window_rows, // initial copy-burst window (32 when burst enabled, else 8)
    copy_match: i64 = default_confident_match, // suffix match floor (default 24)
};

/// Resolve wide copy-burst settings from checkpoint format and env toggles.
/// - `TF_INKLING2_COPY_DRAFTS=1` enables copy drafts and defaults wide copy-burst ON (unless `TF_INKLING2_COPY_BURST=0`).
/// - `TF_INKLING2_COPY_BURST=1` also enables copy drafts unless `TF_INKLING2_COPY_DRAFTS=0` explicitly disables them.
/// - ModelOpt NVFP4 (`is_modelopt`) auto-caps `max_rows` to `nvfp4_burst_rows` (32) unless `TF_INKLING2_COPY_BURST_MAX` overrides it.
/// - EXL3 (`!is_modelopt`) defaults `max_rows` to `exl3_burst_rows` (256: adaptive 32 -> 64 -> 128 -> 256).
pub fn resolveBurstConfig(
    is_modelopt: bool,
    copy_drafts_opt: ?bool,
    copy_burst_opt: ?bool,
    burst_max_override: ?u32,
    copy_match_override: ?u32,
) BurstConfig {
    const match_floor: i64 = @intCast(std.math.clamp(copy_match_override orelse default_confident_match, 4, 64));
    const drafts_on = if (copy_drafts_opt) |v| v else (copy_burst_opt orelse false);
    if (!drafts_on) {
        return .{
            .copy_drafts = false,
            .copy_burst = false,
            .max_rows = window_rows,
            .first_rows = window_rows,
            .copy_match = match_floor,
        };
    }
    const burst_on = copy_burst_opt orelse true;
    if (!burst_on) {
        return .{
            .copy_drafts = true,
            .copy_burst = false,
            .max_rows = window_rows,
            .first_rows = window_rows,
            .copy_match = match_floor,
        };
    }
    const auto_max: usize = if (is_modelopt) nvfp4_burst_rows else exl3_burst_rows;
    const max_r: usize = if (burst_max_override) |v|
        std.math.clamp(@as(usize, v), window_rows, max_decode_rows)
    else
        auto_max;
    const enabled = max_r > window_rows;
    const first_r: usize = if (enabled) @min(logit_stripe, max_r) else window_rows;
    return .{
        .copy_drafts = true,
        .copy_burst = enabled,
        .max_rows = max_r,
        .first_rows = first_r,
        .copy_match = match_floor,
    };
}

pub fn burstConfigFromEnv(is_modelopt: bool) !BurstConfig {
    const env = @import("sys").environment;
    const copy_drafts_opt = try env.read(?bool, "TF_INKLING2_COPY_DRAFTS", null);
    const copy_burst_opt = try env.read(?bool, "TF_INKLING2_COPY_BURST", null);
    const burst_max_override = try env.read(?u32, "TF_INKLING2_COPY_BURST_MAX", null);
    const copy_match_override = try env.read(?u32, "TF_INKLING2_COPY_MATCH", null);
    return resolveBurstConfig(is_modelopt, copy_drafts_opt, copy_burst_opt, burst_max_override, copy_match_override);
}

/// One stripe-clipped slice of a verify Part, used for <= logit_stripe (32-row) LM-head + sampling stripes.
pub const StripePart = struct {
    slot: u32,
    first: u64, // position drawn by row 0 of this slice
    out: []u32,
    lp_out: []lanes.LogprobRow = &.{}, // non-empty on rank 0 only when the stream requested HTTP logprobs
};

/// Clip `parts` (whose row base positions are `base_pos[i]`) to the stripe `[s0, s1)`.
pub fn sliceStripeParts(parts: []const Part, base_pos: []const u64, s0: usize, s1: usize, out: []StripePart) usize {
    var n: usize = 0;
    var p_r0: usize = 0;
    for (parts, base_pos) |p, pos0| {
        const p_r1 = p_r0 + p.ids.len;
        if (p_r1 > s0 and p_r0 < s1) {
            const lo = @max(s0, p_r0);
            const hi = @min(s1, p_r1);
            const local_off = lo - p_r0;
            const len = hi - lo;
            out[n] = .{
                .slot = p.slot,
                .first = pos0 + 1 + local_off,
                .out = p.out[local_off..][0..len],
                .lp_out = if (p.lp_out.len >= p.ids.len) p.lp_out[local_off..][0..len] else &.{},
            };
            n += 1;
        }
        p_r0 = p_r1;
    }
    return n;
}
/// Partial slots a prompt call writes: 2,048 rows over 8 global chunks, up to 16 (256K) when the window reaches
/// past 128K; deeper calls attend in query stripes on global layers (forward.stripeRows).
const prompt_parts_min = 8;
const prompt_parts_max = 16;

fn promptParts(c: *const cfg.Config, capacity: usize) usize {
    return std.math.clamp(@as(usize, fw.stride(c, capacity - 1)), prompt_parts_min, prompt_parts_max);
}

/// Rank 0's own word on its request (cancelled or not); the other ranks have none and hear rank 0's.
pub const Cancel = struct { ptr: ?*anyopaque, check: *const fn (?*anyopaque) bool };

/// One stream's window in a shared forward: its slot, its ids (the pending token), its draws, and optional logprob rows.
pub const Part = struct { slot: u32, ids: []const u32, out: []u32, lp_out: []lanes.LogprobRow = &.{} };

/// A slot's request state: its sampling (null: greedy) and optional HTTP logprobs top-k count (null: off).
const Seq = struct { sampling: ?sampler.Sampling = null, logprobs: ?u8 = null };

pub const Options = struct {
    capacity: usize,
    vision: ?pictures.Limits = null,
    sms: usize = 0,
    kv8: bool = false,
    kv4: bool = false,
    load: weights.LoadOptions = .{},
};

/// A graph's key: a decode call's rows, streams, attention tiles, partial stride and head output mode.
const Key = struct { n: u32, ni: u32, nt: u32, stride: u32, greedy: bool = false };

/// A slot's last verified window, while its rows may still be cut (keepRows): its first row in that forward, the
/// slot's length before it, its rows, the forward's generation, and whether its taps live in `taps_p` (rows > shared_rows).
const Cut = struct { row0: usize = 0, base: usize = 0, rows: usize = 0, gen: u64 = 0, from_bp: bool = false };

/// A slot's own tapped rows (rank 0 with a drafter): positions [at, at + rows) in `Engine.held`.
const Held = struct { at: u64 = 0, rows: usize = 0 };

/// A slot's tapped prompt/mixed rows inside `Engine.taps_p`, valid while `gen == Engine.gen`.
pub const ChunkTap = struct { row0: usize = 0, at: u64 = 0, rows: usize = 0, gen: u64 = 0 };

/// Pure host helper: row offset inside `taps_p` if `ct` covers `[start, start + count)` at generation `gen`.
pub fn lookupChunkTap(ct: ChunkTap, gen: u64, start: u64, count: u32) ?usize {
    if (ct.gen != gen or ct.rows == 0) return null;
    if (start < ct.at or start + count > ct.at + ct.rows) return null;
    return ct.row0 + @as(usize, @intCast(start - ct.at));
}

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    c: cfg.Config,
    m: fw.Modules,
    stream: cuda.Stream,
    w: weights.Weights,
    shape_p: fw.Shape,
    shape_d: fw.Shape,
    bp: fw.Buffers,
    bd: fw.Buffers,
    parts: std.ArrayList(cuda.DeviceBuffer) = .empty, // the partials bp and bd share (one stream runs both in order)
    st: ?fw.State = null, // every slot's caches, made by reserve
    seqs: []Seq = &.{},
    first_lp: []?lanes.LogprobRow = &.{}, // rank 0's token-0 logprob row per slot (populated only when Seq.logprobs != null)
    slot: u32 = 0,
    capacity: usize,
    exchange: fw.Exchange = .local,
    picks: cuda.DeviceBuffer, // every rank's (value, id) of each row's greedy pick: fp32 then i32, [world][rows]
    picks_host: []u8,
    smp: sampler.Sampler,
    spans: []shard.Span, // every rank's vocabulary span
    graphs: cuda.graph_cache.Cache(Key),
    gengine: cuda.graph_cache.CudaEngine,
    states: kept.Store,
    // shard bytes, config and stream shape (native.readyDigest); ranks compare it
    checkpoint_digest: [32]u8 = @splat(0),
    vision: ?pictures.Limits = null, // images on (--vision): every rank's rows a slot, rank 0's tower
    tower: ?*vision.Tower = null,
    rows: []pictures.Rows = &.{},
    // the transactional verifier: every decode call records its conv inputs (hist); a window wider than one row
    // backs its slot's conv states up first, so keepRows rolls a cut window back (ops.rewind)
    hist: fw.Hist = undefined,
    hist_buf: cuda.DeviceBuffer = undefined,
    sites: ?cuda.DeviceBuffer = null, // ops.RewindSite a (layer, site), made by reserve
    n_sites: usize = 0,
    widest: usize = 0,
    backup: ?cuda.DeviceBuffer = null, // every slot's conv states before its last wide window, backup_slot bytes a slot
    backup_slot: usize = 0,
    cuts: []Cut = &.{},
    gen: u64 = 0, // forwards so far: a cut or a tapped view is valid only within its forward's generation
    // taps (rank 0, once prepareTaps): the last prompt call's rows, the last decode call's rows, each slot's own
    taps_on: bool = false,
    taps_split: bool = false, // rank 0: true iff TP=2 split DSpark opened symmetrically on peer ranks
    taps_symmetric: bool = true, // follower ranks: synced from rank 0 on chunk/prefill_many steps
    tap_form: fw.Taps = .{ .buf = 0 }, // TF_INKLING2_TAP48_PRENORM, TF_INKLING2_TAP_SHIFT
    taps_p: ?cuda.DeviceBuffer = null,
    taps_d: ?cuda.DeviceBuffer = null,
    held: ?cuda.DeviceBuffer = null,
    helds: []Held = &.{},
    chunk_taps: []ChunkTap = &.{},
    pass_rows: usize = prompt_rows, // the most rows one prompt pass takes (prompt_rows or wide_rows)
    tail_merge: bool = false, // TF_INKLING2_TAIL_MERGE: no last pass under the tiled expert kernels' rows (tailAt)
    batch_sample: bool = true, // TF_INKLING2_BATCH_SAMPLE: batch all sampled streams in verifyShared into one gather/draw/sync
    burst: BurstConfig = .{}, // wide copy-burst settings (Lever #4)
    prefill_many_on: bool = true, // TF_INKLING2_PREFILL_MANY: pack concurrent prompts/warm-turns up to pass_rows
    piggyback_mode: PiggybackMode = .auto, // TF_INKLING2_PIGGYBACK_DECODE: auto/0/1
    piggyback_on: bool = false, // resolved piggyback activation after inspecting prompt activation quant flags
    interactive_chunk: usize = default_interactive_chunk, // TF_INKLING2_INTERACTIVE_CHUNK when other streams decode

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, rank: usize, world: usize, o: Options) !*Engine {
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        const c = try cfg.Config.read(gpa, io, dir);
        var stream = try cuda.Stream.init(d, false);
        errdefer stream.deinit();
        e.* = .{ .gpa = gpa, .io = io, .d = d, .c = c, .m = try fw.Modules.load(d), .stream = stream, .w = undefined, .shape_p = undefined, .shape_d = undefined, .bp = undefined, .bd = undefined, .capacity = o.capacity, .picks = undefined, .picks_host = &.{}, .smp = undefined, .spans = &.{}, .graphs = undefined, .gengine = .{ .d = d }, .states = .{ .gpa = gpa } };
        errdefer e.m.deinit(); // e's copy: it holds the prompt projections and the scratch reserve grows
        const env = @import("sys").environment;
        e.batch_sample = try env.read(bool, "TF_INKLING2_BATCH_SAMPLE", true);
        const f8: weights.Fp8Load = .{
            .k = &e.m.ops,
            .dense = try env.read(bool, "TF_INKLING2_DENSE_FP8", false),
            .dense_q4 = try env.read(bool, "TF_INKLING2_DENSE_Q4", false),
            .kvr_q4 = try env.read(bool, "TF_INKLING2_KVR_Q4", false),
            .head = try env.read(bool, "TF_INKLING2_HEAD_FP8", false),
            .head_q4_cert = try env.read(bool, "TF_INKLING2_HEAD_Q4_CERT", false),
            .router_q8 = try env.read(bool, "TF_INKLING2_ROUTER_Q8", false),
        };
        e.w = try weights.loadWith(gpa, io, d, &e.m.dense, stream, dir, c, rank, world, f8, o.load);
        errdefer e.w.deinit();
        const lp = e.m.launches;
        const mib = 1 << 20;
        std.log.info("inkling2: TF_INKLING2_PDL={d}: decode kernels {s}", .{ @intFromBool(lp.pdl), if (lp.pdl) "launch dependent (griddepcontrol, the same bits)" else "launch plain" });
        if (lp.l2_stage) std.log.info("inkling2: TF_INKLING2_L2_STAGE=1: decode stages each layer's 8-bit o and its router into L2 from the side stream (hints, the same bits)", .{});
        std.log.info("inkling2: TF_INKLING2_MOE_PIPE={d}: {s}", .{ @intFromBool(e.m.ops.moe_pipe), if (e.m.ops.moe_pipe) "prompt experts exchanges run in row chunks beside their slot combines (the same bits)" else "prompt experts exchanges follow their slot combines" });
        if (e.m.ops.moe_half) std.log.info("inkling2: TF_INKLING2_MOE_HALF=1: prompt experts swaps run beside the combine of the rank's own rows (the same bits)", .{});
        std.log.info("inkling2: TF_INKLING2_ROW_REDUCE={d}: {s}", .{ @intFromBool(e.m.ops.row_reduce), if (e.m.ops.row_reduce) "ordered prompt reduces own whole rows (no column split or join, the same bits)" else "ordered prompt reduces own column slices" });
        std.log.info("inkling2: TF_INKLING2_ROUTER_TILES2={d}: {s}", .{ @intFromBool(e.m.ops.tiles2), if (e.m.ops.tiles2) "prompt rows' router row dots take tf_ink2_rowdot_tiles2 (the same bits)" else "prompt rows' router row dots take tf_ink2_rowdot_tiles" });
        std.log.info("inkling2: TF_INKLING2_Q8_MERGE={d}: {s}", .{ @intFromBool(e.m.ops.q8_merge), if (e.m.ops.q8_merge) "a decode row's 8-bit q, gate, r, k and v run as one grid (the same bits)" else "a decode row's 8-bit projections run as separate launches" });
        if (lp.l2_prefetch > 0) {
            if (e.w.dense_fp8) {
                std.log.info("inkling2: TF_INKLING2_L2_PREFETCH=1: each next layer's 8-bit q into L2 from the side stream, at most {d} of the L2's {d} MiB (persisting max {d} MiB, none set aside)", .{ lp.l2_prefetch / mib, lp.l2 / mib, lp.persisting_l2 / mib });
            } else std.log.info("inkling2: TF_INKLING2_L2_PREFETCH=1 but q is not 8-bit (TF_INKLING2_DENSE_FP8=0): nothing to prefetch", .{});
        }
        const heads = e.w.share.heads.len();
        const kv = e.w.share.kv.len();
        e.burst = try burstConfigFromEnv(e.w.is_modelopt);
        if (e.burst.copy_burst) {
            std.log.info("inkling2: wide copy-burst ON ({s}, max_rows={d}, first_rows={d}, confident_match={d}, logit_stripe={d})", .{
                if (e.w.is_modelopt) "ModelOpt NVFP4 0-ULP guarded" else "EXL3",
                e.burst.max_rows,
                e.burst.first_rows,
                e.burst.copy_match,
                logit_stripe,
            });
        } else if (e.burst.copy_drafts) {
            std.log.info("inkling2: copy drafts ON, wide copy-burst OFF (TF_INKLING2_COPY_BURST=0, max_rows={d}, confident_match={d})", .{ e.burst.max_rows, e.burst.copy_match });
        }
        e.pass_rows = try passRows(&e.w);
        e.tail_merge = try @import("sys").environment.read(bool, "TF_INKLING2_TAIL_MERGE", true);
        if (e.tail_merge) std.log.info("inkling2: TF_INKLING2_TAIL_MERGE=1: a prompt whose last pass would take under {d} rows takes one grid step before it, so the last pass stays on the tiled expert kernels (its rows' bits change)", .{@import("experts.zig").prompt_from});
        std.log.info("inkling2: TF_INKLING2_PROMPT_ROWS={d}: a prompt pass takes up to {d} rows (the cache's grid {d})", .{ e.pass_rows, e.pass_rows, prompt_rows });
        // Decode logits and sampler scratch stay striped at logit_stripe (32) rows so wide copy bursts (64..256)
        // never allocate a multi-hundred-MiB logit buffer. e.bp.logits borrows e.bd.logits (32 rows) so prefill_many
        // (<= 16 last rows) and <= 32-row piggybacked decode+prefill passes extract logits in one lm_head call with
        // zero extra VRAM (wider piggybacked passes stripe via runHead just like verifyShared).
        e.shape_p = .{ .rows = e.pass_rows, .context = o.capacity, .heads = heads, .kv = kv, .logit_rows = logit_stripe, .kv8 = o.kv8, .kv4 = o.kv4 };
        e.shape_d = .{ .rows = shared_rows, .context = o.capacity, .heads = heads, .kv = kv, .logit_rows = logit_stripe, .ring_rows = e.pass_rows, .kv8 = o.kv8, .kv4 = o.kv4 };
        errdefer {
            for (e.parts.items) |*b| b.free();
            e.parts.deinit(gpa);
        }
        const slots = partialSlots(&e.c, e.pass_rows, heads, o.capacity);
        const shared = try fw.partialsFor(d, &e.parts, gpa, slots);
        e.bd = try fw.Buffers.init(gpa, d, &e.w, e.shape_d, shared);
        errdefer e.bd.deinit();
        e.bp = try fw.Buffers.initWith(gpa, d, &e.w, e.shape_p, shared, e.bd.logits);
        errdefer e.bp.deinit();
        const hist_rows = @max(shared_rows, e.burst.max_rows);
        e.hist = .{ .base = 0, .rows = hist_rows, .kvw = kv * c.head_dim, .hidden = c.hidden };
        e.hist_buf = try cuda.DeviceBuffer.alloc(d, @as(usize, c.layers) * e.hist.layerBytes());
        errdefer e.hist_buf.free();
        e.hist.base = e.hist_buf.ptr;
        if (e.w.is_modelopt) {
            e.m.moe_modelopt = try modelopt.Kernels.load(d, if (o.sms > 0) o.sms else 48);
            if (try @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_TC", false)) {
                if (e.m.moe_modelopt.?.loadTc(d)) {
                    std.log.info("inkling2: TF_INKLING2_PREFILL_TC=1, prompt experts on the block-scaled FP4 mma (lossy)", .{});
                } else |err| std.log.warn("inkling2: TF_INKLING2_PREFILL_TC=1 but the sm_12xa experts did not load ({s}); exact prompt experts", .{@errorName(err)});
            }
        }
        if (e.w.bf16_dense) { // ModelOpt, or EXL3 routed experts beside the source's BF16 dense weights
            if (e.w.dense_fp8) {
                // the projections are 8-bit already: TF_INKLING2_ATTN_FP8's e4m3 copies would duplicate them
                if (e.w.dense_q4) {
                    if (e.w.kvr_q4) {
                        std.log.info("inkling2: TF_INKLING2_DENSE_Q4=1 TF_INKLING2_KVR_Q4=1, q, k, v, r, gate and o are asym group-32 INT4 (5.0 bpw), bf16 freed (lossy)", .{});
                    } else {
                        std.log.info("inkling2: TF_INKLING2_DENSE_Q4=1, q, gate and o are asym group-32 INT4 (5.0 bpw), k, v and r stay 8-bit, bf16 freed (lossy)", .{});
                    }
                } else {
                    std.log.info("inkling2: TF_INKLING2_DENSE_FP8=1, q, k, v, r, gate and o are 8-bit (int8, a scale a 128-column group), bf16 freed (lossy)", .{});
                }
            } else if (try @import("sys").environment.read(bool, "TF_INKLING2_ATTN_FP8", false)) {
                try e.w.quantizeAttention(&e.m.ops, stream);
                std.log.info("inkling2: TF_INKLING2_ATTN_FP8=1, decode rows read e4m3 q, gate and o (lossy)", .{});
            }
            if (e.w.router_q8) std.log.info("inkling2: TF_INKLING2_ROUTER_Q8=1, 48L router weights are 8-bit (int8 g128), bf16 freed (lossy)", .{});
            if (e.w.head_fp8) {
                if (e.w.head_q4 != null) {
                    std.log.info("inkling2: TF_INKLING2_HEAD_FP8=1 TF_INKLING2_HEAD_Q4_CERT=1, certified g128 INT4 pre-screen + bit-exact Q8 rescore + predicated Q8 fallback for greedy decode", .{});
                } else {
                    std.log.info("inkling2: TF_INKLING2_HEAD_FP8=1, the head's rows are 8-bit (int8, a scale a 128-column group), bf16 freed (lossy)", .{});
                }
            }
            e.m.bf16_gemm = fw.Bf16Prompt.init(gpa, d) catch |err| blk: {
                std.log.warn("inkling2: bf16 prompt projections on rowdot ({s})", .{@errorName(err)});
                break :blk null;
            };
            if (e.w.dense_fp8 and e.m.bf16_gemm != null) e.m.q8_prompt = try fw.Q8Prompt.init(d, e.w.layers);
        } else {
            for (e.w.layers) |l| for ([_]weights.Linear{ l.attn.q, l.attn.k, l.attn.v, l.attn.r, l.attn.gate, l.attn.o }) |x| try e.m.dense.reserve(stream, x.exl3);
            try e.m.dense.reserve(stream, e.w.head.exl3); // scratch grown now, so nothing allocates inside a graph capture
            // without cuBLASLt, prompt rows keep the decode kernels
            e.m.prompt = @import("prompt_dense.zig").Prompt.of(gpa, d, e.m.ops.prompt_tail, e.pass_rows, e.w.layers) catch |err| blk: {
                std.log.warn("inkling2: prompt projections on the decode kernels ({s})", .{@errorName(err)});
                break :blk null;
            };
            for (e.w.layers) |l| for ([_]weights.Linear{ l.attn.k, l.attn.v, l.attn.r }) |x| try e.m.side.dense.reserve(stream, x.exl3);
        }
        // Lever #5 knobs: resolved after prompt modules (moe_modelopt.tc, bf16_gemm.mxfp8_on, experts.mxfp8) are initialized.
        e.prefill_many_on = try env.read(bool, "TF_INKLING2_PREFILL_MANY", true);
        e.piggyback_mode = piggybackModeFromWord(try env.read(?u64, "TF_INKLING2_PIGGYBACK_DECODE", null));
        e.interactive_chunk = @min(e.pass_rows, @as(usize, try env.read(u32, "TF_INKLING2_INTERACTIVE_CHUNK", default_interactive_chunk)));
        const qf = e.quantFlags();
        e.piggyback_on = resolvePiggyback(e.piggyback_mode, qf);
        std.log.info("inkling2: TF_INKLING2_PREFILL_MANY={d}: {s}", .{ @intFromBool(e.prefill_many_on), if (e.prefill_many_on) "batched multi-stream prefill/warm-turns up to pass_rows" else "serial single-stream prefill" });
        if (e.piggyback_mode == .on and !isLosslessPromptActivations(qf)) {
            std.log.warn("inkling2: TF_INKLING2_PIGGYBACK_DECODE=1 forced with lossy prompt activation quant (modelopt_tc={}, dense_mxfp8={}, exl3_mxfp8={}); piggybacked decode rows will not preserve 0-ULP decode parity", .{ qf.modelopt_tc, qf.dense_mxfp8, qf.exl3_mxfp8 });
        } else if (e.piggyback_mode == .auto and !e.piggyback_on) {
            std.log.info("inkling2: TF_INKLING2_PIGGYBACK_DECODE=auto -> off (lossy prompt quant active: modelopt_tc={}, dense_mxfp8={}, exl3_mxfp8={}); using interactive chunk interleaving ({d} rows) for 0-ULP decode parity", .{ qf.modelopt_tc, qf.dense_mxfp8, qf.exl3_mxfp8, e.interactive_chunk });
        } else {
            std.log.info("inkling2: TF_INKLING2_PIGGYBACK_DECODE={s} -> {s} (lossless={}; interactive_chunk={d})", .{ @tagName(e.piggyback_mode), if (e.piggyback_on) "on" else "off", isLosslessPromptActivations(qf), e.interactive_chunk });
        }
        e.vision = o.vision;
        if (o.vision != null and rank == 0) e.tower = try vision.Tower.load(gpa, io, d, dir, c.vision, pictures.picture_tokens);
        errdefer if (e.tower) |t| t.deinit();
        e.picks = try cuda.DeviceBuffer.alloc(d, world * pickStride(logit_stripe));
        errdefer e.picks.free();
        e.picks_host = try gpa.alloc(u8, world * pickStride(logit_stripe));
        errdefer gpa.free(e.picks_host);
        e.smp = try sampler.Sampler.init(d, e.w.padded_vocab, logit_stripe);
        errdefer e.smp.deinit();
        e.spans = try gpa.alloc(shard.Span, world);
        errdefer gpa.free(e.spans);
        const u = e.w.units();
        for (e.spans, 0..) |*sp, q| sp.* = (try shard.Share.ofUnits(&e.c, e.w.padded_vocab, u[0], u[1], q, world)).vocab;
        e.graphs = .init(gpa, e.gengine.engine(), .{});
        errdefer e.graphs.deinit();
        e.graphs.name = "inkling2 decode";
        try e.stream.synchronize();
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.stream.synchronize() catch {};
        e.graphs.deinit();
        e.states.deinit();
        if (e.tower) |t| t.deinit();
        pictures.freeRows(e.gpa, e.rows);
        if (e.st) |*s| s.deinit();
        e.gpa.free(e.first_lp);
        e.gpa.free(e.seqs);
        e.gpa.free(e.spans);
        e.smp.deinit();
        e.gpa.free(e.picks_host);
        e.picks.free();
        for ([_]?cuda.DeviceBuffer{ e.sites, e.backup, e.taps_p, e.taps_d, e.held }) |b| if (b) |x| {
            var y = x;
            y.free();
        };
        e.gpa.free(e.cuts);
        e.gpa.free(e.helds);
        e.gpa.free(e.chunk_taps);
        e.hist_buf.free();
        e.bp.deinit();
        e.bd.deinit();
        for (e.parts.items) |*b| b.free();
        e.parts.deinit(e.gpa);
        e.w.deinit();
        e.m.deinit();
        e.stream.deinit();
        const gpa = e.gpa;
        gpa.destroy(e);
    }

    /// Bytes one more stream takes on this rank: its slot's rings and conv states, its image rows.
    pub fn seqBytes(e: *const Engine) u64 {
        const rows: u64 = if (e.vision) |l| pictures.slotBytes(l, e.c.hidden) else 0;
        return fw.slotBytes(&e.c, e.shape_d) + rows + e.backupSlotBytes() + if (e.taps_on) window_rows * fw.tapRowBytes(&e.c) else 0;
    }

    fn backupSlotBytes(e: *const Engine) usize {
        return @as(usize, e.c.layers) * 3 * (2 * e.hist.kvw + 2 * e.hist.hidden) * 4;
    }

    /// The largest all-gather a rank sends (a prompt call's fp32 partial): RoCE writes take every gather up to it.
    /// Kept at prompt_rows' at TF_INKLING2_PROMPT_ROWS=4096: a wider call's prompt exchange is the ordered one (on by
    /// default), whose all-gather is its bf16 slices (4,096 x 4,608 / 2 x 2 bytes at TP=2, under this); with
    /// TF_INKLING2_ORDERED_EXCHANGE=0 a wider call's fp32 gather goes to NCCL.
    pub fn roceBytes(e: *const Engine) usize {
        _ = e.pass_rows;
        const full = prompt_rows * @as(usize, e.c.hidden) * 4;
        const bf16_full = prompt_rows * @as(usize, e.c.hidden) * 2;
        return if (e.w.share.world >= 4) @min(full, bf16_full) else full;
    }

    fn convBytes(e: *const Engine) usize {
        return @as(usize, e.c.layers) * 2 * 3 * (e.shape_d.kv * e.c.head_dim + e.c.hidden) * 4;
    }

    /// Every slot's caches for `slots` streams, made once (the host's admission decides how many).
    pub fn reserve(e: *Engine, slots: usize) !void {
        if (e.st != null) return if (e.seqs.len == slots) {} else error.Inkling2Reserved;
        e.st = try fw.State.init(e.gpa, e.d, &e.c, e.shape_d, slots);
        errdefer {
            e.st.?.deinit();
            e.st = null;
        }
        if (e.vision) |l| e.rows = try pictures.makeRows(e.gpa, e.d, l, slots, e.c.hidden);
        e.seqs = try e.gpa.alloc(Seq, slots);
        @memset(e.seqs, .{});
        e.first_lp = try e.gpa.alloc(?lanes.LogprobRow, slots);
        @memset(e.first_lp, null);
        try e.makeRollback(slots);
    }

    /// Every (layer, site)'s rewind entry, each slot's backup, and the slots' cut and held records.
    fn makeRollback(e: *Engine, slots: usize) !void {
        const st = &e.st.?;
        const layers: usize = e.c.layers;
        e.n_sites = layers * 4;
        const table = try e.gpa.alloc(ops.RewindSite, e.n_sites);
        defer e.gpa.free(table);
        var backup_off: usize = 0;
        for (0..layers) |i| for (0..4) |j| {
            const w = e.hist.width(j);
            table[i * 4 + j] = .{ .state = st.conv[i][j], .hist = @intCast(e.hist.offset(i, j)), .backup = @intCast(backup_off), .c = @intCast(w) };
            backup_off += 3 * w * 4;
            e.widest = @max(e.widest, w);
        };
        e.backup_slot = backup_off;
        std.debug.assert(backup_off == e.backupSlotBytes());
        e.sites = try cuda.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(table));
        e.backup = try cuda.DeviceBuffer.alloc(e.d, slots * e.backup_slot);
        e.cuts = try e.gpa.alloc(Cut, slots);
        @memset(e.cuts, .{});
        e.helds = try e.gpa.alloc(Held, slots);
        @memset(e.helds, .{});
        e.chunk_taps = try e.gpa.alloc(ChunkTap, slots);
        @memset(e.chunk_taps, .{});
        if (e.taps_on) e.held = try cuda.DeviceBuffer.alloc(e.d, slots * window_rows * fw.tapRowBytes(&e.c));
    }

    /// From now on this rank taps its rows for a drafter (rank 0, before any stream opens).
    pub fn prepareTaps(e: *Engine) !void {
        if (e.taps_on) return;
        const rb = fw.tapRowBytes(&e.c);
        e.taps_p = try cuda.DeviceBuffer.alloc(e.d, e.pass_rows * rb);
        e.taps_d = try cuda.DeviceBuffer.alloc(e.d, shared_rows * rb);
        if (e.st != null) e.held = try cuda.DeviceBuffer.alloc(e.d, e.seqs.len * window_rows * rb);
        e.graphs.deinit(); // a graph captured before the taps holds none of their launches
        e.graphs = .init(e.gpa, e.gengine.engine(), .{});
        e.graphs.name = "inkling2 decode";
        const env = @import("sys").environment;
        e.tap_form = .{ .buf = 0, .prenorm48 = try env.read(bool, "TF_INKLING2_TAP48_PRENORM", false), .shift = try env.read(bool, "TF_INKLING2_TAP_SHIFT", false) };
        std.log.info("inkling2: DSpark taps: layers 5..41 {s}, tap 48 {s}", .{ if (e.tap_form.shift) "outputs" else "inputs", if (e.tap_form.prenorm48) "before the final norm" else "the final normed row" });
        e.taps_on = true;
    }

    /// Rows [row, row + n) of the last call's taps (`src`) as the slot's own rows at positions [at, at + n).
    fn holdRows(e: *Engine, slot: u32, src: u64, row: usize, at: u64, n: usize) !void {
        if (n > window_rows) return error.WindowTooWide;
        const rb = fw.tapRowBytes(&e.c);
        const h = e.held orelse return error.UnpreparedInkling2Taps;
        const view: cuda.DeviceBuffer = .{ .d = e.d, .ptr = h.ptr + slot * window_rows * rb, .len = n * rb, .borrowed = true };
        try view.copyFrom(0, src + row * rb, n * rb, e.stream.handle);
        e.helds[slot] = .{ .at = at, .rows = n };
    }

    pub fn maxWindowRows(e: *const Engine) usize {
        return e.burst.max_rows;
    }

    pub fn maxBatchRows(e: *const Engine) usize {
        return @max(shared_rows, e.burst.max_rows);
    }

    /// Active prompt-path activation quantization flags for this loaded engine.
    pub fn quantFlags(e: *const Engine) QuantFlags {
        return .{
            .modelopt_tc = e.w.is_modelopt and e.m.moe_modelopt != null and e.m.moe_modelopt.?.tc != null,
            .dense_mxfp8 = e.w.dense_fp8 and e.m.bf16_gemm != null and e.m.bf16_gemm.?.mxfp8_on,
            .exl3_mxfp8 = !e.w.is_modelopt and e.m.experts.mxfp8 != null,
        };
    }

    /// True iff prompt passes keep BF16 activations without FP4/MXFP8 activation quantization.
    pub fn piggybackIsLossless(e: *const Engine) bool {
        return isLosslessPromptActivations(e.quantFlags());
    }

    /// Tapped rows [start, start + count) of `slot`: its own held rows, its last wide verify window's rows
    /// (served directly from `taps_d`/`taps_p` while no later forward has run), or its last prompt/mixed call's;
    /// a device pointer to bf16 [count][taps][hidden].
    pub fn features(e: *const Engine, slot: u32, start: u64, count: u32) !u64 {
        if (!e.taps_on) return error.UnpreparedInkling2Taps;
        if (slot >= e.helds.len) return error.Inkling2NoSlot;
        const rb = fw.tapRowBytes(&e.c);
        const hd = e.helds[slot];
        if (start >= hd.at and start + count <= hd.at + hd.rows) return e.held.?.ptr + slot * window_rows * rb + (start - hd.at) * rb;
        if (slot < e.cuts.len) {
            const ct = e.cuts[slot];
            if (ct.gen == e.gen and start >= ct.base and start + count <= ct.base + ct.rows) {
                const buf = (if (ct.from_bp) e.taps_p else e.taps_d) orelse return error.UnpreparedInkling2Taps;
                return buf.ptr + (ct.row0 + (start - ct.base)) * rb;
            }
        }
        if (slot < e.chunk_taps.len) if (lookupChunkTap(e.chunk_taps[slot], e.gen, start, count)) |row_off| {
            return e.taps_p.?.ptr + row_off * rb;
        };
        return error.Inkling2TapsNotHeld;
    }

    /// `slot`'s last verified window keeps its first `n` rows: its length and conv states roll back to them (its
    /// caches' rows past them are written over by later rows). Right after the verify only.
    pub fn keepRows(e: *Engine, slot: u32, n: usize) !void {
        if (slot >= e.cuts.len) return error.Inkling2NoSlot;
        const ct = e.cuts[slot];
        if (n == 0 or n > ct.rows) return error.Inkling2KeepPath;
        if (n == ct.rows) return;
        if (ct.gen != e.gen or e.st.?.pos[slot] != ct.base + ct.rows) return error.Inkling2NoRollback;
        try ops.rewind(&e.m.ops, e.stream, e.sites.?.ptr, e.n_sites, e.widest, e.backup.?.ptr + slot * e.backup_slot, e.hist.base, slot, ct.row0, n);
        e.st.?.pos[slot] = ct.base + n;
        e.cuts[slot].rows = n;
        if (e.taps_on and e.helds[slot].at == ct.base) e.helds[slot].rows = @min(e.helds[slot].rows, n);
    }

    /// The slot's conv states into its backup (before a window that may be cut).
    fn backupSlot(e: *Engine, slot: u32) !void {
        var a: cuda.Args = .{};
        a.add(e.sites.?.ptr);
        a.add(e.backup.?.ptr + slot * e.backup_slot);
        a.add(@as(i32, @intCast(slot)));
        try cuda.launch.launch(e.m.mtp.backup, .{ .grid = .{ .x = @intCast((e.widest + 127) / 128), .y = @intCast(e.n_sites) }, .block = .{ .x = 128 } }, e.stream, &a);
    }

    pub fn slotCount(e: *const Engine) usize {
        return e.seqs.len;
    }

    pub fn bind(e: *Engine, slot: u32) !void {
        if (slot >= e.seqs.len) return error.Inkling2NoSlot;
        e.slot = slot;
    }

    /// The bound slot's committed length: the pending token sits there, a window's row r draws position pos + 1 + r.
    pub fn pos(e: *const Engine) usize {
        return e.st.?.pos[e.slot];
    }

    /// A new request on the bound slot with `sampling` (null or temperature 0: greedy).
    pub fn begin(e: *Engine, s: ?sampler.Sampling) void {
        e.beginWithLogprobs(s, null);
    }

    /// A new request on the bound slot with `sampling` and optional HTTP `logprobs` top-k count (0..20).
    pub fn beginWithLogprobs(e: *Engine, s: ?sampler.Sampling, logprobs: ?u8) void {
        e.seqs[e.slot] = .{ .sampling = sampler.check(s), .logprobs = if (logprobs) |k| @min(k, lanes.logprob.max_top) else null };
        if (e.slot < e.first_lp.len) e.first_lp[e.slot] = null;
        if (e.rows.len > 0) e.rows[e.slot].spans.clearRetainingCapacity(); // a new request splices nothing until told
    }

    /// Rank 0's token-0 logprob row for `slot` (null if the request did not ask for logprobs or has not prefilled).
    pub fn firstLogprob(e: *const Engine, slot: u32) ?lanes.LogprobRow {
        if (slot >= e.first_lp.len) return null;
        return e.first_lp[slot];
    }

    /// The bound slot's pictures for its next prompt pass: rank 0 encodes them (`pics`), every rank gets the rows.
    pub fn images(e: *Engine, pics: ?[]const image.Prepared, spans: []const vision.Span) !void {
        const l = e.vision orelse return error.NoVision;
        if (e.rows.len == 0) return error.Inkling2Reserved;
        const total = try pictures.checkSpans(spans, l);
        const r = &e.rows[e.slot];
        r.spans.clearRetainingCapacity();
        if (e.tower) |t| {
            const ps = pics orelse return error.ImagePlaceholders;
            if (ps.len != spans.len) return error.ImagePlaceholders;
            for (ps, spans) |p, sp| try t.encode(e.stream, p, r.buf.ptr + @as(u64, sp.row) * e.c.hidden * 2);
        } else if (e.exchange == .local) return error.NoVision;
        switch (e.exchange) {
            .local => {},
            .nccl => |x| try x.lib.check(x.lib.api.ncclBroadcast(r.buf.ptr, r.buf.ptr, @as(usize, total) * e.c.hidden * 2, .u8, 0, x.comm, e.stream.handle), "ncclBroadcast"),
        }
        try r.spans.appendSlice(e.gpa, spans);
    }

    /// True iff all TP ranks agree on `f.taps != null` (no drafter, or split TP=2 DSpark opened on every rank).
    pub fn tapsSymmetric(e: *const Engine) bool {
        if (e.w.share.rank == 0) return !e.taps_on or e.taps_split;
        return e.taps_symmetric;
    }

    fn forward(e: *Engine, b: *fw.Buffers, shape: fw.Shape) fw.Forward {
        return .{ .d = e.d, .m = &e.m, .w = &e.w, .b = b, .shape = shape, .stream = e.stream, .exchange = e.exchange, .taps_symmetric = e.tapsSymmetric() };
    }

    /// Up to `rows` rows (prompt_rows, or pass_rows when no kept mark falls inside) of the bound slot's prompt from
    /// `start` (a grid step; 0: a fresh pass); the first token once it ends the prompt.
    pub fn prefillChunk(e: *Engine, ids: []const u32, start: usize, rows: usize) !?u32 {
        const st = &e.st.?;
        const max_win = e.maxWindowRows();
        if (ids.len == 0 or ids.len + max_win >= e.capacity) return error.PromptTooLong;
        if (start >= ids.len or rows == 0 or rows > e.pass_rows) return error.BadChunk;
        if (start == 0) try st.clearSlot(&e.c, e.d, e.slot, e.stream) else if (start != st.pos[e.slot]) return error.BadChunk;
        e.states.overwrite(e.slot, start); // slot-bound states past `start` expire; detached CoW states are preserved
        const end = @min(ids.len, start + rows);
        try st.ensureWritablePages(e.d, e.stream, e.slot, start, end + max_win, &e.states);
        try st.syncPageTable(e.stream);
        var f = e.forward(&e.bp, e.shape_p);
        f.last_logits = true;
        // Short prompts / warm turns (< 128 uncached rows) use exact_mode so solo prefillChunk matches
        // batched prefillMany (0-ULP conc=1 == conc=N) while preserving prompt striping (f.decode = false).
        f.exact_mode = (end - start) < @import("experts.zig").prompt_from;
        // a deep call's global layers attend in query stripes; only past even that does a call take fewer rows
        const heads = e.shape_p.heads;
        const sp = fw.stride(&e.c, end - 1);
        const most = if (fw.stripeRows(&e.c, end - start, heads, sp, e.bp.parts.slots) != null) e.pass_rows else @max(1, e.bp.parts.slots / (heads * sp));
        var at = start;
        var n: usize = 0;
        while (at < end) : (at += n) {
            n = @min(end - at, most);
            const item = [_]fw.Item{.{ .slot = e.slot, .ids = @ptrCast(ids[at..][0..n]) }};
            var g = f;
            g.skip_logits = at + n < ids.len; // only the prompt's last call has a draw to make
            if (e.rows.len > 0 and e.rows[e.slot].spans.items.len > 0) g.images = .{ .rows = e.rows[e.slot].buf.ptr, .spans = e.rows[e.slot].spans.items, .lo = at };
            if (e.taps_on) g.taps = .{ .buf = e.taps_p.?.ptr, .row0 = at - start, .prenorm48 = e.tap_form.prenorm48, .shift = e.tap_form.shift };
            e.gen += 1;
            try g.run(st, &item);
        }
        if (e.taps_on) {
            e.chunk_taps[e.slot] = .{ .row0 = 0, .at = start, .rows = end - start, .gen = e.gen };
            // the prompt's last row, for the first draft: the slot's own (the next forward overwrites the chunk's)
            if (end == ids.len) try e.holdRows(e.slot, e.taps_p.?.ptr, end - 1 - start, end - 1, 1);
        }
        if (end < ids.len) return null;
        var t: [1]u32 = undefined;
        try e.draw(&e.bp, 0, 1, ids.len, e.seqs[e.slot].sampling, &t); // the last row's logits sit at row 0
        if (e.seqs[e.slot].logprobs) |lp_k| {
            var lp_row: [1]lanes.LogprobRow = undefined;
            const ks = [_]u8{lp_k};
            try e.computeLogprobs(&e.bp, 1, &t, &ks, &lp_row);
            if (e.w.share.rank == 0) e.first_lp[e.slot] = lp_row[0];
        } else if (e.slot < e.first_lp.len) {
            e.first_lp[e.slot] = null;
        }
        return t[0];
    }

    /// Several streams' prompts or resumed warm-turns packed into one `Forward.stage` pass (up to `pass_rows` total
    /// uncached tokens): reads MoE weights once for the whole batch and extracts each stream's last-row logits via
    /// `logit_spans` into borrowed `e.bp.logits` (`parts.len <= max_shared = 16 <= logit_stripe = 32`).
    /// Detached CoW snapshots restore on any slot before page allocation so shared snaps cannot be evicted mid-batch.
    pub fn prefillMany(e: *Engine, parts: []const PromptPart) !void {
        const st = &e.st.?;
        if (parts.len == 0 or parts.len > max_shared) return error.WindowTooWide;
        const max_win = e.maxWindowRows();
        var total_rows: usize = 0;
        for (parts, 0..) |p, i| {
            if (p.slot >= e.seqs.len) return error.Inkling2NoSlot;
            for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
            if (p.ids.len == 0 or p.start + p.ids.len != p.total_len) return error.BadChunk;
            if (p.total_len + max_win >= e.capacity) return error.PromptTooLong;
            if (p.from != 0) {
                const w = e.states.where(p.from) orelse return error.SnapshotStale;
                if (w.at != p.start or (!w.detached and w.slot != p.slot)) return error.BadChunk;
            } else if (p.start != 0) return error.BadChunk;
            total_rows += p.ids.len;
        }
        if (total_rows == 0 or total_rows > e.pass_rows) return error.BadChunk;

        // Phase 1: restore/clear all slots before allocating writable pages so shared snapshots cannot be evicted mid-batch.
        for (parts) |p| {
            if (p.from != 0) {
                try e.bind(p.slot);
                try e.restoreState(p.from);
            } else {
                try st.clearSlot(&e.c, e.d, p.slot, e.stream);
            }
            e.states.overwrite(p.slot, p.start);
        }
        // Phase 2: CoW-isolate and allocate writable pages for every stream's uncached delta + decode headroom.
        for (parts) |p| {
            try st.ensureWritablePages(e.d, e.stream, p.slot, p.start, p.total_len + max_win, &e.states);
        }
        try st.syncPageTable(e.stream);

        var items: [max_shared]fw.Item = undefined;
        var spans: [max_shared]fw.LogitSpan = undefined;
        var row0: usize = 0;
        for (parts, 0..) |p, i| {
            items[i] = .{ .slot = p.slot, .ids = @ptrCast(p.ids) };
            spans[i] = .{ .row0 = @intCast(row0 + p.ids.len - 1), .count = 1 };
            row0 += p.ids.len;
        }
        var f = e.forward(&e.bp, e.shape_p);
        f.logit_spans = spans[0..parts.len];
        f.exact_mode = blk: {
            for (parts) |p| if (p.ids.len >= @import("experts.zig").prompt_from) break :blk false;
            break :blk true;
        };
        if (e.taps_on) f.taps = .{ .buf = e.taps_p.?.ptr, .row0 = 0, .prenorm48 = e.tap_form.prenorm48, .shift = e.tap_form.shift };
        e.gen += 1;
        try f.run(st, items[0..parts.len]);

        if (e.taps_on) {
            var off: usize = 0;
            for (parts) |p| {
                e.chunk_taps[p.slot] = .{ .row0 = off, .at = p.start, .rows = p.ids.len, .gen = e.gen };
                try e.holdRows(p.slot, e.taps_p.?.ptr, off + p.ids.len - 1, p.total_len - 1, 1);
                off += p.ids.len;
            }
        }

        const all_greedy = blk: {
            for (parts) |p| if (e.seqs[p.slot].sampling != null) break :blk false;
            break :blk true;
        };
        var drawn: [max_shared]u32 = undefined;
        if (all_greedy) {
            try e.draw(&e.bp, 0, parts.len, 0, null, drawn[0..parts.len]);
            for (parts, 0..) |p, k| p.first.* = drawn[k];
        } else {
            for (parts, 0..) |p, k| {
                var one: [1]u32 = undefined;
                try e.draw(&e.bp, k, 1, p.total_len, e.seqs[p.slot].sampling, &one);
                drawn[k] = one[0];
                p.first.* = one[0];
            }
        }

        const any_lp = blk: {
            for (parts) |p| if (e.seqs[p.slot].logprobs != null) break :blk true;
            break :blk false;
        };
        if (any_lp) {
            var ks: [max_shared]u8 = undefined;
            var lp_all: [max_shared]lanes.LogprobRow = undefined;
            for (parts, 0..) |p, k| ks[k] = e.seqs[p.slot].logprobs orelse 0;
            try e.computeLogprobs(&e.bp, parts.len, drawn[0..parts.len], ks[0..parts.len], lp_all[0..parts.len]);
            if (e.w.share.rank == 0) {
                for (parts, 0..) |p, k| {
                    if (p.slot < e.first_lp.len) e.first_lp[p.slot] = if (e.seqs[p.slot].logprobs != null) lp_all[k] else null;
                }
            }
        } else {
            for (parts) |p| {
                if (p.slot < e.first_lp.len) e.first_lp[p.slot] = null;
            }
        }
    }

    /// One prompt chunk (`pf_slot`, `pf_ids = prompt[pf_start..pf_start+pf_ids.len]`, full length `pf_total`,
    /// optional kept state `pf_from`) co-batched with active decode windows `parts` in one `Forward.stage` pass.
    /// Decode windows occupy rows `[0 .. decode_rows)` (recording conv `hist` and rollback `cuts`); the prompt chunk
    /// occupies `[decode_rows .. decode_rows + pf_ids.len)`. Uses borrowed `e.bp.logits` (`logit_stripe = 32`) in one
    /// lm_head pass when `decode_rows + pf_done <= 32`, and stripes via `runHead` + `drawStripe` when wider.
    pub fn prefillWithVerify(
        e: *Engine,
        pf_slot: u32,
        pf_ids: []const u32,
        pf_start: usize,
        pf_total: usize,
        pf_from: u64,
        parts: []const Part,
    ) !?u32 {
        const st = &e.st.?;
        if (parts.len == 0 or parts.len > max_shared) return error.WindowTooWide;
        if (pf_slot >= e.seqs.len) return error.Inkling2NoSlot;
        const max_win = e.maxWindowRows();
        if (pf_ids.len == 0 or pf_start + pf_ids.len > pf_total or pf_total + max_win >= e.capacity) return error.BadChunk;
        if (pf_from != 0) {
            const w = e.states.where(pf_from) orelse return error.SnapshotStale;
            if (w.at != pf_start or (!w.detached and w.slot != pf_slot)) return error.BadChunk;
        } else if (pf_start != 0 and pf_start != st.pos[pf_slot]) return error.BadChunk;

        var items: [max_shared + 1]fw.Item = undefined;
        var base_pos: [max_shared]u64 = undefined;
        var dec_ids: [shared_rows]i32 = undefined;
        var decode_rows: usize = 0;
        for (parts, 0..) |p, i| {
            if (p.ids.len == 0 or p.ids.len > window_rows or decode_rows + p.ids.len > shared_rows or p.out.len < p.ids.len) return error.WindowTooWide;
            if (p.slot == pf_slot) return error.SlotTwice;
            for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
            if (p.slot >= e.seqs.len) return error.Inkling2NoSlot;
            if (st.pos[p.slot] + p.ids.len + 1 > e.capacity) return error.ContextFull;
            base_pos[i] = st.pos[p.slot];
            for (p.ids, 0..) |t, r| dec_ids[decode_rows + r] = @intCast(t);
            items[i] = .{ .slot = p.slot, .ids = dec_ids[decode_rows..][0..p.ids.len] };
            decode_rows += p.ids.len;
        }
        const total_rows = decode_rows + pf_ids.len;
        if (total_rows > e.pass_rows) return error.BadChunk;
        items[parts.len] = .{ .slot = pf_slot, .ids = @ptrCast(pf_ids) };

        // Phase 1: restore/clear prefill slot before any ensureWritablePages can trigger LRU eviction.
        if (pf_from != 0) {
            try e.bind(pf_slot);
            try e.restoreState(pf_from);
        } else if (pf_start == 0) {
            try st.clearSlot(&e.c, e.d, pf_slot, e.stream);
        }
        e.states.overwrite(pf_slot, pf_start);
        // Phase 2: CoW-isolate and allocate writable pages for decode windows and prefill chunk.
        for (parts) |p| try st.ensureWritablePages(e.d, e.stream, p.slot, st.pos[p.slot], st.pos[p.slot] + p.ids.len + max_win, &e.states);
        try st.ensureWritablePages(e.d, e.stream, pf_slot, pf_start, pf_start + pf_ids.len + max_win, &e.states);
        try st.syncPageTable(e.stream);

        for (parts) |p| if (p.ids.len > 1) try e.backupSlot(p.slot);

        const pf_done = pf_start + pf_ids.len == pf_total;
        const striped_head = decode_rows + @intFromBool(pf_done) > logit_stripe;
        var spans: [2]fw.LogitSpan = .{
            .{ .row0 = 0, .count = @intCast(decode_rows) },
            .{ .row0 = @intCast(total_rows - 1), .count = 1 },
        };
        var f = e.forward(&e.bp, e.shape_p);
        f.decode = false;
        f.decode_items = parts.len;
        f.hist = e.hist;
        if (striped_head) {
            f.defer_head = true;
        } else {
            f.logit_spans = if (pf_done) spans[0..2] else spans[0..1];
        }
        if (e.taps_on) f.taps = .{ .buf = e.taps_p.?.ptr, .row0 = 0, .prenorm48 = e.tap_form.prenorm48, .shift = e.tap_form.shift };

        const plan = try f.stage(st, items[0 .. parts.len + 1]);
        try f.launch(st, plan);
        e.gen += 1;

        var r0: usize = 0;
        for (parts) |p| {
            e.cuts[p.slot] = .{ .row0 = r0, .base = st.pos[p.slot], .rows = p.ids.len, .gen = e.gen, .from_bp = true };
            if (e.taps_on) try e.holdRows(p.slot, e.taps_p.?.ptr, r0, st.pos[p.slot], p.ids.len);
            r0 += p.ids.len;
        }
        if (e.taps_on) {
            e.chunk_taps[pf_slot] = .{ .row0 = decode_rows, .at = pf_start, .rows = pf_ids.len, .gen = e.gen };
            if (pf_done) try e.holdRows(pf_slot, e.taps_p.?.ptr, decode_rows + pf_ids.len - 1, pf_total - 1, 1);
        }
        fw.Forward.advance(st, items[0 .. parts.len + 1]);

        var sub: [max_shared]StripePart = undefined;
        if (!striped_head) {
            const nsub = sliceStripeParts(parts, base_pos[0..parts.len], 0, decode_rows, &sub);
            try e.drawStripe(&e.bp, sub[0..nsub], decode_rows, false);
            const any_dec_lp = blk: {
                for (sub[0..nsub]) |sp| if (e.seqs[sp.slot].logprobs != null) break :blk true;
                break :blk false;
            };
            if (any_dec_lp) try e.fillStripeLogprobs(&e.bp, sub[0..nsub], decode_rows);
            if (!pf_done) return null;
            var first_tok: [1]u32 = undefined;
            try e.draw(&e.bp, decode_rows, 1, pf_total, e.seqs[pf_slot].sampling, &first_tok);
            if (e.seqs[pf_slot].logprobs) |lp_k| {
                var lp_row: [1]lanes.LogprobRow = undefined;
                const ks = [_]u8{lp_k};
                try e.computeLogprobsAt(&e.bp, decode_rows, 1, &first_tok, &ks, &lp_row);
                if (e.w.share.rank == 0 and pf_slot < e.first_lp.len) e.first_lp[pf_slot] = lp_row[0];
            } else if (pf_slot < e.first_lp.len) {
                e.first_lp[pf_slot] = null;
            }
            return first_tok[0];
        }

        const h: usize = e.c.hidden;
        var s0: usize = 0;
        while (s0 < decode_rows) : (s0 += logit_stripe) {
            const sn = @min(logit_stripe, decode_rows - s0);
            const nsub = sliceStripeParts(parts, base_pos[0..parts.len], s0, s0 + sn, &sub);
            const stripe_greedy = blk: {
                for (sub[0..nsub]) |sp| if (e.seqs[sp.slot].sampling != null) break :blk false;
                break :blk true;
            };
            const stripe_lp = blk: {
                for (sub[0..nsub]) |sp| if (e.seqs[sp.slot].logprobs != null) break :blk true;
                break :blk false;
            };
            const stripe_top1 = stripe_greedy and !stripe_lp and e.m.ops.q8_tc and e.m.ops.q8_top1 and sn <= ops.q8_tc_rows_max and e.w.head == .q8;
            try f.runHead(e.bp.normed + s0 * h * 2, sn, e.bd.logits.ptr, e.bd.logits.len, stripe_top1);
            try e.drawStripe(&e.bd, sub[0..nsub], sn, stripe_top1);
            if (stripe_lp) try e.fillStripeLogprobs(&e.bd, sub[0..nsub], sn);
        }
        if (!pf_done) return null;
        try f.runHead(e.bp.normed + (total_rows - 1) * h * 2, 1, e.bd.logits.ptr, e.bd.logits.len, false);
        var first_tok: [1]u32 = undefined;
        try e.draw(&e.bd, 0, 1, pf_total, e.seqs[pf_slot].sampling, &first_tok);
        if (e.seqs[pf_slot].logprobs) |lp_k| {
            var lp_row: [1]lanes.LogprobRow = undefined;
            const ks = [_]u8{lp_k};
            try e.computeLogprobs(&e.bd, 1, &first_tok, &ks, &lp_row);
            if (e.w.share.rank == 0 and pf_slot < e.first_lp.len) e.first_lp[pf_slot] = lp_row[0];
        } else if (pf_slot < e.first_lp.len) {
            e.first_lp[pf_slot] = null;
        }
        return first_tok[0];
    }

    /// Several streams' rows in one forward (each on its own slot); graphed for <= logit_stripe (32) rows,
    /// and striped in <= 32-row LM-head + sampling passes for wider batches / wide copy-bursts (up to 256 rows).
    pub fn verifyShared(e: *Engine, parts: []const Part) !void {
        const st = &e.st.?;
        if (parts.len == 0 or parts.len > max_shared) return error.WindowTooWide;
        const max_win = e.maxWindowRows();
        const max_batch = e.maxBatchRows();
        var items: [max_shared]fw.Item = undefined;
        var base_pos: [max_shared]u64 = undefined;
        var ids: [max_decode_rows]i32 = undefined;
        var rows: usize = 0;
        for (parts, 0..) |p, i| {
            if (p.ids.len == 0 or p.ids.len > max_win or rows + p.ids.len > max_batch or p.out.len < p.ids.len) return error.WindowTooWide;
            for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
            if (p.slot >= e.seqs.len) return error.Inkling2NoSlot;
            if (st.pos[p.slot] + p.ids.len + 1 > e.capacity) return error.ContextFull;
            base_pos[i] = st.pos[p.slot];
            for (p.ids, 0..) |t, r| ids[rows + r] = @intCast(t);
            items[i] = .{ .slot = p.slot, .ids = ids[rows..][0..p.ids.len] };
            rows += p.ids.len;
        }
        for (parts) |p| try st.ensureWritablePages(e.d, e.stream, p.slot, st.pos[p.slot], st.pos[p.slot] + p.ids.len + max_win, &e.states);
        try st.syncPageTable(e.stream);
        const use_bp = rows > shared_rows;
        const b: *fw.Buffers = if (use_bp) &e.bp else &e.bd;
        const shape = if (use_bp) e.shape_p else e.shape_d;
        const taps_buf: u64 = if (e.taps_on) (if (use_bp) e.taps_p.?.ptr else e.taps_d.?.ptr) else 0;
        const striped = rows > logit_stripe;
        const all_greedy = blk: {
            for (parts) |p| if (e.seqs[p.slot].sampling != null) break :blk false;
            break :blk true;
        };
        const any_logprobs = blk: {
            for (parts) |p| if (e.seqs[p.slot].logprobs != null) break :blk true;
            break :blk false;
        };
        const fused_top1 = !striped and !any_logprobs and all_greedy and e.m.ops.q8_tc and e.m.ops.q8_top1 and rows <= ops.q8_tc_rows_max and e.w.head == .q8;
        var f = e.forward(b, shape);
        f.decode = true;
        f.greedy_head = fused_top1;
        f.defer_head = striped;
        f.hist = e.hist;
        if (e.taps_on) f.taps = .{ .buf = taps_buf, .prenorm48 = e.tap_form.prenorm48, .shift = e.tap_form.shift };
        const plan = try f.stage(st, items[0..parts.len]);
        // a window that may be cut: its slot's conv states before it (the hist keeps every row's inputs)
        for (parts) |p| if (p.ids.len > 1) try e.backupSlot(p.slot);
        if (!striped) {
            const Body = struct {
                f: fw.Forward,
                st: *const fw.State,
                p: fw.Plan,
                fn run(ctx: *anyopaque, _: cuda.Stream) anyerror!void {
                    const bb: *@This() = @ptrCast(@alignCast(ctx));
                    try bb.f.launch(bb.st, bb.p);
                }
            };
            var body: Body = .{ .f = f, .st = st, .p = plan };
            const key: Key = .{ .n = @intCast(plan.n), .ni = @intCast(plan.ni), .nt = @intCast(plan.nt), .stride = plan.stride, .greedy = fused_top1 };
            const print = cuda.graph_cache.fingerprintOf(&.{ st.kc[0], e.bd.ids.ptr, e.bd.parts.o });
            _ = try e.graphs.run(key, e.stream, print, .{ .ctx = &body, .run = Body.run });
        } else {
            try f.launch(st, plan);
        }
        e.gen += 1;
        var r0: usize = 0;
        for (parts) |p| {
            e.cuts[p.slot] = .{ .row0 = r0, .base = st.pos[p.slot], .rows = p.ids.len, .gen = e.gen, .from_bp = use_bp };
            if (e.taps_on) {
                if (p.ids.len <= window_rows) {
                    try e.holdRows(p.slot, taps_buf, r0, st.pos[p.slot], p.ids.len);
                } else {
                    e.helds[p.slot] = .{};
                }
            }
            r0 += p.ids.len;
        }
        fw.Forward.advance(st, items[0..parts.len]);
        var sub: [max_shared]StripePart = undefined;
        if (!striped) {
            const nsub = sliceStripeParts(parts, base_pos[0..parts.len], 0, rows, &sub);
            try e.drawStripe(&e.bd, sub[0..nsub], rows, fused_top1);
            if (any_logprobs) try e.fillStripeLogprobs(&e.bd, sub[0..nsub], rows);
            return;
        }
        const h: usize = e.c.hidden;
        var s0: usize = 0;
        while (s0 < rows) : (s0 += logit_stripe) {
            const sn = @min(logit_stripe, rows - s0);
            const nsub = sliceStripeParts(parts, base_pos[0..parts.len], s0, s0 + sn, &sub);
            const stripe_greedy = blk: {
                for (sub[0..nsub]) |sp| if (e.seqs[sp.slot].sampling != null) break :blk false;
                break :blk true;
            };
            const stripe_lp = blk: {
                for (sub[0..nsub]) |sp| if (e.seqs[sp.slot].logprobs != null) break :blk true;
                break :blk false;
            };
            const stripe_top1 = stripe_greedy and !stripe_lp and e.m.ops.q8_tc and e.m.ops.q8_top1 and sn <= ops.q8_tc_rows_max and e.w.head == .q8;
            try f.runHead(b.normed + s0 * h * 2, sn, e.bd.logits.ptr, e.bd.logits.len, stripe_top1);
            try e.drawStripe(&e.bd, sub[0..nsub], sn, stripe_top1);
            if (stripe_lp) try e.fillStripeLogprobs(&e.bd, sub[0..nsub], sn);
        }
    }

    /// Compute raw HTTP logprobs for `rows` rows sitting at `row0` in `b.logits` (FP32 softcapped shard logits).
    /// All TP ranks run `tobf` + `gatherCols` in lockstep; only rank 0 runs `tf_logprob_rows` and downloads.
    fn computeLogprobsAt(e: *Engine, b: *fw.Buffers, row0: usize, rows: usize, picks: []const u32, ks: []const u8, out: []lanes.LogprobRow) !void {
        const sh = e.w.share;
        const n = sh.vocab.len();
        const real = @min(n, @as(usize, e.c.real_vocab) -| sh.vocab.lo);
        const logits = b.logits.ptr + row0 * n * 4;
        try ops.tobf(&e.m.ops, e.stream, logits, rows, n, real, e.smp.full.ptr, e.smp.vocab, sh.vocab.lo, n);
        try e.smp.logprobRows(e.stream, e.exchange, e.spans, sh.rank, rows, picks, ks, out);
        try e.gathered();
    }

    fn computeLogprobs(e: *Engine, b: *fw.Buffers, rows: usize, picks: []const u32, ks: []const u8, out: []lanes.LogprobRow) !void {
        return e.computeLogprobsAt(b, 0, rows, picks, ks, out);
    }

    /// Fill `sp.lp_out` for every stream in this <= logit_stripe (32-row) verify stripe (called only when logprobs=true).
    fn fillStripeLogprobs(e: *Engine, b: *fw.Buffers, sub: []const StripePart, rows: usize) !void {
        var picks: [logit_stripe]u32 = undefined;
        var ks: [logit_stripe]u8 = undefined;
        var lp_all: [logit_stripe]lanes.LogprobRow = undefined;
        var row: usize = 0;
        for (sub) |sp| {
            const k: u8 = e.seqs[sp.slot].logprobs orelse 0;
            for (0..sp.out.len) |i| {
                picks[row + i] = sp.out[i];
                ks[row + i] = k;
            }
            row += sp.out.len;
        }
        try e.computeLogprobs(b, rows, picks[0..rows], ks[0..rows], lp_all[0..rows]);
        if (e.w.share.rank != 0) return;
        row = 0;
        for (sub) |sp| {
            if (sp.lp_out.len >= sp.out.len) @memcpy(sp.lp_out[0..sp.out.len], lp_all[row..][0..sp.out.len]);
            row += sp.out.len;
        }
    }

    /// Sample one <= logit_stripe (32-row) logit stripe in `b.logits` into `sub`.
    fn drawStripe(e: *Engine, b: *fw.Buffers, sub: []const StripePart, rows: usize, fused_top1: bool) !void {
        if (fused_top1) {
            try e.drawTop1Stripe(b, sub, rows);
            return;
        }
        if (sub.len > 1) {
            const all_greedy = blk: {
                for (sub) |sp| if (e.seqs[sp.slot].sampling != null) break :blk false;
                break :blk true;
            };
            if (all_greedy) {
                var out_all: [logit_stripe]u32 = undefined;
                try e.draw(b, 0, rows, 0, null, out_all[0..rows]);
                var row: usize = 0;
                for (sub) |sp| {
                    e.slot = sp.slot;
                    @memcpy(sp.out, out_all[row..][0..sp.out.len]);
                    row += sp.out.len;
                }
                return;
            }
        }
        if (e.batch_sample and sub.len > 1 and rows <= e.smp.rows) {
            const all_sampled = blk: {
                for (sub) |sp| if (e.seqs[sp.slot].sampling == null) break :blk false;
                break :blk true;
            };
            if (all_sampled) {
                try e.drawSampledStripe(b, sub, rows);
                return;
            }
        }
        var row: usize = 0;
        for (sub) |sp| {
            e.slot = sp.slot;
            try e.draw(b, row, sp.out.len, sp.first, e.seqs[sp.slot].sampling, sp.out);
            row += sp.out.len;
        }
    }

    /// Draw all sampled parts of a <= logit_stripe stripe in one shard/batch pass and one sync.
    fn drawSampledStripe(e: *Engine, b: *fw.Buffers, sub: []const StripePart, rows: usize) !void {
        const sh = e.w.share;
        const n = sh.vocab.len();
        const real = @min(n, @as(usize, e.c.real_vocab) -| sh.vocab.lo);
        var rules: [logit_stripe]sampler.Rule = undefined;
        var metas: [logit_stripe]i32 = undefined;
        var out_all: [logit_stripe]u32 = undefined;
        var all_unfiltered = e.smp.shard_sample;
        var all_topk = e.smp.shard_sample;
        var all_adaptive = e.smp.shard_sample;
        var max_k: u32 = 0;
        var row: usize = 0;
        for (sub) |sp| {
            const sm = e.seqs[sp.slot].sampling.?;
            const r_rule = sampler.rule(sm);
            if (!sampler.isUnfiltered(r_rule)) all_unfiltered = false;
            if (sampler.isShardTopK(r_rule)) {
                max_k = @max(max_k, r_rule.top_k);
            } else {
                all_topk = false;
                if (!sampler.isUnfiltered(r_rule) and !sampler.isShardAdaptive(r_rule)) all_adaptive = false;
            }
            for (0..sp.out.len) |k| {
                rules[row + k] = r_rule;
                metas[row + k] = @intCast(sp.first + k - 1);
            }
            row += sp.out.len;
        }
        if (all_unfiltered) {
            try e.smp.drawShardRace(e.stream, e.exchange, sh.world, sh.rank, b.logits.ptr, n, real, sh.vocab.lo, rows, rules[0..rows], metas[0..rows], true, out_all[0..rows]);
        } else if (all_topk) {
            try e.smp.drawShardTopK(e.stream, e.exchange, sh.world, sh.rank, b.logits.ptr, n, real, sh.vocab.lo, rows, rules[0..rows], metas[0..rows], true, max_k, out_all[0..rows]);
        } else if (all_adaptive and try e.smp.drawShardAdaptive(e.stream, e.exchange, sh.world, sh.rank, b.logits.ptr, n, real, sh.vocab.lo, rows, rules[0..rows], metas[0..rows], true, out_all[0..rows])) {
            // exact adaptive top-64 filtered draw succeeded in lockstep across all ranks
        } else {
            if (all_adaptive) try e.gathered();
            try ops.tobf(&e.m.ops, e.stream, b.logits.ptr, rows, n, real, e.smp.full.ptr, e.smp.vocab, sh.vocab.lo, n);
            try e.smp.drawBatch(e.stream, e.exchange, e.spans, sh.rank, rows, rules[0..rows], metas[0..rows], out_all[0..rows]);
        }
        try e.gathered();
        row = 0;
        for (sub) |sp| {
            e.slot = sp.slot;
            @memcpy(sp.out, out_all[row..][0..sp.out.len]);
            row += sp.out.len;
        }
    }

    /// Reduce per-CTA greedy top-1 partials for all `rows` of a <= logit_stripe stripe in one kernel, one gather, and one host sync.
    fn drawTop1Stripe(e: *Engine, b: *fw.Buffers, sub: []const StripePart, rows: usize) !void {
        const sh = e.w.share;
        const n = sh.vocab.len();
        const stride = pickStride(rows);
        const vals = e.picks.ptr + sh.rank * stride;
        try ops.top1Parts(&e.m.ops, e.stream, b.logits.ptr, rows, n, vals, vals + rows * 4);
        switch (e.exchange) {
            .local => {},
            .nccl => |x| if (x.group) |g| try g.allGather(e.stream, vals, e.picks.ptr, stride) else try x.lib.check(x.lib.api.ncclAllGather(vals, e.picks.ptr, stride, .u8, x.comm, e.stream.handle), "ncclAllGather"),
        }
        try e.stream.synchronize();
        try e.gathered();
        const bytes = e.picks_host[0 .. sh.world * stride];
        try e.picks.download(0, bytes);
        var row: usize = 0;
        for (sub) |sp| {
            e.slot = sp.slot;
            for (0..sp.out.len) |k| {
                const r = row + k;
                var best: f32 = -std.math.inf(f32);
                var id: u32 = 0;
                for (0..sh.world) |q| {
                    const at = q * stride;
                    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[at + r * 4 ..][0..4], .little));
                    const i = std.mem.readInt(u32, bytes[at + rows * 4 + r * 4 ..][0..4], .little);
                    if (v > best or (v == best and i < id)) {
                        best = v;
                        id = i;
                    }
                }
                sp.out[k] = id;
            }
            row += sp.out.len;
        }
    }

    /// Rows of this rank's logits (from row `row0` of `b`) to tokens at first, first + 1, ...: sampled or greedy.
    fn draw(e: *Engine, b: *fw.Buffers, row0: usize, rows: usize, first: u64, sm: ?sampler.Sampling, out: []u32) !void {
        const sh = e.w.share;
        const n = sh.vocab.len();
        const real = @min(n, @as(usize, e.c.real_vocab) -| sh.vocab.lo);
        const logits = b.logits.ptr + row0 * n * 4;
        if (sm) |s| {
            const r_rule = sampler.rule(s);
            if (e.smp.shard_sample) {
                const rr = [1]sampler.Rule{r_rule};
                const mm = [1]i32{@intCast(first - 1)};
                if (sampler.isUnfiltered(r_rule)) {
                    try e.smp.drawShardRace(e.stream, e.exchange, sh.world, sh.rank, logits, n, real, sh.vocab.lo, rows, &rr, &mm, false, out);
                    return e.gathered();
                }
                if (sampler.isShardTopK(r_rule)) {
                    try e.smp.drawShardTopK(e.stream, e.exchange, sh.world, sh.rank, logits, n, real, sh.vocab.lo, rows, &rr, &mm, false, r_rule.top_k, out);
                    return e.gathered();
                }
                if (sampler.isShardAdaptive(r_rule)) {
                    if (try e.smp.drawShardAdaptive(e.stream, e.exchange, sh.world, sh.rank, logits, n, real, sh.vocab.lo, rows, &rr, &mm, false, out)) {
                        return e.gathered();
                    }
                    try e.gathered();
                }
            }
            try ops.tobf(&e.m.ops, e.stream, logits, rows, n, real, e.smp.full.ptr, e.smp.vocab, sh.vocab.lo, n);
            try e.smp.draw(e.stream, e.exchange, e.spans, sh.rank, rows, first, r_rule, out);
            return e.gathered();
        }
        const stride = pickStride(rows);
        const vals = e.picks.ptr + sh.rank * stride;
        try ops.top1(&e.m.ops, e.stream, logits, rows, n, real, sh.vocab.lo, vals, vals + rows * 4);
        switch (e.exchange) {
            .local => {},
            .nccl => |x| if (x.group) |g| try g.allGather(e.stream, vals, e.picks.ptr, stride) else try x.lib.check(x.lib.api.ncclAllGather(vals, e.picks.ptr, stride, .u8, x.comm, e.stream.handle), "ncclAllGather"),
        }
        try e.stream.synchronize();
        try e.gathered();
        const bytes = e.picks_host[0 .. sh.world * stride];
        try e.picks.download(0, bytes);
        for (0..rows) |r| {
            var best: f32 = -std.math.inf(f32);
            var id: u32 = 0;
            for (0..sh.world) |q| {
                const at = q * stride;
                const v: f32 = @bitCast(std.mem.readInt(u32, bytes[at + r * 4 ..][0..4], .little));
                const i = std.mem.readInt(u32, bytes[at + rows * 4 + r * 4 ..][0..4], .little);
                if (v > best or (v == best and i < id)) {
                    best = v;
                    id = i;
                }
            }
            out[r] = id;
        }
    }

    /// After a synchronize: a RoCE gather that failed since the last one (its rows hold nothing valid) is an error.
    fn gathered(e: *const Engine) !void {
        switch (e.exchange) {
            .local => {},
            .nccl => |x| if (x.group) |g| try g.check(),
        }
    }

    /// Bytes a kept state takes on this rank: the slot's sliding rings and conv states (global rows stay in place).
    pub fn stateBytes(e: *const Engine) u64 {
        return kept.bytes(&e.c, &e.st.?, e.convBytes());
    }

    /// The bound slot's state at its length kept under `id` (every rank keeps the same id).
    pub fn keepAs(e: *Engine, id: u64, at: usize) !void {
        if (at == 0 or at != e.pos()) return error.BadKeep;
        try e.states.save(e.d, e.stream, &e.c, &e.st.?, e.slot, id, at, e.convBytes());
    }

    /// The bound slot restored to state `id` (any free slot when detached CoW is active; its own slot otherwise).
    pub fn restoreState(e: *Engine, id: u64) !void {
        try e.states.restore(e.d, e.stream, &e.c, &e.st.?, e.slot, id);
        if (e.st.?.pool_pages > 0 and e.slot < e.st.?.slots) e.st.?.slot_active[e.slot] = true;
    }

    /// A stream left the rounds: mark its slot inactive and release its page mappings. In detached CoW mode,
    /// saved snapshots keep their own refcounts so unsaved tail/decode pages are reclaimed immediately.
    pub fn releaseSlot(e: *Engine, slot: usize) void {
        if (e.st) |*st| {
            if (st.pool_pages > 0 and slot < st.slots) {
                st.slot_active[slot] = false;
                if (st.kv_share or e.states.on(slot) == 0) st.freeSlotPages(slot);
            }
        }
    }

    pub fn dropState(e: *Engine, id: u64) void {
        e.stream.synchronize() catch {};
        const slot = e.states.slotOf(id);
        e.states.dropWithState(id, if (e.st) |*st| st else null);
        if (slot) |s| if (e.st) |*st| {
            if (!st.kv_share and st.pool_pages > 0 and s < st.slots and !st.slot_active[s] and e.states.on(s) == 0) st.freeSlotPages(s);
        };
    }
};

/// Shared attention partials capacity (slots): guarantees `pass_rows` sliding layers never fail `stripeRows`
/// (even at context <= 128K where promptParts < 10) while keeping >= 256K / 1M identical (+0 B).
fn partialSlots(c: *const cfg.Config, pass_rows: usize, heads: usize, capacity: usize) usize {
    const kernels = @import("kernels.zig");
    const sliding_slots = pass_rows * heads * kernels.slotsFor(kernels.Layer.sliding(c.window, 1), 1);
    return @max(
        @max(prompt_rows * heads * promptParts(c, capacity), sliding_slots),
        shared_rows * heads * fw.stride(c, capacity - 1),
    );
}

/// TF_INKLING2_PROMPT_ROWS (2048, 4096, 8192, or 16384): unset, 8192 when the fast mcg kernels are on and every
/// layer's EXL3 experts take the tiled prompt kernels (compact scratch + persistent M-loop MXFP8 + Side.hi async
/// RoCE; grouped scratch stays at prompt_from - 1 rows), else 2048.
fn passRows(w: *const weights.Weights) !usize {
    const ex = @import("experts.zig");
    const auto: usize = blk: {
        if (!try ex.fastFromEnv()) break :blk prompt_rows;
        for (w.layers) |l| switch (l.experts) {
            .exl3 => |x| if (!ex.promptable(x.layer, ex.prompt_from)) break :blk prompt_rows,
            .modelopt => break :blk prompt_rows,
        };
        break :blk wide8_rows;
    };
    const v: usize = try @import("sys").environment.read(u32, "TF_INKLING2_PROMPT_ROWS", @intCast(auto));
    if (v != prompt_rows and v != wide_rows and v != wide8_rows and v != wide16_rows) {
        std.log.err("inkling2: TF_INKLING2_PROMPT_ROWS={d}: 2048, 4096, 8192 or 16384", .{v});
        return error.Inkling2PromptRows;
    }
    if (v > auto) std.log.warn("inkling2: TF_INKLING2_PROMPT_ROWS={d} exceeds auto {d}: scratch grows with the rows", .{ v, auto });
    return v;
}

/// The rows a prompt pass at `at` takes: up to `pass_rows` grid steps unless a mark in `marks` (the states the
/// cache keeps) falls between, else up to that mark.
pub fn passAt(pass_rows: usize, at: usize, marks: []const u32) usize {
    var best: usize = pass_rows;
    for (marks) |m| {
        if (m > at and m - at < best) best = m - at;
    }
    return best;
}

/// TF_INKLING2_TAIL_MERGE: passAt's rows, except that when a multi-step pass (4096 / 8192 / 16384) would leave a last
/// pass of 1 to prompt_from - 1 rows of a `len`-row prompt (the grouped expert kernels, ~2.5x the time a row), it
/// trims one prompt_rows step so the last pass takes prompt_rows + rest (still <= pass_rows, on the tiled kernels).
pub fn tailAt(pass_rows: usize, at: usize, marks: []const u32, len: usize) usize {
    const n = passAt(pass_rows, at, marks);
    if (n < 2 * prompt_rows or n % prompt_rows != 0 or len <= at + n) return n;
    for (marks) |m| if (m == at + n) return n; // the cache keeps the state at the pass's end: splitting adds a pass
    const rest = len - at - n;
    return if (rest < @import("experts.zig").prompt_from) n - prompt_rows else n;
}

test "engine: the tail merge leaves no last pass under the tiled rows" {
    const from = @import("experts.zig").prompt_from;
    try std.testing.expectEqual(@as(usize, 4096), tailAt(4096, 0, &.{}, 4096 + from));
    try std.testing.expectEqual(@as(usize, 2048), tailAt(4096, 0, &.{}, 4096 + from - 1));
    const tail_len = 8192 + from - 1;
    try std.testing.expectEqual(@as(usize, 2048), tailAt(4096, 4096, &.{}, tail_len));
    try std.testing.expectEqual(@as(usize, 4096), tailAt(4096, 6144, &.{}, tail_len));
    try std.testing.expectEqual(@as(usize, 4096), tailAt(4096, 0, &.{}, 3000));
    try std.testing.expectEqual(@as(usize, 2048), tailAt(2048, 0, &.{}, 2100));
    try std.testing.expectEqual(@as(usize, 4096), tailAt(4096, 4096, &.{8192}, tail_len)); // a mark at the end: no split
    var at: usize = 0;
    var n: usize = 0;
    var starts: [8]usize = undefined;
    while (at < tail_len) : (n += 1) {
        starts[n] = at;
        at += tailAt(4096, at, &.{}, tail_len);
    }
    try std.testing.expectEqualSlices(usize, &.{ 0, 4096, 6144 }, starts[0..n]);
}

test "engine: a pass takes two grid steps unless the cache wants the state between them" {
    try std.testing.expectEqual(@as(usize, 2048), passAt(2048, 0, &.{}));
    try std.testing.expectEqual(@as(usize, 4096), passAt(4096, 0, &.{}));
    try std.testing.expectEqual(@as(usize, 4096), passAt(4096, 0, &.{4096}));
    try std.testing.expectEqual(@as(usize, 2048), passAt(4096, 0, &.{ 4096, 2048 }));
    try std.testing.expectEqual(@as(usize, 2048), passAt(4096, 6144, &.{8192}));
    try std.testing.expectEqual(@as(usize, 4096), passAt(4096, 6144, &.{ 6144, 12288 }));
    // a walk over a 13,000-row prompt with marks at 4,096 and 10,240: every mark is a pass start, no pass is wider
    // than two steps, and the passes cover the prompt (the last one short)
    const marks = [_]u32{ 4096, 10240 };
    var at: usize = 0;
    var starts: [16]usize = undefined;
    var n: usize = 0;
    while (at < 13000) {
        starts[n] = at;
        n += 1;
        at += passAt(4096, at, &marks);
    }
    try std.testing.expectEqualSlices(usize, &.{ 0, 4096, 8192, 10240 }, starts[0..n]);
}

/// A rank's greedy picks of `rows` rows (fp32 values, then i32 ids) padded to 16 bytes: the RoCE gather takes them.
fn pickStride(rows: usize) usize {
    return std.mem.alignForward(usize, rows * 8, 16);
}

test "engine: 4,096-row passes grow a TP=2 slot's sliding rings by these bytes (int4, fp8, bf16 caches)" {
    const c: cfg.Config = .{};
    const deltas = [_]usize{ 56_623_104, 103_809_024, 201_326_592 };
    inline for (.{ .{ true, false }, .{ false, true }, .{ false, false } }, deltas) |kv, want| {
        const a: fw.Shape = .{ .rows = shared_rows, .context = 262208, .heads = 24, .kv = 4, .ring_rows = prompt_rows, .kv4 = kv[0], .kv8 = kv[1] };
        var b = a;
        b.ring_rows = wide_rows;
        try std.testing.expectEqual(want, fw.slotBytes(&c, b) - fw.slotBytes(&c, a));
    }
}

test "engine: a TP=2 rank's bp at 4,096 rows: the per-row buffers Buffers.init makes (partials, experts, logits apart)" {
    const c: cfg.Config = .{};
    const B = struct {
        fn of(cc: *const cfg.Config, n: usize) usize {
            const h: usize = cc.hidden;
            const hd: usize = cc.head_dim;
            const heads: usize = 24;
            const kv: usize = 4;
            const sizes = [_]usize{
                n * h * 2,                                             n * h * 4,                @import("ops.zig").max_blocks * n * h * 2, 3 * n * h * 2,
                n * heads * hd * 2,                                    n * heads * cc.d_rel * 2, n * heads * hd * 2,                        n * kv * hd * 4,
                n * kv * hd * 4,                                       n * kv * hd * 2,          n * kv * hd * 2,                           n * kv * cc.conv * 4,
                n * kv * cc.conv * 4,                                  n * heads * 2,            n * heads * hd * 2,                        n * heads * cc.d_rel * 2,
                @import("kernels.zig").tableBytes(n, @intCast(heads)), n * heads * hd * 2,       n * h * 4,                                 n * @as(usize, cc.experts) * 4,
                n * cc.topk * 4,                                       n * cc.topk * 4,          n * h * 4,                                 2 * n * h * 4,
            };
            var t: usize = 0;
            for (sizes) |x| t += @max(x, 256);
            return t;
        }
    };
    try std.testing.expectEqual(@as(usize, 585_596_928), B.of(&c, 2048));
    try std.testing.expectEqual(@as(usize, 2 * 585_596_928), B.of(&c, 4096)); // +585,596,928 bytes a rank
}

test "engine: a 4,096-row pass's sliding ring holds the window behind its first row and all its rows (no wrap inside)" {
    const c: cfg.Config = .{};
    const kernels = @import("kernels.zig");
    for ([_]usize{ prompt_rows, wide_rows, wide8_rows, wide16_rows }) |rows| {
        const l = kernels.Layer.sliding(c.window, @intCast(rows));
        // a pass at any start writes rows [s, s + rows) and its first row reads keys from s - window: every slot
        // it touches is distinct modulo the ring
        try std.testing.expect(l.ring >= c.window + rows);
        try std.testing.expect(l.ring % 64 == 0);
    }
    // the decode shape's rings (what State allocates) take the wider pass when the engine does
    const d: fw.Shape = .{ .rows = shared_rows, .context = 262208, .heads = 24, .kv = 4, .ring_rows = wide8_rows };
    try std.testing.expect(d.sliding(&c).ring >= c.window + wide8_rows);
    // partialSlots keeps pass_rows=4096/8192/16384 unshrunk across 64K..1M context
    for ([_]usize{ wide_rows, wide8_rows, wide16_rows }) |pr| {
        for ([_]usize{ 6, 12, 24 }) |heads| {
            for ([_]usize{ 65536, 131072, 140288, 262144, 1048576 }) |cap| {
                const slots = partialSlots(&c, pr, heads, cap);
                const sp = fw.stride(&c, cap - 1);
                const stripe = fw.stripeRows(&c, pr, heads, sp, slots);
                try std.testing.expect(stripe != null);
                if (stripe.? > 0) try std.testing.expect(stripe.? >= 256);
            }
        }
    }
    const from = @import("experts.zig").prompt_from;
    try std.testing.expectEqual(@as(usize, 6144), tailAt(wide8_rows, 0, &.{}, wide8_rows + from - 1));
    try std.testing.expectEqual(@as(usize, 8192), tailAt(wide8_rows, 0, &.{}, wide8_rows + from));
    try std.testing.expectEqual(@as(usize, 14336), tailAt(wide16_rows, 0, &.{}, wide16_rows + from - 1));
}

test "engine: wide copy-burst policy enforces NVFP4 32-row 0-ULP guard, EXL3 256-row cap, and A/B toggles" {
    // Default (nothing set): off, standard 8-row window
    const off = resolveBurstConfig(false, null, null, null, null);
    try std.testing.expect(!off.copy_drafts and !off.copy_burst);
    try std.testing.expectEqual(@as(usize, window_rows), off.max_rows);
    try std.testing.expectEqual(@as(usize, window_rows), off.first_rows);
    try std.testing.expectEqual(@as(i64, default_confident_match), off.copy_match);

    // EXL3 with TF_INKLING2_COPY_DRAFTS=1: wide copy-burst defaults ON up to 256, starting at 32
    const exl3 = resolveBurstConfig(false, true, null, null, null);
    try std.testing.expect(exl3.copy_drafts and exl3.copy_burst);
    try std.testing.expectEqual(@as(usize, exl3_burst_rows), exl3.max_rows);
    try std.testing.expectEqual(@as(usize, logit_stripe), exl3.first_rows);
    try std.testing.expectEqual(@as(i64, 24), exl3.copy_match);

    // ModelOpt NVFP4 with TF_INKLING2_COPY_DRAFTS=1: auto-capped to 32 rows (Ring 2 0-ULP decode parity guard)
    const nvfp4 = resolveBurstConfig(true, true, null, null, null);
    try std.testing.expect(nvfp4.copy_drafts and nvfp4.copy_burst);
    try std.testing.expectEqual(@as(usize, nvfp4_burst_rows), nvfp4.max_rows);
    try std.testing.expectEqual(@as(usize, nvfp4_burst_rows), nvfp4.first_rows);

    // Explicit TF_INKLING2_COPY_BURST=0 disables wide burst while keeping narrow 8-row copy drafts for clean A/B
    const ab_off = resolveBurstConfig(false, true, false, null, null);
    try std.testing.expect(ab_off.copy_drafts and !ab_off.copy_burst);
    try std.testing.expectEqual(@as(usize, window_rows), ab_off.max_rows);

    // TF_INKLING2_COPY_BURST=1 alone enables both, unless TF_INKLING2_COPY_DRAFTS=0 explicitly disables
    const burst_only = resolveBurstConfig(false, null, true, 128, 32);
    try std.testing.expect(burst_only.copy_drafts and burst_only.copy_burst);
    try std.testing.expectEqual(@as(usize, 128), burst_only.max_rows);
    try std.testing.expectEqual(@as(usize, 32), burst_only.first_rows);
    try std.testing.expectEqual(@as(i64, 32), burst_only.copy_match);

    const explicit_off = resolveBurstConfig(false, false, true, 256, null);
    try std.testing.expect(!explicit_off.copy_drafts and !explicit_off.copy_burst);

    // Explicit override on NVFP4 is honored (clamped to 8..256)
    const nvfp4_ovr = resolveBurstConfig(true, true, true, 64, null);
    try std.testing.expectEqual(@as(usize, 64), nvfp4_ovr.max_rows);
    try std.testing.expectEqual(@as(usize, 32), nvfp4_ovr.first_rows);
}

test "engine: striped verify slicing maps single-stream 256-row burst and mixed multi-stream batches with exact positions" {
    // Single stream, 256 rows starting at base_pos = 1000 -> 8 stripes of 32 rows each
    var ids256: [256]u32 = undefined;
    var out256: [256]u32 = @splat(0);
    for (&ids256, 0..) |*x, i| x.* = @intCast(i + 1);
    const single = [_]Part{.{ .slot = 3, .ids = &ids256, .out = &out256 }};
    const single_base = [_]u64{1000};
    var sub: [max_shared]StripePart = undefined;
    var s0: usize = 0;
    var stripes: usize = 0;
    while (s0 < 256) : (s0 += logit_stripe) {
        const sn = @min(logit_stripe, 256 - s0);
        const nsub = sliceStripeParts(&single, &single_base, s0, s0 + sn, &sub);
        try std.testing.expectEqual(@as(usize, 1), nsub);
        try std.testing.expectEqual(@as(u32, 3), sub[0].slot);
        try std.testing.expectEqual(@as(u64, 1001 + s0), sub[0].first);
        try std.testing.expectEqual(sn, sub[0].out.len);
        for (sub[0].out, 0..) |*dst, k| dst.* = @intCast(sub[0].first + k);
        stripes += 1;
    }
    try std.testing.expectEqual(@as(usize, 8), stripes);
    for (out256, 0..) |v, i| try std.testing.expectEqual(@as(u32, @intCast(1001 + i)), v);

    // Multi-stream: slot 0 has 20 rows (pos 500), slot 1 has 45 rows (pos 800), slot 2 has 5 rows (pos 900) => 70 rows total
    var a_ids: [20]u32 = @splat(1);
    var b_ids: [45]u32 = @splat(2);
    var c_ids: [5]u32 = @splat(3);
    var a_out: [20]u32 = @splat(0);
    var b_out: [45]u32 = @splat(0);
    var c_out: [5]u32 = @splat(0);
    const multi = [_]Part{
        .{ .slot = 0, .ids = &a_ids, .out = &a_out },
        .{ .slot = 1, .ids = &b_ids, .out = &b_out },
        .{ .slot = 2, .ids = &c_ids, .out = &c_out },
    };
    const multi_base = [_]u64{ 500, 800, 900 };
    s0 = 0;
    while (s0 < 70) : (s0 += logit_stripe) {
        const sn = @min(logit_stripe, 70 - s0);
        const nsub = sliceStripeParts(&multi, &multi_base, s0, s0 + sn, &sub);
        var covered: usize = 0;
        for (sub[0..nsub]) |sp| {
            covered += sp.out.len;
            for (sp.out, 0..) |*dst, k| dst.* = @intCast(sp.first + k);
        }
        try std.testing.expectEqual(sn, covered);
    }
    for (a_out, 0..) |v, i| try std.testing.expectEqual(@as(u32, @intCast(501 + i)), v);
    for (b_out, 0..) |v, i| try std.testing.expectEqual(@as(u32, @intCast(801 + i)), v);
    for (c_out, 0..) |v, i| try std.testing.expectEqual(@as(u32, @intCast(901 + i)), v);
}

test "engine: striped logits + hist VRAM delta fits <= 200 MiB on Pair 3 TP=2 (EXL3 256) and saves VRAM on Ring 2 TP=4 (NVFP4 32)" {
    const c: cfg.Config = .{};
    const padded_vocab: usize = 201088;
    // Pair 3 TP=2 (kv = 4, shard_vocab = 100544)
    const tp2_vocab: usize = padded_vocab / 2;
    const tp2_logit_saved: i64 = @intCast((shared_rows - logit_stripe) * tp2_vocab * 4 + 2 * (shared_rows - logit_stripe) * padded_vocab * 2);
    try std.testing.expectEqual(@as(i64, 115_826_688), tp2_logit_saved); // 110.46 MiB saved on bd.logits + smp.full + smp.pack
    const hist128_tp2: fw.Hist = .{ .base = 0, .rows = shared_rows, .kvw = 4 * c.head_dim, .hidden = c.hidden };
    const hist256_tp2: fw.Hist = .{ .base = 0, .rows = exl3_burst_rows, .kvw = 4 * c.head_dim, .hidden = c.hidden };
    const tp2_hist_added: i64 = @intCast(@as(usize, c.layers) * (hist256_tp2.layerBytes() - hist128_tp2.layerBytes()));
    try std.testing.expectEqual(@as(i64, 251_658_240), tp2_hist_added); // +240.00 MiB for 256-row hist
    const tp2_net_256 = tp2_hist_added - tp2_logit_saved;
    try std.testing.expectEqual(@as(i64, 135_831_552), tp2_net_256); // +129.54 MiB net
    try std.testing.expect(tp2_net_256 < 200 * 1024 * 1024);

    // Ring 2 TP=4 (NVFP4 auto-capped to 32 -> hist stays 128 -> net savings!)
    const tp4_vocab: usize = padded_vocab / 4;
    const tp4_logit_saved: i64 = @intCast((shared_rows - logit_stripe) * tp4_vocab * 4 + 2 * (shared_rows - logit_stripe) * padded_vocab * 2);
    try std.testing.expectEqual(@as(i64, 96_522_240), tp4_logit_saved); // 92.05 MiB/rank saved on Ring 2 TP=4
}

test "engine: Hist layout for 128 and 256 rows is contiguous, monotonic, and 64-bit safe across 48 layers x 4 sites" {
    const c: cfg.Config = .{};
    for ([_]usize{ 128, 256 }) |rows| {
        const h: fw.Hist = .{ .base = 0x1000_0000, .rows = rows, .kvw = 4 * c.head_dim, .hidden = c.hidden };
        const expected_layer = rows * (2 * h.kvw + 2 * h.hidden) * 4;
        try std.testing.expectEqual(expected_layer, h.layerBytes());
        var prev_end: usize = 0;
        for (0..c.layers) |layer| {
            for (0..4) |site| {
                const off = h.offset(layer, site);
                const bytes = rows * h.width(site) * 4;
                try std.testing.expectEqual(prev_end, off);
                prev_end = off + bytes;
            }
        }
        try std.testing.expectEqual(@as(usize, c.layers) * expected_layer, prev_end);
        try std.testing.expect(prev_end < (@as(usize, 1) << 31));
    }
}

test "engine: piggyback parity matrix enables auto only on lossless BF16 activations (NVFP4 vs EXL3)" {
    const lossless: QuantFlags = .{};
    const nvfp4_tc: QuantFlags = .{ .modelopt_tc = true };
    const dense_mx: QuantFlags = .{ .dense_mxfp8 = true };
    const exl3_mx: QuantFlags = .{ .exl3_mxfp8 = true };
    try std.testing.expect(isLosslessPromptActivations(lossless));
    try std.testing.expect(!isLosslessPromptActivations(nvfp4_tc));
    try std.testing.expect(!isLosslessPromptActivations(dense_mx));
    try std.testing.expect(!isLosslessPromptActivations(exl3_mx));

    // auto enables piggybacking strictly when prompt activations have zero FP4/MXFP8 quantization
    try std.testing.expect(resolvePiggyback(.auto, lossless));
    try std.testing.expect(!resolvePiggyback(.auto, nvfp4_tc));
    try std.testing.expect(!resolvePiggyback(.auto, dense_mx));
    try std.testing.expect(!resolvePiggyback(.auto, exl3_mx));
    // explicit off always disables; explicit on forces even with lossy quant
    try std.testing.expect(!resolvePiggyback(.off, lossless));
    try std.testing.expect(resolvePiggyback(.on, nvfp4_tc));
    try std.testing.expect(resolvePiggyback(.on, dense_mx));
    try std.testing.expect(resolvePiggyback(.on, exl3_mx));

    try std.testing.expectEqual(PiggybackMode.auto, piggybackModeFromWord(null));
    try std.testing.expectEqual(PiggybackMode.auto, piggybackModeFromWord(0));
    try std.testing.expectEqual(PiggybackMode.off, piggybackModeFromWord(1));
    try std.testing.expectEqual(PiggybackMode.on, piggybackModeFromWord(2));
    try std.testing.expectEqual(PiggybackMode.off, piggybackModeFromWord(3));
    try std.testing.expectEqual(PiggybackMode.on, piggybackModeFromWord(4));
}

test "engine: lookupChunkTap tracks per-slot row0 offsets in taps_p without cross-slot contamination" {
    const taps = [_]ChunkTap{
        .{ .row0 = 0, .at = 0, .rows = 500, .gen = 9 },
        .{ .row0 = 500, .at = 20000, .rows = 500, .gen = 9 },
        .{ .row0 = 1000, .at = 4096, .rows = 500, .gen = 9 },
        .{ .row0 = 1500, .at = 100000, .rows = 500, .gen = 9 },
    };
    try std.testing.expectEqual(@as(?usize, 0), lookupChunkTap(taps[0], 9, 0, 499));
    try std.testing.expectEqual(@as(?usize, 500), lookupChunkTap(taps[1], 9, 20000, 499));
    try std.testing.expectEqual(@as(?usize, 999), lookupChunkTap(taps[1], 9, 20499, 1));
    try std.testing.expectEqual(@as(?usize, 1510), lookupChunkTap(taps[3], 9, 100010, 20));
    // Out-of-bounds or stale generation rejected
    try std.testing.expectEqual(@as(?usize, null), lookupChunkTap(taps[1], 9, 19999, 2));
    try std.testing.expectEqual(@as(?usize, null), lookupChunkTap(taps[1], 9, 20000, 501));
    try std.testing.expectEqual(@as(?usize, null), lookupChunkTap(taps[1], 10, 20000, 10));
}

test "engine: Lever 5 environment knobs validate cleanly in the inkling2 scope" {
    const env = @import("sys").environment;
    try std.testing.expectEqual(@as(?u64, 0), try env.parse("TF_INKLING2_PREFILL_MANY", "0"));
    try std.testing.expectEqual(@as(?u64, 1), try env.parse("TF_INKLING2_PREFILL_MANY", "1"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_INKLING2_PREFILL_MANY", "2"));

    try std.testing.expectEqual(@as(?u64, 0), try env.parse("TF_INKLING2_PIGGYBACK_DECODE", "auto"));
    try std.testing.expectEqual(@as(?u64, 0), try env.parse("TF_INKLING2_PIGGYBACK_DECODE", "AUTO"));
    try std.testing.expectEqual(@as(?u64, 1), try env.parse("TF_INKLING2_PIGGYBACK_DECODE", "0"));
    try std.testing.expectEqual(@as(?u64, 2), try env.parse("TF_INKLING2_PIGGYBACK_DECODE", "1"));
    try std.testing.expectEqual(@as(?u64, 3), try env.parse("TF_INKLING2_PIGGYBACK_DECODE", "off"));
    try std.testing.expectEqual(@as(?u64, 4), try env.parse("TF_INKLING2_PIGGYBACK_DECODE", "on"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_INKLING2_PIGGYBACK_DECODE", "maybe"));

    try std.testing.expectEqual(@as(?u64, 2048), try env.parse("TF_INKLING2_INTERACTIVE_CHUNK", "2048"));
    try std.testing.expectEqual(@as(?u64, 64), try env.parse("TF_INKLING2_INTERACTIVE_CHUNK", "64"));
    try std.testing.expectEqual(@as(?u64, 16384), try env.parse("TF_INKLING2_INTERACTIVE_CHUNK", "16384"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_INKLING2_INTERACTIVE_CHUNK", "32"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_INKLING2_INTERACTIVE_CHUNK", "32768"));
}

test "engine: combined 4-lever + 0099 VRAM delta stays < +200 MiB/rank on Pair 3 TP=2 EXL3 and saves on Ring 2 TP=4" {
    const c: cfg.Config = .{};
    const padded_vocab: usize = 201088;
    const lp_words_bytes: i64 = @intCast(logit_stripe * 43 * 4); // 5,504 B for 0099 .first_row + verify logprobs

    // Pair 3 TP=2 (kv = 4, shard_vocab = 100544): bp.logits borrows bd.logits (32 rows), saving 1 extra row vs Lever #4!
    const tp2_vocab: usize = padded_vocab / 2;
    const tp2_logit_saved: i64 = @intCast((shared_rows - logit_stripe + 1) * tp2_vocab * 4 + 2 * (shared_rows - logit_stripe) * padded_vocab * 2);
    const hist128_tp2: fw.Hist = .{ .base = 0, .rows = shared_rows, .kvw = 4 * c.head_dim, .hidden = c.hidden };
    const hist256_tp2: fw.Hist = .{ .base = 0, .rows = exl3_burst_rows, .kvw = 4 * c.head_dim, .hidden = c.hidden };
    const tp2_hist_added: i64 = @intCast(@as(usize, c.layers) * (hist256_tp2.layerBytes() - hist128_tp2.layerBytes()));
    const tp2_net_256 = tp2_hist_added - tp2_logit_saved + lp_words_bytes;
    try std.testing.expectEqual(@as(i64, 135_434_880), tp2_net_256); // +129.16 MiB/rank (< +200 MiB budget)
    try std.testing.expect(tp2_net_256 < 200 * 1024 * 1024);

    // Ring 2 TP=4 (NVFP4 auto-capped to 32 -> hist stays 128 -> net savings!)
    const tp4_vocab: usize = padded_vocab / 4;
    const tp4_logit_saved: i64 = @intCast((shared_rows - logit_stripe + 1) * tp4_vocab * 4 + 2 * (shared_rows - logit_stripe) * padded_vocab * 2);
    const tp4_net = lp_words_bytes - tp4_logit_saved;
    try std.testing.expectEqual(@as(i64, -96_717_824), tp4_net); // -92.24 MiB/rank saved
}
