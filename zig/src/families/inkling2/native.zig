//! Inkling 2 native CUDA at TP=2 (TF_INKLING2_RANK, TF_INKLING2_WORLD, NCCL_COMM_ID): rank 0 serves, rank 1 follows.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const core = @import("core");
const cfg = @import("shape.zig");
const admission = @import("admit.zig");
const shard = @import("shard.zig");
const engine = @import("engine.zig");
const follow = @import("follow.zig");
const ink_lanes = @import("lanes.zig");
const pictures = @import("pictures.zig");
const tower = @import("vision.zig");
const dspark = @import("dspark.zig");

pub const model_type = "inkling2";
pub const formats: []const []const u8 = &.{ "exl3", "modelopt-nvfp4", "modelopt-mixed" };
/// The model's native window: no rope, so 1M is served as trained.
pub const default_context: i64 = 1048576;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = engine.prompt_rows;
/// Inkling 2 prompt passes are chunk-invariant: cache at exact message starts and shared-prefix forks.
/// State at `at` depends strictly on tokens [0..at), so lookahead=0 allows exact shared-prefix hits and warm-end saves.
pub const snap_lookahead: u32 = 0;
pub const snap_cut_invariant = true;
pub const snap_fork = true;
/// Background reply prefill waits 150 ms for quiet before waking followers; safe across TP=2/TP=4 ranks because
/// rank 0 checks cancel/yield before every `follow.Leader.chunk` broadcast and releases slots in lockstep.
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;
pub const tp_warm_safe: bool = true;
pub const window_rows: u32 = engine.window_rows;
pub const explains_open = true;
/// --drafter: the checkpoint folder (its mtp.safetensors, DSpark) or the .safetensors file itself; rank 0 runs it.
pub const takes_drafter = true;

/// The server's reading of this rank's room after its load (the budget streams are admitted by); null if unreadable.
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    room: ?Room = null,
    vision: ?pictures.Limits = null, // --vision on every rank: rank 0's tower, every rank's image rows
    kv8: bool = false, // --kv-cache fp8
    kv4: bool = false, // --kv-cache int4: H-rotated int4 caches (inkling2/kv4.cuh)
};
/// A request's visual tokens in all unless --vision-image-tokens says otherwise.
pub const default_image_tokens: u32 = pictures.default_image_tokens;
/// The smallest room among the other ranks and whose it is.
pub const Peer = struct { bytes: u64, rank: usize };

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 0, // every slot's caches are made by `reserve`, after admission
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
    peer_room: ?Peer = null,
    target: *anyopaque, // the prompt cache keeps this rank group's states (snap_*)
    vision: ?*pictures.Offer = null, // the server's image offer (rank 0's processor and limits)
};

/// The tower's bytes on this rank: rank 0 holds it, its tensors plus scratch for a picture at the cap.
pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, _: u32, _: u32) !u64 {
    const p = admission.place() catch return 0;
    if (p.rank != 0) return 0;
    const c = try cfg.Config.read(a, io, dir);
    return tower.Tower.bytesFor(a, io, dir, c.vision, pictures.picture_tokens);
}

/// The text shards' bytes (vision.safetensors is counted beside them; a drafter's mtp.safetensors is not loaded).
pub fn tensorWeightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, vision: bool) !u64 {
    _ = vision;
    const files = try core.checkpoint.shardFiles(a, io, dir);
    defer core.checkpoint.freeShardFiles(a, files);
    var total: u64 = 0;
    for (files) |f| {
        const name = std.fs.path.basename(f);
        if (std.mem.indexOf(u8, name, "vision") != null or std.mem.indexOf(u8, name, "mtp") != null) continue;
        total += (try std.Io.Dir.cwd().statFile(io, f, .{})).size;
    }
    return total;
}

/// Bytes this rank's weights take: half the split tensors, the embedding and the routers whole.
pub fn weightShare(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, drafts: bool, _: u32, _: u32) u64 {
    _ = drafts;
    const p = admission.place() catch return total;
    if (p.world == 1) return total;
    const c = cfg.Config.read(a, io, dir) catch return total;
    const whole = @as(u64, c.vocab) * c.hidden * 2 + @as(u64, c.layers) * (@as(u64, c.experts) * c.hidden * 2 + c.experts * 4);
    if (total < whole) return total;
    return (total - whole) / p.world + whole;
}

/// Positions a stream holds: `context` plus the widest copy-burst window (256 rows), in whole 64-key tiles.
pub fn capacity(context: usize) usize {
    return std.mem.alignForward(usize, context + engine.max_decode_rows, 64);
}

const Owned = struct {
    gpa: std.mem.Allocator,
    lib: ?cuda.nccl.Library = null,
    comm: cuda.nccl.Comm = null,
    group: ?cuda.tp_group.Group = null, // lib and comm (owned above) with RoCE writes for two ranks' small gathers
    e: *engine.Engine,
    link: ?follow.Link = null,
    lanes: ink_lanes.Lanes,
    offer: ?*pictures.Offer = null,
    dir: []const u8 = "", // the target's folder: its config's mtp_config and its whole head for the drafter
};

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    _ = kernels;
    try @import("sys").environment.checkScope(.inkling2, @import("sys").environment.Process{});
    const p = try admission.place();
    try admission.check(ctx, p.world);
    if (std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
    try cuda.tp_watch.start(io, p.rank, p.world);
    return openRank(gpa, io, ctx, dir, o, p) catch |err| {
        cuda.tp_watch.fail(@errorName(err));
        return err;
    };
}

fn openRank(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, o: Options, p: admission.Place) !Loaded {
    var load_cache = core.checkpoint.cache.Load.begin(io, true);
    defer load_cache.deinit();
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .e = undefined, .lanes = undefined };
    var lib = try cuda.nccl.Library.open();
    errdefer lib.close();
    var id: cuda.nccl.UniqueId = undefined;
    if (p.rank == 0) {
        try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
        cuda.tp_watch.sendId(&id.internal);
    } else id.internal = try cuda.tp_watch.takeId(io);
    var comm: cuda.nccl.Comm = null;
    try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(p.world), id, @intCast(p.rank)), "ncclCommInitRank");
    own.lib = lib;
    own.comm = comm;
    errdefer _ = own.lib.?.api.ncclCommDestroy(own.comm);
    const cap = capacity(o.context);
    const lim: ?pictures.Limits = if (o.vision) |v| .{ .image_tokens = v.image_tokens, .max_images = @min(v.max_images, 64) } else null;
    // every shard byte, hashed beside the weights' load; the ranks compare the digests at ready
    var content: ?*core.checkpoint_identity.Content = try startIdentity(gpa, io, dir);
    errdefer if (content) |x| x.abandon();
    const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
    own.e = try engine.Engine.init(gpa, io, ctx.d, dir, p.rank, p.world, .{ .capacity = cap, .vision = lim, .sms = sms, .kv8 = o.kv8, .kv4 = o.kv4 });
    errdefer own.e.deinit();
    own.link = try follow.Link.init(gpa, ctx.d, &own.lib.?, own.comm, own.e.stream, @max(cap, own.e.pass_rows) + follow.batch_meta_max);
    errdefer own.link.?.deinit();
    // gathers up to a prompt call's partial by RoCE writes, both ranks or neither (TF_ROCE=0: NCCL); plan word on NCCL
    own.group = .{ .lib = own.lib.?, .comm = own.comm, .rank = p.rank, .world = p.world };
    try own.group.?.openRoce(gpa, io, ctx.d, own.e.stream, own.e.roceBytes());
    errdefer if (own.group.?.fast) |f| f.deinit();
    own.link.?.fast = own.group.?.fast;
    own.e.exchange = .{ .nccl = .{ .lib = &own.lib.?, .comm = own.comm, .group = &own.group.?, .ordered = try @import("forward.zig").orderedFromEnv() } };
    // Gate 3 Guardrail #4: all-gather loaded EXL3 expert width/parity digest across all TP ranks (fail closed on mismatch).
    if (!own.e.w.is_modelopt) {
        const exl3 = @import("exl3.zig");
        const mine = own.e.w.exl3LayoutDigest();
        const stride = @sizeOf(exl3.LayoutDigest);
        var buf = try cuda.DeviceBuffer.alloc(ctx.d, stride * p.world);
        defer buf.free();
        try buf.upload(p.rank * stride, std.mem.asBytes(&mine));
        try own.lib.?.check(own.lib.?.api.ncclAllGather(buf.ptr + p.rank * stride, buf.ptr, stride, .u8, own.comm, own.e.stream.handle), "ncclAllGather");
        try own.e.stream.synchronize();
        var all: [8]exl3.LayoutDigest = undefined;
        try buf.download(0, std.mem.sliceAsBytes(all[0..p.world]));
        exl3.verifyAllRanks(all[0..p.world], own.e.c.intermediate, own.e.c.layers, own.e.c.experts) catch |err| {
            std.log.err("inkling2: EXL3 expert parity/width mismatch across TP ranks (rank {d}: parity_mode={d}, width_max={d}, hash=0x{x:0>16})", .{ p.rank, mine.parity_mode, mine.width_max, mine.spans_hash });
            return err;
        };
    }
    const hashing = content.?;
    content = null;
    own.e.checkpoint_digest = readyDigest(try hashing.finish(), &own.e.c, cap, lim, kvFormat(o));
    try load_cache.finishAfter(.{ io, own.e.checkpoint_digest }, cuda.tp_watch.ready);
    // rank 0 admits by the smallest room of the ranks
    var peer: ?Peer = null;
    {
        const mine: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
        var rooms = try cuda.DeviceBuffer.alloc(ctx.d, 8 * p.world);
        defer rooms.free();
        try rooms.upload(p.rank * 8, std.mem.asBytes(&mine));
        try own.lib.?.check(own.lib.?.api.ncclAllGather(rooms.ptr + p.rank * 8, rooms.ptr, 8, .u8, own.comm, own.e.stream.handle), "ncclAllGather");
        try own.e.stream.synchronize();
        var all: [8]u64 = undefined;
        try rooms.download(0, std.mem.sliceAsBytes(all[0..p.world]));
        for (all[1..p.world], 1..) |r, q| if (peer == null or r < peer.?.bytes) {
            peer = .{ .bytes = r, .rank = q };
        };
    }
    if (p.rank != 0) {
        var fc: follow.Ctx = .{ .dir = dir, .group = &own.group.? };
        follow.follow(own.e, &own.link.?, &fc) catch |err| {
            std.log.err("rank {d}: following rank 0 stopped ({s})", .{ p.rank, @errorName(err) });
            cuda.tp_watch.fail(@errorName(err));
            std.c._exit(1);
        };
        cuda.tp_watch.ended();
        std.log.info("rank {d}: rank 0 ended; leaving", .{p.rank});
        fc.deinit();
        release(own);
        std.process.exit(0);
    }
    own.link.?.asleep = cuda.tp_watch.open();
    own.lanes = .{ .x = .{ .e = own.e, .link = &own.link.? } };
    own.dir = try gpa.dupe(u8, dir);
    if (lim) |l| own.offer = try pictures.Offer.init(gpa, io, l);
    return .{
        .backend = own.lanes.backend(),
        .facts = own.lanes.facts(),
        .rows = @intCast(own.e.maxWindowRows()),
        .stream_bytes = own.e.seqBytes(),
        .ctx = own,
        .deinit = close,
        .reserve = reserveFn,
        .peer_room = peer,
        .target = own,
        .vision = own.offer,
    };
}

/// The DSpark drafter of `dir` on rank 0's stream, reading its tapped rows (lanes' Drafted wrapper).
pub fn openDrafter(gpa: std.mem.Allocator, io: std.Io, p: *anyopaque, dir: []const u8, bits: u8) !struct { drafter: lanes.drafter.Drafter, ctx: *anyopaque, close: *const fn (*anyopaque) void, reserve: *const fn (*anyopaque, u32) anyerror!void } {
    if (bits != 0 and bits != 4 and bits != 16) return error.DSparkBits; // every value serves the stored bf16 weights
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.lanes.lanes.count() != 0) return error.TapsAfterStreams;
    const d = blk: {
        if (try splitFor(own)) |sp| {
            // the other rank opens its part beside this rank's (its taps on first, the same folder there)
            var words: [256]u32 = @splat(0);
            if (dir.len > words.len * 4) return error.DSparkPath;
            @memcpy(std.mem.sliceAsBytes(&words)[0..dir.len], dir);
            try own.lanes.x.draft(@backingInt(dspark.Op.open), dir.len, words[0 .. (dir.len + 3) / 4]);
            if (dspark.Drafter.init(gpa, io, own.e, own.dir, dir, sp)) |x| break :blk x else |err| {
                if (err != error.DSparkPeerFailed) return err;
                std.log.warn("Inkling 2 Small DSpark: rank 1 could not open its part; rank 0 drafts alone (TF_INKLING2_DSPARK_TP2=0)", .{});
            }
        }
        break :blk try dspark.Drafter.init(gpa, io, own.e, own.dir, dir, null);
    };
    if (d.split) |sp| {
        std.log.info("Inkling 2 Small DSpark: {d} drafts a block from {s}, split over {d} ranks (TF_INKLING2_DSPARK_TP2=1: heads, key heads and intermediate rows by rank, draft logits on each rank's resident head rows), {d:.2} GiB fixed and {d:.2} GiB a stream on rank 0", .{ dspark.depth, dir, sp.world, gib(d.fixedBytes()), gib(d.streamBytes()) });
    } else std.log.info("Inkling 2 Small DSpark: {d} drafts a block from {s} on rank 0, {s} weights and the whole head, {d:.2} GiB fixed, {d:.2} GiB a stream", .{ dspark.depth, dir, if (d.fp8) "fp8" else "bf16", gib(d.fixedBytes()), gib(d.streamBytes()) });
    return .{ .drafter = d.drafter(), .ctx = d, .close = closeDrafter, .reserve = reserveDrafter };
}

/// TF_INKLING2_DSPARK_TP2 (default on at TP=2, and at TP=4 when RoCE all-reduce is active): the drafter split over all
/// ranks, when the target's head rows are resident 8-bit or bf16 and the drafter runs FP8; else rank 0 drafts alone.
fn splitFor(own: *Owned) !?dspark.Split {
    const env = @import("sys").environment;
    const sh = own.e.w.share;
    const default_on = sh.world == 2 or (sh.world == 4 and own.group != null and own.group.?.fast != null);
    if (!try env.read(bool, "TF_INKLING2_DSPARK_TP2", default_on)) return null;
    const why: ?[]const u8 = if (sh.world != 2 and sh.world != 4)
        "it splits over two or four ranks"
    else if (own.e.w.head == .exl3)
        "the head is EXL3 (no resident 8-bit or bf16 rows to score on)"
    else if (!try env.read(bool, "TF_INKLING2_DSPARK_FP8", true))
        "it needs TF_INKLING2_DSPARK_FP8=1"
    else
        null;
    if (why) |w| {
        std.log.warn("Inkling 2 Small DSpark: TF_INKLING2_DSPARK_TP2 off: {s}; rank 0 drafts alone", .{w});
        return null;
    }
    return .{ .rank = 0, .world = sh.world, .group = &own.group.?, .leader = &own.lanes.x };
}

fn gib(n: usize) f64 {
    return @as(f64, @floatFromInt(n)) / (1 << 30);
}

fn closeDrafter(p: *anyopaque) void {
    const d: *dspark.Drafter = @ptrCast(@alignCast(p));
    d.deinit();
}

fn reserveDrafter(p: *anyopaque, streams: u32) anyerror!void {
    const d: *dspark.Drafter = @ptrCast(@alignCast(p));
    try d.reserve(streams);
}

/// The host's admitted stream count: every rank's slots made at once.
fn reserveFn(ptr: *anyopaque, streams: u32) anyerror!void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    try own.lanes.x.reserve(streams);
}

/// A state kept at `at`: its bytes on this rank (rings and conv states; the global rows stay in their slot).
pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    _ = at;
    const own: *Owned = @ptrCast(@alignCast(ptr));
    return own.e.stateBytes();
}

/// The prompt pass stands at `at` (a mark at a chunk start): every rank copies the state there under one new id.
pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    _ = owner;
    const own: *Owned = @ptrCast(@alignCast(ptr));
    if (own.e.pos() != at) return error.NotAtMark;
    const k = try own.gpa.create(follow.Kept);
    errdefer own.gpa.destroy(k);
    k.* = try own.lanes.x.save(at);
    own.e.states.bindSaved(k.id, k);
    return k;
}

/// Bind (or clear with null) the prompt-cache expiry callback fired when `kept.Store.overwrite` invalidates a state.
pub fn snap_bind_expire(ptr: *anyopaque, ctx: ?*anyopaque, call: ?*const fn (*anyopaque, *anyopaque) void) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.e.states.on_expire = if (ctx != null and call != null) .{ .ctx = ctx.?, .call = call.? } else null;
}

/// A restore outside a prompt pass would leave the other rank behind: states resume inside it (Lanes.resumeFrom).
pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    _ = ptr;
    _ = owner;
    _ = saved;
    return error.RestoredInPromptPass;
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    const k: *follow.Kept = @ptrCast(@alignCast(saved));
    own.lanes.x.drop(k.id);
    own.gpa.destroy(k);
}

fn close(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    cuda.tp_watch.ended();
    own.lanes.x.end() catch {};
    own.lanes.deinit();
    release(own);
}

fn release(own: *Owned) void {
    if (own.dir.len > 0) own.gpa.free(own.dir);
    if (own.offer) |v| v.deinit();
    if (own.link) |*l| l.deinit();
    own.e.deinit();
    if (own.group) |*g| if (g.fast) |f| f.deinit();
    if (own.lib) |*lib| {
        _ = lib.api.ncclCommDestroy(own.comm);
        lib.close();
    }
    own.gpa.destroy(own);
}

/// Every shard byte of the pack, hashed on threads: both ranks read whole files, so their digests must match.
pub fn startIdentity(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*core.checkpoint_identity.Content {
    return core.checkpoint_identity.Content.start(gpa, io, dir, false);
}

/// What the ranks compare at ready: every shard byte, the config the engine runs and the stream shape.
/// The cache format the ready digest binds: 0 bf16, 1 fp8, 2 int4 (bf16 and fp8 keep the digests they had).
pub fn kvFormat(o: Options) u64 {
    return if (o.kv4) 2 else @intFromBool(o.kv8);
}

pub fn readyDigest(shards: [32]u8, c: *const cfg.Config, cap: usize, lim: ?pictures.Limits, kv: u64) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(&shards);
    c.hash(&h);
    const shape = [4]u64{ cap, if (lim) |l| l.image_tokens else 0, if (lim) |l| l.max_images else 0, kv };
    h.update(std.mem.sliceAsBytes(&shape));
    return h.finalResult();
}

/// The server's words for this family's refusals.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return admission.explain(err) orelse switch (err) {
        error.NoCommId => "Inkling 2's ranks meet over NCCL: set NCCL_COMM_ID to rank 0's address:port on both hosts",
        error.UnexpectedInkling2Tensor => "a tensor is not stored as the Inkling 2 EXL3 pack stores it (the log names it)",
        error.NotExl3 => "Inkling 2 on CUDA reads EXL3 packs: config.json needs a quantization_config with quant_method exl3",
        error.UnsupportedExl3 => "this EXL3 checkpoint is neither an exllamav3 1.x pack on mul1 nor mcg routed experts beside BF16 dense weights, the forms validated here",
        error.CheckpointBytesDiffer => "the two ranks' packs or settings differ: copy the same pack to both hosts and start both alike",
        error.NoVision => "images need --vision on both ranks (rank 0 runs the tower from the pack's vision.safetensors)",
        error.ImagePlaceholders => "the prompt's image placeholders do not match its pictures",
        error.ImageTooLarge => pictures.Offer.explain(error.ImageTooLarge).?,
        error.Inkling2NoRollback => "Inkling 2 rolls a window back only right after its verify (another forward ran in between)",
        error.Inkling2KeepPath => "Inkling 2 keeps a prefix of a verified window: a kept path is empty or longer than the window",
        error.Inkling2TapsNotHeld => "the DSpark drafter asked for tapped rows rank 0 no longer holds (kept until the stream's next forward)",
        error.UnsupportedInkling2Taps => "a drafter asked Inkling 2 Small for taps other than its DSpark head's (layers 5, 11, 17, 23, 29, 35, 41 and the final norm, 48)",
        error.UnpreparedInkling2Taps => "Inkling 2's tapped rows were read before the drafter attached",
        error.TapsAfterStreams => "the DSpark drafter attaches before any stream opens",
        error.DSparkPeerFailed => "the DSpark drafter's other rank could not open its part (its log names why)",
        error.DSparkPath => "--drafter: the path is too long to send to the other rank (1,024 bytes at most)",
        error.DSparkBits => "--drafter-bits: Inkling 2 Small's DSpark head serves its stored bf16 weights (0, 4 or 16 all load them)",
        error.DSparkMissingFile => "--drafter: no mtp.safetensors in that folder; name the checkpoint folder or the .safetensors file",
        error.DSparkMissingTensor, error.DSparkTensorShape => "--drafter: that mtp.safetensors is not Inkling 2 Small's DSpark head (the log names the tensor)",
        error.DSparkNotConfigured, error.UnsupportedDSparkConfig => "--drafter: the checkpoint's mtp_config is not the DSpark head this engine serves (5 layers, block 8, rank 256, taps 5/11/17/23/29/35/41/48)",
        else => null,
    };
}

test "native: refusals explain themselves; a stream's capacity holds the context and a window in whole tiles" {
    try std.testing.expect(explain(null, error.Inkling2RequiresSm121) != null);
    try std.testing.expect(explain(null, error.Inkling2RequiresTwoRanks) != null);
    try std.testing.expect(explain(null, error.NoCommId) != null);
    try std.testing.expectEqual(@as(usize, 1048576 + engine.max_decode_rows), capacity(1048576));
    try std.testing.expectEqual(@as(usize, 131072 + engine.max_decode_rows), capacity(131072));
}

test "native: the ranks compare every shard byte, so one changed byte in a pack changes the digest" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const head = "{\"t\":{\"dtype\":\"U8\",\"shape\":[64],\"data_offsets\":[0,64]}}";
    var bytes: [8 + head.len + 64]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], head.len, .little);
    @memcpy(bytes[8..][0..head.len], head);
    for (bytes[8 + head.len ..], 0..) |*b, i| b.* = @truncate(i);
    const subs = [_][]const u8{ "a", "b", "c" };
    var got: [3][32]u8 = undefined;
    for (subs, &got, 0..) |sub, *g, k| {
        if (k == 2) bytes[bytes.len - 1] ^= 1; // the last tensor byte of the third copy
        try tmp.dir.createDirPath(io, sub);
        var d = try tmp.dir.openDir(io, sub, .{});
        defer d.close(io);
        try d.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
        try d.writeFile(io, .{ .sub_path = "model.safetensors", .data = &bytes });
        const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, sub });
        defer gpa.free(path);
        g.* = try (try startIdentity(gpa, io, path)).finish();
    }
    try std.testing.expectEqual(got[0], got[1]);
    try std.testing.expect(!std.mem.eql(u8, &got[0], &got[2]));
    try std.testing.expect(!std.mem.eql(u8, &got[0], &@as([32]u8, @splat(0))));
    try std.testing.expect(explain(null, error.CheckpointBytesDiffer) != null);
}

test "native: the ready digest binds the config the engine runs, so a config-only change differs" {
    const gpa = std.testing.allocator;
    const text = @embedFile("fixtures/config.json");
    const eps = "\"rms_norm_eps\": 1e-06";
    const at = std.mem.indexOf(u8, text, eps).?; // the text model's, the first in the file
    const other = try std.mem.concat(gpa, u8, &.{ text[0..at], "\"rms_norm_eps\": 1e-05", text[at + eps.len ..] });
    defer gpa.free(other);
    const a = try cfg.parse(gpa, text);
    const b = try cfg.parse(gpa, other);
    try std.testing.expect(a.eps != b.eps);
    const shards: [32]u8 = @splat(7);
    const base = readyDigest(shards, &a, capacity(131072), null, 0);
    try std.testing.expectEqual(base, readyDigest(shards, &try cfg.parse(gpa, text), capacity(131072), null, 0));
    try std.testing.expect(!std.mem.eql(u8, &base, &readyDigest(shards, &b, capacity(131072), null, 0)));
    try std.testing.expect(!std.mem.eql(u8, &base, &readyDigest(shards, &a, capacity(1048576), null, 0)));
    try std.testing.expect(!std.mem.eql(u8, &base, &readyDigest(shards, &a, capacity(131072), .{ .image_tokens = 1024, .max_images = 8 }, 0)));
    try std.testing.expect(!std.mem.eql(u8, &base, &readyDigest(@splat(8), &a, capacity(131072), null, 0)));
    try std.testing.expect(!std.mem.eql(u8, &base, &readyDigest(shards, &a, capacity(131072), null, 1)));
    try std.testing.expect(!std.mem.eql(u8, &readyDigest(shards, &a, capacity(131072), null, 1), &readyDigest(shards, &a, capacity(131072), null, 2)));
    try std.testing.expectEqual(@as(u64, 2), kvFormat(.{ .context = 1, .drafts = false, .kv8 = true, .kv4 = true }));
}
