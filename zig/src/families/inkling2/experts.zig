//! Inkling 2's routed experts on core exl3_experts: core's item plan, grouped kernels and softcapped epilogue.
const std = @import("std");
const cuda = @import("cuda");

const ex = cuda.exl3_experts;
const grouped = cuda.grouped;

/// The two SwiGLU softcaps (config.json mlp_gate_softcap, mlp_up_softcap).
pub const Caps = struct { gate: f32, up: f32 };

/// The least and most half-bit widths (k2) among a layer's expert tensors, as the loader read them.
pub const Bits = struct { lo: u32, hi: u32 };

/// Calls of at least this many rows take 32-member items on core's wide kernel (64 columns a block, mul1 only).
pub const wide_from = 512;

/// mcg calls of at least this many rows take the 64-member tiled prompt kernels when the layer's gate/up and down
/// widths are each uniform and 2, 3 or 4 bits (measured on Inkling-2-Small's TP=2 shapes with shared_gu_in + nb +
/// down_fuse: 1.03x at 128 rows, 1.34x at 512, 1.87x at 720, 3.09x at 1,024).
pub const prompt_from = 128;

/// The tiled prompt kernels' members an item (64 for FP16/non-MXFP8, 240 = 3 x 80 persistent M-loop for MXFP8,
/// 160 = 2 x 80 / 128 + 32 for TP4 width <= 640 where finer items keep all 48 SMs balanced).
const prompt_tile = 64;
const prompt_persist_tile = 240;
const prompt_persist_tile_tp4 = 160;
const prompt_persist_tile_gu = 128;
const prompt_persist_tile_dn = 160;

fn persistTile(width: usize) usize {
    return if (width <= 640) prompt_persist_tile_tp4 else prompt_persist_tile;
}

/// Persistent MXFP8 M-loop route tiles `{ gu_tile, dn_tile }`.
/// When `split_pt` is true (TF_INKLING2_SPLIT_PT=1), splits gate/up (128 = 80+48) and down (160 = 80+80)
/// into two non-overlapping route plans for finer SM balance across 384 experts.
pub fn persistTiles(width: usize, split_pt: bool) [2]usize {
    if (split_pt) return .{ prompt_persist_tile_gu, prompt_persist_tile_dn };
    const t = persistTile(width);
    return .{ t, t };
}

/// TF_INKLING2_EXL3_PROMPT_128 (default 0): calls of at least this many rows take the 128-member kernels
/// (tf_exl3_prompt128_*: an expert's weights decoded once per 128 of its rows, the 64-member kernels' bits). Off by
/// default: on GB10 at Inkling-2-Small's TP=2 shapes they measured 3-35% slower than the 64-member kernels at
/// 3,072-4,096 rows (one 512-thread block an SM against two of 256; these calls are not decode-bound).
pub const prompt128_from = 3072;
const prompt128_tile = 128;

/// The fast mcg kernels in core's exl3_experts image (TF_INKLING2_EXL3_FAST, default 1).
const Fast = struct {
    dec: cuda.Function, // tf_exl3_grouped_dec_1: 64 columns by 16 members, tf_exl3_grouped_1's sums
    dec_si: cuda.Function, // shared-input gate/up variant (reads x0[r / slots])
    dec_swap: bool = false, // TF_INKLING2_EXL3_DEC_SWAP: `dec` is tf_exl3_grouped_dec_1t (grid x the column block)
    tail_core: u32 = 0, // TF_INKLING2_EXL3_TAIL_CORE: bit 1 gate/up, bit 2 down on core's 128-column kernel above 16 rows
    gu: [3]cuda.Function, // the softcapped gate/up prompt kernels at k2 4, 6, 8 (2, 3, 4 bits)
    dn: [3]cuda.Function, // the down prompt kernels at k2 4, 6, 8
    combine: cuda.Function, // tf_exl3_slots_combine: the routing-weighted sum of a row's slot outputs
    wide: ?Wide = null, // TF_INKLING2_EXL3_PROMPT_128
    rot_rows: ?cuda.Function = null, // TF_INKLING2_EXL3_SHARED_IN (default 1): tf_exl3_experts_rot_rows
    dn_fuse: ?[3]cuda.Function = null, // TF_INKLING2_DOWN_FUSE: dn with tf_exl3_slots_combine in its epilogue
    nb: ?Nb = null, // TF_INKLING2_PROMPT_NB: the 64-member kernels with the item's 16-member blocks fixed at compile time
    combine_nd: ?cuda.Function = null, // TF_INKLING2_EXL3_NO_SLOT_ROWS: tf_exl3_down_combine_nd (no dead slot-row stores)
    combine_nd_bf16: ?cuda.Function = null, // TF_INKLING2_EXL3_COMBINE_BF16: direct BF16 out for RoCE allReduceBf16 (0-ULP)
    dec_w8_si: ?cuda.Function = null, // TF_INKLING2_EXL3_DEC_W8: unified 8-warp ring-only SI gate/up (sk=1, 0-ULP vs g_sk=2)
    dec_w8_si_4cta: ?cuda.Function = null, // 4-CTA/SM variant of dec_w8_si (0-ULP) eliminating TP4 width=640 r<=2 tail wave
    dec_dn_t: ?cuda.Function = null, // TF_INKLING2_EXL3_DEC_DN: swapped 4-warp ring-only down for all rows (0-ULP vs grouped_1/dec_1)

    fn resolve(m: cuda.Module) !Fast {
        const swap = try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_DEC_SWAP", false);
        return .{
            .dec = try m.function(if (swap) "tf_exl3_grouped_dec_1t" else "tf_exl3_grouped_dec_1"),
            .dec_si = try m.function(if (swap) "tf_exl3_grouped_dec_1t_si" else "tf_exl3_grouped_dec_1_si"),
            .dec_swap = swap,
            .tail_core = try @import("sys").environment.read(u32, "TF_INKLING2_EXL3_TAIL_CORE", 0),
            .gu = .{ try m.function("tf_exl3_prompt_gu_capped_k4"), try m.function("tf_exl3_prompt_gu_capped_k6"), try m.function("tf_exl3_prompt_gu_capped_k8") },
            .dn = .{ try m.function("tf_exl3_prompt_down_k4"), try m.function("tf_exl3_prompt_down_k6"), try m.function("tf_exl3_prompt_down") },
            .combine = try m.function("tf_exl3_slots_combine"),
            .wide = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_PROMPT_128", false)) try Wide.resolve(m) else null,
            .rot_rows = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_SHARED_IN", true)) try m.function("tf_exl3_experts_rot_rows") else null,
            .dn_fuse = if (try fuseFromEnv()) .{ try m.function("tf_exl3_prompt_down_k4_fuse"), try m.function("tf_exl3_prompt_down_k6_fuse"), try m.function("tf_exl3_prompt_down_fuse") } else null,
            .combine_nd = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_NO_SLOT_ROWS", true)) try m.function("tf_exl3_down_combine_nd") else null,
            .combine_nd_bf16 = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_COMBINE_BF16", true)) try m.function("tf_exl3_down_combine_nd_bf16") else null,
            .dec_w8_si = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_DEC_W8", true)) try m.function("tf_exl3_grouped_dec_w8_1_si") else null,
            .dec_w8_si_4cta = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_DEC_W8", true)) try m.function("tf_exl3_grouped_dec_w8_1_si_4cta") else null,
            .dec_dn_t = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_DEC_DN", true)) try m.function("tf_exl3_grouped_dec_dn_1t") else null,
            .nb = if (try @import("sys").environment.read(bool, "TF_INKLING2_PROMPT_NB", true)) .{
                .gu = .{ try m.function("tf_exl3_prompt_gu_capped_nb_k4"), try m.function("tf_exl3_prompt_gu_capped_nb_k6"), try m.function("tf_exl3_prompt_gu_capped_k8") },
                .dn = .{ try m.function("tf_exl3_prompt_down_nb_k4"), try m.function("tf_exl3_prompt_down_nb_k6"), try m.function("tf_exl3_prompt_down_nb") },
                .dn_fuse = .{ try m.function("tf_exl3_prompt_down_k4_fuse_nb"), try m.function("tf_exl3_prompt_down_k6_fuse_nb"), try m.function("tf_exl3_prompt_down_fuse_nb") },
            } else null,
        };
    }
};

/// The 128-member prompt kernels at k2 4, 6, 8 and their dynamic shared bytes (the image's tf_exl3_prompt128_smem),
/// opted in at load.
const Wide = struct {
    gu: [3]cuda.Function,
    dn: [3]cuda.Function,
    smem: [3]u32,

    fn resolve(m: cuda.Module) !Wide {
        var w: Wide = .{
            .gu = .{ try m.function("tf_exl3_prompt128_gu_capped_k4"), try m.function("tf_exl3_prompt128_gu_capped_k6"), try m.function("tf_exl3_prompt128_gu_capped_k8") },
            .dn = .{ try m.function("tf_exl3_prompt128_down_k4"), try m.function("tf_exl3_prompt128_down_k6"), try m.function("tf_exl3_prompt128_down_k8") },
            .smem = undefined,
        };
        const g = try m.global("tf_exl3_prompt128_smem");
        if (g.len != @sizeOf([3]i32)) return error.BadExperts;
        var v: [3]i32 = undefined;
        try m.d.check(m.d.api.cuMemcpyDtoH_v2(&v, g.ptr, g.len), "cuMemcpyDtoH");
        for (&w.smem, v, w.gu, w.dn) |*sm, b, gu, dn| {
            if (b <= 0 or b > 99 * 1024) return error.BadExperts;
            sm.* = @intCast(b);
            try gu.allowDynamicShared(sm.*);
            try dn.allowDynamicShared(sm.*);
        }
        std.log.info("inkling2: TF_INKLING2_EXL3_PROMPT_128=1: tiled prompt calls from {d} rows on 128-member items ({d}/{d}/{d} B of shared memory at 2/3/4 bits)", .{ prompt128_from, w.smem[0], w.smem[1], w.smem[2] });
        return w;
    }
};

/// The index of a prompt kernel for a verified half-bit width (4, 6 or 8), else null.
fn promptWidth(k2: u32) ?usize {
    return switch (k2) {
        4 => 0,
        6 => 1,
        8 => 2,
        else => null,
    };
}

/// Whether a layer's call of `rows` rows takes the tiled prompt kernels.
pub fn promptable(l: ex.Layer, rows: usize) bool {
    return rows >= prompt_from and l.codebook == .mcg and l.gu_stride == 0 and promptWidth(l.uniform_k2_gu) != null and
        promptWidth(l.uniform_k2_d) != null and l.dims % 256 == 0 and l.width % 128 == 0;
}

const Mxfp8 = struct {
    mod: cuda.Module,
    quant: cuda.Function,
    rot_quant: cuda.Function,
    gu_k4: cuda.Function,
    gu_k6: cuda.Function,
    gu_q_k4: cuda.Function,
    gu_q_k6: cuda.Function,
    dn_fuse_k4: cuda.Function,
    dn_fuse_k6: cuda.Function,
    dn_fuse_k8: cuda.Function,
    dn_nofuse_k4: cuda.Function,
    dn_nofuse_k6: cuda.Function,
    dn_nofuse_k8: cuda.Function,
    dn_band_k4: cuda.Function,
    dn_band_k6: cuda.Function,
    dn_band_k8: cuda.Function,
    dn_band_fp8_k4: cuda.Function,
    dn_band_fp8_k6: cuda.Function,
    dn_band_fp8_k8: cuda.Function,
    combine_slice_bf16: cuda.Function,
    combine_band_bf16: cuda.Function,
    combine_band_fp8: cuda.Function,
};

/// Core's experts module and the plan kernels of the shared experts image.
pub const Kernels = struct {
    main: ex.Experts,
    mod: cuda.Module,
    router: grouped.Router,
    fast: ?Fast = null,
    mxfp8: ?Mxfp8 = null,
    split_pt: bool = false,
    /// TF_INKLING2_PDL (Modules.load sets it): tf_exl3_grouped_dec_1 launches dependent (it opens with tf_pdl::enter()).
    pdl: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        var main = try ex.Experts.load(d);
        errdefer main.unload();
        var mod = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer mod.unload();
        const fast = if (try fastFromEnv()) try Fast.resolve(main.mod) else null;
        const split_pt = try @import("sys").environment.read(bool, "TF_INKLING2_SPLIT_PT", false);
        const mxfp8: ?Mxfp8 = if (try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_PROMPT_MXFP8", true) and try d.currentCapability() >= 120) blk: {
            var mm = try cuda.Module.load(d, cuda.kernels.inkling2_exl3_mxfp8);
            errdefer mm.unload();
            break :blk .{
                .mod = mm,
                .quant = try mm.function("tf_exl3_quant_x_row_perm16"),
                .rot_quant = try mm.function("tf_exl3_rot_quant_x_perm16"),
                .gu_k4 = try mm.function("tf_exl3_prompt_gu_mxfp8_k4"),
                .gu_k6 = try mm.function("tf_exl3_prompt_gu_mxfp8_k6"),
                .gu_q_k4 = try mm.function("tf_exl3_prompt_gu_mxfp8_q_k4"),
                .gu_q_k6 = try mm.function("tf_exl3_prompt_gu_mxfp8_q_k6"),
                .dn_fuse_k4 = try mm.function("tf_exl3_prompt_down_mxfp8_k4_fuse"),
                .dn_fuse_k6 = try mm.function("tf_exl3_prompt_down_mxfp8_k6_fuse"),
                .dn_fuse_k8 = try mm.function("tf_exl3_prompt_down_mxfp8_k8_fuse"),
                .dn_nofuse_k4 = try mm.function("tf_exl3_prompt_down_mxfp8_k4_nofuse"),
                .dn_nofuse_k6 = try mm.function("tf_exl3_prompt_down_mxfp8_k6_nofuse"),
                .dn_nofuse_k8 = try mm.function("tf_exl3_prompt_down_mxfp8_k8_nofuse"),
                .dn_band_k4 = try mm.function("tf_exl3_prompt_down_band_k4_compact"),
                .dn_band_k6 = try mm.function("tf_exl3_prompt_down_band_k6_compact"),
                .dn_band_k8 = try mm.function("tf_exl3_prompt_down_band_k8_compact"),
                .dn_band_fp8_k4 = try mm.function("tf_exl3_prompt_down_band_fp8_k4"),
                .dn_band_fp8_k6 = try mm.function("tf_exl3_prompt_down_band_fp8_k6"),
                .dn_band_fp8_k8 = try mm.function("tf_exl3_prompt_down_band_fp8_k8"),
                .combine_slice_bf16 = try mm.function("tf_exl3_slots_combine_bf16"),
                .combine_band_bf16 = try mm.function("tf_exl3_slots_combine_band_bf16"),
                .combine_band_fp8 = try mm.function("tf_exl3_slots_combine_band_fp8"),
            };
        } else null;
        return .{ .main = main, .mod = mod, .router = try grouped.Router.resolve(mod), .fast = fast, .mxfp8 = mxfp8, .split_pt = split_pt };
    }

    pub fn unload(k: *Kernels) void {
        if (k.mxfp8) |*m| m.mod.unload();
        k.mod.unload();
        k.main.unload();
    }

    /// True iff grouped decode combine writes direct BF16 (TF_INKLING2_EXL3_COMBINE_BF16=1).
    pub fn hasCombineBf16(k: *const Kernels) bool {
        return if (k.fast) |f| f.combine_nd_bf16 != null else false;
    }
};

fn align256(n: usize) usize {
    return (n + 255) / 256 * 256;
}

/// The plan's buffers: members, items, counts, then the wide plan's rank and hist.
fn planSizes(l: ex.Layer, rows: usize, slots: usize) [5]usize {
    const p = rows * slots;
    const hist = if (p > grouped.small) (p + grouped.small - 1) / grouped.small * (l.experts + 1) else 1;
    return .{ p * 4, grouped.maxItems(p, l.experts + 1, 16) * 12, 8, p * 4, hist * 4 };
}

fn planBytes(l: ex.Layer, rows: usize, slots: usize) usize {
    var n: usize = 0;
    for (planSizes(l, rows, slots)) |b| n += align256(b);
    return n;
}

/// One Buffers' expert scratch, carved again for each call at the call's own pairs (patch 0013).
/// Every call writes, in stream order: xg and xu (rot_in), then xd (gate/up), then y or z, then out. The slot rows
/// y take xg|xu's bytes (P * D * 4 = both): on the tiled kernels down writes y after gate/up last read xg and xu,
/// and on the grouped kernels down_combine writes y from z, long after gate/up. z (the grouped kernels' K-split
/// partials) is only carved for a grouped call, past xd, and is sized for the most rows a grouped call takes.
pub const Scratch = struct {
    plan: u64, // the item plan for `rows` rows (planSizes)
    body: u64, // the call's xg | xu (y over both), xd, then z on the grouped kernels (compact omits xu for tiled MXFP8)
    rows: usize, // the most rows a call takes
    slots: usize, // slots a row, at most 32
    grouped_rows: usize, // the most rows a call takes on the grouped kernels (z holds those partials)
    has_xu: bool = true, // false when compact MXFP8 scratch omits xu (lazy upgrade via Buffers.ensureExsFull on fallback)
};

/// The grouped kernels' K-split partials of one pair, in fp32 elements (core's z).
fn zPair(l: ex.Layer) !usize {
    const g_sk = try ex.plan(l.dims, l.width, true);
    const d_sk = try ex.plan(l.width, l.dims, false);
    return @max(2 * g_sk * l.width, d_sk * l.dims);
}

/// A call's body bytes at `pairs` pairs: xg | xu (y over them), xd, and z when the call takes the grouped kernels.
fn bodyBytes(l: ex.Layer, pairs: usize, with_z: bool) !usize {
    var n = 2 * align256(pairs * l.dims * 2) + align256(pairs * l.width * 2);
    if (with_z) n += align256(try zPair(l) * pairs * 4);
    if (!with_z and fuseFromEnv() catch false) n += fuseBytes(l, pairs);
    return n;
}

/// Compact MXFP8 tiled body bytes at `pairs` pairs: keeps xg (aliased by xq/xsc during gu, then BF16 y during mx_dn),
/// omits xu (saving pairs * dims * 2 = 576 MiB @ 8192 rows, 288 MiB @ 4096 rows), keeps xd + fuse counters.
fn bodyBytesCompact(l: ex.Layer, pairs: usize) usize {
    var n = align256(pairs * l.dims * 2) + align256(pairs * l.width * 2);
    if (fuseFromEnv() catch false) n += fuseBytes(l, pairs);
    return n;
}

/// TF_INKLING2_DOWN_FUSE (opt-in): a tiled call's down sums each row's slots in its epilogue (completion counters a
/// (row, 256-column block), the combine's order and bits; after MiaAI-Lab GLM-5.3-DERISKED-Cyber 0208 and Matt
/// Mastracci's fused expert combine). Kernels.load and the scratch sizing read it alike.
pub fn fuseFromEnv() !bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_DOWN_FUSE", true);
}

/// The fused down's counters past a tiled call's xd: int32 a (row, 256-column block), sized on pairs (rows at most).
fn fuseBytes(l: ex.Layer, pairs: usize) usize {
    return align256(pairs * (l.dims / 256) * 4);
}

/// TF_INKLING2_PROMPT_NB (opt-in): the 64-member gate/up (2 and 3 bits; 4 bits keeps its kernel), down and fused down
/// with the item's 16-member block count a compile-time constant: one branch an item and none in the k loop, so the
/// next tile's trellis decode issues beside the MMAs (after MiaAI-Lab GLM-5.3-DERISKED-Cyber 0078's per-block
/// specialisation). The same tiles, MMA chain, epilogues and bits.
const Nb = struct { gu: [3]cuda.Function, dn: [3]cuda.Function, dn_fuse: [3]cuda.Function };

/// tf_exl3_prompt_down*_fuse's DownFuse (exl3_experts.cu).
const DownFuse = extern struct { cnt: u64, wts: u64, out: u64, band: i32, items: i32 };

/// TF_INKLING2_EXL3_FAST (default 1): the fast mcg kernels; Kernels.load and Buffers.init read it alike.
pub fn fastFromEnv() !bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_EXL3_FAST", true);
}

/// The most rows a call of up to `rows` rows takes on the grouped kernels: under the tiled kernels' first rows when
/// `fast` and every layer (one expert layer each) is promptable from there, else every row.
pub fn groupedRows(layers: []const ex.Layer, fast: bool, rows: usize) usize {
    if (!fast or rows < prompt_from) return rows;
    for (layers) |l| if (!promptable(l, prompt_from)) return rows;
    return prompt_from - 1;
}

/// Bytes for calls of up to `rows` rows of `slots` slots, `grouped_rows` of them at most on the grouped kernels.
/// Reserves two non-overlapping plan regions (`planAt` + `planDnAt`) for split gu/dn persistent MXFP8 tiles.
pub fn scratchBytes(l: ex.Layer, rows: usize, slots: usize, grouped_rows: usize) !usize {
    if (grouped_rows > rows) return error.BadExperts;
    const tiled = if (grouped_rows < rows) try bodyBytes(l, rows * slots, false) else 0;
    return 2 * planBytes(l, rows, slots) + @max(tiled, try bodyBytes(l, grouped_rows * slots, true));
}

/// Compact scratch bytes omitting `xu` on the tiled MXFP8 path (keeps `xg` for aliased `xq`/`xsc` -> BF16 `sc.y`,
/// and keeps full `grouped_rows` body with `z` so grouped decode calls <= grouped_rows fit without reallocation).
pub fn scratchBytesCompact(l: ex.Layer, rows: usize, slots: usize, grouped_rows: usize) !usize {
    if (grouped_rows > rows) return error.BadExperts;
    const tiled = if (grouped_rows < rows) bodyBytesCompact(l, rows * slots) else 0;
    return 2 * planBytes(l, rows, slots) + @max(tiled, try bodyBytes(l, grouped_rows * slots, true));
}

/// The scratch over one allocation of scratchBytes() at `base`.
pub fn scratch(base: u64, l: ex.Layer, rows: usize, slots: usize, grouped_rows: usize) !Scratch {
    if (grouped_rows > rows or slots < 1 or slots > 32) return error.BadExperts;
    _ = try zPair(l); // the tiles exist
    return .{ .plan = base, .body = base + 2 * planBytes(l, rows, slots), .rows = rows, .slots = slots, .grouped_rows = grouped_rows, .has_xu = true };
}

/// Compact scratch over one allocation of scratchBytesCompact() at `base` (no `xu` on tiled calls).
pub fn scratchCompact(base: u64, l: ex.Layer, rows: usize, slots: usize, grouped_rows: usize) !Scratch {
    if (grouped_rows > rows or slots < 1 or slots > 32) return error.BadExperts;
    _ = try zPair(l); // the tiles exist
    return .{ .plan = base, .body = base + 2 * planBytes(l, rows, slots), .rows = rows, .slots = slots, .grouped_rows = grouped_rows, .has_xu = false };
}

/// Whether `runPromptWith` for this layer/call uses the compact MXFP8 path (`fused_rot_q && use_mx_dn`),
/// aliasing `xq`/`xsc` into `sc.xg` (dead before `mx_dn` writes BF16 `sc.y`) and never touching `sc.xu`.
pub fn usesCompactMxfp8(e: *const Kernels, l: ex.Layer, rows: usize, slots: usize, combine: bool, allow_mxfp8: bool) bool {
    const f = e.fast orelse return false;
    if (!allow_mxfp8 or e.mxfp8 == null or !combine or !promptable(l, rows)) return false;
    const wide = rows >= prompt128_from and f.wide != null;
    if (wide) return false;
    const shared = f.rot_rows != null and l.shared_gu_in;
    if (!shared or f.dn_fuse == null or slots != 8 or l.dims % 256 != 0 or l.dims > 4608 or l.width / 128 > 16) return false;
    const kg = promptWidth(l.uniform_k2_gu) orelse return false;
    const kd = promptWidth(l.uniform_k2_d) orelse return false;
    return (kg == 0 or kg == 1) and (kd == 0 or kd == 1 or kd == 2);
}

/// Whether `runMxfp8NoCombine` + `combineSliceBf16` (for Side.hi async RoCE MoE overlap) handles this layer/call.
pub fn canMxfp8AsyncCombine(e: *const Kernels, l: ex.Layer, rows: usize, slots: usize, allow_mxfp8: bool) bool {
    const f = e.fast orelse return false;
    if (!allow_mxfp8 or e.mxfp8 == null or !promptable(l, rows)) return false;
    if (rows >= prompt128_from and f.wide != null) return false;
    if (f.rot_rows == null or !l.shared_gu_in or slots != 8 or l.dims % 256 != 0 or l.dims > 4608 or l.width / 128 > 16) return false;
    const kg = promptWidth(l.uniform_k2_gu) orelse return false;
    const kd = promptWidth(l.uniform_k2_d) orelse return false;
    return (kg == 0 or kg == 1) and (kd == 0 or kd == 1 or kd == 2);
}

/// Standalone fused BF16 -> Hadamard-rotated E4M3 Xq (perm16) + UE8M0 Xsc quantization for `rows` rows (SP prefill).
pub fn rotQuantRows(e: *const Kernels, s: cuda.Stream, l: ex.Layer, x: u64, x_stride: usize, xq: u64, xsc: u64, rows: usize) !void {
    const mx = e.mxfp8 orelse return error.BadExperts;
    if (rows == 0 or !l.shared_gu_in or l.dims > 4608 or l.dims % 128 != 0) return error.BadExperts;
    try go(mx.rot_quant, s, .{ rows, 1, 1 }, 256, .{ x, int(x_stride), l.suh_g, xq, xsc, int(rows), int(l.dims) });
}

/// Unified persistent M-loop MXFP8 prompt MoE without slot combine: writes BF16 slot rows into `sc.y` (= `sc.body`),
/// allowing the caller to slice-combine into BF16 `b.moe` overlapped with Side.hi RoCE `allReduceBf16WaitReduce`.
pub fn runMxfp8NoCombine(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, pick: u64, rows: usize, sc: Scratch) !void {
    return runMxfp8NoCombineImpl(e, s, l, caps, bits, x, x_stride, pick, rows, sc, false);
}

/// Like `runMxfp8NoCombine`, skipping `rot_quant` because pre-quantized global `(xq, xsc)` are already in `sc.body`
/// (populated by TP=2 SP Half-BW `AG(Xq + Xsc + pick + wts)`).
pub fn runMxfp8NoCombinePreQuant(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, pick: u64, rows: usize, sc: Scratch) !void {
    return runMxfp8NoCombineImpl(e, s, l, caps, bits, 0, 0, pick, rows, sc, true);
}

fn runMxfp8NoCombineImpl(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, pick: u64, rows: usize, sc: Scratch, pre_quant: bool) !void {
    if (rows < 1 or rows > sc.rows or sc.slots != 8) return error.BadExperts;
    if (!canMxfp8AsyncCombine(e, l, rows, sc.slots, true)) return error.BadExperts;
    if (l.experts < 1 or l.experts > 512 or bits.lo < 2 or bits.hi > 16 or bits.lo > bits.hi) return error.BadExperts;
    const mx = e.mxfp8.?;
    const c_sc = try carve(l, sc, rows, false);
    const p_gu = planAt(l, sc);
    const p_dn = planDnAt(l, sc);
    const pairs = rows * sc.slots;
    const count = l.experts + 1;
    const tiles = persistTiles(l.width, e.split_pt);
    const tile_gu = tiles[0];
    const tile_dn = tiles[1];
    const items_gu = grouped.maxItems(pairs, count, tile_gu);
    const items_dn = grouped.maxItems(pairs, count, tile_dn);
    const cap_items = grouped.maxItems(pairs, count, 16);
    if (items_gu > cap_items or items_dn > cap_items) return error.BadExperts;
    try e.router.route(s, pick, pairs, count, tile_gu, p_gu);
    if (tile_dn != tile_gu) try e.router.route(s, pick, pairs, count, tile_dn, p_dn);
    const dn_plan = if (tile_dn != tile_gu) p_dn else p_gu;
    const kg = promptWidth(l.uniform_k2_gu).?;
    const kd = promptWidth(l.uniform_k2_d).?;
    // xq/xsc alias sc.xg (dead before dn_nofuse writes BF16 sc.y into sc.xg); sc.xu is never touched.
    const xq = c_sc.xg;
    const xsc = xq + align256(rows * l.dims);
    if (!pre_quant) {
        try go(mx.rot_quant, s, .{ rows, 1, 1 }, 256, .{ x, int(x_stride), l.suh_g, xq, xsc, int(rows), int(l.dims) });
    }
    const xd_q = c_sc.xd;
    const xd_sc = c_sc.xd + align256(pairs * l.width);
    const mx_gu = if (kg == 0) mx.gu_q_k4 else mx.gu_q_k6;
    try go(mx_gu, s, .{ l.width / 128, items_gu, 1 }, 256, .{ xq, xsc, l.gate, l.up, p_gu.items, p_gu.counts, p_gu.members, l.svh_g, l.svh_u, l.suh_d, xd_q, xd_sc, int(l.dims), int(l.width), int(sc.slots), int(l.experts), caps.gate, caps.up });
    const cbs = l.dims / 256;
    const df: DownFuse = .{ .cnt = 0, .wts = 0, .out = 0, .band = -@as(i32, @intCast(cbs)), .items = @intCast(items_dn) };
    const mx_dn = switch (kd) {
        0 => mx.dn_nofuse_k4,
        1 => mx.dn_nofuse_k6,
        else => mx.dn_nofuse_k8,
    };
    try go(mx_dn, s, .{ cbs * items_dn, 1, 1 }, 256, .{ xd_q, xd_sc, l.down, dn_plan.items, dn_plan.counts, dn_plan.members, l.svh_d, c_sc.y, int(l.width), int(l.dims), int(l.experts), df });
}

/// Slice-wise BF16 slot combine (0-ULP identical to down_fuse_arrive) from `sc.body` (= `sc.y`) into `out` [n_rows, dims].
pub fn combineSliceBf16(e: *const Kernels, s: cuda.Stream, sc: Scratch, wts: u64, out: u64, dims: usize, r0: usize, n_rows: usize) !void {
    const mx = e.mxfp8 orelse return error.BadExperts;
    try go(mx.combine_slice_bf16, s, .{ n_rows, 1, 1 }, 256, .{ sc.body, wts, out, int(dims), int(r0), int(n_rows) });
}

/// Disjoint 2-band `9cb + 9cb` layout inside `sc.body .. c_sc.xd` (0 B extra VRAM).
pub const BandLayout = struct {
    y_band0: u64,
    y_band1: u64,
    y_sc0: u64,
    y_sc1: u64,
    xd: u64,
    band_cols: usize,
};

/// Compute disjoint 2-band buffers inside `sc.body .. c_sc.xd` for `2 * band_cbs * 256 == l.dims`.
pub fn bandLayout(l: ex.Layer, sc: Scratch, rows: usize, band_cbs: usize, fp8_y: bool) !BandLayout {
    if (rows < 1 or rows > sc.rows or sc.slots != 8 or band_cbs == 0 or band_cbs * 2 * 256 != l.dims) return error.BadExperts;
    const c_sc = try carve(l, sc, rows, false);
    const pairs = rows * sc.slots;
    const band_cols = band_cbs * 256;
    const half_bytes = align256(pairs * band_cols * 2);
    const y_band0 = c_sc.xg;
    const y_band1 = y_band0 + half_bytes;
    if (y_band1 + half_bytes > c_sc.xd) return error.BadExperts;
    var y_sc0: u64 = 0;
    var y_sc1: u64 = 0;
    if (fp8_y) {
        const q_bytes = align256(pairs * band_cols);
        const sc_bytes = align256(pairs * (band_cols / 128) * 2);
        if (q_bytes + sc_bytes > half_bytes) return error.BadExperts;
        y_sc0 = y_band0 + q_bytes;
        y_sc1 = y_band1 + q_bytes;
    }
    return .{
        .y_band0 = y_band0,
        .y_band1 = y_band1,
        .y_sc0 = y_sc0,
        .y_sc1 = y_sc1,
        .xd = c_sc.xd,
        .band_cols = band_cols,
    };
}

/// Active 2-band MXFP8 down plan returned by `runMxfp8Gu` and consumed by `runMxfp8DownBand` / `combineBand`.
pub const BandPlan = struct {
    xd_q: u64,
    xd_sc: u64,
    dn_plan: grouped.Plan,
    items_dn: usize,
    y_band0: u64,
    y_band1: u64,
    y_sc0: u64,
    y_sc1: u64,
    band_cbs: usize,
    band_cols: usize,
    fp8_y: bool,
};

/// Run routing + optional `rot_quant` + MXFP8 `gu_q` and return a `BandPlan` for 2-band `9cb + 9cb` pipelined `dn`.
/// Preserves Wave 2's split `gu=128 / dn=160` routing plans and allocates 0 B extra VRAM.
pub fn runMxfp8Gu(
    e: *const Kernels,
    s: cuda.Stream,
    l: ex.Layer,
    caps: Caps,
    bits: Bits,
    x: u64,
    x_stride: usize,
    pick: u64,
    rows: usize,
    sc: Scratch,
    pre_quant: bool,
    band_cbs: usize,
    fp8_y: bool,
) !BandPlan {
    if (rows < 1 or rows > sc.rows or sc.slots != 8) return error.BadExperts;
    if (!canMxfp8AsyncCombine(e, l, rows, sc.slots, true)) return error.BadExperts;
    if (l.experts < 1 or l.experts > 512 or bits.lo < 2 or bits.hi > 16 or bits.lo > bits.hi) return error.BadExperts;
    const mx = e.mxfp8.?;
    const bl = try bandLayout(l, sc, rows, band_cbs, fp8_y);
    const p_gu = planAt(l, sc);
    const p_dn = planDnAt(l, sc);
    const pairs = rows * sc.slots;
    const count = l.experts + 1;
    const tiles = persistTiles(l.width, e.split_pt);
    const tile_gu = tiles[0];
    const tile_dn = tiles[1];
    const items_gu = grouped.maxItems(pairs, count, tile_gu);
    const items_dn = grouped.maxItems(pairs, count, tile_dn);
    const cap_items = grouped.maxItems(pairs, count, 16);
    if (items_gu > cap_items or items_dn > cap_items) return error.BadExperts;
    try e.router.route(s, pick, pairs, count, tile_gu, p_gu);
    if (tile_dn != tile_gu) try e.router.route(s, pick, pairs, count, tile_dn, p_dn);
    const dn_plan = if (tile_dn != tile_gu) p_dn else p_gu;
    const kg = promptWidth(l.uniform_k2_gu).?;
    const xq = bl.y_band0;
    const xsc = xq + align256(rows * l.dims);
    if (!pre_quant) {
        try go(mx.rot_quant, s, .{ rows, 1, 1 }, 256, .{ x, int(x_stride), l.suh_g, xq, xsc, int(rows), int(l.dims) });
    }
    const xd_q = bl.xd;
    const xd_sc = bl.xd + align256(pairs * l.width);
    const mx_gu = if (kg == 0) mx.gu_q_k4 else mx.gu_q_k6;
    try go(mx_gu, s, .{ l.width / 128, items_gu, 1 }, 256, .{ xq, xsc, l.gate, l.up, p_gu.items, p_gu.counts, p_gu.members, l.svh_g, l.svh_u, l.suh_d, xd_q, xd_sc, int(l.dims), int(l.width), int(sc.slots), int(l.experts), caps.gate, caps.up });
    return .{
        .xd_q = xd_q,
        .xd_sc = xd_sc,
        .dn_plan = dn_plan,
        .items_dn = items_dn,
        .y_band0 = bl.y_band0,
        .y_band1 = bl.y_band1,
        .y_sc0 = bl.y_sc0,
        .y_sc1 = bl.y_sc1,
        .band_cbs = band_cbs,
        .band_cols = bl.band_cols,
        .fp8_y = fp8_y,
    };
}

/// Launch band `band_idx` (0 or 1) of 2-band compact EXL3 `dn` into disjoint `bp.y_band{0,1}`.
pub fn runMxfp8DownBand(e: *const Kernels, s: cuda.Stream, l: ex.Layer, bp: BandPlan, band_idx: usize) !void {
    if (band_idx > 1) return error.BadExperts;
    const mx = e.mxfp8 orelse return error.BadExperts;
    const kd = promptWidth(l.uniform_k2_d) orelse return error.BadExperts;
    const cb_start = band_idx * bp.band_cbs;
    const y_ptr = if (band_idx == 0) bp.y_band0 else bp.y_band1;
    const grid = [3]usize{ bp.band_cbs * bp.items_dn, 1, 1 };
    if (bp.fp8_y) {
        const y_sc = if (band_idx == 0) bp.y_sc0 else bp.y_sc1;
        const f = switch (kd) {
            0 => mx.dn_band_fp8_k4,
            1 => mx.dn_band_fp8_k6,
            else => mx.dn_band_fp8_k8,
        };
        try go(f, s, grid, 256, .{ bp.xd_q, bp.xd_sc, l.down, bp.dn_plan.items, bp.dn_plan.counts, bp.dn_plan.members, l.svh_d, y_ptr, y_sc, int(l.width), int(l.dims), int(l.experts), int(cb_start), int(bp.band_cbs) });
    } else {
        const f = switch (kd) {
            0 => mx.dn_band_k4,
            1 => mx.dn_band_k6,
            else => mx.dn_band_k8,
        };
        try go(f, s, grid, 256, .{ bp.xd_q, bp.xd_sc, l.down, bp.dn_plan.items, bp.dn_plan.counts, bp.dn_plan.members, l.svh_d, y_ptr, int(l.width), int(l.dims), int(l.experts), int(cb_start), int(bp.band_cbs) });
    }
}

/// Compact band-wise slot combine (`band_idx` 0 or 1) for rows `[r0 .. r0 + n_rows)` into `out[row * out_stride + col_off .. +bp.band_cols)`.
pub fn combineBand(
    e: *const Kernels,
    s: cuda.Stream,
    bp: BandPlan,
    band_idx: usize,
    wts: u64,
    out: u64,
    out_stride: usize,
    col_off: usize,
    r0: usize,
    n_rows: usize,
) !void {
    if (band_idx > 1 or n_rows == 0) return error.BadExperts;
    const mx = e.mxfp8 orelse return error.BadExperts;
    const y_ptr = if (band_idx == 0) bp.y_band0 else bp.y_band1;
    const threads: u32 = if (bp.band_cols == 2304) 288 else 256;
    if (bp.fp8_y) {
        const y_sc = if (band_idx == 0) bp.y_sc0 else bp.y_sc1;
        try go(mx.combine_band_fp8, s, .{ n_rows, 1, 1 }, threads, .{ y_ptr, y_sc, wts, out, int(bp.band_cols), int(out_stride), int(col_off), int(bp.band_cols), int(r0), int(n_rows) });
    } else {
        try go(mx.combine_band_bf16, s, .{ n_rows, 1, 1 }, threads, .{ y_ptr, wts, out, int(bp.band_cols), int(out_stride), int(col_off), int(bp.band_cols), int(r0), int(n_rows) });
    }
}

/// Whether `runMaybeBf16With` with `want_bf16=true` writes BF16 directly to `out` (never needing FP32 `bp.gathered`).
pub fn willWriteBf16(e: *const Kernels, l: ex.Layer, rows: usize, slots: usize, want_bf16: bool, allow_mxfp8: bool) bool {
    if (!want_bf16) return false;
    if (promptable(l, rows)) return usesCompactMxfp8(e, l, rows, slots, true, allow_mxfp8);
    return e.hasCombineBf16();
}

/// Where the primary (gate/up) plan sits in the scratch.
fn planAt(l: ex.Layer, sc: Scratch) grouped.Plan {
    return planAtBase(l, sc.plan, sc.rows, sc.slots);
}

/// Where the second (down) plan sits in the scratch (strictly non-overlapping with `planAt`).
fn planDnAt(l: ex.Layer, sc: Scratch) grouped.Plan {
    return planAtBase(l, sc.plan + planBytes(l, sc.rows, sc.slots), sc.rows, sc.slots);
}

fn planAtBase(l: ex.Layer, base: u64, rows: usize, slots: usize) grouped.Plan {
    var at = base;
    var ptr: [5]u64 = undefined;
    for (&ptr, planSizes(l, rows, slots)) |*q, b| {
        q.* = at;
        at += align256(b);
    }
    return .{ .members = ptr[0], .items = ptr[1], .counts = ptr[2], .rank = ptr[3], .hist = ptr[4] };
}

/// Core's buffers for a call of `rows` rows: xg, xu (omitted when !sc.has_xu and !with_z), xd and y (over xg or xg|xu),
/// z only on the grouped kernels. ids, count and members stay 0: the item plan (planAt) stands in for them.
fn carve(l: ex.Layer, sc: Scratch, rows: usize, with_z: bool) !ex.Scratch {
    const p = rows * sc.slots;
    const xg = sc.body;
    if (!with_z and !sc.has_xu) {
        const xd = xg + align256(p * l.dims * 2);
        return .{ .xg = xg, .xu = 0, .xd = xd, .z = 0, .y = xg, .ids = 0, .count = 0, .members = 0, .rows = sc.rows, .slots = sc.slots };
    }
    const xu = xg + align256(p * l.dims * 2);
    const xd = xu + align256(p * l.dims * 2);
    const z = if (with_z) xd + align256(p * l.width * 2) else 0;
    if (with_z) _ = try zPair(l);
    return .{ .xg = xg, .xu = xu, .xd = xd, .z = z, .y = xg, .ids = 0, .count = 0, .members = 0, .rows = sc.rows, .slots = sc.slots };
}

/// A tiled prompt call's last step, left to the caller (runSplit): out[r] = the routing-weighted sum of row r's slot
/// rows of y, in slot order (tf_exl3_slots_combine). Any row range gives those rows' bits.
pub const Combine = struct {
    f: cuda.Function,
    y: u64, // fp32 [rows * slots][dims]
    wts: u64, // fp32 [rows][slots]
    dims: usize,
    slots: usize,

    /// Rows r0 .. r0 + n into out (fp32 [rows][dims], row r0 at out + r0 * dims * 4).
    pub fn rows(c: Combine, s: cuda.Stream, out: u64, r0: usize, n: usize) !void {
        try go(c.f, s, .{ n, c.dims / 128, 1 }, 32, .{ c.y + r0 * c.slots * c.dims * 4, c.wts + r0 * c.slots * 4, out + r0 * c.dims * 4, int(c.dims), int(c.slots) });
    }
};

/// run, except that a call on the tiled prompt kernels returns its slot combine unlaunched (TF_INKLING2_MOE_PIPE: the
/// caller combines row chunks while it exchanges the ones before); any other call runs whole and returns null.
pub fn runSplit(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch) !?Combine {
    if (rows < 1 or rows > sc.rows or sc.slots < 1 or sc.slots > 32) return error.BadExperts;
    if (e.fast) |f| if (promptable(l, rows) and x_dtype == .bf16 and wts != 0 and l.experts >= 1 and l.experts <= 512 and l.codebook == .mcg and l.gu_stride == 0 and bits.lo >= 2 and bits.hi <= 16 and bits.lo <= bits.hi) {
        var c = l;
        c.act_mode = 3;
        c.caps = .{ caps.gate, caps.up };
        const csc = try carve(l, sc, rows, false);
        _ = try runPromptWith(e, f, s, c, x, x_stride, pick, wts, rows, out, csc, planAt(l, sc), planDnAt(l, sc), false, false, true);
        return .{ .f = f.combine, .y = csc.y, .wts = wts, .dims = l.dims, .slots = sc.slots };
    };
    try run(e, s, l, caps, bits, x, x_stride, x_dtype, pick, wts, rows, out, sc);
    return null;
}

/// exl3_experts.Experts.runWith on core's item plan, with the softcaps as act_mode 3.
pub fn run(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch) !void {
    _ = try runMaybeBf16With(e, s, l, caps, bits, x, x_stride, x_dtype, pick, wts, rows, out, sc, false, true);
}

/// Like `run`, but when `want_bf16` is true and the MXFP8 down_fuse path is taken, writes BF16 directly to `out`
/// (halving store bandwidth and letting RoCE run `allReduceBf16` directly). Returns true iff `out` is BF16.
pub fn runMaybeBf16(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch, want_bf16: bool) !bool {
    return runMaybeBf16With(e, s, l, caps, bits, x, x_stride, x_dtype, pick, wts, rows, out, sc, want_bf16, true);
}

/// Like `runMaybeBf16`, with `allow_mxfp8` controlling whether lossy MXFP8 prompt kernels may run at `rows >= prompt_from`.
/// Wide decode/verify calls pass `allow_mxfp8 = false` to stay on exact FP16/BF16-activation tiled prompt kernels.
pub fn runMaybeBf16With(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch, want_bf16: bool, allow_mxfp8: bool) !bool {
    if (rows < 1 or rows > sc.rows or sc.slots < 1 or sc.slots > 32) return error.BadExperts;
    if (l.experts < 1 or l.experts > 512 or (l.codebook != .mul1 and l.codebook != .mcg) or l.gu_stride != 0) return error.BadExperts;
    if (bits.lo < 2 or bits.hi > 16 or bits.lo > bits.hi) return error.BadExpertBits; // core decodes 1 to 8 bits
    var c = l;
    c.act_mode = 3;
    c.caps = .{ caps.gate, caps.up };
    const p = planAt(l, sc);
    if (e.fast) |f| if (promptable(l, rows) and x_dtype == .bf16 and wts != 0) return runPrompt(e, f, s, c, x, x_stride, pick, wts, rows, out, try carve(l, sc, rows, false), p, planDnAt(l, sc), want_bf16, allow_mxfp8);
    if (rows > sc.grouped_rows) return error.BadExperts; // z holds no more rows' partials
    var it: ex.Items = .{ .router = &e.router, .plan = p, .tile = if (rows >= wide_from and l.codebook == .mul1) 32 else 16 };
    var out_bf16 = false;
    if (e.fast) |f| {
        if (want_bf16 and wts != 0 and f.combine_nd_bf16 != null) {
            it.combine = f.combine_nd_bf16;
            out_bf16 = true;
        } else {
            it.combine = f.combine_nd;
        }
    }
    // below the prompt kernels' rows only: at 1,024 rows and up full 16-member items read twice the activations a
    // weight tile on 64 columns, and core's 128-column kernel is ahead
    if (e.fast) |f| if (l.codebook == .mcg and rows < prompt_from) {
        // TF_INKLING2_EXL3_TAIL_CORE: prompt tails (> 16 rows) may keep core's 128-column kernel per projection;
        // tf_exl3_grouped_dec_1 makes tf_exl3_grouped_1's sums, so z is the same either way
        const core = if (rows > 16) f.tail_core else 0;
        if (core & 1 == 0) {
            const use_si = f.rot_rows != null and l.shared_gu_in;
            if (use_si) it.rot_rows = f.rot_rows;
            if (use_si and f.dec_w8_si != null and l.dims % 128 == 0 and promptWidth(l.uniform_k2_gu) != null) {
                // Gate 4-CTA/SM (192 CTAs/wave) vs stock 3-CTA/SM (144 CTAs/wave) by GB10 48-SM wave count:
                // TP=4 width=640 (160/320 CTAs @ r=1/2) and TP=2 width=1152 r=2 (576 CTAs) save a wave with 4-CTA,
                // while TP=2 width=1152 r=1 (288 CTAs = 2.00 full waves @ 3-CTA vs 1.50 tail wave @ 4-CTA) keeps 3-CTA (-0.33 ms).
                const ctas_est = rows * 8 * (l.width / 64) * 2;
                const use_4cta = rows <= 2 and l.width > 512 and ((ctas_est + 191) / 192) < ((ctas_est + 143) / 144);
                const gu_f = if (use_4cta and f.dec_w8_si_4cta != null) f.dec_w8_si_4cta.? else f.dec_w8_si.?;
                it.gu = .{ .f = gu_f, .cols = 64, .threads = 256, .pdl = e.pdl, .swap = false };
                it.g_sk_override = 1;
            } else {
                it.gu = .{ .f = if (use_si) f.dec_si else f.dec, .cols = 64, .pdl = e.pdl, .swap = f.dec_swap };
                if (l.dims % 64 == 0) {
                    it.g_sk_override = if (rows >= 2) 1 else if (l.dims % 128 == 0) 2 else 1;
                }
            }
        }
        if (core & 2 == 0) {
            if (f.dec_dn_t != null and promptWidth(l.uniform_k2_d) != null) {
                it.dn = .{ .f = f.dec_dn_t.?, .cols = 64, .pdl = e.pdl, .swap = true };
            } else if (rows > 1) {
                it.dn = .{ .f = f.dec, .cols = 64, .pdl = e.pdl, .swap = f.dec_swap };
            }
        }
    };
    try e.main.runWith(s, c, x, x_stride, x_dtype, pick, wts, rows, out, try carve(l, sc, rows, true), 0, it);
    return out_bf16;
}

fn go(f: cuda.Function, s: cuda.Stream, grid: [3]usize, threads: u32, values: anytype) !void {
    return goShared(f, s, grid, threads, 0, values);
}

fn goShared(f: cuda.Function, s: cuda.Stream, grid: [3]usize, threads: u32, shared: u32, values: anytype) !void {
    var a: cuda.Args = .{};
    inline for (values) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = shared }, s, &a);
}

fn int(n: usize) i32 {
    return @intCast(n);
}

/// A prompt call on the tiled kernels: 64-member items, gate/up with the softcaps and the rotation into down's inputs,
/// down into the slot rows (scratch y, over xg|xu: gate/up has read both), then the routing-weighted sum of each
/// row's slots (down_combine's order).
fn runPrompt(e: *const Kernels, f: Fast, s: cuda.Stream, l: ex.Layer, x: u64, x_stride: usize, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch, p: grouped.Plan, p_dn: grouped.Plan, want_bf16: bool, allow_mxfp8: bool) !bool {
    return runPromptWith(e, f, s, l, x, x_stride, pick, wts, rows, out, sc, p, p_dn, true, want_bf16, allow_mxfp8);
}

/// runPrompt; `combine` false leaves the slot combine to the caller (runSplit).
fn runPromptWith(e: *const Kernels, f: Fast, s: cuda.Stream, l: ex.Layer, x: u64, x_stride: usize, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch, p: grouped.Plan, p_dn: grouped.Plan, combine: bool, want_bf16: bool, allow_mxfp8: bool) !bool {
    const slots = sc.slots;
    const pairs = rows * slots;
    const count = l.experts + 1; // standard mode's skip id, as core's runWith routes
    const wide: ?Wide = if (rows >= prompt128_from) f.wide else null;
    // TF_INKLING2_EXL3_SHARED_IN: when every gate and up of the layer has one suh (the loader's byte check), rotate each
    // row once into xg and let gate/up read row member / slots of it for both matrices: rot_in's arithmetic, the same
    // bytes a slot reads, and 1/16 of the rotated traffic (64-member kernels only; down's y still aliases xg|xu)
    const shared = f.rot_rows != null and l.shared_gu_in and wide == null;
    const kg = promptWidth(l.uniform_k2_gu).?;
    const kd = promptWidth(l.uniform_k2_d).?;
    const gu_f = if (wide) |w| w.gu[kg] else if (f.nb) |nb| nb.gu[kg] else f.gu[kg];
    const dn_f = if (wide) |w| w.dn[kd] else if (f.nb) |nb| nb.dn[kd] else f.dn[kd];
    const threads: u32 = if (wide != null) 512 else 256;
    const can_dn_fuse = f.dn_fuse != null and combine and wide == null and slots == 8 and l.dims % 256 == 0;
    const use_mx_gu = allow_mxfp8 and e.mxfp8 != null and shared and wide == null and (kg == 0 or kg == 1);
    const use_mx_dn = use_mx_gu and can_dn_fuse and (kd == 0 or kd == 1 or kd == 2) and l.width / 128 <= 16;
    const fused_rot_q = use_mx_gu and l.dims <= 4608;
    // Persistent M-loop tiles (gu=128, dn=160 when split_pt=1; shared 240/160 when split_pt=0) for MXFP8; 64/128 otherwise.
    const mx_tiles = persistTiles(l.width, e.split_pt);
    const tile: usize = if (use_mx_dn) mx_tiles[0] else if (wide != null) prompt128_tile else prompt_tile;
    const tile_dn: usize = if (use_mx_dn) mx_tiles[1] else tile;
    const items = grouped.maxItems(pairs, count, tile);
    const items_dn = grouped.maxItems(pairs, count, tile_dn);
    const cap_items = grouped.maxItems(pairs, count, 16);
    if (items > cap_items or items_dn > cap_items) return error.BadExperts; // each plan holds 16-member items' worth
    try e.router.route(s, pick, pairs, count, tile, p);
    if (use_mx_dn and tile_dn != tile) try e.router.route(s, pick, pairs, count, tile_dn, p_dn);
    const dn_plan = if (use_mx_dn and tile_dn != tile) p_dn else p;
    // Compact scratch (sc.xu == 0) is strictly valid only on the fused_rot_q + use_mx_dn path (xq/xsc alias sc.xg,
    // dead before mx_dn writes BF16 sc.y into sc.xg; sc.xu is never read or written). Fail closed otherwise.
    if (sc.xu == 0 and !(fused_rot_q and use_mx_dn)) return error.BadExperts;
    if (!fused_rot_q) {
        if (shared) {
            try go(f.rot_rows.?, s, .{ rows, l.dims / 128, 1 }, 32, .{ x, int(x_stride), @as(i32, @backingInt(ex.DType.bf16)), l.suh_g, sc.xg, int(l.dims) });
        } else {
            try go(e.main.rot_in, s, .{ pairs, l.dims / 128, 2 }, 32, .{ x, int(x_stride), @as(i32, @backingInt(ex.DType.bf16)), pick, l.suh_g, l.suh_u, sc.xg, sc.xu, int(l.dims), int(slots), int(l.experts) });
        }
    }
    if (use_mx_gu) {
        const mx = e.mxfp8.?;
        // Alias xq/xsc into sc.xg when fused_rot_q is active (sc.xg is unused until mx_dn writes sc.y in stream order).
        const xq = if (fused_rot_q) sc.xg else sc.xu;
        const xsc = xq + align256(rows * l.dims);
        if (fused_rot_q) {
            try go(mx.rot_quant, s, .{ rows, 1, 1 }, 256, .{ x, int(x_stride), l.suh_g, xq, xsc, int(rows), int(l.dims) });
        } else {
            try go(mx.quant, s, .{ rows, 1, 1 }, 256, .{ sc.xg, xq, xsc, int(rows), int(l.dims) });
        }
        if (use_mx_dn) {
            const xd_q = sc.xd;
            const xd_sc = sc.xd + align256(pairs * l.width);
            const mx_gu = if (kg == 0) mx.gu_q_k4 else mx.gu_q_k6;
            try go(mx_gu, s, .{ l.width / 128, items, 1 }, 256, .{ xq, xsc, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, xd_q, xd_sc, int(l.dims), int(l.width), int(slots), int(l.experts), l.caps[0], l.caps[1] });
            const cbs = l.dims / 256;
            const cnt = sc.xd + align256(pairs * l.width * 2);
            try s.d.check(s.d.api.cuMemsetD32Async(cnt, 0, rows * cbs, s.handle), "cuMemsetD32Async");
            const band_i: i32 = if (want_bf16) -@as(i32, @intCast(cbs)) else @intCast(cbs);
            const df: DownFuse = .{ .cnt = cnt, .wts = wts, .out = out, .band = band_i, .items = @intCast(items_dn) };
            const mx_dn = switch (kd) {
                0 => mx.dn_fuse_k4,
                1 => mx.dn_fuse_k6,
                else => mx.dn_fuse_k8,
            };
            try go(mx_dn, s, .{ cbs * items_dn, 1, 1 }, 256, .{ xd_q, xd_sc, l.down, dn_plan.items, dn_plan.counts, dn_plan.members, l.svh_d, sc.y, int(l.width), int(l.dims), int(l.experts), df });
            return want_bf16;
        }
        const mx_gu = if (kg == 0) mx.gu_k4 else mx.gu_k6;
        try go(mx_gu, s, .{ l.width / 128, items, 1 }, 256, .{ xq, xsc, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, int(l.dims), int(l.width), int(slots), int(l.experts), l.caps[0], l.caps[1] });
    } else {
        try goShared(gu_f, s, .{ l.width / 128, items, 1 }, threads, if (wide) |w| w.smem[kg] else 0, .{ sc.xg, if (shared) sc.xg else sc.xu, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, int(l.dims), int(l.width), @as(i32, if (shared) @intCast(slots) else 1), l.limit, l.act_mode, int(l.experts), l.caps[0], l.caps[1] });
    }
    if (f.dn_fuse) |fz| if (combine and wide == null and slots == 8 and l.dims % 256 == 0) {
        // TF_INKLING2_DOWN_FUSE: zeroed counters past xd, then the down with the combine in its epilogue
        const cbs = l.dims / 256;
        const cnt = sc.xd + align256(pairs * l.width * 2);
        try s.d.check(s.d.api.cuMemsetD32Async(cnt, 0, rows * cbs, s.handle), "cuMemsetD32Async");
        const df: DownFuse = .{ .cnt = cnt, .wts = wts, .out = out, .band = @intCast(cbs), .items = @intCast(items) };
        try go(if (f.nb) |nb| nb.dn_fuse[kd] else fz[kd], s, .{ cbs * items, 1, 1 }, threads, .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, sc.y, int(l.width), int(l.dims), int(l.experts), df });
        return false;
    };
    try goShared(dn_f, s, .{ l.dims / 256, items, 1 }, threads, if (wide) |w| w.smem[kd] else 0, .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, sc.y, int(l.width), int(l.dims), int(l.experts) });
    if (combine) try go(f.combine, s, .{ rows, l.dims / 128, 1 }, 32, .{ sc.y, wts, out, int(l.dims), int(slots) });
    return false;
}

test "experts: Inkling's expert shapes have built tiles (gate/up 4608 -> 2304 whole and a rank's 1152, down back)" {
    try std.testing.expectEqual(@as(u32, 4), try ex.plan(4608, 2304, true));
    try std.testing.expectEqual(@as(u32, 4), try ex.plan(4608, 1152, true));
    _ = try ex.plan(2304, 4608, false);
    _ = try ex.plan(1152, 4608, false);
    // TP=4 in 128-column blocks: 18 blocks as 5, 5, 4, 4 (640, 640, 512, 512 columns)
    for ([_]usize{ 640, 512 }) |w| {
        try std.testing.expectEqual(@as(u32, 4), try ex.plan(4608, w, true));
        _ = try ex.plan(w, 4608, false);
    }
    // the wide kernel's 64 columns and the rows kernel's 128 divide a rank's 1152 and the 4608 width
    try std.testing.expect(1152 % 128 == 0 and 4608 % 128 == 0);
}

test "experts: the item plan comes first and holds a 2,048-row call's items" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152;
    l.codebook = .mul1;
    const bytes = try scratchBytes(l, 2048, 8, 2048);
    const sc = try scratch(0, l, 2048, 8, 2048);
    const pl = planAt(l, sc);
    try std.testing.expectEqual(@as(u64, 0), pl.members);
    try std.testing.expect(pl.items - pl.members >= 16384 * 4);
    try std.testing.expect(pl.counts - pl.items >= (16384 / 16 + 385) * 12);
    try std.testing.expect(pl.hist + 16 * 385 * 4 <= sc.body);
    try std.testing.expect(sc.body <= bytes);
}

test "experts: a call's carve: y over xg|xu, xd and z past them, inside the scratch at every row count" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152; // TP=2's rank
    l.codebook = .mcg;
    l.uniform_k2_gu = 4;
    l.uniform_k2_d = 6;
    const layers = [_]ex.Layer{ l, l };
    try std.testing.expectEqual(@as(usize, prompt_from - 1), groupedRows(&layers, true, 2048));
    try std.testing.expectEqual(@as(usize, 2048), groupedRows(&layers, false, 2048));
    try std.testing.expectEqual(@as(usize, prompt_from - 1), groupedRows(&layers, true, 128));
    var odd = l;
    odd.uniform_k2_d = 0; // one layer off the tiled kernels: every row may take the grouped ones
    try std.testing.expectEqual(@as(usize, 2048), groupedRows(&[_]ex.Layer{ l, odd }, true, 2048));
    for ([_][2]usize{ .{ 2048, prompt_from - 1 }, .{ 2048, 2048 }, .{ 128, 128 } }) |rg| {
        const bytes = try scratchBytes(l, rg[0], 8, rg[1]);
        const sc = try scratch(0, l, rg[0], 8, rg[1]);
        var rows: usize = 1;
        while (rows <= rg[0]) : (rows += 1) {
            for ([_]bool{ false, true }) |z| {
                // the tiled kernels' calls (no z), and the grouped kernels' up to grouped_rows (run refuses more)
                if (if (z) rows > rg[1] else !promptable(l, rows)) continue;
                const c = try carve(l, sc, rows, z);
                const p = rows * 8;
                try std.testing.expectEqual(c.xg, c.y);
                try std.testing.expect(c.y + p * l.dims * 4 <= c.xd); // y within xg|xu, apart from xd
                try std.testing.expect(c.xu >= c.xg + p * l.dims * 2 and c.xd >= c.xu + p * l.dims * 2);
                if (z) try std.testing.expect(c.z >= c.xd + p * l.width * 2);
                const end = if (z) c.z + (try zPair(l)) * p * 4 else c.xd + p * l.width * 2;
                try std.testing.expect(c.xg >= planAt(l, sc).hist and end <= bytes);
            }
        }
    }
    // TP=2 rank: the 2,048-row scratch with grouped kernels capped at prompt_from - 1 against core's scratch
    const before = try ex.scratchBytes(l, 2048, 8) + planBytes(l, 2048, 8);
    try std.testing.expectEqual(@as(usize, 1_249_029_120), before);
    try std.testing.expect(try scratchBytes(l, 2048, 8, prompt_from - 1) < before / 3);
}

test "experts: the tiled prompt kernels take uniform 2-, 3- and 4-bit mcg layers from 768 rows" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152;
    l.codebook = .mcg;
    l.uniform_k2_gu = 4; // Inkling-2-Small-Derisked-EXL3-2.55bpw: gate/up 2 bits, down 3 or 4 (layers 1-47), 3/3/3
    for ([_]u32{ 6, 8 }) |d| {
        l.uniform_k2_d = d;
        try std.testing.expect(promptable(l, prompt_from));
        try std.testing.expect(promptable(l, 2048));
        try std.testing.expect(!promptable(l, prompt_from - 1));
    }
    l.uniform_k2_d = 0; // a down whose experts' widths differ keeps the grouped kernels
    try std.testing.expect(!promptable(l, 2048));
    l.uniform_k2_d = 10; // 5 bits: no prompt kernel built
    try std.testing.expect(!promptable(l, 2048));
    l.uniform_k2_d = 6;
    l.codebook = .mul1;
    try std.testing.expect(!promptable(l, 2048));
    l.codebook = .mcg;
    l.width = 640; // TP=4's 640-column ranks: n % 128 holds, the gate/up blocks of 128 columns
    try std.testing.expect(promptable(l, 2048));
    // the plan's 16-member item buffer holds both the 64-member and 240-member persistent M-loop plan's items
    try std.testing.expect(grouped.maxItems(2048 * 8, 385, prompt_tile) <= grouped.maxItems(2048 * 8, 385, 16));
    try std.testing.expect(grouped.maxItems(8192 * 8, 385, prompt_persist_tile) <= grouped.maxItems(8192 * 8, 385, 16));
}

test "experts: run refuses expert widths outside core's 1 to 8 bits on the host" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152;
    l.codebook = .mul1;
    const sc = try scratch(0, l, 4, 8, 4);
    const caps: Caps = .{ .gate = 0, .up = 0 };
    for ([_]Bits{ .{ .lo = 1, .hi = 8 }, .{ .lo = 2, .hi = 17 }, .{ .lo = 6, .hi = 4 } }) |b| {
        try std.testing.expectError(error.BadExpertBits, run(undefined, undefined, l, caps, b, 0, 0, .f16, 0, 0, 4, 0, sc));
    }
}

test "experts: run refuses a call or layer its kernels do not take, before any launch" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152;
    l.codebook = .mul1;
    const sc = try scratch(0, l, 4, 8, 4);
    const caps: Caps = .{ .gate = 0, .up = 0 };
    const four: Bits = .{ .lo = 8, .hi = 8 };
    try std.testing.expectError(error.BadExperts, run(undefined, undefined, l, caps, four, 0, 0, .f16, 0, 0, 5, 0, sc));
    l.codebook = .inst3;
    try std.testing.expectError(error.BadExperts, run(undefined, undefined, l, caps, four, 0, 0, .f16, 0, 0, 4, 0, sc));
}

test "experts: a 4,096-row pass carves inside its scratch, and 128-member items fit the plan" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152; // TP=2's rank
    l.codebook = .mcg;
    l.uniform_k2_gu = 4;
    l.uniform_k2_d = 6;
    const layers = [_]ex.Layer{ l, l };
    try std.testing.expectEqual(@as(usize, prompt_from - 1), groupedRows(&layers, true, 4096));
    const bytes = try scratchBytes(l, 4096, 8, prompt_from - 1);
    const sc = try scratch(0, l, 4096, 8, prompt_from - 1);
    for ([_]usize{ 1, 767, 768, 2048, 3071, 3072, 4095, 4096 }) |rows| {
        const z = rows < prompt_from;
        const c = try carve(l, sc, rows, z);
        const p = rows * 8;
        try std.testing.expectEqual(c.xg, c.y);
        try std.testing.expect(c.y + p * l.dims * 4 <= c.xd);
        const end = if (z) c.z + (try zPair(l)) * p * 4 else c.xd + p * l.width * 2;
        try std.testing.expect(c.xg >= planAt(l, sc).hist and end <= bytes);
    }
    // the plan's 16-member item buffer holds 64- and 128-member items at 4,096 rows
    try std.testing.expect(grouped.maxItems(4096 * 8, 385, prompt128_tile) <= grouped.maxItems(4096 * 8, 385, 16));
    try std.testing.expect(try scratchBytes(l, 2048, 8, prompt_from - 1) <= 360_000_000);
    try std.testing.expect(bytes <= 690_000_000);
}

test "experts: safe compact MXFP8 scratch omits xu (576 MiB saved @ 8K), aliases xq/xsc in sc.xg with zero overlap" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152;
    l.codebook = .mcg;
    l.shared_gu_in = true;
    l.uniform_k2_gu = 4;
    l.uniform_k2_d = 6;
    const full_8k = try scratchBytes(l, 8192, 8, prompt_from - 1);
    const compact_8k = try scratchBytesCompact(l, 8192, 8, prompt_from - 1);
    // Exact xu savings at 8192 rows: 8192 * 8 * 4608 * 2 = 603,979,776 B (576 MiB).
    try std.testing.expectEqual(@as(usize, 8192 * 8 * 4608 * 2), full_8k - compact_8k);
    const full_4k = try scratchBytes(l, 4096, 8, prompt_from - 1);
    const compact_4k = try scratchBytesCompact(l, 4096, 8, prompt_from - 1);
    try std.testing.expectEqual(@as(usize, 4096 * 8 * 4608 * 2), full_4k - compact_4k);
    const sc = try scratchCompact(0, l, 8192, 8, prompt_from - 1);
    try std.testing.expect(!sc.has_xu);
    for ([_]usize{ 1, 64, 127, 128, 2048, 4096, 8192 }) |rows| {
        const z = rows < prompt_from;
        const c = try carve(l, sc, rows, z);
        const p = rows * 8;
        try std.testing.expectEqual(c.xg, c.y);
        if (z) {
            // Grouped calls <= grouped_rows keep full xg | xu | xd | z inside compact body with zero reallocation.
            try std.testing.expect(c.xu >= c.xg + p * l.dims * 2);
            try std.testing.expect(c.xd >= c.xu + p * l.dims * 2);
            try std.testing.expect(c.z + (try zPair(l)) * p * 4 <= compact_8k);
        } else {
            // Tiled MXFP8 calls omit xu: xq|xsc fit inside sc.xg before mx_dn writes BF16 sc.y == sc.xg.
            try std.testing.expectEqual(@as(u64, 0), c.xu);
            const xq_end = c.xg + align256(rows * l.dims) + align256(rows);
            try std.testing.expect(xq_end <= c.xd);
            try std.testing.expect(c.y + p * l.dims * 2 <= c.xd);
            const xd_end = c.xd + align256(p * l.width * 2) + fuseBytes(l, p);
            try std.testing.expect(xd_end <= compact_8k);
        }
    }
}

test "experts: split persistTiles (gu=128, dn=160) uses two non-overlapping plan regions inside 8K compact scratch" {
    const def_k: Kernels = .{ .main = undefined, .mod = undefined, .router = undefined };
    try std.testing.expect(!def_k.split_pt);
    try std.testing.expectEqual([2]usize{ 128, 160 }, persistTiles(1152, true));
    try std.testing.expectEqual([2]usize{ 240, 240 }, persistTiles(1152, false));
    try std.testing.expectEqual([2]usize{ 160, 160 }, persistTiles(640, false));
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152;
    l.codebook = .mcg;
    l.shared_gu_in = true;
    l.uniform_k2_gu = 4;
    l.uniform_k2_d = 6;
    const sc = try scratchCompact(0, l, 8192, 8, prompt_from - 1);
    const p_gu = planAt(l, sc);
    const p_dn = planDnAt(l, sc);
    const pbytes = planBytes(l, 8192, 8);
    try std.testing.expectEqual(sc.plan + pbytes, p_dn.members);
    try std.testing.expectEqual(sc.plan + 2 * pbytes, sc.body);
    const sizes = planSizes(l, 8192, 8);
    try std.testing.expect(p_gu.hist + align256(sizes[4]) <= p_dn.members);
    try std.testing.expect(p_dn.hist + align256(sizes[4]) <= sc.body);
    const pairs = 8192 * 8;
    const cap = grouped.maxItems(pairs, 385, 16);
    try std.testing.expect(grouped.maxItems(pairs, 385, 128) <= cap);
    try std.testing.expect(grouped.maxItems(pairs, 385, 160) <= cap);
}

test "experts: 2-band 9cb+9cb disjoint layout fits strictly inside sc.body..c_sc.xd with 0 B extra VRAM (BF16 and FP8_Y)" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 384;
    l.dims = 4608;
    l.width = 1152;
    l.codebook = .mcg;
    l.shared_gu_in = true;
    l.uniform_k2_gu = 4;
    l.uniform_k2_d = 6;
    const sc = try scratchCompact(0, l, 8192, 8, prompt_from - 1);
    for ([_]usize{ 128, 1024, 2048, 4096, 8192 }) |rows| {
        const pairs = rows * 8;
        const b_bf16 = try bandLayout(l, sc, rows, 9, false);
        try std.testing.expectEqual(@as(usize, 2304), b_bf16.band_cols);
        try std.testing.expectEqual(sc.body, b_bf16.y_band0);
        try std.testing.expectEqual(@as(u64, 0), b_bf16.y_band0 % 256);
        try std.testing.expectEqual(@as(u64, 0), b_bf16.y_band1 % 256);
        try std.testing.expect(b_bf16.y_band0 + pairs * 2304 * 2 <= b_bf16.y_band1);
        try std.testing.expect(b_bf16.y_band1 + pairs * 2304 * 2 <= b_bf16.xd);

        const b_fp8 = try bandLayout(l, sc, rows, 9, true);
        try std.testing.expectEqual(b_bf16.y_band0, b_fp8.y_band0);
        try std.testing.expectEqual(b_bf16.y_band1, b_fp8.y_band1);
        try std.testing.expect(b_fp8.y_band0 + pairs * 2304 <= b_fp8.y_sc0);
        try std.testing.expect(b_fp8.y_sc0 + pairs * (2304 / 128) * 2 <= b_fp8.y_band1);
        try std.testing.expect(b_fp8.y_band1 + pairs * 2304 <= b_fp8.y_sc1);
        try std.testing.expect(b_fp8.y_sc1 + pairs * (2304 / 128) * 2 <= b_fp8.xd);
    }
    try std.testing.expectError(error.BadExperts, bandLayout(l, sc, 4096, 6, false));
}
