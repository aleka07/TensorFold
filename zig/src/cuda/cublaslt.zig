//! cuBLASLt opened at runtime: descriptors, layouts, heuristics, matmul with fp32 compute only (no TF32 or fast modes).

const std = @import("std");
const platform = @import("sys");
const abi = @import("abi.zig");

pub const Status = c_int;
pub const Handle = ?*opaque {};
pub const MatmulDesc = ?*opaque {};
pub const Layout = ?*opaque {};
pub const Preference = ?*opaque {};

pub const Algo = extern struct { data: [8]u64 };

pub const Heuristic = extern struct {
    algo: Algo,
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [4]c_int,
};

pub const DataType = enum(c_int) { f32 = 0, f16 = 2, bf16 = 14, fp8_e4m3 = 28 };
pub const compute_32f: c_int = 68;
pub const Op = enum(c_int) { n = 0, t = 1 };
pub const Order = enum(c_int) { col = 0, row = 1 };

pub const desc_transa: c_int = 3;
pub const desc_transb: c_int = 4;
pub const desc_epilogue: c_int = 7;
pub const desc_bias_pointer: c_int = 8;
pub const desc_a_scale_pointer: c_int = 17;
pub const desc_b_scale_pointer: c_int = 18;
pub const desc_a_scale_mode: c_int = 31;
pub const desc_b_scale_mode: c_int = 32;
pub const scale_vec32_ue8m0: c_int = 2;
pub const layout_order: c_int = 1;
pub const layout_batch_count: c_int = 5;
pub const layout_batch_stride: c_int = 6;
pub const pref_max_workspace_bytes: c_int = 1;

/// cublasLtMatrixLayoutAttribute_t's CUBLASLT_MATRIX_LAYOUT_COLS (cublasLt.h), a uint64_t.
pub const layout_cols: c_int = 3;

/// cublasLtMatmulAlgoConfigAttributes_t's split-K factor and reduction scheme, as ints.
pub const algo_config_splitk: c_int = 2;
pub const algo_config_reduction: c_int = 3;

/// An algorithm's split-K factor and reduction scheme (`CUBLASLT_ALGO_CONFIG_SPLITK_NUM`, `REDUCTION_SCHEME`).
pub const AlgoOrder = struct {
    splitk: c_int,
    scheme: c_int,

    /// True iff the algorithm keeps each row's K reduction in one deterministic order:
    /// no split-K (`splitk` in 0..1; negative values are stream-K) and no reduction scheme (`scheme == 0`).
    pub fn isOneOrder(self: AlgoOrder) bool {
        return self.splitk >= 0 and self.splitk <= 1 and self.scheme == 0;
    }
};

/// Read an algorithm's split-K factor and reduction scheme; null when cuBLASLt will not report them.
pub fn algoOrder(lt: *const Library, algo: *const Algo) ?AlgoOrder {
    var c: AlgoOrder = .{ .splitk = 1, .scheme = 0 };
    var written: usize = 0;
    if (lt.api.cublasLtMatmulAlgoConfigGetAttribute(algo, algo_config_splitk, &c.splitk, @sizeOf(c_int), &written) != 0 or written != @sizeOf(c_int)) return null;
    written = 0;
    if (lt.api.cublasLtMatmulAlgoConfigGetAttribute(algo, algo_config_reduction, &c.scheme, @sizeOf(c_int), &written) != 0 or written != @sizeOf(c_int)) return null;
    return c;
}

/// Selected heuristic index; `fallback` is true when no valid candidate satisfied `isOneOrder`.
pub const SelectedHeuristic = struct {
    index: usize,
    fallback: bool,
};

/// Pick the first valid (`state == 0`) heuristic satisfying `isOneOrder`; if none exist, safely fall back
/// to the first valid heuristic so callers never fail with `NoAlgorithm` on an unsupported shape.
pub fn selectHeuristic(heuristics: []const Heuristic, orders: []const ?AlgoOrder) ?SelectedHeuristic {
    std.debug.assert(heuristics.len == orders.len);
    var first_valid: ?usize = null;
    for (heuristics, orders, 0..) |h, ord, i| {
        if (h.state != 0) continue;
        if (first_valid == null) first_valid = i;
        if (ord) |o| if (o.isOneOrder()) return .{ .index = i, .fallback = false };
    }
    if (first_valid) |i| return .{ .index = i, .fallback = true };
    return null;
}

/// What D gets after the product: nothing, or a bias over its columns added in f32 before D's one rounding.
pub const Epilogue = enum(u32) { none = 1, bias = 4 };

pub const Error = platform.optional_libraries.Failure || error{ LibraryUnavailable, MissingSymbol, CublasFailed, NoAlgorithm, Invalid };

const S = Status;
const CPtr = ?*const anyopaque;

/// Device pointers are declared as u64: the same register class as `void*` on every LP64 target.
pub const Api = struct {
    cublasLtCreate: *const fn (*Handle) callconv(.c) S,
    cublasLtDestroy: *const fn (Handle) callconv(.c) S,
    cublasLtGetVersion: *const fn () callconv(.c) usize,
    cublasLtGetStatusName: *const fn (S) callconv(.c) ?[*:0]const u8,
    cublasLtMatmulDescCreate: *const fn (*MatmulDesc, c_int, DataType) callconv(.c) S,
    cublasLtMatmulDescDestroy: *const fn (MatmulDesc) callconv(.c) S,
    cublasLtMatmulDescSetAttribute: *const fn (MatmulDesc, c_int, CPtr, usize) callconv(.c) S,
    cublasLtMatrixLayoutCreate: *const fn (*Layout, DataType, u64, u64, i64) callconv(.c) S,
    cublasLtMatrixLayoutDestroy: *const fn (Layout) callconv(.c) S,
    cublasLtMatrixLayoutSetAttribute: *const fn (Layout, c_int, CPtr, usize) callconv(.c) S,
    cublasLtMatmulPreferenceCreate: *const fn (*Preference) callconv(.c) S,
    cublasLtMatmulPreferenceDestroy: *const fn (Preference) callconv(.c) S,
    cublasLtMatmulPreferenceSetAttribute: *const fn (Preference, c_int, CPtr, usize) callconv(.c) S,
    cublasLtMatmulAlgoGetHeuristic: *const fn (Handle, MatmulDesc, Layout, Layout, Layout, Layout, Preference, c_int, [*]Heuristic, *c_int) callconv(.c) S,
    cublasLtMatmulAlgoCheck: *const fn (Handle, MatmulDesc, Layout, Layout, Layout, Layout, *const Algo, *Heuristic) callconv(.c) S,
    cublasLtMatmulAlgoConfigGetAttribute: *const fn (*const Algo, c_int, ?*anyopaque, usize, ?*usize) callconv(.c) S,
    cublasLtMatmul: *const fn (Handle, MatmulDesc, CPtr, abi.DevicePtr, Layout, abi.DevicePtr, Layout, CPtr, abi.DevicePtr, Layout, abi.DevicePtr, Layout, ?*const Algo, abi.DevicePtr, usize, abi.Stream) callconv(.c) S,
};

pub const Library = struct {
    lib: platform.DynLib,
    api: Api,

    /// The CUDA 13 soname first, then the unversioned link name; on Windows the toolkit's DLL.
    pub fn open() Error!Library {
        const names: []const []const u8 = if (@import("builtin").os.tag == .windows) &.{"cublasLt64_13.dll"} else &.{ "libcublasLt.so.13", "libcublasLt.so" };
        for (names) |path| {
            return openCandidate(path) catch |e| switch (e) {
                error.LibraryUnavailable => continue,
                error.MissingSymbol => return platform.optional_libraries.unavailable(.cublaslt),
                else => return e,
            };
        }
        return platform.optional_libraries.unavailable(.cublaslt);
    }

    pub fn openPath(path: []const u8) Error!Library {
        return openCandidate(path) catch |e| switch (e) {
            error.LibraryUnavailable, error.MissingSymbol => platform.optional_libraries.unavailable(.cublaslt),
            else => e,
        };
    }

    fn openCandidate(path: []const u8) Error!Library {
        var lib = platform.DynLib.open(path) catch return error.LibraryUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse {
                std.log.err("{s} has no {s}", .{ path, name });
                return error.MissingSymbol;
            };
        }
        return .{ .lib = lib, .api = api };
    }

    pub fn close(self: *Library) void {
        self.lib.close();
    }

    pub fn check(self: *const Library, s: Status, what: []const u8) Error!void {
        if (s == 0) return;
        const n = self.api.cublasLtGetStatusName(s);
        std.log.err("{s}: {s} ({d})", .{ what, if (n) |p| std.mem.span(p) else "?", s });
        return error.CublasFailed;
    }
};

/// One row-major product D[m,n] = X[m,k] . W[n,k]^T (a torch Linear), fp32 accumulate; bf16 inputs unless typed.
pub const Linear = struct {
    lt: *const Library,
    handle: Handle,
    desc: MatmulDesc,
    a: Layout,
    b: Layout,
    c: Layout,
    pref: Preference,
    algo: Algo,
    workspace_need: usize,
    epilogue: Epilogue, // fused into `algo`: `initEpilogue` asks, the algorithm decides

    /// Picks the heuristic's first algorithm for this shape once; `workspace_limit` bounds what it may ask for.
    pub fn init(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize) Error!Linear {
        return initEpilogue(lt, m, n, k, out, workspace_limit, .none);
    }

    /// `init`, preferring a deterministic one-order (`splitk <= 1 && scheme == 0`) algorithm with safe fallback.
    pub fn initOneOrder(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize) Error!Linear {
        return initTypedOpts(lt, m, n, k, .bf16, out, workspace_limit, .none, true);
    }

    /// `init`'s plan, its algorithm also running `epilogue` when it supports it (`epilogue` says if); see `runBias`.
    pub fn initEpilogue(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize, epilogue: Epilogue) Error!Linear {
        return initTyped(lt, m, n, k, .bf16, out, workspace_limit, epilogue);
    }

    /// `initEpilogue` with X and W of type `in` (bf16, fp16, or fp32 for true fp32 products), fp32 compute.
    pub fn initTyped(lt: *const Library, m: u64, n: u64, k: u64, in: DataType, out: DataType, workspace_limit: usize, epilogue: Epilogue) Error!Linear {
        return initTypedOpts(lt, m, n, k, in, out, workspace_limit, epilogue, false);
    }

    fn initTypedOpts(lt: *const Library, m: u64, n: u64, k: u64, in: DataType, out: DataType, workspace_limit: usize, epilogue: Epilogue, one_order: bool) Error!Linear {
        var self: Linear = undefined;
        self.lt = lt;
        try lt.check(lt.api.cublasLtCreate(&self.handle), "cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(self.handle);
        try lt.check(lt.api.cublasLtMatmulDescCreate(&self.desc, compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = lt.api.cublasLtMatmulDescDestroy(self.desc);
        const ta: c_int = @backingInt(Op.t);
        const tb: c_int = @backingInt(Op.n);
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transb, &tb, @sizeOf(c_int)), "set transb");
        // column-major view: D^T[n,m] = W[n,k] (stored k x n, transposed) . X^T[k,m]
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.a, in, k, n, @intCast(k)), "layout W");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.a);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.b, in, k, m, @intCast(k)), "layout X");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.b);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.c, out, n, m, @intCast(n)), "layout D");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.c);
        try lt.check(lt.api.cublasLtMatmulPreferenceCreate(&self.pref), "cublasLtMatmulPreferenceCreate");
        errdefer _ = lt.api.cublasLtMatmulPreferenceDestroy(self.pref);
        const limit: u64 = workspace_limit;
        try lt.check(lt.api.cublasLtMatmulPreferenceSetAttribute(self.pref, pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        try self.pickAlgo(workspace_limit, one_order, "cublasLtMatmulAlgoGetHeuristic");
        self.epilogue = .none;
        if (epilogue != .none) try self.fuse(epilogue, workspace_limit);
        return self;
    }

    /// Hardware Blackwell MXFP8 (VEC32_UE8M0) block-scaled E4M3 matmul: D[m,n] = X[m,k] . W[n,k]^T -> `out`.
    pub fn initMxfp8(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize) Error!Linear {
        return initMxfp8Opts(lt, m, n, k, out, workspace_limit, false);
    }

    /// `initMxfp8`, preferring a deterministic one-order (`splitk <= 1 && scheme == 0`) algorithm with safe fallback.
    pub fn initMxfp8OneOrder(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize) Error!Linear {
        return initMxfp8Opts(lt, m, n, k, out, workspace_limit, true);
    }

    fn initMxfp8Opts(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize, one_order: bool) Error!Linear {
        var self: Linear = undefined;
        self.lt = lt;
        try lt.check(lt.api.cublasLtCreate(&self.handle), "cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(self.handle);
        try lt.check(lt.api.cublasLtMatmulDescCreate(&self.desc, compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = lt.api.cublasLtMatmulDescDestroy(self.desc);
        const ta: c_int = @backingInt(Op.t);
        const tb: c_int = @backingInt(Op.n);
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transb, &tb, @sizeOf(c_int)), "set transb");
        const mode: c_int = scale_vec32_ue8m0;
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_mode, &mode, @sizeOf(c_int)), "set a scale mode");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_mode, &mode, @sizeOf(c_int)), "set b scale mode");
        const dummy: abi.DevicePtr = 256;
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, &dummy, @sizeOf(abi.DevicePtr)), "set a scale ptr");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, &dummy, @sizeOf(abi.DevicePtr)), "set b scale ptr");
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.a, .fp8_e4m3, k, n, @intCast(k)), "layout W mxfp8");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.a);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.b, .fp8_e4m3, k, m, @intCast(k)), "layout X mxfp8");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.b);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.c, out, n, m, @intCast(n)), "layout D mxfp8");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.c);
        try lt.check(lt.api.cublasLtMatmulPreferenceCreate(&self.pref), "cublasLtMatmulPreferenceCreate");
        errdefer _ = lt.api.cublasLtMatmulPreferenceDestroy(self.pref);
        const limit: u64 = workspace_limit;
        try lt.check(lt.api.cublasLtMatmulPreferenceSetAttribute(self.pref, pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        try self.pickAlgo(workspace_limit, one_order, "cublasLtMatmulAlgoGetHeuristic mxfp8");
        self.epilogue = .none;
        return self;
    }

    fn queryHeuristics(self: *const Linear, found: []Heuristic, orders: []?AlgoOrder, what: []const u8) Error!usize {
        var count: c_int = 0;
        try self.lt.check(self.lt.api.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.a, self.b, self.c, self.c, self.pref, @intCast(found.len), found.ptr, &count), what);
        const n: usize = if (count <= 0) 0 else @min(@as(usize, @intCast(count)), found.len);
        for (0..n) |i| orders[i] = if (found[i].state == 0) algoOrder(self.lt, &found[i].algo) else null;
        return n;
    }

    fn pickAlgo(self: *Linear, workspace_limit: usize, one_order: bool, what: []const u8) Error!void {
        if (!one_order) {
            var found: [1]Heuristic = undefined;
            var count: c_int = 0;
            try self.lt.check(self.lt.api.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.a, self.b, self.c, self.c, self.pref, 1, &found, &count), what);
            if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
            self.algo = found[0].algo;
            self.workspace_need = found[0].workspace_size;
            return;
        }
        var found: [32]Heuristic = undefined;
        var orders: [32]?AlgoOrder = undefined;
        const n1 = try self.queryHeuristics(&found, &orders, what);
        const pick1 = selectHeuristic(found[0..n1], orders[0..n1]);
        if (pick1) |p| if (!p.fallback) {
            self.algo = found[p.index].algo;
            self.workspace_need = found[p.index].workspace_size;
            return;
        };
        // With a large workspace, cuBLASLt often returns only split-K/stream-K heuristics at small M;
        // re-querying with zero workspace surfaces its deterministic single-pass (`splitk=1, scheme=0`) kernels.
        var fallback_algo: ?Heuristic = if (pick1) |p| found[p.index] else null;
        if (workspace_limit > 0) {
            const zero_limit: u64 = 0;
            const restore_limit: u64 = workspace_limit;
            try self.lt.check(self.lt.api.cublasLtMatmulPreferenceSetAttribute(self.pref, pref_max_workspace_bytes, &zero_limit, @sizeOf(u64)), "set zero workspace");
            defer _ = self.lt.api.cublasLtMatmulPreferenceSetAttribute(self.pref, pref_max_workspace_bytes, &restore_limit, @sizeOf(u64));
            var found0: [32]Heuristic = undefined;
            var orders0: [32]?AlgoOrder = undefined;
            const n0 = try self.queryHeuristics(&found0, &orders0, what);
            if (selectHeuristic(found0[0..n0], orders0[0..n0])) |p0| {
                if (!p0.fallback) {
                    self.algo = found0[p0.index].algo;
                    self.workspace_need = found0[p0.index].workspace_size;
                    return;
                }
                if (fallback_algo == null) fallback_algo = found0[p0.index];
            }
        }
        if (fallback_algo) |h| {
            std.log.warn("cublaslt: {s}: no one-order (non-split-K) algorithm found; falling back to best valid heuristic", .{what});
            self.algo = h.algo;
            self.workspace_need = h.workspace_size;
            return;
        }
        return error.NoAlgorithm;
    }

    pub fn runMxfp8(self: *const Linear, x: abi.DevicePtr, sx: abi.DevicePtr, w: abi.DevicePtr, sw: abi.DevicePtr, d: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        if (workspace_len < self.workspace_need) return error.Invalid;
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, &sw, @sizeOf(abi.DevicePtr)), "set sw");
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, &sx, @sizeOf(abi.DevicePtr)), "set sx");
        try self.run(x, w, d, workspace, workspace_len, stream);
    }

    pub fn deinit(self: *Linear) void {
        const api = self.lt.api;
        _ = api.cublasLtMatmulPreferenceDestroy(self.pref);
        _ = api.cublasLtMatrixLayoutDestroy(self.c);
        _ = api.cublasLtMatrixLayoutDestroy(self.b);
        _ = api.cublasLtMatrixLayoutDestroy(self.a);
        _ = api.cublasLtMatmulDescDestroy(self.desc);
        _ = api.cublasLtDestroy(self.handle);
        self.* = undefined;
    }

    /// D = X . W^T on `stream`; the workspace must hold `workspace_need` bytes.
    pub fn run(self: *const Linear, x: abi.DevicePtr, w: abi.DevicePtr, d: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        if (workspace_len < self.workspace_need) return error.Invalid;
        const one: f32 = 1;
        const zero: f32 = 0;
        try self.lt.check(self.lt.api.cublasLtMatmul(self.handle, self.desc, &one, w, self.a, x, self.b, &zero, d, self.c, d, self.c, &self.algo, workspace, workspace_len, stream), "cublasLtMatmul");
    }

    /// D = X . W^T + bias (bias [n], D's type) on a plan that fused `.bias`, one rounding to D.
    pub fn runBias(self: *const Linear, x: abi.DevicePtr, w: abi.DevicePtr, bias: abi.DevicePtr, d: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        if (self.epilogue != .bias) return error.Invalid;
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_bias_pointer, &bias, @sizeOf(abi.DevicePtr)), "set bias");
        try self.run(x, w, d, workspace, workspace_len, stream);
    }

    /// Fuses `epilogue` into the chosen algorithm when it supports it within `workspace_limit`; else leaves it unfused.
    fn fuse(self: *Linear, epilogue: Epilogue, workspace_limit: usize) Error!void {
        const api = self.lt.api;
        const e: u32 = @backingInt(epilogue);
        try self.lt.check(api.cublasLtMatmulDescSetAttribute(self.desc, desc_epilogue, &e, @sizeOf(u32)), "set epilogue");
        var checked: Heuristic = undefined;
        if (api.cublasLtMatmulAlgoCheck(self.handle, self.desc, self.a, self.b, self.c, self.c, &self.algo, &checked) == 0 and checked.state == 0 and checked.workspace_size <= workspace_limit) {
            self.epilogue = epilogue;
            self.workspace_need = @max(self.workspace_need, checked.workspace_size);
            return;
        }
        const none: u32 = @backingInt(Epilogue.none);
        try self.lt.check(api.cublasLtMatmulDescSetAttribute(self.desc, desc_epilogue, &none, @sizeOf(u32)), "unset epilogue");
    }
};

/// One column-major product `C = alpha op(A) op(B) + beta C`, C [m, n], batched with element strides; FP32 compute.
pub const Spec = struct {
    ta: Op = .n,
    tb: Op = .n,
    m: u64,
    n: u64,
    k: u64,
    a: DataType,
    b: DataType,
    c: DataType,
    lda: u64,
    ldb: u64,
    ldc: u64,
    batch: u32 = 1,
    sa: u64 = 0,
    sb: u64 = 0,
    sc: u64 = 0,
};

/// A planned `Spec` on a shared handle: the heuristic's first algorithm within the workspace limit.
pub const Gemm = struct {
    lt: *const Library,
    handle: Handle,
    desc: MatmulDesc,
    a: Layout,
    b: Layout,
    c: Layout,
    algo: Algo,
    workspace_need: usize,

    pub fn init(lt: *const Library, handle: Handle, s: Spec, workspace_limit: usize) Error!Gemm {
        if (s.m == 0 or s.n == 0 or s.k == 0 or s.batch == 0) return error.Invalid;
        var g: Gemm = undefined;
        g.lt = lt;
        g.handle = handle;
        const api = lt.api;
        try lt.check(api.cublasLtMatmulDescCreate(&g.desc, compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(g.desc);
        const ta: c_int = @backingInt(s.ta);
        const tb: c_int = @backingInt(s.tb);
        try lt.check(api.cublasLtMatmulDescSetAttribute(g.desc, desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try lt.check(api.cublasLtMatmulDescSetAttribute(g.desc, desc_transb, &tb, @sizeOf(c_int)), "set transb");
        // op(A) is m x k and op(B) k x n: a transposed operand is stored the other way round
        g.a = try layout(lt, s.a, if (s.ta == .n) s.m else s.k, if (s.ta == .n) s.k else s.m, s.lda, s.batch, s.sa);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(g.a);
        g.b = try layout(lt, s.b, if (s.tb == .n) s.k else s.n, if (s.tb == .n) s.n else s.k, s.ldb, s.batch, s.sb);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(g.b);
        g.c = try layout(lt, s.c, s.m, s.n, s.ldc, s.batch, s.sc);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(g.c);
        var pref: Preference = null;
        try lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = workspace_limit;
        try lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        var found: [1]Heuristic = undefined;
        var count: c_int = 0;
        try lt.check(api.cublasLtMatmulAlgoGetHeuristic(handle, g.desc, g.a, g.b, g.c, g.c, pref, 1, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        g.algo = found[0].algo;
        g.workspace_need = found[0].workspace_size;
        return g;
    }

    pub fn deinit(g: *Gemm) void {
        const api = g.lt.api;
        _ = api.cublasLtMatrixLayoutDestroy(g.c);
        _ = api.cublasLtMatrixLayoutDestroy(g.b);
        _ = api.cublasLtMatrixLayoutDestroy(g.a);
        _ = api.cublasLtMatmulDescDestroy(g.desc);
        g.* = undefined;
    }

    /// C = alpha op(A) op(B) + beta C on `stream`, C read and written in place.
    pub fn run(g: *const Gemm, alpha: f32, a: abi.DevicePtr, b: abi.DevicePtr, beta: f32, c: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        if (workspace_len < g.workspace_need) return error.Invalid;
        try g.lt.check(g.lt.api.cublasLtMatmul(g.handle, g.desc, &alpha, a, g.a, b, g.b, &beta, c, g.c, c, g.c, &g.algo, workspace, workspace_len, stream), "cublasLtMatmul");
    }

    fn layout(lt: *const Library, t: DataType, rows: u64, cols: u64, ld: u64, batch: u32, stride: u64) Error!Layout {
        if (ld < rows) return error.Invalid;
        var l: Layout = null;
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&l, t, rows, cols, @intCast(ld)), "cublasLtMatrixLayoutCreate");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(l);
        if (batch > 1) {
            const n: i32 = @intCast(batch);
            const st: i64 = @intCast(stride);
            try lt.check(lt.api.cublasLtMatrixLayoutSetAttribute(l, layout_batch_count, &n, @sizeOf(i32)), "set batch count");
            try lt.check(lt.api.cublasLtMatrixLayoutSetAttribute(l, layout_batch_stride, &st, @sizeOf(i64)), "set batch stride");
        }
        return l;
    }
};

/// A handle for `Gemm` plans, which share it.
pub fn createHandle(lt: *const Library) Error!Handle {
    var h: Handle = null;
    try lt.check(lt.api.cublasLtCreate(&h), "cublasLtCreate");
    return h;
}

comptime {
    std.debug.assert(@sizeOf(Algo) == 64 and @sizeOf(Heuristic) == 96);
}

test "cublaslt: AlgoOrder rejects split-K, stream-K, and non-zero reduction schemes" {
    try std.testing.expect((AlgoOrder{ .splitk = 1, .scheme = 0 }).isOneOrder());
    try std.testing.expect((AlgoOrder{ .splitk = 0, .scheme = 0 }).isOneOrder());
    try std.testing.expect(!(AlgoOrder{ .splitk = 6, .scheme = 2 }).isOneOrder());
    try std.testing.expect(!(AlgoOrder{ .splitk = 4, .scheme = 0 }).isOneOrder());
    try std.testing.expect(!(AlgoOrder{ .splitk = 1, .scheme = 4 }).isOneOrder());
    try std.testing.expect(!(AlgoOrder{ .splitk = -2, .scheme = 0 }).isOneOrder());
    try std.testing.expect(!(AlgoOrder{ .splitk = -2, .scheme = 2 }).isOneOrder());
}

test "cublaslt: selectHeuristic picks first one-order algorithm and falls back safely when none exist" {
    const ok: Heuristic = .{ .algo = .{ .data = @splat(0) }, .workspace_size = 0, .state = 0, .waves_count = 1.0, .reserved = @splat(0) };
    const bad: Heuristic = .{ .algo = .{ .data = @splat(0) }, .workspace_size = 0, .state = 15, .waves_count = 0.0, .reserved = @splat(0) };

    // Prefers first valid one-order heuristic even after split-K and invalid entries.
    const hs1 = [_]Heuristic{ bad, ok, ok, ok };
    const os1 = [_]?AlgoOrder{ null, .{ .splitk = 6, .scheme = 2 }, .{ .splitk = -2, .scheme = 2 }, .{ .splitk = 1, .scheme = 0 } };
    const p1 = selectHeuristic(&hs1, &os1).?;
    try std.testing.expectEqual(@as(usize, 3), p1.index);
    try std.testing.expect(!p1.fallback);

    // Safe fallback to first valid heuristic when zero one-order candidates exist (or orders are unreadable).
    const hs2 = [_]Heuristic{ bad, ok, ok };
    const os2 = [_]?AlgoOrder{ null, .{ .splitk = 8, .scheme = 2 }, null };
    const p2 = selectHeuristic(&hs2, &os2).?;
    try std.testing.expectEqual(@as(usize, 1), p2.index);
    try std.testing.expect(p2.fallback);

    // Empty or all-invalid candidates return null.
    const hs3 = [_]Heuristic{ bad, bad };
    const os3 = [_]?AlgoOrder{ null, null };
    try std.testing.expect(selectHeuristic(&hs3, &os3) == null);
    try std.testing.expect(selectHeuristic(&.{}, &.{}) == null);
}

test "cublaslt: pickAlgo retries with zero workspace when workspace heuristics are all split-K and falls back safely" {
    const Mock = struct {
        var mode: enum { ws_zero_has_one_order, always_splitk } = .ws_zero_has_one_order;
        var ws_limit: u64 = 32 << 20;
        var last_set_ws: u64 = 32 << 20;

        fn setPref(_: Preference, attr: c_int, buf: CPtr, size: usize) callconv(.c) S {
            if (attr == pref_max_workspace_bytes and size == @sizeOf(u64)) {
                ws_limit = @as(*const u64, @ptrCast(@alignCast(buf.?))).*;
                last_set_ws = ws_limit;
            }
            return 0;
        }
        fn getHeuristic(_: Handle, _: MatmulDesc, _: Layout, _: Layout, _: Layout, _: Layout, _: Preference, max_n: c_int, out: [*]Heuristic, cnt: *c_int) callconv(.c) S {
            if (max_n < 2) {
                cnt.* = 0;
                return 0;
            }
            if (ws_limit > 0 or mode == .always_splitk) {
                out[0] = .{ .algo = .{ .data = .{ 11, 0, 0, 0, 0, 0, 0, 0 } }, .workspace_size = 411648, .state = 0, .waves_count = 1.0, .reserved = @splat(0) };
                out[1] = .{ .algo = .{ .data = .{ 12, 0, 0, 0, 0, 0, 0, 0 } }, .workspace_size = 411648, .state = 0, .waves_count = 1.0, .reserved = @splat(0) };
                cnt.* = 2;
            } else {
                out[0] = .{ .algo = .{ .data = .{ 21, 0, 0, 0, 0, 0, 0, 0 } }, .workspace_size = 0, .state = 0, .waves_count = 1.0, .reserved = @splat(0) };
                cnt.* = 1;
            }
            return 0;
        }
        fn getAttr(algo: *const Algo, attr: c_int, buf: ?*anyopaque, size: usize, written: ?*usize) callconv(.c) S {
            if (size < @sizeOf(c_int)) return 1;
            const dst: *c_int = @ptrCast(@alignCast(buf.?));
            if (algo.data[0] == 21) {
                dst.* = if (attr == algo_config_splitk) 1 else 0;
            } else {
                dst.* = if (attr == algo_config_splitk) 6 else 2;
            }
            if (written) |w| w.* = @sizeOf(c_int);
            return 0;
        }
        fn statusName(_: S) callconv(.c) ?[*:0]const u8 {
            return "OK";
        }
    };
    var api: Api = undefined;
    api.cublasLtGetStatusName = Mock.statusName;
    api.cublasLtMatmulPreferenceSetAttribute = Mock.setPref;
    api.cublasLtMatmulAlgoGetHeuristic = Mock.getHeuristic;
    api.cublasLtMatmulAlgoConfigGetAttribute = Mock.getAttr;
    const lt: Library = .{ .lib = undefined, .api = api };

    // Case 1: 32 MiB query returns only split-K; zero-workspace retry finds one-order algo #21 and restores workspace limit.
    Mock.mode = .ws_zero_has_one_order;
    Mock.ws_limit = 32 << 20;
    Mock.last_set_ws = 32 << 20;
    var lin: Linear = .{ .lt = &lt, .handle = null, .desc = null, .a = null, .b = null, .c = null, .pref = null, .algo = .{ .data = @splat(0) }, .workspace_need = 0, .epilogue = .none };
    try lin.pickAlgo(32 << 20, true, "test");
    try std.testing.expectEqual(@as(u64, 21), lin.algo.data[0]);
    try std.testing.expectEqual(@as(usize, 0), lin.workspace_need);
    try std.testing.expectEqual(@as(u64, 32 << 20), Mock.last_set_ws);

    // Case 2: even zero-workspace query has no one-order algo; safely falls back to best valid heuristic #11.
    Mock.mode = .always_splitk;
    Mock.ws_limit = 32 << 20;
    try lin.pickAlgo(32 << 20, true, "test");
    try std.testing.expectEqual(@as(u64, 11), lin.algo.data[0]);
    try std.testing.expectEqual(@as(usize, 411648), lin.workspace_need);
    try std.testing.expectEqual(@as(u64, 32 << 20), Mock.last_set_ws);
}
