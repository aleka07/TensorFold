//! GLM-5.3-Flash's KV pages on CUDA: the core pool's pages in one device arena, and the paged sequences that map them.
const std = @import("std");
const cuda = @import("cuda");
const kv = @import("core").kv_pool;
const kp = @import("core").kv_prompts;
const fw = @import("cuda_forward.zig");
const state = @import("cuda_state.zig");
const types = @import("cuda_engine_types.zig");
const Engine = @import("cuda_engine.zig").Engine;
const kv_host = @import("cuda_kv_host.zig");
const kvs = @import("cuda_kv_shard.zig");
const kv_parts = @import("lanes").kv_parts;

/// Table entries a sequence of `capacity` rows takes.
pub fn tableLen(capacity: usize) usize {
    return (capacity + state.page_rows - 1) / state.page_rows;
}

/// What a stream of engine `e` holds: its fixed part and table (and `extra`, its other buffers), and a token's bytes
/// on the pages: 13,056 in bf16 with the target MTP head, 6,380 in E4M3 beside DFlash2 (no head part).
/// Sharded (TF_GLM_KV_SHARD): a token's bytes are every page's pooled keys and half its latent rows (3,542 on
/// GLM-5.3-Flash beside DFlash2), and a stream holds a second (latent) table.
pub fn layout(gpa: std.mem.Allocator, e: *const Engine, extra: u64) !kv.Layout {
    const sharded = e.settings.kv_shard.on;
    const fixed = try state.State.pagedBytesFor(gpa, &e.w, e.capacity, tableLen(e.capacity), e.mtp_body, sharded);
    // TF_GLM_KV_HOST: a page costs the device only its pooled keys (the pages themselves are in host memory)
    const page = if (kv_host.onHost()) state.pkPageBytesOf(&e.w, e.mtp_body) else pageBytes(e);
    const token = if (sharded) geometry(e).tokenBytes() else page / state.page_rows;
    return .{ .fixed_bytes = fixed + extra, .token_bytes = token, .page_tokens = state.page_rows, .snap_bytes = 0 };
}

/// The sharded page's parts for engine `e`: its DSA layers' latent rows and pooled keys (the MTP head is refused).
pub fn geometry(e: *const Engine) kvs.Geometry {
    return kvs.Geometry.of(&e.w.config, state.mlaLayers(&e.w) + @intFromBool(e.mtp_body));
}

/// A page's bytes for engine `e`: its cache format's parts, the target MTP head's only when it is loaded.
pub fn pageBytes(e: *const Engine) u64 {
    return state.pageBytesOf(&e.w, e.settings.kv8, e.mtp_body);
}

/// A paged sequence of engine `e`'s format on the pages at `at`.
fn pagedState(e: *const Engine, at: state.Paged) !fw.State {
    return fw.State.initPagedFormat(e.gpa, e.d, &e.w, e.capacity, at, e.settings.kv8, e.mtp_body);
}

/// TF_KV_SHARE: a kept state's slot (`e.share_pages`: its prefix's pages left to the store), at the window's last mark.
pub fn shareSlot(e: *const Engine) u64 {
    return e.stateBytes(e.capacity - e.capacity % @import("cuda_native.zig").snap_grid);
}

/// A request's need: its prompt, its reply and one last verify window.
pub fn need(l: kv.Layout, prompt: usize, max_tokens: usize) usize {
    return l.need(prompt, max_tokens, fw.window_rows);
}

/// The engine's own sequence (slot 0) when it pages, bound: its fixed part and table, no rows until its pool places it.
pub fn ownSequence(e: *Engine) !void {
    if (e.seqs.items.len == 0) try e.seqs.append(e.gpa, null);
    if (e.seqs.items[0] != null) return error.SlotTaken;
    const q = try e.gpa.create(types.Seq);
    errdefer e.gpa.destroy(q);
    q.* = .{ .st = try pagedState(e, if (e.settings.kv_shard.on) onShard(e, 0, 0) else on(e, 0, pageBytes(e))) };
    e.seqs.items[0] = q;
    e.cur = q;
    e.slot = 0;
}

/// A sequence's place on the pages at `kv`: a table as long as a stream's window.
fn on(e: *const Engine, kv_at: u64, page: u64) state.Paged {
    return .{ .kv = kv_at, .pages = tableLen(e.capacity), .page_bytes = page };
}

/// Sharded: every page's pooled keys at `keys`, this rank's latent pages at `lat`, a latent table beside the table.
fn onShard(e: *const Engine, keys: u64, lat: u64) state.Paged {
    const g = geometry(e);
    return .{ .kv = keys, .pages = tableLen(e.capacity), .page_bytes = g.keyPage(), .lat = lat, .lat_page = g.latPage(), .shard = true };
}

/// A sharded pool's own parts on a rank (TF_GLM_KV_SHARD): the two parts' leases (rank 0's) or mapped ids, every
/// page's keys, this rank's latent pages and its trash page, each slot's latent pages, a begin's ids as they cross.
pub const Shard = struct {
    parts: kvs.Parts,
    g: kvs.Geometry,
    rank: usize,
    switches: kvs.Switches,
    keys: ?cuda.DeviceBuffer = null,
    lat: ?cuda.DeviceBuffer = null,
    lids: []std.ArrayList(u32),
    wire: std.ArrayList(u32) = .empty,
    rounds: u64 = 0, // rank 0: decode rounds, for TF_GLM_KV_SHARD_CHECK's digest
};

pub const Pages = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    layout: kv.Layout,
    page: u64, // a page's bytes in its arena (TF_GLM_KV_HOST: the whole page, though the layout counts its keys)
    pool: kv.Pool, // rank 0 takes and gives back pages; the other ranks map the ids it sends
    arena: ?cuda.DeviceBuffer,
    host: ?cuda.HostBuffer = null, // TF_GLM_KV_HOST: the pages in pinned host memory instead of `arena`
    shared: ?kv_host.SharedPages = null, // TF_GLM_KV_HOST_SHARED: the same, one copy for the ranks on this host
    host_ptr: u64 = 0,
    pk_arena: ?cuda.DeviceBuffer = null, // TF_GLM_KV_HOST: the pooled keys' device pages
    leases: []kv.Lease, // slot i's: rank 0's lease, or the ids another rank mapped
    used: []bool,
    leader: bool,
    poison: bool, // TF_KV_POISON=1: a stream's pages start as NaN, so a row read before its write shows in the reply
    prompts: ?kp.Prompts = null, // TF_KV_SHARE: the shared prompt store over this pool (rank 0's), from the server
    waiting: ?usize = null, // the page count of the request admission is holding back (for one-line wait logs)
    shard: ?*Shard = null, // TF_GLM_KV_SHARD: the pool's two parts (then `pool` holds no page)

    /// `streams` sequences from slot 0 on `pages` pages: the engine's own (`ownSequence`) placed, the others made now.
    pub fn init(gpa: std.mem.Allocator, e: *Engine, l: kv.Layout, streams: usize, pages: usize, leader: bool) !*Pages {
        const own = if (e.seqs.items.len > 0) e.seqs.items[0] else null;
        if (own == null or own.?.st.table == 0) return error.OwnNotPaged; // slot 0 holds a window, or none was made
        const p = try gpa.create(Pages);
        errdefer gpa.destroy(p);
        const page = if (kv_host.onHost()) state.pageBytesOf(&e.w, false, e.mtp_body) else l.pageBytes();
        const sharded = e.settings.kv_shard.on;
        p.* = .{ .gpa = gpa, .e = e, .layout = l, .page = page, .pool = try kv.Pool.init(gpa, if (sharded) 0 else pages, page), .arena = null, .leases = &.{}, .used = &.{}, .leader = leader, .poison = poisoned() };
        errdefer p.pool.deinit();
        const host = kv_host.onHost() and pages > 0 and !sharded;
        if (pages > 0 and !host and !sharded) p.arena = try cuda.DeviceBuffer.alloc(e.d, pages * page);
        errdefer if (p.arena) |*a| a.free();
        if (sharded) p.shard = try initShard(gpa, e, streams, pages, leader);
        errdefer if (p.shard) |x| freeShard(gpa, x);
        if (host) {
            if (kv_host.shared()) {
                p.shared = try kv_host.SharedPages.open(e.d, pages * page, leader, e.share.world);
                p.host_ptr = p.shared.?.dev;
            } else {
                p.host = try cuda.HostBuffer.allocMapped(e.d, pages * page);
                p.host_ptr = try p.host.?.device();
            }
            const pk_page = state.pkPageBytesOf(&e.w, e.mtp_body);
            p.pk_arena = try cuda.DeviceBuffer.alloc(e.d, pages * pk_page);
            try kv_host.prepare(e.d, page, e.capacity, e.w.config.kv_lora * 2); // made before the room was read
            std.log.info("kv host: {d} pages ({d} MiB) in pinned host memory, pooled keys {d} MiB on the device", .{ pages, pages * page >> 20, pages * pk_page >> 20 });
        }
        errdefer if (p.host) |*h| h.free();
        errdefer if (p.shared) |*h| h.close();
        errdefer if (p.pk_arena) |*a| a.free();
        p.leases = try gpa.alloc(kv.Lease, streams);
        errdefer gpa.free(p.leases);
        @memset(p.leases, .{});
        p.used = try gpa.alloc(bool, streams);
        errdefer gpa.free(p.used);
        @memset(p.used, false);
        if (e.seqs.items.len < streams) try e.seqs.appendNTimes(e.gpa, null, streams - e.seqs.items.len);
        const seqs = e.seqs.items[1..@max(streams, 1)];
        var made: usize = 0;
        errdefer for (seqs[0..made]) |*q| {
            q.*.?.st.deinit();
            e.gpa.destroy(q.*.?);
            q.* = null;
        };
        errdefer cuda.completion.drain(e.d, e.stream, "GLM page construction did not drain");
        var at = if (p.shard) |x| onShard(e, x.keys.?.ptr, x.lat.?.ptr) else on(e, p.base(), page);
        if (p.pk_arena) |a| {
            at.pk = a.ptr;
            at.pk_page = state.pkPageBytesOf(&e.w, e.mtp_body);
        }
        for (seqs) |*q| {
            if (q.* != null) return error.SlotTaken; // attach comes before any stream
            const s = try e.gpa.create(types.Seq);
            errdefer e.gpa.destroy(s);
            s.* = .{ .st = try pagedState(e, at) };
            q.* = s;
            made += 1;
        }
        try e.stream.synchronize();
        own.?.st.place(&e.w, at); // last: a failure before it leaves the engine's own as it was
        return p;
    }

    /// Another rank: the pool rank 0's `pool` step names; a page of other bytes than rank 0's is error.RankMismatch.
    pub fn follow(gpa: std.mem.Allocator, e: *Engine, streams: usize, pages: usize, page_bytes: u64) !*Pages {
        const l = try layout(gpa, e, 0);
        if (l.pageBytes() != page_bytes) {
            if (!@import("builtin").is_test) std.log.err("rank {d}: a KV page is {d} bytes here and {d} on rank 0", .{ e.share.rank, l.pageBytes(), page_bytes });
            return error.RankMismatch;
        }
        return init(gpa, e, l, streams, pages, false);
    }

    /// The pages' first byte as kernels address it (device arena or mapped host pages).
    fn base(p: *const Pages) u64 {
        return if (p.arena) |a| a.ptr else p.host_ptr;
    }

    fn poisoned() bool {
        const v = std.c.getenv("TF_KV_POISON") orelse return false;
        return std.mem.eql(u8, std.mem.span(v), "1");
    }

    /// Sharded: the parts on `pages` pages (a part each half of them less the trash page's room), their arenas.
    fn initShard(gpa: std.mem.Allocator, e: *Engine, streams: usize, pages: usize, leader: bool) !*Shard {
        const g = geometry(e);
        const h = kvs.Geometry.half(pages);
        if (h == 0) return error.PoolTooSmall;
        const x = try gpa.create(Shard);
        errdefer gpa.destroy(x);
        x.* = .{ .parts = try kvs.Parts.init(gpa, h, g.keyPage(), streams, leader), .g = g, .rank = e.share.rank, .switches = e.settings.kv_shard, .lids = &.{} };
        errdefer x.parts.deinit();
        x.lids = try gpa.alloc(std.ArrayList(u32), streams);
        @memset(x.lids, .empty);
        errdefer gpa.free(x.lids);
        x.keys = try cuda.DeviceBuffer.alloc(e.d, 2 * h * g.keyPage());
        errdefer x.keys.?.free();
        x.lat = try cuda.DeviceBuffer.alloc(e.d, (h + 1) * g.latPage()); // the trash page last
        return x;
    }

    fn freeShard(gpa: std.mem.Allocator, x: *Shard) void {
        if (x.lat) |*b| b.free();
        if (x.keys) |*b| b.free();
        for (x.lids) |*l| l.deinit(gpa);
        gpa.free(x.lids);
        x.wire.deinit(gpa);
        x.parts.deinit();
        gpa.destroy(x);
    }

    /// The pool and the pages' arena; the paged sequences are the engine's (it frees every slot).
    pub fn deinit(p: *Pages) void {
        cuda.completion.drain(p.e.d, p.e.stream, "GLM page ownership did not drain");
        if (p.shard) |x| freeShard(p.gpa, x);
        for (p.leases, p.used) |*l, u| {
            if (p.leader and u and p.shard == null) p.pool.finish(l) else l.ids.deinit(p.gpa);
        }
        p.gpa.free(p.leases);
        p.gpa.free(p.used);
        if (p.arena) |*a| a.free();
        if (p.host) |*h| h.free();
        if (p.shared) |*h| h.close();
        if (p.pk_arena) |*a| a.free();
        p.pool.deinit();
        p.gpa.destroy(p);
    }

    /// Whether `slot` is one of the paged sequences.
    pub fn paged(p: *const Pages, slot: u32) bool {
        return slot < p.used.len;
    }

    /// The reply a request opens with: the asked one when its pages fit the pool, else the longest the pool holds
    /// for its prompt (its window and run included), or null when even the prompt and its window take more pages
    /// than the whole pool — no reply ever fits, so its opening refuses it (error.PoolTooSmall).
    pub fn replyFor(p: *const Pages, prompt: usize, max_tokens: usize) ?usize {
        const budget = p.pool.total();
        if (need(p.layout, prompt, max_tokens) <= budget) return max_tokens;
        const rows = (budget -| p.layout.runPages()) * @as(usize, p.layout.page_tokens);
        if (prompt + fw.window_rows > rows) return null;
        return rows - prompt - fw.window_rows;
    }

    /// Whether a request's pages fit now and a paged sequence is free for it. A reply longer than the pool holds
    /// counts as the pool's longest (its opening takes that); a prompt that never fits even alone is admitted at
    /// once, so its opening refuses it (error.PoolTooSmall) instead of it waiting forever.
    pub fn fits(p: *Pages, prompt: usize, max_tokens: usize) bool {
        const n = need(p.layout, prompt, p.replyFor(prompt, max_tokens) orelse max_tokens);
        const free_seq = for (p.used) |u| {
            if (!u) break true;
        } else false;
        if (p.shard) |x| return free_seq and x.parts.fits(n); // a stream's pages lie in one part
        const ok = free_seq and (n > p.pool.total() or p.pool.fits(n));
        p.noteWait(n, prompt, max_tokens, ok, free_seq);
        return ok;
    }

    /// One line when admission starts holding a request back, saying for what, and one when it fits again.
    fn noteWait(p: *Pages, n: usize, prompt: usize, max_tokens: usize, ok: bool, free_seq: bool) void {
        if (@import("builtin").is_test) return;
        if (ok) { // the held-back request's own admission ends its wait (another request fitting beside it does not)
            if (p.waiting == n) {
                std.log.info("kv pool: the request waiting for {d} pages fits now ({d} free of {d})", .{ n, p.pool.available(), p.pool.total() });
                p.waiting = null;
            }
            return;
        }
        if (p.waiting == n) return;
        p.waiting = n;
        if (!free_seq) return std.log.info("kv pool: a request ({d} prompt + {d} reply tokens, {d} pages) waits for a stream: all {d} paged sequences are busy", .{ prompt, max_tokens, n, p.used.len });
        std.log.info("kv pool: a request ({d} prompt + {d} reply tokens) waits for {d} pages: {d} free and {d} reclaimable of {d}, while the running streams hold the rest", .{ prompt, max_tokens, n, p.pool.available(), p.pool.reclaimable(), p.pool.total() });
    }

    /// Rank 0: paged slot `slot` takes the pages of a prompt, its reply and a last window; LaneMemory: not yet.
    pub fn open(p: *Pages, slot: u32, prompt: usize, max_tokens: usize) ![]const u32 {
        return p.openWith(slot, prompt, max_tokens, &.{});
    }

    /// The prompt cache's pages a resume held, given back when no lease took them.
    pub fn give(p: *Pages, adopted: []const u32) void {
        for (adopted) |id| p.pool.release(id);
    }

    /// `open` with the prompt cache's `adopted` pages (held for this call) first: their rows stay as the cache kept.
    pub fn openWith(p: *Pages, slot: u32, prompt: usize, max_tokens: usize, adopted: []const u32) ![]const u32 {
        return p.openWithFor(slot, prompt, max_tokens, null, adopted);
    }

    /// `open`, sharded in `home` (a kept state's part) when it has the room (cuda_kv_shard.Parts.choose).
    pub fn openFor(p: *Pages, slot: u32, prompt: usize, max_tokens: usize, home: ?u8) ![]const u32 {
        return p.openWithFor(slot, prompt, max_tokens, home, &.{});
    }

    /// `openWith`, sharded in `home` (a kept state's part) when it has the room (cuda_kv_shard.Parts.choose), with a twin
    /// of the prompt's pages in the other part under TF_GLM_KV_SHARD_TWINS when it has them. The ids that cross with
    /// the begin step: the stream's, then its twin's (`twinCount`).
    pub fn openWithFor(p: *Pages, slot: u32, prompt: usize, max_tokens: usize, home: ?u8, adopted: []const u32) ![]const u32 {
        var held = adopted.len > 0;
        errdefer if (held) for (adopted) |id| p.pool.release(id);
        if (!p.paged(slot) or p.used[slot]) return error.SlotTaken;
        if (p.shard) |x| {
            const n = need(p.layout, prompt, max_tokens);
            if (n > tableLen(p.e.capacity)) return error.PromptTooLong;
            if (n > x.parts.h) return error.PoolTooSmall; // a stream's pages lie in one part
            const part = x.parts.choose(n, home) orelse return error.LaneMemory;
            try x.parts.open(slot, part, n, if (x.switches.twins) p.layout.pages(prompt) else 0);
            errdefer x.parts.close(slot);
            try p.mappedShard(slot, true);
            const sl = &x.parts.slots[slot];
            x.wire.clearRetainingCapacity();
            try x.wire.appendSlice(p.gpa, sl.ids.items);
            try x.wire.appendSlice(p.gpa, sl.twin.items);
            return x.wire.items;
        }
        const n = need(p.layout, prompt, max_tokens);
        if (n > tableLen(p.e.capacity) or adopted.len > n) return error.PromptTooLong;
        const reply = p.replyFor(prompt, max_tokens) orelse return error.PoolTooSmall; // never fits, even with every other stream done
        const m = need(p.layout, prompt, reply);
        const l = &p.leases[slot];
        try p.pool.promise(l, m - adopted.len);
        errdefer p.pool.finish(l);
        if (adopted.len > 0) {
            held = false;
            try p.pool.adopt(l, adopted); // the lease holds them now (its finish releases them)
        }
        var up: Upload = .{ .p = p, .slot = slot };
        if (adopted.len > 0) try Upload.write(&up, l.ids.items, 0);
        try p.pool.cover(l, m, .{ .ctx = &up, .write = Upload.write });
        try p.mapped(slot, l.ids.items, adopted.len);
        return l.ids.items;
    }

    /// Another rank: paged slot `slot` maps rank 0's page ids (its begin step's), the prompt cache's `kept` first.
    pub fn map(p: *Pages, slot: u32, ids: []const u32, kept: usize) !void {
        return p.mapWithKept(slot, ids, kept, 0);
    }

    /// `map` of a begin step whose last `twin` ids are a sharded stream's twin (without `kept`).
    pub fn mapWith(p: *Pages, slot: u32, all: []const u32, twin: usize) !void {
        return p.mapWithKept(slot, all, 0, twin);
    }

    /// `map` of a begin step whose last `twin` ids are a sharded stream's twin (cuda_follow: the header's depth).
    pub fn mapWithKept(p: *Pages, slot: u32, all: []const u32, kept: usize, twin: usize) !void {
        if (p.shard) |x| {
            if (!p.paged(slot) or twin > all.len or p.used[slot]) return error.BadStep;
            const ids = all[0 .. all.len - twin];
            if (ids.len == 0 or ids.len > tableLen(p.e.capacity)) return error.BadStep;
            try x.parts.map(slot, ids, all[ids.len..]);
            errdefer x.parts.close(slot);
            return p.mappedShard(slot, true);
        }
        if (twin != 0) return error.BadStep;
        const ids = all;
        if (!p.paged(slot) or ids.len == 0 or ids.len > tableLen(p.e.capacity) or kept > ids.len) return error.BadStep;
        if (p.used[slot]) return error.BadStep;
        for (ids) |id| if (id >= p.pool.total()) return error.BadStep;
        const l = &p.leases[slot];
        l.ids.clearRetainingCapacity();
        try l.ids.appendSlice(p.gpa, ids);
        errdefer l.ids.clearRetainingCapacity();
        var up: Upload = .{ .p = p, .slot = slot };
        try Upload.write(&up, l.ids.items, 0);
        try p.mapped(slot, l.ids.items, kept);
    }

    /// The slot's sequence reaches its pages' rows (past the `kept` first, NaN first under TF_KV_POISON).
    fn mapped(p: *Pages, slot: u32, ids: []const u32, kept: usize) !void {
        // every id names a page of this pool, on every rank (the kernels read pt[pos / 512] for pos under the capacity
        // set below, and State.ready refuses a pass past it), so no table can send a kernel past the pages' arena
        for (ids) |id| if (id >= p.pool.total()) return error.BadStep;
        const st = &p.e.seqs.items[slot].?.st;
        const page = p.page;
        if (p.poison) for (ids[kept..]) |id| try p.e.d.check(p.e.d.api.cuMemsetD32Async(p.base() + id * page, 0xFFFF_FFFF, page / 4, p.e.stream.handle), "cuMemsetD32Async");
        st.pages = ids;
        st.capacity = @min(ids.len * state.page_rows, p.e.capacity);
        p.used[slot] = true;
        if (kv_host.active) |*g| try g.invalidate(p.e.stream); // the row cache may hold these pages' old rows
    }

    /// The stream on paged slot `slot` ended: its sequence reaches no rows, and rank 0's lease gives its pages back.
    pub fn close(p: *Pages, slot: u32) void {
        if (!p.paged(slot) or !p.used[slot]) return;
        const st = &p.e.seqs.items[slot].?.st;
        st.pages = &.{};
        st.capacity = 0;
        p.used[slot] = false;
        if (kv_host.active) |*g| g.invalidate(p.e.stream) catch {};
        if (p.shard) |x| {
            st.lpages = &.{};
            st.hold = null;
            x.parts.close(slot);
            x.lids[slot].clearRetainingCapacity();
            return;
        }
        if (!p.leader) return p.leases[slot].ids.clearRetainingCapacity();
        p.pool.finish(&p.leases[slot]);
        for (p.used) |u| if (u) return;
        p.report();
    }

    /// Sharded: slot `slot`'s pages mapped on this rank: its table (key pages) and its latent table (this rank's own
    /// pages, a twin's, or the trash page), uploaded, and who holds its latent rows; `fresh` (a new stream): the
    /// pages NaN-filled first under TF_KV_POISON.
    fn mappedShard(p: *Pages, slot: u32, fresh: bool) !void {
        const x = p.shard.?;
        const sl = &x.parts.slots[slot];
        const ids = sl.ids.items;
        const lids = &x.lids[slot];
        lids.clearRetainingCapacity();
        try lids.resize(p.gpa, ids.len);
        kvs.latentIds(x.rank, x.parts.h, ids, sl.twin.items, lids.items);
        const st = &p.e.seqs.items[slot].?.st;
        var up: Upload = .{ .p = p, .slot = slot };
        try Upload.write(&up, ids, 0);
        var lup: Upload = .{ .p = p, .slot = slot, .latent = true };
        try Upload.write(&lup, lids.items, 0);
        if (p.poison and fresh) for (ids, lids.items) |id, lid| {
            try p.e.d.check(p.e.d.api.cuMemsetD32Async(x.keys.?.ptr + id * x.g.keyPage(), 0xFFFF_FFFF, x.g.keyPage() / 4, p.e.stream.handle), "cuMemsetD32Async");
            if (lid != x.parts.h) try p.e.d.check(p.e.d.api.cuMemsetD32Async(x.lat.?.ptr + lid * x.g.latPage(), 0xFFFF_FFFF, x.g.latPage() / 4, p.e.stream.handle), "cuMemsetD32Async");
        };
        st.pages = ids;
        st.lpages = lids.items;
        st.hold = sl.hold();
        st.capacity = @min(ids.len * state.page_rows, p.e.capacity);
        p.used[slot] = true;
    }

    /// The ids a sharded begin step carries after the stream's own: its twin's (0 unsharded or without one).
    pub fn twinCount(p: *const Pages, slot: u32) usize {
        const x = p.shard orelse return 0;
        if (!p.paged(slot)) return 0;
        return x.parts.slots[slot].twin.items.len;
    }

    /// Every rank, where a prompt pass ends (its last chunk committed): slot `slot`'s twin goes back, and this rank's
    /// latent table points at its own pages or the trash page again. No-op unsharded or without a twin.
    pub fn giveTwin(p: *Pages, slot: u32) !void {
        const x = p.shard orelse return;
        if (!p.paged(slot) or !p.used[slot]) return;
        if (!x.parts.giveBack(slot)) return;
        try p.mappedShard(slot, false); // its rows stay: no TF_KV_POISON fill
    }

    /// Sharded: every live stream's place hashed (rank 0's sent every TF_GLM_KV_SHARD_CHECK rounds; 0 unsharded).
    pub fn digest(p: *const Pages) u64 {
        const x = p.shard orelse return 0;
        return x.parts.digest();
    }

    /// The parts' stats for /health and /metrics (lanes.kv_parts.Source's read).
    pub fn readStats(ctx: *anyopaque, out: *kv_parts.Stats) void {
        const p: *const Pages = @ptrCast(@alignCast(ctx));
        const x = p.shard orelse return;
        x.parts.stats(out);
    }

    /// The idle server's line: nothing promised, every page free or, under TF_KV_SHARE, the store's.
    fn report(p: *const Pages) void {
        if (@import("builtin").is_test) return;
        const c = p.pool.census();
        const ok = p.pool.idle() and (p.e.share_pages or c.free == c.total);
        std.log.info("kv pool idle{s}: promised {d}, free {d} + store {d} == total {d}", .{ if (ok) "" else " (UNEVEN)", c.promised, c.free, c.kept, c.total });
    }

    /// A stream's table entries written to its sequence's device table (blocking: the stream waits for the copy);
    /// `latent`: its latent table (sharded).
    const Upload = struct {
        p: *Pages,
        slot: u32,
        latent: bool = false,

        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const u: *Upload = @ptrCast(@alignCast(ctx));
            const e = u.p.e;
            const st = &e.seqs.items[u.slot].?.st;
            const bytes = std.mem.sliceAsBytes(ids[from..]);
            try e.d.check(e.d.api.cuMemcpyHtoD_v2((if (u.latent) st.ltable else st.table) + from * 4, bytes.ptr, bytes.len), "cuMemcpyHtoD");
        }
    };
};
