//! The RoCE all-gather's shared geometry: peer numbering, the fabric contract, the region layout and its ctrl words.
const std = @import("std");
const verbs = @import("roce_verbs.zig");

pub const max_world = 8; // ranks a group may have on this path (GB10 kits are 2 or 4)
pub const slots = 4;
pub const flag_stride = 128;
pub const ctrl_bytes = 256; // 64 u32 words: fits c_probe for max_world * max_hcas

/// Payloads at or below 32 KiB use a single full-width stripe (stripe 0) to halve MMIO doorbells and relay tails.
/// Must match SINGLE_STRIPE_MAX_PACKS * 16 in zig/kernels/cuda/roce_gather.cu.
pub const single_stripe_max: usize = 32 * 1024;

/// Host-only RoCE control mailbox (for follow.zig <= 448 B control envelopes, zero GPU sync):
/// Each 512 B slot stores: [0..8) seq_head: u64, [8..12) msg_len: u32, [12..16) pad: u32,
/// [16..464) payload: [448]u8, [464..472) seq_tail: u64 (wire_bytes = 472 <= 512 inline limit).
pub const mbox_slots = 16;
pub const mbox_slot_bytes = 512;
pub const mbox_max_payload = 448;
pub const mbox_payload_off = 16;
pub const mbox_tail_off = mbox_payload_off + mbox_max_payload; // 464
pub const mbox_wire_bytes = mbox_tail_off + 8; // 472
pub const mbox_ack_every: u64 = 4;
pub const mbox_bytes = 2 * mbox_slots * mbox_slot_bytes + max_world * flag_stride;

/// Bit-exact 1.75N 2-chunk pipelined Direct RS+AG (4-node switchless rings, large prefill payloads),
/// plus decoupled 1.00N RS-only (0.50N/rail) and 0.75N AG-only (0.375N/rail) opcodes for TP4 SP prefill.
/// Bits 31:30 of `ctrl[c_nbytes + slot]` and RS+AG flag word [1] encode the 2-bit collective mode:
///   00 = stock 1-round AG (decode / small, untouched)
///   01 = AG-only (contiguous `shard_bytes`, P2 + relay only, completion mask 0x0CCC)
///   10 = existing 1.75N RS+AG (P1 + P2 + relays, completion mask 0x0FFF)
///   11 = RS-only (contiguous quarters `nbytes = 4 * Q`, P1 + relay only, completion mask 0x0333)
pub const rsag_chunks: usize = 2;
pub const rsag_flags_per_chunk: usize = 12;
pub const rsag_min_bytes: usize = 512 * 1024; // 512 KiB: keeps <= 16 KiB / <= 32-row decode byte-identical
pub const rsag_mode_mask: u32 = 0xC000_0000;
pub const rsag_nbytes_mask: u32 = 0x3FFF_FFFF;
pub const rsag_mode_stock: u32 = 0x0000_0000;
pub const rsag_mode_ag_only: u32 = 0x4000_0000;
pub const rsag_mode_rsag: u32 = 0x8000_0000;
pub const rsag_mode_rs_only: u32 = 0xC000_0000;
pub const rsag_nbytes_flag: u32 = rsag_mode_rsag; // backward-compatible alias for existing RS+AG
pub const rsag_done_rsag: u16 = 0x0FFF; // bits 0..3 local (P1_0, P1_1, P2_0, P2_1) + 4..11 relays
pub const rsag_done_rs_only: u16 = 0x0333; // bits 0,1 (P1_0, P1_1) + 4,5,8,9 (P1 relays c0/c1)
pub const rsag_done_ag_only: u16 = 0x0CCC; // bits 2,3 (P2_0, P2_1) + 6,7,10,11 (P2 relays c0/c1)
pub const rsag_flags_bytes: usize = slots * rsag_chunks * rsag_flags_per_chunk * flag_stride; // 12 KiB (world == 4 only)

pub fn rsagDoneMask(word_or_mode: u32) u16 {
    return switch (word_or_mode & rsag_mode_mask) {
        rsag_mode_rs_only => rsag_done_rs_only,
        rsag_mode_ag_only => rsag_done_ag_only,
        else => rsag_done_rsag,
    };
}

// RS+AG flag kinds per (slot, chunk) — each occupies an isolated 128B cacheline:
//   0..3:  GPU Phase 1 completion (direct CW, direct CCW, relay CW, relay CCW)
//   4..7:  GPU Phase 2 completion (direct CW, direct CCW, relay CW, relay CCW)
//   8..11: Host-proxy relay triggers (P1 transit CW/CCW, P2 transit CW/CCW)
pub const rf_p1_direct_cw: usize = 0;
pub const rf_p1_direct_ccw: usize = 1;
pub const rf_p1_relay_cw: usize = 2;
pub const rf_p1_relay_ccw: usize = 3;
pub const rf_p2_direct_cw: usize = 4;
pub const rf_p2_direct_ccw: usize = 5;
pub const rf_p2_relay_cw: usize = 6;
pub const rf_p2_relay_ccw: usize = 7;
pub const rf_p1_transit_cw: usize = 8;
pub const rf_p1_transit_ccw: usize = 9;
pub const rf_p2_transit_cw: usize = 10;
pub const rf_p2_transit_ccw: usize = 11;

pub const RsagChunk = struct { base: usize, half: usize, quarter: usize, bytes: usize };

/// Partition a 128B-aligned payload (`nbytes >= 256`) into 2 pipelined chunks (`chunk` in {0, 1}),
/// each split into 4 equal quarter-slices (8 equal 16B-aligned eighth-slices).
/// Matches `roce_gather.cu` `rsag_exec`: k0 = ceil(K/2) >= floor(K/2) = k1 so f32->bf16 in==out never aliases.
pub fn rsagChunk(nbytes: usize, chunk: usize) RsagChunk {
    const k_tot = nbytes / 128;
    const k0 = (k_tot + 1) / 2;
    const k1 = k_tot - k0;
    const k = if (chunk == 0) k0 else k1;
    const half = k * 16;
    const quarter = half * 2;
    const bytes = quarter * 4;
    const base = if (chunk == 0) 0 else k0 * 128;
    return .{ .base = base, .half = half, .quarter = quarter, .bytes = bytes };
}

pub const ContigChunk = struct { quarter_bytes: usize, off: usize, len: usize, half: usize };

/// Partition one contiguous quarter/shard (`q_bytes >= 64`, `q_bytes % 32 == 0`) into 2 pipelined chunks
/// (`chunk` in {0, 1}), each split into two 16B-aligned halves for CW/CCW hop-2 ring relay overlap.
/// Used by decoupled RS-only (`q_bytes = nbytes / 4`) and AG-only (`q_bytes = shard_bytes`).
pub fn contigChunk(q_bytes: usize, chunk: usize) ContigChunk {
    const k_tot = q_bytes / 32;
    const k0 = (k_tot + 1) / 2;
    const k1 = k_tot - k0;
    const k = if (chunk == 0) k0 else k1;
    const half = k * 16;
    const len = half * 2;
    const off = if (chunk == 0) 0 else k0 * 32;
    return .{ .quarter_bytes = q_bytes, .off = off, .len = len, .half = half };
}

/// Effective stripe count for a collective of `nbytes`: single stripe for <= 16 KiB, full `stripes` above.
pub fn effectiveStripes(stripes: u32, nbytes: usize) u32 {
    if (stripes > 1 and nbytes <= single_stripe_max) return 1;
    return stripes;
}

/// A rank's peers in rank order, without itself: rank `peer` is this rank's peer number `peerIndex`.
pub fn peerIndex(rank: usize, peer: usize) usize {
    return if (peer < rank) peer else peer - 1;
}

/// The rank behind peer number `p` of `rank` (the inverse of peerIndex).
pub fn senderOf(rank: usize, p: usize) usize {
    return if (p < rank) p else p + 1;
}

/// The first rank `rank` cannot reach on a fabric described by `reaches`, or null; `Gather.probe` proves it by RDMA.
pub fn firstUnreachable(rank: usize, world: usize, ctx: anytype, reaches: *const fn (@TypeOf(ctx), usize, usize) bool) ?usize {
    for (0..world) |peer| if (peer != rank and !reaches(ctx, rank, peer)) return peer;
    return null;
}

/// The region, the same on every rank; at world 2 (one peer) every offset is the two-rank layout's, byte for byte.
pub const Layout = struct {
    slot_bytes: usize,
    peers: usize,
    recv: usize, // recv[slot][peer][slot_bytes]: each peer's shard, written by that peer's NIC
    flags: usize, // flags[slot][peer][stripe]: the sequence a peer's NIC writes after that stripe
    send: usize, // send[slot][slot_bytes]: this rank's shard, staged for its NICs
    ctrl: usize, // the doorbell, sizes, error words and the connect probe's tokens
    mbox_tx: usize, // host-only control mailbox TX ring: [mbox_slots][mbox_slot_bytes]
    mbox_rx: usize, // host-only control mailbox RX ring: [mbox_slots][mbox_slot_bytes]
    mbox_ack: usize, // host-only control mailbox per-rank ACK cachelines: [max_world][flag_stride]
    rsag_flags: usize, // 4-rank RS+AG per-(slot, chunk, kind) 128B flag cachelines (0 bytes when world != 4)
    total: usize,

    pub fn of(max_bytes: usize, world: usize) Layout {
        const peers = world - 1;
        const s = std.mem.alignForward(usize, max_bytes, 4096);
        const flags = slots * peers * s;
        const send = flags + slots * peers * verbs.max_hcas * flag_stride;
        const ctrl = send + slots * s;
        const mbox_tx = ctrl + ctrl_bytes;
        const mbox_rx = mbox_tx + mbox_slots * mbox_slot_bytes;
        const mbox_ack = mbox_rx + mbox_slots * mbox_slot_bytes;
        const rsag_flags = mbox_ack + max_world * flag_stride;
        const rsag_extra: usize = if (world == 4) rsag_flags_bytes else 0;
        return .{
            .slot_bytes = s,
            .peers = peers,
            .recv = 0,
            .flags = flags,
            .send = send,
            .ctrl = ctrl,
            .mbox_tx = mbox_tx,
            .mbox_rx = mbox_rx,
            .mbox_ack = mbox_ack,
            .rsag_flags = rsag_flags,
            .total = rsag_flags + rsag_extra,
        };
    }

    /// Where peer number `p`'s shard of slot `slot` lands.
    pub fn recvAt(l: Layout, slot: usize, p: usize) usize {
        return l.recv + (slot * l.peers + p) * l.slot_bytes;
    }

    /// Where peer number `p`'s flag for stripe `s` of slot `slot` lands (`stripes` a peer: the kernel's stride).
    pub fn flagAt(l: Layout, slot: usize, p: usize, s: usize, stripes: usize) usize {
        return l.flags + ((slot * l.peers + p) * stripes + s) * flag_stride;
    }

    /// Where RS+AG flag `(slot, chunk, kind)` lands (isolated 128B cacheline, world == 4 only).
    pub fn rsagFlagAt(l: Layout, slot: usize, chunk: usize, kind: usize) usize {
        return l.rsag_flags + ((slot * rsag_chunks + chunk) * rsag_flags_per_chunk + kind) * flag_stride;
    }

    pub fn mboxTxAt(l: Layout, slot: usize) usize {
        return l.mbox_tx + slot * mbox_slot_bytes;
    }

    pub fn mboxRxAt(l: Layout, slot: usize) usize {
        return l.mbox_rx + slot * mbox_slot_bytes;
    }

    pub fn mboxAckAt(l: Layout, rank: usize) usize {
        return l.mbox_ack + rank * flag_stride;
    }
};
// ctrl words (64 of them in ctrl_bytes bytes)
pub const c_seq = 0;
pub const c_nbytes = 1; // + slot (slots = 4 -> words 1..4)
pub const c_error = 5;
pub const c_hca = 6;
pub const c_peer = 7; // the rank whose stripe a timed-out wait missed
pub const c_probe = 8; // + peer * verbs.max_hcas + stripe: the connect probe's token (rank + 1) from that peer's stripe
pub const c_rsag_seq = 36; // + slot (words 36..39)
pub const c_rsag_gen = 40; // + slot (words 40..43)
pub const c_rsag_p1_1 = 44; // + slot (words 44..47): (rgen << 2) | slot
pub const c_rsag_p2_0 = 48; // + slot (words 48..51)
pub const c_rsag_p2_1 = 52; // + slot (words 52..55)

comptime {
    std.debug.assert(c_nbytes + slots <= c_error);
    std.debug.assert(c_probe + (max_world - 1) * verbs.max_hcas <= c_rsag_seq);
    std.debug.assert(c_rsag_p2_1 + slots <= ctrl_bytes / 4);
}

test "RoCE gather: a mesh reaches every rank, a ring of four leaves the far rank out, two on a cable are neighbours" {
    const Fabric = struct {
        fn ring(world: usize, rank: usize, peer: usize) bool {
            return (peer + 1) % world == rank or (rank + 1) % world == peer;
        }
        fn mesh(_: usize, _: usize, _: usize) bool {
            return true;
        }
    };
    for (0..4) |r| try std.testing.expectEqual(@as(?usize, null), firstUnreachable(r, 4, @as(usize, 4), &Fabric.mesh));
    try std.testing.expectEqual(@as(?usize, 2), firstUnreachable(0, 4, @as(usize, 4), &Fabric.ring));
    try std.testing.expectEqual(@as(?usize, 3), firstUnreachable(1, 4, @as(usize, 4), &Fabric.ring));
    try std.testing.expectEqual(@as(?usize, 0), firstUnreachable(2, 4, @as(usize, 4), &Fabric.ring));
    for (0..2) |r| try std.testing.expectEqual(@as(?usize, null), firstUnreachable(r, 2, @as(usize, 2), &Fabric.ring));
}
