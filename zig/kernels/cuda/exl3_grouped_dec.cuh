// The mcg decode projection (tf_exl3_grouped_dec_1): grouped_body's programs, sums and k order at 64 columns a block, a
// 3-bit tile read through a per-warp cp.async ring. Inkling 2 Small's 2.55 bpw experts (MiaAI-Lab, Apache-2.0).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "common/cp_async.cuh"
#include "exl3_grouped.cuh"

namespace tf_exl3 {

constexpr int DEC_NT = 4, DEC_W = 4, DEC_STAGES = 3;   // 64 columns, 4 warps, k tiles in flight a warp (ring)
constexpr int DEC_RING_K2 = 8;                         // widest width that takes the ring: 4 bits (128-byte tiles)

// warp_tiles' sums from a ring of DEC_STAGES k tiles a warp: NT tiles of a k row are one contiguous run of NT * TW
// words, copied as 16-byte pieces, so the lanes read whole sectors and the next tiles load while this one decodes.
template <int CB, int K2, int NT>
__device__ __forceinline__ void warp_tiles_ring(const uint32_t* T, int ntiles, int kt0, int nkt, int nt0,
                                                const half* (&x0)[1], const half* (&x1)[1], const int (&r0)[1],
                                                const int (&r1)[1], int lane, float (&acc)[1][NT][2][4],
                                                uint32_t* ring) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), SW = NT * TW, PIECES = SW / 4;
    const bool ok0 = r0[0] >= 0, ok1 = r1[0] >= 0;
    const size_t kstride = (size_t)ntiles * TW;
    const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;
    int word, offset;
    lane_start<K2>(lane, word, offset);
    auto issue = [&](int i) {
        if (i < nkt) {
            const uint32_t* src = tb + (size_t)i * kstride;
            uint32_t* dst = ring + (i % DEC_STAGES) * SW;
#pragma unroll
            for (int q = lane; q < PIECES; q += 32) tf_common::cp16z(dst + 4 * q, src + 4 * q, true);
        }
        tf_common::cp_commit();
    };
#pragma unroll
    for (int st = 0; st < DEC_STAGES - 1; ++st) issue(st);
    for (int i = 0; i < nkt; ++i) {
        tf_common::cp_wait<DEC_STAGES - 2>();
        __syncwarp();   // every lane's pieces of tile i landed, and tile i - 1's slot is read
        issue(i + DEC_STAGES - 1);
        const uint32_t* st = ring + (i % DEC_STAGES) * SW;
        const int k = (kt0 + i) * 16;
        uint32_t a[1][4];
        a[0][0] = ok0 ? *reinterpret_cast<const uint32_t*>(x0[0] + k) : 0u;
        a[0][1] = ok1 ? *reinterpret_cast<const uint32_t*>(x1[0] + k) : 0u;
        a[0][2] = ok0 ? *reinterpret_cast<const uint32_t*>(x0[0] + k + 8) : 0u;
        a[0][3] = ok1 ? *reinterpret_cast<const uint32_t*>(x1[0] + k + 8) : 0u;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t w[LW];
#pragma unroll
            for (int l = 0; l < LW; ++l) w[l] = st[j * TW + (word + l) % TW];
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w, lane, b0, b1);
            mma16816(acc[0][j][0], a[0], b0);
            mma16816(acc[0][j][1], a[0], b1);
        }
    }
    tf_common::cp_wait<0>();
}

// grouped_body<CB, DEC_NT, DEC_W, LOAD, 1> with the shared sums and the rings in one buffer: the same programs, k order
// and fp32 sums, so the same z as tf_exl3_grouped_1 (64 columns a block: grid y n / 64).
// SHARED_IN: gate and up share one rotated input per row (x0[r / slots]), eliminating 16x rot_in traffic.
template <int CB, int LOAD, bool SHARED_IN = false>
__device__ __forceinline__ void dec_body(const GroupedArgs a, int u, int nblock, int zz, int parity_mode = 0) {
    constexpr int NT = DEC_NT, W = DEC_W, M = 16;
    if (u >= a.ucount[0]) return;
    const int TILES = (a.maxm + M - 1) / M;
    const int mtile = zz % TILES;
    const int split = (zz / TILES) % a.sk;
    const int mat = zz / TILES / a.sk;
    const half* X = SHARED_IN ? a.x0 : (mat ? a.x1 : a.x0);
    const int e = a.standard ? a.uids[3 * u] : a.uids[u];
    if (a.standard && e == a.skip) return;
    const int nt0 = nblock * NT;
    const int e_n = (a.mats == 2) ? parity_width(a.n, e, parity_mode) : a.n;
    if (nt0 >= (e_n >> 4)) return;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int k2 = mat ? a.k2_1[e] : a.k2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (e_n >> 4);

    constexpr int RING = DEC_STAGES * NT * tile_words<DEC_RING_K2>();   // words a warp
    constexpr int RED = W * M * NT * 16;                                // floats
    __shared__ __align__(16) uint32_t sh[W * RING > RED ? W * RING : RED];
    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int m = mtile * M + threadIdx.x;
        const int count = a.standard ? a.uids[3 * u + 2] : a.maxm;
        const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
        const int code = m < count ? a.members[first + m] : -1;
        rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0[1] = {rows_sh[g]}, r1[1] = {rows_sh[g + 8]};
    const int xr0 = r0[0] < 0 ? 0 : (SHARED_IN ? r0[0] / a.slots : r0[0]);
    const int xr1 = r1[0] < 0 ? 0 : (SHARED_IN ? r1[0] / a.slots : r1[0]);
    const half* x0[1] = {X + (size_t)xr0 * a.k + 2 * t};
    const half* x1[1] = {X + (size_t)xr1 * a.k + 2 * t};
    const int e_k = (a.mats == 1) ? parity_width(a.k, e, parity_mode) : a.k;
    const int per_warp = (e_k >> 4) / a.sk / W;
    const int kt0 = split * (per_warp * W) + warp * per_warp;

    float acc[1][NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[0][i][h][c] = 0.f;

    switch (k2) {
        case 4:
            warp_tiles_ring<CB, 4, NT>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, acc, sh + warp * RING);
            break;
        case 6:
            warp_tiles_ring<CB, 6, NT>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, acc, sh + warp * RING);
            break;
        case 8:
            warp_tiles_ring<CB, 8, NT>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, acc, sh + warp * RING);
            break;
#define TF_EXL3D_CASE(K2_)                                                                               \
    case K2_:                                                                                            \
        warp_tiles<CB, K2_, NT, LOAD, 1>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, acc);     \
        break;
        TF_EXL3D_CASE(2)
        TF_EXL3D_CASE(3)
        TF_EXL3D_CASE(5)
        TF_EXL3D_CASE(7)
        TF_EXL3D_CASE(9)
        TF_EXL3D_CASE(10)
        TF_EXL3D_CASE(11)
        TF_EXL3D_CASE(12)
        TF_EXL3D_CASE(13)
        TF_EXL3D_CASE(14)
        TF_EXL3D_CASE(15)
        TF_EXL3D_CASE(16)
#undef TF_EXL3D_CASE
        default:
            __trap();
    }

    __syncthreads();   // the rings become the warps' sums
    float (*red)[M][NT * 16] = reinterpret_cast<float (*)[M][NT * 16]>(sh);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[0][i][h][0];
            red[warp][g][col + 1] = acc[0][i][h][1];
            red[warp][g + 8][col] = acc[0][i][h][2];
            red[warp][g + 8][col + 1] = acc[0][i][h][3];
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + col] = s;
    }
}

// Ring-only cp.async decode for uniform 2/3/4-bit (k2 in {4, 6, 8}) layers: avoids compiling warp_tiles (AHEAD)
// fallback paths into the same entry point, dropping register pressure (72-74 regs, 0 spills on sm_121).
// W=8 with W8_SPLIT2_TREE=true computes (((w0+w1)+w2)+w3) + (((w4+w5)+w6)+w7) in one CTA with sk=1, matching
// stock W=4 g_sk=2 bit-for-bit (0-ULP) across all row counts (eliminating the r=1 vs r>=2 g_sk parity split).
template <int CB, int K2, int NT, int STAGES>
__device__ __forceinline__ void warp_tiles_ring_fast(const uint32_t* T, int ntiles, int nkt,
                                                     const half* p0, const half* p1,
                                                     int lane, float (&acc)[1][NT][2][4],
                                                     uint32_t* ring) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), SW = NT * TW, PIECES = SW / 4;
    const int kstride = ntiles * TW;
    int word, offset;
    lane_start<K2>(lane, word, offset);
    auto issue = [&](int i) {
        if (i < nkt) {
            const uint32_t* src = T + (size_t)i * (size_t)kstride;
            uint32_t* dst = ring + (i % STAGES) * SW;
#pragma unroll
            for (int q = lane; q < PIECES; q += 32) tf_common::cp16(dst + 4 * q, src + 4 * q);
        }
        tf_common::cp_commit();
    };
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) issue(st);
    for (int i = 0; i < nkt; ++i) {
        tf_common::cp_wait<STAGES - 2>();
        __syncwarp();
        issue(i + STAGES - 1);
        const uint32_t* st = ring + (i % STAGES) * SW;
        const int k = i * 16;
        uint32_t a[4];
        a[0] = p0 ? *reinterpret_cast<const uint32_t*>(p0 + k) : 0u;
        a[1] = p1 ? *reinterpret_cast<const uint32_t*>(p1 + k) : 0u;
        a[2] = p0 ? *reinterpret_cast<const uint32_t*>(p0 + k + 8) : 0u;
        a[3] = p1 ? *reinterpret_cast<const uint32_t*>(p1 + k + 8) : 0u;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t w[LW];
#pragma unroll
            for (int l = 0; l < LW; ++l) w[l] = st[j * TW + (word + l) % TW];
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w, lane, b0, b1);
            mma16816(acc[0][j][0], a, b0);
            mma16816(acc[0][j][1], a, b1);
        }
    }
    tf_common::cp_wait<0>();
}

// PROJ_KIND: 1 = gate/up (N varies by parity, K fixed), 2 = down (K varies by parity, N fixed).
template <int CB, int NT, int W, int STAGES, int PASSES, bool SHARED_IN, bool W8_SPLIT2_TREE = false, int PROJ_KIND = 1>
__device__ __forceinline__ void dec_body_ring(const GroupedArgs a, int u, int nblock, int zz, int parity_mode = 0) {
    constexpr int M = 16;
    if (u >= a.ucount[0]) return;
    const int TILES = (a.maxm + M - 1) / M;
    const int mtile = zz % TILES;
    const int split0 = (zz / TILES) % a.sk;
    const int mat0 = zz / TILES / a.sk;
    const half* X = SHARED_IN ? a.x0 : (mat0 ? a.x1 : a.x0);
    const int e = a.standard ? a.uids[3 * u] : a.uids[u];
    if (a.standard && e == a.skip) return;
    const int nt0_init = nblock * NT;
    const int e_n = (PROJ_KIND == 1) ? parity_width(a.n, e, parity_mode) : a.n;
    if constexpr (PROJ_KIND == 1) {
        if (nt0_init >= (e_n >> 4)) return;
    }
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(mat0 ? a.tp1[e] : a.tp0[e]);
    const int k2 = mat0 ? a.k2_1[e] : a.k2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (e_n >> 4);

    constexpr int RING = STAGES * NT * tile_words<DEC_RING_K2>();
    constexpr int PN = NT / PASSES;
    constexpr int RED = W * M * PN * 16;
    __shared__ __align__(16) uint32_t sh[W * RING > RED ? W * RING : RED];
    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int m = mtile * M + threadIdx.x;
        const int count = a.standard ? a.uids[3 * u + 2] : a.maxm;
        const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
        const int code = m < count ? a.members[first + m] : -1;
        rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const int e_k = (PROJ_KIND == 2) ? parity_width(a.k, e, parity_mode) : a.k;
    const int per_warp = (e_k >> 4) / a.sk / W;
    const int kt0 = split0 * (per_warp * W) + warp * per_warp;
    const half* p0 = r0 < 0 ? nullptr : X + (size_t)(SHARED_IN ? r0 / a.slots : r0) * a.k + kt0 * 16 + 2 * t;
    const half* p1 = r1 < 0 ? nullptr : X + (size_t)(SHARED_IN ? r1 / a.slots : r1) * a.k + kt0 * 16 + 2 * t;

    float acc[1][NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[0][i][h][c] = 0.f;

    switch (k2) {
        case 4:
            warp_tiles_ring_fast<CB, 4, NT, STAGES>(T0 + ((size_t)kt0 * NTILES + nt0_init) * tile_words<4>(), NTILES, per_warp, p0, p1, lane, acc, sh + warp * RING);
            break;
        case 6:
            warp_tiles_ring_fast<CB, 6, NT, STAGES>(T0 + ((size_t)kt0 * NTILES + nt0_init) * tile_words<6>(), NTILES, per_warp, p0, p1, lane, acc, sh + warp * RING);
            break;
        case 8:
            warp_tiles_ring_fast<CB, 8, NT, STAGES>(T0 + ((size_t)kt0 * NTILES + nt0_init) * tile_words<8>(), NTILES, per_warp, p0, p1, lane, acc, sh + warp * RING);
            break;
        default:
            __trap();
    }

    const int split = (zz / TILES) % a.sk;
    const int mat = zz / TILES / a.sk;
    const int nt0 = nblock * NT;
    float (*red)[M][PN * 16] = reinterpret_cast<float (*)[M][PN * 16]>(sh);
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        __syncthreads();
#pragma unroll
        for (int ii = 0; ii < PN; ++ii) {
            const int i = pass * PN + ii;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = ii * 16 + h * 8 + 2 * t;
                red[warp][g][col] = acc[0][i][h][0];
                red[warp][g][col + 1] = acc[0][i][h][1];
                red[warp][g + 8][col] = acc[0][i][h][2];
                red[warp][g + 8][col + 1] = acc[0][i][h][3];
            }
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < M * PN * 16; idx += W * 32) {
            const int row = idx / (PN * 16), col = idx % (PN * 16);
            const int r = rows_sh[row];
            if (r < 0) continue;
            float s;
            if constexpr (W == 8 && W8_SPLIT2_TREE) {
                float s0 = red[0][row][col];
                s0 += red[1][row][col];
                s0 += red[2][row][col];
                s0 += red[3][row][col];
                float s1 = red[4][row][col];
                s1 += red[5][row][col];
                s1 += red[6][row][col];
                s1 += red[7][row][col];
                s = s0 + s1;
            } else {
                s = red[0][row][col];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][row][col];
            }
            a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + (nt0 + pass * PN) * 16 + col] = s;
        }
    }
}

}  // namespace tf_exl3
