// TF_INKLING2_EXL3_PROMPT_MXFP8 (sm_120a / sm_121a): EXL3 mcg prompt gate/up & down on Blackwell native MXFP8 m16n8k32
// block-scaled MMA with 256-thread / 2-CTA-per-SM persistent M-loop (BM_STEP=80, NBF=5, NSUB sub-tiles per CTA).
// Hadamard-rotated FP16 inputs are quantized once per row to E4M3 (in perm16 order matching decode_tile_p's K-stride)
// with a single per-row UE8M0 scale; MCG weights decode to FP16 in registers, pack via cvt.rn.satfinite.e4m3x2.f16x2
// (sa=127, scale 1.0), and issue 1x m16n8k32 per 2x FP16 m16n8k16 MMAs in exact K-order (0-ULP vs stock TPM=64).
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "../common/cp_async.cuh"
#include "../common/qmm_frag.cuh"
#include "../exl3_decode.cuh"

namespace tf_exl3_mxfp8 {

using tf_exl3::CB_MCG;
using tf_exl3::decode_lane;
using tf_exl3::fwht128;
using tf_exl3::HAD_SCALE;
using tf_exl3::lane_words;
using tf_exl3::load_lane_words;
using tf_exl3::tile_words;

constexpr int PERSIST_NBF = 5;
constexpr int PERSIST_BM_STEP = PERSIST_NBF * 16;  // 80 rows per M-step (256t / 2 CTAs/SM, 0 B spills)

__device__ __forceinline__ void mma_mxfp8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa,
                                          uint32_t sb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#else
    (void)d;
    (void)a;
    (void)b;
    (void)sa;
    (void)sb;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t pack4(uint32_t h01, uint32_t h23) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(h01));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(h23));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    (void)h01;
    (void)h23;
    __trap();
    return 0u;
#endif
}

template <int K2>
__device__ __forceinline__ void decode_tile_p_hoisted(const uint32_t* tile, int lword, int loff, uint32_t& out0,
                                                      uint32_t& out1) {
    uint32_t w[lane_words<K2>()];
#pragma unroll
    for (int i = 0; i < lane_words<K2>(); ++i) w[i] = tile[(lword + i) % tile_words<K2>()];
    const uint32_t c = lane_words<K2>() > 2 ? w[lane_words<K2>() > 2 ? 2 : 0] : 0u;
    const uint32_t hi = __funnelshift_l(w[1], w[0], loff);
    const uint32_t mid = __funnelshift_l(c, w[1], loff);
    const uint32_t lo = c << loff;
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        s[j] = tf_exl3::window16(hi, mid, lo, tf_exl3::stream_end<K2>(j) - tf_exl3::stream_end<K2>(0));
    const uint32_t b00 = tf_exl3::decode2<CB_MCG>(s[0], s[1]);
    const uint32_t b01 = tf_exl3::decode2<CB_MCG>(s[2], s[3]);
    const uint32_t b10 = tf_exl3::decode2<CB_MCG>(s[4], s[5]);
    const uint32_t b11 = tf_exl3::decode2<CB_MCG>(s[6], s[7]);
    out0 = pack4(b00, b01);
    out1 = pack4(b10, b11);
}

template <int K2, int NBF_MAX = PERSIST_NBF>
constexpr int stage_bytes() {
    constexpr int TBK = 32, TXS = TBK + 16;
    constexpr int W_WORDS = 16 * 2 * tile_words<K2>();
    return ((NBF_MAX * 16 * TXS + W_WORDS * 4) + 15) & ~15;
}

template <int K2, int NBF_MAX = PERSIST_NBF>
constexpr int smem_bytes() {
    constexpr int TSTAGES = 3, TPH = 16;
    constexpr int ST = TSTAGES * stage_bytes<K2, NBF_MAX>();
    constexpr int EP = 2 * TPH * 132 * 4;
    return ST > EP ? ST : EP;
}

template <int K2, int NBF_MAX = PERSIST_NBF>
constexpr int down_smem_bytes() {
    constexpr int TSTAGES = 3, TPH = 16;
    constexpr int ST = TSTAGES * stage_bytes<K2, NBF_MAX>();
    constexpr int EP = TPH * 260 * 4;  // 16 rows x (256 + 4) floats = 16,640 B
    return ST > EP ? ST : EP;
}

template <int K2, int NBF_STEP, int NBF_MAX, bool HOIST_AB, bool OUT_FP8 = false>
__device__ __forceinline__ void gu_tile(
    const uint8_t* __restrict__ Xq, const uint32_t* __restrict__ T0, const uint32_t* __restrict__ T1,
    const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
    void* __restrict__ xd, uint8_t* __restrict__ xd_sc, int K, int N, int xdiv, int e, int cb, int tile_cnt,
    float gate_cap, float up_cap, uint8_t* smem, const int* rows_sh, const uint8_t* sc_sh) {
    constexpr int TNW = 8, TMT = 2, TNB = 2 * NBF_STEP, TPH = 16, TBK = 32, TSTAGES = 3;
    constexpr int TW = tile_words<K2>(), PIECES = TW / 4;
    constexpr int TXS = TBK + 16;  // 48B per row (16B aligned, bank-conflict free)
    constexpr int STAGE_A = stage_bytes<K2, NBF_MAX>();
    constexpr int W_OFF = NBF_MAX * 16 * TXS;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int mat = (warp * TMT) >> 3;
    const int chunks = K / TBK, NTILES = N >> 4;
    int lword, loff;
    tf_exl3::lane_start<K2>(lane, lword, loff);

    float acc[TMT][TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    auto load = [&](int chunk) {
        uint8_t* dst = smem + (chunk % TSTAGES) * STAGE_A;
        const int k0 = chunk * TBK;
        for (int idx = threadIdx.x; idx < NBF_STEP * 16 * 2; idx += 256) {
            const int i = idx >> 1, j = idx & 1;
            const int r = rows_sh[i];
            const uint8_t* src = Xq + static_cast<size_t>(r < 0 ? 0 : (r / xdiv)) * K + k0 + j * 16;
            tf_common::cp16z(dst + i * TXS + j * 16, src, r >= 0);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + W_OFF);
        for (int idx = threadIdx.x; idx < 16 * 2 * PIECES; idx += 256) {
            const int q = idx / (2 * PIECES), kk = (idx / PIECES) & 1, part = idx % PIECES;
            const int wm = q >> 3, nt = cb * 8 + (q & 7);
            const uint32_t* src = (wm ? T1 : T0) + ((static_cast<size_t>(chunk) * 2 + kk) * NTILES + nt) * TW + part * 4;
            tf_common::cp16z(wdst + (q * 2 + kk) * TW + part * 4, src, true);
        }
    };
#pragma unroll
    for (int c = 0; c < TSTAGES - 1; ++c) {
        if (c < chunks) load(c);
        tf_common::cp_commit();
    }
    for (int c = 0; c < chunks; ++c) {
        tf_common::cp_wait<TSTAGES - 2>();
        __syncthreads();
        if (c + TSTAGES - 1 < chunks) load(c + TSTAGES - 1);
        tf_common::cp_commit();
        const uint8_t* base = smem + (c % TSTAGES) * STAGE_A;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + W_OFF);
        if constexpr (NBF_MAX == 4) {
            uint32_t bl[NBF_STEP][2], bh[NBF_STEP][2], sbl[NBF_STEP], sbh[NBF_STEP];
#pragma unroll
            for (int jb = 0; jb < NBF_STEP; ++jb) {
                uint32_t r[4];
                const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                qmm_frag::ldmatrix4(r, base + row * TXS + ((lane >> 3) & 1) * 16);
                bl[jb][0] = r[0];
                bl[jb][1] = r[1];
                bh[jb][0] = r[2];
                bh[jb][1] = r[3];
                sbl[jb] = static_cast<uint32_t>(sc_sh[jb * 16 + g]);
                sbh[jb] = static_cast<uint32_t>(sc_sh[jb * 16 + 8 + g]);
            }
#pragma unroll
            for (int i = 0; i < TMT; ++i) {
                uint32_t a[4];
                decode_tile_p_hoisted<K2>(ws + ((warp * TMT + i) * 2 + 0) * TW, lword, loff, a[0], a[1]);
                decode_tile_p_hoisted<K2>(ws + ((warp * TMT + i) * 2 + 1) * TW, lword, loff, a[2], a[3]);
#pragma unroll
                for (int jb = 0; jb < NBF_STEP; ++jb) {
                    mma_mxfp8(acc[i][2 * jb], a, bl[jb], 127u, sbl[jb]);
                    mma_mxfp8(acc[i][2 * jb + 1], a, bh[jb], 127u, sbh[jb]);
                }
            }
        } else if constexpr (HOIST_AB) {
            uint32_t a0[4], a1[4];
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 0) * 2 + 0) * TW, lword, loff, a0[0], a0[1]);
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 0) * 2 + 1) * TW, lword, loff, a0[2], a0[3]);
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 1) * 2 + 0) * TW, lword, loff, a1[0], a1[1]);
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 1) * 2 + 1) * TW, lword, loff, a1[2], a1[3]);
#pragma unroll
            for (int jb = 0; jb < NBF_STEP; ++jb) {
                uint32_t r[4];
                const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                qmm_frag::ldmatrix4(r, base + row * TXS + ((lane >> 3) & 1) * 16);
                const uint32_t bl[2] = {r[0], r[1]};
                const uint32_t bh[2] = {r[2], r[3]};
                const uint32_t sbl = static_cast<uint32_t>(sc_sh[jb * 16 + g]);
                const uint32_t sbh = static_cast<uint32_t>(sc_sh[jb * 16 + 8 + g]);
                mma_mxfp8(acc[0][2 * jb], a0, bl, 127u, sbl);
                mma_mxfp8(acc[0][2 * jb + 1], a0, bh, 127u, sbh);
                mma_mxfp8(acc[1][2 * jb], a1, bl, 127u, sbl);
                mma_mxfp8(acc[1][2 * jb + 1], a1, bh, 127u, sbh);
            }
        } else {
#pragma unroll
            for (int i = 0; i < TMT; ++i) {
                uint32_t a[4];
                decode_tile_p_hoisted<K2>(ws + ((warp * TMT + i) * 2 + 0) * TW, lword, loff, a[0], a[1]);
                decode_tile_p_hoisted<K2>(ws + ((warp * TMT + i) * 2 + 1) * TW, lword, loff, a[2], a[3]);
#pragma unroll
                for (int jb = 0; jb < NBF_STEP; ++jb) {
                    uint32_t r[4];
                    const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    qmm_frag::ldmatrix4(r, base + row * TXS + ((lane >> 3) & 1) * 16);
                    const uint32_t bl[2] = {r[0], r[1]};
                    const uint32_t bh[2] = {r[2], r[3]};
                    const uint32_t sbl = static_cast<uint32_t>(sc_sh[jb * 16 + g]);
                    const uint32_t sbh = static_cast<uint32_t>(sc_sh[jb * 16 + 8 + g]);
                    mma_mxfp8(acc[i][2 * jb], a, bl, 127u, sbl);
                    mma_mxfp8(acc[i][2 * jb + 1], a, bh, 127u, sbh);
                }
            }
        }
    }
    tf_common::cp_wait<0>();
    __syncthreads();
    float* Eg = reinterpret_cast<float*>(smem);
    const int col0 = ((warp * TMT) & 7) * 16;
    const int n = cb * 128 + 4 * lane;
#pragma unroll
    for (int hf = 0; hf < NBF_STEP; ++hf) {
        if (hf) __syncthreads();
        float* E = Eg + static_cast<size_t>(mat) * TPH * 132;
#pragma unroll
        for (int i = 0; i < TMT; ++i)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int nb = hf * 2 + q;
                const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
                E[static_cast<size_t>(tok) * 132 + col] = acc[i][nb][0];
                E[static_cast<size_t>(tok + 1) * 132 + col] = acc[i][nb][1];
                E[static_cast<size_t>(tok) * 132 + col + 8] = acc[i][nb][2];
                E[static_cast<size_t>(tok + 1) * 132 + col + 8] = acc[i][nb][3];
            }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < tile_cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = Eg[static_cast<size_t>(i) * 132 + 4 * lane + j];
                uv[j] = Eg[static_cast<size_t>(TPH + i) * 132 + 4 * lane + j];
            }
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gg = gv[j] * HAD_SCALE * __half2float(svh_g[static_cast<size_t>(e) * N + n + j]);
                const float uu = uv[j] * HAD_SCALE * __half2float(svh_u[static_cast<size_t>(e) * N + n + j]);
                const float gs = __fmul_rn(__fmul_rn(gate_cap, tanhf(gg / gate_cap)), 1.f / __fadd_rn(1.f, expf(-gg)));
                const float act = __fmul_rn(__fmul_rn(gs, up_cap), tanhf(uu / up_cap));
                v[j] = __fmul_rn(act, __half2float(suh_d[static_cast<size_t>(e) * N + n + j]));
            }
            fwht128(v, lane);
            if constexpr (OUT_FP8) {
                float vals[4];
                float amax = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    vals[j] = v[j] * HAD_SCALE;
                    amax = fmaxf(amax, fabsf(vals[j]));
                }
#pragma unroll
                for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                uint32_t ue = 127u;
                float inv = 1.f;
                if (amax > 0.f) {
                    const uint32_t bits = __float_as_uint(amax / 448.0f);
                    int exp = static_cast<int>((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) ? 1 : 0);
                    exp = exp < 1 ? 1 : (exp > 254 ? 254 : exp);
                    ue = static_cast<uint32_t>(exp);
                    inv = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
                }
                if (lane == 0) xd_sc[static_cast<size_t>(p) * (N >> 7) + cb] = static_cast<uint8_t>(ue);
                const __nv_fp8_e4m3 q0(vals[0] * inv), q1(vals[1] * inv), q2(vals[2] * inv), q3(vals[3] * inv);
                const uint32_t lo16 = static_cast<uint32_t>(q0.__x) | (static_cast<uint32_t>(q1.__x) << 8);
                const uint32_t hi16 = static_cast<uint32_t>(q2.__x) | (static_cast<uint32_t>(q3.__x) << 8);
                const int base4 = lane & ~3, gl = lane & 3;
                const int src_even = base4 + (gl >> 1), src_odd = base4 + 2 + (gl >> 1);
                const uint32_t ev_lo = __shfl_sync(0xffffffffu, lo16, src_even);
                const uint32_t ev_hi = __shfl_sync(0xffffffffu, hi16, src_even);
                const uint32_t od_lo = __shfl_sync(0xffffffffu, lo16, src_odd);
                const uint32_t od_hi = __shfl_sync(0xffffffffu, hi16, src_odd);
                const uint32_t packed = ((gl & 1) ? ev_hi : ev_lo) | (((gl & 1) ? od_hi : od_lo) << 16);
                *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(xd) + static_cast<size_t>(p) * N + n) = packed;
            } else {
                half* o = static_cast<half*>(xd) + static_cast<size_t>(p) * N + n;
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
            }
        }
    }
}

template <int K2, bool OUT_FP8 = false>
__device__ __forceinline__ void gu_dispatch(const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc,
                                            const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
                                            const int* __restrict__ items, const int* __restrict__ counts,
                                            const int* __restrict__ members, const half* __restrict__ svh_g,
                                            const half* __restrict__ svh_u, const half* __restrict__ suh_d,
                                            void* __restrict__ xd, uint8_t* __restrict__ xd_sc, int K, int N, int xdiv,
                                            int skip, float gate_cap, float up_cap) {
    constexpr int NBF_MAX = (K2 == 4) ? PERSIST_NBF : 8;
    constexpr int BM_STEP = NBF_MAX * 16;
    constexpr bool HOIST_AB = true;
    __shared__ __align__(16) uint8_t smem[smem_bytes<K2, NBF_MAX>()];
    __shared__ int rows_sh[BM_STEP];
    __shared__ uint8_t sc_sh[BM_STEP];
    __shared__ int meta_sh[4];  // [e, first, cnt, m_base] kept out of live register file during K-loop
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    if (threadIdx.x == 0) {
        meta_sh[0] = items[3 * item];
        meta_sh[1] = items[3 * item + 1];
        meta_sh[2] = items[3 * item + 2];
    }
    __syncthreads();
    if (meta_sh[0] == skip) return;
    // Persistent M-loop across arbitrary item cnt in BM_STEP sub-tiles (80 for K2=4, 128 for K2=6; 0-ULP vs TPM=64).
    for (int m_base = 0; m_base < meta_sh[2]; m_base += BM_STEP) {
        if (m_base > 0) __syncthreads();
        if (threadIdx.x == 0) meta_sh[3] = m_base;
        __syncthreads();
        const int rem = meta_sh[2] - meta_sh[3];
        const int tile_cnt = rem < BM_STEP ? rem : BM_STEP;
        if (threadIdx.x < BM_STEP) {
            const int r = static_cast<int>(threadIdx.x) < tile_cnt ? members[meta_sh[1] + meta_sh[3] + threadIdx.x] : -1;
            rows_sh[threadIdx.x] = r;
            sc_sh[threadIdx.x] = r >= 0 ? Xsc[r / xdiv] : 127u;
        }
        __syncthreads();
        const int e = meta_sh[0];
        const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
        const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);
        const int nblocks = (tile_cnt + 15) >> 4;
        if constexpr (NBF_MAX == 5) {
            switch (nblocks) {
                case 1:
                    gu_tile<K2, 1, 5, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                         e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 2:
                    gu_tile<K2, 2, 5, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                         e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 3:
                    gu_tile<K2, 3, 5, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                         e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 4:
                    gu_tile<K2, 4, 5, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                         e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                default:
                    gu_tile<K2, 5, 5, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                         e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
            }
        } else {
            switch (nblocks) {
                case 1:
                    gu_tile<K2, 1, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                               e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 2:
                    gu_tile<K2, 2, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                               e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 3:
                    gu_tile<K2, 3, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                               e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 4:
                    gu_tile<K2, 4, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                               e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 5:
                    gu_tile<K2, 5, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                               e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 6:
                    gu_tile<K2, 6, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                               e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                case 7:
                    gu_tile<K2, 7, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N, xdiv,
                                                               e, cb, tile_cnt, gate_cap, up_cap, smem, rows_sh, sc_sh);
                    break;
                default:
                    gu_tile<K2, NBF_MAX, NBF_MAX, HOIST_AB, OUT_FP8>(Xq, T0, T1, svh_g, svh_u, suh_d, xd, xd_sc, K, N,
                                                                     xdiv, e, cb, tile_cnt, gate_cap, up_cap, smem,
                                                                     rows_sh, sc_sh);
                    break;
            }
        }
        m_base = meta_sh[3];
    }
}

struct DownFuse {
    unsigned* cnt;
    const float* wts;
    float* out;
    int band, items;
};

constexpr int FUSE_SLOTS = 8;

__device__ __forceinline__ void down_fuse_arrive(const DownFuse& f, const __nv_bfloat16* y, int D, const int* rows_sh,
                                                 int cnt, int cb, int warp, int lane) {
    __threadfence();
    __syncwarp();
    const int j = warp + 8 * lane;
    int row = -1;
    bool done = false;
    if (lane < FUSE_SLOTS && j < cnt) {
        row = rows_sh[j] / FUSE_SLOTS;
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old)
                     : "l"(f.cnt + static_cast<size_t>(row) * (D >> 8) + cb)
                     : "memory");
        done = old == FUSE_SLOTS - 1;
    }
    unsigned todo = __ballot_sync(0xffffffffu, done);
    if (!todo) return;
    __syncwarp();
    __threadfence();
    while (todo) {
        const int l = __ffs(todo) - 1;
        todo &= todo - 1;
        const int r = __shfl_sync(0xffffffffu, row, l);
        const __nv_bfloat16* yr = y + static_cast<size_t>(r) * FUSE_SLOTS * D;
        const float* w = f.wts + static_cast<size_t>(r) * FUSE_SLOTS;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int n = cb * 256 + blk * 128 + 4 * lane;
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int q = 0; q < FUSE_SLOTS; ++q) {
                const float wq = w[q];
                const uint2 u = __ldcg(reinterpret_cast<const uint2*>(yr + static_cast<size_t>(q) * D + n));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                a[0] = fmaf(wq, f0.x, a[0]);
                a[1] = fmaf(wq, f0.y, a[1]);
                a[2] = fmaf(wq, f1.x, a[2]);
                a[3] = fmaf(wq, f1.y, a[3]);
            }
            if (f.band < 0) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(a[0], a[1]);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(a[2], a[3]);
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&b0);
                packed.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(f.out) + static_cast<size_t>(r) * D + n) = packed;
            } else {
                *reinterpret_cast<float4*>(f.out + static_cast<size_t>(r) * D + n) = make_float4(a[0], a[1], a[2], a[3]);
            }
        }
    }
}

template <int K2, int NBF_STEP, bool OUT_FP8 = false>
__device__ __forceinline__ void dn_tile(const uint8_t* __restrict__ Xq, const uint32_t* __restrict__ T0,
                                        const int* rows_sh, int tile_cnt, int e, int K, int D, int cb,
                                        const half* __restrict__ svh_d, void* __restrict__ y, half* const* y_sc_sh,
                                        int y_stride, int y_cb, uint8_t* smem, const uint8_t (*sc_sh)[16]) {
    constexpr int TNW = 8, TMT = 2, TNB = 2 * NBF_STEP, TPH = 16, TBK = 32, TSTAGES = 3;
    constexpr int TW = tile_words<K2>(), PIECES = TW / 4;
    constexpr int TXS = TBK + 16;
    constexpr int STAGE_A = stage_bytes<K2, PERSIST_NBF>();
    constexpr int W_OFF = PERSIST_BM_STEP * TXS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int chunks = K / TBK, NTILES = D >> 4;
    int lword, loff;
    tf_exl3::lane_start<K2>(lane, lword, loff);

    float acc[TMT][TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    auto load = [&](int chunk) {
        uint8_t* dst = smem + (chunk % TSTAGES) * STAGE_A;
        const int k0 = chunk * TBK;
        for (int idx = threadIdx.x; idx < NBF_STEP * 16 * 2; idx += 256) {
            const int i = idx >> 1, j = idx & 1;
            const int r = rows_sh[i];
            const uint8_t* src = Xq + static_cast<size_t>(r < 0 ? 0 : r) * K + k0 + j * 16;
            tf_common::cp16z(dst + i * TXS + j * 16, src, r >= 0);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + W_OFF);
        for (int idx = threadIdx.x; idx < 16 * 2 * PIECES; idx += 256) {
            const int q = idx / (2 * PIECES), kk = (idx / PIECES) & 1, part = idx % PIECES;
            const int nt = cb * 16 + q;
            const uint32_t* src = T0 + ((static_cast<size_t>(chunk) * 2 + kk) * NTILES + nt) * TW + part * 4;
            tf_common::cp16z(wdst + (q * 2 + kk) * TW + part * 4, src, true);
        }
    };
#pragma unroll
    for (int c = 0; c < TSTAGES - 1; ++c) {
        if (c < chunks) load(c);
        tf_common::cp_commit();
    }
    for (int c = 0; c < chunks; ++c) {
        tf_common::cp_wait<TSTAGES - 2>();
        __syncthreads();
        if (c + TSTAGES - 1 < chunks) load(c + TSTAGES - 1);
        tf_common::cp_commit();
        const uint8_t* base = smem + (c % TSTAGES) * STAGE_A;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + W_OFF);
        const int sb_idx = c >> 2;  // 1 UE8M0 scale per 128 K-elements (4 chunks of 32)
        if constexpr (NBF_STEP <= 4) {
            uint32_t bl[NBF_STEP][2], bh[NBF_STEP][2], sbl[NBF_STEP], sbh[NBF_STEP];
#pragma unroll
            for (int jb = 0; jb < NBF_STEP; ++jb) {
                uint32_t r[4];
                const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                qmm_frag::ldmatrix4(r, base + row * TXS + ((lane >> 3) & 1) * 16);
                bl[jb][0] = r[0];
                bl[jb][1] = r[1];
                bh[jb][0] = r[2];
                bh[jb][1] = r[3];
                sbl[jb] = static_cast<uint32_t>(sc_sh[jb * 16 + g][sb_idx]);
                sbh[jb] = static_cast<uint32_t>(sc_sh[jb * 16 + 8 + g][sb_idx]);
            }
#pragma unroll
            for (int i = 0; i < TMT; ++i) {
                uint32_t a[4];
                decode_tile_p_hoisted<K2>(ws + ((warp * TMT + i) * 2 + 0) * TW, lword, loff, a[0], a[1]);
                decode_tile_p_hoisted<K2>(ws + ((warp * TMT + i) * 2 + 1) * TW, lword, loff, a[2], a[3]);
#pragma unroll
                for (int jb = 0; jb < NBF_STEP; ++jb) {
                    mma_mxfp8(acc[i][2 * jb], a, bl[jb], 127u, sbl[jb]);
                    mma_mxfp8(acc[i][2 * jb + 1], a, bh[jb], 127u, sbh[jb]);
                }
            }
        } else {
            uint32_t a0[4], a1[4];
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 0) * 2 + 0) * TW, lword, loff, a0[0], a0[1]);
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 0) * 2 + 1) * TW, lword, loff, a0[2], a0[3]);
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 1) * 2 + 0) * TW, lword, loff, a1[0], a1[1]);
            decode_tile_p_hoisted<K2>(ws + ((warp * 2 + 1) * 2 + 1) * TW, lword, loff, a1[2], a1[3]);
#pragma unroll
            for (int jb = 0; jb < NBF_STEP; ++jb) {
                uint32_t r[4];
                const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                qmm_frag::ldmatrix4(r, base + row * TXS + ((lane >> 3) & 1) * 16);
                const uint32_t bl[2] = {r[0], r[1]};
                const uint32_t bh[2] = {r[2], r[3]};
                const uint32_t sbl = static_cast<uint32_t>(sc_sh[jb * 16 + g][sb_idx]);
                const uint32_t sbh = static_cast<uint32_t>(sc_sh[jb * 16 + 8 + g][sb_idx]);
                mma_mxfp8(acc[0][2 * jb], a0, bl, 127u, sbl);
                mma_mxfp8(acc[0][2 * jb + 1], a0, bh, 127u, sbh);
                mma_mxfp8(acc[1][2 * jb], a1, bl, 127u, sbl);
                mma_mxfp8(acc[1][2 * jb + 1], a1, bh, 127u, sbh);
            }
        }
    }
    tf_common::cp_wait<0>();
    __syncthreads();
    float* Ed = reinterpret_cast<float*>(smem);
    const int col0 = warp * TMT * 16;
#pragma unroll
    for (int hf = 0; hf < NBF_STEP; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int i = 0; i < TMT; ++i)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int nb = hf * 2 + q;
                const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
                Ed[static_cast<size_t>(tok) * 260 + col] = acc[i][nb][0];
                Ed[static_cast<size_t>(tok + 1) * 260 + col] = acc[i][nb][1];
                Ed[static_cast<size_t>(tok) * 260 + col + 8] = acc[i][nb][2];
                Ed[static_cast<size_t>(tok + 1) * 260 + col + 8] = acc[i][nb][3];
            }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < tile_cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                const int yn = y_cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[static_cast<size_t>(i) * 260 + blk * 128 + 4 * lane + j];
                fwht128(v, lane);
                if constexpr (OUT_FP8) {
                    float amax = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = v[j] * HAD_SCALE * __half2float(svh_d[static_cast<size_t>(e) * D + n + j]);
                        amax = fmaxf(amax, fabsf(v[j]));
                    }
#pragma unroll
                    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                    const half sc_h = __float2half((amax > 0.f) ? fmaxf(amax * (1.0f / 448.0f), 6.103515625e-5f) : 0.f);
                    const float sc_f = __half2float(sc_h);
                    const float inv = (sc_f > 0.f) ? __frcp_rn(sc_f) : 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                    uint16_t lo16, hi16;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo16) : "f"(v[0] * inv), "f"(v[1] * inv));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi16) : "f"(v[2] * inv), "f"(v[3] * inv));
                    const uint32_t packed = static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);
#else
                    const __nv_fp8_e4m3 q0(v[0] * inv), q1(v[1] * inv), q2(v[2] * inv), q3(v[3] * inv);
                    const uint32_t packed = static_cast<uint32_t>(q0.__x) |
                                            (static_cast<uint32_t>(q1.__x) << 8) |
                                            (static_cast<uint32_t>(q2.__x) << 16) |
                                            (static_cast<uint32_t>(q3.__x) << 24);
#endif
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(y) + static_cast<size_t>(p) * y_stride + yn) = packed;
                    if (lane == 0) (*y_sc_sh)[static_cast<size_t>(p) * (y_stride >> 7) + y_cb * 2 + blk] = sc_h;
                } else {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                        v[0] * HAD_SCALE * __half2float(svh_d[static_cast<size_t>(e) * D + n + 0]),
                        v[1] * HAD_SCALE * __half2float(svh_d[static_cast<size_t>(e) * D + n + 1]));
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                        v[2] * HAD_SCALE * __half2float(svh_d[static_cast<size_t>(e) * D + n + 2]),
                        v[3] * HAD_SCALE * __half2float(svh_d[static_cast<size_t>(e) * D + n + 3]));
                    uint2 packed;
                    packed.x = *reinterpret_cast<const uint32_t*>(&b0);
                    packed.y = *reinterpret_cast<const uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(y) + static_cast<size_t>(p) * y_stride + yn) = packed;
                }
            }
        }
    }
}

template <int K2, bool DO_FUSE>
__device__ __forceinline__ void dn_dispatch(const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc,
                                            const uint64_t* __restrict__ Td, const int* __restrict__ items,
                                            const int* __restrict__ counts, const int* __restrict__ members,
                                            const half* __restrict__ svh_d, __nv_bfloat16* __restrict__ y, int K,
                                            int D, int skip, const DownFuse f) {
    __shared__ __align__(16) uint8_t smem[down_smem_bytes<K2, PERSIST_NBF>()];
    __shared__ int rows_sh[PERSIST_BM_STEP];
    __shared__ uint8_t sc_sh[PERSIST_BM_STEP][16];
    const int band = f.band < 0 ? -f.band : f.band;
    const int per = band * f.items, at = static_cast<int>(blockIdx.x) % per;
    const int cb = static_cast<int>(blockIdx.x) / per * band + at % band, item = at / band;
    if (item >= counts[0]) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    const int ng = K >> 7;
    const uint32_t* T0 = e != skip ? reinterpret_cast<const uint32_t*>(Td[e]) : nullptr;
    for (int m_base = 0; m_base < cnt; m_base += PERSIST_BM_STEP) {
        if (m_base > 0) __syncthreads();
        const int rem = cnt - m_base;
        const int tile_cnt = rem < PERSIST_BM_STEP ? rem : PERSIST_BM_STEP;
        if (threadIdx.x < PERSIST_BM_STEP) {
            rows_sh[threadIdx.x] = static_cast<int>(threadIdx.x) < tile_cnt ? members[first + m_base + threadIdx.x] : -1;
        }
        __syncthreads();
        if (e != skip) {
            for (int idx = threadIdx.x; idx < PERSIST_BM_STEP * ng; idx += 256) {
                const int i = idx / ng, g = idx % ng;
                const int r = rows_sh[i];
                sc_sh[i][g] = r >= 0 ? Xsc[static_cast<size_t>(r) * ng + g] : 127u;
            }
            __syncthreads();
            const int nblocks = (tile_cnt + 15) >> 4;
            switch (nblocks) {
                case 1: dn_tile<K2, 1, false>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, nullptr, D, cb, smem, sc_sh); break;
                case 2: dn_tile<K2, 2, false>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, nullptr, D, cb, smem, sc_sh); break;
                case 3: dn_tile<K2, 3, false>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, nullptr, D, cb, smem, sc_sh); break;
                case 4: dn_tile<K2, 4, false>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, nullptr, D, cb, smem, sc_sh); break;
                default: dn_tile<K2, PERSIST_NBF, false>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, nullptr, D, cb, smem, sc_sh); break;
            }
        }
        if constexpr (DO_FUSE) {
            for (int base_j = 0; base_j < tile_cnt; base_j += 64) {
                const int sub_cnt = (tile_cnt - base_j) < 64 ? (tile_cnt - base_j) : 64;
                down_fuse_arrive(f, y, D, rows_sh + base_j, sub_cnt, cb, threadIdx.x >> 5, threadIdx.x & 31);
            }
        }
    }
}

// Band-major persistent M-loop EXL3 down dispatch (Wave 3A 0125): computes `band_cbs` consecutive 256-col
// blocks starting at `cb_start` into compact `y_band[pair, local_cb * 256]` (stride = band_cbs * 256),
// enabling disjoint 9cb + 9cb pipelining inside sc.body with 0 B extra VRAM.
// When OUT_FP8=false: 0-ULP bit-identical to dn_nofuse. When OUT_FP8=true (opt-in TF_INKLING2_MOE_FP8_Y=1):
// writes per-128-col-block E4M3 + FP16 scale, halving y DRAM write+read traffic.
template <int K2, bool OUT_FP8>
__device__ __forceinline__ void dn_band_dispatch(const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc,
                                                 const uint64_t* __restrict__ Td, const int* __restrict__ items,
                                                 const int* __restrict__ counts, const int* __restrict__ members,
                                                 const half* __restrict__ svh_d, void* __restrict__ y,
                                                 half* __restrict__ y_sc, int K, int D, int skip, int cb_start,
                                                 int band_cbs) {
    __shared__ __align__(16) uint8_t smem[down_smem_bytes<K2, PERSIST_NBF>()];
    __shared__ int rows_sh[PERSIST_BM_STEP];
    __shared__ uint8_t sc_sh[PERSIST_BM_STEP][16];
    __shared__ int meta_sh[4];  // [e, first, cnt, m_base] kept out of live register file during K-loop
    __shared__ half* y_sc_sh;
    const int local_cb = static_cast<int>(blockIdx.x) % band_cbs;
    const int item = static_cast<int>(blockIdx.x) / band_cbs;
    if (item >= counts[0]) return;
    if (threadIdx.x == 0) {
        meta_sh[0] = items[3 * item];
        meta_sh[1] = items[3 * item + 1];
        meta_sh[2] = items[3 * item + 2];
        if constexpr (OUT_FP8) y_sc_sh = y_sc;
    }
    __syncthreads();
    if (meta_sh[0] == skip) return;
    const int cb = cb_start + local_cb;
    const int y_stride = band_cbs * 256;
    const int ng = K >> 7;
    for (int m_base = 0; m_base < meta_sh[2]; m_base += PERSIST_BM_STEP) {
        if (m_base > 0) __syncthreads();
        if (threadIdx.x == 0) meta_sh[3] = m_base;
        __syncthreads();
        const int rem = meta_sh[2] - meta_sh[3];
        const int tile_cnt = rem < PERSIST_BM_STEP ? rem : PERSIST_BM_STEP;
        if (threadIdx.x < PERSIST_BM_STEP) {
            rows_sh[threadIdx.x] = static_cast<int>(threadIdx.x) < tile_cnt ? members[meta_sh[1] + meta_sh[3] + threadIdx.x] : -1;
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < PERSIST_BM_STEP * ng; idx += 256) {
            const int i = idx / ng, g = idx % ng;
            const int r = rows_sh[i];
            sc_sh[i][g] = r >= 0 ? Xsc[static_cast<size_t>(r) * ng + g] : 127u;
        }
        __syncthreads();
        const int e = meta_sh[0];
        const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Td[e]);
        const int nblocks = (tile_cnt + 15) >> 4;
        switch (nblocks) {
            case 1: dn_tile<K2, 1, OUT_FP8>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, &y_sc_sh, y_stride, local_cb, smem, sc_sh); break;
            case 2: dn_tile<K2, 2, OUT_FP8>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, &y_sc_sh, y_stride, local_cb, smem, sc_sh); break;
            case 3: dn_tile<K2, 3, OUT_FP8>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, &y_sc_sh, y_stride, local_cb, smem, sc_sh); break;
            case 4: dn_tile<K2, 4, OUT_FP8>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, &y_sc_sh, y_stride, local_cb, smem, sc_sh); break;
            default: dn_tile<K2, PERSIST_NBF, OUT_FP8>(Xq, T0, rows_sh, tile_cnt, e, K, D, cb, svh_d, y, &y_sc_sh, y_stride, local_cb, smem, sc_sh); break;
        }
        m_base = meta_sh[3];
    }
}

}  // namespace tf_exl3_mxfp8

// Per-row UE8M0 quantization of Hadamard-rotated FP16 X[rows, K] -> E4M3 Xq[rows, K] (perm16 order) + Xsc[rows].
extern "C" __global__ void __launch_bounds__(256) tf_exl3_quant_x_row_perm16(
    const half* __restrict__ X, uint8_t* __restrict__ Xq, uint8_t* __restrict__ Xsc, int rows, int K) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const half* xr = X + static_cast<size_t>(r) * K;
    float amax = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(__half2float(xr[i])));
    __shared__ float sm[8];
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        amax = threadIdx.x < 8 ? sm[threadIdx.x] : 0.f;
#pragma unroll
        for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        if (threadIdx.x == 0) sm[0] = amax;
    }
    __syncthreads();
    amax = sm[0];
    uint32_t ue = 127u;
    float inv = 1.f;
    if (amax > 0.f) {
        const uint32_t bits = __float_as_uint(amax / 448.0f);
        int exp = static_cast<int>((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) ? 1 : 0);
        exp = exp < 1 ? 1 : (exp > 254 ? 254 : exp);
        ue = static_cast<uint32_t>(exp);
        inv = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
    }
    if (threadIdx.x == 0) Xsc[r] = static_cast<uint8_t>(ue);
    const int lane = threadIdx.x & 31;
    const int d0 = lane & 15;
    const int src_lane = (lane & 16) + (((d0 >> 1) & 1) << 3) + ((d0 >> 2) << 1) + (d0 & 1);
    uint8_t* dst = Xq + static_cast<size_t>(r) * K;
    for (int base = (threadIdx.x >> 5) * 32; base < K; base += (blockDim.x >> 5) * 32) {
        const __nv_fp8_e4m3 q(__half2float(xr[base + lane]) * inv);
        const uint32_t val = __shfl_sync(0xffffffffu, static_cast<uint32_t>(q.__x), src_lane);
        dst[base + lane] = static_cast<uint8_t>(val);
    }
}

// Fused BF16 x * suh_g -> fwht128 -> per-row UE8M0 E4M3 (perm16 order, vectorized uint32 stores).
// Eliminates sc.xg FP16 write + 2x reads (113 MB/layer at 4K rows) for K <= 4608.
extern "C" __global__ void __launch_bounds__(256) tf_exl3_rot_quant_x_perm16(
    const __nv_bfloat16* __restrict__ X, int x_stride, const half* __restrict__ suh_g,
    uint8_t* __restrict__ Xq, uint8_t* __restrict__ Xsc, int rows, int K) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    __shared__ float buf[4608];
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const __nv_bfloat16* xr = X + static_cast<size_t>(r) * x_stride;
    float amax = 0.f;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int off = blk * 128 + 4 * lane;
        const uint2 raw = *reinterpret_cast<const uint2*>(xr + off);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const uint2 sraw = *reinterpret_cast<const uint2*>(suh_g + off);
        const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
        float v[4] = {f0.x * s0.x, f0.y * s0.y, f1.x * s1.x, f1.y * s1.y};
        tf_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float val = v[j] * tf_exl3::HAD_SCALE;
            buf[off + j] = val;
            amax = fmaxf(amax, fabsf(val));
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        amax = threadIdx.x < 8 ? sm[threadIdx.x] : 0.f;
#pragma unroll
        for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        if (threadIdx.x == 0) sm[0] = amax;
    }
    __syncthreads();
    amax = sm[0];
    uint32_t ue = 127u;
    float inv = 1.f;
    if (amax > 0.f) {
        const uint32_t bits = __float_as_uint(amax / 448.0f);
        int exp = static_cast<int>((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) ? 1 : 0);
        exp = exp < 1 ? 1 : (exp > 254 ? 254 : exp);
        ue = static_cast<uint32_t>(exp);
        inv = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
    }
    if (threadIdx.x == 0) Xsc[r] = static_cast<uint8_t>(ue);
    const int base4 = lane & ~3, gl = lane & 3;
    const int src_even = base4 + (gl >> 1), src_odd = base4 + 2 + (gl >> 1);
    uint8_t* dst = Xq + static_cast<size_t>(r) * K;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int off = blk * 128 + 4 * lane;
        const float4 fv = *reinterpret_cast<const float4*>(buf + off);
        const __nv_fp8_e4m3 q0(fv.x * inv), q1(fv.y * inv), q2(fv.z * inv), q3(fv.w * inv);
        const uint32_t lo16 = static_cast<uint32_t>(q0.__x) | (static_cast<uint32_t>(q1.__x) << 8);
        const uint32_t hi16 = static_cast<uint32_t>(q2.__x) | (static_cast<uint32_t>(q3.__x) << 8);
        const uint32_t ev_lo = __shfl_sync(0xffffffffu, lo16, src_even);
        const uint32_t ev_hi = __shfl_sync(0xffffffffu, hi16, src_even);
        const uint32_t od_lo = __shfl_sync(0xffffffffu, lo16, src_odd);
        const uint32_t od_hi = __shfl_sync(0xffffffffu, hi16, src_odd);
        const uint32_t packed = ((gl & 1) ? ev_hi : ev_lo) | (((gl & 1) ? od_hi : od_lo) << 16);
        *reinterpret_cast<uint32_t*>(dst + off) = packed;
    }
}

// Slice-wise BF16 slot combine (FUSE_SLOTS=8, 0-ULP identical to down_fuse_arrive): enables overlapping 2048-row
// MoE slot combine on main stream with Side.hi RoCE allReduceBf16WaitReduce of the previous slice.
extern "C" __global__ void __launch_bounds__(256) tf_exl3_slots_combine_bf16(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ wts, __nv_bfloat16* __restrict__ out,
    int D, int r0, int n_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int r = r0 + row;
    const __nv_bfloat16* yr = y + static_cast<size_t>(r) * tf_exl3_mxfp8::FUSE_SLOTS * D;
    const float* w = wts + static_cast<size_t>(r) * tf_exl3_mxfp8::FUSE_SLOTS;
    float wf[tf_exl3_mxfp8::FUSE_SLOTS];
#pragma unroll
    for (int q = 0; q < tf_exl3_mxfp8::FUSE_SLOTS; ++q) wf[q] = w[q];
    for (int n = threadIdx.x * 4; n < D; n += 256 * 4) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < tf_exl3_mxfp8::FUSE_SLOTS; ++q) {
            const uint2 u = *reinterpret_cast<const uint2*>(yr + static_cast<size_t>(q) * D + n);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            a[0] = fmaf(wf[q], f0.x, a[0]);
            a[1] = fmaf(wf[q], f0.y, a[1]);
            a[2] = fmaf(wf[q], f1.x, a[2]);
            a[3] = fmaf(wf[q], f1.y, a[3]);
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a[0], a[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a[2], a[3]);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b0);
        packed.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * D + n) = packed;
    }
}

// Compact band-wise BF16 slot combine (FUSE_SLOTS=8, 0-ULP identical to tf_exl3_slots_combine_bf16 / down_fuse_arrive):
// reads compact y_band[(r * 8 + q) * y_stride + col] with uint4 loads, performs 8 ordered FMAs, writes BF16
// to out[row * out_stride + col_off + col]. Launch with blockDim.x = 288 for 9cb (2304 cols = exact 1x uint4/thread).
extern "C" __global__ void __launch_bounds__(288) tf_exl3_slots_combine_band_bf16(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ wts, __nv_bfloat16* __restrict__ out,
    int y_stride, int out_stride, int col_off, int band_cols, int r0, int n_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int r = r0 + row;
    const __nv_bfloat16* yr = y + static_cast<size_t>(r) * tf_exl3_mxfp8::FUSE_SLOTS * y_stride;
    const float* w = wts + static_cast<size_t>(r) * tf_exl3_mxfp8::FUSE_SLOTS;
    float wf[tf_exl3_mxfp8::FUSE_SLOTS];
#pragma unroll
    for (int q = 0; q < tf_exl3_mxfp8::FUSE_SLOTS; ++q) wf[q] = w[q];
    for (int col = static_cast<int>(threadIdx.x) * 8; col < band_cols; col += static_cast<int>(blockDim.x) * 8) {
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < tf_exl3_mxfp8::FUSE_SLOTS; ++q) {
            const uint4 u = *reinterpret_cast<const uint4*>(yr + static_cast<size_t>(q) * y_stride + col);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            a[0] = fmaf(wf[q], f0.x, a[0]);
            a[1] = fmaf(wf[q], f0.y, a[1]);
            a[2] = fmaf(wf[q], f1.x, a[2]);
            a[3] = fmaf(wf[q], f1.y, a[3]);
            a[4] = fmaf(wf[q], f2.x, a[4]);
            a[5] = fmaf(wf[q], f2.y, a[5]);
            a[6] = fmaf(wf[q], f3.x, a[6]);
            a[7] = fmaf(wf[q], f3.y, a[7]);
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a[0], a[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a[2], a[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a[4], a[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(a[6], a[7]);
        uint4 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b0);
        packed.y = *reinterpret_cast<const uint32_t*>(&b1);
        packed.z = *reinterpret_cast<const uint32_t*>(&b2);
        packed.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * out_stride + col_off + col) = packed;
    }
}

// Opt-in TF_INKLING2_MOE_FP8_Y=1 compact band-wise E4M3 + FP16-scale slot combine (FUSE_SLOTS=8 ordered FMAs -> BF16).
extern "C" __global__ void __launch_bounds__(288) tf_exl3_slots_combine_band_fp8(
    const uint8_t* __restrict__ y_q, const half* __restrict__ y_sc, const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out, int y_stride, int out_stride, int col_off, int band_cols, int r0, int n_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int r = r0 + row;
    const int y_sc_stride = y_stride >> 7;
    const uint8_t* yq_r = y_q + static_cast<size_t>(r) * tf_exl3_mxfp8::FUSE_SLOTS * y_stride;
    const half* ysc_r = y_sc + static_cast<size_t>(r) * tf_exl3_mxfp8::FUSE_SLOTS * y_sc_stride;
    const float* w = wts + static_cast<size_t>(r) * tf_exl3_mxfp8::FUSE_SLOTS;
    float wf[tf_exl3_mxfp8::FUSE_SLOTS];
#pragma unroll
    for (int q = 0; q < tf_exl3_mxfp8::FUSE_SLOTS; ++q) wf[q] = w[q];
    for (int col = static_cast<int>(threadIdx.x) * 8; col < band_cols; col += static_cast<int>(blockDim.x) * 8) {
        const int blk = col >> 7;
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < tf_exl3_mxfp8::FUSE_SLOTS; ++q) {
            const uint2 raw = *reinterpret_cast<const uint2*>(yq_r + static_cast<size_t>(q) * y_stride + col);
            const float wsc = wf[q] * __half2float(ysc_r[static_cast<size_t>(q) * y_sc_stride + blk]);
            const __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.x & 0xffffu), __NV_E4M3);
            const __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.x >> 16), __NV_E4M3);
            const __half2_raw hr2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.y & 0xffffu), __NV_E4M3);
            const __half2_raw hr3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw.y >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hr3));
            a[0] = fmaf(wsc, f0.x, a[0]);
            a[1] = fmaf(wsc, f0.y, a[1]);
            a[2] = fmaf(wsc, f1.x, a[2]);
            a[3] = fmaf(wsc, f1.y, a[3]);
            a[4] = fmaf(wsc, f2.x, a[4]);
            a[5] = fmaf(wsc, f2.y, a[5]);
            a[6] = fmaf(wsc, f3.x, a[6]);
            a[7] = fmaf(wsc, f3.y, a[7]);
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a[0], a[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a[2], a[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a[4], a[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(a[6], a[7]);
        uint4 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b0);
        packed.y = *reinterpret_cast<const uint32_t*>(&b1);
        packed.z = *reinterpret_cast<const uint32_t*>(&b2);
        packed.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * out_stride + col_off + col) = packed;
    }
}

#define TF_EXL3_MXFP8_DN(K2_)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_mxfp8_k##K2_##_fuse(                  \
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc, const uint64_t* __restrict__ Td,          \
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,            \
        const half* __restrict__ svh_d, __nv_bfloat16* __restrict__ y, int K, int D, int skip,                     \
        const tf_exl3_mxfp8::DownFuse f) {                                                                         \
        tf_exl3_mxfp8::dn_dispatch<K2_, true>(Xq, Xsc, Td, items, counts, members, svh_d, y, K, D, skip, f);       \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_mxfp8_k##K2_##_nofuse(                \
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc, const uint64_t* __restrict__ Td,          \
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,            \
        const half* __restrict__ svh_d, __nv_bfloat16* __restrict__ y, int K, int D, int skip,                     \
        const tf_exl3_mxfp8::DownFuse f) {                                                                         \
        tf_exl3_mxfp8::dn_dispatch<K2_, false>(Xq, Xsc, Td, items, counts, members, svh_d, y, K, D, skip, f);      \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_band_k##K2_##_compact(                \
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc, const uint64_t* __restrict__ Td,          \
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,            \
        const half* __restrict__ svh_d, __nv_bfloat16* __restrict__ y, int K, int D, int skip,                     \
        int cb_start, int band_cbs) {                                                                              \
        tf_exl3_mxfp8::dn_band_dispatch<K2_, false>(Xq, Xsc, Td, items, counts, members, svh_d, y, nullptr, K, D,  \
                                                    skip, cb_start, band_cbs);                                     \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_band_fp8_k##K2_(                      \
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc, const uint64_t* __restrict__ Td,          \
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,            \
        const half* __restrict__ svh_d, uint8_t* __restrict__ y_q, half* __restrict__ y_sc, int K, int D,          \
        int skip, int cb_start, int band_cbs) {                                                                    \
        tf_exl3_mxfp8::dn_band_dispatch<K2_, true>(Xq, Xsc, Td, items, counts, members, svh_d, y_q, y_sc, K, D,    \
                                                   skip, cb_start, band_cbs);                                      \
    }

#define TF_EXL3_MXFP8_GU(K2_, MIN_CTA_)                                                                            \
    extern "C" __global__ void __launch_bounds__(256, MIN_CTA_) tf_exl3_prompt_gu_mxfp8_k##K2_(                    \
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc, const uint64_t* __restrict__ Tg,          \
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,            \
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u,           \
        const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int xdiv, int skip, float gate_cap,   \
        float up_cap) {                                                                                            \
        tf_exl3_mxfp8::gu_dispatch<K2_, false>(Xq, Xsc, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd,   \
                                               nullptr, K, N, xdiv, skip, gate_cap, up_cap);                       \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, MIN_CTA_) tf_exl3_prompt_gu_mxfp8_q_k##K2_(                  \
        const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xsc, const uint64_t* __restrict__ Tg,          \
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,            \
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u,           \
        const half* __restrict__ suh_d, uint8_t* __restrict__ xd_q, uint8_t* __restrict__ xd_sc, int K, int N,     \
        int xdiv, int skip, float gate_cap, float up_cap) {                                                        \
        tf_exl3_mxfp8::gu_dispatch<K2_, true>(Xq, Xsc, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd_q,  \
                                              xd_sc, K, N, xdiv, skip, gate_cap, up_cap);                          \
    }                                                                                                              \
    TF_EXL3_MXFP8_DN(K2_)

TF_EXL3_MXFP8_GU(4, 2)
TF_EXL3_MXFP8_GU(6, 1)
TF_EXL3_MXFP8_DN(8)
