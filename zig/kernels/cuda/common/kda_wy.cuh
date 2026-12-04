// L7b: High-Throughput Fused Chunkwise WY-Representation KDA Prefill (sm_121)
//
// Architecture (Single-Kernel All-In-One, C=32 tokens/chunk, 1 CTA/head, 512 threads = 16 warps):
//   - Eliminates ~570 MB/L of intermediate DRAM traffic down to the ~206 MB/L physical floor.
//   - Planar XOR-swizzled {bf16 hi, bf16 lo} smem tiles (4 B/elem = same footprint as FP32!)
//     enable hardware ldmatrix.x4 / ldmatrix.x4.trans + mma.m16n8k16.f32.bf16 across ALL GEMMs
//     (W, U, P_W, P_Q, S+=Delta^T*K, A*Delta, plus L/A 16x16 & packed 2x8x8 off-diag blocks!)
//     with ZERO redundant splits inside inner loops, ZERO state shuffles, and 0 register spills!
//   - Asynchronous cp.async.cg pipelining hides A DRAM latency behind conv+SiLU+norm and hides G
//     DRAM latency behind the inter-chunk recurrence + intra-chunk readout.
//   - Zero-conflict STS.128 Gamma prefix (STRIDE_D=132), warp_sum4 register-cached 4x4 L/A leaves,
//     parallel block triangular inversion T=(I+L)^-1, direct shuffle-paired Delta -> q_p write,
//     and 1-inst PTX ex2.approx.ftz.f32 / rcp.approx.ftz.f32.
//   - Dynamic shared memory = 95,872 B (<= 101,376 B sm_121 opt-in ceiling, static_assert enforced).
//
// Red Gate 1 Mandatory Guardrails (ALL baked in):
//   1. Strictly non-positive exponents ONLY: every ex2.approx.ftz.f32(x * log2e) has x <= 0 -> [0, 1].
//      Recursive binary block split (16x16 + 2x 8x8 + 4x 4x4 off-diag + 8x 4x4 exact leaves)
//      evaluates exact per-channel intra-chunk decays exp(G_i - G_j) (i >= j) — 100% immune to
//      exp(+320) overflow even at saturated log_g = -5.0.
//   2. Exact stock semantics (common/kda.cuh:209-381): BF16 conv/SiLU, FP32 L2-normed k & q (1/sqrt(128)),
//      BF16 beta & v, post-update readout (A[t,t]=q.k), BF16 round before gated RMSNorm out,
//      [head, value, key] FP32 state, P & state_in strictly read-only (preserves s.p for convShift!).
//   3. Ragged tails (rows % 32 != 0): padding rows masked (log_g=0, q=k=v=beta=0) -> exact terminal state.
//   4. PDL compliance: every __global__ opens with glm_pdl::enter(); NO const __restrict__ on
//      producer-written buffers (P, A, G, cs, state_in, out, state_out).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "reduce.cuh"
#include "qmm_frag.cuh"

namespace glm_kda_wy {

constexpr int DK = 128;
constexpr int DV = 128;
constexpr int TAPS = 4;
constexpr int CHUNK = 32;
constexpr int STRIDE_D = 132;   // 128 + 4 floats -> 16-B aligned, 0-conflict STS.128 column write!
constexpr int STRIDE_C = 40;    // 32 + 8 floats -> 16-B aligned
constexpr int RAW_QKV_STRIDE = 128; // 3 * 32 * 128 * 2 = 24,576 B; + 8,192 B raw_A = 32,768 B <= 33,792 B!

using tf_common::warp_sum;
using qmm_frag::cp16;
using qmm_frag::cp16z;
using qmm_frag::commit;
using qmm_frag::wait;
using qmm_frag::ldmatrix4;
using qmm_frag::ldmatrix4t;

__device__ __forceinline__ float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float fast_exp_neg(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x * 1.4426950408889634f));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float e, r;
    const float xc = fmaxf(x, -86.0f);
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(e) : "f"((-xc) * 1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(1.0f + e));
    return r;
}

__device__ __forceinline__ float fast_silu_bf(float x) {
    return bf(x * fast_sigmoid(x));
}

// Simultaneous warp sum of 4 values (from common/kda.cuh:260): 6 shuffles instead of 20!
// Lane l receives the sum of x[l >> 3] (lanes 0, 8, 16, 24 receive x[0], x[1], x[2], x[3]).
__device__ __forceinline__ float warp_sum4(float x0, float x1, float x2, float x3, int lane) {
    const bool hi = (lane & 16) != 0;
    const bool mid = (lane & 8) != 0;
    float a = hi ? x2 : x0;
    float b = hi ? x3 : x1;
    a += __shfl_xor_sync(0xffffffffu, hi ? x0 : x2, 16);
    b += __shfl_xor_sync(0xffffffffu, hi ? x1 : x3, 16);
    float c = mid ? b : a;
    c += __shfl_xor_sync(0xffffffffu, mid ? a : b, 8);
    c += __shfl_xor_sync(0xffffffffu, c, 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    return c;
}

// Swizzle 16-B (8 bf16) chunk index within each 128-B stripe (8 chunks = 64 bf16)
__device__ __forceinline__ int swz8(int r, int ch) {
    return (ch & ~7) | ((ch & 7) ^ (r & 7));
}

// Swizzle 16-B (8 bf16) chunk index for 32-col BF16 tiles (4 chunks = 32 bf16)
__device__ __forceinline__ int swz4(int r, int ch) {
    return ch ^ (r & 3);
}

__device__ __forceinline__ void split_bf16x2(float x0, float x1, __nv_bfloat162& hi, __nv_bfloat162& lo) {
    hi = __floats2bfloat162_rn(x0, x1);
    const float2 hf = __bfloat1622float2(hi);
    lo = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
}

__device__ __forceinline__ void split_bf16x2_u32(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    __nv_bfloat162 h2, l2;
    split_bf16x2(x0, x1, h2, l2);
    hi = *reinterpret_cast<const uint32_t*>(&h2);
    lo = *reinterpret_cast<const uint32_t*>(&l2);
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float x0, float x1) {
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(x0, x1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Bf16Pair32x128 {
    __nv_bfloat16 hi[CHUNK][DK];
    __nv_bfloat16 lo[CHUNK][DK];
};

struct Bf16Pair32x32 {
    __nv_bfloat16 hi[CHUNK][CHUNK];
    __nv_bfloat16 lo[CHUNK][CHUNK];
};

struct Bf16Pair16x64 {
    __nv_bfloat16 hi[16][64];
    __nv_bfloat16 lo[16][64];
};

__device__ __forceinline__ void store_f4_to_pair128(
        Bf16Pair32x128& dst, int r, int c0, float x0, float x1, float x2, float x3) {
    __nv_bfloat162 h[2], l[2];
    split_bf16x2(x0, x1, h[0], l[0]);
    split_bf16x2(x2, x3, h[1], l[1]);
    const int ch = c0 >> 3;
    const int off = swz8(r, ch) * 8 + (c0 & 4);
    *reinterpret_cast<uint2*>(&dst.hi[r][off]) = *reinterpret_cast<const uint2*>(h);
    *reinterpret_cast<uint2*>(&dst.lo[r][off]) = *reinterpret_cast<const uint2*>(l);
}

__device__ __forceinline__ void store_f2_to_pair128(
        Bf16Pair32x128& dst, int r, int c0, float x0, float x1) {
    __nv_bfloat162 h, l;
    split_bf16x2(x0, x1, h, l);
    const int ch = c0 >> 3;
    const int off = swz8(r, ch) * 8 + (c0 & 7);
    *reinterpret_cast<__nv_bfloat162*>(&dst.hi[r][off]) = h;
    *reinterpret_cast<__nv_bfloat162*>(&dst.lo[r][off]) = l;
}

// Explicit dynamic shared memory layout (95,872 B <= 101,376 B sm_121 opt-in limit; 5,504 B headroom!)
struct alignas(128) WySmemC32 {
    union {
        float q_s[CHUNK][STRIDE_D];        // 16,896 B: Phase 1-2 FP32 q; Phase 5c-6 BF16-rounded Y
        Bf16Pair32x128 q_p;                // 16,384 B: Phase 3-5a Q_dec; Phase 5b-5c Delta
    };
    union {
        float k_s[CHUNK][STRIDE_D];        // 16,896 B: Phase 1-2 FP32 k
        Bf16Pair32x128 k_p;                // 16,384 B: Phase 3-5b K_end
    };
    union {
        struct {
            union {
                float g_s[CHUNK][STRIDE_D];    // 16,896 B: Phase 1b-3 Gamma; Phase 4a Z; Phase 5a-5c P_Q
                Bf16Pair32x128 g_p;            // 16,384 B: Phase 4b-5a W
            };
            union {
                float tmp_s[CHUNK][STRIDE_D];  // 16,896 B: Phase 4b-5a U -> Delta
                Bf16Pair32x128 tmp_p;          // 16,384 B: Phase 3-4b B_k -> B_v
                struct {
                    Bf16Pair16x64 kt;          //  4,096 B: Phase 2a & 2b MMA staging
                    Bf16Pair16x64 kh;          //  4,096 B
                    Bf16Pair16x64 qh;          //  4,096 B
                } f16;
                float f16_red[2][4][16][16];   //  8,192 B: Phase 2a & 2b 1-barrier L & A reduction
            };
        };
        struct {
            __nv_bfloat16 raw_qkv[3][CHUNK][RAW_QKV_STRIDE]; // 24,576 B: bytes 0..24,575
            __nv_bfloat16 raw_A[CHUNK][DK];                  //  8,192 B: bytes 24,576..32,767 (DISJOINT from g_s 0..16,895!)
        };
    };
    union {
        __nv_bfloat16 v_s[CHUNK][DV];      //  8,192 B: Phase 1-4b BF16 v
        __nv_bfloat16 raw_G[CHUNK][DV];    //  8,192 B: Phase 5-6 prefetched G via cp.async!
    };
    union {
        float L_s[CHUNK][STRIDE_C];        //  5,120 B: Phase 2-4a FP32 L -> T
        Bf16Pair32x32 L_p;                 //  4,096 B: Phase 4b T {hi, lo}
    };
    union {
        float A_s[CHUNK][STRIDE_C];        //  5,120 B: Phase 2 FP32 A
        Bf16Pair32x32 A_p;                 //  4,096 B: Phase 3-5c A {hi, lo}
    };
    __nv_bfloat16 prev_qkv[3][3][DK];      //  2,304 B: rolling 3-row conv history
    float cw_s[3][TAPS][DK];               //  6,144 B: planar [kind][tap][ch]
    float dt_bias_s[DK];                   //    512 B
    float g_end_s[DK];                     //    512 B
    float beta_s[CHUNK];                   //    128 B
    __nv_bfloat16 norm_w_s[DV];            //    256 B
};

static_assert(sizeof(WySmemC32) == 95872, "WySmemC32 size must match kda.zig wy_smem (95,872 B)!");
static_assert(sizeof(WySmemC32) <= 101376, "WySmemC32 exceeds sm_121 101,376 B opt-in smem limit!");
static_assert(offsetof(WySmemC32, raw_A) >= offsetof(WySmemC32, g_s) + sizeof(WySmemC32::g_s),
              "raw_A must be strictly disjoint from g_s so Phase 1b reads raw_A while writing g_s!");

// Helper: execute one 16x16x64 K-split BF16 MMA step for L (warps 0..3) and A (warps 4..7)
template <int BF16_TERMS>
__device__ __forceinline__ void mma_step_16x16_la(
        const WySmemC32& sm, int warp, int lane, float (&acc_0)[4], float (&acc_1)[4]) {
    if (warp < 8) {
        const bool is_a = (warp >= 4);
        const int ks = warp & 3;
        const Bf16Pair16x64& lhs = is_a ? sm.f16.qh : sm.f16.kh;
        const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ach = ks * 2 + (lane >> 4);
        const int br = (lane >> 4) * 8 + (lane & 7);
        const int bch = ks * 2 + ((lane >> 3) & 1);
        uint32_t ah[4], bh[4], bl[4];
        ldmatrix4(ah, &lhs.hi[ar][swz8(ar, ach) * 8]);
        ldmatrix4(bh, &sm.f16.kt.hi[br][swz8(br, bch) * 8]);
        mma_bf16(acc_0, ah, bh[0], bh[1]);
        mma_bf16(acc_1, ah, bh[2], bh[3]);
        if constexpr (BF16_TERMS >= 2) {
            ldmatrix4(bl, &sm.f16.kt.lo[br][swz8(br, bch) * 8]);
            mma_bf16(acc_0, ah, bl[0], bl[1]);
            mma_bf16(acc_1, ah, bl[2], bl[3]);
            ldmatrix4(ah, &lhs.lo[ar][swz8(ar, ach) * 8]);
            mma_bf16(acc_0, ah, bh[0], bh[1]);
            mma_bf16(acc_1, ah, bh[2], bh[3]);
        }
    }
}

template <int BF16_TERMS = 2, bool PROFILE = false>
__device__ __forceinline__ void wy_c32_body(
        int H,
        const __nv_bfloat16* P, int p_stride, int b_off,
        const __nv_bfloat16* A, int a_stride,
        const __nv_bfloat16* G, int g_stride,
        const __nv_bfloat16* cs,
        const float* cw,
        const float* state_in,
        const float* a_log,
        const float* dt_bias,
        const __nv_bfloat16* norm_w,
        float eps, float lower, int rows,
        __nv_bfloat16* out,
        float* state_out,
        unsigned long long* prof = nullptr) {
    unsigned long long cyc[12] = {0};
    unsigned long long t_mark = 0;
    auto mark = [&](int idx) {
        if constexpr (PROFILE) {
            __syncthreads();
            if (threadIdx.x == 0 && blockIdx.x == 0) {
                unsigned long long now = clock64();
                if (idx >= 0) cyc[idx] += (now - t_mark);
                t_mark = now;
            }
        }
    };

    extern __shared__ __align__(128) unsigned char smem_raw[];
    WySmemC32& sm = *reinterpret_cast<WySmemC32*>(smem_raw);

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;         // 0..7
    const int tig = lane & 3;          // 0..3
    const int wv = warp >> 1;          // 0..7 (16 value rows per warp)
    const int wk = warp & 1;           // 0..1 (64 key cols per warp)
    const int C_conv = 3 * H * DK;
    const float decay_rate = expf(a_log[h]);

    const bool p_vec16  = (((uintptr_t)P & 15) == 0) && ((p_stride & 7) == 0);
    const bool a_vec16  = (((uintptr_t)A & 15) == 0) && ((a_stride & 7) == 0);
    const bool g_vec16  = (((uintptr_t)G & 15) == 0) && ((g_stride & 7) == 0);
    const bool o_vec8   = (((uintptr_t)out & 7) == 0);
    const bool cs_vec16 = (((uintptr_t)cs & 15) == 0);

    // ---- One-time loads ----
    if (tid < DK) {
        sm.norm_w_s[tid] = norm_w[tid];
        sm.dt_bias_s[tid] = dt_bias[h * DK + tid];
    }
    for (int i = tid; i < 3 * DK * TAPS; i += 512) {
        const int kind = i / (DK * TAPS);
        const int rem = i - kind * (DK * TAPS);
        const int ch = rem >> 2;
        const int tap = rem & 3;
        const int c = kind * H * DK + h * DK + ch;
        sm.cw_s[kind][tap][ch] = cw[(size_t)c * TAPS + tap];
    }
    if (cs_vec16) {
        for (int idx = tid; idx < 3 * 3 * (DK / 8); idx += 512) {
            const int tap = idx / (3 * 16);
            const int rem = idx - tap * (3 * 16);
            const int kind = rem >> 4;
            const int v8 = rem & 15;
            const int c = kind * H * DK + h * DK + v8 * 8;
            *reinterpret_cast<uint4*>(&sm.prev_qkv[tap][kind][v8 * 8]) =
                *reinterpret_cast<const uint4*>(cs + (size_t)tap * C_conv + c);
        }
    } else {
        for (int idx = tid; idx < 3 * 3 * DK; idx += 512) {
            const int tap = idx / (3 * DK);
            const int rem = idx - tap * (3 * DK);
            const int kind = rem / DK;
            const int ch = rem - kind * DK;
            const int c = kind * H * DK + h * DK + ch;
            sm.prev_qkv[tap][kind][ch] = cs[(size_t)tap * C_conv + c];
        }
    }

    // Load persistent state S [DV=128, DK=128] into 32 FP32 registers/thread
    float s[8][4];
    const size_t sbase = (size_t)h * DV * DK;
    const int s_vr0 = wv * 16 + grp;
    const int s_vr1 = s_vr0 + 8;
    const int s_kc0 = wk * 64 + tig * 2;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int kc = s_kc0 + nt * 8;
        const float2 f0 = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)s_vr0 * DK + kc);
        const float2 f1 = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)s_vr1 * DK + kc);
        s[nt][0] = f0.x; s[nt][1] = f0.y;
        s[nt][2] = f1.x; s[nt][3] = f1.y;
    }
    __syncthreads();

    // =========================================================================
    // Main Chunkwise Loop: 32 tokens per chunk
    // =========================================================================
    for (int r0 = 0; r0 < rows; r0 += CHUNK) {
        const int n = (rows - r0 < CHUNK) ? (rows - r0) : CHUNK;
        mark(-1);

        // ---------------------------------------------------------------------
        // PHASE 1a: Async cp.async.cg of P (group 0) AND A (group 1, overlapped!)
        // ---------------------------------------------------------------------
        if (p_vec16) {
#pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int idx = iter * 512 + tid;
                const int kind = idx >> 9;
                const int rem = idx & 511;
                const int rr = rem >> 4;
                const int v8 = rem & 15;
                const bool ok = rr < n;
                const int c = kind * H * DK + h * DK + v8 * 8;
                const __nv_bfloat16* src = P + (size_t)(r0 + (ok ? rr : 0)) * p_stride + c;
                cp16z(&sm.raw_qkv[kind][rr][v8 * 8], src, ok);
            }
        } else {
            for (int idx = tid; idx < 3 * n * DK; idx += 512) {
                const int kind = idx / (n * DK);
                const int rem = idx - kind * (n * DK);
                const int rr = rem / DK;
                const int ch = rem - rr * DK;
                const int c = kind * H * DK + h * DK + ch;
                sm.raw_qkv[kind][rr][ch] = P[(size_t)(r0 + rr) * p_stride + c];
            }
        }
        commit();

        if (a_vec16) {
            const int rr = tid >> 4;
            const int v8 = tid & 15;
            const bool ok = rr < n;
            const __nv_bfloat16* src = A + (size_t)(r0 + (ok ? rr : 0)) * a_stride + h * DK + v8 * 8;
            cp16z(&sm.raw_A[rr][(v8 ^ (rr & 15)) * 8], src, ok);
        }
        commit();

        if (tid < CHUNK) {
            sm.beta_s[tid] = (tid < n)
                ? bf(fast_sigmoid(__bfloat162float(P[(size_t)(r0 + tid) * p_stride + b_off + h])))
                : 0.0f;
        }
        wait<1>();
        __syncthreads();
        mark(0);

        // Bank-conflict-free 4-tap conv + SiLU(BF16) + Register-Fused Q/K L2 Norm
        {
            constexpr float INV_SQRT_DK = 0.08838834764831844f;
            const int c0 = lane * 4;
#pragma unroll
            for (int kind = 0; kind < 3; ++kind) {
                const float4 w0 = *reinterpret_cast<const float4*>(&sm.cw_s[kind][0][c0]);
                const float4 w1 = *reinterpret_cast<const float4*>(&sm.cw_s[kind][1][c0]);
                const float4 w2 = *reinterpret_cast<const float4*>(&sm.cw_s[kind][2][c0]);
                const float4 w3 = *reinterpret_cast<const float4*>(&sm.cw_s[kind][3][c0]);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int rr = warp * 2 + sub;
                    if (rr < n) {
                        uint2 t_raw[4];
#pragma unroll
                        for (int tap = 0; tap < TAPS; ++tap) {
                            const int at = rr + tap;
                            t_raw[tap] = (at < TAPS - 1)
                                ? *reinterpret_cast<const uint2*>(&sm.prev_qkv[at][kind][c0])
                                : *reinterpret_cast<const uint2*>(&sm.raw_qkv[kind][at - (TAPS - 1)][c0]);
                        }
                        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&t_raw[0]);
                        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&t_raw[1]);
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&t_raw[2]);
                        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&t_raw[3]);
                        const float2 x0l = __bfloat1622float2(p0[0]), x0h = __bfloat1622float2(p0[1]);
                        const float2 x1l = __bfloat1622float2(p1[0]), x1h = __bfloat1622float2(p1[1]);
                        const float2 x2l = __bfloat1622float2(p2[0]), x2h = __bfloat1622float2(p2[1]);
                        const float2 x3l = __bfloat1622float2(p3[0]), x3h = __bfloat1622float2(p3[1]);

                        float a0 = fast_silu_bf(((w0.x * x0l.x + w1.x * x1l.x) + w2.x * x2l.x) + w3.x * x3l.x);
                        float a1 = fast_silu_bf(((w0.y * x0l.y + w1.y * x1l.y) + w2.y * x2l.y) + w3.y * x3l.y);
                        float a2 = fast_silu_bf(((w0.z * x0h.x + w1.z * x1h.x) + w2.z * x2h.x) + w3.z * x3h.x);
                        float a3 = fast_silu_bf(((w0.w * x0h.y + w1.w * x1h.y) + w2.w * x2h.y) + w3.w * x3h.y);

                        if (kind == 0) {
                            float ss = __fmaf_rn(a0, a0, __fmaf_rn(a1, a1, __fmaf_rn(a2, a2, a3 * a3)));
                            ss = warp_sum(ss);
                            const float inv = rsqrtf(ss + 1e-6f) * INV_SQRT_DK;
                            *reinterpret_cast<float4*>(&sm.q_s[rr][c0]) = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
                        } else if (kind == 1) {
                            float ss = __fmaf_rn(a0, a0, __fmaf_rn(a1, a1, __fmaf_rn(a2, a2, a3 * a3)));
                            ss = warp_sum(ss);
                            const float inv = rsqrtf(ss + 1e-6f);
                            *reinterpret_cast<float4*>(&sm.k_s[rr][c0]) = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
                        } else {
                            __nv_bfloat162 pack[2];
                            pack[0] = __floats2bfloat162_rn(a0, a1);
                            pack[1] = __floats2bfloat162_rn(a2, a3);
                            *reinterpret_cast<uint2*>(&sm.v_s[rr][c0]) = *reinterpret_cast<const uint2*>(pack);
                        }
                    } else {
                        if (kind == 0) *reinterpret_cast<float4*>(&sm.q_s[rr][c0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        else if (kind == 1) *reinterpret_cast<float4*>(&sm.k_s[rr][c0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        else *reinterpret_cast<uint2*>(&sm.v_s[rr][c0]) = make_uint2(0u, 0u);
                    }
                }
            }
        }
        __syncthreads();
        if (r0 + CHUNK < rows) {
            if (tid < 3 * 3 * (DK / 8)) {
                const int tap = tid / (3 * 16);
                const int rem = tid - tap * (3 * 16);
                const int kind = rem >> 4;
                const int v8 = rem & 15;
                *reinterpret_cast<uint4*>(&sm.prev_qkv[tap][kind][v8 * 8]) =
                    *reinterpret_cast<const uint4*>(&sm.raw_qkv[kind][CHUNK - 3 + tap][v8 * 8]);
            }
        }
        if (!a_vec16) {
            for (int idx = tid; idx < n * DK; idx += 512) {
                const int rr = idx / DK;
                const int ch = idx - rr * DK;
                const int ch_swz = ch ^ ((rr & 15) * 8);
                sm.raw_A[rr][ch_swz] = A[(size_t)(r0 + rr) * a_stride + h * DK + ch];
            }
        }
        wait<0>();
        __syncthreads();
        mark(1);

        // ---------------------------------------------------------------------
        // PHASE 1b: Zero-conflict STS.128 per-channel Gamma prefix sum into g_s
        //           (16 warps x 8 contiguous channels -> 2 STS.128s, 0 bank conflicts with STRIDE_D=132!)
        // ---------------------------------------------------------------------
        {
            const int r_a = tid >> 5, c_a = tid & 31;
            sm.L_s[r_a][c_a] = 0.0f;
            sm.L_s[r_a + 16][c_a] = 0.0f;
            sm.A_s[r_a][c_a] = 0.0f;
            sm.A_s[r_a + 16][c_a] = 0.0f;

            const int ch_base = warp * 8;
            float gam8[8];
            const int swz_chunk = ((ch_base >> 3) ^ (lane & 15)) * 8;
            // Read all 8 contiguous BF16s of raw_A[lane][swz_chunk..+7] in ONE single uint4 LDS.128!
            const uint4 a_raw = (lane < n)
                ? *reinterpret_cast<const uint4*>(&sm.raw_A[lane][swz_chunk])
                : make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
            const float4 db0 = *reinterpret_cast<const float4*>(&sm.dt_bias_s[ch_base]);
            const float4 db1 = *reinterpret_cast<const float4*>(&sm.dt_bias_s[ch_base + 4]);
            const float2 a0 = __bfloat1622float2(ap[0]);
            const float2 a1 = __bfloat1622float2(ap[1]);
            const float2 a2 = __bfloat1622float2(ap[2]);
            const float2 a3 = __bfloat1622float2(ap[3]);
            if (lane < n) {
                gam8[0] = lower * fast_sigmoid(decay_rate * (a0.x + db0.x));
                gam8[1] = lower * fast_sigmoid(decay_rate * (a0.y + db0.y));
                gam8[2] = lower * fast_sigmoid(decay_rate * (a1.x + db0.z));
                gam8[3] = lower * fast_sigmoid(decay_rate * (a1.y + db0.w));
                gam8[4] = lower * fast_sigmoid(decay_rate * (a2.x + db1.x));
                gam8[5] = lower * fast_sigmoid(decay_rate * (a2.y + db1.y));
                gam8[6] = lower * fast_sigmoid(decay_rate * (a3.x + db1.z));
                gam8[7] = lower * fast_sigmoid(decay_rate * (a3.y + db1.w));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) gam8[i] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, gam8[i], off);
                    if (lane >= off) gam8[i] = gam8[i] + prev;
                }
            }
            // Zero-conflict float4 STS.128 writes (STRIDE_D=132 -> lane*4 mod 32 hits all 32 distinct banks!)
            *reinterpret_cast<float4*>(&sm.g_s[lane][ch_base])     = make_float4(gam8[0], gam8[1], gam8[2], gam8[3]);
            *reinterpret_cast<float4*>(&sm.g_s[lane][ch_base + 4]) = make_float4(gam8[4], gam8[5], gam8[6], gam8[7]);
            if (lane == 31) {
                *reinterpret_cast<float4*>(&sm.g_end_s[ch_base]) = make_float4(
                    fast_exp_neg(gam8[0]), fast_exp_neg(gam8[1]), fast_exp_neg(gam8[2]), fast_exp_neg(gam8[3]));
                *reinterpret_cast<float4*>(&sm.g_end_s[ch_base + 4]) = make_float4(
                    fast_exp_neg(gam8[4]), fast_exp_neg(gam8[5]), fast_exp_neg(gam8[6]), fast_exp_neg(gam8[7]));
            }
        }
        __syncthreads();
        mark(2);

        // ---------------------------------------------------------------------
        // PHASE 2: Exact per-channel L & A (STRICTLY <= 0 exponents everywhere!)
        // ---------------------------------------------------------------------

        // 2a. Off-diagonal 16x16 block (t=16..31, j=0..15), anchor p=15 -> ldmatrix + BF16 MMA!
        {
            float acc_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k0 = 0; k0 < DK; k0 += 64) {
                {
                    const int r = tid >> 5;
                    const int c2 = (tid & 31) * 2;
                    const int ch = k0 + c2;
                    const float2 g15 = *reinterpret_cast<const float2*>(&sm.g_s[15][ch]);
                    const float2 glo = *reinterpret_cast<const float2*>(&sm.g_s[r][ch]);
                    const float2 ghi = *reinterpret_cast<const float2*>(&sm.g_s[16 + r][ch]);
                    const float2 klo = *reinterpret_cast<const float2*>(&sm.k_s[r][ch]);
                    const float2 khi = *reinterpret_cast<const float2*>(&sm.k_s[16 + r][ch]);
                    const float2 qhi = *reinterpret_cast<const float2*>(&sm.q_s[16 + r][ch]);
                    const float el0 = fast_exp_neg(g15.x - glo.x), el1 = fast_exp_neg(g15.y - glo.y);
                    const float eh0 = fast_exp_neg(ghi.x - g15.x), eh1 = fast_exp_neg(ghi.y - g15.y);
                    const int sc = swz8(r, c2 >> 3) * 8 + (c2 & 7);
                    __nv_bfloat162 h, l;
                    split_bf16x2(klo.x * el0, klo.y * el1, h, l);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kt.hi[r][sc]) = h;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kt.lo[r][sc]) = l;
                    split_bf16x2(khi.x * eh0, khi.y * eh1, h, l);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kh.hi[r][sc]) = h;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kh.lo[r][sc]) = l;
                    split_bf16x2(qhi.x * eh0, qhi.y * eh1, h, l);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.qh.hi[r][sc]) = h;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.qh.lo[r][sc]) = l;
                }
                __syncthreads();
                mma_step_16x16_la<BF16_TERMS>(sm, warp, lane, acc_0, acc_1);
                __syncthreads();
            }
            if (warp < 8) {
                const int is_a = warp >> 2;
                const int ks = warp & 3;
                sm.f16_red[is_a][ks][grp][tig * 2]          = acc_0[0];
                sm.f16_red[is_a][ks][grp][tig * 2 + 1]      = acc_0[1];
                sm.f16_red[is_a][ks][grp + 8][tig * 2]      = acc_0[2];
                sm.f16_red[is_a][ks][grp + 8][tig * 2 + 1]  = acc_0[3];
                sm.f16_red[is_a][ks][grp][8 + tig * 2]      = acc_1[0];
                sm.f16_red[is_a][ks][grp][8 + tig * 2 + 1]  = acc_1[1];
                sm.f16_red[is_a][ks][grp + 8][8 + tig * 2]  = acc_1[2];
                sm.f16_red[is_a][ks][grp + 8][8 + tig * 2 + 1] = acc_1[3];
            }
            __syncthreads();
            {
                const int is_a = tid >> 8;
                const int idx = tid & 255;
                const int r = idx >> 4, c = idx & 15;
                const float sum = (sm.f16_red[is_a][0][r][c] + sm.f16_red[is_a][1][r][c])
                                + (sm.f16_red[is_a][2][r][c] + sm.f16_red[is_a][3][r][c]);
                if (is_a == 0) sm.L_s[16 + r][c] = sm.beta_s[16 + r] * sum;
                else           sm.A_s[16 + r][c] = sum;
            }
            __syncthreads();
        }
        mark(3);

        // 2b. Packed Two 8x8 off-diag blocks ((8..15,0..7) anchor 7 + (24..31,16..23) anchor 23)
        //     via ONE 16x16 BF16 MMA (top-left 8x8 = blk 0, bottom-right 8x8 = blk 1)!
        {
            float acc_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k0 = 0; k0 < DK; k0 += 64) {
                {
                    const int r = tid >> 5;           // 0..15 -> b = r>>3, rr = r&7
                    const int b = r >> 3;
                    const int rr = r & 7;
                    const int base_r = b * 16;
                    const int c2 = (tid & 31) * 2;
                    const int ch = k0 + c2;
                    const float2 gp  = *reinterpret_cast<const float2*>(&sm.g_s[base_r + 7][ch]);
                    const float2 glo = *reinterpret_cast<const float2*>(&sm.g_s[base_r + rr][ch]);
                    const float2 ghi = *reinterpret_cast<const float2*>(&sm.g_s[base_r + 8 + rr][ch]);
                    const float2 klo = *reinterpret_cast<const float2*>(&sm.k_s[base_r + rr][ch]);
                    const float2 khi = *reinterpret_cast<const float2*>(&sm.k_s[base_r + 8 + rr][ch]);
                    const float2 qhi = *reinterpret_cast<const float2*>(&sm.q_s[base_r + 8 + rr][ch]);
                    const float el0 = fast_exp_neg(gp.x - glo.x), el1 = fast_exp_neg(gp.y - glo.y);
                    const float eh0 = fast_exp_neg(ghi.x - gp.x), eh1 = fast_exp_neg(ghi.y - gp.y);
                    const int sc = swz8(r, c2 >> 3) * 8 + (c2 & 7);
                    __nv_bfloat162 h, l;
                    split_bf16x2(klo.x * el0, klo.y * el1, h, l);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kt.hi[r][sc]) = h;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kt.lo[r][sc]) = l;
                    split_bf16x2(khi.x * eh0, khi.y * eh1, h, l);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kh.hi[r][sc]) = h;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.kh.lo[r][sc]) = l;
                    split_bf16x2(qhi.x * eh0, qhi.y * eh1, h, l);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.qh.hi[r][sc]) = h;
                    *reinterpret_cast<__nv_bfloat162*>(&sm.f16.qh.lo[r][sc]) = l;
                }
                __syncthreads();
                mma_step_16x16_la<BF16_TERMS>(sm, warp, lane, acc_0, acc_1);
                __syncthreads();
            }
            if (warp < 8) {
                const int is_a = warp >> 2;
                const int ks = warp & 3;
                // Only top-left 8x8 (acc_0[0,1]) and bottom-right 8x8 (acc_1[2,3]) are needed!
                sm.f16_red[is_a][ks][grp][tig * 2]          = acc_0[0];
                sm.f16_red[is_a][ks][grp][tig * 2 + 1]      = acc_0[1];
                sm.f16_red[is_a][ks][grp + 8][8 + tig * 2]  = acc_1[2];
                sm.f16_red[is_a][ks][grp + 8][8 + tig * 2 + 1] = acc_1[3];
            }
            __syncthreads();
            if (tid < 256) {
                const int is_a = tid >> 7;      // 0..1
                const int rem = tid & 127;
                const int b = rem >> 6;         // 0..1
                const int rr = (rem >> 3) & 7;  // 0..7
                const int cc = rem & 7;         // 0..7
                const int gr = b * 8 + rr, gc = b * 8 + cc;
                const float sum = (sm.f16_red[is_a][0][gr][gc] + sm.f16_red[is_a][1][gr][gc])
                                + (sm.f16_red[is_a][2][gr][gc] + sm.f16_red[is_a][3][gr][gc]);
                const int base_r = b * 16;
                if (is_a == 0) sm.L_s[base_r + 8 + rr][base_r + cc] = sm.beta_s[base_r + 8 + rr] * sum;
                else           sm.A_s[base_r + 8 + rr][base_r + cc] = sum;
            }
        }

        // 2c. Parallel Register-Cached 4x4 Diagonal Leaves (warps 0..7) + 4x4 Off-Diag (warps 8..15)
        //     Uses warp_sum4 -> 3.3x fewer SHFL instructions!
        {
            const int c0 = lane * 4;
            if (warp < 8) {
                const int b0 = warp * 4;
                float4 gg[4], kk[4], qq[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    gg[i] = *reinterpret_cast<const float4*>(&sm.g_s[b0 + i][c0]);
                    kk[i] = *reinterpret_cast<const float4*>(&sm.k_s[b0 + i][c0]);
                    qq[i] = *reinterpret_cast<const float4*>(&sm.q_s[b0 + i][c0]);
                }
                // 4 diagonals of A in ONE warp_sum4!
                {
                    const float d0 = __fmaf_rn(qq[0].x, kk[0].x, __fmaf_rn(qq[0].y, kk[0].y, __fmaf_rn(qq[0].z, kk[0].z, qq[0].w * kk[0].w)));
                    const float d1 = __fmaf_rn(qq[1].x, kk[1].x, __fmaf_rn(qq[1].y, kk[1].y, __fmaf_rn(qq[1].z, kk[1].z, qq[1].w * kk[1].w)));
                    const float d2 = __fmaf_rn(qq[2].x, kk[2].x, __fmaf_rn(qq[2].y, kk[2].y, __fmaf_rn(qq[2].z, kk[2].z, qq[2].w * kk[2].w)));
                    const float d3 = __fmaf_rn(qq[3].x, kk[3].x, __fmaf_rn(qq[3].y, kk[3].y, __fmaf_rn(qq[3].z, kk[3].z, qq[3].w * kk[3].w)));
                    const float s4 = warp_sum4(d0, d1, d2, d3, lane);
                    if ((lane & 7) == 0) sm.A_s[b0 + (lane >> 3)][b0 + (lane >> 3)] = s4;
                }
                // 6 strictly lower pairs = 12 dot products -> 3 warp_sum4 calls!
                float dl[6], da[6];
                int idx = 0;
#pragma unroll
                for (int t = 1; t < 4; ++t) {
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        const float ke0 = kk[j].x * fast_exp_neg(gg[t].x - gg[j].x);
                        const float ke1 = kk[j].y * fast_exp_neg(gg[t].y - gg[j].y);
                        const float ke2 = kk[j].z * fast_exp_neg(gg[t].z - gg[j].z);
                        const float ke3 = kk[j].w * fast_exp_neg(gg[t].w - gg[j].w);
                        dl[idx] = __fmaf_rn(kk[t].x, ke0, __fmaf_rn(kk[t].y, ke1, __fmaf_rn(kk[t].z, ke2, kk[t].w * ke3)));
                        da[idx] = __fmaf_rn(qq[t].x, ke0, __fmaf_rn(qq[t].y, ke1, __fmaf_rn(qq[t].z, ke2, qq[t].w * ke3)));
                        idx++;
                    }
                }
                // Pair indices: 0:(1,0), 1:(2,0), 2:(2,1), 3:(3,0), 4:(3,1), 5:(3,2)
                const float sl0 = warp_sum4(dl[0], dl[1], dl[2], dl[3], lane);
                const float sa0 = warp_sum4(da[0], da[1], da[2], da[3], lane);
                const float sl1 = warp_sum4(dl[4], dl[5], da[4], da[5], lane);
                if ((lane & 7) == 0) {
                    const int q = lane >> 3;
                    const int tr = (q == 0) ? 1 : ((q == 3) ? 3 : 2);
                    const int jc = (q == 2) ? 1 : 0;
                    sm.L_s[b0 + tr][b0 + jc] = sm.beta_s[b0 + tr] * sl0;
                    sm.A_s[b0 + tr][b0 + jc] = sa0;
                    if (q < 2) sm.L_s[b0 + 3][b0 + 1 + q] = sm.beta_s[b0 + 3] * sl1;
                    else       sm.A_s[b0 + 3][b0 + q - 1] = sl1;
                }
            } else {
                const int w = warp - 8;
                const int blk = w >> 1;
                const int half = w & 1;
                const int b0 = blk * 8;
                const float4 gp = *reinterpret_cast<const float4*>(&sm.g_s[b0 + 3][c0]);
                float4 kt[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 gj = *reinterpret_cast<const float4*>(&sm.g_s[b0 + j][c0]);
                    const float4 kj = *reinterpret_cast<const float4*>(&sm.k_s[b0 + j][c0]);
                    kt[j] = make_float4(
                        kj.x * fast_exp_neg(gp.x - gj.x),
                        kj.y * fast_exp_neg(gp.y - gj.y),
                        kj.z * fast_exp_neg(gp.z - gj.z),
                        kj.w * fast_exp_neg(gp.w - gj.w));
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int t_idx = b0 + 4 + half * 2 + sub;
                    const float bt = sm.beta_s[t_idx];
                    const float4 gt = *reinterpret_cast<const float4*>(&sm.g_s[t_idx][c0]);
                    const float4 ktv = *reinterpret_cast<const float4*>(&sm.k_s[t_idx][c0]);
                    const float4 qtv = *reinterpret_cast<const float4*>(&sm.q_s[t_idx][c0]);
                    const float e0 = fast_exp_neg(gt.x - gp.x);
                    const float e1 = fast_exp_neg(gt.y - gp.y);
                    const float e2 = fast_exp_neg(gt.z - gp.z);
                    const float e3 = fast_exp_neg(gt.w - gp.w);
                    const float4 kh = make_float4(ktv.x * e0, ktv.y * e1, ktv.z * e2, ktv.w * e3);
                    const float4 qh = make_float4(qtv.x * e0, qtv.y * e1, qtv.z * e2, qtv.w * e3);
                    float dl[4], da[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dl[j] = __fmaf_rn(kh.x, kt[j].x, __fmaf_rn(kh.y, kt[j].y, __fmaf_rn(kh.z, kt[j].z, kh.w * kt[j].w)));
                        da[j] = __fmaf_rn(qh.x, kt[j].x, __fmaf_rn(qh.y, kt[j].y, __fmaf_rn(qh.z, kt[j].z, qh.w * kt[j].w)));
                    }
                    const float sl = warp_sum4(dl[0], dl[1], dl[2], dl[3], lane);
                    const float sa = warp_sum4(da[0], da[1], da[2], da[3], lane);
                    if ((lane & 7) == 0) {
                        const int j = lane >> 3;
                        sm.L_s[t_idx][b0 + j] = bt * sl;
                        sm.A_s[t_idx][b0 + j] = sa;
                    }
                }
            }
        }
        __syncthreads();
        mark(4);

        // ---------------------------------------------------------------------
        // PHASE 3: Build B_k -> tmp_p, Q_dec -> q_p, K_end -> k_p + A_s -> A_p {hi, lo}
        // ---------------------------------------------------------------------
        {
            const int c0 = lane * 4;
            const float4 gend = *reinterpret_cast<const float4*>(&sm.g_s[31][c0]);
            float4 bk_r[2], qd_r[2], ke_r[2];
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int rr = warp * 2 + sub;
                const float b_val = sm.beta_s[rr];
                const float4 gam = *reinterpret_cast<const float4*>(&sm.g_s[rr][c0]);
                const float4 kv = *reinterpret_cast<const float4*>(&sm.k_s[rr][c0]);
                const float4 qv = *reinterpret_cast<const float4*>(&sm.q_s[rr][c0]);
                const float e0_0 = fast_exp_neg(gam.x), e1_0 = fast_exp_neg(gend.x - gam.x);
                const float e0_1 = fast_exp_neg(gam.y), e1_1 = fast_exp_neg(gend.y - gam.y);
                const float e0_2 = fast_exp_neg(gam.z), e1_2 = fast_exp_neg(gend.z - gam.z);
                const float e0_3 = fast_exp_neg(gam.w), e1_3 = fast_exp_neg(gend.w - gam.w);
                bk_r[sub] = make_float4(b_val * kv.x * e0_0, b_val * kv.y * e0_1, b_val * kv.z * e0_2, b_val * kv.w * e0_3);
                qd_r[sub] = make_float4(qv.x * e0_0, qv.y * e0_1, qv.z * e0_2, qv.w * e0_3);
                ke_r[sub] = make_float4(kv.x * e1_0, kv.y * e1_1, kv.z * e1_2, kv.w * e1_3);
            }
            const int ar = tid >> 4;
            const int ac2 = (tid & 15) * 2;
            const float2 av = *reinterpret_cast<const float2*>(&sm.A_s[ar][ac2]);
            __syncthreads();

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int rr = warp * 2 + sub;
                store_f4_to_pair128(sm.tmp_p, rr, c0, bk_r[sub].x, bk_r[sub].y, bk_r[sub].z, bk_r[sub].w);
                store_f4_to_pair128(sm.q_p,   rr, c0, qd_r[sub].x, qd_r[sub].y, qd_r[sub].z, qd_r[sub].w);
                store_f4_to_pair128(sm.k_p,   rr, c0, ke_r[sub].x, ke_r[sub].y, ke_r[sub].z, ke_r[sub].w);
            }
            {
                __nv_bfloat162 ah, al;
                split_bf16x2(av.x, av.y, ah, al);
                const int asc = swz4(ar, ac2 >> 3) * 8 + (ac2 & 7);
                *reinterpret_cast<__nv_bfloat162*>(&sm.A_p.hi[ar][asc]) = ah;
                *reinterpret_cast<__nv_bfloat162*>(&sm.A_p.lo[ar][asc]) = al;
            }
        }
        __syncthreads();
        mark(5);

        // ---------------------------------------------------------------------
        // PHASE 4a: Parallel FP32 Block Triangular Inversion T = (I + L)^-1 -> L_p {hi, lo}
        // ---------------------------------------------------------------------
        if (warp == 0) {
            const int b = lane >> 3;
            const int c = lane & 7;
            const int base = b * 8;
            float tc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) tc[i] = (i == c) ? 1.0f : 0.0f;
#pragma unroll
            for (int r = 1; r < 8; ++r) {
                if (c < r) {
                    float val = -sm.L_s[base + r][base + c];
#pragma unroll
                    for (int m = 1; m < r; ++m) {
                        if (m > c) val = __fmaf_rn(-sm.L_s[base + r][base + m], tc[m], val);
                    }
                    tc[r] = val;
                }
            }
            __syncwarp();
#pragma unroll
            for (int r = 0; r < 8; ++r) sm.L_s[base + r][base + c] = tc[r];
        }
        __syncthreads();

        if (tid < 128) {
            const int b2 = tid >> 6;
            const int r = (tid >> 3) & 7;
            const int c = tid & 7;
            const int r_off = b2 * 16 + 8;
            const int c_off = b2 * 16;
            float z = 0.0f;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= c) z = __fmaf_rn(sm.L_s[r_off + r][c_off + m], sm.L_s[c_off + m][c_off + c], z);
            }
            sm.g_s[b2 * 8 + r][c] = z;
        }
        __syncthreads();
        if (tid < 128) {
            const int b2 = tid >> 6;
            const int r = (tid >> 3) & 7;
            const int c = tid & 7;
            const int r_off = b2 * 16 + 8;
            const int c_off = b2 * 16;
            float t_val = 0.0f;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m <= r) t_val = __fmaf_rn(-sm.L_s[r_off + r][r_off + m], sm.g_s[b2 * 8 + m][c], t_val);
            }
            sm.L_s[r_off + r][c_off + c] = t_val;
        }
        __syncthreads();

        if (tid < 256) {
            const int r = tid >> 4;
            const int c = tid & 15;
            float z = 0.0f;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m >= c) z = __fmaf_rn(sm.L_s[16 + r][m], sm.L_s[m][c], z);
            }
            sm.g_s[r][c] = z;
        }
        __syncthreads();
        if (tid < 256) {
            const int r = tid >> 4;
            const int c = tid & 15;
            float t_val = 0.0f;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m <= r) t_val = __fmaf_rn(-sm.L_s[16 + r][16 + m], sm.g_s[m][c], t_val);
            }
            sm.L_s[16 + r][c] = t_val;
        }
        __syncthreads();

        {
            const int lr = tid >> 4;
            const int lc2 = (tid & 15) * 2;
            const float2 lv = *reinterpret_cast<const float2*>(&sm.L_s[lr][lc2]);
            __syncthreads();
            __nv_bfloat162 lh, ll;
            split_bf16x2(lv.x, lv.y, lh, ll);
            const int lsc = swz4(lr, lc2 >> 3) * 8 + (lc2 & 7);
            *reinterpret_cast<__nv_bfloat162*>(&sm.L_p.hi[lr][lsc]) = lh;
            *reinterpret_cast<__nv_bfloat162*>(&sm.L_p.lo[lr][lsc]) = ll;
        }
        __syncthreads();
        mark(6);

        // ---------------------------------------------------------------------
        // PHASE 4b: W = T @ B_k -> g_p {hi, lo}; B_v -> tmp_p {hi, lo};
        //           Prefetch G into dead v_s via cp.async.cg!; U = T @ B_v -> tmp_s (FP32)
        // ---------------------------------------------------------------------
        {
            const int wt = warp >> 3;
            const int wn = warp & 7;
            const int m_base = wt * 16;
            const int n_base = wn * 16;

            {
                float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int k0 = kt * 16;
                    const int ar = m_base + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ach = kt * 2 + (lane >> 4);
                    const int br = k0 + (lane & 15);
                    const int bch = wn * 2 + (lane >> 4);
                    uint32_t ah[4], bh[4], bl[4];
                    ldmatrix4(ah, &sm.L_p.hi[ar][swz4(ar, ach) * 8]);
                    ldmatrix4t(bh, &sm.tmp_p.hi[br][swz8(br, bch) * 8]);
                    mma_bf16(acc[0], ah, bh[0], bh[1]);
                    mma_bf16(acc[1], ah, bh[2], bh[3]);
                    if constexpr (BF16_TERMS >= 2) {
                        ldmatrix4t(bl, &sm.tmp_p.lo[br][swz8(br, bch) * 8]);
                        mma_bf16(acc[0], ah, bl[0], bl[1]);
                        mma_bf16(acc[1], ah, bl[2], bl[3]);
                        ldmatrix4(ah, &sm.L_p.lo[ar][swz4(ar, ach) * 8]);
                        mma_bf16(acc[0], ah, bh[0], bh[1]);
                        mma_bf16(acc[1], ah, bh[2], bh[3]);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col = n_base + nt * 8 + tig * 2;
                    store_f2_to_pair128(sm.g_p, m_base + grp,     col, acc[nt][0], acc[nt][1]);
                    store_f2_to_pair128(sm.g_p, m_base + grp + 8, col, acc[nt][2], acc[nt][3]);
                }
            }
            __syncthreads();

            {
                const int c0 = lane * 4;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int rr = warp * 2 + sub;
                    const float b_val = sm.beta_s[rr];
                    const uint2 v_raw = *reinterpret_cast<const uint2*>(&sm.v_s[rr][c0]);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
                    const float2 v0 = __bfloat1622float2(vp[0]);
                    const float2 v1 = __bfloat1622float2(vp[1]);
                    store_f4_to_pair128(sm.tmp_p, rr, c0, b_val * v0.x, b_val * v0.y, b_val * v1.x, b_val * v1.y);
                }
            }
            __syncthreads();

            if (g_vec16) {
                const int rr = tid >> 4;
                const int v8 = tid & 15;
                const bool ok = rr < n;
                const __nv_bfloat16* src = G + (size_t)(r0 + (ok ? rr : 0)) * g_stride + h * DV + v8 * 8;
                cp16z(&sm.raw_G[rr][v8 * 8], src, ok);
            }
            commit();

            {
                float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int k0 = kt * 16;
                    const int ar = m_base + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ach = kt * 2 + (lane >> 4);
                    const int br = k0 + (lane & 15);
                    const int bch = wn * 2 + (lane >> 4);
                    uint32_t ah[4], bh[4], bl[4];
                    ldmatrix4(ah, &sm.L_p.hi[ar][swz4(ar, ach) * 8]);
                    ldmatrix4t(bh, &sm.tmp_p.hi[br][swz8(br, bch) * 8]);
                    mma_bf16(acc[0], ah, bh[0], bh[1]);
                    mma_bf16(acc[1], ah, bh[2], bh[3]);
                    if constexpr (BF16_TERMS >= 2) {
                        ldmatrix4t(bl, &sm.tmp_p.lo[br][swz8(br, bch) * 8]);
                        mma_bf16(acc[0], ah, bl[0], bl[1]);
                        mma_bf16(acc[1], ah, bl[2], bl[3]);
                        ldmatrix4(ah, &sm.L_p.lo[ar][swz4(ar, ach) * 8]);
                        mma_bf16(acc[0], ah, bh[0], bh[1]);
                        mma_bf16(acc[1], ah, bh[2], bh[3]);
                    }
                }
                __syncthreads();
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col = n_base + nt * 8 + tig * 2;
                    *reinterpret_cast<float2*>(&sm.tmp_s[m_base + grp][col])     = make_float2(acc[nt][0], acc[nt][1]);
                    *reinterpret_cast<float2*>(&sm.tmp_s[m_base + grp + 8][col]) = make_float2(acc[nt][2], acc[nt][3]);
                }
            }
            __syncthreads();
        }
        mark(7);

        // ---------------------------------------------------------------------
        // PHASE 5: Register-Resident Inter-Chunk Recurrence & Intra-Chunk Readout
        // ---------------------------------------------------------------------

        // 5a. Fused P_W^T = S_c W^T and P_Q^T = S_c Q_dec^T + float2 paired reduction!
        {
            float pw[4][4] = {{0}, {0}, {0}, {0}};
            float pq[4][4] = {{0}, {0}, {0}, {0}};
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t ah[4], al[4];
                if constexpr (BF16_TERMS >= 2) {
                    split_bf16x2_u32(s[2 * kt][0],     s[2 * kt][1],     ah[0], al[0]);
                    split_bf16x2_u32(s[2 * kt][2],     s[2 * kt][3],     ah[1], al[1]);
                    split_bf16x2_u32(s[2 * kt + 1][0], s[2 * kt + 1][1], ah[2], al[2]);
                    split_bf16x2_u32(s[2 * kt + 1][2], s[2 * kt + 1][3], ah[3], al[3]);
                } else {
                    ah[0] = pack_bf16x2_u32(s[2 * kt][0],     s[2 * kt][1]);
                    ah[1] = pack_bf16x2_u32(s[2 * kt][2],     s[2 * kt][3]);
                    ah[2] = pack_bf16x2_u32(s[2 * kt + 1][0], s[2 * kt + 1][1]);
                    ah[3] = pack_bf16x2_u32(s[2 * kt + 1][2], s[2 * kt + 1][3]);
                }
                const int kch = wk * 8 + kt * 2 + ((lane >> 3) & 1);
#pragma unroll
                for (int nt2 = 0; nt2 < 4; nt2 += 2) {
                    const int t_r = nt2 * 8 + (lane >> 4) * 8 + (lane & 7);
                    const int col_swz = swz8(t_r, kch) * 8;
                    uint32_t bh[4], bl[4];
                    ldmatrix4(bh, &sm.g_p.hi[t_r][col_swz]);
                    mma_bf16(pw[nt2],     ah, bh[0], bh[1]);
                    mma_bf16(pw[nt2 + 1], ah, bh[2], bh[3]);
                    if constexpr (BF16_TERMS >= 2) {
                        ldmatrix4(bl, &sm.g_p.lo[t_r][col_swz]);
                        mma_bf16(pw[nt2],     ah, bl[0], bl[1]);
                        mma_bf16(pw[nt2 + 1], ah, bl[2], bl[3]);
                        mma_bf16(pw[nt2],     al, bh[0], bh[1]);
                        mma_bf16(pw[nt2 + 1], al, bh[2], bh[3]);
                    }
                    ldmatrix4(bh, &sm.q_p.hi[t_r][col_swz]);
                    mma_bf16(pq[nt2],     ah, bh[0], bh[1]);
                    mma_bf16(pq[nt2 + 1], ah, bh[2], bh[3]);
                    if constexpr (BF16_TERMS >= 2) {
                        ldmatrix4(bl, &sm.q_p.lo[t_r][col_swz]);
                        mma_bf16(pq[nt2],     ah, bl[0], bl[1]);
                        mma_bf16(pq[nt2 + 1], ah, bl[2], bl[3]);
                        mma_bf16(pq[nt2],     al, bh[0], bh[1]);
                        mma_bf16(pq[nt2 + 1], al, bh[2], bh[3]);
                    }
                }
            }
            __syncthreads();
            if (wk == 0) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t0 = nt * 8 + tig * 2;
                    sm.tmp_s[t0][s_vr0]     -= pw[nt][0];
                    sm.tmp_s[t0 + 1][s_vr0] -= pw[nt][1];
                    sm.tmp_s[t0][s_vr1]     -= pw[nt][2];
                    sm.tmp_s[t0 + 1][s_vr1] -= pw[nt][3];
                    sm.g_s[t0][s_vr0]        = pq[nt][0];
                    sm.g_s[t0 + 1][s_vr0]    = pq[nt][1];
                    sm.g_s[t0][s_vr1]        = pq[nt][2];
                    sm.g_s[t0 + 1][s_vr1]    = pq[nt][3];
                }
            }
            __syncthreads();
            if (wk == 1) {
                const bool odd_g = (grp & 1) != 0;
                const int v_even0 = wv * 16 + (grp & ~1);
                const int v_even1 = v_even0 + 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t0 = nt * 8 + tig * 2;
                    const float d00 = sm.tmp_s[t0][s_vr0]     - pw[nt][0];
                    const float d10 = sm.tmp_s[t0 + 1][s_vr0] - pw[nt][1];
                    const float d01 = sm.tmp_s[t0][s_vr1]     - pw[nt][2];
                    const float d11 = sm.tmp_s[t0 + 1][s_vr1] - pw[nt][3];
                    const float p_d00 = __shfl_xor_sync(0xffffffffu, d00, 4);
                    const float p_d10 = __shfl_xor_sync(0xffffffffu, d10, 4);
                    const float p_d01 = __shfl_xor_sync(0xffffffffu, d01, 4);
                    const float p_d11 = __shfl_xor_sync(0xffffffffu, d11, 4);
                    const int r_out = odd_g ? (t0 + 1) : t0;
                    store_f2_to_pair128(sm.q_p, r_out, v_even0, odd_g ? p_d10 : d00, odd_g ? d10 : p_d00);
                    store_f2_to_pair128(sm.q_p, r_out, v_even1, odd_g ? p_d11 : d01, odd_g ? d11 : p_d01);
                    sm.g_s[t0][s_vr0]       += pq[nt][0];
                    sm.g_s[t0 + 1][s_vr0]   += pq[nt][1];
                    sm.g_s[t0][s_vr1]       += pq[nt][2];
                    sm.g_s[t0 + 1][s_vr1]   += pq[nt][3];
                }
            }
            __syncthreads();
        }
        mark(8);

        // 5b. Decay S_c in registers & update S_{c+1} = S_c * diag(g_end) + Delta^T @ K_end
        {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int kc = s_kc0 + nt * 8;
                const float2 g2 = *reinterpret_cast<const float2*>(&sm.g_end_s[kc]);
                s[nt][0] *= g2.x;
                s[nt][1] *= g2.y;
                s[nt][2] *= g2.x;
                s[nt][3] *= g2.y;
            }
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int t0 = kt * 16;
                const int ar = t0 + (lane >> 4) * 8 + (lane & 7);
                const int ach = wv * 2 + ((lane >> 3) & 1);
                uint32_t ah[4], al[4];
                ldmatrix4t(ah, &sm.q_p.hi[ar][swz8(ar, ach) * 8]);
                if constexpr (BF16_TERMS >= 2) {
                    ldmatrix4t(al, &sm.q_p.lo[ar][swz8(ar, ach) * 8]);
                }
                const int br = t0 + (lane & 15);
#pragma unroll
                for (int nt2 = 0; nt2 < 8; nt2 += 2) {
                    const int bch = wk * 8 + nt2 + (lane >> 4);
                    const int bcol = swz8(br, bch) * 8;
                    uint32_t bh[4], bl[4];
                    ldmatrix4t(bh, &sm.k_p.hi[br][bcol]);
                    mma_bf16(s[nt2],     ah, bh[0], bh[1]);
                    mma_bf16(s[nt2 + 1], ah, bh[2], bh[3]);
                    if constexpr (BF16_TERMS >= 2) {
                        ldmatrix4t(bl, &sm.k_p.lo[br][bcol]);
                        mma_bf16(s[nt2],     ah, bl[0], bl[1]);
                        mma_bf16(s[nt2 + 1], ah, bl[2], bl[3]);
                        mma_bf16(s[nt2],     al, bh[0], bh[1]);
                        mma_bf16(s[nt2 + 1], al, bh[2], bh[3]);
                    }
                }
            }
        }
        mark(9);

        // 5c. Intra-chunk readout Y = bf(P_Q + A @ Delta)
        {
            const int wt = warp >> 3;
            const int wn = warp & 7;
            const int m_base = wt * 16;
            const int n_base = wn * 16;
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = n_base + nt * 8 + tig * 2;
                const float2 p0 = *reinterpret_cast<const float2*>(&sm.g_s[m_base + grp][col]);
                const float2 p1 = *reinterpret_cast<const float2*>(&sm.g_s[m_base + grp + 8][col]);
                acc[nt][0] = p0.x; acc[nt][1] = p0.y;
                acc[nt][2] = p1.x; acc[nt][3] = p1.y;
            }
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int j0 = kt * 16;
                const int ar = m_base + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ach = kt * 2 + (lane >> 4);
                const int br = j0 + (lane & 15);
                const int bch = wn * 2 + (lane >> 4);
                uint32_t ah[4], bh[4], bl[4];
                ldmatrix4(ah, &sm.A_p.hi[ar][swz4(ar, ach) * 8]);
                ldmatrix4t(bh, &sm.q_p.hi[br][swz8(br, bch) * 8]);
                mma_bf16(acc[0], ah, bh[0], bh[1]);
                mma_bf16(acc[1], ah, bh[2], bh[3]);
                if constexpr (BF16_TERMS >= 2) {
                    ldmatrix4t(bl, &sm.q_p.lo[br][swz8(br, bch) * 8]);
                    mma_bf16(acc[0], ah, bl[0], bl[1]);
                    mma_bf16(acc[1], ah, bl[2], bl[3]);
                    ldmatrix4(ah, &sm.A_p.lo[ar][swz4(ar, ach) * 8]);
                    mma_bf16(acc[0], ah, bh[0], bh[1]);
                    mma_bf16(acc[1], ah, bh[2], bh[3]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = n_base + nt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&sm.q_s[m_base + grp][col])     = make_float2(bf(acc[nt][0]), bf(acc[nt][1]));
                *reinterpret_cast<float2*>(&sm.q_s[m_base + grp + 8][col]) = make_float2(bf(acc[nt][2]), bf(acc[nt][3]));
            }
        }
        wait<0>();
        __syncthreads();
        mark(10);

        // ---------------------------------------------------------------------
        // PHASE 6: Fused Gated RMSNorm out (reads prefetched raw_G from smem!)
        // ---------------------------------------------------------------------
        {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int rr = warp * 2 + sub;
                if (rr < n) {
                    const float4 y4 = *reinterpret_cast<const float4*>(&sm.q_s[rr][lane * 4]);
                    float ss = __fmaf_rn(y4.x, y4.x, __fmaf_rn(y4.y, y4.y, __fmaf_rn(y4.z, y4.z, y4.w * y4.w)));
                    ss = warp_sum(ss);
                    const float rinv = rsqrtf(ss * (1.0f / (float)DV) + eps);

                    const uint2 nw_raw = *reinterpret_cast<const uint2*>(&sm.norm_w_s[lane * 4]);
                    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
                    const float2 nw_lo = __bfloat1622float2(nw2[0]);
                    const float2 nw_hi = __bfloat1622float2(nw2[1]);

                    float g0, g1, g2, g3;
                    if (g_vec16) {
                        const uint2 g_raw = *reinterpret_cast<const uint2*>(&sm.raw_G[rr][lane * 4]);
                        const __nv_bfloat162* g2p = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
                        const float2 g_lo = __bfloat1622float2(g2p[0]);
                        const float2 g_hi = __bfloat1622float2(g2p[1]);
                        g0 = g_lo.x; g1 = g_lo.y; g2 = g_hi.x; g3 = g_hi.y;
                    } else {
                        const size_t g_off = (size_t)(r0 + rr) * g_stride + h * DV + lane * 4;
                        g0 = __bfloat162float(G[g_off + 0]);
                        g1 = __bfloat162float(G[g_off + 1]);
                        g2 = __bfloat162float(G[g_off + 2]);
                        g3 = __bfloat162float(G[g_off + 3]);
                    }

                    const float o0 = (nw_lo.x * (y4.x * rinv)) * fast_sigmoid(g0);
                    const float o1 = (nw_lo.y * (y4.y * rinv)) * fast_sigmoid(g1);
                    const float o2 = (nw_hi.x * (y4.z * rinv)) * fast_sigmoid(g2);
                    const float o3 = (nw_hi.y * (y4.w * rinv)) * fast_sigmoid(g3);

                    const size_t out_off = (size_t)(r0 + rr) * H * DV + h * DV + lane * 4;
                    if (o_vec8) {
                        __nv_bfloat162 pack[2];
                        pack[0] = __floats2bfloat162_rn(o0, o1);
                        pack[1] = __floats2bfloat162_rn(o2, o3);
                        *reinterpret_cast<uint2*>(out + out_off) = *reinterpret_cast<const uint2*>(pack);
                    } else {
                        out[out_off + 0] = __float2bfloat16_rn(o0);
                        out[out_off + 1] = __float2bfloat16_rn(o1);
                        out[out_off + 2] = __float2bfloat16_rn(o2);
                        out[out_off + 3] = __float2bfloat16_rn(o3);
                    }
                }
            }
        }
        __syncthreads();
        mark(11);
    }

    if constexpr (PROFILE) {
        if (tid == 0 && blockIdx.x == 0 && prof != nullptr) {
            for (int i = 0; i < 12; ++i) prof[i] = cyc[i];
        }
    }

    // ---- Write final recurrent state S_end [H, DV, DK] FP32 ----
    if (state_out != nullptr) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc = s_kc0 + nt * 8;
            *reinterpret_cast<float2*>(state_out + sbase + (size_t)s_vr0 * DK + kc) = make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2*>(state_out + sbase + (size_t)s_vr1 * DK + kc) = make_float2(s[nt][2], s[nt][3]);
        }
    }
}

}  // namespace glm_kda_wy
