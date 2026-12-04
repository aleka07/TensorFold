// W3-3 (L7b-Exact): Bit-Exact (memcmp == 0) Single-Kernel Fused Serial KDA Prefill.
// Compiled in glm_kda.cu with -O3 --fmad=false.
// Grid: (H, 1, 1), Block: (1024, 1, 1), static smem = 45,888 B (< 48 KB), 0 spills.
// Eliminates all intermediate global buffers (q_out, k_save, v_save, g_save, b_save, y_out: 269 MB/L at M=4096)
// and reads P once per row via a 3-row carry buffer while preserving exact prep+step+out arithmetic bit-for-bit.
// Leaves P (for convShift) and state_in untouched; zero const __restrict__ on producer-written buffers.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace glm_kda_exact {

constexpr int FUSED_TR = 16;
constexpr int FUSED_SMEM_BYTES = 6144 + 512 + 2304 + FUSED_TR * 4 + FUSED_TR * 2304; // 45,888 B

template <int TR>
__device__ __forceinline__ void fused_prefill_body(
        int H, const __nv_bfloat16* P, int p_stride, int b_off,
        const __nv_bfloat16* A, int a_stride, const __nv_bfloat16* G, int g_stride,
        const __nv_bfloat16* cs, const float* cw,
        const float* state_in, const float* a_log, const float* dt_bias,
        const __nv_bfloat16* norm_w, float eps, float lower, int rows,
        __nv_bfloat16* out, float* state_out, unsigned char* smem_base) {
    static_assert(TR >= TAPS - 1, "TR must be >= TAPS - 1 so p_prev shifts purely from p_tile");
    constexpr int NT = 1024;
    const int C = 3 * H * DK;
    const int h = blockIdx.x;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;

    float* cw_sh = reinterpret_cast<float*>(smem_base);                              // 6,144 B
    float* dt_sh = cw_sh + 3 * DK * TAPS;                                            //   512 B
    __nv_bfloat16* p_prev = reinterpret_cast<__nv_bfloat16*>(dt_sh + DK);            // 2,304 B
    float* bt = reinterpret_cast<float*>(p_prev + (TAPS - 1) * 3 * DK);              //    64 B
    float* qt = bt + TR;                                                             // 8,192 B
    float* kt = qt + TR * DK;                                                        // 8,192 B
    float* vt = kt + TR * DK;                                                        // 8,192 B
    unsigned char* ubase = reinterpret_cast<unsigned char*>(vt + TR * DV);
    __nv_bfloat16* p_tile = reinterpret_cast<__nv_bfloat16*>(ubase);                 // 12,288 B
    float* gt = reinterpret_cast<float*>(ubase);                                     //  8,192 B
    __nv_bfloat16* ys = reinterpret_cast<__nv_bfloat16*>(gt + TR * DK);              //  4,096 B

    const bool p_aligned = ((p_stride & 7) == 0) && (((uintptr_t)P & 15) == 0);
    const bool a_aligned = ((a_stride & 3) == 0) && (((uintptr_t)A & 7) == 0);
    const bool g_aligned = ((g_stride & 3) == 0) && (((uintptr_t)G & 7) == 0);
    const bool o_aligned = (((uintptr_t)out & 7) == 0);

    for (int idx = t; idx < 3 * DK * TAPS; idx += NT) {
        const int ch = idx / TAPS, tap = idx % TAPS;
        const int c = (ch / DK) * H * DK + h * DK + (ch % DK);
        cw_sh[idx] = cw[(size_t)c * TAPS + tap];
    }
    if (t < DK) dt_sh[t] = dt_bias[h * DK + t];
    for (int idx = t; idx < (TAPS - 1) * 3 * DK; idx += NT) {
        const int row = idx / (3 * DK), ch = idx % (3 * DK);
        const int c = (ch / DK) * H * DK + h * DK + (ch % DK);
        p_prev[idx] = cs[(size_t)row * C + c];
    }
    float nw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) nw[i] = __bfloat162float(norm_w[lane * 4 + i]);

    float s[4][4];
    const size_t sbase = (size_t)h * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i];

    const float decay_rate = expf(a_log[h]);

    for (int r0 = 0; r0 < rows; r0 += TR) {
        const int n = rows - r0 < TR ? rows - r0 : TR;
        __syncthreads();

        // Phase A: Load n rows of P (q|k|v for head h) into p_tile + load beta into bt
        if (p_aligned) {
            for (int idx = t; idx < n * 48; idx += NT) {
                const int rr = idx / 48;
                const int seg = (idx % 48) / 16;
                const int v8 = (idx % 48) % 16;
                const int c = seg * H * DK + h * DK + v8 * 8;
                *reinterpret_cast<uint4*>(p_tile + (rr * 3 + seg) * DK + v8 * 8) =
                    *reinterpret_cast<const uint4*>(P + (size_t)(r0 + rr) * p_stride + c);
            }
        } else {
            for (int idx = t; idx < n * 3 * DK; idx += NT) {
                const int rr = idx / (3 * DK), ch = idx % (3 * DK);
                const int c = (ch / DK) * H * DK + h * DK + (ch % DK);
                p_tile[idx] = P[(size_t)(r0 + rr) * p_stride + c];
            }
        }
        if (t < n) bt[t] = bf(sigmoidf_(__bfloat162float(P[(size_t)(r0 + t) * p_stride + b_off + h])));
        __syncthreads();

        // Phase B: 4-tap conv + SiLU + bf() into qt, kt, vt
        for (int idx = t; idx < n * 3 * DK; idx += NT) {
            const int rr = idx / (3 * DK), ch = idx % (3 * DK);
            const float* cwp = cw_sh + ch * TAPS;
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) {
                const int at = rr + tap;
                const __nv_bfloat16 xb = at < (TAPS - 1)
                    ? p_prev[at * (3 * DK) + ch]
                    : p_tile[(at - (TAPS - 1)) * (3 * DK) + ch];
                acc = acc + cwp[tap] * __bfloat162float(xb);
            }
            const float act = bf(acc / (1.0f + expf(-acc)));
            if (ch < DK) qt[rr * DK + ch] = act;
            else if (ch < 2 * DK) kt[rr * DK + (ch - DK)] = act;
            else vt[rr * DV + (ch - 2 * DK)] = act;
        }
        __syncthreads();

        // Carry last (TAPS - 1) rows into p_prev before reusing p_tile union for gt + ys
        if (r0 + n < rows) {
            for (int idx = t; idx < (TAPS - 1) * 48; idx += NT) {
                const int j = idx / 48, v = idx % 48;
                reinterpret_cast<uint4*>(p_prev)[j * 48 + v] =
                    reinterpret_cast<const uint4*>(p_tile)[(n + j - (TAPS - 1)) * 48 + v];
            }
            __syncthreads();
        }

        // Phase C: Compute per-channel decay gt from A + dt_bias and L2-normalize qt & kt in parallel
        if (a_aligned) {
            for (int idx = t; idx < n * 32; idx += NT) {
                const int rr = idx >> 5, v4 = idx & 31;
                const uint2 au = *reinterpret_cast<const uint2*>(A + (size_t)(r0 + rr) * a_stride + h * DK + v4 * 4);
                const __nv_bfloat16* ap = reinterpret_cast<const __nv_bfloat16*>(&au);
                const float* dp = dt_sh + v4 * 4;
                float gv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    gv[i] = expf(lower * sigmoidf_(decay_rate * (__bfloat162float(ap[i]) + dp[i])));
                reinterpret_cast<float4*>(gt + rr * DK)[v4] = make_float4(gv[0], gv[1], gv[2], gv[3]);
            }
        } else {
            for (int idx = t; idx < n * DK; idx += NT) {
                const int rr = idx / DK, i = idx % DK;
                const float a = __bfloat162float(A[(size_t)(r0 + rr) * a_stride + h * DK + i]) + dt_sh[i];
                gt[rr * DK + i] = expf(lower * sigmoidf_(decay_rate * a));
            }
        }
        for (int widx = warp; widx < 2 * n; widx += 32) {
            const bool is_q = (widx < n);
            const int rr = is_q ? widx : (widx - n);
            float* x = (is_q ? qt : kt) + rr * DK;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { v4[i] = x[lane * 4 + i]; ss = ss + v4[i] * v4[i]; }
            ss = warp_sum(ss);
            const float inv = 1.0f / sqrtf(ss + 1e-6f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = v4[i] * inv;
                if (is_q) y = y * (1.0f / sqrtf((float)DK));
                x[lane * 4 + i] = y;
            }
        }
        __syncthreads();

        // Phase D: Serial delta-rule recurrence (exact update4 + warp_sum4)
        for (int rr = 0; rr < n; ++rr) {
            const float4 k4 = reinterpret_cast<const float4*>(kt + rr * DK)[lane];
            const float4 q4 = reinterpret_cast<const float4*>(qt + rr * DK)[lane];
            const float4 g4 = reinterpret_cast<const float4*>(gt + rr * DK)[lane];
            const float4 v4 = reinterpret_cast<const float4*>(vt + rr * DV)[warp];
            float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
            float gg[4] = {g4.x, g4.y, g4.z, g4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w};
            update4(s, kk, gg, vv, bt[rr], lane);
            float part[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
                part[j] = o;
            }
            const float o = warp_sum4(part, lane);
            if ((lane & 7) == 0)
                ys[rr * DV + warp * 4 + (lane >> 3)] = __float2bfloat16_rn(o);
        }
        __syncthreads();

        // Phase E: Batch gated RMSNorm out (1 warp per token)
        if (warp < n) {
            const int rr = warp;
            const __nv_bfloat16* yp = ys + rr * DV + lane * 4;
            float yv[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { yv[i] = __bfloat162float(yp[i]); ss = ss + yv[i] * yv[i]; }
            ss = warp_sum(ss);
            const float rinv = 1.0f / sqrtf(ss / (float)DV + eps);
            __nv_bfloat16 g4b[4];
            if (g_aligned) {
                const uint2 gu = *reinterpret_cast<const uint2*>(G + (size_t)(r0 + rr) * g_stride + h * DV + lane * 4);
                *reinterpret_cast<uint2*>(g4b) = gu;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) g4b[i] = G[(size_t)(r0 + rr) * g_stride + h * DV + lane * 4 + i];
            }
            __nv_bfloat16 o4b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float yn = yv[i] * rinv;
                const float yw = nw[i] * yn;
                const float gate = __bfloat162float(g4b[i]);
                o4b[i] = __float2bfloat16_rn(yw * sigmoidf_(gate));
            }
            const size_t obase = ((size_t)(r0 + rr) * H + h) * DV + lane * 4;
            if (o_aligned) {
                *reinterpret_cast<uint2*>(out + obase) = *reinterpret_cast<const uint2*>(o4b);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) out[obase + i] = o4b[i];
            }
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
    }
}

}  // namespace glm_kda_exact
