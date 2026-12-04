// W3-4 (L4c-Exact): Bit-Exact (memcmp == 0) Batched Multi-Stream KDA Decode Kernel.
// Compiled in glm_kda.cu with -O3 --fmad=false.
// Grid: (H, 1, S) for S <= 16 concurrent decode segments; Block: (1024, 1, 1); 0 spills.
// Receives per-segment pointers & row ranges by value in cuda.Args (1,152 B <= 2,048 B limit; zero H2D copies).
// Preserves exact st.proj[0..rows-1][0..3*H*DK-1] writes for Forward.commit's convShift, exact k/v/g/b replay saves,
// exact out BF16 and state_out FP32 (memcmp == 0 against stock cuMemcpyDtoDAsync + chain / prep+step+out).
// Zero const __restrict__ on producer-written buffers.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct tf_glm_kda_seg {
    uint64_t conv;
    uint64_t state_in;
    uint64_t state_out;
    uint64_t proj_dst;
    uint64_t k_save;
    uint64_t v_save;
    uint64_t g_save;
    uint64_t b_save;
    int32_t row0;
    int32_t rows;
};
static_assert(sizeof(tf_glm_kda_seg) == 72, "tf_glm_kda_seg ABI must match Zig extern struct");

constexpr int TF_GLM_KDA_MAX_BATCH_SEGS = 16;

struct tf_glm_kda_batch_segs {
    tf_glm_kda_seg seg[TF_GLM_KDA_MAX_BATCH_SEGS];
};
static_assert(sizeof(tf_glm_kda_batch_segs) == 1152, "tf_glm_kda_batch_segs ABI must match Zig extern struct");

namespace glm_kda_batch {

__device__ __forceinline__ void batch_chain_body(
        int H, const __nv_bfloat16* P, int p_stride, int b_off,
        const __nv_bfloat16* A, int a_stride, const __nv_bfloat16* G, int g_stride,
        const float* cw, const float* a_log, const float* dt_bias,
        const __nv_bfloat16* norm_w, float eps, float lower,
        __nv_bfloat16* out, const tf_glm_kda_batch_segs& segs) {
    const int C = 3 * H * DK;
    const int h = blockIdx.x;
    const int s_idx = blockIdx.z;
    const tf_glm_kda_seg seg = segs.seg[s_idx];
    const int rows = seg.rows;
    if (rows <= 0) return;

    const __nv_bfloat16* P_seg = P + (size_t)seg.row0 * p_stride;
    const __nv_bfloat16* A_seg = A + (size_t)seg.row0 * a_stride;
    const __nv_bfloat16* G_seg = G + (size_t)seg.row0 * g_stride;
    __nv_bfloat16* out_seg = out + (size_t)seg.row0 * H * DV;

    const __nv_bfloat16* cs = reinterpret_cast<const __nv_bfloat16*>(seg.conv);
    const float* state_in = reinterpret_cast<const float*>(seg.state_in);
    float* state_out = reinterpret_cast<float*>(seg.state_out);
    __nv_bfloat16* proj_dst = reinterpret_cast<__nv_bfloat16*>(seg.proj_dst);
    float* k_save = reinterpret_cast<float*>(seg.k_save);
    __nv_bfloat16* v_save = reinterpret_cast<__nv_bfloat16*>(seg.v_save);
    float* g_save = reinterpret_cast<float*>(seg.g_save);
    float* b_save = reinterpret_cast<float*>(seg.b_save);

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ __align__(16) float qs[DK], ks[DK], vs[DV], ys[DV], gs[DK];
    __shared__ float beta_s, rinv;
    int c = -1;
    if (t < 3 * DK) c = (t / DK) * H * DK + h * DK + (t % DK);

    float s[4][4];
    const size_t sbase = (size_t)h * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i];

    const float decay_rate = expf(a_log[h]);

    for (int r = 0; r < rows; ++r) {
        if (c >= 0) {
            const __nv_bfloat16 cur_p = P_seg[(size_t)r * p_stride + c];
            // Preserve st.proj[r][c] for Forward.commit's convShift (0..3*H*DK-1 partitioned disjointly across h)
            if (proj_dst != nullptr) proj_dst[(size_t)r * p_stride + c] = cur_p;
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) {
                const int at = r + tap;
                const __nv_bfloat16 xb = (tap == TAPS - 1)
                    ? cur_p
                    : (at < TAPS - 1 ? cs[(size_t)at * C + c]
                                     : P_seg[(size_t)(at - (TAPS - 1)) * p_stride + c]);
                acc = acc + cw[(size_t)c * TAPS + tap] * __bfloat162float(xb);
            }
            const float act = bf(acc / (1.0f + expf(-acc)));
            if (t < DK) qs[t] = act;
            else if (t < 2 * DK) ks[t - DK] = act;
            else vs[t - 2 * DK] = act;
        } else if (t >= 512 && t < 512 + DK) {
            const int i = t - 512;
            const float a = __bfloat162float(A_seg[(size_t)r * a_stride + h * DK + i]) + dt_bias[h * DK + i];
            gs[i] = expf(lower * sigmoidf_(decay_rate * a));
        } else if (t == 1023) {
            beta_s = bf(sigmoidf_(__bfloat162float(P_seg[(size_t)r * p_stride + b_off + h])));
        }
        __syncthreads();
        if (warp < 2) {
            float* x = warp == 0 ? qs : ks;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { v4[i] = x[lane * 4 + i]; ss = ss + v4[i] * v4[i]; }
            ss = warp_sum(ss);
            const float inv = 1.0f / sqrtf(ss + 1e-6f);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = v4[i] * inv;
                if (warp == 0) y = y * (1.0f / sqrtf((float)DK));
                x[lane * 4 + i] = y;
            }
        }
        __syncthreads();
        const float beta = beta_s;
        const float4 k4 = reinterpret_cast<const float4*>(ks)[lane];
        const float4 q4 = reinterpret_cast<const float4*>(qs)[lane];
        const float4 g4 = reinterpret_cast<const float4*>(gs)[lane];
        const float4 v4 = reinterpret_cast<const float4*>(vs)[warp];
        float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
        float gg[4] = {g4.x, g4.y, g4.z, g4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w};
        update4(s, kk, gg, vv, beta, lane);
        float part[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            part[j] = o;
        }
        const float o = warp_sum4(part, lane);
        if ((lane & 7) == 0) ys[warp * 4 + (lane >> 3)] = bf(o);
        if (k_save != nullptr) {
            const size_t base = ((size_t)r * H + h) * DK;
            if (t < DK) { k_save[base + t] = ks[t]; g_save[base + t] = gs[t]; }
            if (t >= DK && t < DK + DV) v_save[base + t - DK] = __float2bfloat16_rn(vs[t - DK]);
            if (t == 0) b_save[r * H + h] = beta;
        }
        __syncthreads();
        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float y = ys[lane * 4 + i]; ss = ss + y * y; }
            ss = warp_sum(ss);
            if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
        }
        __syncthreads();
        if (t < DV) {
            const float yn = ys[t] * rinv;
            const float yw = __bfloat162float(norm_w[t]) * yn;
            const float gate = __bfloat162float(G_seg[(size_t)r * g_stride + h * DV + t]);
            out_seg[(size_t)r * H * DV + h * DV + t] = __float2bfloat16_rn(yw * sigmoidf_(gate));
        }
        if (r + 1 < rows) __syncthreads();
    }
    if (state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
    }
}

}  // namespace glm_kda_batch
