// latent.py's BF16 absorb, expand and cache write by hand (the MLA layers' 512-wide latent, 256-wide heads).
#pragma once

#include "common/qmm_frag.cuh"
#include "glm_pdl.cuh"

#include "glm_triton.cuh"

using namespace glm_triton;

// W3-1 (L2a-Exact): Bit-exact multi-row register-blocked absorb_q & expand_v (decode/general)
// plus zero-SHFL transposed FP32-smem SGEMM-style bit-exact prompt kernels (100.000% memcmp == 0).
namespace glm_latent_exact {

__device__ __forceinline__ void unpack8(uint4 u, float dst[8]) {
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
  for (int j = 0; j < 8; ++j) dst[j] = bf(h[j]);
}

__device__ __forceinline__ void fma4x4_first(float (&dst)[4][4], float4 o, float4 w) {
  dst[0][0] = fmul(w.x, o.x); dst[0][1] = fmul(w.y, o.x); dst[0][2] = fmul(w.z, o.x); dst[0][3] = fmul(w.w, o.x);
  dst[1][0] = fmul(w.x, o.y); dst[1][1] = fmul(w.y, o.y); dst[1][2] = fmul(w.z, o.y); dst[1][3] = fmul(w.w, o.y);
  dst[2][0] = fmul(w.x, o.z); dst[2][1] = fmul(w.y, o.z); dst[2][2] = fmul(w.z, o.z); dst[2][3] = fmul(w.w, o.z);
  dst[3][0] = fmul(w.x, o.w); dst[3][1] = fmul(w.y, o.w); dst[3][2] = fmul(w.z, o.w); dst[3][3] = fmul(w.w, o.w);
}

__device__ __forceinline__ void fma4x4_acc(float (&dst)[4][4], float4 o, float4 w) {
  dst[0][0] = __fmaf_rn(w.x, o.x, dst[0][0]); dst[0][1] = __fmaf_rn(w.y, o.x, dst[0][1]);
  dst[0][2] = __fmaf_rn(w.z, o.x, dst[0][2]); dst[0][3] = __fmaf_rn(w.w, o.x, dst[0][3]);
  dst[1][0] = __fmaf_rn(w.x, o.y, dst[1][0]); dst[1][1] = __fmaf_rn(w.y, o.y, dst[1][1]);
  dst[1][2] = __fmaf_rn(w.z, o.y, dst[1][2]); dst[1][3] = __fmaf_rn(w.w, o.y, dst[1][3]);
  dst[2][0] = __fmaf_rn(w.x, o.z, dst[2][0]); dst[2][1] = __fmaf_rn(w.y, o.z, dst[2][1]);
  dst[2][2] = __fmaf_rn(w.z, o.z, dst[2][2]); dst[2][3] = __fmaf_rn(w.w, o.z, dst[2][3]);
  dst[3][0] = __fmaf_rn(w.x, o.w, dst[3][0]); dst[3][1] = __fmaf_rn(w.y, o.w, dst[3][1]);
  dst[3][2] = __fmaf_rn(w.z, o.w, dst[3][2]); dst[3][3] = __fmaf_rn(w.w, o.w, dst[3][3]);
}

__device__ __forceinline__ void add4x4(float (&dst)[4][4], const float (&a)[4][4], const float (&b)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[i][j] = __fadd_rn(a[i][j], b[i][j]);
}

}  // namespace glm_latent_exact

// latent._absorb_q(_rows), block (head, 32 latent columns, row block) of 128 threads; rows per block change no bits.
// Register-blocks RBLK=4 rows with double-buffered q_sh/red_sh (1 sync per 4 rows, coalesced uint4 loads & 64B stores).
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_absorb_q(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa, int64_t rows, int64_t heads,
                    int64_t rb) {
  glm_pdl::enter();
  constexpr int D = 256, LW = 512, RBLK = 4;
  __shared__ __align__(16) __nv_bfloat16 q_sh[2][RBLK][D];
  __shared__ __align__(16) float red_sh[2][RBLK][4][32];
  const int t = threadIdx.x, k0 = t >> 2, nq = t & 3, warp = t >> 5, lane = t & 31;
  const int64_t h = blockIdx.x, n_base = (int64_t)blockIdx.y * 32, n0 = n_base + nq * 8;
  const int64_t r0 = (int64_t)blockIdx.z * rb;
  const int64_t r_end = (r0 + rb < rows) ? (r0 + rb) : rows;
  if (r0 >= r_end) return;

  float wf[8][8];
#pragma unroll
  for (int rep = 0; rep < 8; ++rep) {
    const uint4 u = *reinterpret_cast<const uint4*>(wk + (h * D + k0 + 32 * rep) * LW + n0);
    glm_latent_exact::unpack8(u, wf[rep]);
  }

  auto stage_q = [&](int buf, int64_t r_start) {
    constexpr int TOTAL_VECS = RBLK * (D / 8);
#pragma unroll
    for (int idx = t; idx < TOTAL_VECS; idx += 128) {
      const int m = idx >> 5;
      const int vc = idx & 31;
      *reinterpret_cast<uint4*>(&q_sh[buf][m][vc * 8]) =
          *reinterpret_cast<const uint4*>(q + ((r_start + m) * heads + h) * D + vc * 8);
    }
  };

  int64_t r = r0;
  int iter = 0;
  if (r + RBLK <= r_end) {
    stage_q(0, r);
    __syncthreads();
    for (; r + RBLK <= r_end; r += RBLK, ++iter) {
      const int cur = iter & 1, nxt = cur ^ 1;
      float acc[RBLK][8];
      {
#pragma unroll
        for (int m = 0; m < RBLK; ++m) {
          const float qv = bf(q_sh[cur][m][k0 + 32]);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[m][j] = fmul(wf[1][j], qv);
        }
      }
      {
#pragma unroll
        for (int m = 0; m < RBLK; ++m) {
          const float qv = bf(q_sh[cur][m][k0]);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[m][j] = __fmaf_rn(wf[0][j], qv, acc[m][j]);
        }
      }
#pragma unroll
      for (int rep = 2; rep < 8; ++rep) {
#pragma unroll
        for (int m = 0; m < RBLK; ++m) {
          const float qv = bf(q_sh[cur][m][k0 + 32 * rep]);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[m][j] = __fmaf_rn(wf[rep][j], qv, acc[m][j]);
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int m = 0; m < RBLK; ++m) {
          float a = acc[m][j];
          a = a + __shfl_xor_sync(0xffffffffu, a, 16);
          a = a + __shfl_xor_sync(0xffffffffu, a, 8);
          a = a + __shfl_xor_sync(0xffffffffu, a, 4);
          if ((t & 28) == 0) red_sh[cur][m][warp][nq * 8 + j] = a;
        }
      }
      if (r + 2 * RBLK <= r_end) stage_q(nxt, r + RBLK);
      __syncthreads();
      const float s0 = red_sh[cur][warp][0][lane];
      const float s1 = red_sh[cur][warp][1][lane];
      const float s2 = red_sh[cur][warp][2][lane];
      const float s3 = red_sh[cur][warp][3][lane];
      qa[((r + warp) * heads + h) * LW + n_base + lane] = __float2bfloat16_rn(__fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3)));
    }
    if (r < r_end) __syncthreads();
  }
  for (; r < r_end; ++r) {
    float qv[8];
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) qv[rep] = bf(q[(r * heads + h) * D + k0 + 32 * rep]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float a = fmul(wf[1][j], qv[1]);
      a = __fmaf_rn(wf[0][j], qv[0], a);
#pragma unroll
      for (int rep = 2; rep < 8; ++rep) a = __fmaf_rn(wf[rep][j], qv[rep], a);
      a = a + __shfl_xor_sync(0xffffffffu, a, 16);
      a = a + __shfl_xor_sync(0xffffffffu, a, 8);
      a = a + __shfl_xor_sync(0xffffffffu, a, 4);
      if ((t & 28) == 0) red_sh[0][0][warp][nq * 8 + j] = a;
    }
    __syncthreads();
    if (warp == 0) {
      const float s0 = red_sh[0][0][0][lane];
      const float s1 = red_sh[0][0][1][lane];
      const float s2 = red_sh[0][0][2][lane];
      const float s3 = red_sh[0][0][3][lane];
      qa[(r * heads + h) * LW + n_base + lane] = __float2bfloat16_rn(__fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3)));
    }
    __syncthreads();
  }
}

// latent._expand_v(_rows), block (head, 16 outputs, row block) of 128 threads: o . wv by fma, lanes xor 16 .. 1.
// Register-blocks RBLK=8 rows with double-buffered red_sh (1 sync per 8 rows, coalesced uint4 loads & all-thread stores).
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_expand_v(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out, int64_t rows,
                    int64_t heads, int64_t rb) {
  glm_pdl::enter();
  constexpr int DV = 256, LW = 512, RBLK = 8;
  __shared__ __align__(16) float red_sh[2][RBLK][2][16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, kb = (warp & 1) * 256 + lane * 8, nb = warp >> 1;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 16, r0 = (int64_t)blockIdx.z * rb;
  const int64_t r_end = (r0 + rb < rows) ? (r0 + rb) : rows;
  if (r0 >= r_end) return;

  float wf[8][8];
#pragma unroll
  for (int rep = 0; rep < 8; ++rep) {
    const uint4 u = *reinterpret_cast<const uint4*>(wv + (h * DV + n0 + nb + 2 * rep) * LW + kb);
    glm_latent_exact::unpack8(u, wf[rep]);
  }

  int64_t r = r0;
  int iter = 0;
  for (; r + RBLK <= r_end; r += RBLK, ++iter) {
    const int cur = iter & 1;
    uint4 ou[RBLK];
#pragma unroll
    for (int m = 0; m < RBLK; ++m) ou[m] = *reinterpret_cast<const uint4*>(ol + ((r + m) * heads + h) * LW + kb);
#pragma unroll
    for (int m0 = 0; m0 < RBLK; m0 += 4) {
      float ov[4][8];
#pragma unroll
      for (int k = 0; k < 4; ++k) glm_latent_exact::unpack8(ou[m0 + k], ov[k]);
#pragma unroll
      for (int rep = 0; rep < 8; ++rep) {
        float a[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = fmul(wf[rep][1], ov[k][1]);
#pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = __fmaf_rn(wf[rep][0], ov[k][0], a[k]);
#pragma unroll
        for (int j = 2; j < 8; ++j) {
#pragma unroll
          for (int k = 0; k < 4; ++k) a[k] = __fmaf_rn(wf[rep][j], ov[k][j], a[k]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          a[k] = a[k] + __shfl_xor_sync(0xffffffffu, a[k], 16);
          a[k] = a[k] + __shfl_xor_sync(0xffffffffu, a[k], 8);
          a[k] = a[k] + __shfl_xor_sync(0xffffffffu, a[k], 4);
          a[k] = a[k] + __shfl_xor_sync(0xffffffffu, a[k], 2);
          a[k] = a[k] + __shfl_xor_sync(0xffffffffu, a[k], 1);
          if (lane == 0) red_sh[cur][m0 + k][warp & 1][nb + 2 * rep] = a[k];
        }
      }
    }
    __syncthreads();
    const int m = t >> 4, col = t & 15;
    out[((r + m) * heads + h) * DV + n0 + col] = __float2bfloat16_rn(__fadd_rn(red_sh[cur][m][0][col], red_sh[cur][m][1][col]));
  }
  if (iter > 0 && r < r_end) __syncthreads();
  for (; r < r_end; ++r) {
    float o[8];
    glm_latent_exact::unpack8(*reinterpret_cast<const uint4*>(ol + (r * heads + h) * LW + kb), o);
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) {
      float a = fmul(wf[rep][1], o[1]);
      a = __fmaf_rn(wf[rep][0], o[0], a);
#pragma unroll
      for (int j = 2; j < 8; ++j) a = __fmaf_rn(wf[rep][j], o[j], a);
      a = a + __shfl_xor_sync(0xffffffffu, a, 16);
      a = a + __shfl_xor_sync(0xffffffffu, a, 8);
      a = a + __shfl_xor_sync(0xffffffffu, a, 4);
      a = a + __shfl_xor_sync(0xffffffffu, a, 2);
      a = a + __shfl_xor_sync(0xffffffffu, a, 1);
      if (lane == 0) red_sh[0][0][warp & 1][nb + 2 * rep] = a;
    }
    __syncthreads();
    if (t < 16) out[(r * heads + h) * DV + n0 + t] = __float2bfloat16_rn(__fadd_rn(red_sh[0][0][0][t], red_sh[0][0][1][t]));
    __syncthreads();
  }
}

// W3-1 (L2a-Exact) Prompt absorb_q: Zero-SHFL transposed FP32-smem 4x4 outer-product kernel.
// Grid: (LW/64 = 8, cdiv(rows, 32), heads), Block: 128 (3 CTAs/SM, 32 KiB static smem, 0 spills, memcmp == 0).
extern "C" __global__ void __launch_bounds__(128, 3)
    tf_glm_absorb_q_exact(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa,
                          int64_t rows, int64_t heads) {
  glm_pdl::enter();
  constexpr int D = 256, LW = 512, BM = 32, BN = 64, THREADS = 128;
  __shared__ __align__(128) float q_sh[8][8][BM];
  __shared__ __align__(128) float wk_sh[8][8][BN];
  __shared__ __align__(128) float acc_sh[BM][BN];

  const int t = threadIdx.x;
  const int ty = t >> 4, tx = t & 15;
  const int64_t n0 = (int64_t)blockIdx.x * BN;
  const int64_t m0 = (int64_t)blockIdx.y * BM;
  const int64_t h  = (int64_t)blockIdx.z;
  const __nv_bfloat16* wk_h = wk + h * D * LW + n0;

  auto eval_l = [&](int l, float (&dst)[4][4]) {
    {
      const float4 o = *reinterpret_cast<const float4*>(&q_sh[l][1][ty * 4]);
      const float4 w = *reinterpret_cast<const float4*>(&wk_sh[l][1][tx * 4]);
      glm_latent_exact::fma4x4_first(dst, o, w);
    }
    {
      const float4 o = *reinterpret_cast<const float4*>(&q_sh[l][0][ty * 4]);
      const float4 w = *reinterpret_cast<const float4*>(&wk_sh[l][0][tx * 4]);
      glm_latent_exact::fma4x4_acc(dst, o, w);
    }
#pragma unroll
    for (int rep = 2; rep < 8; ++rep) {
      const float4 o = *reinterpret_cast<const float4*>(&q_sh[l][rep][ty * 4]);
      const float4 w = *reinterpret_cast<const float4*>(&wk_sh[l][rep][tx * 4]);
      glm_latent_exact::fma4x4_acc(dst, o, w);
    }
  };

  auto eval_quad = [&](int l0, int l1, int l2, int l3, float (&dst)[4][4]) {
    float a0[4][4], p[4][4];
    eval_l(l0, dst);
    eval_l(l1, p);
    glm_latent_exact::add4x4(dst, dst, p);
    eval_l(l2, a0);
    eval_l(l3, p);
    glm_latent_exact::add4x4(a0, a0, p);
    glm_latent_exact::add4x4(dst, dst, a0);
  };

  constexpr int W_ORDER[4] = {0, 2, 1, 3};
  float sw[4][4];

  for (int wi = 0; wi < 4; ++wi) {
    const int w_grp = W_ORDER[wi];
    if (wi > 0) __syncthreads();
#pragma unroll
    for (int idx = t; idx < BM * 8; idx += THREADS) {
      const int m = idx & (BM - 1);
      const int rep = idx / BM;
      const int64_t gr = m0 + m;
      if (gr < rows) {
        const uint4 u = *reinterpret_cast<const uint4*>(q + (gr * heads + h) * D + rep * 32 + w_grp * 8);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
        for (int l = 0; l < 8; ++l) q_sh[l][rep][m] = bf(bh[l]);
      } else {
#pragma unroll
        for (int l = 0; l < 8; ++l) q_sh[l][rep][m] = 0.0f;
      }
    }
#pragma unroll
    for (int idx = t; idx < 64 * 8; idx += THREADS) {
      const int row64 = idx >> 3;
      const int vc = idx & 7;
      const int rep = row64 >> 3;
      const int l = row64 & 7;
      const uint4 u = *reinterpret_cast<const uint4*>(wk_h + (int64_t)(rep * 32 + w_grp * 8 + l) * LW + vc * 8);
      const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&u);
      *reinterpret_cast<float4*>(&wk_sh[l][rep][vc * 8])     = make_float4(bf(bh[0]), bf(bh[1]), bf(bh[2]), bf(bh[3]));
      *reinterpret_cast<float4*>(&wk_sh[l][rep][vc * 8 + 4]) = make_float4(bf(bh[4]), bf(bh[5]), bf(bh[6]), bf(bh[7]));
    }
    __syncthreads();

    float b0[4][4], b1[4][4];
    eval_quad(0, 4, 2, 6, b0);
    eval_quad(1, 5, 3, 7, b1);
    glm_latent_exact::add4x4(b0, b0, b1);

    if (wi == 0 || wi == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) sw[i][j] = b0[i][j];
    } else if (wi == 1) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<float4*>(&acc_sh[ty * 4 + i][tx * 4]) = make_float4(
            __fadd_rn(sw[i][0], b0[i][0]), __fadd_rn(sw[i][1], b0[i][1]),
            __fadd_rn(sw[i][2], b0[i][2]), __fadd_rn(sw[i][3], b0[i][3]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t gr = m0 + ty * 4 + i;
        if (gr < rows) {
          const float4 s0 = *reinterpret_cast<const float4*>(&acc_sh[ty * 4 + i][tx * 4]);
          uint2 packed;
          __nv_bfloat16* dh = reinterpret_cast<__nv_bfloat16*>(&packed);
          dh[0] = __float2bfloat16_rn(__fadd_rn(s0.x, __fadd_rn(sw[i][0], b0[i][0])));
          dh[1] = __float2bfloat16_rn(__fadd_rn(s0.y, __fadd_rn(sw[i][1], b0[i][1])));
          dh[2] = __float2bfloat16_rn(__fadd_rn(s0.z, __fadd_rn(sw[i][2], b0[i][2])));
          dh[3] = __float2bfloat16_rn(__fadd_rn(s0.w, __fadd_rn(sw[i][3], b0[i][3])));
          *reinterpret_cast<uint2*>(qa + (gr * heads + h) * LW + n0 + tx * 4) = packed;
        }
      }
    }
  }
}

// W3-1 (L2a-Exact) Prompt expand_v: Zero-SHFL 4-chunk-stage transposed FP32-smem 4x4 outer-product kernel.
// Grid: (DV/64 = 4, cdiv(rows, 64), heads), Block: 256 (2 CTAs/SM, 48 KiB static smem, 127 regs, 0 spills, memcmp == 0).
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_expand_v_exact(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out,
                          int64_t rows, int64_t heads) {
  glm_pdl::enter();
  constexpr int DV = 256, LW = 512, BM = 64, BN = 64, THREADS = 256;
  __shared__ __align__(128) float ol_sh[4][8][BM];
  __shared__ __align__(128) float wv_sh[4][8][BN];
  __shared__ __align__(128) float acc_sh[2][BM][BN];

  const int t = threadIdx.x;
  const int ty = t >> 4, tx = t & 15;
  const int64_t n0 = (int64_t)blockIdx.x * BN;
  const int64_t m0 = (int64_t)blockIdx.y * BM;
  const int64_t h  = (int64_t)blockIdx.z;
  const __nv_bfloat16* wv_hn = wv + (h * DV + n0) * LW;

  auto eval_c = [&](int ci, float (&dst)[4][4]) {
    {
      const float4 o = *reinterpret_cast<const float4*>(&ol_sh[ci][1][ty * 4]);
      const float4 w = *reinterpret_cast<const float4*>(&wv_sh[ci][1][tx * 4]);
      glm_latent_exact::fma4x4_first(dst, o, w);
    }
    {
      const float4 o = *reinterpret_cast<const float4*>(&ol_sh[ci][0][ty * 4]);
      const float4 w = *reinterpret_cast<const float4*>(&wv_sh[ci][0][tx * 4]);
      glm_latent_exact::fma4x4_acc(dst, o, w);
    }
#pragma unroll
    for (int j = 2; j < 8; ++j) {
      const float4 o = *reinterpret_cast<const float4*>(&ol_sh[ci][j][ty * 4]);
      const float4 w = *reinterpret_cast<const float4*>(&wv_sh[ci][j][tx * 4]);
      glm_latent_exact::fma4x4_acc(dst, o, w);
    }
  };

  auto load_4chunks = [&](int k_half, int base_c) {
#pragma unroll
    for (int idx = t; idx < BM * 4; idx += THREADS) {
      const int m = idx & (BM - 1);
      const int ci = idx / BM;
      const int64_t gr = m0 + m;
      if (gr < rows) {
        const uint4 u = *reinterpret_cast<const uint4*>(ol + (gr * heads + h) * LW + k_half + (base_c + 8 * ci) * 8);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
        for (int j = 0; j < 8; ++j) ol_sh[ci][j][m] = bf(bh[j]);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) ol_sh[ci][j][m] = 0.0f;
      }
    }
#pragma unroll
    for (int idx = t; idx < BN * 4; idx += THREADS) {
      const int nr = idx & 63;
      const int ci = idx >> 6;
      const uint4 u = *reinterpret_cast<const uint4*>(wv_hn + (int64_t)nr * LW + k_half + (base_c + 8 * ci) * 8);
      const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
      for (int j = 0; j < 8; ++j) wv_sh[ci][j][nr] = bf(bh[j]);
    }
  };

  constexpr int G_ORDER[4] = {0, 2, 1, 3};
  float sw[4][4];

  for (int half = 0; half < 2; ++half) {
    const int k_half = half * 256;
    for (int gi = 0; gi < 4; ++gi) {
      const int g = G_ORDER[gi];
      if (half > 0 || gi > 0) __syncthreads();
      load_4chunks(k_half, g);
      __syncthreads();
      float b0[4][4];
      {
        float a0[4][4], p[4][4];
        eval_c(0, b0); eval_c(2, p); glm_latent_exact::add4x4(b0, b0, p);
        eval_c(1, a0); eval_c(3, p); glm_latent_exact::add4x4(a0, a0, p);
        glm_latent_exact::add4x4(b0, b0, a0);
      }
      __syncthreads();
      load_4chunks(k_half, g + 4);
      __syncthreads();
      {
        float a0[4][4], p[4][4];
        eval_c(0, a0); eval_c(2, p); glm_latent_exact::add4x4(a0, a0, p);
        {
          float a1[4][4];
          eval_c(1, a1); eval_c(3, p); glm_latent_exact::add4x4(a1, a1, p);
          glm_latent_exact::add4x4(a0, a0, a1);
        }
        glm_latent_exact::add4x4(b0, b0, a0);
      }

      if (gi == 0 || gi == 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j) sw[i][j] = b0[i][j];
      } else if (gi == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          *reinterpret_cast<float4*>(&acc_sh[1][ty * 4 + i][tx * 4]) = make_float4(
              __fadd_rn(sw[i][0], b0[i][0]), __fadd_rn(sw[i][1], b0[i][1]),
              __fadd_rn(sw[i][2], b0[i][2]), __fadd_rn(sw[i][3], b0[i][3]));
        }
      } else {
        if (half == 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 e0v = *reinterpret_cast<const float4*>(&acc_sh[1][ty * 4 + i][tx * 4]);
            *reinterpret_cast<float4*>(&acc_sh[0][ty * 4 + i][tx * 4]) = make_float4(
                __fadd_rn(e0v.x, __fadd_rn(sw[i][0], b0[i][0])),
                __fadd_rn(e0v.y, __fadd_rn(sw[i][1], b0[i][1])),
                __fadd_rn(e0v.z, __fadd_rn(sw[i][2], b0[i][2])),
                __fadd_rn(e0v.w, __fadd_rn(sw[i][3], b0[i][3])));
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int64_t gr = m0 + ty * 4 + i;
            if (gr < rows) {
              const float4 s0v = *reinterpret_cast<const float4*>(&acc_sh[0][ty * 4 + i][tx * 4]);
              const float4 e0v = *reinterpret_cast<const float4*>(&acc_sh[1][ty * 4 + i][tx * 4]);
              uint2 packed;
              __nv_bfloat16* dh = reinterpret_cast<__nv_bfloat16*>(&packed);
              dh[0] = __float2bfloat16_rn(__fadd_rn(s0v.x, __fadd_rn(e0v.x, __fadd_rn(sw[i][0], b0[i][0]))));
              dh[1] = __float2bfloat16_rn(__fadd_rn(s0v.y, __fadd_rn(e0v.y, __fadd_rn(sw[i][1], b0[i][1]))));
              dh[2] = __float2bfloat16_rn(__fadd_rn(s0v.z, __fadd_rn(e0v.z, __fadd_rn(sw[i][2], b0[i][2]))));
              dh[3] = __float2bfloat16_rn(__fadd_rn(s0v.w, __fadd_rn(e0v.w, __fadd_rn(sw[i][3], b0[i][3]))));
              *reinterpret_cast<uint2*>(out + (gr * heads + h) * DV + n0 + tx * 4) = packed;
            }
          }
        }
      }
    }
  }
}

namespace glm_latent_mma {

using namespace qmm_frag;

template <int BM, int BN, int WM, int WN, int MT, int NT>
__device__ __forceinline__ void store_coalesced_bf16(
        unsigned char* smem_raw, const float (&acc)[MT][NT][4],
        __nv_bfloat16* out, int64_t m0, int64_t n0, int64_t h, int64_t rows, int64_t heads, int64_t width) {
  constexpr int THREADS = WM * WN * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  __nv_bfloat16* ep = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int lc = (wn * NT + j) * 8 + (lane & 3) * 2;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int lr = wm * (BM / WM) + i * 16 + (lane >> 2) + hf * 8;
        *reinterpret_cast<__nv_bfloat162*>(ep + lr * BN + lc) =
            __floats2bfloat162_rn(acc[i][j][2 * hf], acc[i][j][2 * hf + 1]);
      }
    }
  __syncthreads();
  constexpr int VEC_PER_ROW = BN / 8;
  for (int idx = tid; idx < BM * VEC_PER_ROW; idx += THREADS) {
    const int lr = idx / VEC_PER_ROW;
    const int vc = idx % VEC_PER_ROW;
    const int64_t gr = m0 + lr;
    if (gr < rows) {
      *reinterpret_cast<uint4*>(out + (gr * heads + h) * width + n0 + vc * 8) =
          *reinterpret_cast<const uint4*>(ep + lr * BN + vc * 8);
    }
  }
}

// Batched BF16 MMA absorb_q: BK=64 (128 B cache-line loads), BN=128, STAGES=2 -> 49,152 B static smem (2 CTAs/SM).
template <int BM, int BN, int WM, int WN, int STAGES, bool N_FAST = false>
__device__ __forceinline__ void absorb_q_bk64(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa,
                                              int64_t rows, int64_t heads) {
  constexpr int D = 256, LW = 512, BK = 64;
  constexpr int MT = BM / WM / 16, NT = BN / WN / 8, THREADS = WM * WN * 32;
  constexpr int A_CHUNKS = BK / 8;
  constexpr int B_CHUNKS = BN / 8;
  constexpr int A_ROW_B = BK * 2;
  constexpr int B_ROW_B = BN * 2;
  constexpr int A_STAGE = BM * A_ROW_B;
  constexpr int B_STAGE = BK * B_ROW_B;
  constexpr int STAGE_B = A_STAGE + B_STAGE;

  __shared__ __align__(128) unsigned char buf[STAGES * STAGE_B];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  const int64_t m0 = (int64_t)(N_FAST ? blockIdx.y : blockIdx.x) * BM;
  const int64_t n0 = (int64_t)(N_FAST ? blockIdx.x : blockIdx.y) * BN;
  const int64_t h  = (int64_t)blockIdx.z;

  const __nv_bfloat16* wk_h = wk + h * D * LW + n0;
  auto stage = [&](int st) { return buf + st * STAGE_B; };

  auto load = [&](int st, int k0) {
    unsigned char* sa = stage(st);
    unsigned char* sb = sa + A_STAGE;
    for (int c = tid; c < BM * A_CHUNKS; c += THREADS) {
      const int r = c >> 3, ch = c & 7;
      const int64_t gr = m0 + r;
      const bool ok = gr < rows;
      const __nv_bfloat16* src = q + ((ok ? gr : (rows - 1)) * heads + h) * D + k0 + ch * 8;
      cp16z(sa + r * A_ROW_B + swz<8>(r, ch) * 16, src, ok);
    }
    for (int c = tid; c < BK * B_CHUNKS; c += THREADS) {
      const int kb = c / B_CHUNKS, ch = c % B_CHUNKS;
      const int sw_ch = (ch & ~7) | ((ch & 7) ^ (kb & 7));
      cp16(sb + kb * B_ROW_B + sw_ch * 16, wk_h + (int64_t)(k0 + kb) * LW + ch * 8);
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  constexpr int KSTEPS = D / BK;
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    load(st, st * BK);
    commit();
  }

  for (int it = 0; it < KSTEPS; ++it) {
    wait<STAGES - 2>();
    __syncthreads();
    const int next = it + STAGES - 1;
    if (next < KSTEPS) load(next % STAGES, next * BK);
    commit();

    const unsigned char* sa = stage(it % STAGES);
    const unsigned char* sb = sa + A_STAGE;

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t a[MT][4];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch = kk * 2 + (lane >> 4);
        ldmatrix4(a[i], sa + r * A_ROW_B + swz<8>(r, ch) * 16);
      }
      const int kb = kk * 16 + (lane & 15);
#pragma unroll
      for (int j2 = 0; j2 < NT; j2 += 2) {
        uint32_t b[4];
        const int ch_b = wn * NT + j2 + (lane >> 4);
        const int sw_ch = (ch_b & ~7) | ((ch_b & 7) ^ (kb & 7));
        ldmatrix4t(b, sb + kb * B_ROW_B + sw_ch * 16);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma(acc[i][j2],     a[i], b[0], b[1]);
          mma(acc[i][j2 + 1], a[i], b[2], b[3]);
        }
      }
    }
  }
  wait<0>();

  store_coalesced_bf16<BM, BN, WM, WN, MT, NT>(buf, acc, qa, m0, n0, h, rows, heads, LW);
}

// Batched BF16 MMA expand_v: BK=64 (128 B cache-line loads), BN=128, STAGES=2 -> 49,152 B static smem (2 CTAs/SM).
template <int BM, int BN, int WM, int WN, int STAGES, bool N_FAST = false>
__device__ __forceinline__ void expand_v_bk64(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out,
                                              int64_t rows, int64_t heads) {
  constexpr int DV = 256, LW = 512, BK = 64;
  constexpr int MT = BM / WM / 16, NT = BN / WN / 8, THREADS = WM * WN * 32;
  constexpr int CHUNKS = BK / 8;
  constexpr int ROW_B = BK * 2;
  constexpr int A_STAGE = BM * ROW_B;
  constexpr int B_STAGE = BN * ROW_B;
  constexpr int STAGE_B = A_STAGE + B_STAGE;

  __shared__ __align__(128) unsigned char buf[STAGES * STAGE_B];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  const int64_t m0 = (int64_t)(N_FAST ? blockIdx.y : blockIdx.x) * BM;
  const int64_t n0 = (int64_t)(N_FAST ? blockIdx.x : blockIdx.y) * BN;
  const int64_t h  = (int64_t)blockIdx.z;

  const __nv_bfloat16* wv_hn = wv + (h * DV + n0) * LW;
  auto stage = [&](int st) { return buf + st * STAGE_B; };

  auto load = [&](int st, int k0) {
    unsigned char* sa = stage(st);
    unsigned char* sb = sa + A_STAGE;
    for (int c = tid; c < BM * CHUNKS; c += THREADS) {
      const int r = c >> 3, ch = c & 7;
      const int64_t gr = m0 + r;
      const bool ok = gr < rows;
      const __nv_bfloat16* src = ol + ((ok ? gr : (rows - 1)) * heads + h) * LW + k0 + ch * 8;
      cp16z(sa + r * ROW_B + swz<8>(r, ch) * 16, src, ok);
    }
    for (int c = tid; c < BN * CHUNKS; c += THREADS) {
      const int nb = c >> 3, ch = c & 7;
      cp16(sb + nb * ROW_B + swz<8>(nb, ch) * 16, wv_hn + (int64_t)nb * LW + k0 + ch * 8);
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  constexpr int KSTEPS = LW / BK;
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    load(st, st * BK);
    commit();
  }

  for (int it = 0; it < KSTEPS; ++it) {
    wait<STAGES - 2>();
    __syncthreads();
    const int next = it + STAGES - 1;
    if (next < KSTEPS) load(next % STAGES, next * BK);
    commit();

    const unsigned char* sa = stage(it % STAGES);
    const unsigned char* sb = sa + A_STAGE;

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t a[MT][4];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch = kk * 2 + (lane >> 4);
        ldmatrix4(a[i], sa + r * ROW_B + swz<8>(r, ch) * 16);
      }
      const int ch_b = kk * 2 + ((lane >> 3) & 1);
#pragma unroll
      for (int j2 = 0; j2 < NT; j2 += 2) {
        uint32_t b[4];
        const int nb = (wn * NT + j2) * 8 + (lane >> 4) * 8 + (lane & 7);
        ldmatrix4(b, sb + nb * ROW_B + swz<8>(nb, ch_b) * 16);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma(acc[i][j2],     a[i], b[0], b[1]);
          mma(acc[i][j2 + 1], a[i], b[2], b[3]);
        }
      }
    }
  }
  wait<0>();

  store_coalesced_bf16<BM, BN, WM, WN, MT, NT>(buf, acc, out, m0, n0, h, rows, heads, DV);
}

}  // namespace glm_latent_mma

extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_absorb_q_mma(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa,
                        int64_t rows, int64_t heads) {
  glm_pdl::enter();
  glm_latent_mma::absorb_q_bk64<64, 128, 2, 4, 2, true>(q, wk, qa, rows, heads);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_expand_v_mma(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out,
                        int64_t rows, int64_t heads) {
  glm_pdl::enter();
  glm_latent_mma::expand_v_bk64<64, 128, 2, 4, 2, true>(ol, wv, out, rows, heads);
}

namespace glm_pages {

// Row r's first element in a cache of `width`-element rows: in order (pt null), or row r % P of page pt[r / P].
template <int P>
__device__ __forceinline__ int64_t at(const int* pt, int64_t page_elems, int64_t r, int64_t width) {
  return pt ? (int64_t)pt[r / P] * page_elems + (r % P) * width : r * width;
}

}  // namespace glm_pages

// latent._lat_write (BF16 cache): row r of `lat` into cache slot pos + r (on pages, through the stream's table).
extern "C" __global__ void tf_glm_lat_write(const __nv_bfloat16* lat, int64_t lat_stride, __nv_bfloat16* cache,
                                            const int* pos, int64_t lw, const int* pt, int64_t ps) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, at = glm_pages::at<512>(pt, ps / 2, (int64_t)pos[0] + r, lw);
  for (int64_t k = threadIdx.x; k < lw; k += blockDim.x) cache[at + k] = lat[r * lat_stride + k];
}

#include "kv_fp8.cuh"

// One 512-wide latent row as E4M3 and its FP32 scale, with the same row-wise rounding as other FP8 caches.
extern "C" __global__ void __launch_bounds__(512)
    tf_glm_lat_write_fp8(const __nv_bfloat16* lat, int64_t stride, unsigned char* cache, float* scales, const int* pos) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, at = (int64_t)pos[0] + r;
  const int d = threadIdx.x;
  __shared__ float red[16];
  tf_kv_fp8::quant_row<512, true>(__bfloat162float(lat[r * stride + d]), d, cache + at * 512, scales + at, red);
}

// The same row on KV pages: page pt[at / 512] holds its codes at row at % 512 of this cache's part (from `cache`) and its
// scale at that row of the part's scales (from `scales`), the pages `ps` bytes apart; the rounding is the window's.
extern "C" __global__ void __launch_bounds__(512)
    tf_glm_lat_write_fp8_paged(const __nv_bfloat16* lat, int64_t stride, unsigned char* cache, float* scales,
                               const int* pos, const int* pt, int64_t ps) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, at = (int64_t)pos[0] + r;
  const int64_t page = (int64_t)pt[at / 512] * ps, row = at % 512;
  const int d = threadIdx.x;
  __shared__ float red[16];
  float* s = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(scales) + page) + row;
  tf_kv_fp8::quant_row<512, true>(__bfloat162float(lat[r * stride + d]), d, cache + page + row * 512, s, red);
}
