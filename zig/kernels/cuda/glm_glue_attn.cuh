// latent.py's MLA attention and sparse.py's index scores by hand: the chunk kernels' online softmax, the chunk merge.
#pragma once

#include "glm_pdl.cuh"

#include "glm_glue_router.cuh"
#include <cuda_fp8.h>
#include "common/mla.cuh"

// The 16-head form (decode windows) and 32-head form (prompt chunks), each in glm_attn::wide_smem<HB>() bytes of smem.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_chunks_16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt,
                     float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                     const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, pstep);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_glm_chunks_32(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt,
                     float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                     const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<32>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, pstep);
}

// E4M3 cache variants reconstruct the existing BF16 shared tile before the unchanged attention math.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_chunks_16_fp8(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales, const int* pos,
                         const int* tok, const int* cnt, float* po, float* pm, float* pl,
                         int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, true>(qa, reinterpret_cast<const __nv_bfloat16*>(lc), pos, tok, cnt,
                                 po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0, scales);
}
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_chunks_32_fp8(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales, const int* pos,
                         const int* tok, const int* cnt, float* po, float* pm, float* pl,
                         int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<32, true>(qa, reinterpret_cast<const __nv_bfloat16*>(lc), pos, tok, cnt,
                                 po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0, scales);
}

// The E4M3 variants on KV pages: the stream's table `pt`, its pages `pstep` bytes apart (codes and scales in each).
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_chunks_16_fp8_paged(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales, const int* pos,
                               const int* tok, const int* cnt, float* po, float* pm, float* pl, int64_t rows,
                               int64_t heads, int64_t w, float scale, int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, true, 0, false, true>(qa, reinterpret_cast<const __nv_bfloat16*>(lc), pos, tok, cnt,
                                                 po, pm, pl, rows, heads, w, scale, sparse, pt, pstep, scales);
}
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_chunks_32_fp8_paged(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales, const int* pos,
                               const int* tok, const int* cnt, float* po, float* pm, float* pl, int64_t rows,
                               int64_t heads, int64_t w, float scale, int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<32, true, 0, false, true>(qa, reinterpret_cast<const __nv_bfloat16*>(lc), pos, tok, cnt,
                                                 po, pm, pl, rows, heads, w, scale, sparse, pt, pstep, scales);
}

namespace glm_mla_prefill {

using namespace glm_attn;

template <int HB>
constexpr int prefill_fp8_smem() {
  // qs [HB, LW] bf16 + kv_bf16 [KT, LW] bf16 + kv_fp8 [KT, LW] u8 + ps [HB, KT] bf16
  // + red [HB * 4] f32 + stat [2 * HB] f32 + sc_buf [2 * KT] f32
  return (HB * LW + KT * LW + HB * KT) * 2 + (KT * LW) + (HB * 4 + 2 * HB + 2 * KT) * 4;
}

static_assert(prefill_fp8_smem<32>() == 84992, "unexpected HB=32 smem size");
static_assert(prefill_fp8_smem<32>() <= 101376, "HB=32 smem exceeds GB10 opt-in limit");

// Coherent cp.async.cg pipelined single-CTA non-split-K FP8 paged MLA (EXACT-512 chunk fold).
// Resets softmax at every 512-key chunk boundary and folds into slice 0 of existing Partials.po
// in tf_glm_merge's exact FMA order -> bit-identical to chunks_32_fp8_paged + merge; cnt[r]==0 untouched.
template <int HB, bool EXACT_CHUNKS>
__device__ void mla_prefill_fp8_paged_body(
        const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
        const int* pos, const int* tok, const int* cnt, float* po_tmp, __nv_bfloat16* out,
        int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
        const int* pt, int64_t pstep) {
  constexpr int MT = HB / 16;
  constexpr int TILES_PER_CH = CH / KT;  // 16
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  const int64_t n = sparse ? (int64_t)cnt[r] : 0;
  if (sparse && n == 0) return;  // Preserve dense-prefix output rows untouched

  const int64_t total_keys = sparse ? n : ((int64_t)pos[0] + r + 1);
  if (total_keys <= 0) return;
  const int num_tiles = (int)((total_keys + KT - 1) / KT);
  const int num_chunks = (int)((total_keys + CH - 1) / CH);

  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs      = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* kv_bf16 = qs + HB * LW;
  unsigned char* kv_fp8  = reinterpret_cast<unsigned char*>(kv_bf16 + KT * LW);
  __nv_bfloat16* ps      = reinterpret_cast<__nv_bfloat16*>(kv_fp8 + KT * LW);
  float* red             = reinterpret_cast<float*>(ps + HB * KT);
  float* stat            = red + HB * 4;
  float* sc_buf          = stat + 2 * HB;

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int g = lane >> 2, q = lane & 3;
  const int kg = warp & 3, hh = warp >> 2;
  const int64_t h0 = (int64_t)blockIdx.y * HB;

  // 8 threads per key (32 keys * 8 = 256 threads): leader loads tok/pt/scale once & broadcasts via shfl.
  const int key_id = t >> 3;
  const int lane8  = t & 7;
  const int leader = lane & ~7;

  auto issue_fp8_tile = [&](int tile) {
    const int64_t ki = (int64_t)tile * KT + key_id;
    const bool ok = ki < total_keys;
    int page_id = 0, row_in_pg = 0;
    if (lane8 == 0) {
      if (ok) {
        const int s = sparse ? tok[r * w + ki] : (int)ki;
        page_id = pt[s >> 9];
        row_in_pg = s & (CH - 1);
        sc_buf[(tile & 1) * KT + key_id] =
            *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) +
                                            (int64_t)page_id * pstep + (int64_t)row_in_pg * 4);
      } else {
        sc_buf[(tile & 1) * KT + key_id] = 1.0f;
      }
    }
    page_id   = __shfl_sync(0xffffffffu, page_id, leader);
    row_in_pg = __shfl_sync(0xffffffffu, row_in_pg, leader);
    const unsigned char* src_row = ok ? (lc + (int64_t)page_id * pstep + (int64_t)row_in_pg * LW) : lc;
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int u16 = iter * 8 + lane8;
      tf_common::cp16z(kv_fp8 + key_id * LW + u16 * 16, src_row + u16 * 16, ok);
    }
  };

  auto dequant_fp8_to_bf16 = [&](int tile) {
    const float row_scale = sc_buf[(tile & 1) * KT + key_id];
#pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
      const int u = iter * 8 + lane8;
      const uint2 b8 = *reinterpret_cast<const uint2*>(kv_fp8 + key_id * LW + u * 8);
      const float2 v0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(b8.x & 0xffffu), __NV_E4M3)));
      const float2 v1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(b8.x >> 16), __NV_E4M3)));
      const float2 v2 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(b8.y & 0xffffu), __NV_E4M3)));
      const float2 v3 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(b8.y >> 16), __NV_E4M3)));
      const __nv_bfloat162 h0b = __floats2bfloat162_rn(__fmul_rn(v0.x, row_scale), __fmul_rn(v0.y, row_scale));
      const __nv_bfloat162 h1b = __floats2bfloat162_rn(__fmul_rn(v1.x, row_scale), __fmul_rn(v1.y, row_scale));
      const __nv_bfloat162 h2b = __floats2bfloat162_rn(__fmul_rn(v2.x, row_scale), __fmul_rn(v2.y, row_scale));
      const __nv_bfloat162 h3b = __floats2bfloat162_rn(__fmul_rn(v3.x, row_scale), __fmul_rn(v3.y, row_scale));
      uint4 dst_vec;
      dst_vec.x = *reinterpret_cast<const uint32_t*>(&h0b);
      dst_vec.y = *reinterpret_cast<const uint32_t*>(&h1b);
      dst_vec.z = *reinterpret_cast<const uint32_t*>(&h2b);
      dst_vec.w = *reinterpret_cast<const uint32_t*>(&h3b);
      *reinterpret_cast<uint4*>(kv_bf16 + wide<LW>(key_id, u)) = dst_vec;
    }
  };

  for (int idx = t; idx < HB * (LW / 8); idx += 256) {
    const int hd = idx / (LW / 8), u = idx % (LW / 8);
    const bool ok = h0 + hd < heads;
    cp16(qs + wide<LW>(hd, u), qa + (r * heads + (ok ? h0 + hd : 0)) * LW + u * 8, ok);
  }
  issue_fp8_tile(0);
  commit();

  float m[MT][2], l[MT][2], o[MT][8][4];
  float mg[MT][2], lg[MT][2];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      m[i][e] = -INFINITY; l[i][e] = 0.0f;
      mg[i][e] = -INFINITY; lg[i][e] = 0.0f;
    }
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;

  wait<0>();
  __syncthreads();
  dequant_fp8_to_bf16(0);
  __syncthreads();
  if (1 < num_tiles) {
    issue_fp8_tile(1);
    commit();
  }

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int64_t first = (int64_t)tile * KT;
    float sc[4];
    if (hh < MT) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
      for (int kk = 0; kk < LW; kk += 32) {
        uint32_t a0[4], a1[4], b[4];
        ldm4<false>(a0, qs + wide<LW>(hh * 16 + (lane & 15), (kk >> 3) + (lane >> 4)));
        ldm4<false>(a1, qs + wide<LW>(hh * 16 + (lane & 15), ((kk + 16) >> 3) + (lane >> 4)));
        ldm4<false>(b, kv_bf16 + wide<LW>(kg * 8 + (lane & 7), (kk >> 3) + (lane >> 3)));
        glm_router::mma16816(acc, a0, b);
        glm_router::mma16816(acc, a1, b + 2);
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int64_t ki = first + kg * 8 + q * 2 + e;
        const bool ok = ki < total_keys;
        sc[e]     = ok ? __fmul_rn(acc[e], scale) : -INFINITY;
        sc[e + 2] = ok ? __fmul_rn(acc[e + 2], scale) : -INFINITY;
      }
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
        if (q == 0) red[(hh * 16 + hf * 8 + g) * 4 + kg] = mx;
      }
    }
    __syncthreads();
    if (t < HB * 4) {
      float v = red[t];
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
      if ((t & 3) == 0) stat[t / 4] = v;
    }
    __syncthreads();

    float alpha[MT][2];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float tm = stat[i * 16 + hf * 8 + g];
        const bool active = tm != -INFINITY;
        const float nm = active ? fmaxf(m[i][hf], tm) : m[i][hf];
        alpha[i][hf] = active ? (m[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(m[i][hf] - nm)) : 1.0f;
        if (i == hh) {
          float p[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int64_t ki = first + kg * 8 + q * 2 + e;
            const bool ok = ki < total_keys;
            p[e] = active && ok ? glm_triton::exp_approx(sc[hf * 2 + e] - nm) : 0.0f;
          }
          const int hr = i * 16 + hf * 8 + g, col = kg * 8 + q * 2;
          *reinterpret_cast<__nv_bfloat162*>(ps + narrow(hr, col >> 3) + (col & 7)) =
              __floats2bfloat162_rn(p[0], p[1]);
          const float s = quad_sum(p[0] + p[1]);
          if (q == 0) red[hr * 4 + kg] = s;
        }
        m[i][hf] = nm;
      }
    __syncthreads();
    if (t < HB * 4) {
      float v = red[t];
      v = v + __shfl_xor_sync(0xffffffffu, v, 2);
      v = v + __shfl_xor_sync(0xffffffffu, v, 1);
      if ((t & 3) == 0) stat[HB + t / 4] = v;
    }

#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][j][e] = __fmul_rn(o[i][j][e], alpha[i][e / 2]);

#pragma unroll
    for (int k16 = 0; k16 < KT; k16 += 16) {
      uint32_t a[MT][4];
#pragma unroll
      for (int i = 0; i < MT; ++i)
        ldm4<false>(a[i], ps + narrow(i * 16 + (lane & 15), (k16 >> 3) + (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kv_bf16 + wide<LW>(k16 + (lane & 15), ((warp * 64 + j * 8) >> 3) + (lane >> 4)));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          glm_router::mma16816(o[i][j], a[i], b);
          glm_router::mma16816(o[i][j + 1], a[i], b + 2);
        }
      }
    }

    if (tile + 1 < num_tiles) {
      wait<0>();
      __syncthreads();
      for (int i = 0; i < MT; ++i)
        for (int hf = 0; hf < 2; ++hf)
          l[i][hf] = __fmaf_rn(l[i][hf], alpha[i][hf], stat[HB + i * 16 + hf * 8 + g]);

      if constexpr (EXACT_CHUNKS) {
        if (((tile + 1) & (TILES_PER_CH - 1)) == 0) {
          const int c = tile >> 4;
#pragma unroll
          for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int64_t hd = h0 + i * 16 + hf * 8 + g;
              const float cm = m[i][hf], cl = l[i][hf];
              const bool active = cl > 0.0f;
              const float nm = active ? fmaxf(mg[i][hf], cm) : mg[i][hf];
              const float b = active ? glm_triton::exp_approx(cm - nm) : 0.0f;
              if (hd < heads) {
                float* dst_row = po_tmp + (r * heads + hd) * LW + warp * 64 + q * 2;
                if (c == 0) {
#pragma unroll
                  for (int j = 0; j < 8; ++j) {
                    float2 v;
                    v.x = __fmaf_rn(b, o[i][j][2 * hf], 0.0f);
                    v.y = __fmaf_rn(b, o[i][j][2 * hf + 1], 0.0f);
                    *reinterpret_cast<float2*>(dst_row + j * 8) = v;
                  }
                } else {
                  const float a = active ? (mg[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(mg[i][hf] - nm)) : 1.0f;
#pragma unroll
                  for (int j = 0; j < 8; ++j) {
                    float2 prev = *reinterpret_cast<const float2*>(dst_row + j * 8);
                    prev.x = __fmaf_rn(prev.x, a, __fmul_rn(b, o[i][j][2 * hf]));
                    prev.y = __fmaf_rn(prev.y, a, __fmul_rn(b, o[i][j][2 * hf + 1]));
                    *reinterpret_cast<float2*>(dst_row + j * 8) = prev;
                  }
                }
              }
              if (c == 0) {
                lg[i][hf] = __fmaf_rn(b, cl, 0.0f);
              } else {
                const float a = active ? (mg[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(mg[i][hf] - nm)) : 1.0f;
                lg[i][hf] = __fmaf_rn(lg[i][hf], a, __fmul_rn(b, cl));
              }
              mg[i][hf] = nm;
              m[i][hf] = -INFINITY;
              l[i][hf] = 0.0f;
            }
          }
#pragma unroll
          for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
              for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;
        }
      }

      dequant_fp8_to_bf16(tile + 1);
      __syncthreads();
      if (tile + 2 < num_tiles) {
        issue_fp8_tile(tile + 2);
        commit();
      }
    } else {
      __syncthreads();
      for (int i = 0; i < MT; ++i)
        for (int hf = 0; hf < 2; ++hf)
          l[i][hf] = __fmaf_rn(l[i][hf], alpha[i][hf], stat[HB + i * 16 + hf * 8 + g]);
    }
  }

  __nv_bfloat16* ep = qs;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int lr = i * 16 + hf * 8 + g;
      const int64_t hd = h0 + lr;
      if constexpr (EXACT_CHUNKS) {
        if (num_chunks > 1) {
          const float cm = m[i][hf], cl = l[i][hf];
          const bool active = cl > 0.0f;
          const float nm = active ? fmaxf(mg[i][hf], cm) : mg[i][hf];
          const float b = active ? glm_triton::exp_approx(cm - nm) : 0.0f;
          const float a = active ? (mg[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(mg[i][hf] - nm)) : 1.0f;
          const float l_fin = __fmaf_rn(lg[i][hf], a, __fmul_rn(b, cl));
          if (hd < heads) {
            const float* src_row = po_tmp + (r * heads + hd) * LW + warp * 64 + q * 2;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float2 prev = *reinterpret_cast<const float2*>(src_row + j * 8);
              const float f0 = __fmaf_rn(prev.x, a, __fmul_rn(b, o[i][j][2 * hf]));
              const float f1 = __fmaf_rn(prev.y, a, __fmul_rn(b, o[i][j][2 * hf + 1]));
              const int col = warp * 64 + j * 8 + q * 2;
              *reinterpret_cast<__nv_bfloat162*>(ep + lr * LW + col) =
                  __floats2bfloat162_rn(glm_triton::div_full(f0, l_fin), glm_triton::div_full(f1, l_fin));
            }
          }
          continue;
        }
      }
      const float l_fin = l[i][hf];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = warp * 64 + j * 8 + q * 2;
        const float v0 = glm_triton::div_full(o[i][j][2 * hf], l_fin);
        const float v1 = glm_triton::div_full(o[i][j][2 * hf + 1], l_fin);
        *reinterpret_cast<__nv_bfloat162*>(ep + lr * LW + col) = __floats2bfloat162_rn(v0, v1);
      }
    }
  }
  __syncthreads();
  for (int idx = t; idx < HB * (LW / 8); idx += 256) {
    const int hd = idx / (LW / 8), u = idx % (LW / 8);
    if (h0 + hd < heads) {
      *reinterpret_cast<uint4*>(out + (r * heads + h0 + hd) * LW + u * 8) =
          *reinterpret_cast<const uint4*>(ep + hd * LW + u * 8);
    }
  }
}

}  // namespace glm_mla_prefill

extern "C" __global__ void __launch_bounds__(256)
    tf_glm_mla_prefill_exact_fp8_paged(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
                                       const int* pos, const int* tok, const int* cnt, float* po_tmp,
                                       __nv_bfloat16* out, int64_t rows, int64_t heads, int64_t w, float scale,
                                       int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_mla_prefill::mla_prefill_fp8_paged_body<32, true>(
      qa, lc, scales, pos, tok, cnt, po_tmp, out, rows, heads, w, scale, sparse, pt, pstep);
}

// latent._merge, block (row, head), 128 threads: chunks merged in order, o / l by div.full; skips sparse count-0 rows.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_merge(const float* po, const float* pm, const float* pl, __nv_bfloat16* out, const int* cnt, int64_t rows,
                 int64_t heads, int nch, int sparse) {
  glm_pdl::enter();
  constexpr int LW = glm_attn::LW;
  const int64_t r = blockIdx.x, h = blockIdx.y;
  if (sparse && cnt[r] == 0) return;
  const int k0 = threadIdx.x * 4;
  float m = -INFINITY, l = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = 0; c < nch; ++c) {
    const int64_t base = (c * rows + r) * heads + h;
    const float cm = pm[base], cl = pl[base];
    const bool active = cl > 0.0f;
    const float nm = active ? fmaxf(m, cm) : m;
    const float b = active ? glm_triton::exp_approx(cm - nm) : 0.0f;
    if (c == 0) {
      for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(b, po[base * LW + k0 + j], 0.0f);
      l = __fmaf_rn(b, cl, 0.0f);
    } else {
      const float a = active ? (m == -INFINITY ? 0.0f : glm_triton::exp_approx(m - nm)) : 1.0f;
      for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(o[j], a, __fmul_rn(b, po[base * LW + k0 + j]));
      l = __fmaf_rn(l, a, __fmul_rn(b, cl));
    }
    m = nm;
  }
  for (int j = 0; j < 4; ++j) out[(r * heads + h) * LW + k0 + j] = __float2bfloat16_rn(glm_triton::div_full(o[j], l));
}

// sparse._scores, block (row, L pool blocks) of 4 warps, 16 pools a warp: sum_h w relu(dots scale), -inf past visible.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_scores(const __nv_bfloat16* qi, const __nv_bfloat16* wts, int64_t w_stride, const __nv_bfloat16* pk,
                  float* out, const int* pos, int64_t np, int64_t nb, float scale, float wscale, int64_t heads,
                  int loop, const int* pt, int64_t ps) {
  glm_pdl::enter();
  constexpr int D = 128, HP = 32, BP = 64;
  __shared__ __align__(16) __nv_bfloat16 sm[4 * 2 * 16 * D];  // q's 32 rows, then each warp's two 16-pool buffers
  auto at = [](int row, int u) { return row * D + ((u ^ (row & 7)) << 3); };
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int64_t r = blockIdx.x, npool = ((int64_t)pos[0] + r + 1) / 4;
  for (int idx = threadIdx.x; idx < HP * (D / 8); idx += 128) {
    const int hh = idx / (D / 8), u = idx % (D / 8);
    const bool ok = hh < heads;
    glm_attn::cp16(sm + at(hh, u), qi + (r * heads + (ok ? hh : 0)) * D + u * 8, ok);
  }
  glm_attn::commit();
  float wv[4];
  for (int i = 0; i < 4; ++i) {
    const int64_t hh = g + 8 * i;
    wv[i] = hh < heads ? glm_triton::fmul(__bfloat162float(wts[r * w_stride + hh]), wscale) : 0.0f;
  }
  // A block's pools for this warp: rows p0 .. p0 + 15 of pk (16 | p0: one page), 16 chunks of 16 bytes, 8 a lane.
  auto stage = [&](int buf, int64_t p0) {
    const __nv_bfloat16* src = pk + glm_pages::at<128>(pt, ps / 2, p0 < npool ? p0 : 0, D);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int idx = lane + t * 32, row = idx / (D / 8), u = idx % (D / 8);
      const int64_t p = p0 + row;
      const bool ok = p < npool;
      glm_attn::cp16(sm + (warp * 2 + buf) * 16 * D + at(row, u), src + (ok ? row : 0) * D + u * 8, ok);
    }
  };
  const int64_t first = (int64_t)blockIdx.y * loop;
  // Blocks that score: those under nb with visible pools (pb * BP < npool); the rest only write -inf.
  auto live = [&](int j) { const int64_t pb = first + j; return j < loop && pb < nb && pb * BP < npool; };
  glm_attn::wait<0>();
  __syncthreads();
  uint32_t aq[D / 16][2][4];
#pragma unroll
  for (int kq = 0; kq < D / 16; ++kq)
#pragma unroll
    for (int i = 0; i < 2; ++i) glm_attn::ldm4<false>(aq[kq][i], sm + at(i * 16 + (lane & 15), kq * 2 + (lane >> 4)));
  __syncthreads();  // q's fragments are in registers: the key buffers take its place
  if (live(0)) stage(0, first * BP + warp * 16);
  glm_attn::commit();
  for (int j = 0; j < loop; ++j) {
    const int64_t pb = first + j;
    if (pb >= nb) break;
    const int64_t p0 = pb * BP + warp * 16;
    if (!live(j)) {
      for (int e = lane; e < 16; e += 32)
        if (p0 + e < np) out[r * np + p0 + e] = -INFINITY;
      continue;
    }
    if (live(j + 1)) stage((j + 1) & 1, p0 + BP);
    glm_attn::commit();
    glm_attn::wait<1>();
    __syncwarp();
    float acc[2][2][4] = {};
    const __nv_bfloat16* keys = sm + (warp * 2 + (j & 1)) * 16 * D;
#pragma unroll
    for (int kq = 0; kq < D / 16; ++kq) {
      uint32_t b[4];
      glm_attn::ldm4<false>(b, keys + at((lane >> 4) * 8 + (lane & 7), kq * 2 + ((lane >> 3) & 1)));
      for (int nt = 0; nt < 2; ++nt)
        for (int i = 0; i < 2; ++i) glm_router::mma16816(acc[i][nt], aq[kq][i], b + 2 * nt);
    }
    __syncwarp();
    for (int nt = 0; nt < 2; ++nt)
      for (int e = 0; e < 2; ++e) {
        const float v0 = fmaxf(__fmul_rn(acc[0][nt][e], scale), 0.0f),
                    v1 = fmaxf(__fmul_rn(acc[0][nt][e + 2], scale), 0.0f);
        const float v2 = fmaxf(__fmul_rn(acc[1][nt][e], scale), 0.0f),
                    v3 = fmaxf(__fmul_rn(acc[1][nt][e + 2], scale), 0.0f);
        float s = glm_triton::fmul(wv[1], v1);
        s = __fmaf_rn(wv[0], v0, s);
        s = __fmaf_rn(wv[2], v2, s);
        s = __fmaf_rn(wv[3], v3, s);
        for (int o = 16; o >= 4; o >>= 1) s = s + __shfl_xor_sync(0xffffffffu, s, o);
        const int64_t p = p0 + nt * 8 + q * 2 + e;
        if (g == 0 && p < np) out[r * np + p] = p < npool ? s : -INFINITY;
      }
  }
}
