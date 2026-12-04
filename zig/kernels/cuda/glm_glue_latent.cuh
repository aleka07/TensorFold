// latent.py's BF16 absorb, expand and cache write by hand (the MLA layers' 512-wide latent, 256-wide heads).
#pragma once

#include "common/qmm_frag.cuh"
#include "glm_pdl.cuh"

#include "glm_triton.cuh"

using namespace glm_triton;

// latent._absorb_q(_rows), block (head, 32 latent columns, row block) of 128 threads; rows per block change no bits.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_absorb_q(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa, int64_t rows, int64_t heads,
                    int64_t rb) {
  glm_pdl::enter();
  constexpr int D = 256, LW = 512;
  __shared__ float smem[128];
  const int t = threadIdx.x, k0 = t >> 2, nq = t & 3, warp = t >> 5;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 32 + nq * 8, r0 = blockIdx.z * rb;
  float w[8][8];
  for (int rep = 0; rep < 8; ++rep)
    for (int j = 0; j < 8; ++j) w[rep][j] = bf(wk[(h * D + k0 + 32 * rep) * LW + n0 + j]);
  for (int64_t r = r0; r < r0 + rb && r < rows; ++r) {
    float qv[8];
    for (int rep = 0; rep < 8; ++rep) qv[rep] = bf(q[(r * heads + h) * D + k0 + 32 * rep]);
    for (int j = 0; j < 8; ++j) {
      float a = fmul(w[1][j], qv[1]);
      a = __fmaf_rn(w[0][j], qv[0], a);
      for (int rep = 2; rep < 8; ++rep) a = __fmaf_rn(w[rep][j], qv[rep], a);
      for (int o = 16; o >= 4; o >>= 1) a = a + __shfl_xor_sync(0xffffffffu, a, o);
      if ((t & 28) == 0) smem[(nq * 8 + j) * 4 + warp] = a;
    }
    __syncthreads();
    float v = smem[t];
    v = v + __shfl_xor_sync(0xffffffffu, v, 2);
    v = v + __shfl_xor_sync(0xffffffffu, v, 1);
    if ((t & 3) == 0) qa[(r * heads + h) * LW + (int64_t)blockIdx.y * 32 + t / 4] = __float2bfloat16_rn(v);
    __syncthreads();
  }
}

// latent._expand_v(_rows), block (head, 16 outputs, row block) of 128 threads: o . wv by fma, lanes xor 16 .. 1.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_expand_v(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out, int64_t rows,
                    int64_t heads, int64_t rb) {
  glm_pdl::enter();
  constexpr int DV = 256, LW = 512;
  __shared__ float smem[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, kb = (warp & 1) * 256 + lane * 8, nb = warp >> 1;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 16, r0 = blockIdx.z * rb;
  float w[8][8];
  for (int rep = 0; rep < 8; ++rep)
    for (int j = 0; j < 8; ++j) w[rep][j] = bf(wv[(h * DV + n0 + nb + 2 * rep) * LW + kb + j]);
  for (int64_t r = r0; r < r0 + rb && r < rows; ++r) {
    float o[8];
    for (int j = 0; j < 8; ++j) o[j] = bf(ol[(r * heads + h) * LW + kb + j]);
    for (int rep = 0; rep < 8; ++rep) {
      float a = fmul(w[rep][1], o[1]);
      a = __fmaf_rn(w[rep][0], o[0], a);
      for (int j = 2; j < 8; ++j) a = __fmaf_rn(w[rep][j], o[j], a);
      for (int s = 16; s > 0; s >>= 1) a = a + __shfl_xor_sync(0xffffffffu, a, s);
      if (lane == 0) smem[(nb + 2 * rep) * 2 + (warp & 1)] = a;
    }
    __syncthreads();
    if (t < 32) {
      float v = smem[t];
      v = v + __shfl_xor_sync(0xffffffffu, v, 1);
      if ((t & 1) == 0) out[(r * heads + h) * DV + n0 + t / 2] = __float2bfloat16_rn(v);
    }
    __syncthreads();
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
