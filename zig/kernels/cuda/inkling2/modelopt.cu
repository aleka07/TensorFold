// Mini routed experts: checkpoint NVFP4/MXFP8 codes decode to BF16 mma fragments; no activation quantization.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "experts.cuh"

namespace ink2o {

struct Weight {
  const uint8_t* codes;
  const uint8_t* scales;
  const float* amax;
  const float* den;
  long long E, N, K;
  int G, format, row0, row_step;
};

__device__ __forceinline__ float e2m1(uint32_t n) {
  const uint32_t s = (n & 8) ? 0x80000000u : 0;
  const uint32_t e = (n >> 1) & 3, m = n & 1;
  if (!e) return __uint_as_float(s | (m ? 0x3f000000u : 0));
  return __uint_as_float(s | ((e + 126) << 23) | (m << 22));
}

__device__ __forceinline__ float e4m3(uint32_t n) {
  const uint32_t s = (n & 128) ? 0x80000000u : 0;
  const uint32_t e = (n >> 3) & 15, m = n & 7;
  if (e == 15 && m == 7) return __uint_as_float(s | 0x7fc00000u);
  if (!e) return (s ? -1.f : 1.f) * (float)m * 0.001953125f;
  return __uint_as_float(s | ((e + 120) << 23) | (m << 20));
}

__device__ __forceinline__ float e8m0(uint32_t n) {
  if (n == 0) return 0x1p-127f;
  return __uint_as_float(n << 23);
}

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t pair(float lo, float hi) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(lo)) | (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16;
}

// An NVFP4 expert's outer factor: the same quotient every element of expert e used to recompute.
__device__ __forceinline__ float outer_of(const Weight& w, long long e) {
  return w.format ? 0.f : __fdiv_rn(bf(__ldg(w.amax + e)), bf(__ldg(w.den)));
}

// A half-fragment's stored bytes: columns col..col+3 and col+16..col+19 of one row, their two scale bytes.
struct Raw {
  uint32_t lo, hi, sc;
};

constexpr int kDecodeTiles = 2;  // n8 tiles a decode warp (modelopt.zig decode_columns = 8 x this); prompt: NTW
constexpr int kRowBytes = 144;  // a staged row: 128 code bytes + 16, so the 8 rows a load touches use distinct banks

// A warp's tile in registers: up to 128 code bytes of its 8 NT rows (8 lanes a row), the lane's row's scales
template <int NT>
struct Tile {  // K % 32 == 0
  uint4 codes[2 * NT];
  uint32_t scales[4];
};

// Up to four scale bytes as one little-endian word, none read past `n`: a tail or an unaligned row's scales.
__device__ __forceinline__ uint32_t scale_word(const uint8_t* p, int n) {
  uint32_t v = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b)
    if (b < n) v |= (uint32_t)__ldg(p + b) << (8 * b);
  return v;
}

template <int NT>
__device__ __forceinline__ void fetch(const Weight& w, long long e, int cb, int g0, int steps, int lane, Tile<NT>& t) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 2 * NT; ++i) {
    const int q = lane + 32 * i, lr = q >> 3, chunk = q & 7;
    if (chunk * 16 >= bytes) continue;
    const long long row = w.row0 + w.row_step * (cb * 8 * NT + lr);
    const long long z = (e * w.N + row) * w.K + 32LL * g0;  // first element of the tile
    t.codes[i] = __ldg(reinterpret_cast<const uint4*>(w.codes + (w.format ? z : z / 2) + chunk * 16));
  }
  if (lane >= 8 * NT) return;
  const long long row = w.row0 + w.row_step * (cb * 8 * NT + lane);
  const long long z = (e * w.N + row) * w.K + 32LL * g0;
  const int n = w.format ? steps : 2 * steps;  // the row's scale bytes in this tile; unpadded, the last ends the data
  const uint8_t* src = w.scales + z / w.G;
  if (((reinterpret_cast<uintptr_t>(src) | n) & 3) == 0) {  // aligned, no partial word (Mini's shapes): whole words
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (4 * i < n) t.scales[i] = __ldg(reinterpret_cast<const uint32_t*>(src) + i);
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (4 * i < n) t.scales[i] = scale_word(src + 4 * i, n - 4 * i);
}

template <int NT>
__device__ __forceinline__ void put(const Weight& w, int steps, int lane, const Tile<NT>& t,
                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 2 * NT; ++i) {
    const int q = lane + 32 * i, lr = q >> 3, chunk = q & 7;
    if (chunk * 16 < bytes) *reinterpret_cast<uint4*>(codes + lr * kRowBytes + chunk * 16) = t.codes[i];
  }
  if (lane < 8 * NT)
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<uint32_t*>(scales + lane * 16)[i] = t.scales[i];
}

// Step gg of a staged tile, fragment rows 8j + lane / 4: the bytes ld_w used to read from global memory.
__device__ __forceinline__ Raw staged(const Weight& w, const uint8_t* codes, const uint8_t* scales, int gg, int lane,
                                      int j) {
  const int lr = 8 * j + (lane >> 2), t = lane & 3;
  const uint8_t* c = codes + lr * kRowBytes;
  Raw r;
  if (w.format) {
    r.lo = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t);
    r.hi = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t + 16);
    r.sc = scales[lr * 16 + gg] * 0x101u;  // one MXFP8 scale covers both halves
  } else {
    r.lo = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t);
    r.hi = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t + 8);
    r.sc = scales[lr * 16 + 2 * gg] | (uint32_t)scales[lr * 16 + 2 * gg + 1] << 8;
  }
  return r;
}

// Eight BF16 weights in experts_bf16.cu's fragment layout: each the checkpoint's per-element product, rounded alike.
__device__ __forceinline__ uint4 decode_ref(const Weight& w, const Raw& r, float outer) {
  float v[8];
  if (w.format) {
    const float s0 = e8m0(r.sc & 255), s1 = e8m0(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(e4m3((r.lo >> (8 * i)) & 255), s0);
      v[4 + i] = __fmul_rn(e4m3((r.hi >> (8 * i)) & 255), s1);
    }
  } else {
    const float s0 = e4m3(r.sc & 255), s1 = e4m3(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(__fmul_rn(e2m1((r.lo >> (4 * i)) & 15), s0), outer);
      v[4 + i] = __fmul_rn(__fmul_rn(e2m1((r.hi >> (4 * i)) & 15), s1), outer);
    }
  }
  uint4 o;
  o.x = pair(v[0], v[1]);
  o.y = pair(v[2], v[3]);
  o.z = pair(v[4], v[5]);
  o.w = pair(v[6], v[7]);
  return o;
}

// decode_ref's NVFP4 bits without its per-element branches. A magnitude code is 2^k * m (m 1 or 1.5, k -1..2), and
// e2m1 * s is exact, so bf16(e2m1 * s * outer) is 2^k * bf16(m * s * outer) while those stay normal: two products a
// scale, an 8-entry bf16 table by exponent adds, then prmt looks up four codes at once and the code's sign flips.
struct Table {
  uint32_t lo0, lo1, hi0, hi1;  // entry bytes: low bytes of codes 0..3 and 4..7, then the high bytes
};

// The table for scale s (0 when s * outer would leave the normal range, NaN included: decode_ref takes the row).
__device__ __forceinline__ bool table(float s, float outer, Table& t) {
  const float p = __fmul_rn(s, outer), q = __fmul_rn(__fmul_rn(1.5f, s), outer);
  if (!(fabsf(p) >= 0x1p-125f && fabsf(q) < 0x1p125f)) return false;  // 2^-1 p and 4 q normal, bf16 too
  const uint32_t pq = pair(p, q), bp = pq & 0xffffu;
  const uint32_t x01 = (bp & 0x8000u) | ((bp - 0x80u) << 16);  // code 0 (p's signed zero), code 1 (p / 2)
  const uint32_t x45 = pq + 0x00800080u, x67 = pq + 0x01000100u;  // codes 4, 5 (2p, 2q) and 6, 7 (4p, 4q)
  t.lo0 = __byte_perm(x01, pq, 0x6420);
  t.hi0 = __byte_perm(x01, pq, 0x7531);
  t.lo1 = __byte_perm(x45, x67, 0x6420);
  t.hi1 = __byte_perm(x45, x67, 0x7531);
  return true;
}

// Four codes (nibble i of c is element i) to two bf16 pairs: (0, 1) and (2, 3).
__device__ __forceinline__ uint2 look(const Table& t, uint32_t c) {
  const uint32_t sel = c & 0x7777u;
  const uint32_t lo = __byte_perm(t.lo0, t.lo1, sel), hi = __byte_perm(t.hi0, t.hi1, sel);
  const uint32_t s01 = ((c & 0x8u) << 12) | ((c & 0x80u) << 24), s23 = ((c & 0x800u) << 4) | ((c & 0x8000u) << 16);
  return make_uint2(__byte_perm(lo, hi, 0x5140) ^ s01, __byte_perm(lo, hi, 0x7362) ^ s23);
}

// Two e4m3 bytes (low byte first) as fp32, exact (e4m3 fits f16, subnormals and the sign of zero included).
__device__ __forceinline__ float2 e4m3x2(uint32_t b) {
  uint32_t h;
  asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.f16x2.e4m3x2 %0, a; }" : "=r"(h) : "r"(b));
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ uint4 decode(const Weight& w, const Raw& r, float outer) {
#if __CUDA_ARCH__ >= 890
  if (!w.format) {
    const float2 s = e4m3x2(r.sc);
    Table t0, t1;
    if (table(s.x, outer, t0) && table(s.y, outer, t1)) {
      const uint2 a = look(t0, r.lo), b = look(t1, r.hi);
      return make_uint4(a.x, a.y, b.x, b.y);
    }
  }
#endif
  return decode_ref(w, r, outer);
}

// experts.cuh's bf16 epilogue for NT n8 tiles; with `up`, w13 rows: even to gate[col / 2], odd to up[col / 2].
template <int RT, int NT>
__device__ __forceinline__ void store(const float (&acc)[1][RT][NT][4], int r, void* out, void* up, int N, int col0,
                                      int pr0, int pr1, bool v0, bool v1) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!(h ? v1 : v0)) continue;
    const size_t row = (size_t)(h ? pr1 : pr0) * N;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(acc[0][r][j][2 * h], acc[0][r][j][2 * h + 1]);
      if (up) {
        reinterpret_cast<__nv_bfloat16*>(out)[row + (col0 + 8 * j) / 2] = o.x;
        reinterpret_cast<__nv_bfloat16*>(up)[row + (col0 + 8 * j) / 2] = o.y;
      } else {
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + row + col0 + 8 * j) = o;
      }
    }
  }
}

template <int RT, int WARPS, int NT>
__device__ __forceinline__ void body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, Weight w,
                                     int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,
                                     const int* __restrict__ members, void* __restrict__ out, int N, int skip,
                                     void* __restrict__ up = nullptr) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(item_count) * NB;
  __shared__ __align__(16) uint8_t tiles[WARPS][8 * NT * kRowBytes];
  __shared__ __align__(16) uint8_t tile_scales[WARPS][8 * NT * 16];
  uint8_t* codes = tiles[threadIdx.x >> 5];
  uint8_t* scales = tile_scales[threadIdx.x >> 5];
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const float outer = outer_of(w, e);
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      bool v[RT][2];
      int pr[RT][2];
      const __nv_bfloat16* x[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
          x[r][h] = X + (size_t)(slots ? pr[r][h] / slots : pr[r][h]) * x_stride + 4 * t;
        }
      float acc[1][RT][NT][4];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[0][r][j][0] = acc[0][r][j][1] = acc[0][r][j][2] = acc[0][r][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      const int ts = w.format ? 4 : 8;  // steps a staged tile
      uint2 xn[2][2] = {{zero, zero}, {zero, zero}};  // decode: the next step's inputs
      if constexpr (RT == 1)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          xn[0][q] = v[0][0] ? __ldg(reinterpret_cast<const uint2*>(x[0][0] + 16 * q)) : zero;
          xn[1][q] = v[0][1] ? __ldg(reinterpret_cast<const uint2*>(x[0][1] + 16 * q)) : zero;
        }
      Tile<NT> next;  // decode (RT 1) fetches the next tile while this one sums; prompt tiles load in place
      if (RT == 1) fetch(w, e, cb, 0, KG < ts ? KG : ts, lane, next);
      for (int g0 = 0; g0 < KG; g0 += ts) {
        const int steps = KG - g0 < ts ? KG - g0 : ts;
        __syncwarp();
        if (RT != 1) fetch(w, e, cb, g0, steps, lane, next);
        put(w, steps, lane, next, codes, scales);
        __syncwarp();
        if (RT == 1 && g0 + ts < KG) fetch(w, e, cb, g0 + ts, KG - g0 - ts < ts ? KG - g0 - ts : ts, lane, next);
        for (int gg = 0; gg < steps; ++gg) {
          const int g = g0 + gg;
          uint2 cur[2][2];  // decode: this step's inputs, fetched a step early
          if constexpr (RT == 1) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              cur[0][q] = xn[0][q];
              cur[1][q] = xn[1][q];
              const uint2* pa = reinterpret_cast<const uint2*>(x[0][0] + 32 * (g + 1) + 16 * q);
              const uint2* pb = reinterpret_cast<const uint2*>(x[0][1] + 32 * (g + 1) + 16 * q);
              xn[0][q] = g + 1 < KG && v[0][0] ? __ldg(pa) : zero;
              xn[1][q] = g + 1 < KG && v[0][1] ? __ldg(pb) : zero;
            }
          }
          uint4 ww[NT];
          // decode rows take the table decode; prompt tiles keep decode_ref (same bits; nvcc 13.3, GB10, 2,048 rows
          // over 384 experts: the table costs the prompt kernel 22.4 ms a layer against 20.5)
#pragma unroll
          for (int j = 0; j < NT; ++j)
            ww[j] = RT == 1 ? decode(w, staged(w, codes, scales, gg, lane, j), outer)
                            : decode_ref(w, staged(w, codes, scales, gg, lane, j), outer);
#pragma unroll
          for (int r = 0; r < RT; ++r) {
            uint2 xa[2], xb[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              if constexpr (RT == 1) {
                xa[q] = cur[0][q];
                xb[q] = cur[1][q];
              } else {
                xa[q] = v[r][0] ? __ldg(reinterpret_cast<const uint2*>(x[r][0] + 32 * g + 16 * q)) : zero;
                xb[q] = v[r][1] ? __ldg(reinterpret_cast<const uint2*>(x[r][1] + 32 * g + 16 * q)) : zero;
              }
            }
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
              for (int j = 0; j < NT; ++j)
                mma(acc[0][r][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? ww[j].z : ww[j].x, q ? ww[j].w : ww[j].y);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if constexpr (NT == NTW)
          epilogue<3, 1, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
        else
          store<RT, NT>(acc, r, out, up, N, cb * 8 * NT + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1]);
      }
    }
  }
}

__device__ __forceinline__ void act(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                    __nv_bfloat16* __restrict__ out, int n, float gate_cap, float up_cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float raw = __bfloat162float(gate[i]);
  const float g = gate_cap * tanhf(raw / gate_cap);
  const float u = up_cap * tanhf(__bfloat162float(up[i]) / up_cap);
  // σ(raw) is its own FP32 rounding before the two left-to-right products (§6.4).
  const float sigmoid = 1.f / (1.f + expf(-raw));
  const float a = g * sigmoid * u;
  out[i] = __float2bfloat16_rn(a);
}

template <bool OUT_F32 = false>
__device__ __forceinline__ void combine(const int32_t* __restrict__ pick, const float* __restrict__ wts,
                                        const __nv_bfloat16* __restrict__ ey, void* __restrict__ out,
                                        int rows, int hidden, int slots, int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * hidden) return;
  const int r = i / hidden, h = i - r * hidden;
  float total = 0.f;
  uint32_t seen = 0;
  for (int n = 0; n < slots; ++n) {
    int best = -1;
    int32_t id = 0;
    for (int s = 0; s < slots; ++s) {
      if (seen & (1u << s)) continue;
      const int32_t expert = pick[r * slots + s];
      if (expert < 0 || expert >= experts) continue;
      if (best < 0 || expert < id) {
        best = s;
        id = expert;
      }
    }
    if (best < 0) break;
    seen |= 1u << best;
    const int pair = r * slots + best;
    const float term = __fmul_rn(__ldg(wts + pair), __bfloat162float(ey[static_cast<size_t>(pair) * hidden + h]));
    total = __fadd_rn(total, term);
  }
  if constexpr (OUT_F32) static_cast<float*>(out)[i] = total;
  else static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(total);
}

} // namespace ink2o

// Pair indices are row * slots + slot. Items hold a physical expert ID, a global member offset and a count.
// The layout is the serial scan's: experts ascending, each expert's pairs ascending, items of `tile` members each.
namespace ink2o {
constexpr int kPlanWarps = 8;
constexpr int kPlanThreads = kPlanWarps * 32;
constexpr int kPlanExperts = 512;  // modelopt.zig max_experts
constexpr int kPlanPer = kPlanExperts / kPlanThreads;

// Up to 32 pairs (a decode row or a few): one warp ranks every pair by (expert, pair).
__device__ __forceinline__ void planWarp(const int32_t* __restrict__ pick, int* __restrict__ items,
    int* __restrict__ members, int* __restrict__ item_count, int pairs, int experts, int tile) {
  const int lane = threadIdx.x & 31;
  const int32_t e = lane < pairs ? pick[lane] : -1;
  const bool ok = e >= 0 && e < experts;
  const unsigned valid = __ballot_sync(~0u, ok);
  const unsigned peers = __match_any_sync(~0u, ok ? e : -1);
  const bool lead = ok && lane == __ffs(peers) - 1;
  const int count = __popc(peers);
  const int pieces = lead ? (count + tile - 1) / tile : 0;
  int rank = 0, item_at = 0, total = 0;
  for (int q = 0; q < 32; ++q) {
    const int eq = __shfl_sync(~0u, e, q);
    const int pq = __shfl_sync(~0u, pieces, q);
    if (((valid >> q) & 1u) && (eq < e || (eq == e && q < lane))) ++rank;
    if (pq && eq < e) item_at += pq;
    total += pq;
  }
  if (ok) members[rank] = lane;
  if (lead) {
    for (int k = 0; k < pieces; ++k) {
      items[3 * (item_at + k)] = e;
      items[3 * (item_at + k) + 1] = rank + k * tile;
      items[3 * (item_at + k) + 2] = min(tile, count - k * tile);
    }
  }
  if (lane == 0) *item_count = total;
}
}  // namespace ink2o

extern "C" __global__ void __launch_bounds__(ink2o::kPlanThreads) tf_ink2moe_plan(const int32_t* __restrict__ pick,
    int* __restrict__ items, int* __restrict__ members, int* __restrict__ item_count,
    int rows, int slots, int experts, int tile) {
  using namespace ink2o;
  if (blockIdx.x) return;
  const int pairs = rows * slots;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
  if (pairs <= 32) {
    if (warp == 0) planWarp(pick, items, members, item_count, pairs, experts, tile);
    return;
  }
  // Each warp owns a contiguous pair segment: its per-expert counts, then (after the scan) its write cursors.
  __shared__ int wc[kPlanWarps][kPlanExperts];
  __shared__ int warp_sum[2][kPlanWarps];
  for (int i = tid; i < kPlanWarps * kPlanExperts; i += kPlanThreads) (&wc[0][0])[i] = 0;
  __syncthreads();
  const int seg = (pairs + kPlanWarps - 1) / kPlanWarps;
  const int lo = min(pairs, warp * seg), hi = min(pairs, lo + seg);
  for (int p = lo + lane; p < hi; p += 32) {
    const int32_t e = pick[p];
    if (e >= 0 && e < experts) atomicAdd(&wc[warp][e], 1);
  }
  __syncthreads();
  // Thread t owns experts t * kPlanPer ..: block exclusive scan of members and items over experts.
  int cnt[kPlanPer], mine_c = 0, mine_i = 0;
  for (int j = 0; j < kPlanPer; ++j) {
    const int e = tid * kPlanPer + j;
    int c = 0;
    if (e < experts)
      for (int w = 0; w < kPlanWarps; ++w) c += wc[w][e];
    cnt[j] = c;
    mine_c += c;
    mine_i += (c + tile - 1) / tile;
  }
  int inc_c = mine_c, inc_i = mine_i;
  for (int d = 1; d < 32; d <<= 1) {
    const int uc = __shfl_up_sync(~0u, inc_c, d), ui = __shfl_up_sync(~0u, inc_i, d);
    if (lane >= d) {
      inc_c += uc;
      inc_i += ui;
    }
  }
  if (lane == 31) {
    warp_sum[0][warp] = inc_c;
    warp_sum[1][warp] = inc_i;
  }
  __syncthreads();
  int base_c = inc_c - mine_c, base_i = inc_i - mine_i;
  for (int w = 0; w < warp; ++w) {
    base_c += warp_sum[0][w];
    base_i += warp_sum[1][w];
  }
  if (tid == kPlanThreads - 1) *item_count = base_i + mine_i;
  for (int j = 0; j < kPlanPer; ++j) {
    const int e = tid * kPlanPer + j;
    if (e >= experts) break;
    const int c = cnt[j];
    for (int off = 0; off < c; off += tile) {
      items[3 * base_i] = e;
      items[3 * base_i + 1] = base_c + off;
      items[3 * base_i + 2] = min(tile, c - off);
      ++base_i;
    }
    int at = base_c;  // segments in warp order keep each expert's pairs ascending
    for (int w = 0; w < kPlanWarps; ++w) {
      const int t = wc[w][e];
      wc[w][e] = at;
      at += t;
    }
    base_c += c;
  }
  __syncthreads();
  // Each warp scatters its segment 32 pairs at a time; lanes with the same expert keep lane order.
  const unsigned below = (1u << lane) - 1u;
  for (int b0 = lo; b0 < hi; b0 += 32) {
    const int p = b0 + lane;
    const int32_t e = p < hi ? pick[p] : -1;
    const bool ok = e >= 0 && e < experts;
    const unsigned peers = __match_any_sync(~0u, ok ? e : -1);
    int start = 0;
    if (ok) {
      start = wc[warp][e];
      members[start + __popc(peers & below)] = p;
    }
    __syncwarp();
    if (ok && lane == 31 - __clz(peers)) wc[warp][e] = start + __popc(peers);
    __syncwarp();
  }
}

#define TF_INK2_MOE(NAME, RT, NT)                                                                                     \
  extern "C" __global__ void __launch_bounds__(128) NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, \
      ink2o::Weight w, int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,            \
      const int* __restrict__ members, void* __restrict__ out, int N, int skip) {                                    \
    ink2o::body<RT, 4, NT>(X, x_stride, slots, w, KG, NB, items, item_count, members, out, N, skip);                   \
  }
// Decode: `up` set means the gate and up projections at once over w13's rows in order (row_step 1).
extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_up(const __nv_bfloat16* __restrict__ X, int x_stride,
    int slots, ink2o::Weight w, int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, void* __restrict__ out, int N, int skip, void* __restrict__ up) {
  ink2o::body<1, 4, ink2o::kDecodeTiles>(X, x_stride, slots, w, KG, NB, items, item_count, members, out, N, skip, up);
}
TF_INK2_MOE(tf_ink2moe_prompt_up, 4, NTW)
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_act(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* o, int n, float gc, float uc) {
  ink2o::act(g, u, o, n, gc, uc);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine(const int32_t* p, const float* w, const __nv_bfloat16* e,
    __nv_bfloat16* o, int rows, int hidden, int slots, int experts) {
  ink2o::combine<false>(p, w, e, o, rows, hidden, slots, experts);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine_f32(const int32_t* p, const float* w, const __nv_bfloat16* e,
    float* o, int rows, int hidden, int slots, int experts) {
  ink2o::combine<true>(p, w, e, o, rows, hidden, slots, experts);
}
// Vectorized uint4 (8 BF16s/thread) bit-exact ascending-expert combine for BF16 prefill outputs.
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine_bf16_vec8(
    const int32_t* __restrict__ pick, const float* __restrict__ wts,
    const __nv_bfloat16* __restrict__ ey, __nv_bfloat16* __restrict__ out,
    int rows, int hidden, int slots, int experts) {
  const int vec_h = hidden >> 3;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * vec_h) return;
  const int r = i / vec_h;
  const int hv = i - r * vec_h;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint32_t seen = 0u;
  const int32_t* pk = pick + static_cast<size_t>(r) * slots;
  const float* wt = wts + static_cast<size_t>(r) * slots;
  for (int n = 0; n < slots; ++n) {
    int best = -1;
    int32_t id = 0;
    for (int s = 0; s < slots; ++s) {
      if (seen & (1u << s)) continue;
      const int32_t ex = __ldg(pk + s);
      if (ex < 0 || ex >= experts) continue;
      if (best < 0 || ex < id) {
        best = s;
        id = ex;
      }
    }
    if (best < 0) break;
    seen |= (1u << best);
    const size_t pair = static_cast<size_t>(r) * slots + best;
    const float w = __ldg(wt + best);
    const uint4 v = tf_common::ld_nc(
        reinterpret_cast<const uint4*>(ey + pair * hidden + static_cast<size_t>(hv) * 8));
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[k]));
      acc[2 * k] = __fadd_rn(acc[2 * k], __fmul_rn(w, f.x));
      acc[2 * k + 1] = __fadd_rn(acc[2 * k + 1], __fmul_rn(w, f.y));
    }
  }
  uint4 o;
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o.x = *reinterpret_cast<const uint32_t*>(&b0);
  o.y = *reinterpret_cast<const uint32_t*>(&b1);
  o.z = *reinterpret_cast<const uint32_t*>(&b2);
  o.w = *reinterpret_cast<const uint32_t*>(&b3);
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * hidden + static_cast<size_t>(hv) * 8) = o;
}

// --- Blackwell sm_121a fused NVFP4 & MXFP8 decode / verify kernels (Patch 0087 + Wave 2A) ----------------------------
namespace ink2o_fast {

using namespace ink2o;

__device__ __forceinline__ float2 e2m1x2_to_f32(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t h;
  asm("{ .reg .b8 s; cvt.u8.u32 s, %1; cvt.rn.f16x2.e2m1x2 %0, s; }" : "=r"(h) : "r"(byte_val));
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
#else
  return make_float2(e2m1(byte_val & 0xfu), e2m1((byte_val >> 4) & 0xfu));
#endif
}

__device__ __forceinline__ float2 e4m3x2_safe(uint32_t b2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return e4m3x2(b2);
#else
  return make_float2(e4m3(b2 & 0xffu), e4m3((b2 >> 8) & 0xffu));
#endif
}

// Unified bit-exact FP32 NVFP4 dot product over 32 elements (2 x 16-element E4M3 scale groups).
// Shared by rows == 1 (M = 1) and rows in 2..32 (M = 1..4) with identical uint4 loads and explicit FMA order.
template <int M>
__device__ __forceinline__ void dot32_nvfp4_M(
    uint4 wq, uint32_t sc2, const __nv_bfloat16* const (&xp)[M], float (&acc)[M]) {
  const float2 sc = e4m3x2_safe(sc2);
  const uint32_t wc[4] = {wq.x, wq.y, wq.z, wq.w};
  if constexpr (M == 1) {
    const uint4 xv[4] = {
        __ldg(reinterpret_cast<const uint4*>(xp[0])),
        __ldg(reinterpret_cast<const uint4*>(xp[0] + 8)),
        __ldg(reinterpret_cast<const uint4*>(xp[0] + 16)),
        __ldg(reinterpret_cast<const uint4*>(xp[0] + 24)),
    };
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const float s = (g == 0) ? sc.x : sc.y;
      float ga = 0.f;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint32_t w = wc[2 * g + u];
        const float2 wf0 = e2m1x2_to_f32(w & 0xffu);
        const float2 wf1 = e2m1x2_to_f32((w >> 8) & 0xffu);
        const float2 wf2 = e2m1x2_to_f32((w >> 16) & 0xffu);
        const float2 wf3 = e2m1x2_to_f32((w >> 24) & 0xffu);
        const uint4 x = xv[2 * g + u];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
        ga = fmaf(wf0.x, f0.x, ga);
        ga = fmaf(wf0.y, f0.y, ga);
        ga = fmaf(wf1.x, f1.x, ga);
        ga = fmaf(wf1.y, f1.y, ga);
        ga = fmaf(wf2.x, f2.x, ga);
        ga = fmaf(wf2.y, f2.y, ga);
        ga = fmaf(wf3.x, f3.x, ga);
        ga = fmaf(wf3.y, f3.y, ga);
      }
      acc[0] = fmaf(ga, s, acc[0]);
    }
  } else {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const float s = (g == 0) ? sc.x : sc.y;
      float ga[M];
#pragma unroll
      for (int m = 0; m < M; ++m) ga[m] = 0.f;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint32_t w = wc[2 * g + u];
        const float2 wf0 = e2m1x2_to_f32(w & 0xffu);
        const float2 wf1 = e2m1x2_to_f32((w >> 8) & 0xffu);
        const float2 wf2 = e2m1x2_to_f32((w >> 16) & 0xffu);
        const float2 wf3 = e2m1x2_to_f32((w >> 24) & 0xffu);
        const int col = 16 * g + 8 * u;
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp[m] + col));
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
          ga[m] = fmaf(wf0.x, f0.x, ga[m]);
          ga[m] = fmaf(wf0.y, f0.y, ga[m]);
          ga[m] = fmaf(wf1.x, f1.x, ga[m]);
          ga[m] = fmaf(wf1.y, f1.y, ga[m]);
          ga[m] = fmaf(wf2.x, f2.x, ga[m]);
          ga[m] = fmaf(wf2.y, f2.y, ga[m]);
          ga[m] = fmaf(wf3.x, f3.x, ga[m]);
          ga[m] = fmaf(wf3.y, f3.y, ga[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < M; ++m) acc[m] = fmaf(ga[m], s, acc[m]);
    }
  }
}

__device__ __forceinline__ void dot32_nvfp4_add(
    uint4 wq, uint32_t sc2, const __nv_bfloat16* __restrict__ xp, float& acc) {
  const __nv_bfloat16* xp1[1] = {xp};
  float a1[1] = {acc};
  dot32_nvfp4_M<1>(wq, sc2, xp1, a1);
  acc = a1[0];
}

// Unified bit-exact FP32 MXFP8 dot product over 16 elements (one 16B uint4 of E4M3 codes + shared UE8M0 scale).
// Exact E4M3 -> FP32 (via cvt.rn.f16x2.e4m3x2) and exact power-of-2 UE8M0 scale: zero BF16 weight truncation.
template <int M>
__device__ __forceinline__ void dot16_mxfp8_M(
    uint4 wq, uint32_t sc_byte, const __nv_bfloat16* const (&xp)[M], float (&acc)[M]) {
  const float s = e8m0(sc_byte);
  const uint32_t wc[4] = {wq.x, wq.y, wq.z, wq.w};
  if constexpr (M == 1) {
    const uint4 xv[2] = {
        __ldg(reinterpret_cast<const uint4*>(xp[0])),
        __ldg(reinterpret_cast<const uint4*>(xp[0] + 8)),
    };
    float ga = 0.f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t w0 = wc[2 * u];
      const uint32_t w1 = wc[2 * u + 1];
      const float2 wf0 = e4m3x2_safe(w0 & 0xffffu);
      const float2 wf1 = e4m3x2_safe(w0 >> 16);
      const float2 wf2 = e4m3x2_safe(w1 & 0xffffu);
      const float2 wf3 = e4m3x2_safe(w1 >> 16);
      const uint4 x = xv[u];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
      ga = fmaf(wf0.x, f0.x, ga);
      ga = fmaf(wf0.y, f0.y, ga);
      ga = fmaf(wf1.x, f1.x, ga);
      ga = fmaf(wf1.y, f1.y, ga);
      ga = fmaf(wf2.x, f2.x, ga);
      ga = fmaf(wf2.y, f2.y, ga);
      ga = fmaf(wf3.x, f3.x, ga);
      ga = fmaf(wf3.y, f3.y, ga);
    }
    acc[0] = fmaf(ga, s, acc[0]);
  } else {
    float ga[M];
#pragma unroll
    for (int m = 0; m < M; ++m) ga[m] = 0.f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t w0 = wc[2 * u];
      const uint32_t w1 = wc[2 * u + 1];
      const float2 wf0 = e4m3x2_safe(w0 & 0xffffu);
      const float2 wf1 = e4m3x2_safe(w0 >> 16);
      const float2 wf2 = e4m3x2_safe(w1 & 0xffffu);
      const float2 wf3 = e4m3x2_safe(w1 >> 16);
      const int col = 8 * u;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp[m] + col));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        ga[m] = fmaf(wf0.x, f0.x, ga[m]);
        ga[m] = fmaf(wf0.y, f0.y, ga[m]);
        ga[m] = fmaf(wf1.x, f1.x, ga[m]);
        ga[m] = fmaf(wf1.y, f1.y, ga[m]);
        ga[m] = fmaf(wf2.x, f2.x, ga[m]);
        ga[m] = fmaf(wf2.y, f2.y, ga[m]);
        ga[m] = fmaf(wf3.x, f3.x, ga[m]);
        ga[m] = fmaf(wf3.y, f3.y, ga[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = fmaf(ga[m], s, acc[m]);
  }
}

__device__ __forceinline__ void dot16_mxfp8_add(
    uint4 wq, uint32_t sc_byte, const __nv_bfloat16* __restrict__ xp, float& acc) {
  const __nv_bfloat16* xp1[1] = {xp};
  float a1[1] = {acc};
  dot16_mxfp8_M<1>(wq, sc_byte, xp1, a1);
  acc = a1[0];
}

// 2 output rows sharing one 16-element activation vector (0-ULP bit-identical to two dot16_mxfp8_M<1> calls).
__device__ __forceinline__ void dot16_mxfp8_2row(
    uint4 wqA, uint32_t scA, uint4 wqB, uint32_t scB,
    const __nv_bfloat16* __restrict__ xp, float& accA, float& accB) {
  const float sA = e8m0(scA);
  const float sB = e8m0(scB);
  const uint32_t wcA[4] = {wqA.x, wqA.y, wqA.z, wqA.w};
  const uint32_t wcB[4] = {wqB.x, wqB.y, wqB.z, wqB.w};
  const uint4 xv[2] = {
      __ldg(reinterpret_cast<const uint4*>(xp)),
      __ldg(reinterpret_cast<const uint4*>(xp + 8)),
  };
  float gaA = 0.f, gaB = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const uint4 x = xv[u];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
    const uint32_t wA0 = wcA[2 * u], wA1 = wcA[2 * u + 1];
    const float2 a0 = e4m3x2_safe(wA0 & 0xffffu);
    const float2 a1 = e4m3x2_safe(wA0 >> 16);
    const float2 a2 = e4m3x2_safe(wA1 & 0xffffu);
    const float2 a3 = e4m3x2_safe(wA1 >> 16);
    gaA = fmaf(a0.x, f0.x, gaA);
    gaA = fmaf(a0.y, f0.y, gaA);
    gaA = fmaf(a1.x, f1.x, gaA);
    gaA = fmaf(a1.y, f1.y, gaA);
    gaA = fmaf(a2.x, f2.x, gaA);
    gaA = fmaf(a2.y, f2.y, gaA);
    gaA = fmaf(a3.x, f3.x, gaA);
    gaA = fmaf(a3.y, f3.y, gaA);
    const uint32_t wB0 = wcB[2 * u], wB1 = wcB[2 * u + 1];
    const float2 b0 = e4m3x2_safe(wB0 & 0xffffu);
    const float2 b1 = e4m3x2_safe(wB0 >> 16);
    const float2 b2 = e4m3x2_safe(wB1 & 0xffffu);
    const float2 b3 = e4m3x2_safe(wB1 >> 16);
    gaB = fmaf(b0.x, f0.x, gaB);
    gaB = fmaf(b0.y, f0.y, gaB);
    gaB = fmaf(b1.x, f1.x, gaB);
    gaB = fmaf(b1.y, f1.y, gaB);
    gaB = fmaf(b2.x, f2.x, gaB);
    gaB = fmaf(b2.y, f2.y, gaB);
    gaB = fmaf(b3.x, f3.x, gaB);
    gaB = fmaf(b3.y, f3.y, gaB);
  }
  accA = fmaf(gaA, sA, accA);
  accB = fmaf(gaB, sB, accB);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(~0u, v, d);
  return v;
}

// Exact binary reduction over 18 partials matching 32-lane warp_sum(d=16,8,4,2,1) with lanes 18..31 == +0.0f.
__device__ __forceinline__ float reduce18_exact(const float* p) {
  const float t0 = __fadd_rn(p[0], p[16]);
  const float t1 = __fadd_rn(p[1], p[17]);
  const float u0 = __fadd_rn(t0, __fadd_rn(p[8], 0.f));
  const float u1 = __fadd_rn(t1, __fadd_rn(p[9], 0.f));
  const float u2 = __fadd_rn(__fadd_rn(p[2], 0.f), __fadd_rn(p[10], 0.f));
  const float u3 = __fadd_rn(__fadd_rn(p[3], 0.f), __fadd_rn(p[11], 0.f));
  const float u4 = __fadd_rn(__fadd_rn(p[4], 0.f), __fadd_rn(p[12], 0.f));
  const float u5 = __fadd_rn(__fadd_rn(p[5], 0.f), __fadd_rn(p[13], 0.f));
  const float u6 = __fadd_rn(__fadd_rn(p[6], 0.f), __fadd_rn(p[14], 0.f));
  const float u7 = __fadd_rn(__fadd_rn(p[7], 0.f), __fadd_rn(p[15], 0.f));
  const float v0 = __fadd_rn(u0, u4);
  const float v1 = __fadd_rn(u1, u5);
  const float v2 = __fadd_rn(u2, u6);
  const float v3 = __fadd_rn(u3, u7);
  return __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
}

// Exact binary reduction over 36 partials matching 32-lane warp_sum on k = lane*16, stride 512.
__device__ __forceinline__ float reduce36_exact(const float* p) {
  float a0 = __fadd_rn(p[0], p[32]);
  float a1 = __fadd_rn(p[1], p[33]);
  float a2 = __fadd_rn(p[2], p[34]);
  float a3 = __fadd_rn(p[3], p[35]);
  const float t0 = __fadd_rn(a0, p[16]);
  const float t1 = __fadd_rn(a1, p[17]);
  const float t2 = __fadd_rn(a2, p[18]);
  const float t3 = __fadd_rn(a3, p[19]);
  const float t4 = __fadd_rn(p[4], p[20]);
  const float t5 = __fadd_rn(p[5], p[21]);
  const float t6 = __fadd_rn(p[6], p[22]);
  const float t7 = __fadd_rn(p[7], p[23]);
  const float t8 = __fadd_rn(p[8], p[24]);
  const float t9 = __fadd_rn(p[9], p[25]);
  const float t10 = __fadd_rn(p[10], p[26]);
  const float t11 = __fadd_rn(p[11], p[27]);
  const float t12 = __fadd_rn(p[12], p[28]);
  const float t13 = __fadd_rn(p[13], p[29]);
  const float t14 = __fadd_rn(p[14], p[30]);
  const float t15 = __fadd_rn(p[15], p[31]);
  const float u0 = __fadd_rn(t0, t8);
  const float u1 = __fadd_rn(t1, t9);
  const float u2 = __fadd_rn(t2, t10);
  const float u3 = __fadd_rn(t3, t11);
  const float u4 = __fadd_rn(t4, t12);
  const float u5 = __fadd_rn(t5, t13);
  const float u6 = __fadd_rn(t6, t14);
  const float u7 = __fadd_rn(t7, t15);
  const float v0 = __fadd_rn(u0, u4);
  const float v1 = __fadd_rn(u1, u5);
  const float v2 = __fadd_rn(u2, u6);
  const float v3 = __fadd_rn(u3, u7);
  return __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
}

// Warp-0 parallel sort of valid routed experts (slots <= 32) in ascending expert-ID order (ties break by slot).
// Loads pick, wts, and outer_of concurrently across lanes instead of serializing O(slots^2) on thread 0.
template <bool WITH_OUTER>
__device__ __forceinline__ void sort_slots_warp0(
    const int32_t* __restrict__ pick, const float* __restrict__ wts, const Weight& w, int slots,
    int32_t* sh_e, int32_t* sh_slot, float* sh_wt, float* sh_outer, int32_t& sh_nact) {
  const int lane = threadIdx.x;
  const bool in_range = lane < slots;
  const int32_t e = in_range ? __ldg(pick + lane) : -1;
  const bool ok = in_range && e >= 0 && e < w.E;
  const unsigned valid = __ballot_sync(0xffffffffu, ok);
  int rank = 0;
  for (int q = 0; q < slots; ++q) {
    const int32_t eq = __shfl_sync(0xffffffffu, e, q);
    if (((valid >> q) & 1u) && (eq < e || (eq == e && q < lane))) ++rank;
  }
  if (ok) {
    sh_e[rank] = e;
    sh_slot[rank] = lane;
    sh_wt[rank] = __ldg(wts + lane);
    if constexpr (WITH_OUTER) sh_outer[rank] = outer_of(w, e);
  }
  if (lane == 0) sh_nact = __popc(valid);
}

__device__ __forceinline__ __nv_bfloat16 softcap_swiglu(float gate_v, float up_v, float gate_cap, float up_cap) {
  const float raw = __bfloat162float(__float2bfloat16_rn(gate_v));
  const float g = gate_cap * tanhf(raw / gate_cap);
  const float u = up_cap * tanhf(__bfloat162float(__float2bfloat16_rn(up_v)) / up_cap);
  const float sigmoid = 1.f / (1.f + expf(-raw));
  return __float2bfloat16_rn(g * sigmoid * u);
}

template <int M>
__device__ __forceinline__ void w13_act_run_M(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const Weight& w, int e, int start, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ act_out, int j, int I, float gate_cap, float up_cap, int lane) {
  const long long K = w.K;
  int pr[M];
  const __nv_bfloat16* xbase[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    pr[m] = __ldg(members + start + m);
    xbase[m] = X + (long long)(pr[m] / slots) * x_stride;
  }
  const long long g_row = (long long)e * w.N + 2 * j;
  const long long u_row = g_row + 1;
  const uint8_t* g_codes = w.codes + g_row * (K / 2);
  const uint8_t* u_codes = w.codes + u_row * (K / 2);
  const uint8_t* g_scales = w.scales + g_row * (K / 16);
  const uint8_t* u_scales = w.scales + u_row * (K / 16);
  float ag[M], au[M];
#pragma unroll
  for (int m = 0; m < M; ++m) { ag[m] = 0.f; au[m] = 0.f; }
  for (int k = lane * 32; k < K; k += 1024) {
    const __nv_bfloat16* xp[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xp[m] = xbase[m] + k;
    const uint4 wqg = __ldg(reinterpret_cast<const uint4*>(g_codes + k / 2));
    const uint32_t scg = __ldg(reinterpret_cast<const uint16_t*>(g_scales + k / 16));
    dot32_nvfp4_M<M>(wqg, scg, xp, ag);
    const uint4 wqu = __ldg(reinterpret_cast<const uint4*>(u_codes + k / 2));
    const uint32_t scu = __ldg(reinterpret_cast<const uint16_t*>(u_scales + k / 16));
    dot32_nvfp4_M<M>(wqu, scu, xp, au);
  }
  const float outer = outer_of(w, e);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float gs = warp_sum(ag[m]);
    const float us = warp_sum(au[m]);
    if (lane == 0) act_out[(long long)pr[m] * I + j] = softcap_swiglu(__fmul_rn(gs, outer), __fmul_rn(us, outer), gate_cap, up_cap);
  }
}

template <int M>
__device__ __forceinline__ void w2_run_M(
    const __nv_bfloat16* __restrict__ act_in, const Weight& w,
    int e, int start, const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out,
    int h, int H, int lane) {
  const long long K = w.K;
  int pr[M];
  const __nv_bfloat16* xbase[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    pr[m] = __ldg(members + start + m);
    xbase[m] = act_in + (long long)pr[m] * K;
  }
  const long long row = (long long)e * w.N + h;
  const uint8_t* codes = w.codes + row * (K / 2);
  const uint8_t* scales = w.scales + row * (K / 16);
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int k = lane * 32; k < K; k += 1024) {
    const __nv_bfloat16* xp[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xp[m] = xbase[m] + k;
    const uint4 wq = __ldg(reinterpret_cast<const uint4*>(codes + k / 2));
    const uint32_t sc = __ldg(reinterpret_cast<const uint16_t*>(scales + k / 16));
    dot32_nvfp4_M<M>(wq, sc, xp, acc);
  }
  const float outer = outer_of(w, e);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float sum = warp_sum(acc[m]);
    if (lane == 0) down_out[(long long)pr[m] * H + h] = __float2bfloat16_rn(__fmul_rn(sum, outer));
  }
}

template <int M>
__device__ __forceinline__ void mxfp8_w13_act_run_M(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const Weight& w, int e, int start, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ act_out, int j, int I, float gate_cap, float up_cap, int lane) {
  const long long K = w.K;
  int pr[M];
  const __nv_bfloat16* xbase[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    pr[m] = __ldg(members + start + m);
    xbase[m] = X + (long long)(pr[m] / slots) * x_stride;
  }
  const long long g_row = (long long)e * w.N + 2 * j;
  const long long u_row = g_row + 1;
  const uint8_t* g_codes = w.codes + g_row * K;
  const uint8_t* u_codes = w.codes + u_row * K;
  const uint8_t* g_scales = w.scales + g_row * (K / 32);
  const uint8_t* u_scales = w.scales + u_row * (K / 32);
  float ag[M], au[M];
#pragma unroll
  for (int m = 0; m < M; ++m) { ag[m] = 0.f; au[m] = 0.f; }
  for (int k = lane * 16; k < K; k += 512) {
    const __nv_bfloat16* xp[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xp[m] = xbase[m] + k;
    const uint4 wqg = __ldg(reinterpret_cast<const uint4*>(g_codes + k));
    const uint32_t scg = __ldg(g_scales + (k >> 5));
    const uint4 wqu = __ldg(reinterpret_cast<const uint4*>(u_codes + k));
    const uint32_t scu = __ldg(u_scales + (k >> 5));
    if constexpr (M == 1) {
      dot16_mxfp8_2row(wqg, scg, wqu, scu, xp[0], ag[0], au[0]);
    } else {
      dot16_mxfp8_M<M>(wqg, scg, xp, ag);
      dot16_mxfp8_M<M>(wqu, scu, xp, au);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float gs = warp_sum(ag[m]);
    const float us = warp_sum(au[m]);
    if (lane == 0) act_out[(long long)pr[m] * I + j] = softcap_swiglu(gs, us, gate_cap, up_cap);
  }
}

template <int M>
__device__ __forceinline__ void mxfp8_w2_run_M(
    const __nv_bfloat16* __restrict__ act_in, const Weight& w,
    int e, int start, const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out,
    int h, int H, int lane) {
  const long long K = w.K;
  int pr[M];
  const __nv_bfloat16* xbase[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    pr[m] = __ldg(members + start + m);
    xbase[m] = act_in + (long long)pr[m] * K;
  }
  const long long row = (long long)e * w.N + h;
  const uint8_t* codes = w.codes + row * K;
  const uint8_t* scales = w.scales + row * (K / 32);
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int k = lane * 16; k < K; k += 512) {
    const __nv_bfloat16* xp[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xp[m] = xbase[m] + k;
    const uint4 wq = __ldg(reinterpret_cast<const uint4*>(codes + k));
    const uint32_t sc = __ldg(scales + (k >> 5));
    dot16_mxfp8_M<M>(wq, sc, xp, acc);
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float sum = warp_sum(acc[m]);
    if (lane == 0) down_out[(long long)pr[m] * H + h] = __float2bfloat16_rn(sum);
  }
}

template <int M>
__device__ __forceinline__ void nvfp4_w2_grp_k576_run(
    const __nv_bfloat16* __restrict__ act_in, const Weight& w,
    int e, int start, const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out,
    int h0, int H, int tid, float (&sh_part)[4][16][19]) {
  const int r_local = tid / 18;
  const int kg = tid - r_local * 18;
  int pr[M];
  const __nv_bfloat16* xp[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    pr[m] = __ldg(members + start + m);
    xp[m] = act_in + (long long)pr[m] * 576LL + kg * 32;
  }
  const long long row0 = (long long)e * H + h0;
  const uint4 wq = __ldg(reinterpret_cast<const uint4*>(w.codes + row0 * 288LL + tid * 16));
  const uint32_t sc = __ldg(reinterpret_cast<const uint16_t*>(w.scales + row0 * 36LL + tid * 2));
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  dot32_nvfp4_M<M>(wq, sc, xp, acc);
#pragma unroll
  for (int m = 0; m < M; ++m) sh_part[m][r_local][kg] = acc[m];
  __syncthreads();
  if (tid < 16) {
    const float outer = outer_of(w, e);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float sum = reduce18_exact(sh_part[m][tid]);
      down_out[(long long)pr[m] * H + h0 + tid] = __float2bfloat16_rn(__fmul_rn(sum, outer));
    }
  }
}

template <int M>
__device__ __forceinline__ void mxfp8_w2_grp_k576_run(
    const __nv_bfloat16* __restrict__ act_in, const Weight& w,
    int e, int start, const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out,
    int h0, int H, int tid, float (&sh_part)[4][8][37]) {
  const int r_local = tid / 36;
  const int kg16 = tid - r_local * 36;
  int pr[M];
  const __nv_bfloat16* xp[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    pr[m] = __ldg(members + start + m);
    xp[m] = act_in + (long long)pr[m] * 576LL + kg16 * 16;
  }
  const long long row0 = (long long)e * H + h0;
  const uint4 wq = __ldg(reinterpret_cast<const uint4*>(w.codes + row0 * 576LL + tid * 16));
  const uint32_t sc = __ldg(w.scales + (row0 + r_local) * 18LL + (kg16 >> 1));
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  dot16_mxfp8_M<M>(wq, sc, xp, acc);
#pragma unroll
  for (int m = 0; m < M; ++m) sh_part[m][r_local][kg16] = acc[m];
  __syncthreads();
  if (tid < 8) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float sum = reduce36_exact(sh_part[m][tid]);
      down_out[(long long)pr[m] * H + h0 + tid] = __float2bfloat16_rn(sum);
    }
  }
}

}  // namespace ink2o_fast

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_nvfp4_w13_act_r1(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ pick,
    ink2o::Weight w, __nv_bfloat16* __restrict__ act_out,
    int slots, int I, float gate_cap, float up_cap) {
  using namespace ink2o_fast;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit = blockIdx.x * 4 + warp;
  const int s = unit / I, j = unit - s * I;
  if (s >= slots) return;
  const int32_t e = __ldg(pick + s);
  if (e < 0 || e >= w.E) {
    if (lane == 0) act_out[s * I + j] = __float2bfloat16_rn(0.f);
    return;
  }
  const long long K = w.K, g_row = (long long)e * w.N + 2 * j, u_row = g_row + 1;
  const uint8_t* gc = w.codes + g_row * (K / 2);
  const uint8_t* uc = w.codes + u_row * (K / 2);
  const uint8_t* gs = w.scales + g_row * (K / 16);
  const uint8_t* us = w.scales + u_row * (K / 16);
  float ag = 0.f, au = 0.f;
  for (int k = lane * 32; k < K; k += 1024) {
    dot32_nvfp4_add(__ldg(reinterpret_cast<const uint4*>(gc + k / 2)), __ldg(reinterpret_cast<const uint16_t*>(gs + k / 16)), X + k, ag);
    dot32_nvfp4_add(__ldg(reinterpret_cast<const uint4*>(uc + k / 2)), __ldg(reinterpret_cast<const uint16_t*>(us + k / 16)), X + k, au);
  }
  ag = warp_sum(ag);
  au = warp_sum(au);
  if (lane == 0) {
    const float outer = outer_of(w, e);
    act_out[s * I + j] = softcap_swiglu(__fmul_rn(ag, outer), __fmul_rn(au, outer), gate_cap, up_cap);
  }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_nvfp4_w2_comb_r1(
    const __nv_bfloat16* __restrict__ act_in, const int32_t* __restrict__ pick, const float* __restrict__ wts,
    ink2o::Weight w, void* __restrict__ out, int slots, int out_f32) {
  using namespace ink2o_fast;
  __shared__ int32_t sh_e[32], sh_slot[32], sh_nact;
  __shared__ float sh_wt[32];
  if (threadIdx.x < 32) {
    sort_slots_warp0<false>(pick, wts, w, slots, sh_e, sh_slot, sh_wt, nullptr, sh_nact);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x * 4 + warp;
  if (h >= w.N) return;
  const long long K = w.K;
  const int n_act = sh_nact;
  float total = 0.f;
  for (int n = 0; n < n_act; ++n) {
    const int32_t best_e = sh_e[n];
    const int best = sh_slot[n];
    const long long row = (long long)best_e * w.N + h;
    const uint8_t* codes = w.codes + row * (K / 2);
    const uint8_t* scales = w.scales + row * (K / 16);
    const __nv_bfloat16* xp = act_in + best * K;
    float acc = 0.f;
    for (int k = lane * 32; k < K; k += 1024) {
      dot32_nvfp4_add(__ldg(reinterpret_cast<const uint4*>(codes + k / 2)), __ldg(reinterpret_cast<const uint16_t*>(scales + k / 16)), xp + k, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      const float ey = __bfloat162float(__float2bfloat16_rn(__fmul_rn(acc, outer_of(w, best_e))));
      total = __fadd_rn(total, __fmul_rn(sh_wt[n], ey));
    }
  }
  if (lane == 0) {
    if (out_f32) reinterpret_cast<float*>(out)[h] = total;
    else reinterpret_cast<__nv_bfloat16*>(out)[h] = __float2bfloat16_rn(total);
  }
}

// Retiled NVFP4 w2+combine for K == 576, slots <= 8, H % 16 == 0:
// 288 threads (9 warps = 16 rows x 18 K-groups), 16 rows/CTA (9.8 KB smem -> 93.75% occupancy),
// 2-stage software-pipelined expert preload, 32/32 active lanes, 100% coalesced 512B warp reads, 0-ULP bit-exact.
extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_nvfp4_w2_comb_r1_k576(
    const __nv_bfloat16* __restrict__ act_in, const int32_t* __restrict__ pick, const float* __restrict__ wts,
    ink2o::Weight w, void* __restrict__ out, int slots, int out_f32) {
  using namespace ink2o_fast;
  __shared__ int32_t sh_e[8], sh_slot[8], sh_nact;
  __shared__ float sh_wt[8], sh_outer[8];
  __shared__ float sh_part[8][16][19];
  const int tid = threadIdx.x;
  if (tid < 32) {
    sort_slots_warp0<true>(pick, wts, w, slots, sh_e, sh_slot, sh_wt, sh_outer, sh_nact);
  }
  __syncthreads();
  const int h0 = static_cast<int>(blockIdx.x) * 16;
  const int H = static_cast<int>(w.N);
  const int n_act = sh_nact;
  const int r_local = tid / 18;
  const int kg = tid - r_local * 18;
  if (n_act == 8) {
    long long rowCur = (long long)sh_e[0] * H + h0;
    uint4 wqCur = __ldg(reinterpret_cast<const uint4*>(w.codes + rowCur * 288LL + tid * 16));
    uint32_t scCur = __ldg(reinterpret_cast<const uint16_t*>(w.scales + rowCur * 36LL + tid * 2));
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      uint4 wqNext;
      uint32_t scNext;
      if (n + 1 < 8) {
        const long long rowN = (long long)sh_e[n + 1] * H + h0;
        wqNext = __ldg(reinterpret_cast<const uint4*>(w.codes + rowN * 288LL + tid * 16));
        scNext = __ldg(reinterpret_cast<const uint16_t*>(w.scales + rowN * 36LL + tid * 2));
      }
      float acc = 0.f;
      dot32_nvfp4_add(wqCur, scCur, act_in + sh_slot[n] * 576 + kg * 32, acc);
      sh_part[n][r_local][kg] = acc;
      if (n + 1 < 8) {
        wqCur = wqNext;
        scCur = scNext;
      }
    }
  } else if (n_act > 0) {
    long long rowCur = (long long)sh_e[0] * H + h0;
    uint4 wqCur = __ldg(reinterpret_cast<const uint4*>(w.codes + rowCur * 288LL + tid * 16));
    uint32_t scCur = __ldg(reinterpret_cast<const uint16_t*>(w.scales + rowCur * 36LL + tid * 2));
    for (int n = 0; n < n_act; ++n) {
      uint4 wqNext;
      uint32_t scNext;
      if (n + 1 < n_act) {
        const long long rowN = (long long)sh_e[n + 1] * H + h0;
        wqNext = __ldg(reinterpret_cast<const uint4*>(w.codes + rowN * 288LL + tid * 16));
        scNext = __ldg(reinterpret_cast<const uint16_t*>(w.scales + rowN * 36LL + tid * 2));
      }
      float acc = 0.f;
      dot32_nvfp4_add(wqCur, scCur, act_in + sh_slot[n] * 576 + kg * 32, acc);
      sh_part[n][r_local][kg] = acc;
      if (n + 1 < n_act) {
        wqCur = wqNext;
        scCur = scNext;
      }
    }
  }
  __syncthreads();
  if (tid < 16) {
    float total = 0.f;
    for (int n = 0; n < n_act; ++n) {
      const float acc = reduce18_exact(sh_part[n][tid]);
      const float ey = __bfloat162float(__float2bfloat16_rn(__fmul_rn(acc, sh_outer[n])));
      total = __fadd_rn(total, __fmul_rn(sh_wt[n], ey));
    }
    if (out_f32) reinterpret_cast<float*>(out)[h0 + tid] = total;
    else reinterpret_cast<__nv_bfloat16*>(out)[h0 + tid] = __float2bfloat16_rn(total);
  }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_nvfp4_w13_act_grp(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    ink2o::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ act_out,
    int I, float gate_cap, float up_cap) {
  using namespace ink2o_fast;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit = blockIdx.x * 4 + warp;
  if (unit >= __ldg(item_count) * I) return;
  const int it = unit / I, j = unit - it * I;
  const int e = __ldg(items + 3 * it), start = __ldg(items + 3 * it + 1), count = __ldg(items + 3 * it + 2);
  if (count == 1) {
    w13_act_run_M<1>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  } else if (count == 2) {
    w13_act_run_M<2>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  } else if (count == 3) {
    w13_act_run_M<3>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  } else {
    w13_act_run_M<4>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_nvfp4_w2_grp(
    const __nv_bfloat16* __restrict__ act_in,
    ink2o::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out) {
  using namespace ink2o_fast;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int H = (int)w.N;
  const int unit = blockIdx.x * 4 + warp;
  if (unit >= __ldg(item_count) * H) return;
  const int it = unit / H, h = unit - it * H;
  const int e = __ldg(items + 3 * it), start = __ldg(items + 3 * it + 1), count = __ldg(items + 3 * it + 2);
  if (count == 1) {
    w2_run_M<1>(act_in, w, e, start, members, down_out, h, H, lane);
  } else if (count == 2) {
    w2_run_M<2>(act_in, w, e, start, members, down_out, h, H, lane);
  } else if (count == 3) {
    w2_run_M<3>(act_in, w, e, start, members, down_out, h, H, lane);
  } else {
    w2_run_M<4>(act_in, w, e, start, members, down_out, h, H, lane);
  }
}

// Retiled NVFP4 grouped w2 for K == 576, H % 16 == 0 (rows in 2..32, tile = 4):
// 288 threads (9 warps = 16 rows x 18 K-groups), 32/32 active lanes, 100% coalesced, 0-ULP bit-exact to r1.
extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_nvfp4_w2_grp_k576(
    const __nv_bfloat16* __restrict__ act_in,
    ink2o::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out) {
  using namespace ink2o_fast;
  __shared__ float sh_part[4][16][19];
  const int H = static_cast<int>(w.N);
  const int tiles_h = H >> 4;
  const int blk = static_cast<int>(blockIdx.x);
  const int it = blk / tiles_h;
  if (it >= __ldg(item_count)) return;
  const int h0 = (blk - it * tiles_h) << 4;
  const int e = __ldg(items + 3 * it), start = __ldg(items + 3 * it + 1), count = __ldg(items + 3 * it + 2);
  const int tid = threadIdx.x;
  if (count == 1) {
    nvfp4_w2_grp_k576_run<1>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  } else if (count == 2) {
    nvfp4_w2_grp_k576_run<2>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  } else if (count == 3) {
    nvfp4_w2_grp_k576_run<3>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  } else {
    nvfp4_w2_grp_k576_run<4>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  }
}

// --- Lossless Fused MXFP8 Decode & Verify Kernels (L40-47, E4M3 + UE8M0 group=32, 0-ULP r=1..32) ---------------------

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_mxfp8_w13_act_r1(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ pick,
    ink2o::Weight w, __nv_bfloat16* __restrict__ act_out,
    int slots, int I, float gate_cap, float up_cap) {
  using namespace ink2o_fast;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit = blockIdx.x * 4 + warp;
  const int s = unit / I, j = unit - s * I;
  if (s >= slots) return;
  const int32_t e = __ldg(pick + s);
  if (e < 0 || e >= w.E) {
    if (lane == 0) act_out[s * I + j] = __float2bfloat16_rn(0.f);
    return;
  }
  const long long K = w.K, g_row = (long long)e * w.N + 2 * j, u_row = g_row + 1;
  const uint8_t* gc = w.codes + g_row * K;
  const uint8_t* uc = w.codes + u_row * K;
  const uint8_t* gs = w.scales + g_row * (K / 32);
  const uint8_t* us = w.scales + u_row * (K / 32);
  float ag = 0.f, au = 0.f;
  for (int k = lane * 16; k < K; k += 512) {
    const uint4 wqg = __ldg(reinterpret_cast<const uint4*>(gc + k));
    const uint32_t scg = __ldg(gs + (k >> 5));
    const uint4 wqu = __ldg(reinterpret_cast<const uint4*>(uc + k));
    const uint32_t scu = __ldg(us + (k >> 5));
    dot16_mxfp8_2row(wqg, scg, wqu, scu, X + k, ag, au);
  }
  ag = warp_sum(ag);
  au = warp_sum(au);
  if (lane == 0) {
    act_out[s * I + j] = softcap_swiglu(ag, au, gate_cap, up_cap);
  }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_mxfp8_w2_comb_r1(
    const __nv_bfloat16* __restrict__ act_in, const int32_t* __restrict__ pick, const float* __restrict__ wts,
    ink2o::Weight w, void* __restrict__ out, int slots, int out_f32) {
  using namespace ink2o_fast;
  __shared__ int32_t sh_e[32], sh_slot[32], sh_nact;
  __shared__ float sh_wt[32];
  if (threadIdx.x < 32) {
    sort_slots_warp0<false>(pick, wts, w, slots, sh_e, sh_slot, sh_wt, nullptr, sh_nact);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x * 4 + warp;
  if (h >= w.N) return;
  const long long K = w.K;
  const int n_act = sh_nact;
  float total = 0.f;
  for (int n = 0; n < n_act; ++n) {
    const int32_t best_e = sh_e[n];
    const int best = sh_slot[n];
    const long long row = (long long)best_e * w.N + h;
    const uint8_t* codes = w.codes + row * K;
    const uint8_t* scales = w.scales + row * (K / 32);
    const __nv_bfloat16* xp = act_in + best * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
      dot16_mxfp8_add(__ldg(reinterpret_cast<const uint4*>(codes + k)), __ldg(scales + (k >> 5)), xp + k, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      const float ey = __bfloat162float(__float2bfloat16_rn(acc));
      total = __fadd_rn(total, __fmul_rn(sh_wt[n], ey));
    }
  }
  if (lane == 0) {
    if (out_f32) reinterpret_cast<float*>(out)[h] = total;
    else reinterpret_cast<__nv_bfloat16*>(out)[h] = __float2bfloat16_rn(total);
  }
}

// Retiled MXFP8 w2+combine for K == 576, slots <= 8, H % 8 == 0:
// 288 threads (9 warps = 8 rows x 36 K16-groups), 8 rows/CTA (9.5 KB smem -> 93.75% occupancy),
// 2-stage software-pipelined expert preload, 32/32 active lanes, 100% coalesced 512B warp reads, 0-ULP bit-exact.
extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_mxfp8_w2_comb_r1_k576(
    const __nv_bfloat16* __restrict__ act_in, const int32_t* __restrict__ pick, const float* __restrict__ wts,
    ink2o::Weight w, void* __restrict__ out, int slots, int out_f32) {
  using namespace ink2o_fast;
  __shared__ int32_t sh_e[8], sh_slot[8], sh_nact;
  __shared__ float sh_wt[8];
  __shared__ float sh_part[8][8][37];
  const int tid = threadIdx.x;
  if (tid < 32) {
    sort_slots_warp0<false>(pick, wts, w, slots, sh_e, sh_slot, sh_wt, nullptr, sh_nact);
  }
  __syncthreads();
  const int h0 = static_cast<int>(blockIdx.x) * 8;
  const int H = static_cast<int>(w.N);
  const int n_act = sh_nact;
  const int r_local = tid / 36;
  const int kg16 = tid - r_local * 36;
  const int sc_off = kg16 >> 1;
  if (n_act == 8) {
    long long rowCur = (long long)sh_e[0] * H + h0;
    uint4 wqCur = __ldg(reinterpret_cast<const uint4*>(w.codes + rowCur * 576LL + tid * 16));
    uint32_t scCur = __ldg(w.scales + (rowCur + r_local) * 18LL + sc_off);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      uint4 wqNext;
      uint32_t scNext;
      if (n + 1 < 8) {
        const long long rowN = (long long)sh_e[n + 1] * H + h0;
        wqNext = __ldg(reinterpret_cast<const uint4*>(w.codes + rowN * 576LL + tid * 16));
        scNext = __ldg(w.scales + (rowN + r_local) * 18LL + sc_off);
      }
      float acc = 0.f;
      dot16_mxfp8_add(wqCur, scCur, act_in + sh_slot[n] * 576 + kg16 * 16, acc);
      sh_part[n][r_local][kg16] = acc;
      if (n + 1 < 8) {
        wqCur = wqNext;
        scCur = scNext;
      }
    }
  } else if (n_act > 0) {
    long long rowCur = (long long)sh_e[0] * H + h0;
    uint4 wqCur = __ldg(reinterpret_cast<const uint4*>(w.codes + rowCur * 576LL + tid * 16));
    uint32_t scCur = __ldg(w.scales + (rowCur + r_local) * 18LL + sc_off);
    for (int n = 0; n < n_act; ++n) {
      uint4 wqNext;
      uint32_t scNext;
      if (n + 1 < n_act) {
        const long long rowN = (long long)sh_e[n + 1] * H + h0;
        wqNext = __ldg(reinterpret_cast<const uint4*>(w.codes + rowN * 576LL + tid * 16));
        scNext = __ldg(w.scales + (rowN + r_local) * 18LL + sc_off);
      }
      float acc = 0.f;
      dot16_mxfp8_add(wqCur, scCur, act_in + sh_slot[n] * 576 + kg16 * 16, acc);
      sh_part[n][r_local][kg16] = acc;
      if (n + 1 < n_act) {
        wqCur = wqNext;
        scCur = scNext;
      }
    }
  }
  __syncthreads();
  if (tid < 8) {
    float total = 0.f;
    for (int n = 0; n < n_act; ++n) {
      const float acc = reduce36_exact(sh_part[n][tid]);
      const float ey = __bfloat162float(__float2bfloat16_rn(acc));
      total = __fadd_rn(total, __fmul_rn(sh_wt[n], ey));
    }
    if (out_f32) reinterpret_cast<float*>(out)[h0 + tid] = total;
    else reinterpret_cast<__nv_bfloat16*>(out)[h0 + tid] = __float2bfloat16_rn(total);
  }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_mxfp8_w13_act_grp(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    ink2o::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ act_out,
    int I, float gate_cap, float up_cap) {
  using namespace ink2o_fast;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int unit = blockIdx.x * 4 + warp;
  if (unit >= __ldg(item_count) * I) return;
  const int it = unit / I, j = unit - it * I;
  const int e = __ldg(items + 3 * it), start = __ldg(items + 3 * it + 1), count = __ldg(items + 3 * it + 2);
  if (count == 1) {
    mxfp8_w13_act_run_M<1>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  } else if (count == 2) {
    mxfp8_w13_act_run_M<2>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  } else if (count == 3) {
    mxfp8_w13_act_run_M<3>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  } else {
    mxfp8_w13_act_run_M<4>(X, x_stride, slots, w, e, start, members, act_out, j, I, gate_cap, up_cap, lane);
  }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_mxfp8_w2_grp(
    const __nv_bfloat16* __restrict__ act_in,
    ink2o::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out) {
  using namespace ink2o_fast;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int H = (int)w.N;
  const int unit = blockIdx.x * 4 + warp;
  if (unit >= __ldg(item_count) * H) return;
  const int it = unit / H, h = unit - it * H;
  const int e = __ldg(items + 3 * it), start = __ldg(items + 3 * it + 1), count = __ldg(items + 3 * it + 2);
  if (count == 1) {
    mxfp8_w2_run_M<1>(act_in, w, e, start, members, down_out, h, H, lane);
  } else if (count == 2) {
    mxfp8_w2_run_M<2>(act_in, w, e, start, members, down_out, h, H, lane);
  } else if (count == 3) {
    mxfp8_w2_run_M<3>(act_in, w, e, start, members, down_out, h, H, lane);
  } else {
    mxfp8_w2_run_M<4>(act_in, w, e, start, members, down_out, h, H, lane);
  }
}

extern "C" __global__ void __launch_bounds__(288) tf_ink2moe_mxfp8_w2_grp_k576(
    const __nv_bfloat16* __restrict__ act_in,
    ink2o::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ down_out) {
  using namespace ink2o_fast;
  __shared__ float sh_part[4][8][37];
  const int H = static_cast<int>(w.N);
  const int tiles_h = H >> 3;
  const int blk = static_cast<int>(blockIdx.x);
  const int it = blk / tiles_h;
  if (it >= __ldg(item_count)) return;
  const int h0 = (blk - it * tiles_h) << 3;
  const int e = __ldg(items + 3 * it), start = __ldg(items + 3 * it + 1), count = __ldg(items + 3 * it + 2);
  const int tid = threadIdx.x;
  if (count == 1) {
    mxfp8_w2_grp_k576_run<1>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  } else if (count == 2) {
    mxfp8_w2_grp_k576_run<2>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  } else if (count == 3) {
    mxfp8_w2_grp_k576_run<3>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  } else {
    mxfp8_w2_grp_k576_run<4>(act_in, w, e, start, members, down_out, h0, H, tid, sh_part);
  }
}

// --- Lossless BF16-Activation MXFP8 Prefill Kernels (BM=128, BN=64, BK=128, 48 KiB static smem, 0 bit diffs) -------
namespace ink2o_mxfp8_prefill {

__device__ __forceinline__ uint32_t e8m0_to_bf16x2(uint32_t sc) {
  const uint32_t s16 = (sc == 0u) ? 0x0040u : (sc << 7);
  return s16 | (s16 << 16);
}

// Exact lossless E4M3 x UE8M0 -> BF16x2 decode (0 bit diffs across all 65,536 pairs vs ink2o::decode_ref).
__device__ __forceinline__ uint32_t decode_e4m3x2_bf16x2(uint32_t b2, uint32_t sc_bf16x2, float sc_f32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  (void)sc_f32;
  uint32_t h;
  asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.f16x2.e4m3x2 %0, a; }" : "=r"(h) : "r"(b2));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(*reinterpret_cast<const uint32_t*>(&bf)), "r"(sc_bf16x2));
  return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  (void)sc_bf16x2;
  uint32_t h;
  asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.f16x2.e4m3x2 %0, a; }" : "=r"(h) : "r"(b2));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 bf = __floats2bfloat162_rn(__fmul_rn(f.x, sc_f32), __fmul_rn(f.y, sc_f32));
  return *reinterpret_cast<const uint32_t*>(&bf);
#else
  (void)sc_bf16x2;
  const __nv_bfloat162 bf = __floats2bfloat162_rn(
      __fmul_rn(ink2o::e4m3(b2 & 0xffu), sc_f32),
      __fmul_rn(ink2o::e4m3((b2 >> 8) & 0xffu), sc_f32));
  return *reinterpret_cast<const uint32_t*>(&bf);
#endif
}

__device__ __forceinline__ void decode16_e4m3_to_bf16(uint4 codes, uint32_t sc_byte, uint4& out0, uint4& out1) {
  const uint32_t sc2 = e8m0_to_bf16x2(sc_byte);
  const float scf = ink2o::e8m0(sc_byte);
  out0.x = decode_e4m3x2_bf16x2(codes.x & 0xffffu, sc2, scf);
  out0.y = decode_e4m3x2_bf16x2(codes.x >> 16, sc2, scf);
  out0.z = decode_e4m3x2_bf16x2(codes.y & 0xffffu, sc2, scf);
  out0.w = decode_e4m3x2_bf16x2(codes.y >> 16, sc2, scf);
  out1.x = decode_e4m3x2_bf16x2(codes.z & 0xffffu, sc2, scf);
  out1.y = decode_e4m3x2_bf16x2(codes.z >> 16, sc2, scf);
  out1.z = decode_e4m3x2_bf16x2(codes.w & 0xffffu, sc2, scf);
  out1.w = decode_e4m3x2_bf16x2(codes.w >> 16, sc2, scf);
}

__device__ __forceinline__ int swz8(int row) {
  return ((row & 3) << 1) | ((row >> 2) & 1);
}

__device__ __forceinline__ __nv_bfloat16 softcap_swiglu(float gate_v, float up_v, float gate_cap, float up_cap) {
  const float raw = ink2o::bf(gate_v);
  const float u_raw = ink2o::bf(up_v);
  const float g = gate_cap * tanhf(raw / gate_cap);
  const float u = up_cap * tanhf(u_raw / up_cap);
  const float sig = 1.f / (1.f + expf(-raw));
  return __float2bfloat16_rn(g * sig * u);
}

}  // namespace ink2o_mxfp8_prefill

// Lossless BF16-act MXFP8 fused w13 + SwiGLU (BM=128, BN=64, BK=128, 49,152 B static smem, 2 CTAs/SM, 0 bit diffs).
// Requires K % 128 == 0, N % 64 == 0, caps > 0, 16B aligned X & codes, x_stride % 8 == 0; planned with tile=128.
extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_mxfp8_w13_bm128_act(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ act_out, float gate_cap, float up_cap) {
  using namespace ink2o_mxfp8_prefill;
  constexpr int BM = 128, BN = 64, BK = 128, ROW_B = BK * 2;
  __shared__ __align__(16) uint8_t sm[(BM + BN) * ROW_B];  // 49,152 B exact (2 CTAs/SM)
  uint8_t* a_sm = sm;
  uint8_t* b_sm = sm + BM * ROW_B;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gq = lane >> 2, t = lane & 3;
  const int K = static_cast<int>(w.K), ks = K >> 5, steps = K >> 7;

  const int ar0 = tid >> 4, ac0 = tid & 15;
  int ar_idx[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = ar0 + 16 * i;
    if (r < cnt) {
      const int p = __ldg(members + first + r);
      ar_idx[i] = slots ? (p / slots) : p;
    } else {
      ar_idx[i] = -1;
    }
  }

  const int br0 = tid >> 3, bc0 = tid & 7;
  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0 + br0) * K + 16 * bc0;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0 + br0) * ks + (bc0 >> 1);
  const size_t b_c_step = static_cast<size_t>(32) * K;
  const size_t b_s_step = static_cast<size_t>(32) * ks;

  uint4 breg[2];
  uint32_t bsreg[2];
  auto prefetch_B = [&](int step) {
    const size_t bk_off = static_cast<size_t>(step) * 128;
    const size_t bs_off = static_cast<size_t>(step) * 4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      breg[i] = tf_common::ld_nc(reinterpret_cast<const uint4*>(b_codes_base + i * b_c_step + bk_off));
      bsreg[i] = __ldg(b_scales_base + i * b_s_step + bs_off);
    }
  };
  auto commit_B = [&]() {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = br0 + 32 * i;
      uint4 d0, d1;
      decode16_e4m3_to_bf16(breg[i], bsreg[i], d0, d1);
      const int sw = swz8(r);
      *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0) ^ sw)) = d0;
      *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0 + 1) ^ sw)) = d1;
    }
  };

  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const bool active = 16 * warp < cnt;
  const int a_row0 = 16 * warp;
  const int sub = 8 * (t & 1);

  prefetch_B(0);
  for (int k = 0; k < steps; ++k) {
    if (k > 0) __syncthreads();
    const size_t ak_off = static_cast<size_t>(k) * 128;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = ar0 + 16 * i;
      const int ar = ar_idx[i];
      const int sc = ac0 ^ swz8(r);
      tf_common::cp16z(a_sm + r * ROW_B + 16 * sc,
                       ar >= 0 ? X + static_cast<size_t>(ar) * x_stride + ak_off + 8 * ac0 : X, ar >= 0);
    }
    tf_common::cp_commit();
    commit_B();
    tf_common::cp_wait<0>();
    __syncthreads();
    if (k + 1 < steps) prefetch_B(k + 1);
    if (!active) continue;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int rA0 = a_row0 + gq, rA1 = rA0 + 8;
      const int ca0 = (2 * q + (t >> 1)) ^ swz8(rA0);
      const int ca1 = (2 * q + (t >> 1)) ^ swz8(rA1);
      const uint2 va0 = *reinterpret_cast<const uint2*>(a_sm + rA0 * ROW_B + 16 * ca0 + sub);
      const uint2 va1 = *reinterpret_cast<const uint2*>(a_sm + rA1 * ROW_B + 16 * ca1 + sub);
      uint32_t a[4] = {va0.x, va1.x, va0.y, va1.y};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int rB = 8 * j + gq;
        const int cb_ = (2 * q + (t >> 1)) ^ swz8(rB);
        const uint2 vb = *reinterpret_cast<const uint2*>(b_sm + rB * ROW_B + 16 * cb_ + sub);
        qmm_frag::mma(acc[j], a, vb.x, vb.y);
      }
    }
  }
  if (!active) return;

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 16 * warp + gq + 8 * h;
    if (r >= cnt) continue;
    const int p = __ldg(members + first + r);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = n0 + 8 * j + 2 * t;
      const size_t at = static_cast<size_t>(p) * (w.N / 2) + col / 2;
      act_out[at] = softcap_swiglu(acc[j][2 * h], acc[j][2 * h + 1], gate_cap, up_cap);
    }
  }
}

// Lossless BF16-act MXFP8 w2 for K=576 (4x128 + 64 tail, BM=128, BN=64, 49,152 B static smem, 2 CTAs/SM, 0 bit diffs).
// Requires K == 576, N % 64 == 0, 16B aligned X & codes, 4B aligned out; planned with tile=128.
extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_mxfp8_w2_bm128_k576(
    const __nv_bfloat16* __restrict__ X, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out) {
  using namespace ink2o_mxfp8_prefill;
  constexpr int BM = 128, BN = 64, BK = 128, ROW_B = BK * 2;
  __shared__ __align__(16) uint8_t sm[(BM + BN) * ROW_B];  // 49,152 B exact (2 CTAs/SM)
  uint8_t* a_sm = sm;
  uint8_t* b_sm = sm + BM * ROW_B;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gq = lane >> 2, t = lane & 3;

  const int ar0 = tid >> 4, ac0 = tid & 15;
  int pr_full[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = ar0 + 16 * i;
    pr_full[i] = (r < cnt) ? __ldg(members + first + r) : -1;
  }

  const int br0 = tid >> 3, bc0 = tid & 7;
  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0 + br0) * 576 + 16 * bc0;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0 + br0) * 18 + (bc0 >> 1);
  const int tar0 = tid >> 3, tac0 = tid & 7;
  const int tbr0 = tid >> 2, tbc0 = tid & 3;

  uint4 breg[2];
  uint32_t bsreg[2];
  auto prefetch_B_full = [&](int step) {
    const size_t koff = static_cast<size_t>(step) * 128;
    const size_t soff = static_cast<size_t>(step) * 4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      breg[i] = tf_common::ld_nc(reinterpret_cast<const uint4*>(b_codes_base + static_cast<size_t>(i * 32) * 576 + koff));
      bsreg[i] = __ldg(b_scales_base + static_cast<size_t>(i * 32) * 18 + soff);
    }
  };
  auto commit_B_full = [&]() {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = br0 + 32 * i;
      uint4 d0, d1;
      decode16_e4m3_to_bf16(breg[i], bsreg[i], d0, d1);
      const int sw = swz8(r);
      *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0) ^ sw)) = d0;
      *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0 + 1) ^ sw)) = d1;
    }
  };
  auto prefetch_B_tail = [&]() {
    breg[0] = tf_common::ld_nc(reinterpret_cast<const uint4*>(
        w.codes + static_cast<size_t>(e * w.N + n0 + tbr0) * 576 + 512 + 16 * tbc0));
    bsreg[0] = __ldg(w.scales + static_cast<size_t>(e * w.N + n0 + tbr0) * 18 + 16 + (tbc0 >> 1));
  };
  auto commit_B_tail = [&]() {
    uint4 d0, d1;
    decode16_e4m3_to_bf16(breg[0], bsreg[0], d0, d1);
    const int sw = swz8(tbr0);
    *reinterpret_cast<uint4*>(b_sm + tbr0 * ROW_B + 16 * ((2 * tbc0) ^ sw)) = d0;
    *reinterpret_cast<uint4*>(b_sm + tbr0 * ROW_B + 16 * ((2 * tbc0 + 1) ^ sw)) = d1;
  };

  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const bool active = 16 * warp < cnt;
  const int a_row0 = 16 * warp;
  const int sub = 8 * (t & 1);

  prefetch_B_full(0);
  for (int k = 0; k < 5; ++k) {
    if (k > 0) __syncthreads();
    if (k < 4) {
      const size_t koff = static_cast<size_t>(k) * 128;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = ar0 + 16 * i;
        const int p = pr_full[i];
        tf_common::cp16z(a_sm + r * ROW_B + 16 * (ac0 ^ swz8(r)),
                         p >= 0 ? X + static_cast<size_t>(p) * 576 + koff + 8 * ac0 : X, p >= 0);
      }
      tf_common::cp_commit();
      commit_B_full();
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = tar0 + 32 * i;
        const int p = (r < cnt) ? __ldg(members + first + r) : -1;
        tf_common::cp16z(a_sm + r * ROW_B + 16 * (tac0 ^ swz8(r)),
                         p >= 0 ? X + static_cast<size_t>(p) * 576 + 512 + 8 * tac0 : X, p >= 0);
      }
      tf_common::cp_commit();
      commit_B_tail();
    }
    tf_common::cp_wait<0>();
    __syncthreads();
    if (k < 3) prefetch_B_full(k + 1);
    else if (k == 3) prefetch_B_tail();
    if (!active) continue;

    const int nq = (k < 4) ? 8 : 4;
    for (int q = 0; q < nq; ++q) {
      const int rA0 = a_row0 + gq, rA1 = rA0 + 8;
      const int ca0 = (2 * q + (t >> 1)) ^ swz8(rA0);
      const int ca1 = (2 * q + (t >> 1)) ^ swz8(rA1);
      const uint2 va0 = *reinterpret_cast<const uint2*>(a_sm + rA0 * ROW_B + 16 * ca0 + sub);
      const uint2 va1 = *reinterpret_cast<const uint2*>(a_sm + rA1 * ROW_B + 16 * ca1 + sub);
      uint32_t a[4] = {va0.x, va1.x, va0.y, va1.y};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int rB = 8 * j + gq;
        const int cb_ = (2 * q + (t >> 1)) ^ swz8(rB);
        const uint2 vb = *reinterpret_cast<const uint2*>(b_sm + rB * ROW_B + 16 * cb_ + sub);
        qmm_frag::mma(acc[j], a, vb.x, vb.y);
      }
    }
  }
  if (!active) return;

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 16 * warp + gq + 8 * h;
    if (r >= cnt) continue;
    const int p = __ldg(members + first + r);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = n0 + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * w.N + col) =
          __floats2bfloat162_rn(acc[j][2 * h], acc[j][2 * h + 1]);
    }
  }
}

// Persistent M-loop lossless BF16-act MXFP8 w13 + SwiGLU (Lever #3, NSUB=3, BM_STEP=192, BN=64, BK=128, 33,536 B smem, 0 spills).
// Bit-exact (0 bit diffs) vs tf_ink2moe_mxfp8_w13_bm128_act; faster on large chunks (rows > 8192).
extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_mxfp8_w13_sub3_persist(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ act_out, float gate_cap, float up_cap) {
  using namespace ink2o_mxfp8_prefill;
  constexpr int NSUB = 3, BM_SUB = 64, BN = 64, BK = 128, ROW_B = BK * 2;
  constexpr int BM_STEP = NSUB * BM_SUB;
  __shared__ __align__(16) uint8_t sm[(BM_SUB + BN) * ROW_B];  // 32,768 B
  __shared__ int arow[BM_STEP];                                // 768 B -> 33,536 B total
  uint8_t* a_sm = sm;
  uint8_t* b_sm = sm + BM_SUB * ROW_B;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warp_m = warp >> 1, warp_n = warp & 1;
  const int gq = lane >> 2, t = lane & 3;
  const int K = static_cast<int>(w.K), ks = K >> 5, steps = K >> 7;
  const int ar0 = tid >> 4, ac0 = tid & 15, br0 = tid >> 3, bc0 = tid & 7;
  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0 + br0) * K + 16 * bc0;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0 + br0) * ks + (bc0 >> 1);
  const size_t b_c_step = static_cast<size_t>(32) * K, b_s_step = static_cast<size_t>(32) * ks;
  const int a_row0 = 16 * warp_m, sub = 8 * (t & 1);

  for (int m_base = 0; m_base < cnt; m_base += BM_STEP) {
    if (m_base > 0) __syncthreads();
    const int rem = cnt - m_base;
    const int n_sub = min(NSUB, (rem + BM_SUB - 1) / BM_SUB);
    for (int idx = tid; idx < BM_STEP; idx += 256) {
      if (idx < rem) {
        const int p = __ldg(members + first + m_base + idx);
        arow[idx] = slots ? (p / slots) : p;
      } else {
        arow[idx] = -1;
      }
    }
    __syncthreads();
    float acc[NSUB][4][4];
#pragma unroll
    for (int s = 0; s < NSUB; ++s)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[s][j][0] = acc[s][j][1] = acc[s][j][2] = acc[s][j][3] = 0.f;

    uint4 breg[2];
    uint32_t bsreg[2];
    auto prefetch_B = [&](int step) {
      const size_t bk_off = static_cast<size_t>(step) * 128, bs_off = static_cast<size_t>(step) * 4;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        breg[i] = tf_common::ld_nc(reinterpret_cast<const uint4*>(b_codes_base + i * b_c_step + bk_off));
        bsreg[i] = __ldg(b_scales_base + i * b_s_step + bs_off);
      }
    };
    auto commit_B = [&]() {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = br0 + 32 * i;
        uint4 d0, d1;
        decode16_e4m3_to_bf16(breg[i], bsreg[i], d0, d1);
        const int sw = swz8(r);
        *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0) ^ sw)) = d0;
        *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0 + 1) ^ sw)) = d1;
      }
    };
    auto stage_A = [&](int sub_idx, int step) {
      const size_t ak_off = static_cast<size_t>(step) * 128;
      const int sub_off = sub_idx * BM_SUB;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = ar0 + 16 * i, ar = arow[sub_off + r];
        tf_common::cp16z(a_sm + r * ROW_B + 16 * (ac0 ^ swz8(r)),
                         ar >= 0 ? X + static_cast<size_t>(ar) * x_stride + ak_off + 8 * ac0 : X, ar >= 0);
      }
      tf_common::cp_commit();
    };

    prefetch_B(0);
    for (int k = 0; k < steps; ++k) {
      if (k > 0) __syncthreads();
      stage_A(0, k);
      commit_B();
      tf_common::cp_wait<0>();
      __syncthreads();
#pragma unroll
      for (int s = 0; s < NSUB; ++s) {
        if (s >= n_sub) break;
        if (s > 0) {
          __syncthreads();
          stage_A(s, k);
          tf_common::cp_wait<0>();
          __syncthreads();
        }
        if (s + 1 == n_sub && k + 1 < steps) prefetch_B(k + 1);
        if (s * BM_SUB + 16 * warp_m < rem) {
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            const int rA0 = a_row0 + gq, rA1 = rA0 + 8;
            const uint2 va0 = *reinterpret_cast<const uint2*>(a_sm + rA0 * ROW_B + 16 * ((2 * q + (t >> 1)) ^ swz8(rA0)) + sub);
            const uint2 va1 = *reinterpret_cast<const uint2*>(a_sm + rA1 * ROW_B + 16 * ((2 * q + (t >> 1)) ^ swz8(rA1)) + sub);
            uint32_t a[4] = {va0.x, va1.x, va0.y, va1.y};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int rB = 32 * warp_n + 8 * j + gq;
              const uint2 vb = *reinterpret_cast<const uint2*>(b_sm + rB * ROW_B + 16 * ((2 * q + (t >> 1)) ^ swz8(rB)) + sub);
              qmm_frag::mma(acc[s][j], a, vb.x, vb.y);
            }
          }
        }
      }
    }
#pragma unroll
    for (int s = 0; s < NSUB; ++s) {
      if (s >= n_sub) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_local = s * BM_SUB + 16 * warp_m + gq + 8 * h;
        if (r_local >= rem) continue;
        const int p = __ldg(members + first + m_base + r_local);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = n0 + 32 * warp_n + 8 * j + 2 * t;
          const size_t at = static_cast<size_t>(p) * (w.N / 2) + col / 2;
          act_out[at] = softcap_swiglu(acc[s][j][2 * h], acc[s][j][2 * h + 1], gate_cap, up_cap);
        }
      }
    }
  }
}

// Persistent M-loop lossless BF16-act MXFP8 w2 for K=576 (Lever #3, NSUB=3, BM_STEP=192, BN=64, 33,536 B smem, 0 spills).
// Bit-exact (0 bit diffs) vs tf_ink2moe_mxfp8_w2_bm128_k576; faster on large chunks (rows > 8192).
extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_mxfp8_w2_sub3_persist(
    const __nv_bfloat16* __restrict__ X, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out) {
  using namespace ink2o_mxfp8_prefill;
  constexpr int NSUB = 3, BM_SUB = 64, BN = 64, BK = 128, ROW_B = BK * 2;
  constexpr int BM_STEP = NSUB * BM_SUB;
  __shared__ __align__(16) uint8_t sm[(BM_SUB + BN) * ROW_B];  // 32,768 B
  __shared__ int prow[BM_STEP];                                // 768 B -> 33,536 B total
  uint8_t* a_sm = sm;
  uint8_t* b_sm = sm + BM_SUB * ROW_B;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warp_m = warp >> 1, warp_n = warp & 1;
  const int gq = lane >> 2, t = lane & 3;
  const int ar0 = tid >> 4, ac0 = tid & 15, br0 = tid >> 3, bc0 = tid & 7;
  const int tar0 = tid >> 3, tac0 = tid & 7, tbr0 = tid >> 2, tbc0 = tid & 3;
  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0 + br0) * 576 + 16 * bc0;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0 + br0) * 18 + (bc0 >> 1);
  const int a_row0 = 16 * warp_m, sub = 8 * (t & 1);

  for (int m_base = 0; m_base < cnt; m_base += BM_STEP) {
    if (m_base > 0) __syncthreads();
    const int rem = cnt - m_base;
    const int n_sub = min(NSUB, (rem + BM_SUB - 1) / BM_SUB);
    for (int idx = tid; idx < BM_STEP; idx += 256) prow[idx] = (idx < rem) ? __ldg(members + first + m_base + idx) : -1;
    __syncthreads();
    float acc[NSUB][4][4];
#pragma unroll
    for (int s = 0; s < NSUB; ++s)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[s][j][0] = acc[s][j][1] = acc[s][j][2] = acc[s][j][3] = 0.f;

    uint4 breg[2];
    uint32_t bsreg[2];
    auto prefetch_B_full = [&](int step) {
      const size_t koff = static_cast<size_t>(step) * 128, soff = static_cast<size_t>(step) * 4;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        breg[i] = tf_common::ld_nc(reinterpret_cast<const uint4*>(b_codes_base + static_cast<size_t>(i * 32) * 576 + koff));
        bsreg[i] = __ldg(b_scales_base + static_cast<size_t>(i * 32) * 18 + soff);
      }
    };
    auto commit_B_full = [&]() {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = br0 + 32 * i;
        uint4 d0, d1;
        decode16_e4m3_to_bf16(breg[i], bsreg[i], d0, d1);
        const int sw = swz8(r);
        *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0) ^ sw)) = d0;
        *reinterpret_cast<uint4*>(b_sm + r * ROW_B + 16 * ((2 * bc0 + 1) ^ sw)) = d1;
      }
    };
    auto prefetch_B_tail = [&]() {
      breg[0] = tf_common::ld_nc(reinterpret_cast<const uint4*>(
          w.codes + static_cast<size_t>(e * w.N + n0 + tbr0) * 576 + 512 + 16 * tbc0));
      bsreg[0] = __ldg(w.scales + static_cast<size_t>(e * w.N + n0 + tbr0) * 18 + 16 + (tbc0 >> 1));
    };
    auto commit_B_tail = [&]() {
      uint4 d0, d1;
      decode16_e4m3_to_bf16(breg[0], bsreg[0], d0, d1);
      const int sw = swz8(tbr0);
      *reinterpret_cast<uint4*>(b_sm + tbr0 * ROW_B + 16 * ((2 * tbc0) ^ sw)) = d0;
      *reinterpret_cast<uint4*>(b_sm + tbr0 * ROW_B + 16 * ((2 * tbc0 + 1) ^ sw)) = d1;
    };
    auto stage_A_full = [&](int sub_idx, int step) {
      const size_t koff = static_cast<size_t>(step) * 128;
      const int sub_off = sub_idx * BM_SUB;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = ar0 + 16 * i, p = prow[sub_off + r];
        tf_common::cp16z(a_sm + r * ROW_B + 16 * (ac0 ^ swz8(r)),
                         p >= 0 ? X + static_cast<size_t>(p) * 576 + koff + 8 * ac0 : X, p >= 0);
      }
      tf_common::cp_commit();
    };
    auto stage_A_tail = [&](int sub_idx) {
      const int sub_off = sub_idx * BM_SUB;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = tar0 + 32 * i, p = prow[sub_off + r];
        tf_common::cp16z(a_sm + r * ROW_B + 16 * (tac0 ^ swz8(r)),
                         p >= 0 ? X + static_cast<size_t>(p) * 576 + 512 + 8 * tac0 : X, p >= 0);
      }
      tf_common::cp_commit();
    };

    prefetch_B_full(0);
    for (int k = 0; k < 5; ++k) {
      if (k > 0) __syncthreads();
      if (k < 4) {
        stage_A_full(0, k);
        commit_B_full();
      } else {
        stage_A_tail(0);
        commit_B_tail();
      }
      tf_common::cp_wait<0>();
      __syncthreads();
      const int nq = (k < 4) ? 8 : 4;
#pragma unroll
      for (int s = 0; s < NSUB; ++s) {
        if (s >= n_sub) break;
        if (s > 0) {
          __syncthreads();
          if (k < 4) stage_A_full(s, k);
          else stage_A_tail(s);
          tf_common::cp_wait<0>();
          __syncthreads();
        }
        if (s + 1 == n_sub) {
          if (k < 3) prefetch_B_full(k + 1);
          else if (k == 3) prefetch_B_tail();
        }
        if (s * BM_SUB + 16 * warp_m < rem) {
          for (int q = 0; q < nq; ++q) {
            const int rA0 = a_row0 + gq, rA1 = rA0 + 8;
            const uint2 va0 = *reinterpret_cast<const uint2*>(a_sm + rA0 * ROW_B + 16 * ((2 * q + (t >> 1)) ^ swz8(rA0)) + sub);
            const uint2 va1 = *reinterpret_cast<const uint2*>(a_sm + rA1 * ROW_B + 16 * ((2 * q + (t >> 1)) ^ swz8(rA1)) + sub);
            uint32_t a[4] = {va0.x, va1.x, va0.y, va1.y};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int rB = 32 * warp_n + 8 * j + gq;
              const uint2 vb = *reinterpret_cast<const uint2*>(b_sm + rB * ROW_B + 16 * ((2 * q + (t >> 1)) ^ swz8(rB)) + sub);
              qmm_frag::mma(acc[s][j], a, vb.x, vb.y);
            }
          }
        }
      }
    }
#pragma unroll
    for (int s = 0; s < NSUB; ++s) {
      if (s >= n_sub) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_local = s * BM_SUB + 16 * warp_m + gq + 8 * h;
        if (r_local >= rem) continue;
        const int p = prow[r_local];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = n0 + 32 * warp_n + 8 * j + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * w.N + col) =
              __floats2bfloat162_rn(acc[s][j][2 * h], acc[s][j][2 * h + 1]);
        }
      }
    }
  }
}

// --- Lossless BF16-Activation NVFP4 Tensor-Core Verify Kernels (BM=64/128, BN=64, BK_LOAD=256, 0 B spills) ---------
// Exact E2M1 * E4M3 -> BF16 decode (<= 6-bit mantissa fits BF16 with zero weight truncation) via branchless Table::look,
// BF16 TC mma.sync.m16n8k16 (FP32 accumulator), and FP32 expert outer-scale in the epilogue (matching r<=32 w13_act_r1).
namespace ink2o_nvfp4_verify {

__device__ __forceinline__ int swz8(int row) {
  return ((row & 3) << 1) | ((row >> 2) & 1);
}

__device__ __forceinline__ __nv_bfloat16 softcap_swiglu(float gate_v, float up_v, float gate_cap, float up_cap) {
  const float raw = ink2o::bf(gate_v);
  const float u_raw = ink2o::bf(up_v);
  const float g = gate_cap * tanhf(raw / gate_cap);
  const float u = up_cap * tanhf(u_raw / up_cap);
  const float sig = 1.f / (1.f + expf(-raw));
  return __float2bfloat16_rn(g * sig * u);
}

// Reference 8-element E2M1 * E4M3 -> BF16 fallback (only reachable for E4M3 NaN 0x7f/0xff).
__device__ __forceinline__ uint4 decode8_nvfp4_unscaled_ref(uint32_t w, float s) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t b = (w >> (8 * i)) & 0xffu;
    const float2 e = ink2o_fast::e2m1x2_to_f32(b);
    o[i] = ink2o::pair(__fmul_rn(e.x, s), __fmul_rn(e.y, s));
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// Branchless Table::look 16-element E2M1 * E4M3 -> BF16 register decode (exact for all finite E4M3 scales, incl. +-0.0).
// E2M1 (2-bit sig) * E4M3 (4-bit sig) has <= 6-bit significand and exponent in [-10, 12], exact in BF16 (0 rounding loss).
__device__ __forceinline__ void decode16_nvfp4_to_bf16(
    uint32_t w0, uint32_t w1, float s, uint4& d0, uint4& d1) {
  ink2o::Table t;
  if (ink2o::table(s, 1.f, t)) {
    const uint2 a0 = ink2o::look(t, w0 & 0xffffu);
    const uint2 a1 = ink2o::look(t, w0 >> 16);
    const uint2 b0 = ink2o::look(t, w1 & 0xffffu);
    const uint2 b1 = ink2o::look(t, w1 >> 16);
    d0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
    d1 = make_uint4(b0.x, b0.y, b1.x, b1.y);
  } else if (s == 0.f) {
    const uint32_t sb = (__float_as_uint(s) & 0x80000000u) ? 0x80808080u : 0u;
    t.lo0 = 0u;
    t.lo1 = 0u;
    t.hi0 = sb;
    t.hi1 = sb;
    const uint2 a0 = ink2o::look(t, w0 & 0xffffu);
    const uint2 a1 = ink2o::look(t, w0 >> 16);
    const uint2 b0 = ink2o::look(t, w1 & 0xffffu);
    const uint2 b1 = ink2o::look(t, w1 >> 16);
    d0 = make_uint4(a0.x, a0.y, a1.x, a1.y);
    d1 = make_uint4(b0.x, b0.y, b1.x, b1.y);
  } else {
    d0 = decode8_nvfp4_unscaled_ref(w0, s);
    d1 = decode8_nvfp4_unscaled_ref(w1, s);
  }
}

// Unified lossless BF16-act NVFP4 fused w13 + SwiGLU (BM=64: WM=4,WN=2, 32 KiB; BM=128: WM=8,WN=1, 48 KiB).
// Coalesced BK_LOAD=256 (128B full cache-line codes + 16B scales per row) decoded into BK=128 XOR-swizzled b_sm.
// Requires K % 256 == 0, N % 64 == 0, caps > 0, 16B aligned X & codes, 2B aligned scales, x_stride % 8 == 0.
template <int BM>
__device__ __forceinline__ void nvfp4_w13_act_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ act_out, float gate_cap, float up_cap) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  constexpr int BN = 64, BK = 128, ROW_B = BK * 2;
  constexpr int A_ITERS = BM / 16;
  constexpr int WN = (BM == 64) ? 2 : 1;
  constexpr int NT = 8 / WN;
  __shared__ __align__(16) uint8_t sm[(BM + BN) * ROW_B];  // 32,768 B (BM=64) or 49,152 B (BM=128)
  uint8_t* a_sm = sm;
  uint8_t* b_sm = sm + BM * ROW_B;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  if (cnt <= 0) return;
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int warp_m = (WN == 2) ? (warp >> 1) : warp;
  const int warp_n = (WN == 2) ? (warp & 1) : 0;
  const int gq = lane >> 2, t = lane & 3;
  const int K = static_cast<int>(w.K), kb = K >> 1, ks = K >> 4, outer_steps = K >> 8;

  const int ar0 = tid >> 4, ac0 = tid & 15;
  const int active_m = (cnt + 15) >> 4;
  int ar_idx[A_ITERS];
#pragma unroll
  for (int i = 0; i < A_ITERS; ++i) {
    const int r = ar0 + 16 * i;
    if (r < cnt) {
      const int p = __ldg(members + first + r);
      ar_idx[i] = slots ? (p / slots) : p;
    } else {
      ar_idx[i] = -1;
    }
  }

  // 8 threads/row -> 128B full cache-line code load + 16B scale load per row, 2 rows/thread
  const int br0 = tid >> 3, bc0 = tid & 7;
  const int my_sub_k = bc0 >> 2, my_c4 = bc0 & 3;
  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0 + br0) * kb + 16 * bc0;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0 + br0) * ks + 2 * bc0;
  const size_t b_c_step = static_cast<size_t>(32) * kb;
  const size_t b_s_step = static_cast<size_t>(32) * ks;

  uint4 breg[2];
  uint32_t bsreg[2];
  auto prefetch_B = [&](int step) {
    const size_t koff = static_cast<size_t>(step) * 128;
    const size_t soff = static_cast<size_t>(step) * 16;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      breg[i] = tf_common::ld_nc(reinterpret_cast<const uint4*>(b_codes_base + i * b_c_step + koff));
      bsreg[i] = __ldg(reinterpret_cast<const uint16_t*>(b_scales_base + i * b_s_step + soff));
    }
  };
  auto commit_B_sub = [&](int sk) {
    if (my_sub_k != sk) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = br0 + 32 * i;
      const int b_sw = swz8(r);
      const float2 sc = ink2o_fast::e4m3x2_safe(bsreg[i]);
      uint8_t* dst = b_sm + r * ROW_B;
      uint4 d0, d1;
      decode16_nvfp4_to_bf16(breg[i].x, breg[i].y, sc.x, d0, d1);
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 0) ^ b_sw)) = d0;
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 1) ^ b_sw)) = d1;
      decode16_nvfp4_to_bf16(breg[i].z, breg[i].w, sc.y, d0, d1);
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 2) ^ b_sw)) = d0;
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 3) ^ b_sw)) = d1;
    }
  };

  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const bool active = 16 * warp_m < cnt;
  const int a_row0 = 16 * warp_m;
  const int n_off = 32 * warp_n;
  const int sub = 8 * (t & 1);

  prefetch_B(0);
  for (int os = 0; os < outer_steps; ++os) {
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      if (os > 0 || sk > 0) __syncthreads();
      const size_t ak_off = static_cast<size_t>(os * 2 + sk) * 128;
#pragma unroll
      for (int i = 0; i < A_ITERS; ++i) {
        if (i < active_m) {
          const int r = ar0 + 16 * i;
          const int ar = ar_idx[i];
          const int sc = ac0 ^ swz8(r);
          tf_common::cp16z(a_sm + r * ROW_B + 16 * sc,
                           ar >= 0 ? X + static_cast<size_t>(ar) * x_stride + ak_off + 8 * ac0 : X, ar >= 0);
        }
      }
      tf_common::cp_commit();
      commit_B_sub(sk);
      tf_common::cp_wait<0>();
      __syncthreads();
      if (sk == 1 && os + 1 < outer_steps) prefetch_B(os + 1);
      if (!active) continue;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int rA0 = a_row0 + gq, rA1 = rA0 + 8;
        const int ca0 = (2 * q + (t >> 1)) ^ swz8(rA0);
        const int ca1 = (2 * q + (t >> 1)) ^ swz8(rA1);
        const uint2 va0 = *reinterpret_cast<const uint2*>(a_sm + rA0 * ROW_B + 16 * ca0 + sub);
        const uint2 va1 = *reinterpret_cast<const uint2*>(a_sm + rA1 * ROW_B + 16 * ca1 + sub);
        uint32_t a[4] = {va0.x, va1.x, va0.y, va1.y};
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int rB = n_off + 8 * j + gq;
          const int cb_ = (2 * q + (t >> 1)) ^ swz8(rB);
          const uint2 vb = *reinterpret_cast<const uint2*>(b_sm + rB * ROW_B + 16 * cb_ + sub);
          qmm_frag::mma(acc[j], a, vb.x, vb.y);
        }
      }
    }
  }
  if (!active) return;

  const float outer = ink2o::outer_of(w, e);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = a_row0 + gq + 8 * h;
    if (r >= cnt) continue;
    const int p = __ldg(members + first + r);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int col = n0 + n_off + 8 * j + 2 * t;
      const size_t at = static_cast<size_t>(p) * (w.N / 2) + col / 2;
      act_out[at] = softcap_swiglu(__fmul_rn(acc[j][2 * h], outer), __fmul_rn(acc[j][2 * h + 1], outer), gate_cap, up_cap);
    }
  }
}

// Unified lossless BF16-act NVFP4 w2 for K=576 (2 x BK_LOAD=256 + 64 tail, BM=64/128, BN=64, 0 B spills).
// Requires K == 576, N % 64 == 0, 16B aligned X & codes, 2B aligned scales, 4B aligned out.
template <int BM>
__device__ __forceinline__ void nvfp4_w2_k576_body(
    const __nv_bfloat16* __restrict__ X, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  constexpr int BN = 64, BK = 128, ROW_B = BK * 2;
  constexpr int A_ITERS = BM / 16, T_ITERS = BM / 32;
  constexpr int WN = (BM == 64) ? 2 : 1;
  constexpr int NT = 8 / WN;
  __shared__ __align__(16) uint8_t sm[(BM + BN) * ROW_B];  // 32,768 B (BM=64) or 49,152 B (BM=128)
  uint8_t* a_sm = sm;
  uint8_t* b_sm = sm + BM * ROW_B;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  if (cnt <= 0) return;
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int warp_m = (WN == 2) ? (warp >> 1) : warp;
  const int warp_n = (WN == 2) ? (warp & 1) : 0;
  const int gq = lane >> 2, t = lane & 3;

  const int ar0 = tid >> 4, ac0 = tid & 15;
  const int active_m = (cnt + 15) >> 4;
  int pr_full[A_ITERS];
#pragma unroll
  for (int i = 0; i < A_ITERS; ++i) {
    const int r = ar0 + 16 * i;
    pr_full[i] = (r < cnt) ? __ldg(members + first + r) : -1;
  }

  const int br0 = tid >> 3, bc0 = tid & 7;
  const int my_sub_k = bc0 >> 2, my_c4 = bc0 & 3;
  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0 + br0) * 288 + 16 * bc0;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0 + br0) * 36 + 2 * bc0;
  const size_t b_c_step = static_cast<size_t>(32) * 288;
  const size_t b_s_step = static_cast<size_t>(32) * 36;

  uint4 breg[2];
  uint32_t bsreg[2];
  auto prefetch_B = [&](int step) {
    const size_t koff = static_cast<size_t>(step) * 128;
    const size_t soff = static_cast<size_t>(step) * 16;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      breg[i] = tf_common::ld_nc(reinterpret_cast<const uint4*>(b_codes_base + i * b_c_step + koff));
      bsreg[i] = __ldg(reinterpret_cast<const uint16_t*>(b_scales_base + i * b_s_step + soff));
    }
  };
  auto commit_B_sub = [&](int sk) {
    if (my_sub_k != sk) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = br0 + 32 * i;
      const int b_sw = swz8(r);
      const float2 sc = ink2o_fast::e4m3x2_safe(bsreg[i]);
      uint8_t* dst = b_sm + r * ROW_B;
      uint4 d0, d1;
      decode16_nvfp4_to_bf16(breg[i].x, breg[i].y, sc.x, d0, d1);
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 0) ^ b_sw)) = d0;
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 1) ^ b_sw)) = d1;
      decode16_nvfp4_to_bf16(breg[i].z, breg[i].w, sc.y, d0, d1);
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 2) ^ b_sw)) = d0;
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * my_c4 + 3) ^ b_sw)) = d1;
    }
  };

  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const bool active = 16 * warp_m < cnt;
  const int a_row0 = 16 * warp_m;
  const int n_off = 32 * warp_n;
  const int sub = 8 * (t & 1);

  prefetch_B(0);
  for (int os = 0; os < 2; ++os) {
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      if (os > 0 || sk > 0) __syncthreads();
      const size_t koff = static_cast<size_t>(os * 2 + sk) * 128;
#pragma unroll
      for (int i = 0; i < A_ITERS; ++i) {
        if (i < active_m) {
          const int r = ar0 + 16 * i;
          const int p = pr_full[i];
          tf_common::cp16z(a_sm + r * ROW_B + 16 * (ac0 ^ swz8(r)),
                           p >= 0 ? X + static_cast<size_t>(p) * 576 + koff + 8 * ac0 : X, p >= 0);
        }
      }
      tf_common::cp_commit();
      commit_B_sub(sk);
      tf_common::cp_wait<0>();
      __syncthreads();
      if (sk == 1) {
        if (os == 0) {
          prefetch_B(1);
        } else if (tid < 128) {
          const int tbr = tid >> 1, tbc = tid & 1;
          breg[0] = tf_common::ld_nc(reinterpret_cast<const uint4*>(
              w.codes + static_cast<size_t>(e * w.N + n0 + tbr) * 288 + 256 + 16 * tbc));
          bsreg[0] = __ldg(reinterpret_cast<const uint16_t*>(
              w.scales + static_cast<size_t>(e * w.N + n0 + tbr) * 36 + 32 + 2 * tbc));
        }
      }
      if (!active) continue;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int rA0 = a_row0 + gq, rA1 = rA0 + 8;
        const int ca0 = (2 * q + (t >> 1)) ^ swz8(rA0);
        const int ca1 = (2 * q + (t >> 1)) ^ swz8(rA1);
        const uint2 va0 = *reinterpret_cast<const uint2*>(a_sm + rA0 * ROW_B + 16 * ca0 + sub);
        const uint2 va1 = *reinterpret_cast<const uint2*>(a_sm + rA1 * ROW_B + 16 * ca1 + sub);
        uint32_t a[4] = {va0.x, va1.x, va0.y, va1.y};
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int rB = n_off + 8 * j + gq;
          const int cb_ = (2 * q + (t >> 1)) ^ swz8(rB);
          const uint2 vb = *reinterpret_cast<const uint2*>(b_sm + rB * ROW_B + 16 * cb_ + sub);
          qmm_frag::mma(acc[j], a, vb.x, vb.y);
        }
      }
    }
  }

  // K = 512..575 tail (BK_TAIL = 64 -> 4 x m16n8k16 steps).
  __syncthreads();
  {
    const int tar0 = tid >> 3, tac0 = tid & 7;
    const int active_m32 = (cnt + 31) >> 5;
#pragma unroll
    for (int i = 0; i < T_ITERS; ++i) {
      if (i < active_m32) {
        const int r = tar0 + 32 * i;
        const int p = (r < cnt) ? __ldg(members + first + r) : -1;
        tf_common::cp16z(a_sm + r * ROW_B + 16 * (tac0 ^ swz8(r)),
                         p >= 0 ? X + static_cast<size_t>(p) * 576 + 512 + 8 * tac0 : X, p >= 0);
      }
    }
    tf_common::cp_commit();
    if (tid < 128) {
      const int tbr = tid >> 1, tbc = tid & 1;
      const int b_sw = swz8(tbr);
      const float2 sc = ink2o_fast::e4m3x2_safe(bsreg[0]);
      uint8_t* dst = b_sm + tbr * ROW_B;
      uint4 d0, d1;
      decode16_nvfp4_to_bf16(breg[0].x, breg[0].y, sc.x, d0, d1);
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * tbc + 0) ^ b_sw)) = d0;
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * tbc + 1) ^ b_sw)) = d1;
      decode16_nvfp4_to_bf16(breg[0].z, breg[0].w, sc.y, d0, d1);
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * tbc + 2) ^ b_sw)) = d0;
      *reinterpret_cast<uint4*>(dst + 16 * ((4 * tbc + 3) ^ b_sw)) = d1;
    }
    tf_common::cp_wait<0>();
    __syncthreads();
    if (active) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int rA0 = a_row0 + gq, rA1 = rA0 + 8;
        const int ca0 = (2 * q + (t >> 1)) ^ swz8(rA0);
        const int ca1 = (2 * q + (t >> 1)) ^ swz8(rA1);
        const uint2 va0 = *reinterpret_cast<const uint2*>(a_sm + rA0 * ROW_B + 16 * ca0 + sub);
        const uint2 va1 = *reinterpret_cast<const uint2*>(a_sm + rA1 * ROW_B + 16 * ca1 + sub);
        uint32_t a[4] = {va0.x, va1.x, va0.y, va1.y};
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int rB = n_off + 8 * j + gq;
          const int cb_ = (2 * q + (t >> 1)) ^ swz8(rB);
          const uint2 vb = *reinterpret_cast<const uint2*>(b_sm + rB * ROW_B + 16 * cb_ + sub);
          qmm_frag::mma(acc[j], a, vb.x, vb.y);
        }
      }
    }
  }
  if (!active) return;

  const float outer = ink2o::outer_of(w, e);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = a_row0 + gq + 8 * h;
    if (r >= cnt) continue;
    const int p = __ldg(members + first + r);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int col = n0 + n_off + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * w.N + col) =
          __floats2bfloat162_rn(__fmul_rn(acc[j][2 * h], outer), __fmul_rn(acc[j][2 * h + 1], outer));
    }
  }
}

}  // namespace ink2o_nvfp4_verify

extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_nvfp4_w13_bm64_act(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ act_out, float gate_cap, float up_cap) {
  ink2o_nvfp4_verify::nvfp4_w13_act_body<64>(X, x_stride, slots, w, items, item_count, members, act_out, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_nvfp4_w13_bm128_act(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ act_out, float gate_cap, float up_cap) {
  ink2o_nvfp4_verify::nvfp4_w13_act_body<128>(X, x_stride, slots, w, items, item_count, members, act_out, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_nvfp4_w2_bm64_k576(
    const __nv_bfloat16* __restrict__ X, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out) {
  ink2o_nvfp4_verify::nvfp4_w2_k576_body<64>(X, w, items, item_count, members, out);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2moe_nvfp4_w2_bm128_k576(
    const __nv_bfloat16* __restrict__ X, ink2o::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out) {
  ink2o_nvfp4_verify::nvfp4_w2_k576_body<128>(X, w, items, item_count, members, out);
}
