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

__device__ __forceinline__ void combine(const int32_t* __restrict__ pick, const float* __restrict__ wts,
                                        const __nv_bfloat16* __restrict__ ey, __nv_bfloat16* __restrict__ out,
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
    const float term = __fmul_rn(__ldg(wts + pair), __bfloat162float(ey[pair * hidden + h]));
    total = __fadd_rn(total, term);
  }
  out[i] = __float2bfloat16_rn(total);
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
  ink2o::combine(p, w, e, o, rows, hidden, slots, experts);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine_f32(const int32_t* p, const float* w, const __nv_bfloat16* e,
    float* o, int rows, int hidden, int slots, int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * hidden) return;
  const int row = i / hidden, col = i % hidden;
  float total = 0.f;
  for (int s = 0; s < slots; ++s) {
    const int k = row * slots + s;
    const int id = p[k];
    if (id < 0 || id >= experts) continue;
    const float term = __fmul_rn(w[k], __bfloat162float(e[static_cast<size_t>(k) * hidden + col]));
    total = __fadd_rn(total, term);
  }
  o[i] = total;
}
