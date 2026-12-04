// TF_INKLING2_PREFILL_TC (lossy, opt-in): prompt experts on sm_120a / sm_121a's block-scaled FP4 mma
// (kind::mxf4nvf4, scale_vec::4X, m16n8k64). Activations are quantized to NVFP4 once per projection input (an e4m3
// scale a 16 under a per-row global scale); the checkpoint's NVFP4 codes and e4m3 scales feed the mma unchanged, and
// the expert's outer factor and the row's global scale multiply the fp32 sums. The plan, act and combine are
// modelopt.cu's.
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "mma4.cuh"
#include "nvfp4q.cuh"

namespace ink2tc {

struct Weight {  // modelopt.cu's ink2o::Weight (modelopt.zig Weight)
  const uint8_t* codes;
  const uint8_t* scales;
  const float* amax;
  const float* den;
  long long E, N, K;
  int G, format, row0, row_step;
};

constexpr int kThreads = 128;  // 4 warps, each 16 rows of the item and all BN columns
constexpr int BM = 64;         // rows a block: modelopt.zig's listed tile
constexpr int BN = 64;         // weight rows (output columns) a block
constexpr int KS = 3;      // k64 steps a stage (modelopt.zig tc_k = 64 * KS divides both of Small's K)
constexpr int STAGES = 3;  // GB10, 2048 rows: 3 x k192 at 2 blocks an SM beat 4 stages, k64 stages and 3 blocks an SM
constexpr int CROW = KS * 32 + 16;  // a staged row's code bytes, padded so 8 rows' words fall in distinct banks
constexpr int SROW = KS * 4 + (KS % 2 ? 4 : 0);  // a staged row's scale bytes, padded off a multiple of 8 words
constexpr int CPT = 2 * KS * BM / kThreads;      // 16-byte code chunks a thread copies of A and of B
constexpr int SPT = (KS * BM + kThreads - 1) / kThreads;  // scale words a thread copies of A and of B
constexpr int STAGE = 2 * BM * CROW + 2 * BM * SROW;  // A codes, B codes, A scales, B scales (BM == BN)

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// One row's prompt inputs to NVFP4: codes [K / 2], e4m3 scales [K / 16], and amax / 2688 (what the sums multiply by).
__device__ __forceinline__ void quantRow(const __nv_bfloat16* __restrict__ x, int K, uint8_t* __restrict__ codes,
                                         uint8_t* __restrict__ scales, float* __restrict__ inv) {
  const int lane = threadIdx.x & 31;
  float m = 0.f;
  for (int c = lane * 8; c < K; c += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(x + c);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float g = m > 0.f ? 2688.f / m : 0.f;  // 448 * 6: the row's largest block takes e4m3's largest scale
  for (int b = lane; b < K / 16; b += 32) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(x + 16 * b);
    const uint4 v1 = *reinterpret_cast<const uint4*>(x + 16 * b + 8);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float f[16], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 u = __bfloat1622float2(p0[i]), w = __bfloat1622float2(p1[i]);
      f[2 * i] = u.x;
      f[2 * i + 1] = u.y;
      f[8 + 2 * i] = w.x;
      f[8 + 2 * i + 1] = w.y;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) a = fmaxf(a, fabsf(f[i]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(a, g);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w0 |= nvfp4q::e2m1(f[i] * sc.mul) << (4 * i);
      w1 |= nvfp4q::e2m1(f[8 + i] * sc.mul) << (4 * i);
    }
    *reinterpret_cast<uint2*>(codes + 8 * b) = make_uint2(w0, w1);
    scales[b] = static_cast<uint8_t>(sc.sf8);
  }
  if (lane == 0) *inv = m / 2688.f;
}

// Weight rows n0 .. n0 + BN - 1 of expert e against the item's rows: w13 (`up` set) writes even weight rows to
// gate[col / 2] and odd ones to up[col / 2] (bf16 [pair][N / 2]); w2 writes out[pair][N] (bf16).
__device__ __forceinline__ void tile(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs,
                                     const float* __restrict__ xinv, int slots, const Weight& w, int e, int first,
                                     int cnt, int n0, const int* __restrict__ members, __nv_bfloat16* __restrict__ out,
                                     __nv_bfloat16* __restrict__ up, uint8_t* sm) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, t = lane & 3;
  const int K = static_cast<int>(w.K), kc = K / 2, ks = K / 16, steps = K / (64 * KS);
  // copy duties: thread tid moves code chunks tid, tid + 128, tid + 256 of A and of B (6 16-byte chunks a row),
  // and scale words tid, tid + 128 (64 rows x 3 words) of A and of B
  const uint8_t* asrc[CPT];
  const uint8_t* bsrc[CPT];
  int adst[CPT];
#pragma unroll
  for (int i = 0; i < CPT; ++i) {
    const int q = tid + kThreads * i, r = q / (2 * KS), c = q - r * (2 * KS);
    adst[i] = r * CROW + 16 * c;
    asrc[i] = nullptr;
    if (r < cnt) {
      const int p = __ldg(members + first + r);
      asrc[i] = xc + static_cast<size_t>(slots ? p / slots : p) * kc + 16 * c;
    }
    bsrc[i] = w.codes + static_cast<size_t>(e * w.N + n0 + r) * kc + 16 * c;
  }
  const uint8_t* assrc[SPT];
  const uint8_t* bssrc[SPT];
  int sdst[SPT];
#pragma unroll
  for (int i = 0; i < SPT; ++i) {
    const int q = tid + kThreads * i, r = q / KS, c = q - r * KS;
    sdst[i] = q < BM * KS ? r * SROW + 4 * c : -1;
    assrc[i] = nullptr;
    if (q < BM * KS && r < cnt) {
      const int p = __ldg(members + first + r);
      assrc[i] = xs + static_cast<size_t>(slots ? p / slots : p) * ks + 4 * c;
    }
    bssrc[i] = q < BM * KS ? w.scales + static_cast<size_t>(e * w.N + n0 + r) * ks + 4 * c : nullptr;
  }
  auto stage = [&](int s, int k) {  // k: the stage's first k64 step
    uint8_t* st = sm + s * STAGE;
    uint8_t* ac = st;
    uint8_t* bc = st + BM * CROW;
    uint8_t* as = st + 2 * BM * CROW;
    uint8_t* bs = as + BM * SROW;
#pragma unroll
    for (int i = 0; i < CPT; ++i) {
      tf_common::cp16z(ac + adst[i], asrc[i] ? asrc[i] + 32 * k : xc, asrc[i] != nullptr);
      tf_common::cp16(bc + adst[i], bsrc[i] + 32 * k);
    }
#pragma unroll
    for (int i = 0; i < SPT; ++i) {
      if (sdst[i] < 0) continue;
      if (assrc[i])
        tf_common::cp4(as + sdst[i], assrc[i] + 4 * k);
      else
        *reinterpret_cast<uint32_t*>(as + sdst[i]) = 0u;
      tf_common::cp4(bs + sdst[i], bssrc[i] + 4 * k);
    }
  };
  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const bool active = 16 * warp < cnt;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < steps) stage(s, s * KS);
    tf_common::cp_commit();
  }
  for (int k = 0; k < steps; ++k) {
    tf_common::cp_wait<STAGES - 2>();
    __syncthreads();
    if (k + STAGES - 1 < steps) stage((k + STAGES - 1) % STAGES, (k + STAGES - 1) * KS);
    tf_common::cp_commit();
    if (!active) continue;
    const uint8_t* st = sm + (k % STAGES) * STAGE;
    const uint8_t* ac = st + (16 * warp) * CROW;
    const uint8_t* bc = st + BM * CROW;
    const uint8_t* as = st + 2 * BM * CROW + (16 * warp) * SROW;
    const uint8_t* bs = st + 2 * BM * CROW + BM * SROW;
#pragma unroll
    for (int q = 0; q < KS; ++q) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(ac + gq * CROW + 32 * q + 4 * t);
      a[1] = *reinterpret_cast<const uint32_t*>(ac + (gq + 8) * CROW + 32 * q + 4 * t);
      a[2] = *reinterpret_cast<const uint32_t*>(ac + gq * CROW + 32 * q + 16 + 4 * t);
      a[3] = *reinterpret_cast<const uint32_t*>(ac + (gq + 8) * CROW + 32 * q + 16 + 4 * t);
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(as + ((t & 1) ? gq + 8 : gq) * SROW + 4 * q);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint8_t* b = bc + (8 * j + gq) * CROW + 32 * q;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(b + 4 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(b + 16 + 4 * t);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(bs + (8 * j + gq) * SROW + 4 * q);
        mma4::mma_fp4(acc[j], a, b0, b1, sa, sb);
      }
    }
  }
  tf_common::cp_wait<0>();
  if (!active) return;
  const float outer = bf(__ldg(w.amax + e)) / bf(__ldg(w.den));
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 16 * warp + gq + 8 * h;
    if (r >= cnt) continue;
    const int p = __ldg(members + first + r);
    const float f = outer * __ldg(xinv + (slots ? p / slots : p));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = n0 + 8 * j + 2 * t;
      const float v0 = acc[j][2 * h] * f, v1 = acc[j][2 * h + 1] * f;
      if (up) {
        const size_t at = static_cast<size_t>(p) * (w.N / 2) + col / 2;
        out[at] = __float2bfloat16_rn(v0);
        up[at] = __float2bfloat16_rn(v1);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * w.N + col) = __floats2bfloat162_rn(v0, v1);
      }
    }
  }
}

}  // namespace ink2tc

// rows bf16 [rows][x_stride] -> NVFP4 codes [rows][K / 2], scales [rows][K / 16], inv [rows]; a warp a row.
extern "C" __global__ void __launch_bounds__(256) tf_ink2tc_quant(const __nv_bfloat16* __restrict__ x, int x_stride,
                                                                  int rows, int K, uint8_t* __restrict__ codes,
                                                                  uint8_t* __restrict__ scales,
                                                                  float* __restrict__ inv) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= rows) return;
  ink2tc::quantRow(x + static_cast<size_t>(row) * x_stride, K, codes + static_cast<size_t>(row) * (K / 2),
                   scales + static_cast<size_t>(row) * (K / 16), inv + row);
}

// Block b: item b / (N / BN), weight rows (b % (N / BN)) * BN ..; `up` set for w13 (gate and up interleaved).
extern "C" __global__ void __launch_bounds__(128) tf_ink2tc_experts(const uint8_t* __restrict__ xc,
    const uint8_t* __restrict__ xs, const float* __restrict__ xinv, int slots, ink2tc::Weight w,
    const int* __restrict__ items, const int* __restrict__ item_count, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ up) {
  __shared__ __align__(16) uint8_t sm[ink2tc::STAGES * ink2tc::STAGE];  // 48 KiB at KS 3, 3 stages
  const int nbt = static_cast<int>(w.N) / ink2tc::BN, it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  ink2tc::tile(xc, xs, xinv, slots, w, e, first, cnt, cb * ink2tc::BN, members, out, up, sm);
}
