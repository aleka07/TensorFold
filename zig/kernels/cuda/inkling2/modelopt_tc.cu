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

// Fast NVFP4 prefill w13 + fused softcap SwiGLU: KS=8 (256B = 2 cache lines), BM=64, BN=64, STAGES=1, ld.global.nc.v4.
// Bit-exact (0 bit diffs) vs tf_ink2tc_experts + tf_ink2moe_act; requires K % 512 == 0, N % 64 == 0, caps > 0, 16B aligned.
extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2tc_w13_ks8_act(
    const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, const float* __restrict__ xinv,
    int slots, ink2tc::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ act_out, float gate_cap, float up_cap) {
  constexpr int BM = 64, BN = 64, CROW = 272, SROW = 32;
  __shared__ __align__(16) uint8_t sm[2 * BM * (CROW + SROW)];  // 38,912 B
  __shared__ int arow[64];
  uint8_t* ac_base = sm;
  uint8_t* bc_base = sm + BM * CROW;
  uint8_t* as_base = sm + 2 * BM * CROW;
  uint8_t* bs_base = as_base + BM * SROW;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int warp_m = warp >> 1, warp_n = warp & 1;
  const int gq = lane >> 2, t = lane & 3;
  const int K = static_cast<int>(w.K), kc = K >> 1, ks = K >> 4, steps = K / 512;

  if (tid < 64) {
    if (tid < cnt) {
      const int p = __ldg(members + first + tid);
      arow[tid] = slots ? (p / slots) : p;
    } else {
      arow[tid] = -1;
    }
  }
  __syncthreads();

  const int r0 = tid >> 4, c0 = tid & 15;
  const int dst0 = r0 * CROW + 16 * c0;
  const uint8_t* bsrc0 = w.codes + static_cast<size_t>(e * w.N + n0 + r0) * kc + 16 * c0;
  const size_t b_row_step = static_cast<size_t>(16) * kc;
  const int sr = tid >> 1, sc = tid & 1;
  const int sdst = (tid < 128) ? (sr * SROW + 16 * sc) : -1;
  const uint8_t* bssrc = (tid < 128) ? (w.scales + static_cast<size_t>(e * w.N + n0 + sr) * ks + 16 * sc) : nullptr;
  const int ar_sc = (tid < 128) ? arow[sr] : -1;
  const uint8_t* assrc = (ar_sc >= 0) ? (xs + static_cast<size_t>(ar_sc) * ks + 16 * sc) : nullptr;

  uint4 areg[4], breg[4], asreg, bsreg;
  auto prefetch = [&](int step) {
    const size_t koff = static_cast<size_t>(step) * 256;
    const size_t soff = static_cast<size_t>(step) * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ar = arow[r0 + 16 * i];
      areg[i] = (ar >= 0)
                    ? tf_common::ld_nc(reinterpret_cast<const uint4*>(xc + static_cast<size_t>(ar) * kc + 16 * c0 + koff))
                    : make_uint4(0, 0, 0, 0);
      breg[i] = tf_common::ld_nc(reinterpret_cast<const uint4*>(bsrc0 + i * b_row_step + koff));
    }
    if (sdst >= 0) {
      asreg = assrc ? tf_common::ld_nc(reinterpret_cast<const uint4*>(assrc + soff)) : make_uint4(0, 0, 0, 0);
      bsreg = tf_common::ld_nc(reinterpret_cast<const uint4*>(bssrc + soff));
    }
  };
  auto commit_smem = [&]() {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<uint4*>(ac_base + dst0 + i * 16 * CROW) = areg[i];
      *reinterpret_cast<uint4*>(bc_base + dst0 + i * 16 * CROW) = breg[i];
    }
    if (sdst >= 0) {
      *reinterpret_cast<uint4*>(as_base + sdst) = asreg;
      *reinterpret_cast<uint4*>(bs_base + sdst) = bsreg;
    }
  };

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const bool active = 16 * warp_m < cnt;

  prefetch(0);
  for (int k = 0; k < steps; ++k) {
    if (k > 0) __syncthreads();
    commit_smem();
    __syncthreads();
    if (k + 1 < steps) prefetch(k + 1);
    if (!active) continue;
    const uint8_t* ac = ac_base + (16 * warp_m) * CROW;
    const uint8_t* bc = bc_base + (32 * warp_n) * CROW;
    const uint8_t* as = as_base + (16 * warp_m) * SROW;
    const uint8_t* bs = bs_base + (32 * warp_n) * SROW;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(ac + gq * CROW + 32 * q + 4 * t);
      a[1] = *reinterpret_cast<const uint32_t*>(ac + (gq + 8) * CROW + 32 * q + 4 * t);
      a[2] = *reinterpret_cast<const uint32_t*>(ac + gq * CROW + 32 * q + 16 + 4 * t);
      a[3] = *reinterpret_cast<const uint32_t*>(ac + (gq + 8) * CROW + 32 * q + 16 + 4 * t);
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(as + ((t & 1) ? gq + 8 : gq) * SROW + 4 * q);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint8_t* b = bc + (8 * j + gq) * CROW + 32 * q;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(b + 4 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(b + 16 + 4 * t);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(bs + (8 * j + gq) * SROW + 4 * q);
        mma4::mma_fp4(acc[j], a, b0, b1, sa, sb);
      }
    }
  }
  if (!active) return;

  const float outer = ink2tc::bf(__ldg(w.amax + e)) / ink2tc::bf(__ldg(w.den));
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 16 * warp_m + gq + 8 * h;
    if (r >= cnt) continue;
    const int p = __ldg(members + first + r);
    const float f = outer * __ldg(xinv + arow[r]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = n0 + 32 * warp_n + 8 * j + 2 * t;
      const size_t at = static_cast<size_t>(p) * (w.N / 2) + col / 2;
      const float raw = ink2tc::bf(acc[j][2 * h] * f);
      const float u_raw = ink2tc::bf(acc[j][2 * h + 1] * f);
      const float g = gate_cap * tanhf(raw / gate_cap);
      const float u = up_cap * tanhf(u_raw / up_cap);
      const float sig = 1.f / (1.f + expf(-raw));
      act_out[at] = __float2bfloat16_rn(g * sig * u);
    }
  }
}

// Fast NVFP4 prefill w2 single-shot K=576 (KS=9, 0 K-loop), BM=64, BN=64, 128 threads, 43,776 B smem (2 CTAs/SM).
// Bit-exact (0 bit diffs) vs tf_ink2tc_experts; requires K == 576, N % 64 == 0, 16B code & 4B scale/out alignment.
extern "C" __global__ void __launch_bounds__(128) tf_ink2tc_w2_k576_oneshot(
    const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, const float* __restrict__ xinv,
    int slots, ink2tc::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ out) {
  constexpr int BM = 64, BN = 64, CROW = 304, SROW = 36;
  __shared__ __align__(16) uint8_t sm[2 * BM * CROW + 2 * BM * SROW];  // 43,520 B
  __shared__ int prow[64];                                              // 256 B -> 43,776 B total

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, t = lane & 3;
  if (tid < 64) prow[tid] = tid < cnt ? __ldg(members + first + tid) : -1;
  __syncthreads();

  uint8_t* ac_base = sm;
  uint8_t* bc_base = sm + BM * CROW;
  uint8_t* as_base = sm + 2 * BM * CROW;
  uint8_t* bs_base = as_base + BM * SROW;

  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0) * 288;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0) * 36;

  // Linear contiguous load of all 18,432 B of B codes (1152 x 16B = 9 per thread)
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int q = tid + 128 * i;
    const int r = q / 18;
    const int c = q - 18 * r;
    tf_common::cp16(bc_base + r * CROW + 16 * c, b_codes_base + 16 * q);
  }
  // Linear contiguous load of all 2,304 B of B scales (576 x 4B)
  for (int q = tid; q < 576; q += 128) {
    tf_common::cp4(bs_base + 4 * q, b_scales_base + 4 * q);
  }
  // A codes (1152 x 16B = 9 per thread)
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int q = tid + 128 * i;
    const int r = q / 18;
    const int c = q - 18 * r;
    const int p = prow[r];
    tf_common::cp16z(ac_base + r * CROW + 16 * c,
                     p >= 0 ? xc + static_cast<size_t>(slots ? p / slots : p) * 288 + 16 * c : xc,
                     p >= 0);
  }
  // A scales (576 x 4B)
  for (int q = tid; q < 576; q += 128) {
    const int r = q / 9;
    const int c = q - 9 * r;
    const int p = prow[r];
    if (p >= 0) tf_common::cp4(as_base + 4 * q, xs + static_cast<size_t>(slots ? p / slots : p) * 36 + 4 * c);
    else *reinterpret_cast<uint32_t*>(as_base + 4 * q) = 0u;
  }

  tf_common::cp_commit();
  tf_common::cp_wait<0>();
  __syncthreads();

  if (16 * warp >= cnt) return;

  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

  const uint8_t* ac = ac_base + (16 * warp) * CROW;
  const uint8_t* bc = bc_base;
  const uint8_t* as = as_base + (16 * warp) * SROW;
  const uint8_t* bs = bs_base;

#pragma unroll
  for (int q = 0; q < 9; ++q) {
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

  const float outer = ink2tc::bf(__ldg(w.amax + e)) / ink2tc::bf(__ldg(w.den));
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 16 * warp + gq + 8 * h;
    if (r >= cnt) continue;
    const int p = prow[r];
    const float f = outer * __ldg(xinv + (slots ? p / slots : p));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = n0 + 8 * j + 2 * t;
      const float v0 = acc[j][2 * h] * f, v1 = acc[j][2 * h + 1] * f;
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * w.N + col) =
          __floats2bfloat162_rn(v0, v1);
    }
  }
}

// Persistent M-loop NVFP4 prefill w13 + fused softcap SwiGLU (Lever #3):
// 0-spill sub3 cp.async (BM_STEP=192 = 3x64 sub-tiles sharing one B load per K-step, 256 threads, 2 CTAs/SM,
// 39,680 B smem, 128 regs, 0 stack/spills). Bit-exact (0 bit diffs) vs tf_ink2tc_w13_ks8_act.
extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2tc_w13_ks8_cp_persist(
    const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, const float* __restrict__ xinv,
    int slots, ink2tc::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ act_out, float gate_cap, float up_cap) {
  constexpr int NSUB = 3, BM_SUB = 64, BN = 64, CROW = 272, SROW = 32;
  constexpr int BM_STEP = NSUB * BM_SUB;
  __shared__ __align__(16) uint8_t sm[2 * BM_SUB * (CROW + SROW)];  // 38,912 B
  __shared__ int arow[BM_STEP];                                     // 768 B -> 39,680 B total
  uint8_t* ac_base = sm;
  uint8_t* bc_base = sm + BM_SUB * CROW;
  uint8_t* as_base = sm + 2 * BM_SUB * CROW;
  uint8_t* bs_base = as_base + BM_SUB * SROW;

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int warp_m = warp >> 1, warp_n = warp & 1;
  const int gq = lane >> 2, t = lane & 3;
  const int K = static_cast<int>(w.K), kc = K >> 1, ks = K >> 4, steps = K / 512;

  const int r0 = tid >> 4, c0 = tid & 15;
  const int dst0 = r0 * CROW + 16 * c0;
  const uint8_t* bsrc0 = w.codes + static_cast<size_t>(e * w.N + n0 + r0) * kc + 16 * c0;
  const size_t b_row_step = static_cast<size_t>(16) * kc;
  const int sr = tid >> 1, sc = tid & 1;
  const int sdst = (tid < 128) ? (sr * SROW + 16 * sc) : -1;
  const uint8_t* bssrc = (tid < 128) ? (w.scales + static_cast<size_t>(e * w.N + n0 + sr) * ks + 16 * sc) : nullptr;
  const float outer = ink2tc::bf(__ldg(w.amax + e)) / ink2tc::bf(__ldg(w.den));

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

    auto stage_B_cp = [&](int step) {
      const size_t koff = static_cast<size_t>(step) * 256;
      const size_t soff = static_cast<size_t>(step) * 32;
#pragma unroll
      for (int i = 0; i < 4; ++i) tf_common::cp16(bc_base + dst0 + i * 16 * CROW, bsrc0 + i * b_row_step + koff);
      if (sdst >= 0) tf_common::cp16(bs_base + sdst, bssrc + soff);
    };
    auto stage_A_cp = [&](int sub_idx, int step) {
      const size_t koff = static_cast<size_t>(step) * 256;
      const size_t soff = static_cast<size_t>(step) * 32;
      const int sub_off = sub_idx * BM_SUB;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int ar = arow[sub_off + r0 + 16 * i];
        tf_common::cp16z(ac_base + dst0 + i * 16 * CROW,
                         ar >= 0 ? xc + static_cast<size_t>(ar) * kc + 16 * c0 + koff : xc, ar >= 0);
      }
      if (sdst >= 0) {
        const int ar_sc = arow[sub_off + sr];
        tf_common::cp16z(as_base + sdst,
                         ar_sc >= 0 ? xs + static_cast<size_t>(ar_sc) * ks + 16 * sc + soff : xs, ar_sc >= 0);
      }
    };

    for (int k = 0; k < steps; ++k) {
      if (k > 0) __syncthreads();
      stage_B_cp(k);
      stage_A_cp(0, k);
      tf_common::cp_commit();
      tf_common::cp_wait<0>();
      __syncthreads();

#pragma unroll
      for (int s = 0; s < NSUB; ++s) {
        if (s >= n_sub) break;
        if (s > 0) {
          __syncthreads();
          stage_A_cp(s, k);
          tf_common::cp_commit();
          tf_common::cp_wait<0>();
          __syncthreads();
        }
        if (s * BM_SUB + 16 * warp_m < rem) {
          const uint8_t* ac = ac_base + (16 * warp_m) * CROW;
          const uint8_t* bc = bc_base + (32 * warp_n) * CROW;
          const uint8_t* as = as_base + (16 * warp_m) * SROW;
          const uint8_t* bs = bs_base + (32 * warp_n) * SROW;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(ac + gq * CROW + 32 * q + 4 * t);
            a[1] = *reinterpret_cast<const uint32_t*>(ac + (gq + 8) * CROW + 32 * q + 4 * t);
            a[2] = *reinterpret_cast<const uint32_t*>(ac + gq * CROW + 32 * q + 16 + 4 * t);
            a[3] = *reinterpret_cast<const uint32_t*>(ac + (gq + 8) * CROW + 32 * q + 16 + 4 * t);
            const uint32_t sa = *reinterpret_cast<const uint32_t*>(as + ((t & 1) ? gq + 8 : gq) * SROW + 4 * q);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint8_t* b = bc + (8 * j + gq) * CROW + 32 * q;
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(b + 4 * t);
              const uint32_t b1 = *reinterpret_cast<const uint32_t*>(b + 16 + 4 * t);
              const uint32_t sb = *reinterpret_cast<const uint32_t*>(bs + (8 * j + gq) * SROW + 4 * q);
              mma4::mma_fp4(acc[s][j], a, b0, b1, sa, sb);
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
        const float f = outer * __ldg(xinv + arow[r_local]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = n0 + 32 * warp_n + 8 * j + 2 * t;
          const size_t at = static_cast<size_t>(p) * (w.N / 2) + col / 2;
          const float raw = ink2tc::bf(acc[s][j][2 * h] * f);
          const float u_raw = ink2tc::bf(acc[s][j][2 * h + 1] * f);
          const float g = gate_cap * tanhf(raw / gate_cap);
          const float u = up_cap * tanhf(u_raw / up_cap);
          const float sig = 1.f / (1.f + expf(-raw));
          act_out[at] = __float2bfloat16_rn(g * sig * u);
        }
      }
    }
  }
}

// Persistent M-loop NVFP4 prefill w2 for K=576 (Lever #3): B (20,736 B) stays pinned in SMEM across all M-tiles!
// 128 threads, 43,776 B smem (2 CTAs/SM), 0 spills. Bit-exact (0 bit diffs) vs tf_ink2tc_w2_k576_oneshot.
extern "C" __global__ void __launch_bounds__(128) tf_ink2tc_w2_k576_persist(
    const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, const float* __restrict__ xinv,
    int slots, ink2tc::Weight w, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ out) {
  constexpr int BM = 64, BN = 64, CROW = 304, SROW = 36;
  __shared__ __align__(16) uint8_t sm[2 * BM * CROW + 2 * BM * SROW];  // 43,520 B
  __shared__ int prow[64];                                              // 256 B -> 43,776 B total

  const int nbt = static_cast<int>(w.N) / BN;
  const int it = blockIdx.x / nbt, cb = blockIdx.x - it * nbt;
  if (it >= __ldg(item_count)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  const int n0 = cb * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, t = lane & 3;
  uint8_t* ac_base = sm;
  uint8_t* bc_base = sm + BM * CROW;
  uint8_t* as_base = sm + 2 * BM * CROW;
  uint8_t* bs_base = as_base + BM * SROW;

  const uint8_t* b_codes_base = w.codes + static_cast<size_t>(e * w.N + n0) * 288;
  const uint8_t* b_scales_base = w.scales + static_cast<size_t>(e * w.N + n0) * 36;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int q = tid + 128 * i, r = q / 18, c = q - 18 * r;
    tf_common::cp16(bc_base + r * CROW + 16 * c, b_codes_base + 16 * q);
  }
  for (int q = tid; q < 576; q += 128) tf_common::cp4(bs_base + 4 * q, b_scales_base + 4 * q);
  const float outer = ink2tc::bf(__ldg(w.amax + e)) / ink2tc::bf(__ldg(w.den));

  for (int m_base = 0; m_base < cnt; m_base += BM) {
    const int rem = cnt - m_base;
    const int tile_cnt = min(BM, rem);
    if (m_base > 0) __syncthreads();
    if (tid < 64) prow[tid] = tid < tile_cnt ? __ldg(members + first + m_base + tid) : -1;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int q = tid + 128 * i, r = q / 18, c = q - 18 * r, p = prow[r];
      tf_common::cp16z(ac_base + r * CROW + 16 * c,
                       p >= 0 ? xc + static_cast<size_t>(slots ? p / slots : p) * 288 + 16 * c : xc, p >= 0);
    }
    for (int q = tid; q < 576; q += 128) {
      const int r = q / 9, c = q - 9 * r, p = prow[r];
      if (p >= 0) tf_common::cp4(as_base + 4 * q, xs + static_cast<size_t>(slots ? p / slots : p) * 36 + 4 * c);
      else *reinterpret_cast<uint32_t*>(as_base + 4 * q) = 0u;
    }
    tf_common::cp_commit();
    tf_common::cp_wait<0>();
    __syncthreads();

    if (16 * warp < tile_cnt) {
      float acc[8][4];
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      const uint8_t* ac = ac_base + (16 * warp) * CROW;
      const uint8_t* bc = bc_base;
      const uint8_t* as = as_base + (16 * warp) * SROW;
      const uint8_t* bs = bs_base;
#pragma unroll
      for (int q = 0; q < 9; ++q) {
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
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = 16 * warp + gq + 8 * h;
        if (r >= tile_cnt) continue;
        const int p = prow[r];
        const float f = outer * __ldg(xinv + (slots ? p / slots : p));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = n0 + 8 * j + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * w.N + col) =
              __floats2bfloat162_rn(acc[j][2 * h] * f, acc[j][2 * h + 1] * f);
        }
      }
    }
  }
}
