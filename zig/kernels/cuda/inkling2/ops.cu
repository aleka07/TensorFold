// Inkling 2 glue: embedding, block attention-residual mix, row dots, router top-k, short convs.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <cooperative_groups.h>
#include "exl3_decode.cuh"
#include "common/pdl.cuh"

namespace ink2o {

constexpr int kMaxBlocks = 8;
constexpr int kMaxQueries = 3;
constexpr int kConvTaps = 4;
constexpr int kMixCache = 10;  // tf_ink2_mix holds a row of up to kMixCache x blockDim columns in registers

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }
__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sums of N values over the block in a fixed order: warp shuffles, then warp 0 over the warps' partials.
template <int N>
__device__ __forceinline__ void blockSums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0)
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        float t = lane < nw ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

}  // namespace ink2o

using namespace ink2o;

// Per row: the embedding row times rsqrt(mean square + eps) times the norm weight, one bf16 round (embed_norm).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_embed(const int* __restrict__ ids, const uint16_t* __restrict__ table,
                                                               const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
                                                               int C, float eps) {
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const uint16_t* e = table + static_cast<size_t>(ids[row]) * C;
    float s[1] = {0.0f};
    for (int c = threadIdx.x; c < C; c += blockDim.x) s[0] += bf(e[c]) * bf(e[c]);
    blockSums<1>(s, sh);
    const float r = rsqrtf(s[0] / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) out[row * C + c] = tobf(bf(w[c]) * (bf(e[c]) * r));
}

// The block attention-residual mix (Inkling2BlockAttentionResidual) and the norm after it, per row and query.
struct MixArgs {
    const uint16_t* blocks[kMaxBlocks];  // bf16 [rows, C] each: the completed blocks' inputs
    const void* partial;                 // [rows, C]: bf16 when partial_bf16, else fp32
    const float* query;                  // fp32 [nq, C]; null: no mix, the partial alone (layer 0's attention)
    const uint16_t* norm[kMaxQueries];   // bf16 [C] per query: the RMSNorm after the mix
    uint16_t* out;                       // bf16 [nq, rows, C]
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

constexpr int kMixStage = 4, kMixCols = kMixStage * 512;  // tf_ink2_mix: slices of 512 columns staged at a time

__device__ __forceinline__ void mixStage(const MixArgs& a, size_t row, int c0, uint16_t (*sb)[kMixCols], unsigned char* sp) {
    const int cols = min(kMixCols, a.C - c0);  // a multiple of 8: C % 128 == 0 (ops.zig)
    const int chunks = cols / 8;               // 16 bytes of bf16 a chunk
    for (int j = 0; j < a.n_blocks; ++j)
        for (int i = threadIdx.x; i < chunks; i += blockDim.x)
            __pipeline_memcpy_async(&sb[j][i * 8], a.blocks[j] + row * a.C + c0 + i * 8, 16);
    const int pe = a.partial_bf16 ? 2 : 4;
    const unsigned char* p = static_cast<const unsigned char*>(a.partial) + (row * a.C + c0) * pe;
    for (int i = threadIdx.x; i < cols * pe / 16; i += blockDim.x) __pipeline_memcpy_async(sp + i * 16, p + i * 16, 16);
    __pipeline_commit();  // one memory round trip a slice instead of one a block
    __pipeline_wait_prior(0);
    __syncthreads();
}

// Narrow calls (decode rows): staged slices; the same sums in the same order as tf_ink2_mix_rows.
// Decode graphs launch it dependent (TF_INKLING2_PDL): every block, partial and output only after tf_pdl::enter().
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix(const MixArgs a) {
    tf_pdl::enter();
    constexpr int kV = (kMaxBlocks + 1) * (1 + kMaxQueries);
    __shared__ float sh[32 * kV];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    __shared__ __align__(16) uint16_t sb[kMaxBlocks][kMixCols];
    __shared__ __align__(16) unsigned char sp[kMixCols * 4];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1;
    // block j's column c, staged: thread t reads only the columns t + 512 k it adds, in the order the sums always took
    auto entry = [&](int j, int i) -> float {
        if (j < a.n_blocks) return bf(sb[j][i]);
        return a.partial_bf16 ? bf(reinterpret_cast<const uint16_t*>(sp)[i]) : reinterpret_cast<const float*>(sp)[i];
    };
    if (a.query) {
        // Normalize each source before its query dot; both passes retain the declared strided/shuffle reduction.
        float ss[kMaxBlocks + 1] = {};
        for (int c0 = 0; c0 < C; c0 += kMixCols) {
            mixStage(a, row, c0, sb, sp);
            for (int i = threadIdx.x; i < kMixCols && c0 + i < C; i += blockDim.x) {
#pragma unroll
                for (int j = 0; j < kMaxBlocks + 1; ++j)
                    if (j < n) { const float x = entry(j, i); ss[j] += x * x; }
            }
            __syncthreads();
        }
        blockSums<kMaxBlocks + 1>(ss, sh);
        if (threadIdx.x == 0) for (int j = 0; j < n; ++j) rr[j] = rsqrtf(ss[j] / C + 1e-6f); __syncthreads();
        float v[kV] = {};
        for (int c0 = 0; c0 < C; c0 += kMixCols) {
            mixStage(a, row, c0, sb, sp);
            for (int i = threadIdx.x; i < kMixCols && c0 + i < C; i += blockDim.x) {
                const int c = c0 + i;
                float qc[kMaxQueries];
#pragma unroll
                for (int q = 0; q < kMaxQueries; ++q) qc[q] = q < a.nq ? a.query[static_cast<size_t>(q) * C + c] : 0.0f;
#pragma unroll
                for (int j = 0; j < kMaxBlocks + 1; ++j) if (j < n) {
                    const float normalized = entry(j, i) * rr[j];
#pragma unroll
                    for (int q = 0; q < kMaxQueries; ++q)
                        if (q < a.nq) v[j * (1 + kMaxQueries) + 1 + q] += qc[q] * normalized;
                }
            }
            __syncthreads();
        }
        blockSums<kV>(v, sh);
        if (threadIdx.x == 0) for (int j = 0; j < n; ++j) for (int q = 0; q < a.nq; ++q) wts[q][j] =
            v[j * (1 + kMaxQueries) + 1 + q] * rsqrtf(static_cast<float>(C));
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) t += expf(l[j] - m);
            for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / t;
        }
        __syncthreads();
    }
    // every query's mixed row kept in registers (C <= kMixCache x blockDim, ops.zig): read once, normed, written
    float s[kMaxQueries] = {0.0f, 0.0f, 0.0f};
    float hc[kMaxQueries][kMixCache];
#pragma unroll
    for (int k = 0; k < kMixCache; ++k) {
        const int c = threadIdx.x + k * 512;
        if (k % kMixStage == 0) {
            if (k > 0) __syncthreads();
            if (k * 512 < C) mixStage(a, row, k * 512, sb, sp);
        }
        const int i = threadIdx.x + (k % kMixStage) * 512;
        float h[kMaxQueries] = {0.0f, 0.0f, 0.0f};
        if (c < C) {
            if (a.query) {
#pragma unroll
                for (int j = 0; j < kMaxBlocks + 1; ++j)
                    if (j < n) {
                        const float x = entry(j, i);
#pragma unroll
                        for (int q = 0; q < kMaxQueries; ++q)
                            if (q < a.nq) h[q] += wts[q][j] * (x * rr[j]);
                    }
            } else {
                h[0] = entry(a.n_blocks, i);
            }
        }
#pragma unroll
        for (int q = 0; q < kMaxQueries; ++q) {
            s[q] += h[q] * h[q];  // rows past C add 0.0f * 0.0f: the sums keep their bits
            hc[q][k] = h[q];
        }
    }
    blockSums<kMaxQueries>(s, sh);
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
        if (q >= a.nq) break;
        const float r = rsqrtf(s[q] / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < kMixCache; ++k) {
            const int c = threadIdx.x + k * 512;
            if (c < C) o[c] = tobf(bf(a.norm[q][c]) * (hc[q][k] * r));
        }
    }
}

// tf_ink2_mix over a cluster (TF_INKLING2_MIX_CLUSTER, decode rows with a query): kMixCl CTAs of kMixClT threads are
// tf_ink2_mix's 512 threads, logical thread t = rank * kMixClT + tid. Each loads its columns t + 512 k once into shared
// memory (tf_ink2_mix stages slices three times), adds them in tf_ink2_mix's order, and every block sum takes
// blockSums's tree: warp shuffles, then the 16 warp partials (written to every CTA of the cluster) summed by one warp's
// shuffles. The same bits as tf_ink2_mix. Loops over sources and queries stay rolled: the fully unrolled form spends
// most of its time on instruction-cache misses. Grid: rows x kMixCl, a cluster a row. Dependent launch: after
// tf_pdl::enter(). Calls without a query take tf_ink2_mix.
constexpr int kMixCl = 8, kMixClT = 512 / kMixCl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
namespace ink2o {
// One blockSums value over the cluster's 512 logical threads: warp sums, each warp's into slot w of `part` in every
// CTA; after the caller's cluster barrier, clusterTotal gives every thread the sum of the 16 slots by one warp's tree.
__device__ __forceinline__ void clusterPut(float v, float* part, cooperative_groups::cluster_group& cl, int w) {
    v = warpSum(v);  // every lane holds the same bits (the sums' terms commute)
    const int lane = threadIdx.x & 31;
    if (lane < kMixCl) cl.map_shared_rank(part, lane)[w] = v;
}
__device__ __forceinline__ float clusterTotal(const float* part) {
    const int lane = threadIdx.x & 31;
    const float t = lane < 16 ? part[lane] : 0.0f;
    return __shfl_sync(0xffffffffu, warpSum(t), 0);
}
}  // namespace ink2o
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#define TF_INK2_MIX_CL_DIMS __cluster_dims__(1, kMixCl, 1)
#else
#define TF_INK2_MIX_CL_DIMS  // below sm_90: no clusters; ops.zig never launches it there (the body traps)
#endif
extern "C" __global__ void TF_INK2_MIX_CL_DIMS __launch_bounds__(kMixClT) tf_ink2_mix_cl(const MixArgs a) {
#if __CUDA_ARCH__ < 900
    __trap();
#else
    tf_pdl::enter();
    auto cl = cooperative_groups::this_cluster();
    cl.barrier_arrive();  // waited before the first remote write: every CTA of the cluster has started by then
    constexpr int kN = kMaxBlocks + 1;
    __shared__ float sx[kN][kMixCache][kMixClT];           // source j's column t + 512 k (j = n_blocks: the partial)
    __shared__ float sq[kMaxQueries][kMixCache][kMixClT];  // query q's column; then the mixed row h
    __shared__ float p_ss[kN][16], p_v[kN * kMaxQueries][16], p_s[kMaxQueries][16];
    __shared__ float rr[kN], wts[kMaxQueries][kN];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1, nq = a.nq, tid = threadIdx.x;
    const int t = static_cast<int>(cl.block_rank()) * kMixClT + tid, w = t >> 5;
    const int K = (C - t + 511) / 512;  // this thread's columns: t + 512 k < C
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < K; ++k) {
            const size_t at = row * C + t + k * 512;
            sx[j][k][tid] = j < a.n_blocks ? bf(a.blocks[j][at])
                            : a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[at])
                                             : static_cast<const float*>(a.partial)[at];
        }
    for (int q = 0; q < nq; ++q)
        for (int k = 0; k < K; ++k) sq[q][k][tid] = a.query[static_cast<size_t>(q) * C + t + k * 512];
    cl.barrier_wait();
    for (int j = 0; j < n; ++j) {  // each thread's own shared columns: no barrier before reading them
        float ss = 0.0f;
        for (int k = 0; k < K; ++k) ss += sx[j][k][tid] * sx[j][k][tid];
        clusterPut(ss, p_ss[j], cl, w);
    }
    cl.sync();
    if (tid < 32)  // warp 0 takes each total's tree in turn
        for (int j = 0; j < n; ++j) {
            const float ss = clusterTotal(p_ss[j]);
            if (tid == 0) rr[j] = rsqrtf(ss / C + 1e-6f);
        }
    __syncthreads();
    for (int j = 0; j < n; ++j)
        for (int q = 0; q < nq; ++q) {
            float v = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float normalized = sx[j][k][tid] * rr[j];
                v += sq[q][k][tid] * normalized;
            }
            clusterPut(v, p_v[j * kMaxQueries + q], cl, w);
        }
    cl.sync();
    if (tid < 32)
        for (int j = 0; j < n; ++j)
            for (int q = 0; q < nq; ++q) {
                const float v = clusterTotal(p_v[j * kMaxQueries + q]);
                if (tid == 0) wts[q][j] = v * rsqrtf(static_cast<float>(C));
            }
    __syncthreads();
    if (tid < nq) {
        float* l = wts[tid];
        float m = -INFINITY, tt = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) tt += expf(l[j] - m);
        for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / tt;
    }
    __syncthreads();
    for (int q = 0; q < nq; ++q) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            float h = 0.0f;
            for (int j = 0; j < n; ++j) h += wts[q][j] * (sx[j][k][tid] * rr[j]);
            s += h * h;
            sq[q][k][tid] = h;  // this thread's own query column, read above: now its mixed value
        }
        clusterPut(s, p_s[q], cl, w);
    }
    cl.sync();
    for (int q = 0; q < nq; ++q) {
        const float r = rsqrtf(clusterTotal(p_s[q]) / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
        for (int k = 0; k < K; ++k) {
            const int c = t + k * 512;
            o[c] = tobf(bf(a.norm[q][c]) * (sq[q][k][tid] * r));
        }
    }
#endif
}

// Wide calls (prompt chunks, wide verifies): the block-by-block mix, which hides its loads behind other rows.
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_rows(const MixArgs a) {
    __shared__ float sh[32 * (1 + kMaxQueries)];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1;
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                              : static_cast<const float*>(a.partial)[row * C + c];
    };
    if (a.query) {
        for (int j = 0; j < n; ++j) {
            float ss[1] = {0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) { const float x = entry(j, c); ss[0] += x * x; }
            blockSums<1>(ss, sh); if (threadIdx.x == 0) rr[j] = rsqrtf(ss[0] / C + 1e-6f);
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) {
                const float normalized = entry(j, c) * rr[j]; for (int q = 0; q < a.nq; ++q)
                    dots[q] += a.query[static_cast<size_t>(q) * C + c] * normalized;
            }
            blockSums<kMaxQueries>(dots, sh);
            if (threadIdx.x == 0) for (int q = 0; q < a.nq; ++q) wts[q][j] = dots[q] * rsqrtf(static_cast<float>(C));
        }
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) t += expf(l[j] - m);
            for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / t;
        }
        __syncthreads();
    }
    for (int q = 0; q < a.nq; ++q) {
        float s[1] = {0.0f};
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float h = 0.0f;
            if (a.query)
                for (int j = 0; j < n; ++j) h += wts[q][j] * (entry(j, c) * rr[j]);
            else
                h = entry(a.n_blocks, c);
            s[0] += h * h;
        }
        blockSums<1>(s, sh);
        const float r = rsqrtf(s[0] / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float h = 0.0f;
            if (a.query)
                for (int j = 0; j < n; ++j) h += wts[q][j] * (entry(j, c) * rr[j]);
            else
                h = entry(a.n_blocks, c);
            o[c] = tobf(bf(a.norm[q][c]) * (h * r));
        }
    }
}

// out[row, j] = x[row, :] . W[j, :] in fp32 (bf16 inputs), a warp an output; act 1 takes the sigmoid; bf16 or fp32 out.
// x, another grid's rows, is read coherently after tf_pdl::enter() (a dependent launch in decode graphs).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot(const uint16_t* x, const uint16_t* __restrict__ W,
                                                                void* __restrict__ out, int J, int C, int out_bf16, int act) {
    tf_pdl::enter();
    const int lane = threadIdx.x & 31, j = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (j >= J) return;
    const size_t row = blockIdx.x;
    const uint16_t* xr = x + row * C;
    const uint16_t* wr = W + static_cast<size_t>(j) * C;
    float s = 0.0f;
    for (int c = lane; c < C; c += 32) s += bf(xr[c]) * bf(wr[c]);
    s = warpSum(s);
    if (lane != 0) return;
    if (act == 1) s = 1.0f / (1.0f + expf(-s));
    if (out_bf16)
        static_cast<uint16_t*>(out)[row * J + j] = tobf(s);
    else
        static_cast<float*>(out)[row * J + j] = s;
}

// tf_ink2_rowdot for up to R rows a launch: a warp an output, each weight element read once for every row. Row r's
// lane l sums columns l, l + 32, .. in that order, then the same xor tree, so each row's bits are tf_ink2_rowdot's.
template <int R>
__device__ __forceinline__ void rowdotRows(const uint16_t* x, const uint16_t* __restrict__ W,
                                           void* __restrict__ out, int rows, int J, int C, int out_bf16, int act) {
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (j >= J) return;
    const uint16_t* wr = W + static_cast<size_t>(j) * C;
    float s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) s[r] = 0.0f;
#pragma unroll 4
    for (int c = lane; c < C; c += 32) {
        const float wv = bf(__ldg(wr + c));
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < rows) s[r] += bf(x[static_cast<size_t>(r) * C + c]) * wv;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= rows) break;
        float v = warpSum(s[r]);
        if (lane != 0) continue;
        if (act == 1) v = 1.0f / (1.0f + expf(-v));
        if (out_bf16)
            static_cast<uint16_t*>(out)[static_cast<size_t>(r) * J + j] = tobf(v);
        else
            static_cast<float*>(out)[static_cast<size_t>(r) * J + j] = v;
    }
}

#define TF_INK2_ROWDOT_ROWS(R)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_r##R(const uint16_t* x,                         \
        const uint16_t* __restrict__ W, void* __restrict__ out, int rows, int J, int C, int out_bf16, int act) {        \
        tf_pdl::enter();                                                                                               \
        rowdotRows<R>(x, W, out, rows, J, C, out_bf16, act);                                                           \
    }
TF_INK2_ROWDOT_ROWS(8)
TF_INK2_ROWDOT_ROWS(16)

// TF_INKLING2_ATTN_FP8 (lossy, opt-in): a bf16 [n][C] weight as e4m3 codes [n][C] and an fp32 scale a row (amax / 448).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_fp8_rows(const uint16_t* __restrict__ W,
                                                                  uint8_t* __restrict__ codes,
                                                                  float* __restrict__ scale, int C) {
    __shared__ float red[8];
    const size_t row = blockIdx.x;
    const uint16_t* w = W + row * C;
    float m = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) m = fmaxf(m, fabsf(bf(w[c])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, red[i]);
    const float inv = m > 0.0f ? 448.0f / m : 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
        codes[row * C + c] = __nv_cvt_float_to_fp8(bf(w[c]) * inv, __NV_SATFINITE, __NV_E4M3);
    if (threadIdx.x == 0) scale[row] = m / 448.0f;
}

// Four e4m3 codes (low byte first) as fp32.
__device__ __forceinline__ void e4m3x4(uint32_t q, float (&f)[4]) {
    const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(q & 0xffffu), __NV_E4M3);
    const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(q >> 16), __NV_E4M3);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    f[0] = a.x;
    f[1] = a.y;
    f[2] = b.x;
    f[3] = b.y;
}

// out[row, j] = scale[j] * (x[row] . codes[j]) for up to R rows: lane l takes 4 columns from 4l a 128; C % 128 == 0.
template <int R>
__device__ __forceinline__ void rowdot8Rows(const uint16_t* __restrict__ x, const uint8_t* __restrict__ W,
                                            const float* __restrict__ scale, void* __restrict__ out, int rows, int J,
                                            int C, int out_bf16, int act) {
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (j >= J) return;
    const uint8_t* wr = W + static_cast<size_t>(j) * C;
    float s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) s[r] = 0.0f;
#pragma unroll 2
    for (int c = 4 * lane; c < C; c += 128) {
        float wv[4];
        e4m3x4(__ldg(reinterpret_cast<const uint32_t*>(wr + c)), wv);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= rows) break;
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * C + c));
            s[r] = __fmaf_rn(bf(static_cast<uint16_t>(u.x & 0xffffu)), wv[0], s[r]);
            s[r] = __fmaf_rn(bf(static_cast<uint16_t>(u.x >> 16)), wv[1], s[r]);
            s[r] = __fmaf_rn(bf(static_cast<uint16_t>(u.y & 0xffffu)), wv[2], s[r]);
            s[r] = __fmaf_rn(bf(static_cast<uint16_t>(u.y >> 16)), wv[3], s[r]);
        }
    }
    const float g = __ldg(scale + j);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= rows) break;
        float v = warpSum(s[r]) * g;
        if (lane != 0) continue;
        if (act == 1) v = 1.0f / (1.0f + expf(-v));
        if (out_bf16)
            static_cast<uint16_t*>(out)[static_cast<size_t>(r) * J + j] = tobf(v);
        else
            static_cast<float*>(out)[static_cast<size_t>(r) * J + j] = v;
    }
}

#define TF_INK2_ROWDOT8_ROWS(R)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot8_r##R(const uint16_t* __restrict__ x,            \
        const uint8_t* __restrict__ W, const float* __restrict__ scale, void* __restrict__ out, int rows, int J,       \
        int C, int out_bf16, int act) {                                                                                \
        rowdot8Rows<R>(x, W, scale, out, rows, J, C, out_bf16, act);                                                   \
    }
TF_INK2_ROWDOT8_ROWS(1)
TF_INK2_ROWDOT8_ROWS(4)
TF_INK2_ROWDOT8_ROWS(8)
TF_INK2_ROWDOT8_ROWS(16)

// TF_INKLING2_DENSE_FP8 / TF_INKLING2_HEAD_FP8 (lossy, opt-in): 8-bit weights, int8 codes [n][C] and an fp32 scale
// a 128-column group [n][C / 128] (amax / 127, codes rounded to nearest). C % 128 == 0. A row-scaled e4m3 copy keeps
// 3 mantissa bits (~2.6% rms error a weight on this model); a group-scaled int8 code keeps ~0.7%.
constexpr int kQ8Group = 128;

// A block a weight row; warp w quantizes groups w, w + 8, ..: lane l takes 4 columns from 4l of a group.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_rows(const uint16_t* __restrict__ W,
                                                                 int8_t* __restrict__ codes,
                                                                 float* __restrict__ scale, int C) {
    const size_t row = blockIdx.x;
    const int lane = threadIdx.x & 31, groups = C / kQ8Group;
    for (int g = threadIdx.x >> 5; g < groups; g += blockDim.x >> 5) {
        const size_t at = row * C + static_cast<size_t>(g) * kQ8Group + 4 * lane;
        const uint2 u = *reinterpret_cast<const uint2*>(W + at);
        const float v[4] = {bf(static_cast<uint16_t>(u.x & 0xffffu)), bf(static_cast<uint16_t>(u.x >> 16)),
                            bf(static_cast<uint16_t>(u.y & 0xffffu)), bf(static_cast<uint16_t>(u.y >> 16))};
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float inv = m > 0.0f ? 127.0f / m : 0.0f;
        uint32_t q = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = max(-127, min(127, __float2int_rn(v[i] * inv)));
            q |= (static_cast<uint32_t>(c) & 0xffu) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(codes + at) = q;
        if (lane == 0) scale[row * groups + g] = m / 127.0f;
    }
}

// Four int8 codes (low byte first) as exact fp32 values: each byte biased to unsigned, set as an fp32 mantissa.
__device__ __forceinline__ void q8x4(uint32_t q, float (&f)[4]) {
    const uint32_t u = q ^ 0x80808080u;
    f[0] = __uint_as_float(0x4b000000u | (u & 0xffu)) - 8388736.0f;
    f[1] = __uint_as_float(0x4b000000u | ((u >> 8) & 0xffu)) - 8388736.0f;
    f[2] = __uint_as_float(0x4b000000u | ((u >> 16) & 0xffu)) - 8388736.0f;
    f[3] = __uint_as_float(0x4b000000u | (u >> 24)) - 8388736.0f;
}

// Decode rows: out[r, j] = x[r] . (codes[j] * scale[j, group]) for up to R rows and NC outputs a warp, each weight
// read once for every row and x once for NC outputs; blockIdx.y takes rows from R * blockIdx.y (narrow weights run a
// block row a row, so the grid fills the GPU). Lane l takes columns 4l..4l+3 of every group in group order, each
// weight as code * scale in fp32, four fmas a row, then the xor tree: a row's bits are the same at any R, NC or grid.
// A dependent launch (TF_INKLING2_PDL): the warp's weight rows and scales stream into L2 before tf_pdl::enter() (they
// are static), x (another grid's rows) is read coherently after it, and every output is written after it.
// RF: 0 reads the live rows at run time; 1..R fixes them at compile time (TF_INKLING2_Q8_FIXED: the row loop has no
// run-time exit, so the loads and fmas of every row pipeline). The same sums a row.
template <int R, int NC, int RF = 0>
__device__ __forceinline__ void q8Rows(const uint16_t* x, const int8_t* __restrict__ W,
                                       const float* __restrict__ scale, void* __restrict__ out, int rows, int J, int C,
                                       int out_bf16, int act, int bx, int by) {
    const int lane = threadIdx.x & 31, j0 = (bx * 8 + (threadIdx.x >> 5)) * NC;
    const int r0 = by * R;
    const int groups = C / kQ8Group;
    if (j0 < J) {
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            const int j = min(j0 + t, J - 1);
            for (int c = lane * 128; c < C; c += 32 * 128) tf_pdl::prefetch_l2(W + static_cast<size_t>(j) * C + c);
            if (lane * 32 < groups) tf_pdl::prefetch_l2(scale + static_cast<size_t>(j) * groups + lane * 32);
        }
    }
    tf_pdl::enter();
    if (j0 >= J || r0 >= rows) return;
    rows = min(R, rows - r0);
    x += static_cast<size_t>(r0) * C;
    out = static_cast<char*>(out) + static_cast<size_t>(r0) * J * (out_bf16 ? 2 : 4);
    float s[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NC; ++t) s[r][t] = 0.0f;
#pragma unroll 2
    for (int g = 0; g < groups; ++g) {
        const int c = g * kQ8Group + 4 * lane;
        float wd[NC][4];
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            const int j = min(j0 + t, J - 1);  // a tail warp's spare outputs reread the last row, never written
            q8x4(__ldg(reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(j) * C + c)), wd[t]);
            const float sc = __ldg(scale + static_cast<size_t>(j) * groups + g);
#pragma unroll
            for (int i = 0; i < 4; ++i) wd[t][i] *= sc;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (RF ? r >= RF : r >= rows) break;
            const uint2 u = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * C + c);
            const float xv[4] = {bf(static_cast<uint16_t>(u.x & 0xffffu)), bf(static_cast<uint16_t>(u.x >> 16)),
                                 bf(static_cast<uint16_t>(u.y & 0xffffu)), bf(static_cast<uint16_t>(u.y >> 16))};
#pragma unroll
            for (int t = 0; t < NC; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) s[r][t] = __fmaf_rn(xv[i], wd[t][i], s[r][t]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= rows) break;
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            float v = warpSum(s[r][t]);
            const int j = j0 + t;
            if (lane != 0 || j >= J) continue;
            if (act == 1) v = 1.0f / (1.0f + expf(-v));
            if (out_bf16)
                static_cast<uint16_t*>(out)[static_cast<size_t>(r) * J + j] = tobf(v);
            else
                static_cast<float*>(out)[static_cast<size_t>(r) * J + j] = v;
        }
    }
}

#define TF_INK2_Q8_ROWS(R, NC)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8dot_r##R##_c##NC(const uint16_t* x,                  \
        const int8_t* __restrict__ W, const float* __restrict__ scale, void* __restrict__ out, int rows, int J, int C, \
        int out_bf16, int act) {                                                                                       \
        q8Rows<R, NC>(x, W, scale, out, rows, J, C, out_bf16, act, blockIdx.x, blockIdx.y);                            \
    }
// Several q8dot_r1_c1 calls over the same rows and C in one grid (TF_INKLING2_Q8_MERGE, 0018): a layer's q, gate, r, k
// and v. Block x picks its call from `start` (block-uniform) and runs tf_ink2_q8dot_r1_c1's body for its own blocks:
// the same warps, sums and bits as the separate launches. Grid (start[n], rows). Dependent launch (q8Rows waits).
constexpr int kQ8Set = 5;
struct Q8Set {
    const uint16_t* x[kQ8Set];
    const int8_t* W[kQ8Set];
    const float* scale[kQ8Set];
    void* out[kQ8Set];
    int J[kQ8Set], out_bf16[kQ8Set], start[kQ8Set + 1];
    int n, rows, C;
    int is_q4[kQ8Set];
};
extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8dot_set(const Q8Set a) {
    const int b = blockIdx.x;
    int m = 0;
#pragma unroll
    for (int i = 1; i < kQ8Set; ++i) if (i < a.n && b >= a.start[i]) m = i;
    q8Rows<1, 1>(a.x[m], a.W[m], a.scale[m], a.out[m], a.rows, a.J[m], a.C, a.out_bf16[m], 0, b - a.start[m], blockIdx.y);
}
// the launches ops.zig's q8dot picks from (GB10: a block row a row on narrow weights; wide ones 1, 2 or 4 rows NC 2;
// a head past the L2 every row in one block row)
TF_INK2_Q8_ROWS(1, 1)
TF_INK2_Q8_ROWS(1, 2)
TF_INK2_Q8_ROWS(2, 1)
TF_INK2_Q8_ROWS(2, 2)
TF_INK2_Q8_ROWS(4, 1)
TF_INK2_Q8_ROWS(4, 2)
TF_INK2_Q8_ROWS(8, 2)
TF_INK2_Q8_ROWS(16, 2)

// Prompt rows: codes [n][C] and their group scales expanded to bf16 [n][C] (code * scale rounded once), the weight a
// cuBLASLt BF16 GEMM reads. 16 codes a thread (one group's); `vecs` = n * C / 16.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_expand(const int8_t* __restrict__ codes,
                                                                   const float* __restrict__ scale,
                                                                   uint16_t* __restrict__ out, long long vecs) {
    const long long v = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= vecs) return;
    const long long e = v * 16;
    const float g = __ldg(scale + e / kQ8Group);
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(codes + e));
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f[4];
        q8x4(w[i], f);
        o[2 * i] = static_cast<uint32_t>(tobf(f[0] * g)) | (static_cast<uint32_t>(tobf(f[1] * g)) << 16);
        o[2 * i + 1] = static_cast<uint32_t>(tobf(f[2] * g)) | (static_cast<uint32_t>(tobf(f[3] * g)) << 16);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + e);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// Router picks per row: top-K of score + bias (ties to the lower id), weights score / sum(scores) * scale (fp32).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_topk(const float* __restrict__ scores, const float* __restrict__ bias,
                                                              int* __restrict__ pick, float* __restrict__ wts, int E, int K,
                                                              float scale) {
    __shared__ float bv[16];
    __shared__ int bi[16];
    __shared__ float chosen[32];
    __shared__ int chosen_id[32];
    const size_t row = blockIdx.x;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float sel[8];
    const int per = (E + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < per && i < 8; ++i) {
        const int e = threadIdx.x + i * blockDim.x;
        sel[i] = e < E ? scores[row * E + e] + bias[e] : -INFINITY;
    }
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int i = 0; i < per && i < 8; ++i) {
            const int e = threadIdx.x + i * blockDim.x;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) { v = sel[i]; id = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { bv[w] = v; bi[w] = id; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = bv[0];
            int mi = bi[0];
            for (int i = 1; i < nw; ++i)
                if (bv[i] > m || (bv[i] == m && bi[i] < mi)) { m = bv[i]; mi = bi[i]; }
            chosen_id[k] = mi;
            chosen[k] = scores[row * E + mi];
        }
        __syncthreads();
        const int got = chosen_id[k];
        if (got % blockDim.x == static_cast<int>(threadIdx.x)) sel[got / blockDim.x] = -INFINITY;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < K; ++k) t += chosen[k];
        for (int k = 0; k < K; ++k) {
            pick[row * K + k] = chosen_id[k];
            wts[row * K + k] = chosen[k] / (t + 1e-20f) * scale;
        }
    }
}

// The router in one launch (TF_INKLING2_ROUTE_FUSED): tf_ink2_rowdot's sigmoid scores (the same warp sums, grid
// rows x E / 8), then the last of a row's blocks to finish picks as tf_ink2_topk does in one warp: top-K of score +
// bias (ties to the lower id, a total order, so any reduction finds the same picks), weights summed in pick order,
// score / (sum + 1e-20) * scale: the same bits. E <= 512, K <= 32. done[row] counts the row's finished blocks; the
// last one leaves it zero for the next call (a zeroed u32 a row, kept between calls). A dependent launch in decode
// graphs: x (another grid's rows) read coherently, and every write and the counter, after tf_pdl::enter().
extern "C" __global__ void __launch_bounds__(256) tf_ink2_route(const uint16_t* x, const uint16_t* __restrict__ W,
                                                               float* __restrict__ scores, int E, int C,
                                                               const float* __restrict__ bias, int* __restrict__ pick,
                                                               float* __restrict__ wts, int K, float scale,
                                                               unsigned* __restrict__ done) {
    tf_pdl::enter();
    constexpr int kPer = 16;  // scores a lane holds: E <= 32 * kPer
    const int lane = threadIdx.x & 31, j = blockIdx.y * 8 + (threadIdx.x >> 5);
    const size_t row = blockIdx.x;
    if (j < E) {
        const uint16_t* xr = x + row * C;
        const uint16_t* wr = W + static_cast<size_t>(j) * C;
        float s = 0.0f;
        for (int c = lane; c < C; c += 32) s += bf(xr[c]) * bf(wr[c]);
        s = warpSum(s);
        if (lane == 0) scores[row * E + j] = 1.0f / (1.0f + expf(-s));
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done + row, 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    const float* sr = scores + row * E;
    float sel[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = lane + i * 32;
        sel[i] = e < E ? __ldcg(sr + e) + bias[e] : -INFINITY;
    }
    float t = 0.0f, chosen = 0.0f;
    int chosen_id = 0;
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int e = lane + i * 32;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) { v = sel[i]; id = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        const float sc = __ldcg(sr + id);
        if (lane == k) { chosen = sc; chosen_id = id; }
        t += sc;
#pragma unroll
        for (int i = 0; i < kPer; ++i)
            if (lane + i * 32 == id) sel[i] = -INFINITY;
    }
    if (lane < K) {
        pick[row * K + lane] = chosen_id;
        wts[row * K + lane] = chosen / (t + 1e-20f) * scale;
    }
    if (lane == 0) done[row] = 0u;
}

// Opt-in TF_INKLING2_ROUTE_VEC=1 (default OFF): 128-bit uint4 vectorized BF16 router dot product (dual-accumulator FMA,
// <=1.5e-8 FP32 delta vs stock scalar tf_ink2_route; unified across rows 1..32). Stock tf_ink2_route above stays untouched.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_route_vec(const uint16_t* x, const uint16_t* __restrict__ W,
                                                                   float* __restrict__ scores, int E, int C,
                                                                   const float* __restrict__ bias, int* __restrict__ pick,
                                                                   float* __restrict__ wts, int K, float scale,
                                                                   unsigned* __restrict__ done) {
    tf_pdl::enter();
    constexpr int kPer = 16;  // scores a lane holds: E <= 32 * kPer
    const int lane = threadIdx.x & 31, j = blockIdx.y * 8 + (threadIdx.x >> 5);
    const size_t row = blockIdx.x;
    if (j < E) {
        const uint16_t* xr = x + row * C;
        const uint16_t* wr = W + static_cast<size_t>(j) * C;
        float s = 0.0f;
        if ((C & 7) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0) {
            const uint4* xv = reinterpret_cast<const uint4*>(xr);
            const uint4* wv = reinterpret_cast<const uint4*>(wr);
            const int n8 = C >> 3;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 4
            for (int i = lane; i < n8; i += 32) {
                const uint4 xu = __ldg(xv + i);
                const uint4 wu = __ldg(wv + i);
                const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
                const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
                const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
                const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
                s0 = fmaf(fx0.x, fw0.x, s0); s1 = fmaf(fx0.y, fw0.y, s1);
                s0 = fmaf(fx1.x, fw1.x, s0); s1 = fmaf(fx1.y, fw1.y, s1);
                s0 = fmaf(fx2.x, fw2.x, s0); s1 = fmaf(fx2.y, fw2.y, s1);
                s0 = fmaf(fx3.x, fw3.x, s0); s1 = fmaf(fx3.y, fw3.y, s1);
            }
            s = warpSum(s0 + s1);
        } else {
            for (int c = lane; c < C; c += 32) s += bf(xr[c]) * bf(wr[c]);
            s = warpSum(s);
        }
        if (lane == 0) scores[row * E + j] = 1.0f / (1.0f + expf(-s));
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done + row, 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    const float* sr = scores + row * E;
    float sel[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = lane + i * 32;
        sel[i] = e < E ? __ldcg(sr + e) + bias[e] : -INFINITY;
    }
    float t = 0.0f, chosen = 0.0f;
    int chosen_id = 0;
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int e = lane + i * 32;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) { v = sel[i]; id = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        const float sc = __ldcg(sr + id);
        if (lane == k) { chosen = sc; chosen_id = id; }
        t += sc;
#pragma unroll
        for (int i = 0; i < kPer; ++i)
            if (lane + i * 32 == id) sel[i] = -INFINITY;
    }
    if (lane < K) {
        pick[row * K + lane] = chosen_id;
        wts[row * K + lane] = chosen / (t + 1e-20f) * scale;
    }
    if (lane == 0) done[row] = 0u;
}

// High-occupancy 0-ULP fused router for r=1..4 (96 CTAs x 128t = 4 warps/CTA = 2 CTAs/SM on GB10).
// Preserves identical uint4 fmaf(s0, s1) + warpSum order (0-ULP with route_vec and route_batch),
// __ldcg cross-CTA reads (coalesced float4 when E%4==0), sigmoid, biased ranking, lower-ID ties,
// and ordered raw-score normalization with 0 B spills.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_route_v2(const uint16_t* x, const uint16_t* __restrict__ W,
                                                                   float* __restrict__ scores, int E, int C,
                                                                   const float* __restrict__ bias, int* __restrict__ pick,
                                                                   float* __restrict__ wts, int K, float scale,
                                                                   unsigned* __restrict__ done) {
    tf_pdl::enter();
    constexpr int NW = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = static_cast<int>(blockIdx.y) * NW + warp;
    const int r0 = static_cast<int>(blockIdx.x);

    if (j < E) {
        const uint16_t* wr = W + static_cast<size_t>(j) * C;
        const bool aligned = (C & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
                             (reinterpret_cast<uintptr_t>(wr) & 15u) == 0;
        if (aligned) {
            const uint4* wv = reinterpret_cast<const uint4*>(wr);
            const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0) * C);
            const int n8 = C >> 3;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 4
            for (int i = lane; i < n8; i += 32) {
                const uint4 wu = __ldg(wv + i);
                const uint4 xu = xv[i];
                const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
                const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
                const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
                const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
                s0 = fmaf(fx0.x, fw0.x, s0); s1 = fmaf(fx0.y, fw0.y, s1);
                s0 = fmaf(fx1.x, fw1.x, s0); s1 = fmaf(fx1.y, fw1.y, s1);
                s0 = fmaf(fx2.x, fw2.x, s0); s1 = fmaf(fx2.y, fw2.y, s1);
                s0 = fmaf(fx3.x, fw3.x, s0); s1 = fmaf(fx3.y, fw3.y, s1);
            }
            const float s = warpSum(s0 + s1);
            if (lane == 0) scores[static_cast<size_t>(r0) * E + j] = 1.0f / (1.0f + expf(-s));
        } else {
            float s = 0.0f;
            for (int c = lane; c < C; c += 32) {
                s += bf(x[static_cast<size_t>(r0) * C + c]) * bf(wr[c]);
            }
            const float sv = warpSum(s);
            if (lane == 0) scores[static_cast<size_t>(r0) * E + j] = 1.0f / (1.0f + expf(-sv));
        }
    }

    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned old = 0u;
#if __CUDA_ARCH__ >= 700
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(done + blockIdx.x) : "memory");
#else
        __threadfence();
        old = atomicAdd(done + blockIdx.x, 1u);
#endif
        last = (old == gridDim.y - 1u);
    }
    __syncthreads();
    if (!last || warp != 0) return;

    const size_t row = static_cast<size_t>(r0);
    const float* sr = scores + row * E;
    float sel[16], raw_sc[16];
    int eid[16];
    const bool vec4 = (E & 3) == 0 && (reinterpret_cast<uintptr_t>(sr) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(bias) & 15u) == 0;
    if (vec4) {
        const int n4 = E >> 2;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int idx4 = g * 32 + lane;
            const int e0 = idx4 * 4;
            if (idx4 < n4) {
                const float4 rs = __ldcg(reinterpret_cast<const float4*>(sr + e0));
                const float4 bs = __ldg(reinterpret_cast<const float4*>(bias + e0));
                raw_sc[4 * g + 0] = rs.x; sel[4 * g + 0] = rs.x + bs.x; eid[4 * g + 0] = e0 + 0;
                raw_sc[4 * g + 1] = rs.y; sel[4 * g + 1] = rs.y + bs.y; eid[4 * g + 1] = e0 + 1;
                raw_sc[4 * g + 2] = rs.z; sel[4 * g + 2] = rs.z + bs.z; eid[4 * g + 2] = e0 + 2;
                raw_sc[4 * g + 3] = rs.w; sel[4 * g + 3] = rs.w + bs.w; eid[4 * g + 3] = e0 + 3;
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    raw_sc[4 * g + c] = 0.0f;
                    sel[4 * g + c] = -INFINITY;
                    eid[4 * g + c] = 0x7fffffff;
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + i * 32;
            const float rs = e < E ? __ldcg(sr + e) : 0.0f;
            raw_sc[i] = rs;
            sel[i] = e < E ? rs + __ldg(bias + e) : -INFINITY;
            eid[i] = e < E ? e : 0x7fffffff;
        }
    }
    float t = 0.0f, chosen = 0.0f;
    int chosen_id = 0;
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (eid[i] < E && (sel[i] > v || (sel[i] == v && eid[i] < id))) {
                v = sel[i];
                id = eid[i];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        float sc_lane = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (eid[i] == id) { sc_lane = raw_sc[i]; sel[i] = -INFINITY; }
        }
        const int wlane = vec4 ? ((id >> 2) & 31) : (id & 31);
        const float sc = __shfl_sync(0xffffffffu, sc_lane, wlane);
        if (lane == k) { chosen = sc; chosen_id = id; }
        t += sc;
    }
    if (lane < K) {
        pick[row * K + lane] = chosen_id;
        wts[row * K + lane] = chosen / (t + 1e-20f) * scale;
    }
    if (lane == 0) done[blockIdx.x] = 0u;
}

// Opt-in TF_INKLING2_ROUTER_Q8=1 (default OFF): 96-CTA x 128-thread INT8 group-128 router + float4-ldcg warp-0 top-K.
// Halves router weight DRAM traffic (1.82 MB vs 3.54 MB/layer @ 384x4608), supports rows=1..32 in one launch, 0 B spills.
extern "C" __global__ void __launch_bounds__(128, 4) tf_ink2_route_q8_v2(
    const uint16_t* __restrict__ x, const int8_t* __restrict__ W, const float* __restrict__ w_scale,
    float* __restrict__ scores, int E, int C, const float* __restrict__ bias,
    int* __restrict__ pick, float* __restrict__ wts, int K, float scale, unsigned* __restrict__ done) {
    tf_pdl::enter();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(blockIdx.y) * 4 + warp;
    const int ng = C >> 7;
    if (j < E) {
        const uint16_t* xr = x + static_cast<size_t>(r0) * C;
        const int8_t* wr = W + static_cast<size_t>(j) * C;
        const float* ws_r = w_scale + static_cast<size_t>(j) * ng;
        float s = 0.0f;
#pragma unroll 2
        for (int g = 0; g < ng; ++g) {
            const int c = (g << 7) + lane * 4;
            const uint32_t wq = __ldg(reinterpret_cast<const uint32_t*>(wr + c));
            const float ws = __ldg(ws_r + g);
            const uint2 xu = *reinterpret_cast<const uint2*>(xr + c);
            float wf[4];
            q8x4(wq, wf);
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
            const float dg = fmaf(fx0.x, wf[0], fmaf(fx0.y, wf[1], fmaf(fx1.x, wf[2], fx1.y * wf[3])));
            s = fmaf(dg, ws, s);
        }
        s = warpSum(s);
        if (lane == 0) scores[static_cast<size_t>(r0) * E + j] = 1.0f / (1.0f + expf(-s));
    }

    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned old = 0u;
#if __CUDA_ARCH__ >= 700
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(done + blockIdx.x) : "memory");
#else
        __threadfence();
        old = atomicAdd(done + blockIdx.x, 1u);
#endif
        last = (old == gridDim.y - 1u);
    }
    __syncthreads();
    if (!last || warp != 0) return;

    const size_t row = static_cast<size_t>(r0);
    const float* sr = scores + row * E;
    float sel[16], raw_sc[16];
    int eid[16];
    const bool vec4 = (E & 3) == 0 && (reinterpret_cast<uintptr_t>(sr) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(bias) & 15u) == 0;
    if (vec4) {
        const int n4 = E >> 2;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int idx4 = g * 32 + lane;
            const int e0 = idx4 * 4;
            if (idx4 < n4) {
                const float4 rs = __ldcg(reinterpret_cast<const float4*>(sr + e0));
                const float4 bs = __ldg(reinterpret_cast<const float4*>(bias + e0));
                raw_sc[4 * g + 0] = rs.x; sel[4 * g + 0] = rs.x + bs.x; eid[4 * g + 0] = e0 + 0;
                raw_sc[4 * g + 1] = rs.y; sel[4 * g + 1] = rs.y + bs.y; eid[4 * g + 1] = e0 + 1;
                raw_sc[4 * g + 2] = rs.z; sel[4 * g + 2] = rs.z + bs.z; eid[4 * g + 2] = e0 + 2;
                raw_sc[4 * g + 3] = rs.w; sel[4 * g + 3] = rs.w + bs.w; eid[4 * g + 3] = e0 + 3;
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    raw_sc[4 * g + c] = 0.0f;
                    sel[4 * g + c] = -INFINITY;
                    eid[4 * g + c] = 0x7fffffff;
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + i * 32;
            const float rs = e < E ? __ldcg(sr + e) : 0.0f;
            raw_sc[i] = rs;
            sel[i] = e < E ? rs + __ldg(bias + e) : -INFINITY;
            eid[i] = e < E ? e : 0x7fffffff;
        }
    }
    float t = 0.0f, chosen = 0.0f;
    int chosen_id = 0;
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (eid[i] < E && (sel[i] > v || (sel[i] == v && eid[i] < id))) {
                v = sel[i];
                id = eid[i];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        float sc_lane = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (eid[i] == id) { sc_lane = raw_sc[i]; sel[i] = -INFINITY; }
        }
        const int wlane = vec4 ? ((id >> 2) & 31) : (id & 31);
        const float sc = __shfl_sync(0xffffffffu, sc_lane, wlane);
        if (lane == k) { chosen = sc; chosen_id = id; }
        t += sc;
    }
    if (lane < K) {
        pick[row * K + lane] = chosen_id;
        wts[row * K + lane] = chosen / (t + 1e-20f) * scale;
    }
    if (lane == 0) done[blockIdx.x] = 0u;
}

// Lossless 0-ULP 2D cp.async double-buffered multi-row fused router (TF_INKLING2_ROUTE_BATCH=1, default ON on sm_80+):
// Each CTA computes BR = WR*R rows x BJ = (8/WR)*J experts over kCols = 256 bf16 (32 uint4s/row), matching
// tf_ink2_route_v2 / tf_ink2_route_vec uint4 fmaf(s0, s1) + warpSum order bit-for-bit across all rows (0-ULP,
// 0 B stack/spills, <=64 regs for 4 CTAs/SM).
namespace route_batch {
__device__ __forceinline__ void topk_warp(const float* __restrict__ sr, const float* __restrict__ bias,
                                          int* __restrict__ pick_r, float* __restrict__ wts_r,
                                          int E, int K, float scale, int lane) {
    constexpr int kPer = 16;  // E <= 32 * kPer = 512
    float sel[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = lane + i * 32;
        sel[i] = e < E ? __ldcg(sr + e) + __ldg(bias + e) : -INFINITY;
    }
    float t = 0.0f, chosen = 0.0f;
    int chosen_id = 0;
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int e = lane + i * 32;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) { v = sel[i]; id = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        const float sc = __ldcg(sr + id);
        if (lane == k) { chosen = sc; chosen_id = id; }
        t += sc;
#pragma unroll
        for (int i = 0; i < kPer; ++i)
            if (lane + i * 32 == id) sel[i] = -INFINITY;
    }
    if (lane < K) {
        pick_r[lane] = chosen_id;
        wts_r[lane] = chosen / (t + 1e-20f) * scale;
    }
}

template <int R, int J, int WR>
__device__ __forceinline__ void body(const uint16_t* x, const uint16_t* __restrict__ W, float* __restrict__ scores,
                                     int rows, int E, int C, const float* __restrict__ bias, int* __restrict__ pick,
                                     float* __restrict__ wts, int K, float scale, unsigned* __restrict__ done) {
#if __CUDA_ARCH__ < 800
    __trap();
#else
    tf_pdl::enter();
    constexpr int kCols = 256;
    constexpr int kVecs = kCols / 8;  // 32 uint4s/row -> exact i = lane + 32*step match with route_v2 / route_vec
    constexpr int WJ = 8 / WR;
    constexpr int BR = WR * R;
    constexpr int BJ = WJ * J;
    constexpr int T = BR + BJ;
    constexpr int L = (T * kVecs + 255) / 256;
    __shared__ __align__(16) uint4 sm[2][T][kVecs];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int rg = warp % WR, og = warp / WR;
    const int j0 = blockIdx.x * BJ;
    const int r0 = blockIdx.y * BR;

    const uint16_t* gp[L];
    unsigned sp[L];
    bool gok[L];
#pragma unroll
    for (int k = 0; k < L; ++k) {
        const int e = tid + 256 * k;
        const int row_t = e / kVecs;
        const int col_v = e % kVecs;
        const bool wrow = row_t >= BR;
        const int src = wrow ? (j0 + row_t - BR) : (r0 + row_t);
        gok[k] = (e < T * kVecs) && (src < (wrow ? E : rows));
        gp[k] = (wrow ? W : x) + (gok[k] ? static_cast<size_t>(src) * C + col_v * 8 : 0);
        sp[k] = static_cast<unsigned>(__cvta_generic_to_shared(&sm[0][e < T * kVecs ? row_t : 0][col_v]));
    }
    auto load = [&](int st, int c0) {
#pragma unroll
        for (int k = 0; k < L; ++k) {
            if (T * kVecs % 256 != 0 && tid + 256 * k >= T * kVecs) continue;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sp[k] + st * T * kVecs * 16),
                         "l"(gp[k] + (gok[k] ? c0 : 0)), "r"(gok[k] ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float s0[R][J], s1[R][J];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < J; ++j) { s0[i][j] = 0.0f; s1[i][j] = 0.0f; }

    const int n = C / kCols;
    load(0, 0);
    for (int step = 0; step < n; ++step) {
        if (step + 1 < n) load((step + 1) & 1, (step + 1) * kCols);
        else asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        const int st = step & 1;
        uint4 wv[J];
#pragma unroll
        for (int j = 0; j < J; ++j) wv[j] = sm[st][BR + og * J + j][lane];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint4 xvi = sm[st][rg * R + i][lane];
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvi.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvi.y));
            const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvi.z));
            const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvi.w));
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[j].x));
                const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[j].y));
                const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[j].z));
                const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[j].w));
                s0[i][j] = fmaf(fx0.x, fw0.x, s0[i][j]); s1[i][j] = fmaf(fx0.y, fw0.y, s1[i][j]);
                s0[i][j] = fmaf(fx1.x, fw1.x, s0[i][j]); s1[i][j] = fmaf(fx1.y, fw1.y, s1[i][j]);
                s0[i][j] = fmaf(fx2.x, fw2.x, s0[i][j]); s1[i][j] = fmaf(fx2.y, fw2.y, s1[i][j]);
                s0[i][j] = fmaf(fx3.x, fw3.x, s0[i][j]); s1[i][j] = fmaf(fx3.y, fw3.y, s1[i][j]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int rr = r0 + rg * R + i;
        if (rr < rows) {
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int ee = j0 + og * J + j;
                const float v = warpSum(s0[i][j] + s1[i][j]);
                if (lane == 0 && ee < E) scores[static_cast<size_t>(rr) * E + ee] = 1.0f / (1.0f + expf(-v));
            }
        }
    }

    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        unsigned old = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(done + blockIdx.y) : "memory");
        last = (old == gridDim.x - 1u);
    }
    __syncthreads();
    if (!last) return;
    const int r_cnt = min(BR, rows - r0);
    for (int r = warp; r < r_cnt; r += 8) {
        const size_t row = static_cast<size_t>(r0 + r);
        topk_warp(scores + row * E, bias, pick + row * K, wts + row * K, E, K, scale, lane);
    }
    __syncthreads();
    if (tid == 0) done[blockIdx.y] = 0u;
#endif
}
}  // namespace route_batch

extern "C" __global__ void __launch_bounds__(256) tf_ink2_route_batch_r4(
    const uint16_t* x, const uint16_t* __restrict__ W, float* __restrict__ scores, int rows, int E, int C,
    const float* __restrict__ bias, int* __restrict__ pick, float* __restrict__ wts, int K, float scale,
    unsigned* __restrict__ done) {
    route_batch::body<2, 2, 2>(x, W, scores, rows, E, C, bias, pick, wts, K, scale, done);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_route_batch_r8(
    const uint16_t* x, const uint16_t* __restrict__ W, float* __restrict__ scores, int rows, int E, int C,
    const float* __restrict__ bias, int* __restrict__ pick, float* __restrict__ wts, int K, float scale,
    unsigned* __restrict__ done) {
    route_batch::body<4, 2, 2>(x, W, scores, rows, E, C, bias, pick, wts, K, scale, done);
}

// Short causal conv over a stream's rows (4 taps, last 3 inputs in `state`): static [C][4] or dynamic [4][C] + dyn.
struct ConvArgs {
    const void* x;          // [rows, C]: fp32 (`parts` rank partials, part_stride apart, added in rank order) or bf16
    float* state;           // fp32 [3, C], oldest first
    const uint16_t* w;      // bf16 taps
    const float* dyn;       // fp32 [rows, heads * 4] or null
    const uint16_t* base;   // bf16 [rows, C] (mode 1, null: zero)
    float* resid;           // fp32 [rows, C] (modes 1 and 2)
    uint16_t* out;          // bf16 [rows, C] (modes 0 and 2)
    const int4* segs;       // per stream (blockIdx.y): row0, rows, state slot; null: one stream, all rows
    float* hist;            // fp32 [rows, C]: each row's input as the state keeps it (null: none)
    long long part_stride;
    long long state_stride;  // elements between the streams' states
    int parts, x_bf16, round_in, heads, C, rows, mode;  // mode 0: out = y; 1: resid = base + bf16(y); 2: resid + bf16(y)
};

// Rows in blocks of 32 (z), each from its three prior inputs recomputed (same bits); block 0 owns the state.
// A dependent launch in decode graphs: everything after tf_pdl::enter().
extern "C" __global__ void __launch_bounds__(128) tf_ink2_conv(const ConvArgs a) {
    tf_pdl::enter();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int C = a.C, r0 = blockIdx.z * 32, hd = a.dyn ? c / (C / a.heads) : 0;
    const int4 sg = a.segs ? a.segs[blockIdx.y] : make_int4(0, a.rows, 0, 0);
    if (c >= C || r0 >= sg.y) return;
    float* state = a.state + sg.z * a.state_stride;
    const auto input = [&](int t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        float x = a.x_bf16 ? bf(static_cast<const uint16_t*>(a.x)[at]) : static_cast<const float*>(a.x)[at];
        for (int r = 1; r < a.parts; ++r) x += static_cast<const float*>(a.x)[at + r * a.part_stride];
        return a.round_in ? bfr(x) : x;
    };
    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + 32), end = sg.x + sg.y;
    float h0 = r0 == 0 ? state[c] : input(t0 - 3), h1 = r0 == 0 ? state[C + c] : input(t0 - 2);
    float h2 = r0 == 0 ? state[2 * C + c] : input(t0 - 1);
    float w0, w1, w2, w3;
    if (a.dyn) {
        w0 = bf(a.w[c]);
        w1 = bf(a.w[C + c]);
        w2 = bf(a.w[2 * C + c]);
        w3 = bf(a.w[3 * C + c]);
    } else {
        const uint16_t* w = a.w + static_cast<size_t>(c) * kConvTaps;
        w0 = bf(w[0]);
        w1 = bf(w[1]);
        w2 = bf(w[2]);
        w3 = bf(w[3]);
    }
    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = input(t);
        float y;
        if (a.hist) a.hist[at] = x;
        if (a.dyn) {
            const float* d = a.dyn + (static_cast<size_t>(t) * a.heads + hd) * kConvTaps;
            y = (w0 + d[0]) * x + (w1 + d[1]) * h2;
            y += (w2 + d[2]) * h1;
            y += (w3 + d[3]) * h0;
            y = (y + x) / 3.0f;
        } else {
            y = w0 * h0 + w1 * h1;
            y += w2 * h2;
            y += w3 * x;
            y = (y + x) / 2.2360679774997896f;
        }
        if (a.mode == 0) a.out[at] = tobf(y);
        else if (a.mode == 1) a.resid[at] = (a.base ? bf(a.base[at]) : 0.0f) + bfr(y);
        else a.out[at] = tobf(a.resid[at] + bfr(y));
        h0 = h1, h1 = h2, h2 = x;
    }
    if (r0 != 0) return;
    const bool last = t1 == end;  // else the stream's last three inputs, recomputed
    state[c] = last ? h0 : input(end - 3);
    state[C + c] = last ? h1 : input(end - 2);
    state[2 * C + c] = last ? h2 : input(end - 1);
}

// Prefill-only (rows >= 128) uint4 (8x BF16 / 2x float4) vectorized static-tap short convolution.
// Processes 128 rows per z-CTA (4x less 3-row halo recomputation than 32-row blocks) with 192 threads/CTA
// (576/192 = 3 exact CTAs across C=4608, 0-ULP bit-exact vs tf_ink2_conv, 0 B spills).
// Requires C % 8 == 0, parts == 1, dyn == nullptr, hist == nullptr, and 16B-aligned buffers.
extern "C" __global__ void __launch_bounds__(192) tf_ink2_conv_vec8(const ConvArgs a) {
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int C = a.C, r0 = blockIdx.z * 128;
    const int4 sg = a.segs ? a.segs[blockIdx.y] : make_int4(0, a.rows, 0, 0);
    if (c0 >= C || r0 >= sg.y) return;
    float* state = a.state + sg.z * a.state_stride;

    const auto load_f32x8 = [&](const float* p, float (&dst)[8]) {
        const float4 v0 = *reinterpret_cast<const float4*>(p);
        const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
    };
    const auto store_f32x8 = [&](float* p, const float (&src)[8]) {
        *reinterpret_cast<float4*>(p) = make_float4(src[0], src[1], src[2], src[3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(src[4], src[5], src[6], src[7]);
    };
    const auto load_bf16x8 = [&](const uint16_t* p, float (&dst)[8]) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    };
    const auto store_bf16x8 = [&](uint16_t* p, const float (&src)[8]) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(src[0], src[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(src[2], src[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(src[4], src[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(src[6], src[7]);
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        u.z = *reinterpret_cast<const uint32_t*>(&b2);
        u.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(p) = u;
    };
    const auto input8 = [&](int t, float (&dst)[8]) {
        const size_t at = static_cast<size_t>(t) * C + c0;
        if (a.x_bf16) {
            load_bf16x8(static_cast<const uint16_t*>(a.x) + at, dst);
        } else {
            load_f32x8(static_cast<const float*>(a.x) + at, dst);
        }
        if (a.round_in) {
#pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = bfr(dst[k]);
        }
    };

    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + 128), end = sg.x + sg.y;
    float h0[8], h1[8], h2[8];
    if (r0 == 0) {
        load_f32x8(state + c0, h0);
        load_f32x8(state + C + c0, h1);
        load_f32x8(state + 2 * C + c0, h2);
    } else {
        input8(t0 - 3, h0);
        input8(t0 - 2, h1);
        input8(t0 - 1, h2);
    }

    float w0[8], w1[8], w2[8], w3[8];
    const uint4* wp = reinterpret_cast<const uint4*>(a.w + static_cast<size_t>(c0) * kConvTaps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 u = __ldg(wp + k);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        w0[2 * k]     = p0.x; w1[2 * k]     = p0.y; w2[2 * k]     = p1.x; w3[2 * k]     = p1.y;
        w0[2 * k + 1] = p2.x; w1[2 * k + 1] = p2.y; w2[2 * k + 1] = p3.x; w3[2 * k + 1] = p3.y;
    }

    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c0;
        float x[8], y[8];
        input8(t, x);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = w0[k] * h0[k] + w1[k] * h1[k];
            v += w2[k] * h2[k];
            v += w3[k] * x[k];
            y[k] = (v + x[k]) / 2.2360679774997896f;
        }
        if (a.mode == 0) {
            store_bf16x8(a.out + at, y);
        } else if (a.mode == 1) {
            float out_r[8];
            if (a.base) {
                float bv[8];
                load_bf16x8(a.base + at, bv);
#pragma unroll
                for (int k = 0; k < 8; ++k) out_r[k] = bv[k] + bfr(y[k]);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) out_r[k] = 0.0f + bfr(y[k]);
            }
            store_f32x8(a.resid + at, out_r);
        } else {
            float rv[8], out_v[8];
            load_f32x8(a.resid + at, rv);
#pragma unroll
            for (int k = 0; k < 8; ++k) out_v[k] = rv[k] + bfr(y[k]);
            store_bf16x8(a.out + at, out_v);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            h0[k] = h1[k];
            h1[k] = h2[k];
            h2[k] = x[k];
        }
    }
    if (r0 != 0) return;
    if (t1 != end) {
        input8(end - 3, h0);
        input8(end - 2, h1);
        input8(end - 1, h2);
    }
    store_f32x8(state + c0, h0);
    store_f32x8(state + C + c0, h1);
    store_f32x8(state + 2 * C + c0, h2);
}

// Sequence-parallel uint4 static-tap short convolution args (matches ops.zig ConvSpArgs byte-for-byte).
// `x` holds [3 + rows][C] BF16 where rows [0..3) are the 0-RTT causal overlap halo and [3..3+rows) are owned rows.
struct ConvSpArgs {
    const uint16_t* x;
    float* state;
    const uint16_t* w;
    const uint16_t* base;
    float* resid;
    uint16_t* out;
    int C, rows, col0, cols, mode, read_state, write_state, pad;
};

// TP2/TP4 SP prefill uint4 static-tap short convolution over column range [col0, col0 + cols) and [0, rows),
// reading initial taps from `state` (rank 0, sl 0) or `x[0..3)` (0-RTT overlap halo), and writing final taps
// to `state` iff `write_state != 0` (last rank, sl == S - 1). 0-ULP bit-exact vs tf_ink2_conv_vec8, 0 B spills.
extern "C" __global__ void __launch_bounds__(192) tf_ink2_conv_vec8_sp(const ConvSpArgs a) {
    const int local_c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int C = a.C, r0 = blockIdx.z * 128;
    if (local_c >= a.cols || r0 >= a.rows) return;
    const int c0 = a.col0 + local_c;
    if (c0 >= C) return;

    const auto load_f32x8 = [&](const float* p, float (&dst)[8]) {
        const float4 v0 = *reinterpret_cast<const float4*>(p);
        const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
    };
    const auto store_f32x8 = [&](float* p, const float (&src)[8]) {
        *reinterpret_cast<float4*>(p) = make_float4(src[0], src[1], src[2], src[3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(src[4], src[5], src[6], src[7]);
    };
    const auto load_bf16x8 = [&](const uint16_t* p, float (&dst)[8]) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    };
    const auto store_bf16x8 = [&](uint16_t* p, const float (&src)[8]) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(src[0], src[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(src[2], src[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(src[4], src[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(src[6], src[7]);
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        u.z = *reinterpret_cast<const uint32_t*>(&b2);
        u.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(p) = u;
    };

    const int t0 = r0, t1 = min(a.rows, r0 + 128);
    float h0[8], h1[8], h2[8];
    if (r0 == 0 && a.read_state) {
        load_f32x8(a.state + c0, h0);
        load_f32x8(a.state + C + c0, h1);
        load_f32x8(a.state + 2 * C + c0, h2);
    } else {
        load_bf16x8(a.x + static_cast<size_t>(t0 + 0) * C + c0, h0);
        load_bf16x8(a.x + static_cast<size_t>(t0 + 1) * C + c0, h1);
        load_bf16x8(a.x + static_cast<size_t>(t0 + 2) * C + c0, h2);
    }

    float w0[8], w1[8], w2[8], w3[8];
    const uint4* wp = reinterpret_cast<const uint4*>(a.w + static_cast<size_t>(c0) * kConvTaps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 u = __ldg(wp + k);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        w0[2 * k]     = p0.x; w1[2 * k]     = p0.y; w2[2 * k]     = p1.x; w3[2 * k]     = p1.y;
        w0[2 * k + 1] = p2.x; w1[2 * k + 1] = p2.y; w2[2 * k + 1] = p3.x; w3[2 * k + 1] = p3.y;
    }

    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c0;
        float x[8], y[8];
        load_bf16x8(a.x + static_cast<size_t>(t + 3) * C + c0, x);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = w0[k] * h0[k] + w1[k] * h1[k];
            v += w2[k] * h2[k];
            v += w3[k] * x[k];
            y[k] = (v + x[k]) / 2.2360679774997896f;
        }
        if (a.mode == 1) {
            float out_r[8];
            if (a.base) {
                float bv[8];
                load_bf16x8(a.base + at, bv);
#pragma unroll
                for (int k = 0; k < 8; ++k) out_r[k] = bv[k] + bfr(y[k]);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) out_r[k] = 0.0f + bfr(y[k]);
            }
            store_f32x8(a.resid + at, out_r);
        } else {
            float rv[8], out_v[8];
            load_f32x8(a.resid + at, rv);
#pragma unroll
            for (int k = 0; k < 8; ++k) out_v[k] = rv[k] + bfr(y[k]);
            store_bf16x8(a.out + at, out_v);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            h0[k] = h1[k];
            h1[k] = h2[k];
            h2[k] = x[k];
        }
    }
    if (r0 != 0 || !a.write_state) return;
    if (t1 != a.rows) {
        load_bf16x8(a.x + static_cast<size_t>(a.rows + 0) * C + c0, h0);
        load_bf16x8(a.x + static_cast<size_t>(a.rows + 1) * C + c0, h1);
        load_bf16x8(a.x + static_cast<size_t>(a.rows + 2) * C + c0, h2);
    }
    store_f32x8(a.state + c0, h0);
    store_f32x8(a.state + C + c0, h1);
    store_f32x8(a.state + 2 * C + c0, h2);
}

// A conv site of every slot: slot 0's state, its C, and byte offsets of its rows in a hist and in a slot's backup.
struct RewindSite {
    float* state;
    long long hist, backup;
    int C, pad;
};

// A window keeps its first n rows: each site's state becomes the last 3 of (backup's 3 inputs, rows' inputs from hist).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_conv_rewind(const RewindSite* __restrict__ sites, const char* backup,
                                                                      const char* hist, int slot, int row0, int n) {
    const RewindSite s = sites[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= s.C) return;
    const int C = s.C;
    const float* b = reinterpret_cast<const float*>(backup + s.backup);
    const float* x = reinterpret_cast<const float*>(hist + s.hist) + static_cast<size_t>(row0) * C;
    float* st = s.state + static_cast<size_t>(slot) * 3 * C;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = n - 3 + k;
        st[k * C + c] = i < 0 ? b[(3 + i) * C + c] : x[static_cast<size_t>(i) * C + c];
    }
}

// The final logit softcap in place: x = tanh(x / cap) * cap.
extern "C" __global__ void tf_ink2_softcap(float* __restrict__ x, long long n, float cap) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

namespace ink2o {

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

}  // namespace ink2o

// Each row's greedy pick over its first n fp32 columns: the largest value, the lowest id among equals, plus base.
extern "C" __global__ void __launch_bounds__(1024) tf_ink2_top1(const float* __restrict__ x, long long stride, int n,
                                                                int base, float* __restrict__ val, int* __restrict__ id) {
    using namespace ink2o;
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* r = x + static_cast<size_t>(blockIdx.x) * stride;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (better(r[i], i, bv, bi)) {
            bv = r[i];
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = blockDim.x >> 5;
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        val[blockIdx.x] = bv;
        id[blockIdx.x] = (bi == 0x7fffffff ? 0 : bi) + base;
    }
}

namespace ink2r {

// sample.cu's keys, unchanged: a draft raced with them lands on the token a keyed draw at that position would take
__device__ __forceinline__ unsigned long long mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float race_uniform(unsigned long long seed, unsigned pos, unsigned id) {
    unsigned long long x = mix(seed + 0x9E3779B97F4A7C15ull);
    x = mix(x ^ (static_cast<unsigned long long>(pos) * 0xD1B54A32D192ED03ull));
    x = mix(x ^ static_cast<unsigned long long>(id));
    const float u = (static_cast<float>(static_cast<unsigned>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(u, __uint_as_float(0x3F7FFFFFu));
}

}  // namespace ink2r

// One fp32 row's Gumbel race at `pos` under sample.cu's keys (ids base + i): the best score and its id.
extern "C" __global__ void __launch_bounds__(1024) tf_ink2_race1(const float* __restrict__ x, int n, int base,
                                                                 unsigned long long seed, float inv_t, unsigned pos,
                                                                 float* __restrict__ val, int* __restrict__ id) {
    using namespace ink2o;
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = bfr(x[i]) * inv_t - logf(-logf(ink2r::race_uniform(seed, pos, static_cast<unsigned>(base + i))));
        if (better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    bv = lane < static_cast<int>(blockDim.x >> 5) ? sv[lane] : -INFINITY;
    bi = lane < static_cast<int>(blockDim.x >> 5) ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        val[0] = bv;
        id[0] = (bi == 0x7fffffff ? 0 : bi) + base;
    }
}

// fp32 logits rows into bf16 whole rows at column col0: the first n columns rounded, the rest of `width` -inf.
extern "C" __global__ void tf_ink2_tobf(const float* __restrict__ x, long long stride, int n, uint16_t* __restrict__ out,
                                        long long out_stride, long long col0, int width) {
    using namespace ink2o;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t row = blockIdx.y;
    out[row * out_stride + col0 + i] = i < n ? tobf(x[row * stride + i]) : static_cast<uint16_t>(0xff80u);
}

// A link step's words (header and ids) written to the device buffer every rank broadcasts from.
struct Ink2Words {
    unsigned w[96];
};

extern "C" __global__ void tf_ink2_put_words(unsigned* __restrict__ dst, int n, const Ink2Words words) {
    const int i = threadIdx.x;
    if (i < n) dst[i] = words.w[i];
}

// Ordered prompt exchange (TF_INKLING2_ORDERED_EXCHANGE): a site's fp32 partials [rows][C] meet as one fp32
// reduce-scatter over `world` column slices, a bf16 round at each slice's owner and a bf16 all-gather. The owner adds
// the ranks' slices in rank order 0, 1, ... and rounds once, the bits tf_ink2_conv's input() makes with round_in = 1.
// Columns move 4 (fp32) or 8 (bf16) at a time: the slice width is a multiple of 8 (ops.zig checks).

// fp32 [rows][C] into [world][rows][C / world]: slice p holds columns p * sc .. p * sc + sc - 1 of every row.
extern "C" __global__ void tf_ink2_split_cols_f32(const float4* __restrict__ x, float4* __restrict__ out, int rows,
                                                  int C, int world) {
    const int sc4 = C / world / 4, c4 = C / 4;
    const long long total = static_cast<long long>(rows) * c4;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long row = i / c4;
        const int col = static_cast<int>(i - row * c4), p = col / sc4, j = col - p * sc4;
        out[(static_cast<long long>(p) * rows + row) * sc4 + j] = x[i];
    }
}

// `parts` fp32 slices (`stride` elements apart) added in rank order, rounded to bf16: `count` elements.
extern "C" __global__ void tf_ink2_sum_round_bf16(const float4* __restrict__ x, uint2* __restrict__ out,
                                                  long long stride4, int parts, long long count4) {
    using namespace ink2o;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < count4;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        float4 s = x[i];
        for (int r = 1; r < parts; ++r) {
            const float4 v = x[i + r * stride4];
            s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
        }
        out[i] = make_uint2(static_cast<uint32_t>(tobf(s.x)) | static_cast<uint32_t>(tobf(s.y)) << 16,
                            static_cast<uint32_t>(tobf(s.z)) | static_cast<uint32_t>(tobf(s.w)) << 16);
    }
}

// bf16 [world][rows][C / world] back into [rows][C] (tf_ink2_split_cols_f32's inverse).
extern "C" __global__ void tf_ink2_join_cols_bf16(const uint4* __restrict__ x, uint4* __restrict__ out, int rows, int C,
                                                  int world) {
    const int sc8 = C / world / 8, c8 = C / 8;
    const long long total = static_cast<long long>(rows) * c8;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long row = i / c8;
        const int col = static_cast<int>(i - row * c8), p = col / sc8, j = col - p * sc8;
        out[i] = x[(static_cast<long long>(p) * rows + row) * sc8 + j];
    }
}

// TF_INKLING2_L2_PREFETCH (default 0): `bytes` of a static weight at `p` into L2, from the side stream while the main
// stream's grids wait on attention and the exchanges (the next layer's q projection, ops.zig l2Prefetch). Bulk L2
// prefetches of 16 KiB a thread from sm_90 (cp.async.bulk.prefetch.L2, the copy engine's; no registers, no shared
// memory), line prefetches below. Hints only: nothing is written, so the bits of every kernel stay as they are.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_l2_prefetch(const char* __restrict__ p, long long bytes) {
    constexpr long long kChunk = 16384;
    const long long step = static_cast<long long>(gridDim.x) * blockDim.x * kChunk;
    for (long long at = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) * kChunk; at < bytes; at += step) {
        const long long left = bytes - at;
#if __CUDA_ARCH__ >= 900
        const unsigned n = static_cast<unsigned>(left < kChunk ? left : kChunk) & ~15u;  // 16-byte multiples
        if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p + at), "r"(n) : "memory");
#else
        for (long long o = 0; o < left && o < kChunk; o += 128) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p + at + o));
#endif
    }
}

// TF_INKLING2_MIX_PRE: a completed block's mix inputs once, when the block is made. A finished block never changes, so
// each row's reciprocal RMS and its dots with every later mix query (the boundary layer's MLP mix, each later layer's
// attention and MLP mixes, the final mix) are made here, eight rows a 512-thread block, each query read once for them.
// Thread t takes columns t, t + 512, ... as tf_ink2_mix_rows does; each sum runs over them in order (fmul then fadd
// under --fmad=false) and then through blockSums, so every value has tf_ink2_mix_rows's bits. out: fp32
// [rows][1 + nqs]: rr, then each query's pre-softmax score (dot / sqrt(C)). qs: nqs pointers to fp32 [C] queries.
constexpr int kPreRows = 8, kPreBatch = 2;
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_pre(const uint16_t* __restrict__ blk,
                                                                 const float* const* __restrict__ qs, int nqs,
                                                                 int rows, int C, float* __restrict__ out) {
    __shared__ float sh[32 * kPreRows * kPreBatch];
    const int r0 = blockIdx.x * kPreRows, t = threadIdx.x;
    float nrm[kPreRows][kMixCache];
    float ss[kPreRows];
#pragma unroll
    for (int r = 0; r < kPreRows; ++r) {
        ss[r] = 0.0f;
#pragma unroll
        for (int k = 0; k < kMixCache; ++k) {
            const int c = t + 512 * k;
            float x = 0.0f;
            if (c < C && r0 + r < rows) x = bf(blk[static_cast<size_t>(r0 + r) * C + c]);
            nrm[r][k] = x;
            if (c < C) ss[r] += x * x;
        }
    }
    blockSums<kPreRows>(ss, sh);
    const size_t stride = 1 + static_cast<size_t>(nqs);
#pragma unroll
    for (int r = 0; r < kPreRows; ++r) {
        const float rr = rsqrtf(ss[r] / C + 1e-6f);
        if (t == 0 && r0 + r < rows) out[(r0 + r) * stride] = rr;
#pragma unroll
        for (int k = 0; k < kMixCache; ++k) nrm[r][k] = nrm[r][k] * rr;
    }
    const float inv = rsqrtf(static_cast<float>(C));
    for (int q0 = 0; q0 < nqs; q0 += kPreBatch) {
        float d[kPreRows * kPreBatch];
#pragma unroll
        for (int i = 0; i < kPreRows * kPreBatch; ++i) d[i] = 0.0f;
#pragma unroll
        for (int b = 0; b < kPreBatch; ++b) {
            if (q0 + b >= nqs) break;
            const float* qv = qs[q0 + b];
#pragma unroll
            for (int k = 0; k < kMixCache; ++k) {
                const int c = t + 512 * k;
                if (c >= C) break;
                const float v = qv[c];
#pragma unroll
                for (int r = 0; r < kPreRows; ++r) d[b * kPreRows + r] += v * nrm[r][k];
            }
        }
        blockSums<kPreRows * kPreBatch>(d, sh);
        if (t == 0)
#pragma unroll
            for (int b = 0; b < kPreBatch; ++b)
#pragma unroll
                for (int r = 0; r < kPreRows; ++r)
                    if (q0 + b < nqs && r0 + r < rows) out[(r0 + r) * stride + 1 + q0 + b] = d[b * kPreRows + r] * inv;
    }
}

// Where tf_ink2_mix_rows_pre finds completed block j's rr and scores: p[j] + row * stride[j], rr at 0, query q's score
// at 1 + slot[j] + q.
struct MixPre {
    const float* p[kMaxBlocks];
    int stride[kMaxBlocks];
    int slot[kMaxBlocks];
};

// tf_ink2_mix_rows with completed blocks' rr and scores from tf_ink2_mix_pre (TF_INKLING2_MIX_PRE): passes 1 and 2
// run for the partial alone. The same values in the same order, so the same bits.
// pre: device memory (a by-value MixPre indexed by j would copy the parameters, MixArgs too, into a local frame).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_rows_pre(const MixArgs a, const MixPre* __restrict__ pre) {
    __shared__ float sh[32 * (1 + kMaxQueries)];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1;
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                              : static_cast<const float*>(a.partial)[row * C + c];
    };
    if (a.query) {
        if (threadIdx.x < a.n_blocks * (1 + kMaxQueries)) {
            const int j = threadIdx.x / (1 + kMaxQueries), q = threadIdx.x % (1 + kMaxQueries);
            const float* pj = pre->p[j] + row * pre->stride[j];
            if (q == 0) rr[j] = pj[0];
            else if (q <= a.nq) wts[q - 1][j] = pj[1 + pre->slot[j] + q - 1];
        }
        {
            const int j = a.n_blocks;
            float ss[1] = {0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) { const float x = entry(j, c); ss[0] += x * x; }
            blockSums<1>(ss, sh); if (threadIdx.x == 0) rr[j] = rsqrtf(ss[0] / C + 1e-6f);
        }
        __syncthreads();
        {
            const int j = a.n_blocks;
            float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) {
                const float normalized = entry(j, c) * rr[j]; for (int q = 0; q < a.nq; ++q)
                    dots[q] += a.query[static_cast<size_t>(q) * C + c] * normalized;
            }
            blockSums<kMaxQueries>(dots, sh);
            if (threadIdx.x == 0) for (int q = 0; q < a.nq; ++q) wts[q][j] = dots[q] * rsqrtf(static_cast<float>(C));
        }
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) t += expf(l[j] - m);
            for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / t;
        }
        __syncthreads();
    }
    for (int q = 0; q < a.nq; ++q) {
        float s[1] = {0.0f};
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float h = 0.0f;
            if (a.query)
                for (int j = 0; j < n; ++j) h += wts[q][j] * (entry(j, c) * rr[j]);
            else
                h = entry(a.n_blocks, c);
            s[0] += h * h;
        }
        blockSums<1>(s, sh);
        const float r = rsqrtf(s[0] / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float h = 0.0f;
            if (a.query)
                for (int j = 0; j < n; ++j) h += wts[q][j] * (entry(j, c) * rr[j]);
            else
                h = entry(a.n_blocks, c);
            o[c] = tobf(bf(a.norm[q][c]) * (h * r));
        }
    }
}

// TF_INKLING2_Q8_FIXED: the head-sized launches (r8_c2, r16_c2) with the live rows fixed, 5..8 and 9..16 rows in one
// block row: tf_ink2_q8dot_r8_c2's and _r16_c2's bits (q8Rows' sums do not depend on R, NC, RF or the grid). GB10, a
// TP=2 head (100,512 x 4,608): 7 rows 3.53 -> 2.01 ms, 16 rows 5.37 -> 2.23 ms. Defined last.
#define TF_INK2_Q8_FIXED(R_, RF_)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8dot_r##R_##_c2_f##RF_(const uint16_t* x,             \
        const int8_t* __restrict__ W, const float* __restrict__ scale, void* __restrict__ out, int rows, int J, int C, \
        int out_bf16, int act) {                                                                                       \
        q8Rows<R_, 2, RF_>(x, W, scale, out, rows, J, C, out_bf16, act, blockIdx.x, blockIdx.y);                      \
    }
TF_INK2_Q8_FIXED(8, 5)
TF_INK2_Q8_FIXED(8, 6)
TF_INK2_Q8_FIXED(8, 7)
TF_INK2_Q8_FIXED(8, 8)
TF_INK2_Q8_FIXED(16, 9)
TF_INK2_Q8_FIXED(16, 10)
TF_INK2_Q8_FIXED(16, 11)
TF_INK2_Q8_FIXED(16, 12)
TF_INK2_Q8_FIXED(16, 13)
TF_INK2_Q8_FIXED(16, 14)
TF_INK2_Q8_FIXED(16, 15)
TF_INK2_Q8_FIXED(16, 16)
#undef TF_INK2_Q8_FIXED

// TF_INKLING2_Q8_DENSE_X: tf_ink2_q8dot_r4_c2 with every full block row (4 live rows) on the fixed-count body and a
// partial last block row on the run-time one (a block-uniform choice): tf_ink2_q8dot_r4_c2's bits. Defined last.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8dot_r4_c2_x(const uint16_t* x, const int8_t* __restrict__ W,
        const float* __restrict__ scale, void* __restrict__ out, int rows, int J, int C, int out_bf16, int act) {
    if (rows - static_cast<int>(blockIdx.y) * 4 >= 4) {
        q8Rows<4, 2, 4>(x, W, scale, out, rows, J, C, out_bf16, act, blockIdx.x, blockIdx.y);
    } else {
        q8Rows<4, 2>(x, W, scale, out, rows, J, C, out_bf16, act, blockIdx.x, blockIdx.y);
    }
}

// TF_INKLING2_MIX_CL_FIXED: tf_ink2_mix_cl at C = 4608 (Inkling 2 Small's hidden size) with each thread's nine columns
// a compile-time count: the same loads, sums, cluster trees and outputs in the same order, so tf_ink2_mix_cl's bits.
// tools/mix_cluster (GB10): 216 of 216 C = 4608 shapes bit-equal to tf_ink2_mix; 1.21x over the shape set. Defined last.
extern "C" __global__ void TF_INK2_MIX_CL_DIMS __launch_bounds__(kMixClT) tf_ink2_mix_cl_c4608(const MixArgs a) {
#if __CUDA_ARCH__ < 900
    __trap();
#else
    tf_pdl::enter();
    auto cl = cooperative_groups::this_cluster();
    cl.barrier_arrive();  // waited before the first remote write: every CTA of the cluster has started by then
    constexpr int kN = kMaxBlocks + 1;
    __shared__ float sx[kN][kMixCache][kMixClT];           // source j's column t + 512 k (j = n_blocks: the partial)
    __shared__ float sq[kMaxQueries][kMixCache][kMixClT];  // query q's column; then the mixed row h
    __shared__ float p_ss[kN][16], p_v[kN * kMaxQueries][16], p_s[kMaxQueries][16];
    __shared__ float rr[kN], wts[kMaxQueries][kN];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1, nq = a.nq, tid = threadIdx.x;
    const int t = static_cast<int>(cl.block_rank()) * kMixClT + tid, w = t >> 5;
    constexpr int K = 9;  // C = 4608: every thread's nine columns t + 512 k
    for (int j = 0; j < n; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const size_t at = row * C + t + k * 512;
            sx[j][k][tid] = j < a.n_blocks ? bf(a.blocks[j][at])
                            : a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[at])
                                             : static_cast<const float*>(a.partial)[at];
        }
    for (int q = 0; q < nq; ++q)
#pragma unroll
        for (int k = 0; k < K; ++k) sq[q][k][tid] = a.query[static_cast<size_t>(q) * C + t + k * 512];
    cl.barrier_wait();
    for (int j = 0; j < n; ++j) {  // each thread's own shared columns: no barrier before reading them
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) ss += sx[j][k][tid] * sx[j][k][tid];
        clusterPut(ss, p_ss[j], cl, w);
    }
    cl.sync();
    if (tid < 32)  // warp 0 takes each total's tree in turn
        for (int j = 0; j < n; ++j) {
            const float ss = clusterTotal(p_ss[j]);
            if (tid == 0) rr[j] = rsqrtf(ss / C + 1e-6f);
        }
    __syncthreads();
    for (int j = 0; j < n; ++j)
        for (int q = 0; q < nq; ++q) {
            float v = 0.0f;
    #pragma unroll
        for (int k = 0; k < K; ++k) {
                const float normalized = sx[j][k][tid] * rr[j];
                v += sq[q][k][tid] * normalized;
            }
            clusterPut(v, p_v[j * kMaxQueries + q], cl, w);
        }
    cl.sync();
    if (tid < 32)
        for (int j = 0; j < n; ++j)
            for (int q = 0; q < nq; ++q) {
                const float v = clusterTotal(p_v[j * kMaxQueries + q]);
                if (tid == 0) wts[q][j] = v * rsqrtf(static_cast<float>(C));
            }
    __syncthreads();
    if (tid < nq) {
        float* l = wts[tid];
        float m = -INFINITY, tt = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) tt += expf(l[j] - m);
        for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / tt;
    }
    __syncthreads();
    for (int q = 0; q < nq; ++q) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            float h = 0.0f;
            for (int j = 0; j < n; ++j) h += wts[q][j] * (sx[j][k][tid] * rr[j]);
            s += h * h;
            sq[q][k][tid] = h;  // this thread's own query column, read above: now its mixed value
        }
        clusterPut(s, p_s[q], cl, w);
    }
    cl.sync();
    for (int q = 0; q < nq; ++q) {
        const float r = rsqrtf(clusterTotal(p_s[q]) / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int c = t + k * 512;
            o[c] = tobf(bf(a.norm[q][c]) * (sq[q][k][tid] * r));
        }
    }
#endif
}

// Opt-in TF_INKLING2_MIX_CL_V2=1 (default OFF): 2-sync 8-CTA x 96-thread uint4-vectorized AttnRes mix for C = 4608,
// templated on NQ in {1, 3} so qv/h stay 100% in registers (0 B stack frame, 0 B spills) with W1B-1 if (act) guards.
template <int NQ>
__device__ __forceinline__ void mixClC4608V2Body(const MixArgs a) {
#if __CUDA_ARCH__ < 900
    __trap();
#else
    tf_pdl::enter();
    auto cl = cooperative_groups::this_cluster();
    cl.barrier_arrive();
    constexpr int kN = kMaxBlocks + 1;
    __shared__ uint4 sx_u4[kN][72];
    __shared__ float p_all[kN * (1 + NQ)][24];
    __shared__ float p_s[NQ][24];
    __shared__ float wts_r[NQ][kN];
    __shared__ float rr_s[kN];

    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1, tid = threadIdx.x;
    const int br = static_cast<int>(cl.block_rank());
    const int c0 = (br * 72 + tid) * 8;
    const int w_global = br * 3 + (tid >> 5);
    const int lane = tid & 31;
    const bool act = tid < 72;

    float qv[NQ][8];
    if (act) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float4* qp = reinterpret_cast<const float4*>(a.query + static_cast<size_t>(q) * 4608 + c0);
            const float4 q0 = __ldg(qp), q1 = __ldg(qp + 1);
            qv[q][0] = q0.x; qv[q][1] = q0.y; qv[q][2] = q0.z; qv[q][3] = q0.w;
            qv[q][4] = q1.x; qv[q][5] = q1.y; qv[q][6] = q1.z; qv[q][7] = q1.w;
        }
    }
    cl.barrier_wait();

    float part_f[8];
    for (int j = 0; j < n; ++j) {
        float x[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (act) {
            if (j < a.n_blocks) {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * 4608 + c0));
                sx_u4[j][tid] = u;
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
                x[4] = f2.x; x[5] = f2.y; x[6] = f3.x; x[7] = f3.y;
            } else if (a.partial_bf16) {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * 4608 + c0));
                sx_u4[j][tid] = u;
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
                x[4] = f2.x; x[5] = f2.y; x[6] = f3.x; x[7] = f3.y;
            } else {
                const float4* pp = reinterpret_cast<const float4*>(static_cast<const float*>(a.partial) + row * 4608 + c0);
                const float4 p0 = __ldg(pp), p1 = __ldg(pp + 1);
                x[0] = p0.x; x[1] = p0.y; x[2] = p0.z; x[3] = p0.w;
                x[4] = p1.x; x[5] = p1.y; x[6] = p1.z; x[7] = p1.w;
#pragma unroll
                for (int k = 0; k < 8; ++k) part_f[k] = x[k];
            }
        }
        float ss = 0.0f;
        if (act) {
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = fmaf(x[k], x[k], ss);
        }
        ss = warpSum(ss);
        if (lane == 0) cl.map_shared_rank(p_all[j * (1 + NQ)], 0)[w_global] = ss;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d = 0.0f;
            if (act) {
#pragma unroll
                for (int k = 0; k < 8; ++k) d = fmaf(qv[q][k], x[k], d);
            }
            d = warpSum(d);
            if (lane == 0) cl.map_shared_rank(p_all[j * (1 + NQ) + 1 + q], 0)[w_global] = d;
        }
    }
    cl.sync();

    const int warp_local = tid >> 5;
    for (int j = warp_local; j < n; j += 3) {
        const float* ps = cl.map_shared_rank(p_all[j * (1 + NQ)], 0);
        const float ss = warpSum(lane < 24 ? ps[lane] : 0.0f);
        const float r = rsqrtf(ss / 4608.0f + 1e-6f);
        if (lane == 0) rr_s[j] = r;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float* pd = cl.map_shared_rank(p_all[j * (1 + NQ) + 1 + q], 0);
            const float d = warpSum(lane < 24 ? pd[lane] : 0.0f);
            if (lane == 0) wts_r[q][j] = (d * r) * rsqrtf(4608.0f);
        }
    }
    __syncthreads();
    if (tid < NQ) {
        float* l = wts_r[tid];
        float m = -INFINITY, tt = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) tt += expf(l[j] - m);
        for (int j = 0; j < n; ++j) l[j] = (expf(l[j] - m) / tt) * rr_s[j];
    }
    __syncthreads();

    float h[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int k = 0; k < 8; ++k) h[q][k] = 0.0f;

    if (act) {
        for (int j = 0; j < n; ++j) {
            float x[8];
            if (j < a.n_blocks || a.partial_bf16) {
                const uint4 u = sx_u4[j][tid];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
                x[4] = f2.x; x[5] = f2.y; x[6] = f3.x; x[7] = f3.y;
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) x[k] = part_f[k];
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float wt = wts_r[q][j];
#pragma unroll
                for (int k = 0; k < 8; ++k) h[q][k] = fmaf(wt, x[k], h[q][k]);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float s = 0.0f;
        if (act) {
#pragma unroll
            for (int k = 0; k < 8; ++k) s = fmaf(h[q][k], h[q][k], s);
        }
        s = warpSum(s);
        if (lane == 0) cl.map_shared_rank(p_s[q], 0)[w_global] = s;
    }
    cl.sync();

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float* ps = cl.map_shared_rank(p_s[q], 0);
        const float s = warpSum(lane < 24 ? ps[lane] : 0.0f);
        if (act) {
            const float r = rsqrtf(s / 4608.0f + a.eps);
            const uint4 nu = __ldg(reinterpret_cast<const uint4*>(a.norm[q] + c0));
            const float2 n0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu.x));
            const float2 n1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu.y));
            const float2 n2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu.z));
            const float2 n3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nu.w));
            uint4 outv;
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(n0.x * (h[q][0] * r), n0.y * (h[q][1] * r));
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(n1.x * (h[q][2] * r), n1.y * (h[q][3] * r));
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(n2.x * (h[q][4] * r), n2.y * (h[q][5] * r));
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(n3.x * (h[q][6] * r), n3.y * (h[q][7] * r));
            outv.x = *reinterpret_cast<const uint32_t*>(&o0);
            outv.y = *reinterpret_cast<const uint32_t*>(&o1);
            outv.z = *reinterpret_cast<const uint32_t*>(&o2);
            outv.w = *reinterpret_cast<const uint32_t*>(&o3);
            *reinterpret_cast<uint4*>(a.out + (static_cast<size_t>(q) * a.rows + row) * 4608 + c0) = outv;
        }
    }
    cl.sync();
#endif
}

extern "C" __global__ void TF_INK2_MIX_CL_DIMS __launch_bounds__(96) tf_ink2_mix_cl_c4608_v2_q1(const MixArgs a) {
    mixClC4608V2Body<1>(a);
}

extern "C" __global__ void TF_INK2_MIX_CL_DIMS __launch_bounds__(96) tf_ink2_mix_cl_c4608_v2_q3(const MixArgs a) {
    mixClC4608V2Body<3>(a);
}

// TF_INKLING2_MIX_PRE_C: tf_ink2_mix_rows_pre at C = 4608 (512 threads, nine columns a thread) with each column's blend
// kept in registers between the sum of squares and the output: the same h values and sums, half the source reads.
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_rows_pre_c(const MixArgs a, const MixPre* __restrict__ pre) {
    __shared__ float sh[32 * (1 + kMaxQueries)];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1;
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                              : static_cast<const float*>(a.partial)[row * C + c];
    };
    if (a.query) {
        if (threadIdx.x < a.n_blocks * (1 + kMaxQueries)) {
            const int j = threadIdx.x / (1 + kMaxQueries), q = threadIdx.x % (1 + kMaxQueries);
            const float* pj = pre->p[j] + row * pre->stride[j];
            if (q == 0) rr[j] = pj[0];
            else if (q <= a.nq) wts[q - 1][j] = pj[1 + pre->slot[j] + q - 1];
        }
        {
            const int j = a.n_blocks;
            float ss[1] = {0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) { const float x = entry(j, c); ss[0] += x * x; }
            blockSums<1>(ss, sh); if (threadIdx.x == 0) rr[j] = rsqrtf(ss[0] / C + 1e-6f);
        }
        __syncthreads();
        {
            const int j = a.n_blocks;
            float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) {
                const float normalized = entry(j, c) * rr[j]; for (int q = 0; q < a.nq; ++q)
                    dots[q] += a.query[static_cast<size_t>(q) * C + c] * normalized;
            }
            blockSums<kMaxQueries>(dots, sh);
            if (threadIdx.x == 0) for (int q = 0; q < a.nq; ++q) wts[q][j] = dots[q] * rsqrtf(static_cast<float>(C));
        }
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) t += expf(l[j] - m);
            for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / t;
        }
        __syncthreads();
    }
    // C = 4608 at 512 threads: nine columns a thread, each blend kept for the output pass (the same h, the same sums)
    constexpr int kK = 9;
    for (int q = 0; q < a.nq; ++q) {
        float s[1] = {0.0f};
        float hk[kK];
#pragma unroll
        for (int k = 0; k < kK; ++k) {
            const int c = threadIdx.x + k * 512;
            float h = 0.0f;
            if (a.query)
                for (int j = 0; j < n; ++j) h += wts[q][j] * (entry(j, c) * rr[j]);
            else
                h = entry(a.n_blocks, c);
            s[0] += h * h;
            hk[k] = h;
        }
        blockSums<1>(s, sh);
        const float r = rsqrtf(s[0] / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < kK; ++k) {
            const int c = threadIdx.x + k * 512;
            o[c] = tobf(bf(a.norm[q][c]) * (hk[k] * r));
        }
    }
}

// TF_INKLING2_Q8_TC: single-pass Tensor Core int8-group GEMM for 1..16 rows (m16n8k16 BF16 MMA, 8 K-split warps x
// 16 output columns a block, warp-local smem staging for coalesced 128-bit weight loads, 0 shuffles). Reads each weight
// once for all 1..16 rows (~225-237 GB/s flat on GB10). Dependent launch (tf_pdl::enter()).
namespace {
__device__ __forceinline__ uint32_t q8_i8x2_bf16x2(uint32_t pair) {
    const float f0 = static_cast<float>(static_cast<int8_t>(pair & 0xffu));
    const float f1 = static_cast<float>(static_cast<int8_t>((pair >> 8) & 0xffu));
#if __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
#else
    return static_cast<uint32_t>(tobf(f0)) | (static_cast<uint32_t>(tobf(f1)) << 16);
#endif
}

__device__ __forceinline__ void q8_mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

template <int MT>
union Q8TcSmem {
    uint32_t wsh[8][8][36];
    float red[8][MT * 16][16];
};

template <>
union Q8TcSmem<2> {
    uint32_t wsh[8][8][36];
    uint32_t wsh2[2][8][8][36];  // 18,432 B: holds both NT=2 weight tiles for 4-subpass split-kt q8_tc_m2
    float red[8][32][16];        // 16,384 B
};

template <bool OUT_BF16, bool CAP = false, bool TOP1 = false, int MT = 1>
__device__ __forceinline__ void q8TcCore(const uint16_t* __restrict__ x, const int8_t* __restrict__ W,
                                         const float* __restrict__ scale, void* __restrict__ out,
                                         int rows, int J, int C, int c0, Q8TcSmem<MT>& sh,
                                         float cap = 0.0f, int real = 0, uint32_t base = 0u,
                                         uint32_t* __restrict__ part_ids = nullptr, int n_blocks = 0,
                                         const uint32_t* __restrict__ cert_ok = nullptr) {
    constexpr int WK = 8, NT = 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int ng = C >> 7;
    const uint16_t* xr0[MT];
    const uint16_t* xr1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        xr0[m] = (m * 16 + g < rows) ? x + static_cast<size_t>(m * 16 + g) * C : nullptr;
        xr1[m] = (m * 16 + g + 8 < rows) ? x + static_cast<size_t>(m * 16 + g + 8) * C : nullptr;
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i) acc[m][i][0] = acc[m][i][1] = acc[m][i][2] = acc[m][i][3] = 0.0f;

    for (int grp = warp; grp < ng; grp += WK) {
        const int kb = grp * 128;
        if constexpr (MT == 2) {
            float s0[NT], s1[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const int col = c0 + i * 8 + g;
                const bool ok = col < J;
                const int8_t* wp = ok ? W + static_cast<size_t>(col) * C + kb : nullptr;
                const float s = ok ? __ldg(scale + static_cast<size_t>(col) * ng + grp) : 0.0f;
                const uint4 u0 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 u1 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + 64 + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
                uint4* dst = reinterpret_cast<uint4*>(sh.wsh2[i][warp][g]);
                dst[t] = u0;
                dst[4 + t] = u1;
                s0[i] = __shfl_sync(0xffffffffu, s, (2 * t) << 2);
                s1[i] = __shfl_sync(0xffffffffu, s, (2 * t + 1) << 2);
            }
            __syncwarp();
            float f[MT][NT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int i = 0; i < NT; ++i) f[m][i][0] = f[m][i][1] = f[m][i][2] = f[m][i][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[MT][2][4];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
#pragma unroll
                    for (int dk = 0; dk < 2; ++dk) {
                        const int kt = ks * 2 + dk;
                        const int o0 = kb + kt * 16 + 2 * t;
                        a[m][dk][0] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0) : 0u;
                        a[m][dk][1] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0) : 0u;
                        a[m][dk][2] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0 + 8) : 0u;
                        a[m][dk][3] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0 + 8) : 0u;
                    }
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const uint16_t* row16 = reinterpret_cast<const uint16_t*>(sh.wsh2[i][warp][g]);
#pragma unroll
                    for (int dk = 0; dk < 2; ++dk) {
                        const int kt = ks * 2 + dk;
                        const uint32_t p0 = row16[kt * 8 + t];
                        const uint32_t p1 = row16[kt * 8 + 4 + t];
                        const uint32_t b0 = q8_i8x2_bf16x2(p0);
                        const uint32_t b1 = q8_i8x2_bf16x2(p1);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            q8_mma16816(f[m][i], a[m][dk][0], a[m][dk][1], a[m][dk][2], a[m][dk][3], b0, b1);
                        }
                    }
                }
            }
            __syncwarp();
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    acc[m][i][0] += f[m][i][0] * s0[i];
                    acc[m][i][1] += f[m][i][1] * s1[i];
                    acc[m][i][2] += f[m][i][2] * s0[i];
                    acc[m][i][3] += f[m][i][3] * s1[i];
                }
        } else {
            uint32_t a[MT][8][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int o0 = kb + kt * 16 + 2 * t;
                    a[m][kt][0] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0) : 0u;
                    a[m][kt][1] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0) : 0u;
                    a[m][kt][2] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0 + 8) : 0u;
                    a[m][kt][3] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0 + 8) : 0u;
                }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const int col = c0 + i * 8 + g;
                const bool ok = col < J;
                const int8_t* wp = ok ? W + static_cast<size_t>(col) * C + kb : nullptr;
                const float s = ok ? __ldg(scale + static_cast<size_t>(col) * ng + grp) : 0.0f;
                const uint4 u0 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 u1 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + 64 + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
                uint4* dst = reinterpret_cast<uint4*>(sh.wsh[warp][g]);
                dst[t] = u0;
                dst[4 + t] = u1;
                __syncwarp();
                const uint16_t* row16 = reinterpret_cast<const uint16_t*>(sh.wsh[warp][g]);
                float f[MT][4];
#pragma unroll
                for (int m = 0; m < MT; ++m) f[m][0] = f[m][1] = f[m][2] = f[m][3] = 0.0f;
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const uint32_t p0 = row16[kt * 8 + t];
                    const uint32_t p1 = row16[kt * 8 + 4 + t];
                    const uint32_t b0 = q8_i8x2_bf16x2(p0);
                    const uint32_t b1 = q8_i8x2_bf16x2(p1);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        q8_mma16816(f[m], a[m][kt][0], a[m][kt][1], a[m][kt][2], a[m][kt][3], b0, b1);
                    }
                }
                __syncwarp();
                const float s0 = __shfl_sync(0xffffffffu, s, (2 * t) << 2);
                const float s1 = __shfl_sync(0xffffffffu, s, (2 * t + 1) << 2);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    acc[m][i][0] += f[m][0] * s0;
                    acc[m][i][1] += f[m][1] * s1;
                    acc[m][i][2] += f[m][2] * s0;
                    acc[m][i][3] += f[m][3] * s1;
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            sh.red[warp][m * 16 + g][i * 8 + 2 * t]         = acc[m][i][0];
            sh.red[warp][m * 16 + g][i * 8 + 2 * t + 1]     = acc[m][i][1];
            sh.red[warp][m * 16 + g + 8][i * 8 + 2 * t]     = acc[m][i][2];
            sh.red[warp][m * 16 + g + 8][i * 8 + 2 * t + 1] = acc[m][i][3];
        }
    }
    __syncthreads();
    const int r_base = threadIdx.x >> 4, col_local = threadIdx.x & 15;
    const int col = c0 + col_local;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int r = m * 16 + r_base;
        if constexpr (TOP1) {
            float v = -INFINITY;
            uint32_t id = 0xffffffffu;
            if (r < rows && col < real) {
                float sum = sh.red[0][r][col_local];
#pragma unroll
                for (int w = 1; w < WK; ++w) sum += sh.red[w][r][col_local];
                v = tanhf(sum / cap) * cap;
                id = base + static_cast<uint32_t>(col);
            }
#pragma unroll
            for (int step = 8; step >= 1; step >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, step);
                const uint32_t oid = __shfl_xor_sync(0xffffffffu, id, step);
                if (ov > v || (ov == v && oid < id)) {
                    v = ov;
                    id = oid;
                }
            }
            if (r < rows && col_local == 0 && (cert_ok == nullptr || cert_ok[r] == 0u)) {
                static_cast<float*>(out)[static_cast<size_t>(r) * n_blocks + blockIdx.x] = v;
                part_ids[static_cast<size_t>(r) * n_blocks + blockIdx.x] = id;
            }
        } else if (r < rows && col < J) {
            float sum = sh.red[0][r][col_local];
#pragma unroll
            for (int w = 1; w < WK; ++w) sum += sh.red[w][r][col_local];
            if constexpr (OUT_BF16)
                static_cast<uint16_t*>(out)[static_cast<size_t>(r) * J + col] = tobf(sum);
            else if constexpr (CAP)
                static_cast<float*>(out)[static_cast<size_t>(r) * J + col] = tanhf(sum / cap) * cap;
            else
                static_cast<float*>(out)[static_cast<size_t>(r) * J + col] = sum;
        }
    }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_bf16(const uint16_t* __restrict__ x,
                                                                     const int8_t* __restrict__ W,
                                                                     const float* __restrict__ scale,
                                                                     void* __restrict__ out,
                                                                     int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    q8TcCore<true, false, false, 1>(x, W, scale, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_bf16_m2(const uint16_t* __restrict__ x,
                                                                        const int8_t* __restrict__ W,
                                                                        const float* __restrict__ scale,
                                                                        void* __restrict__ out,
                                                                        int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    q8TcCore<true, false, false, 2>(x, W, scale, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_f32(const uint16_t* __restrict__ x,
                                                                    const int8_t* __restrict__ W,
                                                                    const float* __restrict__ scale,
                                                                    void* __restrict__ out,
                                                                    int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    q8TcCore<false, false, false, 1>(x, W, scale, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_f32_m2(const uint16_t* __restrict__ x,
                                                                       const int8_t* __restrict__ W,
                                                                       const float* __restrict__ scale,
                                                                       void* __restrict__ out,
                                                                       int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    q8TcCore<false, false, false, 2>(x, W, scale, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_f32_cap(const uint16_t* __restrict__ x,
                                                                        const int8_t* __restrict__ W,
                                                                        const float* __restrict__ scale,
                                                                        void* __restrict__ out,
                                                                        int rows, int J, int C, float cap) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    q8TcCore<false, true, false, 1>(x, W, scale, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh, cap);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_f32_cap_m2(const uint16_t* __restrict__ x,
                                                                           const int8_t* __restrict__ W,
                                                                           const float* __restrict__ scale,
                                                                           void* __restrict__ out,
                                                                           int rows, int J, int C, float cap) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    q8TcCore<false, true, false, 2>(x, W, scale, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh, cap);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_top1_cap(
    const uint16_t* __restrict__ x, const int8_t* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int rows, int J, int C, int real, uint32_t base,
    float cap) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    q8TcCore<false, true, true, 1>(x, W, scale, part_vals, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh, cap, real,
                                   base, part_ids, static_cast<int>(gridDim.x));
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_top1_cap_m2(
    const uint16_t* __restrict__ x, const int8_t* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int rows, int J, int C, int real, uint32_t base,
    float cap) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    q8TcCore<false, true, true, 2>(x, W, scale, part_vals, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh, cap, real,
                                   base, part_ids, static_cast<int>(gridDim.x));
}

// Device-predicated graph-static full-Q8 fallback for TF_INKLING2_HEAD_Q4_CERT: exits immediately when all rows in
// [0..rows) certified (0 B head_q8 DRAM traffic), otherwise computes exact Q8 top-1 partials for uncertified rows only.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_top1_cap_pred(
    const uint16_t* __restrict__ x, const int8_t* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, const uint32_t* __restrict__ cert_ok,
    int rows, int J, int C, int real, uint32_t base, float cap) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    bool need_any = false;
    for (int r = 0; r < rows; ++r) {
        if (__ldg(cert_ok + r) == 0u) { need_any = true; break; }
    }
    if (!need_any) return;
    q8TcCore<false, true, true, 1>(x, W, scale, part_vals, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh, cap, real,
                                   base, part_ids, static_cast<int>(gridDim.x), cert_ok);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_top1_cap_pred_m2(
    const uint16_t* __restrict__ x, const int8_t* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, const uint32_t* __restrict__ cert_ok,
    int rows, int J, int C, int real, uint32_t base, float cap) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    bool need_any = false;
    for (int r = 0; r < rows; ++r) {
        if (__ldg(cert_ok + r) == 0u) { need_any = true; break; }
    }
    if (!need_any) return;
    q8TcCore<false, true, true, 2>(x, W, scale, part_vals, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh, cap, real,
                                   base, part_ids, static_cast<int>(gridDim.x), cert_ok);
}

// ============================================================================
// Opt-in TF_INKLING2_HEAD_Q4_CERT=1 (default OFF, Exact greedy):
// 1. tf_ink2_head_q4_quant_q8: load-time quantizer of target Q8 head -> symmetric g128 INT4 (byte-identical to
//    DSpark tf_ink2s_q4_quant_q8 so DSpark borrows it with 0 B duplicate VRAM) + exact outward FP32 bounds
//    e2_row[v] = ||W_q8[v] - W_q4[v]||_2, s_max[g] = max_{v<real} delta[v,g], alpha_err = max delta[v,g]/s4[v,g].
// 2. tf_ink2_head_q4_cert_screen_r1/r4: G=96 CTAs scan head_q4 (246 MB vs 478 MB), emitting top-4 (ub, id) +
//    cta_excl per CTA using combined min(Cauchy-Schwarz L2, Holder L1) + outward arithmetic error bound.
// 3. tf_ink2_head_q4_cert_rescore: merges top-64 candidates + ub_65th_raw, rescores <= 64 candidates via exact
//    bit-identical q8_mma16816 + WK=8 group sum + tanhf softcap, certifies iff win_cap > ub_65th_cap (4-ULP outward),
//    and populates part_vals/part_ids directly when certified so top1_parts runs unchanged.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) tf_ink2_head_q4_quant_q8(
    const int8_t* __restrict__ W, const float* __restrict__ w_scale, uint8_t* __restrict__ codes,
    float* __restrict__ scale, float* __restrict__ e2_row, float* __restrict__ s_max,
    float* __restrict__ alpha_err, int N, int K, int real) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= N) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ng = K >> 7;
    float sq_warp = 0.0f;
    for (int grp = warp; grp < ng; grp += 8) {
        const int8_t* src = W + static_cast<size_t>(r) * K + (grp << 7) + lane * 4;
        const float ws = w_scale[static_cast<size_t>(r) * ng + grp];
        float v[4];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = static_cast<float>(src[i]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        const float qsc = amax * (1.0f / 7.0f);
        const float inv = qsc > 0.0f ? 1.0f / qsc : 0.0f;
        const float s4 = qsc * ws;
        uint32_t q[4];
        float max_e = 0.0f;
        float sq_lane = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qs = __float2int_rn(fminf(7.0f, fmaxf(-7.0f, v[i] * inv)));
            q[i] = static_cast<uint32_t>(qs + 8);
            const float w8_lo = __fmul_rd(v[i], ws);
            const float w8_hi = __fmul_ru(v[i], ws);
            const float w4_lo = __fmul_rd(static_cast<float>(qs), s4);
            const float w4_hi = __fmul_ru(static_cast<float>(qs), s4);
            const float ej = fmaxf(__fsub_ru(w8_hi, w4_lo), __fsub_ru(w4_hi, w8_lo));
            const float ej_safe = isfinite(ej) ? ej : INFINITY;
            max_e = fmaxf(max_e, ej_safe);
            sq_lane = __fadd_ru(sq_lane, __fmul_ru(ej_safe, ej_safe));
        }
        const uint16_t packed = static_cast<uint16_t>(q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
        *reinterpret_cast<uint16_t*>(codes + static_cast<size_t>(r) * (K >> 1) + (grp << 6) + lane * 2) = packed;
        if (lane == 0) scale[static_cast<size_t>(r) * ng + grp] = s4;
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            max_e = fmaxf(max_e, __shfl_xor_sync(0xffffffffu, max_e, m));
            sq_lane = __fadd_ru(sq_lane, __shfl_xor_sync(0xffffffffu, sq_lane, m));
        }
        if (lane == 0) {
            sq_warp = __fadd_ru(sq_warp, sq_lane);
            if (r < real) {
                const float dg = isfinite(max_e) ? max_e : INFINITY;
                atomicMax(reinterpret_cast<unsigned int*>(s_max + grp), __float_as_uint(dg));
                const float s4_abs = fabsf(s4);
                const float ratio = (s4_abs > 0.0f) ? __fdiv_ru(dg, s4_abs) : ((dg > 0.0f) ? INFINITY : 0.0f);
                atomicMax(reinterpret_cast<unsigned int*>(alpha_err), __float_as_uint(isfinite(ratio) ? ratio : INFINITY));
            }
        }
    }
    __shared__ float sh_sq[8];
    if (lane == 0) sh_sq[warp] = sq_warp;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (r < real) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot = __fadd_ru(tot, sh_sq[w]);
            e2_row[r] = isfinite(tot) ? __fsqrt_ru(tot) : INFINITY;
        } else {
            e2_row[r] = 0.0f;
        }
    }
}

namespace head_cert {

constexpr int kCtaCand = 2;
constexpr int kMaxGroups = 64;  // supports K <= 8192 (4608 -> 36 groups)

__device__ __forceinline__ float next_up_4ulp(float x) {
    if (!isfinite(x)) return x;
    if (x >= 0.0f) {
        const uint32_t u = (x == 0.0f) ? 0u : __float_as_uint(x);
        return (u >= 0x7f7ffffcu) ? INFINITY : __uint_as_float(u + 4u);
    }
    const uint32_t u = __float_as_uint(x);
    const uint32_t mag = u & 0x7fffffffu;
    if (mag <= 4u) return __uint_as_float(4u - mag);
    return __uint_as_float(u - 4u);
}

// Register-only top-2 insert (zero local stack array indexing -> 0 B stack frame).
__device__ __forceinline__ void top2_insert_smem(float* ub, uint32_t* id, float& excl, float val, uint32_t vid) {
    const float v = isnan(val) ? INFINITY : val;
    const float u0 = ub[0], u1 = ub[1];
    const uint32_t i0 = id[0], i1 = id[1];
    const bool pick1 = (u1 < u0 || (u1 == u0 && i1 > i0));
    const int min_k = pick1 ? 1 : 0;
    const float min_v = pick1 ? u1 : u0;
    const uint32_t min_id = pick1 ? i1 : i0;
    if (v > min_v || (v == min_v && vid < min_id)) {
        if (min_id != 0xffffffffu) excl = fmaxf(excl, min_v);
        ub[min_k] = v;
        id[min_k] = vid;
    } else {
        excl = fmaxf(excl, v);
    }
}

__device__ __forceinline__ float nib_to_q4(uint32_t nib) {
    // Exact IEEE-754 int->float for nib in [0..15]: (2^23 + nib) - (2^23 + 8) = nib - 8.
    return __uint_as_float(0x4b000000u | nib) - 8388616.0f;
}

template <int BR>
__device__ __forceinline__ void screenCore(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ codes, const float* __restrict__ scale,
    const float* __restrict__ e2_row, const float* __restrict__ s_max, const float* __restrict__ alpha_err,
    float* __restrict__ cand_ub, uint32_t* __restrict__ cand_id, float* __restrict__ cta_excl,
    int rows, int real, int C, int r_base) {
    tf_pdl::enter();
    const int r_cnt = min(BR, rows - r_base);
    if (r_cnt <= 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 2, q4_l = lane & 3;
    const int ng = C >> 7;
    __shared__ __align__(16) uint16_t sx[BR][4608];
    __shared__ float sl1[BR][kMaxGroups];
    __shared__ float sl2[BR][kMaxGroups];
    __shared__ float xl2[BR];
    __shared__ float smax_l1[BR];
    __shared__ float s_max_sh[kMaxGroups];
    __shared__ float w_ub_sh[BR][8][kCtaCand];
    __shared__ uint32_t w_id_sh[BR][8][kCtaCand];
    __shared__ float w_ex_sh[BR][8];

    // 1. Load x[r_base..r_base+r_cnt) into SMEM and compute outward group L1 and full-row L2 norms.
    for (int m = 0; m < r_cnt; ++m) {
        const uint16_t* xr = x + static_cast<size_t>(r_base + m) * C;
        for (int idx = tid; idx < (C >> 3); idx += 256) {
            reinterpret_cast<uint4*>(sx[m])[idx] = __ldg(reinterpret_cast<const uint4*>(xr) + idx);
        }
    }
    if (tid < ng) s_max_sh[tid] = __ldg(s_max + tid);
    if (tid < BR * 8) {
        const int m = tid >> 3, w = tid & 7;
        w_ex_sh[m][w] = -INFINITY;
#pragma unroll
        for (int k = 0; k < kCtaCand; ++k) {
            w_ub_sh[m][w][k] = -INFINITY;
            w_id_sh[m][w][k] = 0xffffffffu;
        }
    }
    __syncthreads();

    for (int m = 0; m < r_cnt; ++m) {
        for (int grp = warp; grp < ng; grp += 8) {
            const uint2 xu = *reinterpret_cast<const uint2*>(&sx[m][(grp << 7) + lane * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
            const float a0 = fabsf(f0.x), a1 = fabsf(f0.y), a2 = fabsf(f1.x), a3 = fabsf(f1.y);
            float l1 = __fadd_ru(__fadd_ru(a0, a1), __fadd_ru(a2, a3));
            float l2 = __fadd_ru(__fadd_ru(__fmul_ru(a0, a0), __fmul_ru(a1, a1)),
                                 __fadd_ru(__fmul_ru(a2, a2), __fmul_ru(a3, a3)));
            if (!isfinite(l1) || !isfinite(l2)) { l1 = INFINITY; l2 = INFINITY; }
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                l1 = __fadd_ru(l1, __shfl_xor_sync(0xffffffffu, l1, o));
                l2 = __fadd_ru(l2, __shfl_xor_sync(0xffffffffu, l2, o));
            }
            if (lane == 0) {
                sl1[m][grp] = isfinite(l1) ? l1 : INFINITY;
                sl2[m][grp] = isfinite(l2) ? l2 : INFINITY;
            }
        }
    }
    __syncthreads();
    if (tid < r_cnt) {
        const int m = tid;
        float tot_l2 = 0.0f, tot_sm = 0.0f;
        for (int g = 0; g < ng; ++g) {
            tot_l2 = __fadd_ru(tot_l2, sl2[m][g]);
            tot_sm = __fadd_ru(tot_sm, __fmul_ru(s_max_sh[g], sl1[m][g]));
        }
        xl2[m] = isfinite(tot_l2) ? __fsqrt_ru(tot_l2) : INFINITY;
        smax_l1[m] = isfinite(tot_sm) ? tot_sm : INFINITY;
    }
    __syncthreads();

    const float alpha = __ldg(alpha_err);
    const int n_ctas = static_cast<int>(gridDim.x);

    // 2. Vectorized uint4 (128-bit coalesced, 512 B/warp/iter) Q4 scan: 4 lanes/group, 8 groups/iter (5 iters total).
    for (int v = static_cast<int>(blockIdx.x) * 8 + warp; v < real; v += n_ctas * 8) {
        const float* sc_v = scale + static_cast<size_t>(v) * ng;
        const uint8_t* cv = codes + static_cast<size_t>(v) * (C >> 1);
        float dot[BR], s4_l1[BR];
#pragma unroll
        for (int m = 0; m < BR; ++m) { dot[m] = 0.0f; s4_l1[m] = 0.0f; }

        for (int g0 = 0; g0 < ng; g0 += 8) {
            const int g = g0 + sub;
            if (g < ng) {
                const float s4 = __ldg(sc_v + g);
                const float s4_abs = fabsf(s4);
                const uint4 pk = __ldg(reinterpret_cast<const uint4*>(cv + (g << 6) + (q4_l << 4)));
                const uint32_t wds[4] = {pk.x, pk.y, pk.z, pk.w};
                const int k_base = (g << 7) + (q4_l << 5);
                float dg[BR];
#pragma unroll
                for (int m = 0; m < BR; ++m) dg[m] = 0.0f;
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = wds[wi];
                    const float q0 = nib_to_q4(w & 0xfu);
                    const float q1 = nib_to_q4((w >> 4) & 0xfu);
                    const float q2 = nib_to_q4((w >> 8) & 0xfu);
                    const float q3 = nib_to_q4((w >> 12) & 0xfu);
                    const float q4 = nib_to_q4((w >> 16) & 0xfu);
                    const float q5 = nib_to_q4((w >> 20) & 0xfu);
                    const float q6 = nib_to_q4((w >> 24) & 0xfu);
                    const float q7 = nib_to_q4(w >> 28);
                    const int ko = k_base + (wi << 3);
#pragma unroll
                    for (int m = 0; m < BR; ++m) {
                        if (m < r_cnt) {
                            const uint4 xu = *reinterpret_cast<const uint4*>(&sx[m][ko]);
                            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
                            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
                            float t0 = fmaf(f0.x, q0, f0.y * q1);
                            float t1 = fmaf(f1.x, q2, f1.y * q3);
                            float t2 = fmaf(f2.x, q4, f2.y * q5);
                            float t3 = fmaf(f3.x, q6, f3.y * q7);
                            dg[m] += (t0 + t1) + (t2 + t3);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < BR; ++m) {
                    if (m < r_cnt) {
                        dot[m] = fmaf(s4, dg[m], dot[m]);
                        if (q4_l == 0) s4_l1[m] = __fmaf_ru(s4_abs, sl1[m][g], s4_l1[m]);
                    }
                }
            }
        }
        const float e2 = (lane == 0) ? __ldg(e2_row + v) : 0.0f;
#pragma unroll
        for (int m = 0; m < BR; ++m) {
            if (m < r_cnt) {
                const float dsum = warpSum(dot[m]);
                float sl = s4_l1[m];
#pragma unroll
                for (int o = 16; o >= 4; o >>= 1) sl = __fadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
                if (lane == 0) {
                    const float err_l2 = __fmul_ru(e2, xl2[m]);
                    const float err_l1 = fminf(__fmul_ru(alpha, sl), smax_l1[m]);
                    const float err = fminf(err_l2, err_l1);
                    const float abs_ub = __fadd_ru(__fmul_ru(7.0f, sl), err);
                    const float d_arith = __fadd_ru(__fmul_ru(1.0e-3f, abs_ub), 1.0e-4f);
                    const float ub = (isfinite(xl2[m]) && isfinite(err) && isfinite(dsum) && isfinite(d_arith))
                                         ? __fadd_ru(dsum, __fadd_ru(err, d_arith))
                                         : INFINITY;
                    float cur_ex = w_ex_sh[m][warp];
                    top2_insert_smem(w_ub_sh[m][warp], w_id_sh[m][warp], cur_ex, ub, static_cast<uint32_t>(v));
                    w_ex_sh[m][warp] = cur_ex;
                }
            }
        }
    }
    __syncthreads();

    // 3. Merge 8 warps' top-2 + w_excl -> 1 CTA top-2 + cta_excl per row m (in-place on warp 0's SMEM slot, 0 B stack).
    if (tid < r_cnt) {
        const int m = tid;
        const int r = r_base + m;
        float out_ex = w_ex_sh[m][0];
        for (int w = 1; w < 8; ++w) {
            out_ex = fmaxf(out_ex, w_ex_sh[m][w]);
#pragma unroll
            for (int k = 0; k < kCtaCand; ++k) {
                const uint32_t cid = w_id_sh[m][w][k];
                if (cid != 0xffffffffu) top2_insert_smem(w_ub_sh[m][0], w_id_sh[m][0], out_ex, w_ub_sh[m][w][k], cid);
            }
        }
        const size_t base_c = (static_cast<size_t>(r) * n_ctas + blockIdx.x) * kCtaCand;
#pragma unroll
        for (int k = 0; k < kCtaCand; ++k) {
            cand_ub[base_c + k] = w_ub_sh[m][0][k];
            cand_id[base_c + k] = w_id_sh[m][0][k];
        }
        cta_excl[static_cast<size_t>(r) * n_ctas + blockIdx.x] = out_ex;
    }
}

}  // namespace head_cert

extern "C" __global__ void __launch_bounds__(256, 4) tf_ink2_head_q4_cert_screen_r1(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ codes, const float* __restrict__ scale,
    const float* __restrict__ e2_row, const float* __restrict__ s_max, const float* __restrict__ alpha_err,
    float* __restrict__ cand_ub, uint32_t* __restrict__ cand_id, float* __restrict__ cta_excl,
    int rows, int real, int C, int r_base) {
    head_cert::screenCore<1>(x, codes, scale, e2_row, s_max, alpha_err, cand_ub, cand_id, cta_excl, rows, real, C, r_base);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2_head_q4_cert_screen_r4(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ codes, const float* __restrict__ scale,
    const float* __restrict__ e2_row, const float* __restrict__ s_max, const float* __restrict__ alpha_err,
    float* __restrict__ cand_ub, uint32_t* __restrict__ cand_id, float* __restrict__ cta_excl,
    int rows, int real, int C, int r_base) {
    head_cert::screenCore<4>(x, codes, scale, e2_row, s_max, alpha_err, cand_ub, cand_id, cta_excl, rows, real, C, r_base);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2_head_q4_cert_rescore(
    const uint16_t* __restrict__ x, const int8_t* __restrict__ W_q8, const float* __restrict__ scale_q8,
    const float* __restrict__ cand_ub, const uint32_t* __restrict__ cand_id, const float* __restrict__ cta_excl,
    int n_ctas, int C, int real, uint32_t base, float cap, int n_blocks,
    float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, uint32_t* __restrict__ cert_ok) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    if (real <= 0) {
        if (tid == 0) cert_ok[r] = 1u;
        float* pv = part_vals + static_cast<size_t>(r) * n_blocks;
        uint32_t* pi = part_ids + static_cast<size_t>(r) * n_blocks;
        for (int i = tid; i < n_blocks; i += 256) {
            pv[i] = -INFINITY;
            pi[i] = 0xffffffffu;
        }
        return;
    }

    constexpr int kTopK = 64;
    constexpr int kPerLane = 12;  // 32 * 12 = 384 >= kScreenCtas * kCtaCand
    __shared__ uint32_t top_id[kTopK];
    __shared__ float top_val[kTopK];
    __shared__ int sh_nc;
    __shared__ float sh_ub65;
    __shared__ uint32_t sh_cert;
    __shared__ float sh_win_v;
    __shared__ uint32_t sh_win_id;
    __shared__ __align__(16) uint32_t wsh[8][8][36];
    __shared__ float red[8][8];

    // 1. Warp 0 extracts global top-64 candidates by ub_raw and exact ub_65th_raw = max(cta_excl, rem_ub).
    if (warp == 0) {
        const int M = n_ctas * head_cert::kCtaCand;
        const float* cub = cand_ub + static_cast<size_t>(r) * M;
        const uint32_t* cid = cand_id + static_cast<size_t>(r) * M;
        const float* cex = cta_excl + static_cast<size_t>(r) * n_ctas;
        float ex = -INFINITY;
        for (int b = lane; b < n_ctas; b += 32) {
            const float ev = cex[b];
            ex = fmaxf(ex, isnan(ev) ? INFINITY : ev);
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) ex = fmaxf(ex, __shfl_xor_sync(0xffffffffu, ex, o));

        float lv[kPerLane];
        uint32_t lid[kPerLane];
#pragma unroll
        for (int k = 0; k < kPerLane; ++k) {
            const int idx = lane + k * 32;
            if (idx < M) {
                const uint32_t id0 = cid[idx];
                const float v0 = cub[idx];
                lid[k] = id0;
                lv[k] = (id0 != 0xffffffffu) ? (isnan(v0) ? INFINITY : v0) : -INFINITY;
            } else {
                lid[k] = 0xffffffffu;
                lv[k] = -INFINITY;
            }
        }
        int nc = 0;
        for (int pick_i = 0; pick_i < kTopK; ++pick_i) {
            float bv = -INFINITY;
            uint32_t bid = 0xffffffffu;
#pragma unroll
            for (int k = 0; k < kPerLane; ++k) {
                if (lid[k] != 0xffffffffu && (lv[k] > bv || (lv[k] == bv && lid[k] < bid))) {
                    bv = lv[k];
                    bid = lid[k];
                }
            }
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const uint32_t oid = __shfl_xor_sync(0xffffffffu, bid, o);
                if (oid != 0xffffffffu && (bid == 0xffffffffu || ov > bv || (ov == bv && oid < bid))) {
                    bv = ov;
                    bid = oid;
                }
            }
            if (bid == 0xffffffffu) break;
            if (lane == 0) top_id[nc] = bid;
            ++nc;
#pragma unroll
            for (int k = 0; k < kPerLane; ++k) {
                if (lid[k] == bid) {
                    lid[k] = 0xffffffffu;
                    lv[k] = -INFINITY;
                }
            }
        }
        float rem = -INFINITY;
#pragma unroll
        for (int k = 0; k < kPerLane; ++k) {
            if (lid[k] != 0xffffffffu) rem = fmaxf(rem, lv[k]);
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) rem = fmaxf(rem, __shfl_xor_sync(0xffffffffu, rem, o));
        if (lane == 0) {
            sh_nc = nc;
            sh_ub65 = fmaxf(ex, rem);
        }
    }
    __syncthreads();

    // 2. Bit-identical Q8 TC MMA rescore of top_id[0..nc-1] (0-ULP vs q8TcCore<false, true, true, MT>).
    const int nc = sh_nc;
    const int ng = C >> 7;
    const uint16_t* xr = x + static_cast<size_t>(r) * C;
    for (int t0 = 0; t0 < nc; t0 += 8) {
        const int local_c = t0 + g;
        const bool ok = local_c < nc;
        const uint32_t col = ok ? top_id[local_c] : 0u;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int grp = warp; grp < ng; grp += 8) {
            const int kb = grp * 128;
            uint32_t a0[8], a2[8];
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int o0 = kb + kt * 16 + 2 * t;
                a0[kt] = *reinterpret_cast<const uint32_t*>(xr + o0);
                a2[kt] = *reinterpret_cast<const uint32_t*>(xr + o0 + 8);
            }
            const int8_t* wp = ok ? W_q8 + static_cast<size_t>(col) * C + kb : nullptr;
            const float s = ok ? __ldg(scale_q8 + static_cast<size_t>(col) * ng + grp) : 0.0f;
            const uint4 u0 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 u1 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + 64 + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
            uint4* dst = reinterpret_cast<uint4*>(wsh[warp][g]);
            dst[t] = u0;
            dst[4 + t] = u1;
            __syncwarp();
            const uint16_t* row16 = reinterpret_cast<const uint16_t*>(wsh[warp][g]);
            float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint32_t p0 = row16[kt * 8 + t];
                const uint32_t p1 = row16[kt * 8 + 4 + t];
                const uint32_t b0 = q8_i8x2_bf16x2(p0);
                const uint32_t b1 = q8_i8x2_bf16x2(p1);
                q8_mma16816(f, a0[kt], 0u, a2[kt], 0u, b0, b1);
            }
            __syncwarp();
            const float s0 = __shfl_sync(0xffffffffu, s, (2 * t) << 2);
            const float s1 = __shfl_sync(0xffffffffu, s, (2 * t + 1) << 2);
            acc0 += f[0] * s0;
            acc1 += f[1] * s1;
        }
        if (g == 0) {
            red[warp][2 * t] = acc0;
            red[warp][2 * t + 1] = acc1;
        }
        __syncthreads();
        if (tid < 8 && t0 + tid < nc) {
            float sum = red[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) sum += red[w][tid];
            top_val[t0 + tid] = tanhf(sum / cap) * cap;
        }
        __syncthreads();
    }

    // 3. Exact winner selection, sound certification against 4-ULP outward ub_65th_cap, and part write if certified.
    if (tid == 0) {
        float win_v = -INFINITY;
        uint32_t win_id = 0xffffffffu;
        for (int k = 0; k < nc; ++k) {
            const float v = top_val[k];
            const uint32_t id = base + top_id[k];
            if (v > win_v || (v == win_v && id < win_id)) {
                win_v = v;
                win_id = id;
            }
        }
        float ub65_cap = INFINITY;
        if (sh_ub65 == -INFINITY) {
            ub65_cap = -INFINITY;
        } else if (isfinite(sh_ub65)) {
            ub65_cap = head_cert::next_up_4ulp(tanhf(sh_ub65 / cap) * cap);
        }
        const bool ok = (nc > 0) && isfinite(win_v) &&
                        (ub65_cap == -INFINITY || (isfinite(ub65_cap) && win_v > ub65_cap));
        sh_cert = ok ? 1u : 0u;
        sh_win_v = win_v;
        sh_win_id = win_id;
        cert_ok[r] = sh_cert;
    }
    __syncthreads();
    if (sh_cert != 0u) {
        float* pv = part_vals + static_cast<size_t>(r) * n_blocks;
        uint32_t* pi = part_ids + static_cast<size_t>(r) * n_blocks;
        if (tid == 0) {
            pv[0] = sh_win_v;
            pi[0] = sh_win_id;
        }
        for (int i = tid + 1; i < n_blocks; i += 256) {
            pv[i] = -INFINITY;
            pi[i] = 0xffffffffu;
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024) tf_ink2_top1_parts(
    const float* __restrict__ part_vals, const uint32_t* __restrict__ part_ids, int n_blocks,
    float* __restrict__ out_val, uint32_t* __restrict__ out_id) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* pv = part_vals + static_cast<size_t>(r) * n_blocks;
    const uint32_t* pi = part_ids + static_cast<size_t>(r) * n_blocks;
    float best_v = -INFINITY;
    uint32_t best_id = 0xffffffffu;
    for (int i = tid; i < n_blocks; i += 1024) {
        const float v = pv[i];
        const uint32_t id = pi[i];
        if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        const uint32_t oid = __shfl_xor_sync(0xffffffffu, best_id, m);
        if (ov > best_v || (ov == best_v && oid < best_id)) {
            best_v = ov;
            best_id = oid;
        }
    }
    __shared__ float sv[32];
    __shared__ uint32_t si[32];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = sv[lane];
        best_id = si[lane];
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
            const uint32_t oid = __shfl_xor_sync(0xffffffffu, best_id, m);
            if (ov > best_v || (ov == best_v && oid < best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        if (lane == 0) {
            out_val[r] = best_v;
            out_id[r] = best_id;
        }
    }
}

namespace q4a32 {
__device__ __forceinline__ float sum2_bf16(uint32_t u) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    return f.x + f.y;
}

// Fragment-native pre-spaced Q4a32 unpack: bits 0..3 hold even K nibble, bits 16..19 hold odd K nibble.
// Uses bit-exact LOP3 0x43004300 (128.0, ULP=1.0) - 128.0 -> unsigned [0..15] in bf16x2 (0-ULP vs scalar).
__device__ __forceinline__ uint32_t u4x2_prespaced_to_bf16x2(uint32_t w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v, out;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x43004300, 0xEA;" : "=r"(v) : "r"(w));
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(v), "r"(0x43004300u));
    return out;
#else
    const float f0 = static_cast<float>(w & 0xfu);
    const float f1 = static_cast<float>((w >> 16) & 0xfu);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
#else
    return static_cast<uint32_t>(tobf(f0)) | (static_cast<uint32_t>(tobf(f1)) << 16);
#endif
#endif
}

template <bool OUT_BF16, int MT = 1>
__device__ __forceinline__ void q4a32TcCore(const uint16_t* __restrict__ x, const uint8_t* __restrict__ W,
                                            const uint32_t* __restrict__ ms, void* __restrict__ out,
                                            int rows, int J, int C, int c0, Q8TcSmem<MT>& sh) {
    // Exact-FP32-scale Q4A32 Tensor Core GEMM for all rows in 1..32 with fragment-native pre-spaced nibble
    // layout (eliminates sh.wsh roundtrip, __syncwarp, and byte ld.shared) and bit-exact LOP3 0x43004300 unpack:
    //   sum_{k in g32} x_k * (lo + sc * q_k) = lo * sum(x_k) + sc * mma(x_k, q_k)
    // 0-ULP bit-exact across rows == 1 and rows in 2..32 with 0 bytes stack frame and 0 register spills.
    constexpr int WK = 8, NT = 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int ng128 = C >> 7;
    const int ng32 = C >> 5;
    const uint16_t* xr0[MT];
    const uint16_t* xr1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        xr0[m] = (m * 16 + g < rows) ? x + static_cast<size_t>(m * 16 + g) * C : nullptr;
        xr1[m] = (m * 16 + g + 8 < rows) ? x + static_cast<size_t>(m * 16 + g + 8) * C : nullptr;
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i) acc[m][i][0] = acc[m][i][1] = acc[m][i][2] = acc[m][i][3] = 0.0f;

    for (int grp = warp; grp < ng128; grp += WK) {
        const int kb = grp * 128;
        if constexpr (MT == 2) {
            uint4 u_w[NT];
            uint32_t raw_ms[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const int col = c0 + i * 8 + g;
                const bool ok = col < J;
                const uint8_t* wp = ok ? W + static_cast<size_t>(col) * (C >> 1) + grp * 64 : nullptr;
                u_w[i] = ok ? __ldg(reinterpret_cast<const uint4*>(wp + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
                raw_ms[i] = ok ? __ldg(ms + static_cast<size_t>(col) * ng32 + grp * 4 + t) : 0u;
            }
#pragma unroll 1
            for (int g32 = 0; g32 < 4; ++g32) {
                uint32_t a[MT][2][4];
                float xsum0[MT], xsum1[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int kt = 2 * g32 + sub;
                        const int o0 = kb + kt * 16 + 2 * t;
                        a[m][sub][0] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0) : 0u;
                        a[m][sub][1] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0) : 0u;
                        a[m][sub][2] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0 + 8) : 0u;
                        a[m][sub][3] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0 + 8) : 0u;
                    }
                    float s0 = (sum2_bf16(a[m][0][0]) + sum2_bf16(a[m][0][2]))
                             + (sum2_bf16(a[m][1][0]) + sum2_bf16(a[m][1][2]));
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
                    xsum0[m] = s0;
                    float s1 = (sum2_bf16(a[m][0][1]) + sum2_bf16(a[m][0][3]))
                             + (sum2_bf16(a[m][1][1]) + sum2_bf16(a[m][1][3]));
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
                    xsum1[m] = s1;
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const uint32_t w = (g32 == 0) ? u_w[i].x : (g32 == 1) ? u_w[i].y : (g32 == 2) ? u_w[i].z : u_w[i].w;
                    float d[MT][4];
#pragma unroll
                    for (int m = 0; m < MT; ++m) d[m][0] = d[m][1] = d[m][2] = d[m][3] = 0.0f;
                    {
                        const uint32_t b0 = u4x2_prespaced_to_bf16x2(w);
                        const uint32_t b1 = u4x2_prespaced_to_bf16x2(w >> 4);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            q8_mma16816(d[m], a[m][0][0], a[m][0][1], a[m][0][2], a[m][0][3], b0, b1);
                        }
                    }
                    {
                        const uint32_t b0 = u4x2_prespaced_to_bf16x2(w >> 8);
                        const uint32_t b1 = u4x2_prespaced_to_bf16x2(w >> 12);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            q8_mma16816(d[m], a[m][1][0], a[m][1][1], a[m][1][2], a[m][1][3], b0, b1);
                        }
                    }
                    const uint32_t ms0 = __shfl_sync(0xffffffffu, raw_ms[i], ((2 * t) << 2) | g32);
                    const uint32_t ms1 = __shfl_sync(0xffffffffu, raw_ms[i], ((2 * t + 1) << 2) | g32);
                    const float2 ls0 = __half22float2(*reinterpret_cast<const __half2*>(&ms0));
                    const float2 ls1 = __half22float2(*reinterpret_cast<const __half2*>(&ms1));
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc[m][i][0] = fmaf(ls0.x, xsum0[m], fmaf(ls0.y, d[m][0], acc[m][i][0]));
                        acc[m][i][1] = fmaf(ls1.x, xsum0[m], fmaf(ls1.y, d[m][1], acc[m][i][1]));
                        acc[m][i][2] = fmaf(ls0.x, xsum1[m], fmaf(ls0.y, d[m][2], acc[m][i][2]));
                        acc[m][i][3] = fmaf(ls1.x, xsum1[m], fmaf(ls1.y, d[m][3], acc[m][i][3]));
                    }
                }
            }
        } else {
            uint32_t a[MT][8][4];
            float xsum0[MT][4], xsum1[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int o0 = kb + kt * 16 + 2 * t;
                    a[m][kt][0] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0) : 0u;
                    a[m][kt][1] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0) : 0u;
                    a[m][kt][2] = xr0[m] ? *reinterpret_cast<const uint32_t*>(xr0[m] + o0 + 8) : 0u;
                    a[m][kt][3] = xr1[m] ? *reinterpret_cast<const uint32_t*>(xr1[m] + o0 + 8) : 0u;
                }
#pragma unroll
                for (int g32 = 0; g32 < 4; ++g32) {
                    float s0 = (sum2_bf16(a[m][2 * g32][0]) + sum2_bf16(a[m][2 * g32][2]))
                             + (sum2_bf16(a[m][2 * g32 + 1][0]) + sum2_bf16(a[m][2 * g32 + 1][2]));
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
                    xsum0[m][g32] = s0;
                    float s1 = (sum2_bf16(a[m][2 * g32][1]) + sum2_bf16(a[m][2 * g32][3]))
                             + (sum2_bf16(a[m][2 * g32 + 1][1]) + sum2_bf16(a[m][2 * g32 + 1][3]));
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
                    xsum1[m][g32] = s1;
                }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const int col = c0 + i * 8 + g;
                const bool ok = col < J;
                const uint8_t* wp = ok ? W + static_cast<size_t>(col) * (C >> 1) + grp * 64 : nullptr;
                const uint4 u = ok ? __ldg(reinterpret_cast<const uint4*>(wp + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t raw_ms = ok ? __ldg(ms + static_cast<size_t>(col) * ng32 + grp * 4 + t) : 0u;
                const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int g32 = 0; g32 < 4; ++g32) {
                    const uint32_t w = uw[g32];
                    float d[MT][4];
#pragma unroll
                    for (int m = 0; m < MT; ++m) d[m][0] = d[m][1] = d[m][2] = d[m][3] = 0.0f;
                    {
                        const int kt = 2 * g32;
                        const uint32_t b0 = u4x2_prespaced_to_bf16x2(w);
                        const uint32_t b1 = u4x2_prespaced_to_bf16x2(w >> 4);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            q8_mma16816(d[m], a[m][kt][0], a[m][kt][1], a[m][kt][2], a[m][kt][3], b0, b1);
                        }
                    }
                    {
                        const int kt = 2 * g32 + 1;
                        const uint32_t b0 = u4x2_prespaced_to_bf16x2(w >> 8);
                        const uint32_t b1 = u4x2_prespaced_to_bf16x2(w >> 12);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            q8_mma16816(d[m], a[m][kt][0], a[m][kt][1], a[m][kt][2], a[m][kt][3], b0, b1);
                        }
                    }
                    const uint32_t ms0 = __shfl_sync(0xffffffffu, raw_ms, ((2 * t) << 2) | g32);
                    const uint32_t ms1 = __shfl_sync(0xffffffffu, raw_ms, ((2 * t + 1) << 2) | g32);
                    const float2 ls0 = __half22float2(*reinterpret_cast<const __half2*>(&ms0));
                    const float2 ls1 = __half22float2(*reinterpret_cast<const __half2*>(&ms1));
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc[m][i][0] = fmaf(ls0.x, xsum0[m][g32], fmaf(ls0.y, d[m][0], acc[m][i][0]));
                        acc[m][i][1] = fmaf(ls1.x, xsum0[m][g32], fmaf(ls1.y, d[m][1], acc[m][i][1]));
                        acc[m][i][2] = fmaf(ls0.x, xsum1[m][g32], fmaf(ls0.y, d[m][2], acc[m][i][2]));
                        acc[m][i][3] = fmaf(ls1.x, xsum1[m][g32], fmaf(ls1.y, d[m][3], acc[m][i][3]));
                    }
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            sh.red[warp][m * 16 + g][i * 8 + 2 * t]         = acc[m][i][0];
            sh.red[warp][m * 16 + g][i * 8 + 2 * t + 1]     = acc[m][i][1];
            sh.red[warp][m * 16 + g + 8][i * 8 + 2 * t]     = acc[m][i][2];
            sh.red[warp][m * 16 + g + 8][i * 8 + 2 * t + 1] = acc[m][i][3];
        }
    }
    __syncthreads();
    const int r_base = threadIdx.x >> 4, col_local = threadIdx.x & 15;
    const int col = c0 + col_local;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int r = m * 16 + r_base;
        if (r < rows && col < J) {
            float sum = sh.red[0][r][col_local];
#pragma unroll
            for (int w = 1; w < WK; ++w) sum += sh.red[w][r][col_local];
            if constexpr (OUT_BF16)
                static_cast<uint16_t*>(out)[static_cast<size_t>(r) * J + col] = tobf(sum);
            else
                static_cast<float*>(out)[static_cast<size_t>(r) * J + col] = sum;
        }
    }
}
}  // namespace q4a32

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_set(const Q8Set a) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    const int b = static_cast<int>(blockIdx.x);
    int m = 0;
#pragma unroll
    for (int i = 1; i < kQ8Set; ++i) if (i < a.n && b >= a.start[i]) m = i;
    const int c0 = (b - a.start[m]) * 16;
    if (a.is_q4[m]) {
        if (a.out_bf16[m])
            q4a32::q4a32TcCore<true, 1>(a.x[m], reinterpret_cast<const uint8_t*>(a.W[m]), reinterpret_cast<const uint32_t*>(a.scale[m]), a.out[m], a.rows, a.J[m], a.C, c0, sh);
        else
            q4a32::q4a32TcCore<false, 1>(a.x[m], reinterpret_cast<const uint8_t*>(a.W[m]), reinterpret_cast<const uint32_t*>(a.scale[m]), a.out[m], a.rows, a.J[m], a.C, c0, sh);
    } else if (a.out_bf16[m]) {
        q8TcCore<true, false, false, 1>(a.x[m], a.W[m], a.scale[m], a.out[m], a.rows, a.J[m], a.C, c0, sh);
    } else {
        q8TcCore<false, false, false, 1>(a.x[m], a.W[m], a.scale[m], a.out[m], a.rows, a.J[m], a.C, c0, sh);
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q8_tc_set_m2(const Q8Set a) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    const int b = static_cast<int>(blockIdx.x);
    int m = 0;
#pragma unroll
    for (int i = 1; i < kQ8Set; ++i) if (i < a.n && b >= a.start[i]) m = i;
    const int c0 = (b - a.start[m]) * 16;
    if (a.is_q4[m]) {
        if (a.out_bf16[m])
            q4a32::q4a32TcCore<true, 2>(a.x[m], reinterpret_cast<const uint8_t*>(a.W[m]), reinterpret_cast<const uint32_t*>(a.scale[m]), a.out[m], a.rows, a.J[m], a.C, c0, sh);
        else
            q4a32::q4a32TcCore<false, 2>(a.x[m], reinterpret_cast<const uint8_t*>(a.W[m]), reinterpret_cast<const uint32_t*>(a.scale[m]), a.out[m], a.rows, a.J[m], a.C, c0, sh);
    } else if (a.out_bf16[m]) {
        q8TcCore<true, false, false, 2>(a.x[m], a.W[m], a.scale[m], a.out[m], a.rows, a.J[m], a.C, c0, sh);
    } else {
        q8TcCore<false, false, false, 2>(a.x[m], a.W[m], a.scale[m], a.out[m], a.rows, a.J[m], a.C, c0, sh);
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q4a32_tc_bf16(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ W, const uint32_t* __restrict__ ms,
    void* __restrict__ out, int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    q4a32::q4a32TcCore<true, 1>(x, W, ms, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q4a32_tc_bf16_m2(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ W, const uint32_t* __restrict__ ms,
    void* __restrict__ out, int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    q4a32::q4a32TcCore<true, 2>(x, W, ms, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q4a32_tc_f32(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ W, const uint32_t* __restrict__ ms,
    void* __restrict__ out, int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<1> sh;
    tf_pdl::enter();
    q4a32::q4a32TcCore<false, 1>(x, W, ms, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_q4a32_tc_f32_m2(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ W, const uint32_t* __restrict__ ms,
    void* __restrict__ out, int rows, int J, int C) {
    __shared__ __align__(16) Q8TcSmem<2> sh;
    tf_pdl::enter();
    q4a32::q4a32TcCore<false, 2>(x, W, ms, out, rows, J, C, static_cast<int>(blockIdx.x) * 16, sh);
}

// Router picks per row from raw pre-sigmoid fp32 logits (after cuBLASLt BF16->F32 router GEMM): applies sigmoid
// before bias addition and weight normalization.
extern "C" __global__ void __launch_bounds__(512) tf_ink2_topk_sig(const float* __restrict__ logits,
                                                                   const float* __restrict__ bias,
                                                                   int* __restrict__ pick, float* __restrict__ wts,
                                                                   int E, int K, float scale) {
    __shared__ float bv[16];
    __shared__ int bi[16];
    __shared__ float chosen[32];
    __shared__ int chosen_id[32];
    const size_t row = blockIdx.x;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float sel[8];
    const int per = (E + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < per && i < 8; ++i) {
        const int e = threadIdx.x + i * blockDim.x;
        if (e < E) {
            const float sc = 1.0f / (1.0f + expf(-logits[row * E + e]));
            sel[i] = sc + bias[e];
        } else {
            sel[i] = -INFINITY;
        }
    }
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int i = 0; i < per && i < 8; ++i) {
            const int e = threadIdx.x + i * blockDim.x;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) { v = sel[i]; id = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { bv[w] = v; bi[w] = id; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = bv[0];
            int mi = bi[0];
            for (int i = 1; i < nw; ++i)
                if (bv[i] > m || (bv[i] == m && bi[i] < mi)) { m = bv[i]; mi = bi[i]; }
            chosen_id[k] = mi;
            chosen[k] = 1.0f / (1.0f + expf(-logits[row * E + mi]));
        }
        __syncthreads();
        const int got = chosen_id[k];
        if (got % blockDim.x == static_cast<int>(threadIdx.x)) sel[got / blockDim.x] = -INFINITY;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < K; ++k) t += chosen[k];
        for (int k = 0; k < K; ++k) {
            pick[row * K + k] = chosen_id[k];
            wts[row * K + k] = chosen[k] / (t + 1e-20f) * scale;
        }
    }
}

// TF_INKLING2_MIX_PRE_V: vectorized multi-query residual mix at C = 4608 (576 threads = 18 warps x 8 cols,
// 128-bit uint4/float4 loads & stores, reads partial once and fuses all NQ queries in a single pass over blocks).
namespace mixv {
constexpr int kThreads = 576;
constexpr int kWarps = kThreads / 32;

template <int N>
__device__ __forceinline__ void blockSums18(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float t = lane < kWarps ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

__device__ __forceinline__ void load8_bf16(const uint16_t* p, float (&dst)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    dst[0] = bf(u.x & 0xffffu); dst[1] = bf(u.x >> 16);
    dst[2] = bf(u.y & 0xffffu); dst[3] = bf(u.y >> 16);
    dst[4] = bf(u.z & 0xffffu); dst[5] = bf(u.z >> 16);
    dst[6] = bf(u.w & 0xffffu); dst[7] = bf(u.w >> 16);
}

__device__ __forceinline__ void load8_f32(const float* p, float (&dst)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
}

__device__ __forceinline__ void store8_bf16(uint16_t* p, const float (&v)[8]) {
    uint4 u;
    u.x = static_cast<uint32_t>(tobf(v[0])) | (static_cast<uint32_t>(tobf(v[1])) << 16);
    u.y = static_cast<uint32_t>(tobf(v[2])) | (static_cast<uint32_t>(tobf(v[3])) << 16);
    u.z = static_cast<uint32_t>(tobf(v[4])) | (static_cast<uint32_t>(tobf(v[5])) << 16);
    u.w = static_cast<uint32_t>(tobf(v[6])) | (static_cast<uint32_t>(tobf(v[7])) << 16);
    *reinterpret_cast<uint4*>(p) = u;
}

template <int NQ>
__device__ __forceinline__ void mixPreV(const MixArgs a, const MixPre* __restrict__ pre, int pre_row0 = 0) {
    __shared__ float sh[32 * 4];
    __shared__ float wts[NQ][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int C = 4608, n = a.n_blocks + 1;
    const int c0 = threadIdx.x * 8;

    float px[8];
    if (a.partial_bf16) load8_bf16(static_cast<const uint16_t*>(a.partial) + row * C + c0, px);
    else load8_f32(static_cast<const float*>(a.partial) + row * C + c0, px);

    if (a.query) {
        if (threadIdx.x < a.n_blocks * (1 + kMaxQueries)) {
            const int j = threadIdx.x / (1 + kMaxQueries), q = threadIdx.x % (1 + kMaxQueries);
            const float* pj = pre->p[j] + (row + static_cast<size_t>(pre_row0)) * pre->stride[j];
            if (q == 0) rr[j] = pj[0];
            else if (q <= NQ) wts[q - 1][j] = pj[1 + pre->slot[j] + q - 1];
        }
        float ss[1] = {0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[0] = __fmaf_rn(px[i], px[i], ss[0]);
        blockSums18<1>(ss, sh);
        const float rrp = rsqrtf(ss[0] / C + 1e-6f);
        if (threadIdx.x == 0) rr[a.n_blocks] = rrp;

        float dots[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            dots[q] = 0.0f;
            float qv[8];
            load8_f32(a.query + static_cast<size_t>(q) * C + c0, qv);
#pragma unroll
            for (int i = 0; i < 8; ++i) dots[q] = __fmaf_rn(qv[i], px[i] * rrp, dots[q]);
        }
        blockSums18<NQ>(dots, sh);
        if (threadIdx.x == 0) {
            const float inv = rsqrtf(static_cast<float>(C));
#pragma unroll
            for (int q = 0; q < NQ; ++q) wts[q][a.n_blocks] = dots[q] * inv;
        }
        __syncthreads();
        if (threadIdx.x < NQ) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) t += expf(l[j] - m);
            const float inv_t = 1.0f / t;
            for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) * inv_t;
        }
        __syncthreads();
    }

    float h[NQ][8];
    if (a.query) {
        const float rrp = rr[a.n_blocks];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float wp = wts[q][a.n_blocks] * rrp;
#pragma unroll
            for (int i = 0; i < 8; ++i) h[q][i] = wp * px[i];
        }
        for (int j = 0; j < a.n_blocks; ++j) {
            float bx[8];
            load8_bf16(a.blocks[j] + row * C + c0, bx);
            const float rrj = rr[j];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float wj = wts[q][j] * rrj;
#pragma unroll
                for (int i = 0; i < 8; ++i) h[q][i] = __fmaf_rn(wj, bx[i], h[q][i]);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) h[0][i] = px[i];
    }

    float s[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        s[q] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s[q] = __fmaf_rn(h[q][i], h[q][i], s[q]);
    }
    blockSums18<NQ>(s, sh);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float r = rsqrtf(s[q] / C + a.eps);
        float nw[8];
        load8_bf16(a.norm[q] + c0, nw);
        float out8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) out8[i] = nw[i] * (h[q][i] * r);
        store8_bf16(a.out + (static_cast<size_t>(q) * a.rows + row) * C + c0, out8);
    }
}
}  // namespace mixv

extern "C" __global__ void __launch_bounds__(mixv::kThreads)
tf_ink2_mix_rows_pre_v1(const MixArgs a, const MixPre* __restrict__ pre) {
    mixv::mixPreV<1>(a, pre);
}

extern "C" __global__ void __launch_bounds__(mixv::kThreads)
tf_ink2_mix_rows_pre_v3(const MixArgs a, const MixPre* __restrict__ pre) {
    mixv::mixPreV<3>(a, pre);
}

extern "C" __global__ void __launch_bounds__(mixv::kThreads)
tf_ink2_mix_rows_pre_v1_off(const MixArgs a, const MixPre* __restrict__ pre, int pre_row0) {
    mixv::mixPreV<1>(a, pre, pre_row0);
}

extern "C" __global__ void __launch_bounds__(mixv::kThreads)
tf_ink2_mix_rows_pre_v3_off(const MixArgs a, const MixPre* __restrict__ pre, int pre_row0) {
    mixv::mixPreV<3>(a, pre, pre_row0);
}

// TF_INKLING2_PREFILL_MXFP8: Blackwell cuBLASLt VEC32_UE8M0 128x4 swizzled scale layout quantizers for BF16
// activations and Q8 weights (E4M3 codes + UE8M0 power-of-2 scales per 32 elements).
namespace mxfp8q {
__device__ __forceinline__ size_t scale_idx(int r, int kg, int k_groups_pad) {
    const size_t row_tile = r >> 7;
    const size_t k_tile = kg >> 2;
    const size_t tile_idx = row_tile * (k_groups_pad >> 2) + k_tile;
    const size_t sub_row = r & 31;
    const size_t sub_blk = (r >> 5) & 3;
    const size_t sub_k = kg & 3;
    return tile_idx * 512 + sub_row * 16 + sub_blk * 4 + sub_k;
}
__device__ __forceinline__ uint8_t ue8m0_ceil(float amax) {
    const float s = amax * (1.0f / 448.0f);
    if (s <= 1.17549435e-38f) return 1;
    const uint32_t bits = __float_as_uint(s);
    uint32_t exp = (bits >> 23) & 0xffu;
    if ((bits & 0x7fffffu) != 0u) exp += 1u;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}
}  // namespace mxfp8q

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_bf16_to_mxfp8(const uint16_t* __restrict__ x, uint8_t* __restrict__ out,
                      uint8_t* __restrict__ sc, int rows, int K) {
    const int k_groups = K >> 5;
    const int k_groups_pad = (k_groups + 3) & ~3;
    const int grp_idx = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = grp_idx / k_groups;
    const int kg = grp_idx % k_groups;
    if (r >= rows) return;
    const size_t off = static_cast<size_t>(r) * K + kg * 32 + lane;
    const float v = bf(x[off]);
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const uint8_t e = mxfp8q::ue8m0_ceil(m);
    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - e) << 23);
    out[off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) sc[mxfp8q::scale_idx(r, kg, k_groups_pad)] = e;
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_q8_to_mxfp8(const int8_t* __restrict__ codes, const float* __restrict__ scale,
                    uint8_t* __restrict__ out, uint8_t* __restrict__ sc, int rows, int K) {
    const int k_groups = K >> 5;
    const int k_groups_pad = (k_groups + 3) & ~3;
    const int grp_idx = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = grp_idx / k_groups;
    const int kg = grp_idx % k_groups;
    if (r >= rows) return;
    const size_t off = static_cast<size_t>(r) * K + kg * 32 + lane;
    const float gs = __ldg(scale + static_cast<size_t>(r) * (K >> 7) + (kg >> 2));
    const float v = static_cast<float>(codes[off]) * gs;
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const uint8_t e = mxfp8q::ue8m0_ceil(m);
    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - e) << 23);
    out[off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) sc[mxfp8q::scale_idx(r, kg, k_groups_pad)] = e;
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_q4a32_rows(const uint16_t* __restrict__ W, uint8_t* __restrict__ codes,
                   uint32_t* __restrict__ ms, int N, int K) {
    const int ng = K >> 5;
    const int gid = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gid >= N * ng) return;
    const int r = gid / ng, grp = gid - r * ng;
    const float v_raw = bf(W[static_cast<size_t>(r) * K + (grp << 5) + lane]);
    // RT1-2: clamp finite BF16 weights / min / scale to FP16 finite range (+/-65504.0f) and non-zero
    // subnormal floor (2^-24) when hi > lo so extreme weights never produce Inf/NaN or zero scale.
    constexpr float kFp16Max = 65504.0f;
    constexpr float kFp16MinPos = 5.9604644775390625e-8f;  // 2^-24 (smallest positive FP16 subnormal)
    const float v = fminf(fmaxf(v_raw, -kFp16Max), kFp16Max);
    float lo = v, hi = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    float sc = (hi > lo) ? (hi - lo) / 15.0f : 0.0f;
    if (sc > kFp16Max) sc = kFp16Max;
    else if (hi > lo && sc < kFp16MinPos) sc = kFp16MinPos;
    // W1B-3: round (lo, sc) to FP16 first so q is quantized against the exact stored scale/zero-point.
    const __half2 h2 = __floats2half2_rn(lo, sc);
    const float2 ls = __half22float2(h2);
    const float lo_h = ls.x;
    const float sc_h = ls.y;
    const float inv = (sc_h > 0.0f) ? (1.0f / sc_h) : 0.0f;
    const int q = max(0, min(15, __float2int_rn((v - lo_h) * inv)));
    // Pack into fragment-native pre-spaced MMA B-fragment order (K % 128 == 0 enforced by caller):
    // Within each 128-K group (16 u32s), lane t=0..3 owns u32[t*4 + g32] where bits 0..15 hold low nibbles
    // and bits 16..31 hold high nibbles for (sub=0 b0, sub=0 b1, sub=1 b0, sub=1 b1).
    const int t = lane & 3;
    const uint32_t q_b0_lo0 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t));
    const uint32_t q_b0_hi0 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t + 1));
    const uint32_t q_b1_lo0 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t + 8));
    const uint32_t q_b1_hi0 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t + 9));
    const uint32_t q_b0_lo1 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t + 16));
    const uint32_t q_b0_hi1 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t + 17));
    const uint32_t q_b1_lo1 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t + 24));
    const uint32_t q_b1_hi1 = static_cast<uint32_t>(__shfl_sync(0xffffffffu, q, 2 * t + 25));
    if (lane < 4) {
        const uint32_t word = q_b0_lo0
                            | (q_b1_lo0 << 4)
                            | (q_b0_lo1 << 8)
                            | (q_b1_lo1 << 12)
                            | (q_b0_hi0 << 16)
                            | (q_b1_hi0 << 20)
                            | (q_b0_hi1 << 24)
                            | (q_b1_hi1 << 28);
        const size_t base32 = static_cast<size_t>(r) * (K >> 3) + static_cast<size_t>(grp >> 2) * 16;
        reinterpret_cast<uint32_t*>(codes)[base32 + lane * 4 + (grp & 3)] = word;
    }
    if (lane == 0) {
        ms[static_cast<size_t>(r) * ng + grp] = *reinterpret_cast<const uint32_t*>(&h2);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_q4a32_expand(const uint8_t* __restrict__ codes, const uint32_t* __restrict__ ms,
                     uint16_t* __restrict__ out, long long vecs) {
    const long long v = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= vecs) return;
    const long long e = v * 16;
    const uint32_t raw_ms = __ldg(ms + (e >> 5));
    const float2 ls = __half22float2(*reinterpret_cast<const __half2*>(&raw_ms));
    // Inverse of fragment-native pre-spaced layout (valid for all K % 128 == 0):
    const long long grp128 = e >> 7;
    const int g32 = static_cast<int>((e >> 5) & 3);
    const int sh0 = static_cast<int>((e >> 4) & 1) * 8;
    const uint32_t* codes32 = reinterpret_cast<const uint32_t*>(codes) + (grp128 << 4) + g32;
    uint32_t o[8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t w = __ldg(codes32 + t * 4);
        const float f0 = fmaf(static_cast<float>((w >> sh0) & 0xfu), ls.y, ls.x);
        const float f1 = fmaf(static_cast<float>((w >> (sh0 + 16)) & 0xfu), ls.y, ls.x);
        const float f2 = fmaf(static_cast<float>((w >> (sh0 + 4)) & 0xfu), ls.y, ls.x);
        const float f3 = fmaf(static_cast<float>((w >> (sh0 + 20)) & 0xfu), ls.y, ls.x);
        o[t] = static_cast<uint32_t>(tobf(f0)) | (static_cast<uint32_t>(tobf(f1)) << 16);
        o[4 + t] = static_cast<uint32_t>(tobf(f2)) | (static_cast<uint32_t>(tobf(f3)) << 16);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + e);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_q4a32_to_mxfp8(const uint8_t* __restrict__ codes, const uint32_t* __restrict__ ms,
                       uint8_t* __restrict__ out, uint8_t* __restrict__ sc, int rows, int K) {
    const int k_groups = K >> 5;
    const int k_groups_pad = (k_groups + 3) & ~3;
    const int grp_idx = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = grp_idx / k_groups;
    const int kg = grp_idx % k_groups;
    if (r >= rows) return;
    const size_t off = static_cast<size_t>(r) * K + kg * 32 + lane;
    const uint32_t raw_ms = __ldg(ms + static_cast<size_t>(r) * k_groups + kg);
    const float2 ls = __half22float2(*reinterpret_cast<const __half2*>(&raw_ms));
    const int t = (lane >> 1) & 3;
    const int shift = ((lane & 1) << 4) + ((lane >> 3) << 2);
    const size_t base32 = static_cast<size_t>(r) * (K >> 3) + static_cast<size_t>(kg >> 2) * 16;
    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(codes) + base32 + t * 4 + (kg & 3));
    const int q = static_cast<int>((w >> shift) & 0xfu);
    const float v = fmaf(static_cast<float>(q), ls.y, ls.x);
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const uint8_t e = mxfp8q::ue8m0_ceil(m);
    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - e) << 23);
    out[off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) sc[mxfp8q::scale_idx(r, kg, k_groups_pad)] = e;
}
