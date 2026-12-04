// Inkling 2 Small's DSpark drafter (mtp.safetensors) on CUDA, and the target-side taps and conv backups the
// transactional verifier needs. The math follows the Metal Mini drafter (#4337 with #4447's attention scale and
// FP32 kappa), Inkling 2 Small's CUDA DSpark kernels (#4128) and the Mini CUDA drafter of the Inkling 2 Mini DGX
// Spark recipe (MiaAI-Lab, patches 0001/0002); widths are Small's: H 4608, 48 query heads, 8 key heads of 128,
// rank 256, 8 taps fused 6 ways (five layers and the Markov head).
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "common/reduce.cuh"

namespace ink2s {

constexpr int kD = 128;
constexpr int kRows = 8;    // a proposal block: the pending token's row and seven mask rows
constexpr int kMaxQ = 48;   // a key head's query rows in a block: 8 rows x 6 heads
constexpr int kKT = 32;
constexpr int kChunk = 1024;
constexpr int kTaps = 8;    // target_layer_ids: 5, 11, 17, 23, 29, 35, 41, 48

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }

// One sum over the block in a fixed order: warp shuffles, then warp 0 over the warps' partials.
__device__ __forceinline__ float blockSum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = tf_common::warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const float t = lane < nw ? sh[lane] : 0.0f;
    const float s = __shfl_sync(0xffffffffu, tf_common::warp_sum(t), 0);
    __syncthreads();
    return s;
}

// RoPE as the Metal drafter: halves (d, d + 64), frequency theta^(-(d % 64) / 64).
__device__ __forceinline__ float angle(int d, int pos, float theta) {
    return static_cast<float>(pos) * powf(theta, -static_cast<float>(d % 64) / 64.0f);
}

}  // namespace ink2s

// ---- target side ----------------------------------------------------------------------------------------------

// dst[row][tap][C] = src[row][C]: one tapped layer's rows into the features' interleaved rows. Block a row.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_tap(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int C,
                                                               int taps, int tap) {
    const size_t row = blockIdx.x;
    const uint4* s = reinterpret_cast<const uint4*>(src + row * C);
    uint4* d = reinterpret_cast<uint4*>(dst + (row * taps + tap) * C);
    for (int i = threadIdx.x; i < C / 8; i += blockDim.x) d[i] = s[i];
}

// ops.cu's RewindSite: a conv site's slot-0 state, byte offsets of its rows in a hist and in a slot's backup, its C.
struct RewindSite {
    float* state;
    long long hist, backup;
    int C, pad;
};

// Every site's state of `slot` into the slot's backup (what tf_ink2_conv_rewind restores the first rows from).
extern "C" __global__ void __launch_bounds__(128) tf_ink2s_conv_backup(const RewindSite* __restrict__ sites, char* backup, int slot) {
    const RewindSite s = sites[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= s.C) return;
    const float* st = s.state + static_cast<size_t>(slot) * 3 * s.C;
    float* b = reinterpret_cast<float*>(backup + s.backup);
#pragma unroll
    for (int k = 0; k < 3; ++k) b[k * s.C + c] = st[k * s.C + c];
}

// ---- drafter: committed context --------------------------------------------------------------------------------

// c[f][row] = RMSNorm(sum_j bf16(softmax(fuse[f])_j) * taps[row][j]) * dflare[f] over the 8 taps; the Markov head's
// fusion (the last, F - 1) of the last row also to `newest`. Block (row, fusion).
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_fuse(const uint16_t* __restrict__ taps, const uint16_t* __restrict__ fuse,
                                                                const uint16_t* __restrict__ dflare, uint16_t* __restrict__ c,
                                                                uint16_t* __restrict__ newest, int rows, int C, int F, float eps) {
    using namespace ink2s;
    __shared__ float sh[32];
    const int row = blockIdx.x, f = blockIdx.y;
    float alpha[kTaps];
    float peak = -INFINITY;
#pragma unroll
    for (int j = 0; j < kTaps; ++j) {
        alpha[j] = bf(fuse[f * kTaps + j]);
        peak = fmaxf(peak, alpha[j]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kTaps; ++j) {
        alpha[j] = expf(alpha[j] - peak);
        sum += alpha[j];
    }
#pragma unroll
    for (int j = 0; j < kTaps; ++j) alpha[j] = bfr(alpha[j] / sum);
    const uint16_t* x = taps + static_cast<size_t>(row) * kTaps * C;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < C; d += blockDim.x) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < kTaps; ++j) m += alpha[j] * bf(x[j * C + d]);
        ss += m * m;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    uint16_t* out = c + (static_cast<size_t>(f) * rows + row) * C;
    for (int d = threadIdx.x; d < C; d += blockDim.x) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < kTaps; ++j) m += alpha[j] * bf(x[j * C + d]);
        const uint16_t o = tobf(m * r * bf(dflare[static_cast<size_t>(f) * C + d]));
        out[d] = o;
        if (f == F - 1 && row + 1 == rows) newest[d] = o;
    }
}

// Committed rows' context keys and values: k normed per head (k_norm_ctx) and RoPE'd at base + row, into the ring.
// kv [rows][ld] (k then v, a matmul's output), caches [ring][kvw]. Block (row, key head), 128 threads.
extern "C" __global__ void __launch_bounds__(128) tf_ink2s_ctx_kv(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                                                  int ld, const uint16_t* __restrict__ w, uint16_t* __restrict__ kc,
                                                                  uint16_t* __restrict__ vc, int kvw, int base, int ring, float eps,
                                                                  float theta, const int* __restrict__ pt, int max_pages, int slot) {
    using namespace ink2s;
    __shared__ float sh[32];
    __shared__ float y[kD];
    const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t src = static_cast<size_t>(row) * ld + h * kD + d;
    const float x = bf(k[src]);
    const float r = rsqrtf(blockSum(x * x, sh) / kD + eps);
    y[d] = bfr(x * r * bf(w[d]));
    __syncthreads();
    const int pos = base + row;
    const float a = angle(d, pos, theta), cs = cosf(a), sn = sinf(a);
    const float o = d < 64 ? y[d] * cs - y[d + 64] * sn : y[d - 64] * sn + y[d] * cs;
    const int ppos = pt ? pt[slot * max_pages + (pos >> 10)] * kChunk + (pos & (kChunk - 1)) : (pos % ring);
    const size_t at = static_cast<size_t>(ppos) * kvw + h * kD + d;
    kc[at] = tobf(o);
    vc[at] = v[src];
}

// ---- drafter: the proposal block --------------------------------------------------------------------------------

// Each block of 8 rows: row 0 its stream's pending token's embedding (already normed, anchor [B][C]); rows 1..7
// mask_embed. Block a row.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_init_rows(const uint16_t* __restrict__ anchor, const uint16_t* __restrict__ mask,
                                                                     uint16_t* __restrict__ rows, int C) {
    using namespace ink2s;
    const int row = blockIdx.x;
    const uint16_t* src = row % kRows == 0 ? anchor + static_cast<size_t>(row / kRows) * C : mask;
    for (int d = threadIdx.x; d < C; d += blockDim.x) rows[static_cast<size_t>(row) * C + d] = src[d];
}

// sigma = x (init) or x + resid; new_resid = bf16(sigma), out = bf16(RMSNorm(sigma) * w). Block a row.
// x may be `out` and resid `new_resid` (in place): no __restrict__, each element read before its own write.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_resnorm(const uint16_t* x, const uint16_t* resid, const uint16_t* __restrict__ w,
                                                                   uint16_t* new_resid, uint16_t* out, int C, int init, float eps) {
    using namespace ink2s;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < C; d += blockDim.x) {
        const size_t at = row * C + d;
        const float s = init ? bf(x[at]) : bf(x[at]) + bf(resid[at]);
        ss += s * s;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    for (int d = threadIdx.x; d < C; d += blockDim.x) {
        const size_t at = row * C + d;
        const float s = init ? bf(x[at]) : bf(x[at]) + bf(resid[at]);
        new_resid[at] = tobf(s);
        out[at] = tobf(s * r * bf(w[d]));
    }
}

// The block's q (q_norm) to `qo`, its keys (k_norm) and values into the ring at anchor + row, both RoPE'd.
// qkv [rows][ld]: q heads, then key heads, then value heads (one stacked matmul's output). Block (row, head):
// heads [0, hq) query, [hq, hq + hk) key; 128 threads.
extern "C" __global__ void __launch_bounds__(128) tf_ink2s_block_qkv(const uint16_t* __restrict__ qkv, int ld, const uint16_t* __restrict__ qw,
                                                                     const uint16_t* __restrict__ kw, uint16_t* __restrict__ qo,
                                                                     uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int hq, int hk,
                                                                     int anchor, int ring, float eps, float theta,
                                                                     const int* __restrict__ pt, int max_pages, int slot) {
    using namespace ink2s;
    __shared__ float sh[32];
    __shared__ float y[kD];
    const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const bool isq = h < hq;
    const int j = isq ? h : h - hq;
    const uint16_t* x = qkv + static_cast<size_t>(row) * ld;
    const float v0 = bf(x[h * kD + d]);
    const float r = rsqrtf(blockSum(v0 * v0, sh) / kD + eps);
    y[d] = bfr(v0 * r * bf((isq ? qw : kw)[d]));
    __syncthreads();
    const int pos = anchor + row;
    const float a = angle(d, pos, theta), cs = cosf(a), sn = sinf(a);
    const float o = d < 64 ? y[d] * cs - y[d + 64] * sn : y[d - 64] * sn + y[d] * cs;
    if (isq) {
        qo[(static_cast<size_t>(row) * hq + j) * kD + d] = tobf(o);
        return;
    }
    const int ppos = pt ? pt[slot * max_pages + (pos >> 10)] * kChunk + (pos & (kChunk - 1)) : (pos % ring);
    const size_t at = (static_cast<size_t>(ppos) * hk + j) * kD + d;
    kc[at] = tobf(o);
    vc[at] = x[(hq + hk + j) * kD + d];
}

struct AttnArgs {
    const uint16_t* q;   // bf16 [T][hq][128]
    const uint16_t* kc;  // bf16 [ring][hk][128]
    const uint16_t* vc;
    float* po;   // fp32 [chunks][T * hq][128]: unnormalised sums
    float* pml;  // fp32 [chunks][T * hq][2]: max, total
    int T, hq, hk, ring, lo, hi, c0;
    float scale;
    const int* pt;
    int max_pages;
    int slot;
    const float* ksc;
    const float* vsc;
};

// A block's rows against keys [lo, hi], unmasked (the block sees itself whole); a 1,024-key chunk and a key head a
// block, at Small's 48 query rows a key head (8 rows x 6 heads).
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_attn(AttnArgs a) {
    using namespace ink2s;
    __shared__ float sq[kMaxQ][kD];
    __shared__ uint16_t sk[kKT][kD + 8];
    __shared__ uint16_t sv[kKT][kD];
    __shared__ float sp[kMaxQ][kKT];
    __shared__ float sm[kMaxQ], sl[kMaxQ], sa[kMaxQ];
    const int j = blockIdx.y, c = a.c0 + blockIdx.x, tid = threadIdx.x;
    const int g = a.hq / a.hk, nq = a.T * g, nqt = a.T * a.hq;
    const int k0 = max(a.lo, c * kChunk), k1 = min(a.hi + 1, (c + 1) * kChunk);
    const int pbase = a.pt ? a.pt[a.slot * a.max_pages + c] * kChunk : -1;
    for (int idx = tid; idx < nq * kD; idx += blockDim.x) {
        const int qi = idx / kD, d = idx % kD;
        sq[qi][d] = bf(a.q[(static_cast<size_t>(qi / g) * a.hq + j * g + qi % g) * kD + d]);
    }
    for (int qi = tid; qi < nq; qi += blockDim.x) {
        sm[qi] = -INFINITY;
        sl[qi] = 0.0f;
    }
    const int d = tid & (kD - 1), half = tid >> 7;
    float o[kMaxQ / 2];
#pragma unroll
    for (int r = 0; r < kMaxQ / 2; ++r) o[r] = 0.0f;
    __syncthreads();
    for (int kt = k0; kt < k1; kt += kKT) {
        const int nk = min(kKT, k1 - kt);
        for (int idx = tid; idx < nk * kD; idx += blockDim.x) {
            const int kk = idx / kD, dd = idx % kD;
            const int rpos = pbase >= 0 ? pbase + ((kt + kk) & (kChunk - 1)) : ((kt + kk) % a.ring);
            const size_t at = (static_cast<size_t>(rpos) * a.hk + j) * kD + dd;
            sk[kk][dd] = a.kc[at];
            sv[kk][dd] = a.vc[at];
        }
        __syncthreads();
        for (int idx = tid; idx < nq * kKT; idx += blockDim.x) {
            const int qi = idx / kKT, kk = idx % kKT;
            float s = -INFINITY;
            if (kk < nk) {
                s = 0.0f;
                for (int dd = 0; dd < kD; ++dd) s += sq[qi][dd] * bf(sk[kk][dd]);
                s *= a.scale;
            }
            sp[qi][kk] = s;
        }
        __syncthreads();
        for (int qi = tid; qi < nq; qi += blockDim.x) {
            float mx = sm[qi];
            for (int kk = 0; kk < nk; ++kk) mx = fmaxf(mx, sp[qi][kk]);
            const float al = expf(sm[qi] - mx);
            float sum = 0.0f;
            for (int kk = 0; kk < nk; ++kk) {
                const float p = expf(sp[qi][kk] - mx);
                sp[qi][kk] = p;
                sum += p;
            }
            sl[qi] = sl[qi] * al + sum;
            sm[qi] = mx;
            sa[qi] = al;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kMaxQ / 2; ++r) {
            const int qi = half * (kMaxQ / 2) + r;
            if (qi < nq) {
                float acc = o[r] * sa[qi];
                for (int kk = 0; kk < nk; ++kk) acc += sp[qi][kk] * bf(sv[kk][d]);
                o[r] = acc;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < kMaxQ / 2; ++r) {
        const int qi = half * (kMaxQ / 2) + r;
        if (qi >= nq) continue;
        const size_t rh = static_cast<size_t>(blockIdx.x) * nqt + (qi / g) * a.hq + j * g + qi % g;
        a.po[rh * kD + d] = o[r];
        if (d == 0) {
            a.pml[rh * 2] = sm[qi];
            a.pml[rh * 2 + 1] = sl[qi];
        }
    }
}

// Each (row, head)'s chunks folded in order: out bf16 [T][hq][128].
extern "C" __global__ void __launch_bounds__(128) tf_ink2s_merge(const float* __restrict__ po, const float* __restrict__ pml, int chunks,
                                                                 int nqt, uint16_t* __restrict__ out) {
    using namespace ink2s;
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int c = 0; c < chunks; ++c) mx = fmaxf(mx, pml[(c * nqt + rh) * 2]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float m = pml[(c * nqt + rh) * 2];
        const float wt = m == -INFINITY ? 0.0f : expf(m - mx);
        l += pml[(c * nqt + rh) * 2 + 1] * wt;
        acc += po[(c * nqt + rh) * kD + d] * wt;
    }
    out[rh * kD + d] = tobf(acc / l);
}

// out = bf16(silu(g) * u) over gate and up halves of one matmul's rows: gu [rows][2][n].
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_swiglu(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, int ld,
                                                                  uint16_t* __restrict__ out, int n) {
    using namespace ink2s;
    const size_t row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gate = bf(g[row * ld + i]);
    out[row * n + i] = tobf((gate / (1.0f + expf(-gate))) * bf(u[row * ld + i]));
}

// ---- drafter: the Markov head ------------------------------------------------------------------------------------

// The Markov head's context: out fp32 [rows][3R] = bias + rnn_proj[:, 2R:] . [hidden_row, f], a warp an output.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_kappa(const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ f,
                                                                 const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                                                                 float* __restrict__ out, int rows, int C, int R) {
    using namespace ink2s;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * C) + 2 * R;
    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;
    float fsum = 0.0f;
    for (int k = lane; k < 2 * C; k += 32) {
        const float wk = bf(w[k]);
        if (k < C) {
#pragma unroll
            for (int r = 0; r < kRows; ++r)
                if (r < rows) acc[r] += wk * bf(hidden[static_cast<size_t>(r) * C + k]);
        } else {
            fsum += wk * bf(f[k - C]);
        }
    }
    fsum = tf_common::warp_sum(fsum);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const float s = tf_common::warp_sum(acc[r]);
        if (lane == 0 && r < rows) out[static_cast<size_t>(r) * 3 * R + o] = s + fsum + bf(bias[o]);
    }
}

// TF_INKLING2_KAPPA_FIXED: tf_ink2s_kappa with Small's live row count (7) and C (4608) fixed at compile time and the
// k < C branch split into two loops: each lane walks the same k in the same order with the same separate multiply and
// add, so the same bits. The host takes it at 7 rows, C 4608.
template <int RF, int CF>
__device__ __forceinline__ void kappaFixed(const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ f,
                                           const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                                           float* __restrict__ out, int R) {
    using namespace ink2s;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * CF) + 2 * R;
    float acc[RF];
#pragma unroll
    for (int r = 0; r < RF; ++r) acc[r] = 0.0f;
    float fsum = 0.0f;
#pragma unroll 4
    for (int k = lane; k < CF; k += 32) {
        const float wk = bf(w[k]);
#pragma unroll
        for (int r = 0; r < RF; ++r) acc[r] += wk * bf(hidden[static_cast<size_t>(r) * CF + k]);
    }
#pragma unroll 4
    for (int k = lane; k < CF; k += 32) fsum += bf(w[CF + k]) * bf(f[k]);
    fsum = tf_common::warp_sum(fsum);
#pragma unroll
    for (int r = 0; r < RF; ++r) {
        const float s = tf_common::warp_sum(acc[r]);
        if (lane == 0) out[static_cast<size_t>(r) * 3 * R + o] = s + fsum + bf(bias[o]);
    }
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_kappa_r7(const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ f,
                                                                    const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                                                                    float* __restrict__ out, int rows, int C, int R) {
    kappaFixed<7, 4608>(hidden, f, W, bias, out, R);
}

// Batched kappa_r7: computes kappa[b][0..6][o] for all B <= 4 streams in one launch, reading 14.94 MB W once
// with coalesced uint4 loads (saves (B-1) * 14.94 MB DRAM and B-1 launches per hold).
extern "C" __global__ void __launch_bounds__(256)
tf_ink2s_kappa_r7_batch(const uint16_t* __restrict__ hidden, long long hidden_stride,
                        const unsigned long long* __restrict__ newests,
                        const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                        float* __restrict__ out, long long out_stride, int B, int R) {
    using namespace ink2s;
    constexpr int RF = 7;
    constexpr int CF = 4608;
    constexpr int kMaxB = 4;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * CF) + 2 * R;
    float acc[kMaxB][RF];
#pragma unroll
    for (int b = 0; b < kMaxB; ++b)
#pragma unroll
        for (int r = 0; r < RF; ++r) acc[b][r] = 0.0f;
    float fsum[kMaxB];
#pragma unroll
    for (int b = 0; b < kMaxB; ++b) fsum[b] = 0.0f;

    const uint4* wv = reinterpret_cast<const uint4*>(w);
    for (int k = lane; k < CF / 8; k += 32) {
        const uint4 ww = wv[k];
        const uint32_t wu[4] = {ww.x, ww.y, ww.z, ww.w};
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i]     = bf(static_cast<uint16_t>(wu[i] & 0xffffu));
            wf[2 * i + 1] = bf(static_cast<uint16_t>(wu[i] >> 16));
        }
        for (int b = 0; b < B; ++b) {
            const uint16_t* hb = hidden + static_cast<size_t>(b) * hidden_stride;
#pragma unroll
            for (int r = 0; r < RF; ++r) {
                const uint4 hv = reinterpret_cast<const uint4*>(hb + static_cast<size_t>(r) * CF)[k];
                const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[b][r] += wf[2 * i]     * bf(static_cast<uint16_t>(hu[i] & 0xffffu));
                    acc[b][r] += wf[2 * i + 1] * bf(static_cast<uint16_t>(hu[i] >> 16));
                }
            }
        }
    }

    const uint4* wf_v = reinterpret_cast<const uint4*>(w + CF);
    for (int k = lane; k < CF / 8; k += 32) {
        const uint4 ww = wf_v[k];
        const uint32_t wu[4] = {ww.x, ww.y, ww.z, ww.w};
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i]     = bf(static_cast<uint16_t>(wu[i] & 0xffffu));
            wf[2 * i + 1] = bf(static_cast<uint16_t>(wu[i] >> 16));
        }
        for (int b = 0; b < B; ++b) {
            const uint16_t* fb = reinterpret_cast<const uint16_t*>(newests[b]);
            const uint4 fv = reinterpret_cast<const uint4*>(fb)[k];
            const uint32_t fu[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                fsum[b] += wf[2 * i]     * bf(static_cast<uint16_t>(fu[i] & 0xffffu));
                fsum[b] += wf[2 * i + 1] * bf(static_cast<uint16_t>(fu[i] >> 16));
            }
        }
    }

    const float bo = bf(bias[o]);
    for (int b = 0; b < B; ++b) {
        const float fs = tf_common::warp_sum(fsum[b]);
        float* ob = out + static_cast<size_t>(b) * out_stride;
#pragma unroll
        for (int r = 0; r < RF; ++r) {
            const float s = tf_common::warp_sum(acc[b][r]);
            if (lane == 0) ob[static_cast<size_t>(r) * 3 * R + o] = s + fs + bo;
        }
    }
}

// A recurrence step's raw sums: raw[o] = ctx[j][o] + rnn_proj[o, :2R] . [state (0 at j = 0), w1[walk[j]]].
// A warp an output, 8 outputs a block (96 blocks for 3R = 768); blockIdx.y a held stream: its walk walks[y], its
// ctx rows ctx_stride floats apart, its state, raw and latent R, 3R and R apart.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_rnn_raw(const float* __restrict__ ctx, long long ctx_stride, const uint16_t* __restrict__ W,
                                                                   const uint16_t* __restrict__ w1, const unsigned long long* __restrict__ walks,
                                                                   int j, const uint16_t* __restrict__ state, float* __restrict__ raw, int R,
                                                                   int C) {
    using namespace ink2s;
    __shared__ float in[512];
    const int t = threadIdx.x, lane = t & 31, y = blockIdx.y;
    const int* walk = reinterpret_cast<const int*>(walks[y]);
    state += static_cast<size_t>(y) * R;
    raw += static_cast<size_t>(y) * 3 * R;
    ctx += static_cast<size_t>(y) * ctx_stride;
    const size_t prev = static_cast<size_t>(walk[j]);
    for (int c = t; c < R; c += blockDim.x) {
        in[c] = j == 0 ? 0.0f : bf(state[c]);
        in[R + c] = bf(w1[prev * R + c]);
    }
    __syncthreads();
    const int o = blockIdx.x * (blockDim.x >> 5) + (t >> 5);
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * C);
    float s = 0.0f;
    for (int k = lane * 8; k < 2 * R; k += 32 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + k);
        const uint32_t pw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s += bf(static_cast<uint16_t>(pw[i] & 0xffff)) * in[k + 2 * i];
            s += bf(static_cast<uint16_t>(pw[i] >> 16)) * in[k + 2 * i + 1];
        }
    }
    s = tf_common::warp_sum(s);
    if (lane == 0) raw[o] = s + ctx[static_cast<size_t>(j) * 3 * R + o];
}

// The step's gates from its raw sums (a block a held stream, R threads), rounded as the bf16 ops.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_rnn_gate(const float* __restrict__ raw, int j, uint16_t* __restrict__ state,
                                                                    uint16_t* __restrict__ latent, int R) {
    using namespace ink2s;
    const int c = threadIdx.x, y = blockIdx.x;
    if (c >= R) return;
    raw += static_cast<size_t>(y) * 3 * R;
    state += static_cast<size_t>(y) * R;
    latent += static_cast<size_t>(y) * R;
    const float prior = j == 0 ? 0.0f : bf(state[c]);
    const float gate = bfr(1.0f / (1.0f + expf(-bfr(raw[c]))));
    const float cand = bfr(tanhf(bfr(raw[R + c])));
    const float keep = bfr(gate * prior);
    const float upd = bfr(bfr(1.0f - gate) * cand);
    state[c] = tobf(keep + upd);
    latent[c] = tobf(tanhf(bfr(raw[2 * R + c])));
}

// A step's logits: softcap(bf16(base + bf16(beta + phi . latent))), -inf past `valid`; a warp a token.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_vocab(const uint16_t* __restrict__ base, const uint16_t* __restrict__ latent,
                                                                 const uint16_t* __restrict__ phi, const uint16_t* __restrict__ beta, float cap,
                                                                 int valid, int nv, float* __restrict__ out) {
    using namespace ink2s;
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= nv) return;
    const uint4 pv = reinterpret_cast<const uint4*>(phi + static_cast<size_t>(v) * 256)[lane];
    const uint4 lv = reinterpret_cast<const uint4*>(latent)[lane];
    const uint32_t pw[4] = {pv.x, pv.y, pv.z, pv.w}, lw[4] = {lv.x, lv.y, lv.z, lv.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s += bf(static_cast<uint16_t>(pw[i] & 0xffff)) * bf(static_cast<uint16_t>(lw[i] & 0xffff));
        s += bf(static_cast<uint16_t>(pw[i] >> 16)) * bf(static_cast<uint16_t>(lw[i] >> 16));
    }
    s = tf_common::warp_sum(s);
    if (lane != 0) return;
    const float b = bfr(s + bf(beta[v]));
    const float x = bfr(bf(base[v]) + b);
    out[v] = v < valid ? bfr(tanhf(x / cap) * cap) : -INFINITY;
}

namespace ink2s {

__device__ __forceinline__ void better(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

// The block's first maximum (value, id), lowest id among equals; valid in thread 0.
__device__ __forceinline__ void blockBest(float& bv, int& bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o > 0; o >>= 1) better(bv, bi, __shfl_down_sync(0xffffffffu, bv, o), __shfl_down_sync(0xffffffffu, bi, o));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) {
        sv[w] = bv;
        si[w] = bi;
    }
    __syncthreads();
    if (w != 0) return;
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) better(bv, bi, __shfl_down_sync(0xffffffffu, bv, o), __shfl_down_sync(0xffffffffu, bi, o));
}

}  // namespace ink2s

// Stage 1: each block's best of its 4,096 logits into part[block] (value, id); blockIdx.y a held stream, its logits
// x_stride apart and its parts gridDim.x apart.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_pick_part(const float* __restrict__ x, long long x_stride, int n,
                                                                     float2* __restrict__ part) {
    using namespace ink2s;
    x += static_cast<size_t>(blockIdx.y) * x_stride;
    part += static_cast<size_t>(blockIdx.y) * gridDim.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int base = blockIdx.x * 4096;
    for (int i = base + threadIdx.x; i < min(n, base + 4096); i += blockDim.x) better(bv, bi, x[i], i);
    blockBest(bv, bi);
    if (threadIdx.x == 0) part[blockIdx.x] = make_float2(bv, __int_as_float(bi));
}

// Stage 2: walks[y][j + 1] = the best of stream y's parts (the first maximum overall); 0 when no logit beats -inf.
// A block a held stream.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_pick(const float2* __restrict__ part, int parts,
                                                                const unsigned long long* __restrict__ walks, int j) {
    using namespace ink2s;
    part += static_cast<size_t>(blockIdx.x) * parts;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < parts; i += blockDim.x) better(bv, bi, part[i].x, __float_as_int(part[i].y));
    blockBest(bv, bi);
    if (threadIdx.x == 0) reinterpret_cast<int*>(walks[blockIdx.x])[j + 1] = bi == 0x7fffffff ? 0 : bi;
}

// ---- load: the folded Markov output head ------------------------------------------------------------------------

// y fp32 [R + 1][V] (U . hidden_out's columns, then U . bias) to phi bf16 [V][R] and beta bf16 [V].
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_fold(const float* __restrict__ y, int V, int R, uint16_t* __restrict__ phi,
                                                                uint16_t* __restrict__ beta) {
    using namespace ink2s;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(V) * (R + 1)) return;
    const int v = static_cast<int>(i / (R + 1)), r = static_cast<int>(i % (R + 1));
    const uint16_t o = tobf(y[static_cast<size_t>(r) * V + v]);
    if (r < R) phi[static_cast<size_t>(v) * R + r] = o;
    else beta[v] = o;
}

// ---- fast drafter: FP8 weights (draft proposals alone; the target verifies every draft) ---------------------------

namespace ink2s {

// Two e4m3 codes (low byte first) as an f16x2 word: the same values, exactly.
__device__ __forceinline__ uint32_t e4m3x2h(uint32_t pair) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// Two bf16 (low first) as an f16x2 word, clamped to f16's finite range.
__device__ __forceinline__ uint32_t bf2h(uint32_t w) {
    const float lo = fminf(fmaxf(__uint_as_float(w << 16), -65504.0f), 65504.0f);
    const float hi = fminf(fmaxf(__uint_as_float(w & 0xffff0000u), -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

constexpr int kMmWarps = 8;
constexpr int kMmNT = 4;  // 8-output tiles a warp: 32 outputs a block

// out bf16 [rows][ldo] = scale[n] * (x[rows][K] . codes[n][K]) for rows <= 16 MT: tensor cores (m16n8k16 f16, fp32
// sums). A 64-column chunk a warp at a time, the block's 8 warps splitting K; lane (g, t) loads weight row g's 16 codes
// [16t, 16t + 16) of the chunk in one 128-bit load and x's rows g, g + 8 over the same columns, so mma step i's
// k slots (2t, 2t + 1 | 2t + 8, 2t + 9) are the chunk's columns 16t + 4i + (0, 1 | 2, 3) in A and B alike. Each
// weight byte is read once for all rows. K % 64 == 0.
// F32: out is fp32 [rows][ldo] (an unrounded partial, TF_INKLING2_DSPARK_TP2's o and down halves); the sums and
// their order are the bf16 kernel's.
template <int MT, bool F32 = false>
__device__ __forceinline__ void mm8(const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W,
                                    const float* __restrict__ scale, void* __restrict__ out, int ldo, int rows, int N,
                                    int K) {
    __shared__ float red[kMmWarps][MT * 16][kMmNT * 8 + 1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * kMmNT * 8;
    float acc[MT][kMmNT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int q = 0; q < kMmNT; ++q)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][q][e] = 0.0f;
    const uint8_t* wrow[kMmNT];
    bool wok[kMmNT];
#pragma unroll
    for (int q = 0; q < kMmNT; ++q) {
        const int n = n0 + q * 8 + g;
        wok[q] = n < N;
        wrow[q] = W + static_cast<size_t>(wok[q] ? n : 0) * K + t * 16;
    }
    const uint16_t* xrow[MT][2];
    bool xok[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m * 16 + h * 8 + g;
            xok[m][h] = r < rows;
            xrow[m][h] = x + static_cast<size_t>(xok[m][h] ? r : 0) * ldx + t * 16;
        }
    const int chunks = K / 64;
#pragma unroll 2
    for (int c = warp; c < chunks; c += kMmWarps) {
        const int k = c * 64;
        uint4 wv[kMmNT];
#pragma unroll
        for (int q = 0; q < kMmNT; ++q) wv[q] = wok[q] ? __ldg(reinterpret_cast<const uint4*>(wrow[q] + k)) : make_uint4(0, 0, 0, 0);
        uint32_t a[MT][2][8];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (xok[m][h]) {
                    const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(xrow[m][h] + k));
                    const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(xrow[m][h] + k + 8));
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        a[m][h][i] = bf2h(word(u0, i));
                        a[m][h][4 + i] = bf2h(word(u1, i));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) a[m][h][i] = 0u;
                }
            }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < kMmNT; ++q) {
                const uint32_t wd = word(wv[q], i);
                const uint32_t b0 = e4m3x2h(wd), b1 = e4m3x2h(wd >> 16);
#pragma unroll
                for (int m = 0; m < MT; ++m) mma16816(acc[m][q], a[m][0][2 * i], a[m][1][2 * i], a[m][0][2 * i + 1], a[m][1][2 * i + 1], b0, b1);
            }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int q = 0; q < kMmNT; ++q) {
            red[warp][m * 16 + g][q * 8 + 2 * t] = acc[m][q][0];
            red[warp][m * 16 + g][q * 8 + 2 * t + 1] = acc[m][q][1];
            red[warp][m * 16 + 8 + g][q * 8 + 2 * t] = acc[m][q][2];
            red[warp][m * 16 + 8 + g][q * 8 + 2 * t + 1] = acc[m][q][3];
        }
    __syncthreads();
    for (int i = threadIdx.x; i < MT * 16 * kMmNT * 8; i += blockDim.x) {
        const int r = i / (kMmNT * 8), col = i % (kMmNT * 8), n = n0 + col;
        if (r >= rows || n >= N) continue;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kMmWarps; ++w) s += red[w][r][col];
        if constexpr (F32)
            static_cast<float*>(out)[static_cast<size_t>(r) * ldo + n] = s * __ldg(scale + n);
        else
            static_cast<uint16_t*>(out)[static_cast<size_t>(r) * ldo + n] = tobf(s * __ldg(scale + n));
    }
}

}  // namespace ink2s

#define TF_INK2S_MM8(MT)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256) tf_ink2s_mm8_m##MT(const uint16_t* __restrict__ x, int ldx,     \
        const uint8_t* __restrict__ W, const float* __restrict__ scale, uint16_t* __restrict__ out, int ldo, int rows, \
        int N, int K) {                                                                                                \
        ink2s::mm8<MT>(x, ldx, W, scale, out, ldo, rows, N, K);                                                        \
    }
TF_INK2S_MM8(1)
TF_INK2S_MM8(2)

// TF_INKLING2_DSPARK_TP2: a rank's fp32 partial of a split-K projection (o over its query heads, down over its
// intermediate columns), codes [n][K] sliced from the whole weight's e4m3 rows with the whole row's scale.
#define TF_INK2S_MM8F(MT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) tf_ink2s_mm8f_m##MT(const uint16_t* __restrict__ x, int ldx,    \
        const uint8_t* __restrict__ W, const float* __restrict__ scale, float* __restrict__ out, int ldo, int rows,    \
        int N, int K) {                                                                                                \
        ink2s::mm8<MT, true>(x, ldx, W, scale, out, ldo, rows, N, K);                                                  \
    }
TF_INK2S_MM8F(1)
TF_INK2S_MM8F(2)

// ---- TF_INKLING2_DSPARK_TP2: the drafter split over two ranks ----------------------------------------------------

// tf_ink2s_resnorm over a projection gathered as fp32 partials: x = bf16(parts[0] + parts[1] + ...) in rank order
// (every rank adds the same partials in the same order, so every rank's rows are the same bits), then sigma = x +
// resid, new_resid = bf16(sigma), out = bf16(RMSNorm(sigma) * w). parts [P][rows][C], `stride` elements apart.
// resid may be new_resid (in place). Block a row.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_resnorm_parts(const float* __restrict__ parts, long long stride, int P,
                                                                         const uint16_t* resid, const uint16_t* __restrict__ w,
                                                                         uint16_t* new_resid, uint16_t* __restrict__ out, int C,
                                                                         float eps) {
    using namespace ink2s;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < C; d += blockDim.x) {
        const size_t at = row * C + d;
        float y = parts[at];
        for (int p = 1; p < P; ++p) y += parts[p * stride + at];
        const float s = bfr(y) + bf(resid[at]);
        ss += s * s;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    for (int d = threadIdx.x; d < C; d += blockDim.x) {
        const size_t at = row * C + d;
        float y = parts[at];
        for (int p = 1; p < P; ++p) y += parts[p * stride + at];
        const float s = bfr(y) + bf(resid[at]);
        new_resid[at] = tobf(s);
        out[at] = tobf(s * r * bf(w[d]));
    }
}

// TF_INKLING2_RESNORM_PARTS_C: tf_ink2s_resnorm_parts at P = 2, C = 4608 (18 columns a thread), each column's s kept in
// a register between the sum-of-squares and output passes instead of re-reading both partials and resid: the same s
// bits, ss order and outputs (resid in place stays safe: a thread reads its columns before it writes them).
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_resnorm_parts_c(const float* __restrict__ parts, long long stride, int P,
                                                                           const uint16_t* resid, const uint16_t* __restrict__ w,
                                                                           uint16_t* new_resid, uint16_t* __restrict__ out, int C,
                                                                           float eps) {
    using namespace ink2s;
    constexpr int CF = 4608, NI = CF / 256;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    float sv[NI];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const size_t at = row * CF + threadIdx.x + i * 256;
        float y = parts[at];
        y += parts[stride + at];
        const float s = bfr(y) + bf(resid[at]);
        sv[i] = s;
        ss += s * s;
    }
    const float r = rsqrtf(blockSum(ss, sh) / CF + eps);
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int d = threadIdx.x + i * 256;
        const size_t at = row * CF + d;
        new_resid[at] = tobf(sv[i]);
        out[at] = tobf(sv[i] * r * bf(w[d]));
    }
}

// A held stream's best of this rank's vocabulary rows from tf_ink2s_pick_part's parts: (value, lo + id) to mine[y]
// ((-inf, INT_MAX) when none beats -inf). The ranks then gather `mine` and tf_ink2s_pick_join picks. Block a stream.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_pick_local(const float2* __restrict__ part, int parts, int lo,
                                                                      float2* __restrict__ mine) {
    using namespace ink2s;
    part += static_cast<size_t>(blockIdx.x) * parts;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < parts; i += blockDim.x) better(bv, bi, part[i].x, __float_as_int(part[i].y));
    blockBest(bv, bi);
    if (threadIdx.x == 0) mine[blockIdx.x] = make_float2(bv, __int_as_float(bi == 0x7fffffff ? bi : lo + bi));
}

// walks[y][j + 1] = the best of every rank's (value, global id) for stream y (all [P][stride], n streams a rank):
// the greatest value, the lowest id among equals, as tf_ink2s_pick over the whole vocabulary (the ranks' rows are
// disjoint, so the same pick); 0 when no rank's beats -inf. One warp.
extern "C" __global__ void __launch_bounds__(32) tf_ink2s_pick_join(const float2* __restrict__ all, int P, int stride, int n,
                                                                    const unsigned long long* __restrict__ walks, int j) {
    using namespace ink2s;
    for (int y = threadIdx.x; y < n; y += blockDim.x) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int p = 0; p < P; ++p) better(bv, bi, all[p * stride + y].x, __float_as_int(all[p * stride + y].y));
        reinterpret_cast<int*>(walks[y])[j + 1] = bi == 0x7fffffff ? 0 : bi;
    }
}

// phi bf16 [V][256] as e4m3 rows at amax_v / 448 (codes [V][256], scales [V]): the walk reads half the bytes a step.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_phi8(const uint16_t* __restrict__ phi, uint8_t* __restrict__ out,
                                                                float* __restrict__ scales, int nv) {
    using namespace ink2s;
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= nv) return;
    const uint4 pv = reinterpret_cast<const uint4*>(phi + static_cast<size_t>(v) * 256)[lane];
    float f[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = word(pv, i);
        f[2 * i] = bf(static_cast<uint16_t>(w & 0xffffu));
        f[2 * i + 1] = bf(static_cast<uint16_t>(w >> 16));
    }
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(f[i]));
    m = tf_common::warp_max(m);
    const float sc = m > 0.0f ? m / 448.0f : 1.0f, inv = 1.0f / sc;
    uint32_t q[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i)
        q[i / 4] |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f[i] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * (i % 4));
    reinterpret_cast<uint2*>(out + static_cast<size_t>(v) * 256)[lane] = make_uint2(q[0], q[1]);
    if (lane == 0) scales[v] = sc;
}

// tf_ink2s_vocab over the FP8 phi for n held streams at once (phi read once a step): stream st's logits
// softcap(bf16(base_st + bf16(beta + scale_v * phi8_v . latent_st))), -inf past `valid`; base rows base_stride apart,
// latents [n][256], out rows nv apart. A warp a token.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_vocab8(const uint16_t* __restrict__ base, long long base_stride,
                                                                  const uint16_t* __restrict__ latent, const uint8_t* __restrict__ phi,
                                                                  const float* __restrict__ scales, const uint16_t* __restrict__ beta,
                                                                  float cap, int valid, int nv, int n, float* __restrict__ out) {
    using namespace ink2s;
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= nv) return;
    const uint2 pv = reinterpret_cast<const uint2*>(phi + static_cast<size_t>(v) * 256)[lane];
    float p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(((i < 2 ? pv.x : pv.y) >> (16 * (i % 2))) & 0xffffu), __NV_E4M3);
        p[2 * i] = __half2float(__half(__half_raw{r.x}));
        p[2 * i + 1] = __half2float(__half(__half_raw{r.y}));
    }
    const float bt = bf(beta[v]), sc = scales[v];
    for (int st = 0; st < n; ++st) {
        const uint4 lv = reinterpret_cast<const uint4*>(latent + static_cast<size_t>(st) * 256)[lane];
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = word(lv, i);
            s += p[2 * i] * bf(static_cast<uint16_t>(w & 0xffffu));
            s += p[2 * i + 1] * bf(static_cast<uint16_t>(w >> 16));
        }
        s = tf_common::warp_sum(s) * sc;
        if (lane == 0) {
            const float b = bfr(s + bt);
            const float xv = bfr(bf(base[st * base_stride + v]) + b);
            out[static_cast<size_t>(st) * nv + v] = v < valid ? bfr(tanhf(xv / cap) * cap) : -INFINITY;
        }
    }
}

// ---- TF_INKLING2_DSPARK_CHANCES: each greedy draft's probability under the drafter (read only; picks unchanged) ----
// Defined last, so the other kernels' SASS stays as it was.

// sums[y][b] = sum over block b's 4,096 logits of exp(x - m_b), m_b the block's best from tf_ink2s_pick_part (0 when
// m_b is -inf). Grid (parts, held streams), 256 threads.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_lse_part(const float* __restrict__ x, long long x_stride, int n,
                                                                    const float2* __restrict__ part, float* __restrict__ sums) {
    __shared__ float red[8];
    x += static_cast<size_t>(blockIdx.y) * x_stride;
    const size_t at = static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
    const float m = part[at].x;
    float s = 0.0f;
    const int base = blockIdx.x * 4096;
    if (m != -INFINITY)
        for (int i = base + threadIdx.x; i < min(n, base + 4096); i += blockDim.x) s += __expf(x[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += red[w];
        sums[at] = t;
    }
}

// This rank's softmax denominator for stream y relative to its best: S = sum_b sums_b * exp(m_b - M), into out[y]
// (beside `mine`'s (value, id) pairs in the gathered chunk). A block a stream, 32 threads.
extern "C" __global__ void __launch_bounds__(32) tf_ink2s_lse_local(const float2* __restrict__ part, const float* __restrict__ sums,
                                                                    int parts, float* __restrict__ out) {
    part += static_cast<size_t>(blockIdx.x) * parts;
    sums += static_cast<size_t>(blockIdx.x) * parts;
    float M = -INFINITY;
    for (int i = threadIdx.x; i < parts; i += 32) M = fmaxf(M, part[i].x);
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    float s = 0.0f;
    if (M != -INFINITY)
        for (int i = threadIdx.x; i < parts; i += 32) if (part[i].x != -INFINITY) s += sums[i] * __expf(part[i].x - M);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

// chances[y][j] = 1 / sum_p S_p * exp(v_p - V): the drafter's probability of the token tf_ink2s_pick_join picked,
// from every rank's (value, id) at all[p * stride + y] and its S at sums[p * sstride + y]. One warp.
extern "C" __global__ void __launch_bounds__(32) tf_ink2s_chance_join(const float2* __restrict__ all, int P, int stride,
                                                                      const float* __restrict__ sums, int sstride, int n,
                                                                      float* __restrict__ chances, int cstride, int j) {
    for (int y = threadIdx.x; y < n; y += blockDim.x) {
        float V = -INFINITY;
        for (int p = 0; p < P; ++p) V = fmaxf(V, all[p * stride + y].x);
        float s = 0.0f;
        if (V != -INFINITY)
            for (int p = 0; p < P; ++p) if (all[p * stride + y].x != -INFINITY) s += sums[p * sstride + y] * __expf(all[p * stride + y].x - V);
        chances[y * cstride + j] = s > 0.0f ? 1.0f / s : 0.0f;
    }
}

// TF_INKLING2_DSPARK_ATTN_FIXED: tf_ink2s_attn with Small's 48 query rows a key head and a complete tile's 32 keys as
// compile-time counts (a partial last tile, and any other query count, keep the run-time loops). The same products,
// sums, max, exps and PV in the same order: tf_ink2s_attn's bits.
namespace ink2s {
template <int NQ, int NK>
__device__ __forceinline__ void attnTileFixed(const AttnArgs& a, float (&sq)[kMaxQ][kD], uint16_t (&sk)[kKT][kD + 2],
                                              uint16_t (&sv)[kKT][kD], float (&sp)[kMaxQ][kKT], float* sm, float* sl, float* sa,
                                              float (&o)[kMaxQ / 2], int nq_rt, int nk_rt, int tid, int d, int half) {
    const int nq = NQ ? NQ : nq_rt, nk = NK ? NK : nk_rt;
    for (int idx = tid; idx < nq * kKT; idx += 256) {
        const int qi = idx / kKT, kk = idx % kKT;
        float s = -INFINITY;
        if (NK || kk < nk) {
            s = 0.0f;
#pragma unroll 16
            for (int dd = 0; dd < kD; ++dd) s += sq[qi][dd] * bf(sk[kk][dd]);
            s *= a.scale;
        }
        sp[qi][kk] = s;
    }
    __syncthreads();
    for (int qi = tid; qi < nq; qi += 256) {
        float mx = sm[qi];
#pragma unroll
        for (int kk = 0; kk < (NK ? NK : kKT); ++kk) {
            if (NK || kk < nk) mx = fmaxf(mx, sp[qi][kk]);
        }
        const float al = expf(sm[qi] - mx);
        float sum = 0.0f;
#pragma unroll
        for (int kk = 0; kk < (NK ? NK : kKT); ++kk) {
            if (NK || kk < nk) {
                const float p = expf(sp[qi][kk] - mx);
                sp[qi][kk] = p;
                sum += p;
            }
        }
        sl[qi] = sl[qi] * al + sum;
        sm[qi] = mx;
        sa[qi] = al;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kMaxQ / 2; ++r) {
        const int qi = half * (kMaxQ / 2) + r;
        if (NQ ? qi < NQ : qi < nq) {
            float acc = o[r] * sa[qi];
#pragma unroll 8
            for (int kk = 0; kk < (NK ? NK : kKT); ++kk) {
                if (NK || kk < nk) acc += sp[qi][kk] * bf(sv[kk][d]);
            }
            o[r] = acc;
        }
    }
    __syncthreads();
}
}  // namespace ink2s

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_attn_f(AttnArgs a) {
    using namespace ink2s;
    __shared__ float sq[kMaxQ][kD];
    __shared__ uint16_t sk[kKT][kD + 2];   // 65-word rows: a warp's 32 keys at one dd fall in 32 banks
    __shared__ uint16_t sv[kKT][kD];
    __shared__ float sp[kMaxQ][kKT];
    __shared__ float sm[kMaxQ], sl[kMaxQ], sa[kMaxQ];
    const int j = blockIdx.y, c = a.c0 + blockIdx.x, tid = threadIdx.x;
    const int g = a.hq / a.hk, nq = a.T * g, nqt = a.T * a.hq;
    const int k0 = max(a.lo, c * kChunk), k1 = min(a.hi + 1, (c + 1) * kChunk);
    const int pbase = a.pt ? a.pt[a.slot * a.max_pages + c] * kChunk : -1;
    for (int idx = tid; idx < nq * kD; idx += blockDim.x) {
        const int qi = idx / kD, d = idx % kD;
        sq[qi][d] = bf(a.q[(static_cast<size_t>(qi / g) * a.hq + j * g + qi % g) * kD + d]);
    }
    for (int qi = tid; qi < nq; qi += blockDim.x) {
        sm[qi] = -INFINITY;
        sl[qi] = 0.0f;
    }
    const int d = tid & (kD - 1), half = tid >> 7;
    float o[kMaxQ / 2];
#pragma unroll
    for (int r = 0; r < kMaxQ / 2; ++r) o[r] = 0.0f;
    __syncthreads();
    for (int kt = k0; kt < k1; kt += kKT) {
        const int nk = min(kKT, k1 - kt);
        for (int idx = tid; idx < nk * kD; idx += blockDim.x) {
            const int kk = idx / kD, dd = idx % kD;
            const int rpos = pbase >= 0 ? pbase + ((kt + kk) & (kChunk - 1)) : ((kt + kk) % a.ring);
            const size_t at = (static_cast<size_t>(rpos) * a.hk + j) * kD + dd;
            sk[kk][dd] = a.kc[at];
            sv[kk][dd] = a.vc[at];
        }
        __syncthreads();
        if (nq == kMaxQ) {
            if (nk == kKT) {
                attnTileFixed<kMaxQ, kKT>(a, sq, sk, sv, sp, sm, sl, sa, o, nq, nk, tid, d, half);
            } else {
                attnTileFixed<kMaxQ, 0>(a, sq, sk, sv, sp, sm, sl, sa, o, nq, nk, tid, d, half);
            }
        } else {
            attnTileFixed<0, 0>(a, sq, sk, sv, sp, sm, sl, sa, o, nq, nk, tid, d, half);
        }
    }
#pragma unroll
    for (int r = 0; r < kMaxQ / 2; ++r) {
        const int qi = half * (kMaxQ / 2) + r;
        if (qi >= nq) continue;
        const size_t rh = static_cast<size_t>(blockIdx.x) * nqt + (qi / g) * a.hq + j * g + qi % g;
        a.po[rh * kD + d] = o[r];
        if (d == 0) {
            a.pml[rh * 2] = sm[qi];
            a.pml[rh * 2 + 1] = sl[qi];
        }
    }
}

// TF_INKLING2_DSPARK_ATTN_TC: Tensor Core DSpark hold attention (3 warps = 96 threads = 48 Q rows, KT=32 keys/tile,
// swizzled smem, cp.async overlapped K/V prefetch, ldmatrix4/ldmatrix4t, warp-local online softmax). 6x-13x faster
// than scalar tf_ink2s_attn_f on GB10 (1K..64K keys).
namespace ink2s_tc {
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    __trap();
#endif
}
__device__ __forceinline__ void ldmatrix4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    __trap();
#endif
}
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}
__device__ __forceinline__ uint32_t pack_bf2(float x, float y) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ int swz8(int row, int c8) { return c8 ^ (row & 7); }
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool ok) {
#if __CUDA_ARCH__ >= 800
    const uint32_t a = smem_addr(dst);
    const int src_bytes = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(a), "l"(src), "r"(src_bytes));
#else
    __trap();
#endif
}
__device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
#endif
}
}  // namespace ink2s_tc

__device__ __forceinline__ void attn_tc_impl(AttnArgs a) {
    using namespace ink2s_tc;
    constexpr int D = ink2s::kD;
    constexpr int KT = 32;
    constexpr int D8 = D / 8;
    constexpr int NT = KT / 8;
    __shared__ __align__(16) uint4 sk[KT][D8];
    __shared__ __align__(16) uint4 sv[KT][D8];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int g = lane >> 2, t = lane & 3;
    const int j = blockIdx.y, c = a.c0 + blockIdx.x;
    const int grp = a.hq / a.hk, nq = a.T * grp, nqt = a.T * a.hq;
    const int k0 = max(a.lo, c * ink2s::kChunk), k1 = min(a.hi + 1, (c + 1) * ink2s::kChunk);
    const int pbase = a.pt ? a.pt[a.slot * a.max_pages + c] * ink2s::kChunk : -1;

    uint32_t qr[8][4];
    const int q0 = warp * 16 + g;
    const int q1 = warp * 16 + 8 + g;
    const uint16_t* qp0 = q0 < nq ? a.q + (static_cast<size_t>(q0 / grp) * a.hq + j * grp + q0 % grp) * D : nullptr;
    const uint16_t* qp1 = q1 < nq ? a.q + (static_cast<size_t>(q1 / grp) * a.hq + j * grp + q1 % grp) * D : nullptr;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c0 = k * 16 + 2 * t;
        const int c1 = c0 + 8;
        qr[k][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c0) : 0u;
        qr[k][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c0) : 0u;
        qr[k][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c1) : 0u;
        qr[k][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c1) : 0u;
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    auto issue_kv = [&](uint4 (&dst)[KT][D8], const uint16_t* base, int kt, int nk) {
        for (int idx = tid; idx < KT * D8; idx += 96) {
            const int kk = idx >> 4, c8 = idx & 15;
            const bool ok = kk < nk;
            const int r = ok ? (pbase >= 0 ? pbase + ((kt + kk) & (ink2s::kChunk - 1)) : (kt + kk) % a.ring) : 0;
            const uint16_t* src = base + (static_cast<size_t>(r) * a.hk + j) * D + c8 * 8;
            cp16z(&dst[kk][swz8(kk, c8)], src, ok);
        }
        cp_commit();
    };

    if (k0 < k1) issue_kv(sk, a.kc, k0, min(KT, k1 - k0));

    for (int kt = k0; kt < k1; kt += KT) {
        const int nk = min(KT, k1 - kt);
        issue_kv(sv, a.vc, kt, nk);
        cp_wait<1>();
        __syncthreads();

        float s[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c8 = 2 * k + ((lane >> 4) & 1);
#pragma unroll
            for (int np = 0; np < NT; np += 2) {
                const int row = np * 8 + (lane & 15);
                uint32_t b0, b1, b2, b3;
                ldmatrix4(b0, b1, b2, b3, smem_addr(&sk[row][swz8(row, c8)]));
                mma16816(s[np],     qr[k][0], qr[k][1], qr[k][2], qr[k][3], b0, b2);
                mma16816(s[np + 1], qr[k][0], qr[k][1], qr[k][2], qr[k][3], b1, b3);
            }
        }

        const int nxt = kt + KT;
        const bool has_nxt = nxt < k1;
        __syncthreads();
        if (has_nxt) issue_kv(sk, a.kc, nxt, min(KT, k1 - nxt));

        float nm0 = m0, nm1 = m1;
        if (nk == KT) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                s[n][0] *= a.scale; s[n][1] *= a.scale; s[n][2] *= a.scale; s[n][3] *= a.scale;
                nm0 = fmaxf(nm0, fmaxf(s[n][0], s[n][1]));
                nm1 = fmaxf(nm1, fmaxf(s[n][2], s[n][3]));
            }
        } else {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int c0 = n * 8 + 2 * t;
                s[n][0] = (c0 < nk) ? s[n][0] * a.scale : -INFINITY;
                s[n][1] = (c0 + 1 < nk) ? s[n][1] * a.scale : -INFINITY;
                s[n][2] = (c0 < nk) ? s[n][2] * a.scale : -INFINITY;
                s[n][3] = (c0 + 1 < nk) ? s[n][3] * a.scale : -INFINITY;
                nm0 = fmaxf(nm0, fmaxf(s[n][0], s[n][1]));
                nm1 = fmaxf(nm1, fmaxf(s[n][2], s[n][3]));
            }
        }
        nm0 = fmaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 1));
        nm0 = fmaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 2));
        nm1 = fmaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 1));
        nm1 = fmaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 2));

        const float al0 = expf(m0 - nm0), al1 = expf(m1 - nm1);
        m0 = nm0; m1 = nm1;
        l0 *= al0; l1 *= al1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i][0] *= al0; o[i][1] *= al0;
            o[i][2] *= al1; o[i][3] *= al1;
        }

        uint32_t pr[NT / 2][4];
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
            const float e00 = expf(s[np][0] - m0), e01 = expf(s[np][1] - m0);
            const float e02 = expf(s[np][2] - m1), e03 = expf(s[np][3] - m1);
            const float e10 = expf(s[np + 1][0] - m0), e11 = expf(s[np + 1][1] - m0);
            const float e12 = expf(s[np + 1][2] - m1), e13 = expf(s[np + 1][3] - m1);
            ps0 += e00 + e01 + e10 + e11;
            ps1 += e02 + e03 + e12 + e13;
            pr[np >> 1][0] = pack_bf2(e00, e01);
            pr[np >> 1][1] = pack_bf2(e02, e03);
            pr[np >> 1][2] = pack_bf2(e10, e11);
            pr[np >> 1][3] = pack_bf2(e12, e13);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 += ps0; l1 += ps1;

        if (has_nxt) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int kp = 0; kp < NT / 2; ++kp) {
            const int vrow = kp * 16 + (lane & 15);
#pragma unroll
            for (int nd = 0; nd < 16; nd += 2) {
                const int c8 = nd + ((lane >> 4) & 1);
                uint32_t b0, b1, b2, b3;
                ldmatrix4t(b0, b1, b2, b3, smem_addr(&sv[vrow][swz8(vrow, c8)]));
                mma16816(o[nd],     pr[kp][0], pr[kp][1], pr[kp][2], pr[kp][3], b0, b1);
                mma16816(o[nd + 1], pr[kp][0], pr[kp][1], pr[kp][2], pr[kp][3], b2, b3);
            }
        }
        if (has_nxt) __syncthreads();
    }

    if (q0 < nq) {
        const size_t rh0 = static_cast<size_t>(blockIdx.x) * nqt + (q0 / grp) * a.hq + j * grp + q0 % grp;
        float* dst0 = a.po + rh0 * D;
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            dst0[nd * 8 + 2 * t]     = o[nd][0];
            dst0[nd * 8 + 2 * t + 1] = o[nd][1];
        }
        if (t == 0) { a.pml[rh0 * 2] = m0; a.pml[rh0 * 2 + 1] = l0; }
    }
    if (q1 < nq) {
        const size_t rh1 = static_cast<size_t>(blockIdx.x) * nqt + (q1 / grp) * a.hq + j * grp + q1 % grp;
        float* dst1 = a.po + rh1 * D;
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            dst1[nd * 8 + 2 * t]     = o[nd][2];
            dst1[nd * 8 + 2 * t + 1] = o[nd][3];
        }
        if (t == 0) { a.pml[rh1 * 2] = m1; a.pml[rh1 * 2 + 1] = l1; }
    }
}

extern "C" __global__ void __launch_bounds__(96, 3) tf_ink2s_attn_tc(AttnArgs a) {
    attn_tc_impl(a);
}

// Fused DSpark vocab8 + pick_part + lse_part (and optional exact block top-K for filtered coupled Gumbel-max):
// computes softcapped logits over 1024-token chunks per block for up to 4 held streams without writing x.logits to DRAM.
// Grid (parts, 1), 256 threads (8 warps).
struct WalkSampleMeta {
    unsigned long long seed;
    float inv_t;
    unsigned base_pos;
    unsigned top_k;
    float top_p;
    float min_log;
    unsigned pad;
};
static_assert(sizeof(WalkSampleMeta) == 32, "WalkSampleMeta size");

constexpr int kDsparkTopK = 64;

struct DsparkCand {
    unsigned key;
    unsigned id;
};
static_assert(sizeof(DsparkCand) == 8, "DsparkCand size");

struct DsparkShardTopK {
    float local_max;
    float local_z;
    int win_id;
    unsigned count;
    DsparkCand cands[kDsparkTopK];
};
static_assert(sizeof(DsparkShardTopK) == 528, "DsparkShardTopK size");

__device__ __forceinline__ unsigned long long dspark_mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float dspark_uniform_h(unsigned long long seed_pos_h, unsigned id) {
    const unsigned long long x = dspark_mix(seed_pos_h ^ static_cast<unsigned long long>(id));
    return (static_cast<float>(static_cast<unsigned>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float dspark_race_uniform_h(unsigned long long seed_pos_h, unsigned id) {
    return fminf(dspark_uniform_h(seed_pos_h, id), __uint_as_float(0x3F7FFFFFu));
}

__device__ __forceinline__ unsigned dspark_key(float v) {
    const unsigned b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float dspark_val(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ bool dspark_is_filtered(const WalkSampleMeta& m) {
    return m.inv_t > 0.0f && (m.top_k > 0u || (m.top_p > 0.0f && m.top_p < 1.0f) || m.min_log > -1.0e20f);
}

__device__ __forceinline__ unsigned dspark_eff_k(const WalkSampleMeta& m) {
    return (m.top_k > 0u && m.top_k <= static_cast<unsigned>(kDsparkTopK)) ? m.top_k : static_cast<unsigned>(kDsparkTopK);
}

// Extract exact local top-K (K <= 64) from 1024 bf16 logits in sh_row[0..1023] for one block (256 threads = 4/thread).
__device__ __forceinline__ void dspark_block_extract_topk(const uint16_t* __restrict__ sh_row, int v0, int v1, int valid,
                                                          float inv_t, unsigned req_k, DsparkCand* __restrict__ dst) {
    using namespace ink2s;
    __shared__ unsigned wk[8], wi[8];
    __shared__ unsigned s_win_i;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int lim = min(v1, valid);
    const unsigned base_i = static_cast<unsigned>(v0 + t);
    auto load_k = [&](int m) -> unsigned {
        const int idx = t + m * 256;
        const int gv = v0 + idx;
        if (gv < lim) {
            const float v = bf(sh_row[idx]) * inv_t;
            return isnan(v) ? 0u : dspark_key(v);
        }
        return 0u;
    };
    unsigned tk0 = load_k(0), tk1 = load_k(1), tk2 = load_k(2), tk3 = load_k(3);
    for (unsigned r = 0u; r < req_k; ++r) {
        unsigned bk = 0u, bi = 0xFFFFFFFFu;
        if (tk0 > 0u) { bk = tk0; bi = base_i; }
        if (tk1 > bk) { bk = tk1; bi = base_i + 256u; }
        if (tk2 > bk) { bk = tk2; bi = base_i + 512u; }
        if (tk3 > bk) { bk = tk3; bi = base_i + 768u; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned ok = __shfl_xor_sync(0xffffffffu, bk, off);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
        }
        if (lane == 0) {
            wk[warp] = bk;
            wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            unsigned gk = lane < 8 ? wk[lane] : 0u;
            unsigned gi = lane < 8 ? wi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const unsigned ok = __shfl_xor_sync(0xffffffffu, gk, off);
                const unsigned oi = __shfl_xor_sync(0xffffffffu, gi, off);
                if (ok > gk || (ok == gk && oi < gi)) { gk = ok; gi = oi; }
            }
            if (lane == 0) {
                s_win_i = gi;
                dst[r] = DsparkCand{gk, gi};
            }
        }
        __syncthreads();
        const unsigned wi_bc = s_win_i;
        if (wi_bc == base_i) tk0 = 0u;
        else if (wi_bc == base_i + 256u) tk1 = 0u;
        else if (wi_bc == base_i + 512u) tk2 = 0u;
        else if (wi_bc == base_i + 768u) tk3 = 0u;
        __syncthreads();
    }
    if (t < kDsparkTopK && static_cast<unsigned>(t) >= req_k) {
        dst[t] = DsparkCand{0u, 0xFFFFFFFFu};
    }
}

template <bool FILTERED>
__device__ __forceinline__ void vocab8_pick_impl(const uint16_t* __restrict__ base, long long base_stride,
                                                 const uint16_t* __restrict__ latent, const uint8_t* __restrict__ phi,
                                                 const float* __restrict__ scales, const uint16_t* __restrict__ beta,
                                                 float cap, int valid, int nv, int n,
                                                 float2* __restrict__ picks, float* __restrict__ sums,
                                                 const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo,
                                                 DsparkCand* __restrict__ topk_parts) {
    using namespace ink2s;
    constexpr int kTile = 1024;
    constexpr int kMaxSt = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int parts = gridDim.x;
    const int v0 = static_cast<int>(blockIdx.x) * kTile;
    const int v1 = min(nv, v0 + kTile);

    __shared__ uint16_t sh_val[FILTERED ? kMaxSt : 1][FILTERED ? kTile : 1];
    if constexpr (FILTERED) {
#pragma unroll
        for (int st = 0; st < kMaxSt; ++st) {
            if (st < n) {
#pragma unroll
                for (int m = 0; m < 4; ++m) sh_val[st][threadIdx.x + m * 256] = static_cast<uint16_t>(0xff80u);
            }
        }
    }

    __shared__ float sh_lat[kMaxSt][256];
#pragma unroll
    for (int st = 0; st < kMaxSt; ++st) {
        if (st < n && warp == 0) {
            const uint4 lv = reinterpret_cast<const uint4*>(latent + static_cast<size_t>(st) * 256)[lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t w = word(lv, i);
                sh_lat[st][lane * 8 + 2 * i]     = bf(static_cast<uint16_t>(w & 0xffffu));
                sh_lat[st][lane * 8 + 2 * i + 1] = bf(static_cast<uint16_t>(w >> 16));
            }
        }
    }

    __shared__ unsigned long long sp_hash[kMaxSt];
    __shared__ float sp_invt[kMaxSt];
    __shared__ unsigned sp_filt[kMaxSt];
    __shared__ unsigned sp_reqk[kMaxSt];
    if (threadIdx.x < static_cast<unsigned>(n)) {
        const int st = static_cast<int>(threadIdx.x);
        const float it = smeta ? smeta[st].inv_t : 0.0f;
        sp_invt[st] = it;
        const bool filt = FILTERED && smeta && dspark_is_filtered(smeta[st]);
        sp_filt[st] = filt ? 1u : 0u;
        sp_reqk[st] = filt ? dspark_eff_k(smeta[st]) : 0u;
        if (it > 0.0f && !filt) {
            unsigned long long h = dspark_mix(smeta[st].seed + 0x9E3779B97F4A7C15ull);
            h = dspark_mix(h ^ (static_cast<unsigned long long>(smeta[st].base_pos + static_cast<unsigned>(step_j)) * 0xD1B54A32D192ED03ull));
            sp_hash[st] = h;
        } else {
            sp_hash[st] = 0ull;
        }
    }
    __syncthreads();

    float bv[kMaxSt], lse[kMaxSt];
    int bi[kMaxSt];
#pragma unroll
    for (int st = 0; st < kMaxSt; ++st) {
        bv[st] = -INFINITY;
        bi[st] = 0x7fffffff;
        lse[st] = 0.0f;
    }

    // 4 batches of 32 vocab items per warp (= 128 items/warp, 1024 items/block): all 32 lanes run tanhf + __expf in parallel!
    for (int vb = v0 + warp; vb < v1; vb += 8 * 32) {
        float my_s[kMaxSt];
#pragma unroll
        for (int st = 0; st < kMaxSt; ++st) my_s[st] = 0.0f;
        const int my_v = vb + 8 * lane;
        for (int k = 0; k < 32; ++k) {
            const int v = vb + 8 * k;
            if (v >= v1) break;
            const uint2 pv = reinterpret_cast<const uint2*>(phi + static_cast<size_t>(v) * 256)[lane];
            float p[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(
                    static_cast<__nv_fp8x2_storage_t>(((i < 2 ? pv.x : pv.y) >> (16 * (i % 2))) & 0xffffu), __NV_E4M3);
                p[2 * i]     = __half2float(__half(__half_raw{r.x}));
                p[2 * i + 1] = __half2float(__half(__half_raw{r.y}));
            }
#pragma unroll
            for (int st = 0; st < kMaxSt; ++st) {
                if (st < n) {
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) s += p[i] * sh_lat[st][lane * 8 + i];
                    s = tf_common::warp_sum(s);
                    if (lane == k) my_s[st] = s;
                }
            }
        }
        if (my_v < v1 && my_v < valid) {
            const float bt = bf(beta[my_v]), sc = scales[my_v];
#pragma unroll
            for (int st = 0; st < kMaxSt; ++st) {
                if (st < n) {
                    const float b = bfr(my_s[st] * sc + bt);
                    const float xv = bfr(bf(base[static_cast<size_t>(st) * base_stride + my_v]) + b);
                    const float val = bfr(tanhf(xv / cap) * cap);
                    const float inv_t = sp_invt[st];
                    float score = val;
                    if constexpr (FILTERED) {
                        if (sp_filt[st]) {
                            sh_val[st][my_v - v0] = tobf(val);
                            score = val * inv_t;
                        } else if (inv_t > 0.0f) {
                            const unsigned gid = static_cast<unsigned>(col_lo + my_v);
                            const float u = dspark_race_uniform_h(sp_hash[st], gid);
                            score = val * inv_t - logf(-logf(u));
                        }
                    } else {
                        if (inv_t > 0.0f) {
                            const unsigned gid = static_cast<unsigned>(col_lo + my_v);
                            const float u = dspark_race_uniform_h(sp_hash[st], gid);
                            score = val * inv_t - logf(-logf(u));
                        }
                    }
                    if (score > bv[st]) {
                        if (sums) lse[st] = (bv[st] == -INFINITY ? 0.0f : (isfinite(score) ? lse[st] * __expf(bv[st] - score) : 0.0f)) + 1.0f;
                        bv[st] = score;
                        bi[st] = my_v;
                    } else {
                        if (score == bv[st] && my_v < bi[st]) bi[st] = my_v;
                        if (sums && bv[st] != -INFINITY) lse[st] += (score == bv[st] ? 1.0f : __expf(score - bv[st]));
                    }
                }
            }
        }
    }

    __shared__ float sv[kMaxSt][8];
    __shared__ int si[kMaxSt][8];
    __shared__ float sl[kMaxSt][8];
#pragma unroll
    for (int st = 0; st < kMaxSt; ++st) {
        if (st < n) {
            float m = bv[st];
            int mi = bi[st];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float om = __shfl_xor_sync(0xffffffffu, m, off);
                int omi = __shfl_xor_sync(0xffffffffu, mi, off);
                better(m, mi, om, omi);
            }
            float ls = 0.0f;
            if (sums) {
                if (bv[st] != -INFINITY && m != -INFINITY) {
                    ls = (bv[st] == m) ? lse[st] : (isfinite(m) ? lse[st] * __expf(bv[st] - m) : 0.0f);
                }
                ls = tf_common::warp_sum(ls);
            }
            if (lane == 0) {
                sv[st][warp] = m;
                si[st][warp] = mi;
                sl[st][warp] = ls;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < n) {
        const int st = lane;
        float m = -INFINITY;
        int mi = 0x7fffffff;
#pragma unroll
        for (int w = 0; w < 8; ++w) better(m, mi, sv[st][w], si[st][w]);
        picks[static_cast<size_t>(st) * parts + blockIdx.x] = make_float2(m, __int_as_float(mi));
        if (sums) {
            float t = 0.0f;
            if (m != -INFINITY) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (sv[st][w] != -INFINITY) {
                        t += (sv[st][w] == m) ? sl[st][w] : (isfinite(m) ? sl[st][w] * __expf(sv[st][w] - m) : 0.0f);
                    }
                }
            }
            sums[static_cast<size_t>(st) * parts + blockIdx.x] = t;
        }
    }
    if constexpr (FILTERED) {
        __syncthreads();
        for (int st = 0; st < n; ++st) {
            if (sp_filt[st]) {
                DsparkCand* dst = topk_parts + (static_cast<size_t>(st) * parts + blockIdx.x) * kDsparkTopK;
                dspark_block_extract_topk(sh_val[st], v0, v1, valid, sp_invt[st], sp_reqk[st], dst);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2s_vocab8_pick(const uint16_t* __restrict__ base, long long base_stride,
                     const uint16_t* __restrict__ latent, const uint8_t* __restrict__ phi,
                     const float* __restrict__ scales, const uint16_t* __restrict__ beta,
                     float cap, int valid, int nv, int n,
                     float2* __restrict__ picks, float* __restrict__ sums,
                     const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo) {
    vocab8_pick_impl<false>(base, base_stride, latent, phi, scales, beta, cap, valid, nv, n, picks, sums, smeta, step_j, col_lo, nullptr);
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_ink2s_vocab8_topk(const uint16_t* __restrict__ base, long long base_stride,
                     const uint16_t* __restrict__ latent, const uint8_t* __restrict__ phi,
                     const float* __restrict__ scales, const uint16_t* __restrict__ beta,
                     float cap, int valid, int nv, int n,
                     float2* __restrict__ picks, float* __restrict__ sums,
                     const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo,
                     DsparkCand* __restrict__ topk_parts) {
    vocab8_pick_impl<true>(base, base_stride, latent, phi, scales, beta, cap, valid, nv, n, picks, sums, smeta, step_j, col_lo, topk_parts);
}

// ---- TF_INKLING2_DSPARK_Q4: symmetric group-128 INT4 DSpark layers & draft head (sm_80+) --------------------------

namespace ink2s_q4 {

__device__ __forceinline__ uint32_t i4x2_to_bf16x2(uint32_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Bit-exact LOP3/magic-bias unpack (0x4300 = 128.0, ULP=1.0 -> subtract 136.0 = 0x4308 -> signed [-8, +7]).
    const uint32_t w = byte | (byte << 12);
    uint32_t v, r;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x43004300, 0xEA;" : "=r"(v) : "r"(w));
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(0x43084308u));
    return r;
#else
    const float f0 = static_cast<float>(static_cast<int>(byte & 0xfu) - 8);
    const float f1 = static_cast<float>(static_cast<int>((byte >> 4) & 0xfu) - 8);
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(f0), "f"(f1));
    return r;
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    __trap();
#endif
}

template <int MT, bool OUT_F32 = false>
__device__ __forceinline__ void q4_tc_body(const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W,
                                           const float* __restrict__ scale, void* __restrict__ out, int ldo,
                                           int rows, int N, int K) {
    constexpr int WK = 8, NT = 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int c0 = static_cast<int>(blockIdx.x) * 16;
    const int ng = K >> 7;
    __shared__ __align__(16) uint8_t wsh[WK][8][80];  // 64B payload + 16B pad (16B-aligned, zero bank conflicts)
    __shared__ float red[WK][MT * 16][16];

    const uint16_t* xr0[MT];
    const uint16_t* xr1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        xr0[m] = (m * 16 + g < rows) ? x + static_cast<size_t>(m * 16 + g) * ldx : nullptr;
        xr1[m] = (m * 16 + 8 + g < rows) ? x + static_cast<size_t>(m * 16 + 8 + g) * ldx : nullptr;
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][i][c] = 0.0f;

    for (int grp = warp; grp < ng; grp += WK) {
        const int k0 = grp << 7;
        uint32_t a[MT][8][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint32_t* p0 = xr0[m] ? reinterpret_cast<const uint32_t*>(xr0[m] + k0) : nullptr;
            const uint32_t* p1 = xr1[m] ? reinterpret_cast<const uint32_t*>(xr1[m] + k0) : nullptr;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                a[m][kt][0] = p0 ? __ldg(p0 + kt * 8 + t) : 0u;
                a[m][kt][1] = p1 ? __ldg(p1 + kt * 8 + t) : 0u;
                a[m][kt][2] = p0 ? __ldg(p0 + kt * 8 + 4 + t) : 0u;
                a[m][kt][3] = p1 ? __ldg(p1 + kt * 8 + 4 + t) : 0u;
            }
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            const int col = c0 + i * 8 + g;
            const bool ok = col < N;
            const uint8_t* wp = W + static_cast<size_t>(ok ? col : 0) * (K >> 1) + (grp << 6);
            const float s = ok ? __ldg(scale + static_cast<size_t>(col) * ng + grp) : 0.0f;
            const uint4 u0 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(wsh[warp][g] + t * 16) = u0;
            __syncwarp();
            const uint8_t* row8 = wsh[warp][g];
            const float s0 = __shfl_sync(0xffffffffu, s, (2 * t) << 2);
            const float s1 = __shfl_sync(0xffffffffu, s, (2 * t + 1) << 2);
            float f[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) f[m][0] = f[m][1] = f[m][2] = f[m][3] = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint32_t b0 = i4x2_to_bf16x2(row8[kt * 8 + t]);
                const uint32_t b1 = i4x2_to_bf16x2(row8[kt * 8 + 4 + t]);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_bf16(f[m], a[m][kt][0], a[m][kt][1], a[m][kt][2], a[m][kt][3], b0, b1);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m][i][0] += f[m][0] * s0;
                acc[m][i][1] += f[m][1] * s1;
                acc[m][i][2] += f[m][2] * s0;
                acc[m][i][3] += f[m][3] * s1;
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            red[warp][m * 16 + g][i * 8 + 2 * t] = acc[m][i][0];
            red[warp][m * 16 + g][i * 8 + 2 * t + 1] = acc[m][i][1];
            red[warp][m * 16 + 8 + g][i * 8 + 2 * t] = acc[m][i][2];
            red[warp][m * 16 + 8 + g][i * 8 + 2 * t + 1] = acc[m][i][3];
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < MT * 16 * 16; idx += 256) {
        const int r = idx >> 4, cl = idx & 15, col = c0 + cl;
        if (r < rows && col < N) {
            float sum = red[0][r][cl];
#pragma unroll
            for (int w = 1; w < WK; ++w) sum += red[w][r][cl];
            if constexpr (OUT_F32) static_cast<float*>(out)[static_cast<size_t>(r) * ldo + col] = sum;
            else static_cast<uint16_t*>(out)[static_cast<size_t>(r) * ldo + col] = ink2s::tobf(sum);
        }
    }
}

// MT=4 (33..64 rows, B=5..8 DSpark hold): unions wsh (10.2 KiB) with 2-pass red (16.4 KiB) for >=2 CTAs/SM,
// loops kt=0..7 outer loading a[4][4] once per kt and hoisting i4x2_to_bf16x2 once per (i, kt) with 0 B spills
// and 0-ULP bit-exact 8-warp reduction order.
template <bool OUT_F32 = false>
__device__ __forceinline__ void q4_tc_body_m4(const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W,
                                              const float* __restrict__ scale, void* __restrict__ out, int ldo,
                                              int rows, int N, int K) {
    constexpr int WK = 8, NT = 2, MT = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int c0 = static_cast<int>(blockIdx.x) * 16;
    const int ng = K >> 7;
    union Q4M4Smem {
        __align__(16) uint8_t wsh[NT][WK][8][80];  // 10,240 B
        float red[WK][32][16];                     // 16,384 B (2-pass epilogue)
    };
    __shared__ __align__(16) Q4M4Smem sh;

    const uint16_t* xr0[MT];
    const uint16_t* xr1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        xr0[m] = (m * 16 + g < rows) ? x + static_cast<size_t>(m * 16 + g) * ldx : nullptr;
        xr1[m] = (m * 16 + 8 + g < rows) ? x + static_cast<size_t>(m * 16 + 8 + g) * ldx : nullptr;
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][i][c] = 0.0f;

    for (int grp = warp; grp < ng; grp += WK) {
        const int k0 = grp << 7;
        float s0[NT], s1[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            const int col = c0 + i * 8 + g;
            const bool ok = col < N;
            const uint8_t* wp = W + static_cast<size_t>(ok ? col : 0) * (K >> 1) + (grp << 6);
            const float s = ok ? __ldg(scale + static_cast<size_t>(col) * ng + grp) : 0.0f;
            const uint4 u0 = ok ? __ldg(reinterpret_cast<const uint4*>(wp + t * 16)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sh.wsh[i][warp][g] + t * 16) = u0;
            s0[i] = __shfl_sync(0xffffffffu, s, (2 * t) << 2);
            s1[i] = __shfl_sync(0xffffffffu, s, (2 * t + 1) << 2);
        }
        __syncwarp();
        float f[MT][NT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c) f[m][i][c] = 0.0f;
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint32_t* p0 = xr0[m] ? reinterpret_cast<const uint32_t*>(xr0[m] + k0) : nullptr;
                const uint32_t* p1 = xr1[m] ? reinterpret_cast<const uint32_t*>(xr1[m] + k0) : nullptr;
                a[m][0] = p0 ? __ldg(p0 + kt * 8 + t) : 0u;
                a[m][1] = p1 ? __ldg(p1 + kt * 8 + t) : 0u;
                a[m][2] = p0 ? __ldg(p0 + kt * 8 + 4 + t) : 0u;
                a[m][3] = p1 ? __ldg(p1 + kt * 8 + 4 + t) : 0u;
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const uint8_t* row8 = sh.wsh[i][warp][g];
                const uint32_t b0 = i4x2_to_bf16x2(row8[kt * 8 + t]);
                const uint32_t b1 = i4x2_to_bf16x2(row8[kt * 8 + 4 + t]);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_bf16(f[m][i], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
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
    }
    __syncthreads();  // all warps finished reading sh.wsh before writing sh.red
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1) __syncthreads();  // pass 0 consumers done before pass 1 writes sh.red
#pragma unroll
        for (int lm = 0; lm < 2; ++lm) {
            const int m = half * 2 + lm;
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                sh.red[warp][lm * 16 + g][i * 8 + 2 * t] = acc[m][i][0];
                sh.red[warp][lm * 16 + g][i * 8 + 2 * t + 1] = acc[m][i][1];
                sh.red[warp][lm * 16 + 8 + g][i * 8 + 2 * t] = acc[m][i][2];
                sh.red[warp][lm * 16 + 8 + g][i * 8 + 2 * t + 1] = acc[m][i][3];
            }
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < 32 * 16; idx += 256) {
            const int lr = idx >> 4, cl = idx & 15;
            const int r = half * 32 + lr, col = c0 + cl;
            if (r < rows && col < N) {
                float sum = sh.red[0][lr][cl];
#pragma unroll
                for (int w = 1; w < WK; ++w) sum += sh.red[w][lr][cl];
                if constexpr (OUT_F32) static_cast<float*>(out)[static_cast<size_t>(r) * ldo + col] = sum;
                else static_cast<uint16_t*>(out)[static_cast<size_t>(r) * ldo + col] = ink2s::tobf(sum);
            }
        }
    }
}

}  // namespace ink2s_q4

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_quant_bf16(
    const uint16_t* __restrict__ W, uint8_t* __restrict__ codes, float* __restrict__ scale, int N, int K) {
    const int ng = K >> 7;
    const int gid = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gid >= N * ng) return;
    const int r = gid / ng, grp = gid % ng;
    const uint16_t* src = W + static_cast<size_t>(r) * K + (grp << 7) + lane * 4;
    float v[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = ink2s::bf(src[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float sc = amax * (1.0f / 7.0f);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = static_cast<uint32_t>(__float2int_rn(fminf(7.0f, fmaxf(-7.0f, v[i] * inv))) + 8);
    const uint16_t packed = static_cast<uint16_t>(q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
    *reinterpret_cast<uint16_t*>(codes + static_cast<size_t>(r) * (K >> 1) + (grp << 6) + lane * 2) = packed;
    if (lane == 0) scale[static_cast<size_t>(r) * ng + grp] = sc;
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_quant_q8(
    const int8_t* __restrict__ W, const float* __restrict__ w_scale, uint8_t* __restrict__ codes,
    float* __restrict__ scale, int N, int K) {
    const int ng = K >> 7;
    const int gid = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gid >= N * ng) return;
    const int r = gid / ng, grp = gid % ng;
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
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = static_cast<uint32_t>(__float2int_rn(fminf(7.0f, fmaxf(-7.0f, v[i] * inv))) + 8);
    const uint16_t packed = static_cast<uint16_t>(q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
    *reinterpret_cast<uint16_t*>(codes + static_cast<size_t>(r) * (K >> 1) + (grp << 6) + lane * 2) = packed;
    if (lane == 0) scale[static_cast<size_t>(r) * ng + grp] = qsc * ws;
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_tc_m1(
    const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W, const float* __restrict__ scale,
    uint16_t* __restrict__ out, int ldo, int rows, int N, int K) {
    ink2s_q4::q4_tc_body<1, false>(x, ldx, W, scale, out, ldo, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_tc_m2(
    const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W, const float* __restrict__ scale,
    uint16_t* __restrict__ out, int ldo, int rows, int N, int K) {
    ink2s_q4::q4_tc_body<2, false>(x, ldx, W, scale, out, ldo, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_tc_m4(
    const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W, const float* __restrict__ scale,
    uint16_t* __restrict__ out, int ldo, int rows, int N, int K) {
    ink2s_q4::q4_tc_body_m4<false>(x, ldx, W, scale, out, ldo, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_tc_f32_m1(
    const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ out, int ldo, int rows, int N, int K) {
    ink2s_q4::q4_tc_body<1, true>(x, ldx, W, scale, out, ldo, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_tc_f32_m2(
    const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ out, int ldo, int rows, int N, int K) {
    ink2s_q4::q4_tc_body<2, true>(x, ldx, W, scale, out, ldo, rows, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2s_q4_tc_f32_m4(
    const uint16_t* __restrict__ x, int ldx, const uint8_t* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ out, int ldo, int rows, int N, int K) {
    ink2s_q4::q4_tc_body_m4<true>(x, ldx, W, scale, out, ldo, rows, N, K);
}

// Fused DSpark vocab4 (group-128 symmetric INT4 phi) + pick_part + lse_part + coupled Gumbel sampling.
// Halves phi DRAM traffic vs vocab8_pick (128 B/row vs 256 B/row) with register-resident latents, preloaded float2
// scales, contiguous 32-row chunks, 32-lane parallel tanhf/__expf, and 0 B stack / 0 B spills across B = 1..4.
namespace ink2s_v4 {

__device__ __forceinline__ void vocab4_u4_n1(
    const uint16_t* __restrict__ base, const uint16_t* __restrict__ latent,
    const uint8_t* __restrict__ phi4, const float* __restrict__ scales,
    const uint16_t* __restrict__ beta, float cap, int valid, int nv,
    float2* __restrict__ picks, float* __restrict__ sums,
    const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo) {
    using namespace ink2s;
    constexpr int kTile = 1024;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub = lane >> 3, sl = lane & 7;
    const int grp = sl >> 2;
    const int v0 = static_cast<int>(blockIdx.x) * kTile;
    const int v1 = min(nv, v0 + kTile);

    float lat[32];
    const uint4* lptr = reinterpret_cast<const uint4*>(latent + sl * 32);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 lv = lptr[q];
        lat[8 * q + 0] = bf(static_cast<uint16_t>(lv.x & 0xffffu));
        lat[8 * q + 1] = bf(static_cast<uint16_t>(lv.x >> 16));
        lat[8 * q + 2] = bf(static_cast<uint16_t>(lv.y & 0xffffu));
        lat[8 * q + 3] = bf(static_cast<uint16_t>(lv.y >> 16));
        lat[8 * q + 4] = bf(static_cast<uint16_t>(lv.z & 0xffffu));
        lat[8 * q + 5] = bf(static_cast<uint16_t>(lv.z >> 16));
        lat[8 * q + 6] = bf(static_cast<uint16_t>(lv.w & 0xffffu));
        lat[8 * q + 7] = bf(static_cast<uint16_t>(lv.w >> 16));
    }

    const float inv_t = smeta ? smeta[0].inv_t : 0.0f;
    unsigned long long sp_hash = 0ull;
    if (inv_t > 0.0f) {
        unsigned long long h = dspark_mix(smeta[0].seed + 0x9E3779B97F4A7C15ull);
        sp_hash = dspark_mix(h ^ (static_cast<unsigned long long>(smeta[0].base_pos + static_cast<unsigned>(step_j)) * 0xD1B54A32D192ED03ull));
    }

    float bv = -INFINITY, lse = 0.0f;
    int bi = 0x7fffffff;
    const float2* scales2 = reinterpret_cast<const float2*>(scales);
    const int vw0 = v0 + warp * 128;
    const int vw1 = min(v1, vw0 + 128);

    for (int vb = vw0; vb < vw1; vb += 32) {
        const int my_v = vb + lane;
        const float2 sc_my = (my_v < vw1) ? __ldg(scales2 + my_v) : make_float2(0.0f, 0.0f);
        float my_s = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int v = vb + g * 4 + sub;
            const float sc0 = __shfl_sync(0xffffffffu, sc_my.x, g * 4 + sub);
            const float sc1 = __shfl_sync(0xffffffffu, sc_my.y, g * 4 + sub);
            const float sc = grp == 0 ? sc0 : sc1;
            float s = 0.0f;
            if (v < vw1) {
                const uint4 pv = __ldg(reinterpret_cast<const uint4*>(phi4 + static_cast<size_t>(v) * 128) + sl);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t pw = word(pv, q);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s += static_cast<float>(static_cast<int>((pw >> (4 * i)) & 0xfu) - 8) * lat[8 * q + i];
                    }
                }
                s *= sc;
            }
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            const float got = __shfl_sync(0xffffffffu, s, (lane & 3) * 8);
            if ((lane >> 2) == g) my_s = got;
        }
        if (my_v < vw1 && my_v < valid) {
            const float bt = bf(__ldg(beta + my_v));
            const float b = bfr(my_s + bt);
            const float xv = bfr(bf(__ldg(base + my_v)) + b);
            const float val = bfr(tanhf(xv / cap) * cap);
            float score = val;
            if (inv_t > 0.0f) {
                const float u = dspark_race_uniform_h(sp_hash, static_cast<unsigned>(col_lo + my_v));
                score = val * inv_t - logf(-logf(u));
            }
            if (score > bv) {
                if (sums) lse = (bv == -INFINITY ? 0.0f : (isfinite(score) ? lse * __expf(bv - score) : 0.0f)) + 1.0f;
                bv = score;
                bi = my_v;
            } else {
                if (score == bv && my_v < bi) bi = my_v;
                if (sums && bv != -INFINITY) lse += (score == bv ? 1.0f : __expf(score - bv));
            }
        }
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float sls[8];
    float m = bv;
    int mi = bi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        better(m, mi, __shfl_xor_sync(0xffffffffu, m, off), __shfl_xor_sync(0xffffffffu, mi, off));
    }
    float ls = 0.0f;
    if (sums) {
        ls = (bv != -INFINITY && m != -INFINITY) ? (bv == m ? lse : (isfinite(m) ? lse * __expf(bv - m) : 0.0f)) : 0.0f;
        ls = tf_common::warp_sum(ls);
    }
    if (lane == 0) {
        sv[warp] = m;
        si[warp] = mi;
        sls[warp] = ls;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float fm = -INFINITY;
        int fmi = 0x7fffffff;
#pragma unroll
        for (int w = 0; w < 8; ++w) better(fm, fmi, sv[w], si[w]);
        picks[blockIdx.x] = make_float2(fm, __int_as_float(fmi));
        if (sums) {
            float t = 0.0f;
            if (fm != -INFINITY) {
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    if (sv[w] != -INFINITY) t += (sv[w] == fm) ? sls[w] : (isfinite(fm) ? sls[w] * __expf(sv[w] - fm) : 0.0f);
            }
            sums[blockIdx.x] = t;
        }
    }
}

template <int N>
__device__ __forceinline__ void vocab4_w16(
    const uint16_t* __restrict__ base, long long base_stride,
    const uint16_t* __restrict__ latent, const uint8_t* __restrict__ phi4,
    const float* __restrict__ scales, const uint16_t* __restrict__ beta,
    float cap, int valid, int nv,
    float2* __restrict__ picks, float* __restrict__ sums,
    const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo) {
    using namespace ink2s;
    constexpr int kTile = 1024;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub = lane >> 4, sl = lane & 15;
    const int grp = sl >> 3;
    const int parts = gridDim.x;
    const int v0 = static_cast<int>(blockIdx.x) * kTile;
    const int v1 = min(nv, v0 + kTile);

    float lat[N][16];
#pragma unroll
    for (int st = 0; st < N; ++st) {
        const uint4* lp = reinterpret_cast<const uint4*>(latent + static_cast<size_t>(st) * 256 + sl * 16);
        const uint4 l0 = lp[0], l1 = lp[1];
        lat[st][0]  = bf(static_cast<uint16_t>(l0.x & 0xffffu)); lat[st][1]  = bf(static_cast<uint16_t>(l0.x >> 16));
        lat[st][2]  = bf(static_cast<uint16_t>(l0.y & 0xffffu)); lat[st][3]  = bf(static_cast<uint16_t>(l0.y >> 16));
        lat[st][4]  = bf(static_cast<uint16_t>(l0.z & 0xffffu)); lat[st][5]  = bf(static_cast<uint16_t>(l0.z >> 16));
        lat[st][6]  = bf(static_cast<uint16_t>(l0.w & 0xffffu)); lat[st][7]  = bf(static_cast<uint16_t>(l0.w >> 16));
        lat[st][8]  = bf(static_cast<uint16_t>(l1.x & 0xffffu)); lat[st][9]  = bf(static_cast<uint16_t>(l1.x >> 16));
        lat[st][10] = bf(static_cast<uint16_t>(l1.y & 0xffffu)); lat[st][11] = bf(static_cast<uint16_t>(l1.y >> 16));
        lat[st][12] = bf(static_cast<uint16_t>(l1.z & 0xffffu)); lat[st][13] = bf(static_cast<uint16_t>(l1.z >> 16));
        lat[st][14] = bf(static_cast<uint16_t>(l1.w & 0xffffu)); lat[st][15] = bf(static_cast<uint16_t>(l1.w >> 16));
    }

    __shared__ unsigned long long sp_hash[4];
    __shared__ float sp_invt[4];
    if (threadIdx.x < static_cast<unsigned>(N)) {
        const int st = static_cast<int>(threadIdx.x);
        const float it = smeta ? smeta[st].inv_t : 0.0f;
        sp_invt[st] = it;
        if (it > 0.0f) {
            unsigned long long h = dspark_mix(smeta[st].seed + 0x9E3779B97F4A7C15ull);
            h = dspark_mix(h ^ (static_cast<unsigned long long>(smeta[st].base_pos + static_cast<unsigned>(step_j)) * 0xD1B54A32D192ED03ull));
            sp_hash[st] = h;
        } else {
            sp_hash[st] = 0ull;
        }
    }
    __syncthreads();

    float bv[N], lse[N];
    int bi[N];
#pragma unroll
    for (int st = 0; st < N; ++st) {
        bv[st] = -INFINITY;
        bi[st] = 0x7fffffff;
        lse[st] = 0.0f;
    }

    const float2* scales2 = reinterpret_cast<const float2*>(scales);
    const int vw0 = v0 + warp * 128;
    const int vw1 = min(v1, vw0 + 128);

    for (int vb = vw0; vb < vw1; vb += 32) {
        const int my_v = vb + lane;
        const float2 sc_my = (my_v < vw1) ? __ldg(scales2 + my_v) : make_float2(0.0f, 0.0f);
        float my_s[N];
#pragma unroll
        for (int st = 0; st < N; ++st) my_s[st] = 0.0f;

        for (int g = 0; g < 16; ++g) {
            const int v = vb + g * 2 + sub;
            const bool ok = v < vw1;
            const uint2 pv = ok ? __ldg(reinterpret_cast<const uint2*>(phi4 + static_cast<size_t>(v) * 128) + sl)
                                : make_uint2(0u, 0u);
            const float sc0 = __shfl_sync(0xffffffffu, sc_my.x, g * 2 + sub);
            const float sc1 = __shfl_sync(0xffffffffu, sc_my.y, g * 2 + sub);
            const float sc = grp == 0 ? sc0 : sc1;
            float p[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                p[i]     = static_cast<float>(static_cast<int>((pv.x >> (4 * i)) & 0xfu) - 8);
                p[8 + i] = static_cast<float>(static_cast<int>((pv.y >> (4 * i)) & 0xfu) - 8);
            }
#pragma unroll
            for (int st = 0; st < N; ++st) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) s += p[i] * lat[st][i];
                s *= sc;
                s += __shfl_xor_sync(0xffffffffu, s, 8);
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                const float got = __shfl_sync(0xffffffffu, s, (lane & 1) * 16);
                if ((lane >> 1) == g) my_s[st] = got;
            }
        }
        if (my_v < vw1 && my_v < valid) {
            const float bt = bf(__ldg(beta + my_v));
#pragma unroll
            for (int st = 0; st < N; ++st) {
                const float b = bfr(my_s[st] + bt);
                const float xv = bfr(bf(__ldg(base + static_cast<size_t>(st) * base_stride + my_v)) + b);
                const float val = bfr(tanhf(xv / cap) * cap);
                float score = val;
                const float inv_t = sp_invt[st];
                if (inv_t > 0.0f) {
                    const float u = dspark_race_uniform_h(sp_hash[st], static_cast<unsigned>(col_lo + my_v));
                    score = val * inv_t - logf(-logf(u));
                }
                if (score > bv[st]) {
                    if (sums) lse[st] = (bv[st] == -INFINITY ? 0.0f : (isfinite(score) ? lse[st] * __expf(bv[st] - score) : 0.0f)) + 1.0f;
                    bv[st] = score;
                    bi[st] = my_v;
                } else {
                    if (score == bv[st] && my_v < bi[st]) bi[st] = my_v;
                    if (sums && bv[st] != -INFINITY) lse[st] += (score == bv[st] ? 1.0f : __expf(score - bv[st]));
                }
            }
        }
    }

    __shared__ float sv[4][8];
    __shared__ int si[4][8];
    __shared__ float sls[4][8];
#pragma unroll
    for (int st = 0; st < N; ++st) {
        float m = bv[st];
        int mi = bi[st];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            better(m, mi, __shfl_xor_sync(0xffffffffu, m, off), __shfl_xor_sync(0xffffffffu, mi, off));
        }
        float ls = 0.0f;
        if (sums) {
            ls = (bv[st] != -INFINITY && m != -INFINITY) ? (bv[st] == m ? lse[st] : (isfinite(m) ? lse[st] * __expf(bv[st] - m) : 0.0f)) : 0.0f;
            ls = tf_common::warp_sum(ls);
        }
        if (lane == 0) {
            sv[st][warp] = m;
            si[st][warp] = mi;
            sls[st][warp] = ls;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < N) {
        const int st = lane;
        float m = -INFINITY;
        int mi = 0x7fffffff;
#pragma unroll
        for (int w = 0; w < 8; ++w) better(m, mi, sv[st][w], si[st][w]);
        picks[static_cast<size_t>(st) * parts + blockIdx.x] = make_float2(m, __int_as_float(mi));
        if (sums) {
            float t = 0.0f;
            if (m != -INFINITY) {
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    if (sv[st][w] != -INFINITY) t += (sv[st][w] == m) ? sls[st][w] : (isfinite(m) ? sls[st][w] * __expf(sv[st][w] - m) : 0.0f);
            }
            sums[static_cast<size_t>(st) * parts + blockIdx.x] = t;
        }
    }
}

}  // namespace ink2s_v4

extern "C" __global__ void __launch_bounds__(256, 2)
tf_ink2s_vocab4_pick_b1(const uint16_t* __restrict__ base, long long base_stride,
                        const uint16_t* __restrict__ latent, const uint8_t* __restrict__ phi4,
                        const float* __restrict__ scales, const uint16_t* __restrict__ beta,
                        float cap, int valid, int nv, int n,
                        float2* __restrict__ picks, float* __restrict__ sums,
                        const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo) {
    (void)base_stride;
    (void)n;
    ink2s_v4::vocab4_u4_n1(base, latent, phi4, scales, beta, cap, valid, nv, picks, sums, smeta, step_j, col_lo);
}

#define TF_INK2S_VOCAB4_PICK_N(NB)                                                                              \
    extern "C" __global__ void __launch_bounds__(256) tf_ink2s_vocab4_pick_b##NB(                               \
        const uint16_t* __restrict__ base, long long base_stride, const uint16_t* __restrict__ latent,          \
        const uint8_t* __restrict__ phi4, const float* __restrict__ scales, const uint16_t* __restrict__ beta,  \
        float cap, int valid, int nv, int n, float2* __restrict__ picks, float* __restrict__ sums,              \
        const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo) {                                     \
        (void)n;                                                                                                \
        ink2s_v4::vocab4_w16<NB>(base, base_stride, latent, phi4, scales, beta, cap, valid, nv, picks, sums,    \
                                 smeta, step_j, col_lo);                                                        \
    }
TF_INK2S_VOCAB4_PICK_N(2)
TF_INK2S_VOCAB4_PICK_N(3)
TF_INK2S_VOCAB4_PICK_N(4)
#undef TF_INK2S_VOCAB4_PICK_N

// Fused DSpark vocab4 (group-128 symmetric INT4 phi) + exact block top-K (<= 64) for filtered coupled Gumbel-max.
extern "C" __global__ void __launch_bounds__(256, 2)
tf_ink2s_vocab4_topk(const uint16_t* __restrict__ base, long long base_stride,
                     const uint16_t* __restrict__ latent, const uint8_t* __restrict__ phi4,
                     const float* __restrict__ scales, const uint16_t* __restrict__ beta,
                     float cap, int valid, int nv, int n,
                     float2* __restrict__ picks, float* __restrict__ sums,
                     const WalkSampleMeta* __restrict__ smeta, int step_j, int col_lo,
                     DsparkCand* __restrict__ topk_parts) {
    using namespace ink2s;
    constexpr int kTile = 1024;
    constexpr int kMaxSt = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int parts = gridDim.x;
    const int v0 = static_cast<int>(blockIdx.x) * kTile;
    const int v1 = min(nv, v0 + kTile);
    const int grp = lane >> 4;  // 0 for elements 0..127, 1 for elements 128..255

    __shared__ uint16_t sh_val[kMaxSt][kTile];
#pragma unroll
    for (int st = 0; st < kMaxSt; ++st) {
        if (st < n) {
#pragma unroll
            for (int m = 0; m < 4; ++m) sh_val[st][threadIdx.x + m * 256] = static_cast<uint16_t>(0xff80u);
        }
    }

    __shared__ float sh_lat[kMaxSt][256];
#pragma unroll
    for (int st = 0; st < kMaxSt; ++st) {
        if (st < n && warp == 0) {
            const uint4 lv = reinterpret_cast<const uint4*>(latent + static_cast<size_t>(st) * 256)[lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t w = word(lv, i);
                sh_lat[st][lane * 8 + 2 * i]     = bf(static_cast<uint16_t>(w & 0xffffu));
                sh_lat[st][lane * 8 + 2 * i + 1] = bf(static_cast<uint16_t>(w >> 16));
            }
        }
    }

    __shared__ unsigned long long sp_hash[kMaxSt];
    __shared__ float sp_invt[kMaxSt];
    __shared__ unsigned sp_filt[kMaxSt];
    __shared__ unsigned sp_reqk[kMaxSt];
    if (threadIdx.x < static_cast<unsigned>(n)) {
        const int st = static_cast<int>(threadIdx.x);
        const float it = smeta ? smeta[st].inv_t : 0.0f;
        sp_invt[st] = it;
        const bool filt = smeta && dspark_is_filtered(smeta[st]);
        sp_filt[st] = filt ? 1u : 0u;
        sp_reqk[st] = filt ? dspark_eff_k(smeta[st]) : 0u;
        if (it > 0.0f && !filt) {
            unsigned long long h = dspark_mix(smeta[st].seed + 0x9E3779B97F4A7C15ull);
            h = dspark_mix(h ^ (static_cast<unsigned long long>(smeta[st].base_pos + static_cast<unsigned>(step_j)) * 0xD1B54A32D192ED03ull));
            sp_hash[st] = h;
        } else {
            sp_hash[st] = 0ull;
        }
    }
    __syncthreads();

    float bv[kMaxSt], lse[kMaxSt];
    int bi[kMaxSt];
#pragma unroll
    for (int st = 0; st < kMaxSt; ++st) {
        bv[st] = -INFINITY;
        bi[st] = 0x7fffffff;
        lse[st] = 0.0f;
    }

    for (int v = v0 + warp; v < v1; v += 8) {
        const float sc = scales[static_cast<size_t>(v) * 2 + grp];
        const uint32_t pw = reinterpret_cast<const uint32_t*>(phi4 + static_cast<size_t>(v) * 128)[lane];
        const float bt = bf(beta[v]);
        float p[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = static_cast<float>(static_cast<int>((pw >> (4 * i)) & 0xfu) - 8) * sc;
        }
#pragma unroll
        for (int st = 0; st < kMaxSt; ++st) {
            if (st < n) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s += p[i] * sh_lat[st][lane * 8 + i];
                s = tf_common::warp_sum(s);
                if (lane == 0 && v < valid) {
                    const float b = bfr(s + bt);
                    const float xv = bfr(bf(base[static_cast<size_t>(st) * base_stride + v]) + b);
                    const float val = bfr(tanhf(xv / cap) * cap);
                    const float inv_t = sp_invt[st];
                    float score = val;
                    if (sp_filt[st]) {
                        sh_val[st][v - v0] = tobf(val);
                        score = val * inv_t;
                    } else if (inv_t > 0.0f) {
                        const unsigned gid = static_cast<unsigned>(col_lo + v);
                        const float u = dspark_race_uniform_h(sp_hash[st], gid);
                        score = val * inv_t - logf(-logf(u));
                    }
                    if (score > bv[st]) {
                        if (sums) lse[st] = (bv[st] == -INFINITY ? 0.0f : (isfinite(score) ? lse[st] * __expf(bv[st] - score) : 0.0f)) + 1.0f;
                        bv[st] = score;
                        bi[st] = v;
                    } else {
                        if (score == bv[st] && v < bi[st]) bi[st] = v;
                        if (sums && bv[st] != -INFINITY) lse[st] += (score == bv[st] ? 1.0f : __expf(score - bv[st]));
                    }
                }
            }
        }
    }

    __shared__ float sv[kMaxSt][8];
    __shared__ int si[kMaxSt][8];
    __shared__ float sl[kMaxSt][8];
    if (lane == 0) {
#pragma unroll
        for (int st = 0; st < kMaxSt; ++st) {
            if (st < n) {
                sv[st][warp] = bv[st];
                si[st][warp] = bi[st];
                sl[st][warp] = lse[st];
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < n) {
        const int st = lane;
        float m = -INFINITY;
        int mi = 0x7fffffff;
#pragma unroll
        for (int w = 0; w < 8; ++w) better(m, mi, sv[st][w], si[st][w]);
        picks[static_cast<size_t>(st) * parts + blockIdx.x] = make_float2(m, __int_as_float(mi));
        if (sums) {
            float t = 0.0f;
            if (m != -INFINITY) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (sv[st][w] != -INFINITY) {
                        t += (sv[st][w] == m) ? sl[st][w] : (isfinite(m) ? sl[st][w] * __expf(sv[st][w] - m) : 0.0f);
                    }
                }
            }
            sums[static_cast<size_t>(st) * parts + blockIdx.x] = t;
        }
    }
    __syncthreads();
    for (int st = 0; st < n; ++st) {
        if (sp_filt[st]) {
            DsparkCand* dst = topk_parts + (static_cast<size_t>(st) * parts + blockIdx.x) * kDsparkTopK;
            dspark_block_extract_topk(sh_val[st], v0, v1, valid, sp_invt[st], sp_reqk[st], dst);
        }
    }
}

// Single-rank (split == null) pick + chance for greedy or unfiltered coupled Gumbel-max (grid B, block 256).
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_pick_chance(
    const float2* __restrict__ part, const float* __restrict__ sums, int parts,
    const unsigned long long* __restrict__ walks, float* __restrict__ chances, int cstride, int j) {
    using namespace ink2s;
    __shared__ float sh_m;
    __shared__ float red[8];
    const int st = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    part += static_cast<size_t>(st) * parts;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = t; i < parts; i += 256) better(bv, bi, part[i].x, __float_as_int(part[i].y));
    blockBest(bv, bi);
    if (t == 0) {
        reinterpret_cast<int*>(walks[st])[j + 1] = bi == 0x7fffffff ? 0 : bi;
        sh_m = bv;
    }
    __syncthreads();
    if (!sums || !chances) return;
    sums += static_cast<size_t>(st) * parts;
    const float M = sh_m;
    float s = 0.0f;
    if (M != -INFINITY) {
        for (int i = t; i < parts; i += 256) {
            const float v = part[i].x;
            if (v != -INFINITY) s += (v == M) ? sums[i] : (isfinite(M) ? sums[i] * __expf(v - M) : 0.0f);
        }
    }
    s = tf_common::warp_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        chances[static_cast<size_t>(st) * cstride + j] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
    }
}

// Shared filtered coupled Gumbel-max race + calibrated stochastic chance over sorted ck/ci[0..n_cand-1] (n_cand <= 64).
// All 256 threads in the block participate. Matches sample.cu's pick() for 1 <= top_k <= 1024 and sample_full() otherwise.
__device__ __forceinline__ void dspark_filtered_sample(const unsigned* __restrict__ ck, const unsigned* __restrict__ ci,
                                                       unsigned n_cand, float global_z, const WalkSampleMeta& sm,
                                                       int step_j, int* __restrict__ out_walk,
                                                       float* __restrict__ out_chance) {
    __shared__ unsigned s_keep;
    __shared__ float s_sc[kDsparkTopK];
    const int t = threadIdx.x;
    if (t == 0) {
        unsigned keep = 0u;
        if (n_cand > 0u) {
            const float m = dspark_val(ck[0]);
            const unsigned kc = sm.top_k;
            const unsigned n = (kc > 0u && kc <= static_cast<unsigned>(kDsparkTopK)) ? min(n_cand, kc) : n_cand;
            float norm = 0.0f;
            if (kc > 0u && kc <= static_cast<unsigned>(kDsparkTopK)) {
                for (unsigned i = 0u; i < n; ++i) norm += expf(dspark_val(ck[i]) - m);
            } else {
                norm = (global_z > 0.0f && isfinite(global_z)) ? global_z : 0.0f;
                if (norm == 0.0f) {
                    for (unsigned i = 0u; i < n; ++i) norm += expf(dspark_val(ck[i]) - m);
                }
            }
            keep = n;
            if (sm.top_p > 0.0f && sm.top_p < 1.0f && norm > 0.0f) {
                float cum = 0.0f;
                for (unsigned i = 0u; i < n; ++i) {
                    cum += expf(dspark_val(ck[i]) - m) / norm;
                    if (cum >= sm.top_p) {
                        keep = i + 1u;
                        break;
                    }
                }
            }
            if (kc == 0u || kc > 1024u) {
                const float lo = fmaxf(m + sm.min_log, m - 24.0f);
                unsigned i = 0u;
                while (i < keep && dspark_val(ck[i]) >= lo) ++i;
                keep = i > 0u ? i : 1u;
            } else if (sm.min_log > -INFINITY) {
                const float floor_p = m + sm.min_log;
                unsigned i = 0u;
                while (i < keep && dspark_val(ck[i]) >= floor_p) ++i;
                keep = i > 0u ? i : 1u;
            }
        }
        s_keep = keep;
    }
    __syncthreads();
    const unsigned keep = s_keep;
    if (keep == 0u) {
        if (t == 0) {
            *out_walk = 0;
            if (out_chance) *out_chance = 0.0f;
        }
        return;
    }
    if (static_cast<unsigned>(t) < keep) {
        unsigned long long h = dspark_mix(sm.seed + 0x9E3779B97F4A7C15ull);
        h = dspark_mix(h ^ (static_cast<unsigned long long>(sm.base_pos + static_cast<unsigned>(step_j)) * 0xD1B54A32D192ED03ull));
        const bool use_plain_u = (sm.top_k > 0u && sm.top_k <= 1024u);
        const float u = use_plain_u ? dspark_uniform_h(h, ci[t]) : dspark_race_uniform_h(h, ci[t]);
        s_sc[t] = dspark_val(ck[t]) - logf(-logf(u));
    }
    __syncthreads();
    if (t == 0) {
        unsigned best_i = 0u;
        float best_sc = s_sc[0];
        for (unsigned i = 1u; i < keep; ++i) {
            if (s_sc[i] > best_sc) {
                best_sc = s_sc[i];
                best_i = i;
            }
        }
        *out_walk = static_cast<int>(ci[best_i]);
        if (out_chance) {
            if (isfinite(best_sc)) {
                float denom = 0.0f;
                for (unsigned i = 0u; i < keep; ++i) denom += expf(s_sc[i] - best_sc);
                *out_chance = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
            } else {
                *out_chance = (best_sc > 0.0f) ? 1.0f : 0.0f;
            }
        }
    }
}

// Stage 2 (filtered walk): K-way merge of `parts` sorted block top-K lists per stream (grid B, block 256).
// When out_shard != nullptr (split TP), writes DsparkShardTopK for allGather + tf_ink2s_topk_join;
// when out_shard == nullptr (single rank), runs exact filtered coupled Gumbel-max directly into walks & chances.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_topk_local(
    const float2* __restrict__ picks, const float* __restrict__ sums, const DsparkCand* __restrict__ topk_parts,
    int parts, int col_lo, const WalkSampleMeta* __restrict__ smeta, int step_j,
    DsparkShardTopK* __restrict__ out_shard, const unsigned long long* __restrict__ walks,
    float* __restrict__ chances, int cstride) {
    using namespace ink2s;
    __shared__ float sh_m;
    __shared__ float red[8];
    __shared__ unsigned wk[8], wi[8], wsrc[8];
    __shared__ unsigned s_win_src;
    __shared__ unsigned out_ck[kDsparkTopK], out_ci[kDsparkTopK];

    const int st = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const WalkSampleMeta sm = smeta[st];
    const bool filt = dspark_is_filtered(sm);

    // Reduce block max (and block LSE sum when sums != nullptr) across `parts`.
    const float2* pp = picks + static_cast<size_t>(st) * parts;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = t; i < parts; i += 256) better(bv, bi, pp[i].x, __float_as_int(pp[i].y));
    blockBest(bv, bi);
    if (t == 0) sh_m = bv;
    __syncthreads();
    const float M = sh_m;
    float s = 0.0f;
    if (sums && M != -INFINITY) {
        const float* sp = sums + static_cast<size_t>(st) * parts;
        for (int i = t; i < parts; i += 256) {
            const float v = pp[i].x;
            if (v != -INFINITY) s += (v == M) ? sp[i] : (isfinite(M) ? sp[i] * __expf(v - M) : 0.0f);
        }
    }
    s = tf_common::warp_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float local_z = 0.0f;
    if (t == 0) {
#pragma unroll
        for (int w = 0; w < 8; ++w) local_z += red[w];
        red[0] = local_z;
    }
    __syncthreads();
    local_z = red[0];

    if (!filt) {
        if (t == 0) {
            if (out_shard) {
                out_shard[st].local_max = M;
                out_shard[st].local_z = local_z;
                out_shard[st].win_id = (bi == 0x7fffffff) ? 0x7fffffff : (col_lo + bi);
                out_shard[st].count = 0u;
            } else {
                reinterpret_cast<int*>(walks[st])[step_j + 1] = (bi == 0x7fffffff) ? 0 : bi;
                if (chances) chances[static_cast<size_t>(st) * cstride + step_j] = (local_z > 0.0f && isfinite(local_z)) ? (1.0f / local_z) : 0.0f;
            }
        }
        if (out_shard && t < kDsparkTopK) out_shard[st].cands[t] = DsparkCand{0u, 0xFFFFFFFFu};
        return;
    }

    // K-way merge over `parts` sorted lists (each length req_k <= 64); supports parts <= 1024 (V <= 1M).
    const unsigned req_k = dspark_eff_k(sm);
    constexpr int kMaxPerThread = 4;
    int curs[kMaxPerThread];
    unsigned ck[kMaxPerThread], ci[kMaxPerThread];
    const DsparkCand* base_c = topk_parts + static_cast<size_t>(st) * parts * kDsparkTopK;
#pragma unroll
    for (int c = 0; c < kMaxPerThread; ++c) {
        const int p = t + c * 256;
        curs[c] = 0;
        if (p < parts) {
            const DsparkCand cand = base_c[static_cast<size_t>(p) * kDsparkTopK];
            ck[c] = cand.key;
            ci[c] = cand.id;
        } else {
            ck[c] = 0u;
            ci[c] = 0xFFFFFFFFu;
        }
    }
    if (t < kDsparkTopK) {
        out_ck[t] = 0u;
        out_ci[t] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (unsigned r = 0u; r < req_k; ++r) {
        unsigned bk = 0u, bi_u = 0xFFFFFFFFu, bsrc = 0u;
#pragma unroll
        for (int c = 0; c < kMaxPerThread; ++c) {
            if (ck[c] > bk || (ck[c] == bk && ci[c] < bi_u)) {
                bk = ck[c];
                bi_u = ci[c];
                bsrc = (static_cast<unsigned>(t) << 2) | static_cast<unsigned>(c);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned ok = __shfl_xor_sync(0xffffffffu, bk, off);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bi_u, off);
            const unsigned os = __shfl_xor_sync(0xffffffffu, bsrc, off);
            if (ok > bk || (ok == bk && oi < bi_u)) { bk = ok; bi_u = oi; bsrc = os; }
        }
        if (lane == 0) {
            wk[warp] = bk;
            wi[warp] = bi_u;
            wsrc[warp] = bsrc;
        }
        __syncthreads();
        if (warp == 0) {
            unsigned gk = lane < 8 ? wk[lane] : 0u;
            unsigned gi = lane < 8 ? wi[lane] : 0xFFFFFFFFu;
            unsigned gs = lane < 8 ? wsrc[lane] : 0u;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const unsigned ok = __shfl_xor_sync(0xffffffffu, gk, off);
                const unsigned oi = __shfl_xor_sync(0xffffffffu, gi, off);
                const unsigned os = __shfl_xor_sync(0xffffffffu, gs, off);
                if (ok > gk || (ok == gk && oi < gi)) { gk = ok; gi = oi; gs = os; }
            }
            if (lane == 0) {
                out_ck[r] = gk;
                out_ci[r] = (gi == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (static_cast<unsigned>(col_lo) + gi);
                s_win_src = (gi == 0xFFFFFFFFu) ? 0xFFFFFFFFu : gs;
            }
        }
        __syncthreads();
        const unsigned win_src = s_win_src;
        if (win_src != 0xFFFFFFFFu && static_cast<int>(win_src >> 2) == t) {
            const int win_c = static_cast<int>(win_src & 3u);
#pragma unroll
            for (int c = 0; c < kMaxPerThread; ++c) {
                if (c == win_c) {
                    const int nxt = curs[c] + 1;
                    curs[c] = nxt;
                    if (static_cast<unsigned>(nxt) < req_k) {
                        const int p = t + c * 256;
                        const DsparkCand cand = base_c[static_cast<size_t>(p) * kDsparkTopK + nxt];
                        ck[c] = cand.key;
                        ci[c] = cand.id;
                    } else {
                        ck[c] = 0u;
                        ci[c] = 0xFFFFFFFFu;
                    }
                }
            }
        }
        __syncthreads();
    }

    unsigned n_valid = 0u;
    while (n_valid < req_k && out_ci[n_valid] != 0xFFFFFFFFu) ++n_valid;

    if (out_shard) {
        if (t < kDsparkTopK) out_shard[st].cands[t] = DsparkCand{out_ck[t], out_ci[t]};
        if (t == 0) {
            out_shard[st].local_max = M;
            out_shard[st].local_z = local_z;
            out_shard[st].win_id = 0;
            out_shard[st].count = n_valid;
        }
        return;
    }

    int* walk_dst = reinterpret_cast<int*>(walks[st]) + (step_j + 1);
    float* chance_dst = chances ? (chances + static_cast<size_t>(st) * cstride + step_j) : nullptr;
    dspark_filtered_sample(out_ck, out_ci, n_valid, local_z, sm, step_j, walk_dst, chance_dst);
}

// Stage 3 (split TP filtered walk): merge P <= 4 ranks' DsparkShardTopK (all [P][stride]), run filtered coupled
// Gumbel-max + calibrated chance into walks & chances. Grid (B, 1), 256 threads.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_topk_join(
    const DsparkShardTopK* __restrict__ all, int P, int stride, const WalkSampleMeta* __restrict__ smeta,
    const unsigned long long* __restrict__ walks, float* __restrict__ chances, int cstride, int step_j) {
    using namespace ink2s;
    __shared__ unsigned mck[256], mci[256];
    __shared__ float s_gz;
    __shared__ unsigned s_nv;

    const int st = blockIdx.x, t = threadIdx.x;
    const WalkSampleMeta sm = smeta[st];
    const bool filt = dspark_is_filtered(sm);

    if (!filt) {
        if (t == 0) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int p = 0; p < P; ++p) {
                const DsparkShardTopK& r = all[static_cast<size_t>(p) * stride + st];
                better(bv, bi, r.local_max, r.win_id);
            }
            reinterpret_cast<int*>(walks[st])[step_j + 1] = (bi == 0x7fffffff) ? 0 : bi;
            if (chances) {
                float denom = 0.0f;
                if (bv != -INFINITY) {
                    for (int p = 0; p < P; ++p) {
                        const DsparkShardTopK& r = all[static_cast<size_t>(p) * stride + st];
                        if (r.local_max != -INFINITY) {
                            denom += (r.local_max == bv) ? r.local_z : (isfinite(bv) ? r.local_z * __expf(r.local_max - bv) : 0.0f);
                        }
                    }
                }
                chances[static_cast<size_t>(st) * cstride + step_j] = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
            }
        }
        return;
    }

    const int total = P * kDsparkTopK;
    if (t < total) {
        const int p = t / kDsparkTopK;
        const int j = t % kDsparkTopK;
        const DsparkCand c = all[static_cast<size_t>(p) * stride + st].cands[j];
        mck[t] = c.key;
        mci[t] = c.id;
    } else {
        mck[t] = 0u;
        mci[t] = 0xFFFFFFFFu;
    }
    __syncthreads();

    int sort_n = 32;
    while (sort_n < total) sort_n <<= 1;
    for (int k = 2; k <= sort_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int p = t ^ j;
            if (p > t && p < sort_n) {
                const unsigned ka = mck[t], kb = mck[p], ia = mci[t], ib = mci[p];
                const bool a_first = ka > kb || (ka == kb && ia < ib);
                if (a_first != ((t & k) == 0)) {
                    mck[t] = kb; mck[p] = ka;
                    mci[t] = ib; mci[p] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (t == 0) {
        const unsigned req_k = dspark_eff_k(sm);
        unsigned nv = 0u;
        while (nv < req_k && mci[nv] != 0xFFFFFFFFu) ++nv;
        float gm = -INFINITY;
        for (int p = 0; p < P; ++p) gm = fmaxf(gm, all[static_cast<size_t>(p) * stride + st].local_max);
        double gz = 0.0;
        if (isfinite(gm)) {
            for (int p = 0; p < P; ++p) {
                const DsparkShardTopK& r = all[static_cast<size_t>(p) * stride + st];
                if (isfinite(r.local_max) && r.local_z > 0.0f) {
                    gz += static_cast<double>(r.local_z) * exp(static_cast<double>(r.local_max) - static_cast<double>(gm));
                }
            }
        }
        s_gz = static_cast<float>(gz);
        s_nv = nv;
    }
    __syncthreads();

    int* walk_dst = reinterpret_cast<int*>(walks[st]) + (step_j + 1);
    float* chance_dst = chances ? (chances + static_cast<size_t>(st) * cstride + step_j) : nullptr;
    dspark_filtered_sample(mck, mci, s_nv, s_gz, sm, step_j, walk_dst, chance_dst);
}


// ---- DSpark FP8 E4M3 Paged Global KV Cache (Layer 2: 2x less VRAM & 2x less long-ctx DRAM traffic) ---------------

namespace ink2s_fp8kv {
__device__ __forceinline__ float blockMaxAbs128(float v, float* sh) {
    float a = fabsf(v);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = a;
    __syncthreads();
    if (warp == 0) {
        a = lane < 4 ? sh[lane] : 0.0f;
#pragma unroll
        for (int m = 2; m >= 1; m >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
        if (lane == 0) sh[0] = a;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ uint4 deq8_fp8_to_bf16(uint2 raw, float sc) {
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t pair = static_cast<uint16_t>(((i < 2 ? raw.x : raw.y) >> (16 * (i & 1))) & 0xffffu);
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3);
        const float f0 = __half2float(__half(__half_raw{h.x})) * sc;
        const float f1 = __half2float(__half(__half_raw{h.y})) * sc;
        out[i] = ink2s_tc::pack_bf2(f0, f1);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}
}  // namespace ink2s_fp8kv

extern "C" __global__ void __launch_bounds__(128) tf_ink2s_ctx_kv_fp8(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, int ld, const uint16_t* __restrict__ w,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, float* __restrict__ ksc, float* __restrict__ vsc,
    int kvw, int base, int ring, float eps, float theta, const int* __restrict__ pt, int max_pages, int slot) {
    using namespace ink2s;
    __shared__ float sh[32];
    __shared__ float y[kD];
    const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int hk = kvw / kD;
    const size_t src = static_cast<size_t>(row) * ld + h * kD + d;
    const float x = bf(k[src]);
    const float r = rsqrtf(blockSum(x * x, sh) / kD + eps);
    y[d] = bfr(x * r * bf(w[d]));
    __syncthreads();
    const int pos = base + row;
    const float a = angle(d, pos, theta), cs = cosf(a), sn = sinf(a);
    const float ko = d < 64 ? y[d] * cs - y[d + 64] * sn : y[d - 64] * sn + y[d] * cs;
    const float vo = bf(v[src]);
    const float kamax = ink2s_fp8kv::blockMaxAbs128(ko, sh);
    const float vamax = ink2s_fp8kv::blockMaxAbs128(vo, sh);
    const float ks = kamax > 0.0f ? kamax * (1.0f / 448.0f) : 1.0f;
    const float vs = vamax > 0.0f ? vamax * (1.0f / 448.0f) : 1.0f;
    const int ppos = pt ? pt[slot * max_pages + (pos >> 10)] * kChunk + (pos & (kChunk - 1)) : (pos % ring);
    const size_t at = static_cast<size_t>(ppos) * kvw + h * kD + d;
    kc[at] = __nv_fp8_e4m3(ko / ks).__x;
    vc[at] = __nv_fp8_e4m3(vo / vs).__x;
    if (d == 0) {
        const size_t sat = static_cast<size_t>(ppos) * hk + h;
        ksc[sat] = ks;
        vsc[sat] = vs;
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2s_block_qkv_fp8(
    const uint16_t* __restrict__ qkv, int ld, const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw,
    uint16_t* __restrict__ qo, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, float* __restrict__ ksc,
    float* __restrict__ vsc, int hq, int hk, int anchor, int ring, float eps, float theta,
    const int* __restrict__ pt, int max_pages, int slot) {
    using namespace ink2s;
    __shared__ float sh[32];
    __shared__ float y[kD];
    const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const bool isq = h < hq;
    const int j = isq ? h : h - hq;
    const uint16_t* x = qkv + static_cast<size_t>(row) * ld;
    const float v0 = bf(x[h * kD + d]);
    const float r = rsqrtf(blockSum(v0 * v0, sh) / kD + eps);
    y[d] = bfr(v0 * r * bf((isq ? qw : kw)[d]));
    __syncthreads();
    const int pos = anchor + row;
    const float a = angle(d, pos, theta), cs = cosf(a), sn = sinf(a);
    const float ko = d < 64 ? y[d] * cs - y[d + 64] * sn : y[d - 64] * sn + y[d] * cs;
    if (isq) {
        qo[(static_cast<size_t>(row) * hq + j) * kD + d] = tobf(ko);
        return;
    }
    const float vo = bf(x[(hq + hk + j) * kD + d]);
    const float kamax = ink2s_fp8kv::blockMaxAbs128(ko, sh);
    const float vamax = ink2s_fp8kv::blockMaxAbs128(vo, sh);
    const float ks = kamax > 0.0f ? kamax * (1.0f / 448.0f) : 1.0f;
    const float vs = vamax > 0.0f ? vamax * (1.0f / 448.0f) : 1.0f;
    const int ppos = pt ? pt[slot * max_pages + (pos >> 10)] * kChunk + (pos & (kChunk - 1)) : (pos % ring);
    const size_t at = (static_cast<size_t>(ppos) * hk + j) * kD + d;
    kc[at] = __nv_fp8_e4m3(ko / ks).__x;
    vc[at] = __nv_fp8_e4m3(vo / vs).__x;
    if (d == 0) {
        const size_t sat = static_cast<size_t>(ppos) * hk + j;
        ksc[sat] = ks;
        vsc[sat] = vs;
    }
}

__device__ __forceinline__ void attn_tc_fp8_impl(AttnArgs a) {
    using namespace ink2s_tc;
    constexpr int D = ink2s::kD;
    constexpr int KT = 32;
    constexpr int D8 = D / 8;
    constexpr int NT = KT / 8;
    __shared__ __align__(16) uint4 sk[KT][D8];
    __shared__ __align__(16) uint4 sv[KT][D8];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int g = lane >> 2, t = lane & 3;
    const int j = blockIdx.y, c = a.c0 + blockIdx.x;
    const int grp = a.hq / a.hk, nq = a.T * grp, nqt = a.T * a.hq;
    const int k0 = max(a.lo, c * ink2s::kChunk), k1 = min(a.hi + 1, (c + 1) * ink2s::kChunk);
    const int pbase = a.pt ? a.pt[a.slot * a.max_pages + c] * ink2s::kChunk : -1;
    const uint8_t* kc8 = reinterpret_cast<const uint8_t*>(a.kc);
    const uint8_t* vc8 = reinterpret_cast<const uint8_t*>(a.vc);

    uint32_t qr[8][4];
    const int q0 = warp * 16 + g;
    const int q1 = warp * 16 + 8 + g;
    const uint16_t* qp0 = q0 < nq ? a.q + (static_cast<size_t>(q0 / grp) * a.hq + j * grp + q0 % grp) * D : nullptr;
    const uint16_t* qp1 = q1 < nq ? a.q + (static_cast<size_t>(q1 / grp) * a.hq + j * grp + q1 % grp) * D : nullptr;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c0 = k * 16 + 2 * t;
        const int c1 = c0 + 8;
        qr[k][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c0) : 0u;
        qr[k][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c0) : 0u;
        qr[k][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c1) : 0u;
        qr[k][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c1) : 0u;
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    auto load_kv_fp8 = [&](uint4 (&dst)[KT][D8], const uint8_t* base, const float* sc_base, int kt, int nk) {
        for (int idx = tid; idx < KT * D8; idx += 96) {
            const int kk = idx >> 4, c8 = idx & 15;
            const bool ok = kk < nk;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                const int r = pbase >= 0 ? pbase + ((kt + kk) & (ink2s::kChunk - 1)) : (kt + kk) % a.ring;
                const size_t hrow = static_cast<size_t>(r) * a.hk + j;
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + hrow * D + c8 * 8));
                const float sc = __ldg(sc_base + hrow);
                val = ink2s_fp8kv::deq8_fp8_to_bf16(raw, sc);
            }
            dst[kk][swz8(kk, c8)] = val;
        }
    };

    for (int kt = k0; kt < k1; kt += KT) {
        const int nk = min(KT, k1 - kt);
        load_kv_fp8(sk, kc8, a.ksc, kt, nk);
        load_kv_fp8(sv, vc8, a.vsc, kt, nk);
        __syncthreads();

        float s[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c8 = 2 * k + ((lane >> 4) & 1);
#pragma unroll
            for (int np = 0; np < NT; np += 2) {
                const int row = np * 8 + (lane & 15);
                uint32_t b0, b1, b2, b3;
                ldmatrix4(b0, b1, b2, b3, smem_addr(&sk[row][swz8(row, c8)]));
                mma16816(s[np],     qr[k][0], qr[k][1], qr[k][2], qr[k][3], b0, b2);
                mma16816(s[np + 1], qr[k][0], qr[k][1], qr[k][2], qr[k][3], b1, b3);
            }
        }

        float nm0 = m0, nm1 = m1;
        if (nk == KT) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                s[n][0] *= a.scale; s[n][1] *= a.scale; s[n][2] *= a.scale; s[n][3] *= a.scale;
                nm0 = fmaxf(nm0, fmaxf(s[n][0], s[n][1]));
                nm1 = fmaxf(nm1, fmaxf(s[n][2], s[n][3]));
            }
        } else {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int c0 = n * 8 + 2 * t;
                s[n][0] = (c0 < nk) ? s[n][0] * a.scale : -INFINITY;
                s[n][1] = (c0 + 1 < nk) ? s[n][1] * a.scale : -INFINITY;
                s[n][2] = (c0 < nk) ? s[n][2] * a.scale : -INFINITY;
                s[n][3] = (c0 + 1 < nk) ? s[n][3] * a.scale : -INFINITY;
                nm0 = fmaxf(nm0, fmaxf(s[n][0], s[n][1]));
                nm1 = fmaxf(nm1, fmaxf(s[n][2], s[n][3]));
            }
        }
        nm0 = fmaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 1));
        nm0 = fmaxf(nm0, __shfl_xor_sync(0xffffffffu, nm0, 2));
        nm1 = fmaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 1));
        nm1 = fmaxf(nm1, __shfl_xor_sync(0xffffffffu, nm1, 2));

        const float al0 = expf(m0 - nm0), al1 = expf(m1 - nm1);
        m0 = nm0; m1 = nm1;
        l0 *= al0; l1 *= al1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i][0] *= al0; o[i][1] *= al0;
            o[i][2] *= al1; o[i][3] *= al1;
        }

        uint32_t pr[NT / 2][4];
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
            const float e00 = expf(s[np][0] - m0), e01 = expf(s[np][1] - m0);
            const float e02 = expf(s[np][2] - m1), e03 = expf(s[np][3] - m1);
            const float e10 = expf(s[np + 1][0] - m0), e11 = expf(s[np + 1][1] - m0);
            const float e12 = expf(s[np + 1][2] - m1), e13 = expf(s[np + 1][3] - m1);
            ps0 += e00 + e01 + e10 + e11;
            ps1 += e02 + e03 + e12 + e13;
            pr[np >> 1][0] = pack_bf2(e00, e01);
            pr[np >> 1][1] = pack_bf2(e02, e03);
            pr[np >> 1][2] = pack_bf2(e10, e11);
            pr[np >> 1][3] = pack_bf2(e12, e13);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 += ps0; l1 += ps1;

#pragma unroll
        for (int kp = 0; kp < NT / 2; ++kp) {
            const int vrow = kp * 16 + (lane & 15);
#pragma unroll
            for (int nd = 0; nd < 16; nd += 2) {
                const int c8 = nd + ((lane >> 4) & 1);
                uint32_t b0, b1, b2, b3;
                ldmatrix4t(b0, b1, b2, b3, smem_addr(&sv[vrow][swz8(vrow, c8)]));
                mma16816(o[nd],     pr[kp][0], pr[kp][1], pr[kp][2], pr[kp][3], b0, b1);
                mma16816(o[nd + 1], pr[kp][0], pr[kp][1], pr[kp][2], pr[kp][3], b2, b3);
            }
        }
        __syncthreads();
    }

    if (q0 < nq) {
        const size_t rh0 = static_cast<size_t>(blockIdx.x) * nqt + (q0 / grp) * a.hq + j * grp + q0 % grp;
        float* dst0 = a.po + rh0 * D;
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            dst0[nd * 8 + 2 * t]     = o[nd][0];
            dst0[nd * 8 + 2 * t + 1] = o[nd][1];
        }
        if (t == 0) { a.pml[rh0 * 2] = m0; a.pml[rh0 * 2 + 1] = l0; }
    }
    if (q1 < nq) {
        const size_t rh1 = static_cast<size_t>(blockIdx.x) * nqt + (q1 / grp) * a.hq + j * grp + q1 % grp;
        float* dst1 = a.po + rh1 * D;
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            dst1[nd * 8 + 2 * t]     = o[nd][2];
            dst1[nd * 8 + 2 * t + 1] = o[nd][3];
        }
        if (t == 0) { a.pml[rh1 * 2] = m1; a.pml[rh1 * 2 + 1] = l1; }
    }
}


extern "C" __global__ void __launch_bounds__(96, 3) tf_ink2s_attn_tc_fp8(AttnArgs a) {
    attn_tc_fp8_impl(a);
}

// ---- Wave A2a: metadata-driven DSpark encodeBatch kernels for CUDA graph capture ------------------------------------

struct EncodeMeta {
    uint64_t k[5];
    uint64_t v[5];
    int rings[5];
    int anchor;
    int slot;
    int lo_local;
    int lo_global;
    int hi;
    int c0_local;
    int nc_local;
    int c0_global;
    int nc_global;
    int _pad[2];
};

// Batched across B streams (grid.z = B), reading per-stream pointers & anchor from meta[blockIdx.z].
extern "C" __global__ void __launch_bounds__(128) tf_ink2s_block_qkv_meta(
    const uint16_t* __restrict__ qkv, int ld, const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw,
    uint16_t* __restrict__ qo, int hq, int hk, int block_rows, float eps, float theta,
    const int* __restrict__ pt, int max_pages, const EncodeMeta* __restrict__ meta, int layer) {
    using namespace ink2s;
    __shared__ float sh[32];
    __shared__ float y[kD];
    const int row = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    const EncodeMeta& m = meta[b];
    const bool isq = h < hq;
    const int j = isq ? h : h - hq;
    const uint16_t* x = qkv + (static_cast<size_t>(b) * block_rows + row) * ld;
    const float v0 = bf(x[h * kD + d]);
    const float r = rsqrtf(blockSum(v0 * v0, sh) / kD + eps);
    y[d] = bfr(v0 * r * bf((isq ? qw : kw)[d]));
    __syncthreads();
    const int pos = m.anchor + row;
    const float a = angle(d, pos, theta), cs = cosf(a), sn = sinf(a);
    const float o = d < 64 ? y[d] * cs - y[d + 64] * sn : y[d - 64] * sn + y[d] * cs;
    if (isq) {
        qo[((static_cast<size_t>(b) * block_rows + row) * hq + j) * kD + d] = tobf(o);
        return;
    }
    const int ppos = pt ? pt[m.slot * max_pages + (pos >> 10)] * kChunk + (pos & (kChunk - 1)) : (pos % m.rings[layer]);
    const size_t at = (static_cast<size_t>(ppos) * hk + j) * kD + d;
    reinterpret_cast<uint16_t*>(m.k[layer])[at] = tobf(o);
    reinterpret_cast<uint16_t*>(m.v[layer])[at] = x[(hq + hk + j) * kD + d];
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2s_block_qkv_fp8_meta(
    const uint16_t* __restrict__ qkv, int ld, const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw,
    uint16_t* __restrict__ qo, float* __restrict__ ksc, float* __restrict__ vsc, int hq, int hk, int block_rows,
    float eps, float theta, const int* __restrict__ pt, int max_pages, const EncodeMeta* __restrict__ meta, int layer) {
    using namespace ink2s;
    __shared__ float sh[32];
    __shared__ float y[kD];
    const int row = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    const EncodeMeta& m = meta[b];
    const bool isq = h < hq;
    const int j = isq ? h : h - hq;
    const uint16_t* x = qkv + (static_cast<size_t>(b) * block_rows + row) * ld;
    const float v0 = bf(x[h * kD + d]);
    const float r = rsqrtf(blockSum(v0 * v0, sh) / kD + eps);
    y[d] = bfr(v0 * r * bf((isq ? qw : kw)[d]));
    __syncthreads();
    const int pos = m.anchor + row;
    const float a = angle(d, pos, theta), cs = cosf(a), sn = sinf(a);
    const float ko = d < 64 ? y[d] * cs - y[d + 64] * sn : y[d - 64] * sn + y[d] * cs;
    if (isq) {
        qo[((static_cast<size_t>(b) * block_rows + row) * hq + j) * kD + d] = tobf(ko);
        return;
    }
    const float vo = bf(x[(hq + hk + j) * kD + d]);
    const float kamax = ink2s_fp8kv::blockMaxAbs128(ko, sh);
    const float vamax = ink2s_fp8kv::blockMaxAbs128(vo, sh);
    const float ks = kamax > 0.0f ? kamax * (1.0f / 448.0f) : 1.0f;
    const float vs = vamax > 0.0f ? vamax * (1.0f / 448.0f) : 1.0f;
    const int ppos = pt ? pt[m.slot * max_pages + (pos >> 10)] * kChunk + (pos & (kChunk - 1)) : (pos % m.rings[layer]);
    const size_t at = (static_cast<size_t>(ppos) * hk + j) * kD + d;
    reinterpret_cast<uint8_t*>(m.k[layer])[at] = __nv_fp8_e4m3(ko / ks).__x;
    reinterpret_cast<uint8_t*>(m.v[layer])[at] = __nv_fp8_e4m3(vo / vs).__x;
    if (d == 0) {
        const size_t sat = static_cast<size_t>(ppos) * hk + j;
        ksc[sat] = ks;
        vsc[sat] = vs;
    }
}

extern "C" __global__ void __launch_bounds__(96, 3) tf_ink2s_attn_tc_meta(
    AttnArgs a, const EncodeMeta* __restrict__ meta, int b_base, int layer, int is_global, int po_stride_chunks) {
    const int b = b_base + static_cast<int>(blockIdx.z);
    const EncodeMeta& m = meta[b];
    const int nc = is_global ? m.nc_global : m.nc_local;
    if (static_cast<int>(blockIdx.x) >= nc) return;
    if (blockIdx.z > 0) {
        const size_t nqt = static_cast<size_t>(a.T) * a.hq;
        a.q += static_cast<size_t>(blockIdx.z) * nqt * ink2s::kD;
        a.po += static_cast<size_t>(blockIdx.z) * po_stride_chunks * nqt * ink2s::kD;
        a.pml += static_cast<size_t>(blockIdx.z) * po_stride_chunks * nqt * 2;
    }
    a.kc = reinterpret_cast<const uint16_t*>(m.k[layer]);
    a.vc = reinterpret_cast<const uint16_t*>(m.v[layer]);
    a.ring = m.rings[layer];
    a.lo = is_global ? m.lo_global : m.lo_local;
    a.hi = m.hi;
    a.c0 = is_global ? m.c0_global : m.c0_local;
    a.slot = m.slot;
    attn_tc_impl(a);
}

extern "C" __global__ void __launch_bounds__(96, 3) tf_ink2s_attn_tc_fp8_meta(
    AttnArgs a, const EncodeMeta* __restrict__ meta, int b_base, int layer, int po_stride_chunks) {
    const int b = b_base + static_cast<int>(blockIdx.z);
    const EncodeMeta& m = meta[b];
    if (static_cast<int>(blockIdx.x) >= m.nc_global) return;
    if (blockIdx.z > 0) {
        const size_t nqt = static_cast<size_t>(a.T) * a.hq;
        a.q += static_cast<size_t>(blockIdx.z) * nqt * ink2s::kD;
        a.po += static_cast<size_t>(blockIdx.z) * po_stride_chunks * nqt * ink2s::kD;
        a.pml += static_cast<size_t>(blockIdx.z) * po_stride_chunks * nqt * 2;
    }
    a.kc = reinterpret_cast<const uint16_t*>(m.k[layer]);
    a.vc = reinterpret_cast<const uint16_t*>(m.v[layer]);
    a.ring = m.rings[layer];
    a.lo = m.lo_global;
    a.hi = m.hi;
    a.c0 = m.c0_global;
    a.slot = m.slot;
    attn_tc_fp8_impl(a);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2s_merge_meta(
    const float* __restrict__ po, const float* __restrict__ pml, int nqt, uint16_t* __restrict__ out,
    const EncodeMeta* __restrict__ meta, int b_base, int is_global, int po_stride_chunks) {
    using namespace ink2s;
    const int bz = static_cast<int>(blockIdx.y);
    const int b = b_base + bz;
    const int chunks = is_global ? meta[b].nc_global : meta[b].nc_local;
    if (bz > 0) {
        po += static_cast<size_t>(bz) * po_stride_chunks * nqt * kD;
        pml += static_cast<size_t>(bz) * po_stride_chunks * nqt * 2;
        out += static_cast<size_t>(bz) * nqt * kD;
    }
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int c = 0; c < chunks; ++c) mx = fmaxf(mx, pml[(c * nqt + rh) * 2]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float m = pml[(c * nqt + rh) * 2];
        const float wt = m == -INFINITY ? 0.0f : expf(m - mx);
        l += pml[(c * nqt + rh) * 2 + 1] * wt;
        acc += po[(c * nqt + rh) * kD + d] * wt;
    }
    out[rh * kD + d] = tobf(acc / l);
}

// Gather active draft rows src[b * block_stride + 1 + j] -> dst[b * n_bucket + j] for 0 <= b < B, 0 <= j < n_bucket,
// leaving src (x.x) intact for kappa_batch while letting headRows run on only B * n_bucket packed rows.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_gather_head_rows(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int B, int block_stride, int n_bucket, int H) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= B * n_bucket) return;
    const int b = out_row / n_bucket;
    const int j = out_row - b * n_bucket;
    const uint4* sp = reinterpret_cast<const uint4*>(src + static_cast<size_t>(b * block_stride + 1 + j) * H);
    uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<size_t>(out_row) * H);
    const int nvec = H >> 3;
    for (int i = threadIdx.x; i < nvec; i += 256) dp[i] = sp[i];
}
