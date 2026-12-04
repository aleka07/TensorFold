// Inkling 2 attention: q/k/v/rel preparation, the relative-bias table, chunked tensor-core attention and the merge.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <type_traits>

#include "common/cp_async.cuh"
#include "common/pdl.cuh"
#include "common/qmm_frag.cuh"
#include "kv4.cuh"

namespace ink2 {

constexpr int kDim = 128;
constexpr int kRel = 16;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kPad = kDim + 8;
constexpr float kLog2e = 1.4426950408889634f;

// One stream's rows in a call: rows row0..row0+n-1 sit at positions p0..p0+n-1; `off` is its cache's element offset.
struct Seg {
    int row0;
    int n;
    int p0;
    int pad;
    long long off;
};

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// fp8 caches (--kv-cache fp8): e4m3 codes at the bf16 cache's element index, an fp32 scale per (key head, slot).
__device__ __forceinline__ float fp8f(uint32_t byte) {
    __nv_fp8_e4m3 c;
    c.__x = static_cast<__nv_fp8_storage_t>(byte);
    return static_cast<float>(c);
}

// Eight codes times their row's scale, each rounded to bf16 as the bf16 cache would hold it.
__device__ __forceinline__ uint4 deq8(uint2 c, float sc) {
    uint32_t w[4];
    const uint32_t in[2] = {c.x, c.y};
    for (int i = 0; i < 4; ++i) {
        const uint32_t word = in[i >> 1] >> ((i & 1) * 16);
        w[i] = pack(tobf(fp8f(word & 0xff) * sc), tobf(fp8f((word >> 8) & 0xff) * sc));
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float warpMax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// L2 clip of one head vector held 4 values a lane: scale down to `thr` when longer, as Inkling2L2Clip.
__device__ __forceinline__ void clip(float* x, float thr) {
    const float norm = sqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(thr / (norm + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) x[i] *= f;
}

// One key head's k (clip) or v (rms) row, 4 values a lane, into its cache slot at `pos` (prepRow's K/V half).
template <bool KV8, bool KV4>
__device__ __forceinline__ void kvRow(float* x, int lane, bool key, int h, int pos, const Seg& s,
                                      uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int ring, float qk_clip,
                                      float eps, float* __restrict__ ksc, float* __restrict__ vsc,
                                      __half* __restrict__ ksc4, __half* __restrict__ vsc4,
                                      int kv_heads = 0, const int* __restrict__ pt = nullptr, int max_pages = 0) {
    if (key) {
        clip(x, qk_clip);
    } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + eps);
        for (int i = 0; i < 4; ++i) x[i] *= r;
    }
    const size_t slot = static_cast<size_t>(h) * ring + pos % ring;
    if constexpr (KV4) {
        for (int i = 0; i < 4; ++i) x[i] = bf(tobf(x[i]));
        kv4::hadamard(x, lane);
        const size_t e = pt ? (((static_cast<size_t>(pt[s.pad * max_pages + (pos >> 10)]) * kv_heads + h) << 10) +
                               (pos & 1023)) * kDim + lane * 4
                            : static_cast<size_t>(s.off) + slot * kDim + lane * 4;
        kv4::store(x, lane, reinterpret_cast<uint8_t*>(key ? kc : vc) + e / 2, (key ? ksc4 : vsc4) + e / 32);
    } else if constexpr (KV8) {
        float amax = 0.0f;
        for (int i = 0; i < 4; ++i) {
            x[i] = bf(tobf(x[i]));
            amax = fmaxf(amax, fabsf(x[i]));
        }
        amax = warpMax(amax);
        const float sc = amax > 0.0f ? amax / 448.0f : 1.0f;
        uint32_t word = 0;
        for (int i = 0; i < 4; ++i) {
            const __nv_fp8_e4m3 c(x[i] / sc);
            word |= static_cast<uint32_t>(c.__x) << (8 * i);
        }
        uint8_t* dst = reinterpret_cast<uint8_t*>(key ? kc : vc) + s.off + slot * kDim;
        reinterpret_cast<uint32_t*>(dst)[lane] = word;
        if (lane == 0) (key ? ksc : vsc)[s.off / kDim + slot] = sc;
    } else {
        uint16_t* dst = (key ? kc : vc) + s.off + slot * kDim;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = tobf(x[i]);
    }
}

// Per row and head: q = clip(q * q_scale) (* tau), rel = clip(rel * rel_scale) (* tau), k = clip(k), v = rms(v).
// KV8: k and v rows as e4m3 codes of their bf16 values over amax / 448, the scale at (off / 128) + h * ring + slot.
// KV4: q, k and v rotated by H (kv4.cuh), k and v as int4 codes of 32-dim groups (byte e / 2 of element e, the
// group's fp16 scale at e / 32): the attention runs in the rotated basis and the merge rotates its output back.
template <bool KV8, bool KV4 = false>
__device__ __forceinline__ void prepRow(const uint16_t* q_raw, const uint16_t* k_raw,
                                        const uint16_t* v_raw, const uint16_t* rel_raw,
                                        const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ rel_scale,
                                        const int* rpos, const int* rseg,
                                        const Seg* segs, uint16_t* __restrict__ q_out,
                                        uint16_t* __restrict__ rel_out, uint16_t* __restrict__ kc,
                                        uint16_t* __restrict__ vc, int heads, int kv_heads, int ring, int global,
                                        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps,
                                        float* __restrict__ ksc, float* __restrict__ vsc,
                                        __half* __restrict__ ksc4 = nullptr, __half* __restrict__ vsc4 = nullptr,
                                        const int* __restrict__ pt = nullptr, int max_pages = 0) {

    const int row = blockIdx.x, y = blockIdx.y, lane = threadIdx.x;
    const int pos = rpos[row];
    const float tau = global ? 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)) : 1.0f;
    float x[4];
    if (y < heads) {
        const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * kDim;
        for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]) * bf(q_scale[y * kDim + lane * 4 + i]);
        clip(x, qk_clip);
        uint16_t* dst = q_out + (static_cast<size_t>(row) * heads + y) * kDim;
        if constexpr (KV4) {
            for (int i = 0; i < 4; ++i) x[i] = global ? bf(tobf(x[i])) * tau : x[i];
            kv4::hadamard(x, lane);
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = tobf(x[i]);
        } else {
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = global ? tobf(bf(tobf(x[i])) * tau) : tobf(x[i]);
        }
        float r = lane < kRel ? bf(rel_raw[(static_cast<size_t>(row) * heads + y) * kRel + lane]) *
                                    bf(rel_scale[y * kRel + lane])
                              : 0.0f;
        const float norm = sqrtf(warpSum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < kRel) {
            const uint16_t v = global ? tobf(bf(tobf(r)) * tau) : tobf(r);
            rel_out[(static_cast<size_t>(row) * heads + y) * kRel + lane] = v;
        }
        return;
    }
    const bool key = y < heads + kv_heads;
    const int h = key ? y - heads : y - heads - kv_heads;
    const uint16_t* src = (key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * kDim;
    for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]);
    kvRow<KV8, KV4>(x, lane, key, h, pos, segs[rseg[row]], kc, vc, ring, qk_clip, eps, ksc, vsc, ksc4, vsc4, kv_heads,
                    pt, max_pages);
}

// A decode call's K and V short convs (ops.cu's tf_ink2_conv at mode 0 on fp32 rows, one part, no input rounding)
// fused into prep (TF_INKLING2_DECODE_KV_CONV_PREP): q and rel warps (y < heads) run prepRow's; a K or V warp of
// block x < n_streams walks that stream's rows in order, its 3-input state in registers, each row's conv output
// rounded to bf16 as tf_ink2_conv stores it, then prepRow's K/V half. tf_ink2_conv builds with --fmad=false and
// IEEE division (ops.cu's glue flags): the explicit __f*_rn keep its roundings here, so the same bits.
// k_raw, v_raw: the projections' fp32 rows [rows][kv_heads * 128] (the conv inputs, not prep's bf16 conv outputs).
struct ConvPrep {
    const int4* segs;  // per stream: row0, rows, state slot
    int n_streams, pad;
    long long state_stride;  // elements between the streams' states
    float* k_state;          // fp32 [3][C] a stream, oldest first
    float* v_state;
    const uint16_t* k_w;  // bf16 taps: static [C][4], or dynamic [4][C] with k_dyn
    const uint16_t* v_w;
    const float* k_dyn;  // fp32 [rows][kv_heads][4] (global layers) or null
    const float* v_dyn;
    float* k_hist;  // fp32 [rows][C]: each row's input as the state keeps it, or null
    float* v_hist;
};

template <bool KV8, bool KV4 = false>
__device__ __forceinline__ void prepConvRow(const uint16_t* q_raw, const uint16_t* k_raw,
                                            const uint16_t* v_raw, const uint16_t* rel_raw,
                                            const uint16_t* __restrict__ q_scale,
                                            const uint16_t* __restrict__ rel_scale, const int* rpos,
                                            const int* rseg, const Seg* segs,
                                            uint16_t* __restrict__ q_out, uint16_t* __restrict__ rel_out,
                                            uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int heads,
                                            int kv_heads, int ring, int global, float qk_clip, float rel_clip,
                                            float floor_pos, float alpha, float eps, float* __restrict__ ksc,
                                            float* __restrict__ vsc, __half* __restrict__ ksc4,
                                            __half* __restrict__ vsc4, const ConvPrep& cp,
                                            const int* __restrict__ pt = nullptr, int max_pages = 0) {
    const int y = blockIdx.y, lane = threadIdx.x;
    if (y < heads) {
        prepRow<KV8, KV4>(q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc,
                          heads, kv_heads, ring, global, qk_clip, rel_clip, floor_pos, alpha, eps, ksc, vsc, ksc4,
                          vsc4, pt, max_pages);
        return;
    }
    if (static_cast<int>(blockIdx.x) >= cp.n_streams) return;
    const int4 sg = cp.segs[blockIdx.x];
    if (sg.y <= 0) return;
    const bool key = y < heads + kv_heads;
    const int h = key ? y - heads : y - heads - kv_heads;
    const int C = kv_heads * kDim, c0 = h * kDim + lane * 4;
    const float* in = reinterpret_cast<const float*>(key ? k_raw : v_raw);
    float* st = (key ? cp.k_state : cp.v_state) + static_cast<size_t>(sg.z) * cp.state_stride;
    const uint16_t* w = key ? cp.k_w : cp.v_w;
    const float* dyn = key ? cp.k_dyn : cp.v_dyn;
    float* hist = key ? cp.k_hist : cp.v_hist;
    float h0[4], h1[4], h2[4];
    for (int i = 0; i < 4; ++i) {
        h0[i] = st[c0 + i];
        h1[i] = st[C + c0 + i];
        h2[i] = st[2 * C + c0 + i];
    }
    for (int t = sg.x; t < sg.x + sg.y; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c0;
        float x[4];
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            const float xin = in[at + i];
            if (hist) hist[at + i] = xin;
            float cy;
            if (dyn) {
                const float* d = dyn + (static_cast<size_t>(t) * kv_heads + h) * 4;
                cy = __fadd_rn(__fmul_rn(__fadd_rn(bf(w[c]), d[0]), xin),
                               __fmul_rn(__fadd_rn(bf(w[C + c]), d[1]), h2[i]));
                cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(bf(w[2 * C + c]), d[2]), h1[i]));
                cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(bf(w[3 * C + c]), d[3]), h0[i]));
                cy = __fdiv_rn(__fadd_rn(cy, xin), 3.0f);
            } else {
                const uint16_t* wc = w + static_cast<size_t>(c) * 4;
                cy = __fadd_rn(__fmul_rn(bf(wc[0]), h0[i]), __fmul_rn(bf(wc[1]), h1[i]));
                cy = __fadd_rn(cy, __fmul_rn(bf(wc[2]), h2[i]));
                cy = __fadd_rn(cy, __fmul_rn(bf(wc[3]), xin));
                cy = __fdiv_rn(__fadd_rn(cy, xin), 2.2360679774997896f);
            }
            x[i] = bf(tobf(cy));
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = xin;
        }
        kvRow<KV8, KV4>(x, lane, key, h, rpos[t], segs[rseg[t]], kc, vc, ring, qk_clip, eps, ksc, vsc, ksc4, vsc4,
                        kv_heads, pt, max_pages);
    }
    for (int i = 0; i < 4; ++i) {
        st[c0 + i] = h0[i];
        st[C + c0 + i] = h1[i];
        st[2 * C + c0 + i] = h2[i];
    }
}

}  // namespace ink2

using ink2::Seg;

// q_raw .. rel_raw, rpos, rseg and segs are other grids' rows (plain: prep_conv is a dependent launch, common/pdl.cuh)
#define TF_INK2_PREP_ARGS                                                                                          \
    const uint16_t *q_raw, const uint16_t *k_raw, const uint16_t *v_raw,                                           \
        const uint16_t *rel_raw, const uint16_t *__restrict__ q_scale,                                             \
        const uint16_t *__restrict__ rel_scale, const int *rpos, const int *rseg,                                  \
        const Seg *segs, uint16_t *__restrict__ q_out, uint16_t *__restrict__ rel_out,                             \
        uint16_t *__restrict__ kc, uint16_t *__restrict__ vc, int heads, int kv_heads, int ring, int global,       \
        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps
#define TF_INK2_PREP_PASS                                                                                          \
    q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc, heads, kv_heads,   \
        ring, global, qk_clip, rel_clip, floor_pos, alpha, eps

extern "C" __global__ void tf_ink2_prep(TF_INK2_PREP_ARGS) {
    ink2::prepRow<false>(TF_INK2_PREP_PASS, nullptr, nullptr);
}

// tf_ink2_prep into fp8 caches with their scales.
extern "C" __global__ void tf_ink2_prep8(TF_INK2_PREP_ARGS, float* __restrict__ ksc, float* __restrict__ vsc) {
    ink2::prepRow<true>(TF_INK2_PREP_PASS, ksc, vsc);
}

// tf_ink2_prep into int4 caches with their fp16 group scales, q rotated by H (--kv-cache int4).
extern "C" __global__ void tf_ink2_prep4(TF_INK2_PREP_ARGS, __half* __restrict__ ksc, __half* __restrict__ vsc,
                                         const int* __restrict__ pt, int max_pages) {
    ink2::prepRow<false, true>(TF_INK2_PREP_PASS, nullptr, nullptr, ksc, vsc, pt, max_pages);
}

// tf_ink2_prep{,8,4} with the decode call's K and V convs fused in (prepConvRow): grid x max(rows, n_streams).
// Dependent launches in decode graphs (TF_INKLING2_PDL): everything after tf_pdl::enter().
extern "C" __global__ void tf_ink2_prep_conv(TF_INK2_PREP_ARGS, const ink2::ConvPrep cp) {
    tf_pdl::enter();
    ink2::prepConvRow<false>(TF_INK2_PREP_PASS, nullptr, nullptr, nullptr, nullptr, cp);
}

extern "C" __global__ void tf_ink2_prep_conv8(TF_INK2_PREP_ARGS, float* __restrict__ ksc, float* __restrict__ vsc,
                                              const ink2::ConvPrep cp) {
    tf_pdl::enter();
    ink2::prepConvRow<true>(TF_INK2_PREP_PASS, ksc, vsc, nullptr, nullptr, cp);
}

extern "C" __global__ void tf_ink2_prep_conv4(TF_INK2_PREP_ARGS, __half* __restrict__ ksc, __half* __restrict__ vsc,
                                              const ink2::ConvPrep cp, const int* __restrict__ pt, int max_pages) {
    tf_pdl::enter();
    ink2::prepConvRow<false, true>(TF_INK2_PREP_PASS, nullptr, nullptr, ksc, vsc, cp, pt, max_pages);
}

// Fused decode/verify int4 K/V short-conv + Q/rel/KV prep4 + rel_table in one dependent launch (128 threads/CTA).
// Exact 0-ULP parity with tf_ink2_prep_conv4 + tf_ink2_rel_table across r=1..32, sliding and global (paged or ring).
// Grid layout: [0..n_rel_blks) tile proj[16][32] in smem & compute rel_out + tab;
//              [n_rel_blks..n_rel_blks+n_q_blks) compute rotated q_out (4 heads/CTA);
//              [n_rel_blks+n_q_blks..) walk each stream's K/V conv + kv4 store (4 warps/CTA).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_prep_conv4_rel(
    TF_INK2_PREP_ARGS, int rows, __half* __restrict__ ksc4, __half* __restrict__ vsc4,
    const ink2::ConvPrep cp, const int* __restrict__ pt, int max_pages,
    const uint16_t* __restrict__ proj, uint16_t* __restrict__ tab) {
    using namespace ink2;
    tf_pdl::enter();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rel_rg = (rows + 3) >> 2;
    const int n_rel_blks = 32 * rel_rg;
    const int q_pairs = rows * heads;
    const int n_q_blks = (q_pairs + 3) >> 2;
    const int bid = static_cast<int>(blockIdx.x);

    if (bid < n_rel_blks) {
        __shared__ float sp[kRel][32];
        const int dtile = bid & 31;
        const int rg = bid >> 5;
        const int r_lo = rg * 4;
        const int r_hi = min(rows, r_lo + 4);
        const int d0 = dtile * 32;
        if (tid < 64) {
            const int j = tid >> 2;
            const int c8 = (tid & 3) * 8;
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(proj + j * kExtent + d0 + c8));
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sp[j][c8 + 2 * k]     = bf(static_cast<uint16_t>(w[k] & 0xffffu));
                sp[j][c8 + 2 * k + 1] = bf(static_cast<uint16_t>(w[k] >> 16));
            }
        }
        __syncthreads();
        const int total = (r_hi - r_lo) * heads;
        for (int pair = warp; pair < total; pair += 4) {
            const int row = r_lo + pair / heads;
            const int h = pair % heads;
            const size_t rh = static_cast<size_t>(row) * heads + h;
            const int pos = rpos[row];
            const float tau = global ? 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)) : 1.0f;
            float rv = lane < kRel ? bf(rel_raw[rh * kRel + lane]) * bf(rel_scale[h * kRel + lane]) : 0.0f;
            const float norm = sqrtf(warpSum(rv * rv));
            rv *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
            const uint16_t v16 = global ? tobf(bf(tobf(rv)) * tau) : tobf(rv);
            if (dtile == 0 && lane < kRel && rel_out) rel_out[rh * kRel + lane] = v16;
            const float rval = lane < kRel ? bf(v16) : 0.0f;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < kRel; ++j) acc += __shfl_sync(0xffffffffu, rval, j) * sp[j][lane];
            tab[rh * kExtent + d0 + lane] = tobf(acc);
        }
        return;
    }

    if (bid < n_rel_blks + n_q_blks) {
        const int qidx = (bid - n_rel_blks) * 4 + warp;
        if (qidx >= q_pairs) return;
        const int row = qidx / heads, h = qidx % heads;
        const int pos = rpos[row];
        const float tau = global ? 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)) : 1.0f;
        const uint2 qv = reinterpret_cast<const uint2*>(q_raw + (static_cast<size_t>(row) * heads + h) * kDim)[lane];
        const uint2 sv = reinterpret_cast<const uint2*>(q_scale + h * kDim)[lane];
        float x[4];
        x[0] = bf(qv.x & 0xffffu) * bf(sv.x & 0xffffu);
        x[1] = bf(qv.x >> 16)     * bf(sv.x >> 16);
        x[2] = bf(qv.y & 0xffffu) * bf(sv.y & 0xffffu);
        x[3] = bf(qv.y >> 16)     * bf(sv.y >> 16);
        clip(x, qk_clip);
        if (global) {
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = bf(tobf(x[i])) * tau;
        }
        kv4::hadamard(x, lane);
        const uint32_t o0 = pack(tobf(x[0]), tobf(x[1]));
        const uint32_t o1 = pack(tobf(x[2]), tobf(x[3]));
        reinterpret_cast<uint2*>(q_out + (static_cast<size_t>(row) * heads + h) * kDim)[lane] = make_uint2(o0, o1);
        return;
    }

    const int kv_idx = (bid - n_rel_blks - n_q_blks) * 4 + warp;
    const int kv_per_stream = 2 * kv_heads;
    const int stream_id = kv_idx / kv_per_stream;
    if (stream_id >= cp.n_streams) return;
    const int4 sg = cp.segs[stream_id];
    if (sg.y <= 0) return;
    const int local_kv = kv_idx - stream_id * kv_per_stream;
    const bool key = local_kv < kv_heads;
    const int h = key ? local_kv : local_kv - kv_heads;
    const int C = kv_heads * kDim, c0 = h * kDim + lane * 4;
    const float* in = reinterpret_cast<const float*>(key ? k_raw : v_raw);
    float* st = (key ? cp.k_state : cp.v_state) + static_cast<size_t>(sg.z) * cp.state_stride;
    const uint16_t* w = key ? cp.k_w : cp.v_w;
    const float* dyn = key ? cp.k_dyn : cp.v_dyn;
    float* hist = key ? cp.k_hist : cp.v_hist;
    const float4 vh0 = *reinterpret_cast<const float4*>(st + c0);
    const float4 vh1 = *reinterpret_cast<const float4*>(st + C + c0);
    const float4 vh2 = *reinterpret_cast<const float4*>(st + 2 * C + c0);
    float h0[4] = {vh0.x, vh0.y, vh0.z, vh0.w};
    float h1[4] = {vh1.x, vh1.y, vh1.z, vh1.w};
    float h2[4] = {vh2.x, vh2.y, vh2.z, vh2.w};
    for (int t = sg.x; t < sg.x + sg.y; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c0;
        const float4 vin = *reinterpret_cast<const float4*>(in + at);
        if (hist) *reinterpret_cast<float4*>(hist + at) = vin;
        const float xin_a[4] = {vin.x, vin.y, vin.z, vin.w};
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i;
            const float xin = xin_a[i];
            float cy;
            if (dyn) {
                const float* d = dyn + (static_cast<size_t>(t) * kv_heads + h) * 4;
                cy = __fadd_rn(__fmul_rn(__fadd_rn(bf(w[c]), d[0]), xin),
                               __fmul_rn(__fadd_rn(bf(w[C + c]), d[1]), h2[i]));
                cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(bf(w[2 * C + c]), d[2]), h1[i]));
                cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(bf(w[3 * C + c]), d[3]), h0[i]));
                cy = __fdiv_rn(__fadd_rn(cy, xin), 3.0f);
            } else {
                const uint2 wu = *reinterpret_cast<const uint2*>(w + static_cast<size_t>(c) * 4);
                cy = __fadd_rn(__fmul_rn(bf(wu.x & 0xffffu), h0[i]), __fmul_rn(bf(wu.x >> 16), h1[i]));
                cy = __fadd_rn(cy, __fmul_rn(bf(wu.y & 0xffffu), h2[i]));
                cy = __fadd_rn(cy, __fmul_rn(bf(wu.y >> 16), xin));
                cy = __fdiv_rn(__fadd_rn(cy, xin), 2.2360679774997896f);
            }
            x[i] = bf(tobf(cy));
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = xin;
        }
        kvRow<false, true>(x, lane, key, h, rpos[t], segs[rseg[t]], kc, vc, ring, qk_clip, eps,
                           nullptr, nullptr, ksc4, vsc4, kv_heads, pt, max_pages);
    }
    *reinterpret_cast<float4*>(st + c0)         = make_float4(h0[0], h0[1], h0[2], h0[3]);
    *reinterpret_cast<float4*>(st + C + c0)     = make_float4(h1[0], h1[1], h1[2], h1[3]);
    *reinterpret_cast<float4*>(st + 2 * C + c0) = make_float4(h2[0], h2[1], h2[2], h2[3]);
}

// tab[row, head, d] = bf16(rel[row, head, :] . proj[:, d]) for d < 1024, fp32 sums in tap order (rel_logits_proj).
// A dependent launch in decode graphs: rel (prep's rows) read coherently after tf_pdl::enter().
extern "C" __global__ void tf_ink2_rel_table(const uint16_t* rel, const uint16_t* __restrict__ proj,
                                             uint16_t* __restrict__ tab) {
    using namespace ink2;
    tf_pdl::enter();
    const size_t rh = blockIdx.x;
    float r[kRel];
    for (int j = 0; j < kRel; ++j) r[j] = bf(rel[rh * kRel + j]);
    for (int d = threadIdx.x; d < kExtent; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kRel; ++j) acc += r[j] * bf(proj[j * kExtent + d]);
        tab[rh * kExtent + d] = tobf(acc);
    }
}

namespace ink2 {

// A global chunk's keys fold in sub-chunks of kSub, in a block each (split) or in order in the chunk's: same bits.
constexpr int kSub = 1024;

// A part (m, l) into a running (mm, ll); a, b scale old and new sums (explicit roundings: both kernels fold alike).
__device__ __forceinline__ void fold(float& mm, float& ll, float m, float l, float& a, float& b) {
    const float mn = fmaxf(mm, m);
    a = exp2f(mm - mn);
    b = exp2f(m - mn);
    ll = __fadd_rn(__fmul_rn(ll, a), __fmul_rn(l, b));
    mm = mn;
}

__device__ __forceinline__ float scaled(float o, float a, float p, float b) {
    return __fadd_rn(__fmul_rn(o, a), __fmul_rn(p, b));
}

// 64 (row, head) pairs of a key head over a block's keys (FOLD: a global chunk, split: a sub-chunk, else a chunk).
// DB (TF_INKLING2_ATTN_DB): each next K/V tile's loads in flight while the current one is summed; the same tiles,
// values and sums in the same order as the synchronous loads, so the same bits.
// REL (TF_INKLING2_REL_FUSED, int4 DB sliding prompt calls): no bias table. Each 64-key tile's biases are made in
// shared memory beside the dequantization, as tf_ink2_rel_table makes them (16 ordered FFMAs over j, one bf16 round),
// from the rows' bf16 rel vectors and a 16 x kRelSpan bf16 slice of rel_logits_proj (widened as tf_ink2_rel_table
// widens them), so each score adds the same bf16 bias. 47.7 KB of static shared memory with the K/V tile.
constexpr int kRelSpan = 80;  // distances one tile's keys and rows reach: 64 keys + 63 / group rows (group 6: 75)
template <bool FOLD, bool KV8, bool KV4 = false, bool DB = false, bool REL = false>
__device__ __forceinline__ void attnTile(const uint16_t* q, const uint16_t* kc,
                                         const uint16_t* vc, const uint16_t* tab,
                                         const Seg* segs, const int2* tiles,
                                         float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                                         int kv_heads, int ring, int window, int chunk, int c0, int chunks,
                                         float scale, int split, uint16_t* ks, uint16_t* vs,
                                         const float* ksc, const float* vsc,
                                         const __half* ksc4 = nullptr,
                                         const __half* vsc4 = nullptr,
                                         const uint16_t* rel = nullptr, const uint16_t* proj = nullptr,
                                         uint16_t (*rs)[kRel + 2] = nullptr, uint16_t (*ps)[kRelSpan] = nullptr,
                                         uint16_t (*bs)[kKeys + 2] = nullptr, const int* __restrict__ pt = nullptr,
                                         int max_pages = 0) {
    const int2 tile = tiles[blockIdx.x];
    const Seg s = segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int subs = chunk / kSub;
    const int kvh = blockIdx.y;
    // sliding layers count chunks from the tile's first key and store them from each row's first chunk
    int c, sub = 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool busy = m0 + warp * 16 < total;  // a warp past the tile's pairs only loads keys
    int mr[2], pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        mr[i] = m0 + warp * 16 + g + i * 8;
        ok[i] = mr[i] < total;
        const int lr = ok[i] ? mr[i] / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = window > 0 ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr[i] % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[FOLD ? 16 : 1][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    if (FOLD)
        for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int step = FOLD ? kSub : b_hi - b_lo + 1;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        auto compute = [&](const int kt, const uint16_t* ks, const uint16_t* vs) {
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint16_t* krow = ks + (8 * j + g) * kPad + 2 * t;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int kp = kt + 8 * j + 2 * t + (e & 1);
                    const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                    const int d = pos[i] - kp;
                    float bias;
                    if constexpr (REL) {
                        bias = live && d < kExtent ? bf(bs[warp * 16 + g + i * 8][kp - kt]) : 0.0f;
                    } else {
                        bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                    }
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][e]);
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint16_t p[8][4];
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[j][e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[j][e]);
                }
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pack(p[2 * u][0], p[2 * u][1]), a1 = pack(p[2 * u][2], p[2 * u][3]);
                const uint32_t a2 = pack(p[2 * u + 1][0], p[2 * u + 1][1]);
                const uint32_t a3 = pack(p[2 * u + 1][2], p[2 * u + 1][3]);
                const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + g;
                for (int n = 0; n < 16; ++n) {
                    const uint16_t* vp = v0 + 8 * n;
                    const uint32_t b0 = pack(vp[0], vp[kPad]);
                    const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b0, b1);
                }
            }
        };
        const int kt0 = k_lo & ~(kKeys - 1);
        if constexpr (DB && !KV8 && !KV4) {
            // bf16: tile it + 1 streams into the other stage (cp.async, zeros outside [k_lo, k_hi]) while tile it is
            // summed; ks and vs hold two stages each
            const int nt = k_hi < kt0 ? 0 : (k_hi - kt0) / kKeys + 1;
            auto issue = [&](int it) {
                const int kt = kt0 + it * kKeys;
                const size_t slot0 = static_cast<size_t>(kt % ring);
                uint16_t* kd = ks + (it & 1) * kKeys * kPad;
                uint16_t* vd = vs + (it & 1) * kKeys * kPad;
                for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
                    const int key = e >> 4, col = (e & 15) * 8;
                    const int kp = kt + key;
                    const bool in = kp >= k_lo && kp <= k_hi;
                    const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
                    tf_common::cp16z(kd + key * kPad + col, kc + at, in);
                    tf_common::cp16z(vd + key * kPad + col, vc + at, in);
                }
                tf_common::cp_commit();
            };
            if (nt > 0) issue(0);
            for (int it = 0; it < nt; ++it) {
                if (it + 1 < nt) issue(it + 1);
                else tf_common::cp_commit();
                tf_common::cp_wait<1>();
                __syncthreads();
                if (busy) compute(kt0 + it * kKeys, ks + (it & 1) * kKeys * kPad, vs + (it & 1) * kKeys * kPad);
                __syncthreads();  // every warp is past this stage before tile it + 2 refills it
            }
        } else if constexpr (DB) {
            // fp8 and int4: tile it + 1's raw codes and scales load into registers while tile it is summed, then
            // dequantize into the one K/V tile as the synchronous load writes it (no shared memory past it)
            constexpr int kPer = kKeys * (kDim / 8) / 128;  // 8-element groups a thread loads of K (and of V)
            using Code = typename std::conditional<KV4, uint32_t, uint2>::type;
            using Scale = typename std::conditional<KV4, __half, float>::type;
            Code kr[kPer], vr[kPer];
            Scale kq[kPer], vq[kPer];
            auto fetch = [&](int kt) {
                const size_t tile_base =
                    (KV4 && pt) ? (((static_cast<size_t>(pt[s.pad * max_pages + (kt >> 10)]) * kv_heads + kvh) << 10) +
                                   (kt & 1023)) * kDim
                                : head_base + static_cast<size_t>(kt % ring) * kDim;
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    const int e = threadIdx.x + j * 128;
                    const int key = e >> 4, col = (e & 15) * 8;
                    const int kp = kt + key;
                    if (kp >= k_lo && kp <= k_hi) {
                        const size_t at = tile_base + static_cast<size_t>(key) * kDim + col;
                        if constexpr (KV4) {
                            kr[j] = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(kc) + at / 2);
                            vr[j] = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(vc) + at / 2);
                            kq[j] = ksc4[at / kv4::kGroup];
                            vq[j] = vsc4[at / kv4::kGroup];
                        } else {
                            kr[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + at);
                            vr[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + at);
                            kq[j] = ksc[at / kDim];
                            vq[j] = vsc[at / kDim];
                        }
                    }
                }
            };
            // REL: this thread makes pair bp's biases for keys bh * 32 .. + 31 of each tile (two threads a pair)
            const int bp = threadIdx.x >> 1, bh = threadIdx.x & 1;
            const int bm = m0 + bp;
            const bool bok = bm < total;
            const int bpos = bok ? s.p0 + bm / group : 0;
            const int pos_min = s.p0 + m0 / group;
            if constexpr (REL) {
                for (int e = threadIdx.x; e < kKeys * kRel; e += 128) {  // the tile's 64 pairs' rel vectors
                    const int pp = e / kRel, j = e % kRel, mm = m0 + pp;
                    uint16_t v = 0;
                    if (mm < total) {
                        const size_t rh = static_cast<size_t>(s.row0 + mm / group) * heads + kvh * group + mm % group;
                        v = rel[rh * kRel + j];
                    }
                    rs[pp][j] = v;
                }
            }
            if (kt0 <= k_hi) fetch(kt0);
            for (int kt = kt0; kt <= k_hi; kt += kKeys) {
                __syncthreads();
                const int dlo = max(0, pos_min - (kt + kKeys - 1));  // the tile's least distance
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    const int e = threadIdx.x + j * 128;
                    const int key = e >> 4, col = (e & 15) * 8;
                    const int kp = kt + key;
                    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                    if (kp >= k_lo && kp <= k_hi) {
                        if constexpr (KV4) {
                            kv = kv4::deqWord(kr[j], kq[j]);
                            vv = kv4::deqWord(vr[j], vq[j]);
                        } else {
                            kv = deq8(kr[j], kq[j]);
                            vv = deq8(vr[j], vq[j]);
                        }
                    }
                    *reinterpret_cast<uint4*>(ks + key * kPad + col) = kv;
                    *reinterpret_cast<uint4*>(vs + key * kPad + col) = vv;
                }
                // braced: nvcc's front end attaches a `#pragma unroll` loop that follows an unbraced discarded
                // `if constexpr` body to that body (the dequantization vanished from tf_ink2_attn_db{8,4})
                if constexpr (REL) {
                    for (int e = threadIdx.x; e < kRel * kRelSpan; e += 128) {
                        const int j = e / kRelSpan, x = e % kRelSpan, d = dlo + x;
                        ps[j][x] = d < kExtent ? proj[j * kExtent + d] : uint16_t{0};
                    }
                }
                __syncthreads();
                if constexpr (REL) {
                    if (bok)
                        for (int kk = 0; kk < 32; ++kk) {
                            const int key = bh * 32 + kk, d = bpos - (kt + key);
                            if (d < 0 || d >= kExtent) continue;  // compute() reads no bias there
                            float a = 0.0f;
#pragma unroll
                            for (int j = 0; j < kRel; ++j) a = __fmaf_rn(bf(rs[bp][j]), bf(ps[j][d - dlo]), a);
                            bs[bp][key] = tobf(a);
                        }
                    __syncthreads();
                }
                if (kt + kKeys <= k_hi) fetch(kt + kKeys);
                if (busy) compute(kt, ks, vs);
            }
        } else {
            for (int kt = kt0; kt <= k_hi; kt += kKeys) {
                __syncthreads();
                const size_t tile_base =
                    (KV4 && pt) ? (((static_cast<size_t>(pt[s.pad * max_pages + (kt >> 10)]) * kv_heads + kvh) << 10) +
                                   (kt & 1023)) * kDim
                                : head_base + static_cast<size_t>(kt % ring) * kDim;
                for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
                    const int key = e >> 4, col = (e & 15) * 8;
                    const int kp = kt + key;
                    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                    if (kp >= k_lo && kp <= k_hi) {
                        const size_t at = tile_base + static_cast<size_t>(key) * kDim + col;
                        if constexpr (KV4) {
                            kv = kv4::deq8(reinterpret_cast<const uint8_t*>(kc), ksc4, at);
                            vv = kv4::deq8(reinterpret_cast<const uint8_t*>(vc), vsc4, at);
                        } else if constexpr (KV8) {
                            kv = deq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + at),
                                      ksc[at / kDim]);
                            vv = deq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + at),
                                      vsc[at / kDim]);
                        } else {
                            kv = *reinterpret_cast<const uint4*>(kc + at);
                            vv = *reinterpret_cast<const uint4*>(vc + at);
                        }
                    }
                    *reinterpret_cast<uint4*>(ks + key * kPad + col) = kv;
                    *reinterpret_cast<uint4*>(vs + key * kPad + col) = vv;
                }
                __syncthreads();
                if (busy) compute(kt, ks, vs);
            }
        }
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
        if (FOLD) {
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i]) continue;  // the merge folds a row's sub-chunks up to its own
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        // a chunk outside the row's keys stores nothing: its slot is a neighbour (row, head)'s (kernels.partialSlot)
        if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk || b_lo > pos[i]) continue;
        const size_t at = split ? prow[i] * chunks + (c - c0) * subs + sub
                                : prow[i] * chunks + (c - (window > 0 ? lo[i] / chunk : c0));
        if (t == 0) part_ml[at] = FOLD ? make_float2(M[i], L[i]) : make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) {
            const float x = FOLD ? O[FOLD ? n : 0][2 * i] : acc[n][2 * i];
            const float y = FOLD ? O[FOLD ? n : 0][2 * i + 1] : acc[n][2 * i + 1];
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(x, y);
        }
    }
}

}  // namespace ink2

// Sliding layers (a chunk a block) and split global calls (a sub-chunk a block, `chunks` partials a row and head).
// tf_ink2_attn{,8,4} and tf_ink2_attn_db{,8,4} are dependent launches in decode graphs (TF_INKLING2_PDL): q, the
// caches, table, segments, tiles and scales are plain loads, all after tf_pdl::enter().
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn(const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
                 const uint16_t* tab, const Seg* segs, const int2* tiles,
                 float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                 int window, int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
    tf_pdl::enter();
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false, false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0,
                           chunks, scale, split, ks, vs, nullptr, nullptr);
}

// tf_ink2_attn over fp8 caches.
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn8(const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
                  const uint16_t* tab, const Seg* segs, const int2* tiles,
                  float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                  int window, int chunk, int c0, int chunks, float scale, int split, const float* ksc,
                  const float* vsc) {
    using namespace ink2;
    tf_pdl::enter();
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0,
                          chunks, scale, split, ks, vs, ksc, vsc);
}

// tf_ink2_attn over int4 caches (q and the partials in the rotated basis).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn4(const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
                  const uint16_t* tab, const Seg* segs, const int2* tiles,
                  float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                  int window, int chunk, int c0, int chunks, float scale, int split, const __half* ksc,
                  const __half* vsc, const int* pt, int max_pages) {
    using namespace ink2;
    tf_pdl::enter();
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false, false, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk,
                                 c0, chunks, scale, split, ks, vs, nullptr, nullptr, ksc, vsc, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, pt, max_pages);
}

// tf_ink2_attn{,8,4} with each next K/V tile's loads in flight while the current one is summed (TF_INKLING2_ATTN_DB):
// the same tiles and sums, so the same bits. bf16: two cp.async stages of K and V in dynamic shared memory
// (kernels.zig db_shared); fp8 and int4: the next tile's codes and scales in registers, the one tile as before.
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_db(const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
                    const uint16_t* tab, const Seg* segs, const int2* tiles,
                    float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                    int window, int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
    tf_pdl::enter();
    extern __shared__ __align__(16) uint16_t dsm[];
    attnTile<false, false, false, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window,
                                        chunk, c0, chunks, scale, split, dsm, dsm + 2 * kKeys * kPad, nullptr,
                                        nullptr);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_db8(const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
                     const uint16_t* tab, const Seg* segs, const int2* tiles,
                     float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                     int window, int chunk, int c0, int chunks, float scale, int split, const float* ksc,
                     const float* vsc) {
    using namespace ink2;
    tf_pdl::enter();
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false, true, false, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window,
                                       chunk, c0, chunks, scale, split, ks, vs, ksc, vsc);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_db4(const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
                     const uint16_t* tab, const Seg* segs, const int2* tiles,
                     float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                     int window, int chunk, int c0, int chunks, float scale, int split,
                     const __half* ksc, const __half* vsc, const int* pt, int max_pages) {
    using namespace ink2;
    tf_pdl::enter();
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false, false, true, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window,
                                       chunk, c0, chunks, scale, split, ks, vs, nullptr, nullptr, ksc, vsc, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, pt, max_pages);
}

// tf_ink2_attn_db4 for sliding prompt calls without a bias table (TF_INKLING2_REL_FUSED): rel [rows x heads][16] and
// rel_logits_proj [16][1024] in place of tab; the same scores, partials and bits.
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_db4r(const uint16_t* q, const uint16_t* kc, const uint16_t* vc,
                      const uint16_t* tab, const Seg* segs, const int2* tiles,
                      float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                      int window, int chunk, int c0, int chunks, float scale, int split,
                      const __half* ksc, const __half* vsc, const uint16_t* rel, const uint16_t* proj) {
    using namespace ink2;
    tf_pdl::enter();
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ uint16_t rs[kKeys][kRel + 2];   // 9-word rows: a warp's 16 query pairs read 16 banks in the bias phase
    __shared__ uint16_t ps[kRel][kRelSpan];
    __shared__ uint16_t bs[kKeys][kKeys + 2];
    attnTile<false, false, true, true, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window,
                                             chunk, c0, chunks, scale, split, ks, vs, nullptr, nullptr, ksc, vsc, rel,
                                             proj, rs, ps, bs);
}

// Global layers a chunk a block, its sub-chunks folded in order (prompt calls: no partial a sub-chunk).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                      const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                      const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                      int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<true, false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks,
                          scale, 0, ks, vs, nullptr, nullptr);
}

// tf_ink2_attn_fold over fp8 caches.
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold8(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                       const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                       const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                       int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale,
                       const float* __restrict__ ksc, const float* __restrict__ vsc) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<true, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks,
                         scale, 0, ks, vs, ksc, vsc);
}

// tf_ink2_attn_fold over int4 caches.
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold4(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                       const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                       const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                       int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale,
                       const __half* __restrict__ ksc, const __half* __restrict__ vsc,
                       const int* __restrict__ pt, int max_pages) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<true, false, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0,
                                chunks, scale, 0, ks, vs, nullptr, nullptr, ksc, vsc, nullptr, nullptr, nullptr,
                                nullptr, nullptr, pt, max_pages);
}

namespace ink2 {

// Per (row, head): its chunks folded in order (subs > 1: each from its sub-chunks first), the sink, then the gate.
// KV4: the folded output is in the rotated basis; H (its own inverse) takes it back before the gate.
template <bool KV4>
__device__ __forceinline__ void mergeRow(const float* part_o, const float2* part_ml,
                                         const uint16_t* sink, const uint16_t* gate,
                                         const int* rpos, uint16_t* __restrict__ out, int heads,
                                         int window, int chunk, int c0, int chunks, int subs) {
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads), d = threadIdx.x;
    const int pos = rpos[row];
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int c = lo / chunk; c <= pos / chunk; ++c) {
        float2 ml;
        float po;
        if (subs > 1) {
            float M = -INFINITY, L = 0.0f, O = 0.0f;
            const int last = min(subs - 1, (pos - c * chunk) / kSub);
            for (int u = 0; u <= last; ++u) {
                const size_t at = rh * chunks + (c - c0) * subs + u;
                const float2 sm = part_ml[at];
                float a, b;
                fold(M, L, sm.x, sm.y, a, b);
                O = scaled(O, a, part_o[at * kDim + d], b);
            }
            ml = make_float2(M, L);
            po = O;
        } else {
            const size_t at = rh * chunks + (c - (window > 0 ? lo / chunk : c0));
            ml = part_ml[at];
            po = part_o[at * kDim + d];
        }
        const float mn = fmaxf(mm, ml.x);
        const float a = exp2f(mm - mn), b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = o * a + po * b;
        mm = mn;
    }
    const float sk = bf(sink[rh]) * kLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = exp2f(mm - mf);
    float y = o * a / (ll * a + exp2f(sk - mf));
    if constexpr (KV4) {
        __shared__ float sh[kDim];
        y = kv4::hadamardBlock(y, d, sh);
    }
    const float gv = bf(gate[rh * kDim + d]);
    out[rh * kDim + d] = tobf(y * (1.0f / (1.0f + expf(-gv))));
}

}  // namespace ink2

// every input another grid's rows (plain: dependent launches in decode graphs), the output after tf_pdl::enter()
#define TF_INK2_MERGE_ARGS                                                                                         \
    const float *part_o, const float2 *part_ml, const uint16_t *sink,                                              \
        const uint16_t *gate, const int *rpos, uint16_t *__restrict__ out, int heads,                              \
        int window, int chunk, int c0, int chunks, int subs
#define TF_INK2_MERGE_PASS part_o, part_ml, sink, gate, rpos, out, heads, window, chunk, c0, chunks, subs

extern "C" __global__ void tf_ink2_merge(TF_INK2_MERGE_ARGS) {
    tf_pdl::enter();
    ink2::mergeRow<false>(TF_INK2_MERGE_PASS);
}

// tf_ink2_merge for int4 caches: the output rotated back by H before the gate (128 threads a block).
extern "C" __global__ void tf_ink2_merge4(TF_INK2_MERGE_ARGS) {
    tf_pdl::enter();
    ink2::mergeRow<true>(TF_INK2_MERGE_PASS);
}

// TF_INKLING2_FA2_SLIDING: single-pass FlashAttention-2 sliding prompt kernel for int4 KV caches (8 warps = 128 pairs
// a block, ldmatrix4/ldmatrix4t swizzled smem, Tensor Core relative bias, fused sink + Hadamard + sigmoid-gate epilogue;
// skips part_o/part_ml DRAM traffic and tf_ink2_merge4). Requires group >= 6, ring % 64 == 0, window <= 1024.
namespace fa2sl {
constexpr int kDim = 128;
constexpr int kRel = 16;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kWarps = 8;
constexpr int kPairs = kWarps * 16;
constexpr int kThreads = kWarps * 32;
constexpr int kRelSpan = 96;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ int piece(int key, int c) { return key * kDim + ((c ^ (key & 7)) << 3); }
}  // namespace fa2sl

extern "C" __global__ void __launch_bounds__(fa2sl::kThreads, 1)
tf_ink2_attn_sl_prompt4(const uint16_t* __restrict__ q,
                        const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                        const __half* __restrict__ ksc4, const __half* __restrict__ vsc4,
                        const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj,
                        const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                        const ink2::Seg* __restrict__ segs,
                        uint16_t* __restrict__ out,
                        int heads, int kv_heads, int ring, int window, float scale) {
    using namespace fa2sl;
    __shared__ __align__(16) uint16_t ks_bs[kPairs * 72];
    __shared__ __align__(16) uint16_t vs[kKeys * kDim];
    __shared__ __align__(16) uint16_t ps[kRel * kRelSpan];

    const ink2::Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int kvh = blockIdx.y;

    const int m_last = min(m0 + kPairs - 1, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = max(0, s.p0 + m0 / group - window + 1);
    const int kt0 = tile_lo & ~(kKeys - 1);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const int w_first = s.p0 + w0 / group;
    const int w_last = s.p0 + min(w0 + 15, total - 1) / group;
    const int w_lo = max(0, w_first - window + 1);
    const int pos_min = s.p0 + m0 / group;

    int pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    uint32_t ra[4];

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = max(0, pos[i] - window + 1);
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t* rsrc = reinterpret_cast<const uint32_t*>(rel + prow[i] * kRel + 2 * t);
        ra[i] = ok[i] ? rsrc[0] : 0u;
        ra[i + 2] = ok[i] ? rsrc[4] : 0u;
    }

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;

    constexpr int kPer = (kKeys * (kDim / 8)) / kThreads;
    uint32_t kr[kPer], vr[kPer];
    __half kq[kPer], vq[kPer];

    auto fetch = [&](int kt) {
        const size_t slot0 = static_cast<size_t>(kt % ring);
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int e = threadIdx.x + j * kThreads;
            const int key = e >> 4, col = (e & 15) * 8;
            const int kp = kt + key;
            if (kp >= tile_lo && kp <= tile_hi) {
                const size_t at = head_base + (slot0 + key) * kDim + col;
                kr[j] = *reinterpret_cast<const uint32_t*>(kc + at / 2);
                vr[j] = *reinterpret_cast<const uint32_t*>(vc + at / 2);
                kq[j] = ksc4[at / kv4::kGroup];
                vq[j] = vsc4[at / kv4::kGroup];
            }
        }
    };

    if (kt0 <= tile_hi) fetch(kt0);

    for (int kt = kt0; kt <= tile_hi; kt += kKeys) {
        __syncthreads();
        const int dlo = max(0, pos_min - (kt + kKeys - 1));
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int e = threadIdx.x + j * kThreads;
            const int key = e >> 4;
            const int kp = kt + key;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp >= tile_lo && kp <= tile_hi) {
                kv = kv4::deqWord(kr[j], kq[j]);
                vv = kv4::deqWord(vr[j], vq[j]);
            }
            *reinterpret_cast<uint4*>(ks_bs + piece(key, e & 15)) = kv;
            *reinterpret_cast<uint4*>(vs + piece(key, e & 15)) = vv;
        }
        for (int e = threadIdx.x; e < kRel * kRelSpan; e += kThreads) {
            const int j = e / kRelSpan, x = e % kRelSpan, d = dlo + x;
            ps[j * kRelSpan + x] = d < kExtent ? proj[j * kExtent + d] : uint16_t{0};
        }
        __syncthreads();

        if (kt + kKeys <= tile_hi) fetch(kt + kKeys);

        const bool active = busy && (kt <= w_last) && (kt + kKeys - 1 >= w_lo);
        float sc[8][4];
        if (active) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks_bs + piece(8 * j + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
        }
        __syncthreads();

        if (active) {
            const int d_wlo = max(0, w_first - (kt + kKeys - 1));
            const int x0 = d_wlo - dlo;
            uint16_t* wbs = ks_bs + warp * 16 * 72;
#pragma unroll
            for (int nb = 0; nb < 9; ++nb) {
                const int col = x0 + nb * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (col < kRelSpan) {
                    b0 = pack(ps[(2 * t) * kRelSpan + col], ps[(2 * t + 1) * kRelSpan + col]);
                    b1 = pack(ps[(2 * t + 8) * kRelSpan + col], ps[(2 * t + 9) * kRelSpan + col]);
                }
                float bd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                qmm_frag::mma(bd, ra[0], ra[1], ra[2], ra[3], b0, b1);
                wbs[g * 72 + nb * 8 + 2 * t] = tobf(bd[0]);
                wbs[g * 72 + nb * 8 + 2 * t + 1] = tobf(bd[1]);
                wbs[(g + 8) * 72 + nb * 8 + 2 * t] = tobf(bd[2]);
                wbs[(g + 8) * 72 + nb * 8 + 2 * t + 1] = tobf(bd[3]);
            }
            __syncwarp();

            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int kp = kt + 8 * j + 2 * t + (e & 1);
                    const bool live = ok[i] && kp >= lo[i] && kp <= pos[i];
                    const int d = pos[i] - kp;
                    const float bias = (live && d < kExtent) ? bf(wbs[(g + i * 8) * 72 + (d - d_wlo)]) : 0.0f;
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][e]);
                }
            }
            float alpha[2], mu[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint32_t pk[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
    }

    __syncthreads();
    if (!busy) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
    float* ew4 = reinterpret_cast<float*>(vs) + warp * 4 * kDim;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float sk = ok[i] ? bf(sink[prow[i]]) * kLog2e : -INFINITY;
        const float mf = fmaxf(m[i], sk);
        const float a = exp2f(m[i] - mf);
        const float inv = ok[i] ? a / (l[i] * a + exp2f(sk - mf)) : 0.0f;
#pragma unroll
        for (int half_g = 0; half_g < 2; ++half_g) {
            if ((g >> 2) == half_g) {
                float* row_s = ew4 + (g & 3) * kDim;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    row_s[n * 8 + 2 * t] = acc[n][2 * i] * inv;
                    row_s[n * 8 + 2 * t + 1] = acc[n][2 * i + 1] * inv;
                }
            }
            __syncwarp();
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int mr = w0 + i * 8 + half_g * 4 + r;
                if (mr >= total) continue;
                const int lr = mr / group;
                const size_t rh = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (mr % group);
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = ew4[r * kDim + lane * 4 + j];
                kv4::hadamard(v, lane);
                const uint16_t* gp = gate + rh * kDim + lane * 4;
                uint16_t* op = out + rh * kDim + lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gv = bf(gp[j]);
                    op[j] = tobf(v[j] * (1.0f / (1.0f + expf(-gv))));
                }
            }
            __syncwarp();
        }
    }
}

namespace ink2 {

// Per sliding-layer device pointers for compact sliding-window snapshot pack/unpack (32 B, 16-byte aligned).
struct SlidingLayerPtrs {
    uint64_t kc;
    uint64_t vc;
    uint64_t ks;
    uint64_t vs;
};

}  // namespace ink2

// Compact sliding-window KV snapshot pack/unpack across all sliding layers in one launch.
// Live ring layout: [slots][kv_heads][ring][row_bytes] for K/V codes (+ optional fp8/int4 scales).
// Compact snapshot layout per sliding layer `sl`:
//   [K codes: kv*snap_rows*code_row_bytes][V codes: kv*snap_rows*code_row_bytes]
//   [K scales: kv*snap_rows*scale_row_bytes][V scales: kv*snap_rows*scale_row_bytes]
// Pack (pack == 1): copies logical [lo_keep, at) where keep_rows = min(at, snap_rows) from `slot` into `snap_buf`.
// Unpack (pack == 0): restores [lo_keep, at) into `slot` at exact `pos % ring` indices AND zero-fills chunk-aligned
// (256-row) boundary padding [lo_keep - pad_left, lo_keep) and [at, at + pad_right) with canonical non-NaN zeros
// (int4: 0x88 code nibbles + 0.0h scales; bf16/fp8: 0x00). Caller guarantees pad_left + keep_rows + pad_right <= ring,
// so u -> (r_start0 + u) % ring is injective and never overwrites restored live rows or races between threads.
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_sliding_snap(const ink2::SlidingLayerPtrs* __restrict__ layers,
                     uint8_t* __restrict__ snap_buf,
                     int n_sliding,
                     int kv_heads,
                     int ring,
                     int snap_rows,
                     int slot,
                     int kv_kind,
                     int keep_rows,
                     int pad_left,
                     int pad_right,
                     int r_start0,
                     int pack) {
    const int sl = static_cast<int>(blockIdx.y);
    const int hz = static_cast<int>(blockIdx.z);
    if (sl >= n_sliding || hz >= 2 * kv_heads) return;
    const int total_rows = pack ? keep_rows : (pad_left + keep_rows + pad_right);
    const int u0 = static_cast<int>(blockIdx.x) * 64;
    if (u0 >= total_rows) return;
    const int rows_here = min(64, total_rows - u0);

    const int h = hz >> 1;
    const int is_v = hz & 1;
    const ink2::SlidingLayerPtrs lp = layers[sl];

    // log2(uint4s per row): int4 = 4 (64 B), fp8 = 8 (128 B), bf16 = 16 (256 B).
    const int code_shift = kv_kind == 2 ? 2 : (kv_kind == 1 ? 3 : 4);
    const int row_u4 = 1 << code_shift;
    const int code_row_bytes = row_u4 << 4;
    const int scale_row_bytes = kv_kind == 2 ? 8 : (kv_kind == 1 ? 4 : 0);

    const size_t ring_head_idx = static_cast<size_t>(slot) * kv_heads + h;
    uint8_t* __restrict__ ring_codes =
        reinterpret_cast<uint8_t*>(is_v ? lp.vc : lp.kc) +
        ring_head_idx * static_cast<size_t>(ring) * code_row_bytes;

    const size_t layer_code_bytes = static_cast<size_t>(kv_heads) * snap_rows * code_row_bytes;
    const size_t layer_scale_bytes = static_cast<size_t>(kv_heads) * snap_rows * scale_row_bytes;
    const size_t layer_stride = 2 * (layer_code_bytes + layer_scale_bytes);
    uint8_t* __restrict__ snap_layer = snap_buf + static_cast<size_t>(sl) * layer_stride;
    uint8_t* __restrict__ snap_codes =
        snap_layer + (is_v ? layer_code_bytes : 0) +
        static_cast<size_t>(h) * snap_rows * code_row_bytes;

    const int total_u4 = rows_here << code_shift;
    const int mask_u4 = row_u4 - 1;
    const uint32_t zero_word = kv_kind == 2 ? 0x88888888u : 0u;
    const uint4 zero_u4 = make_uint4(zero_word, zero_word, zero_word, zero_word);

    for (int idx = static_cast<int>(threadIdx.x); idx < total_u4; idx += 128) {
        const int local_row = idx >> code_shift;
        const int v = idx & mask_u4;
        const int u = u0 + local_row;
        int r = r_start0 + u;
        if (r >= ring) r -= ring;
        const size_t ring_u4_off = (static_cast<size_t>(r) << code_shift) + v;
        if (pack) {
            const size_t snap_u4_off = (static_cast<size_t>(u) << code_shift) + v;
            reinterpret_cast<uint4*>(snap_codes)[snap_u4_off] =
                reinterpret_cast<const uint4*>(ring_codes)[ring_u4_off];
        } else if (u >= pad_left && u < pad_left + keep_rows) {
            const size_t snap_u4_off = (static_cast<size_t>(u - pad_left) << code_shift) + v;
            reinterpret_cast<uint4*>(ring_codes)[ring_u4_off] =
                reinterpret_cast<const uint4*>(snap_codes)[snap_u4_off];
        } else {
            reinterpret_cast<uint4*>(ring_codes)[ring_u4_off] = zero_u4;
        }
    }

    if (scale_row_bytes > 0) {
        uint8_t* __restrict__ ring_scales =
            reinterpret_cast<uint8_t*>(is_v ? lp.vs : lp.ks) +
            ring_head_idx * static_cast<size_t>(ring) * scale_row_bytes;
        uint8_t* __restrict__ snap_scales =
            snap_layer + 2 * layer_code_bytes + (is_v ? layer_scale_bytes : 0) +
            static_cast<size_t>(h) * snap_rows * scale_row_bytes;

        for (int local_row = static_cast<int>(threadIdx.x); local_row < rows_here; local_row += 128) {
            const int u = u0 + local_row;
            int r = r_start0 + u;
            if (r >= ring) r -= ring;
            if (kv_kind == 2) {
                if (pack) {
                    reinterpret_cast<uint64_t*>(snap_scales)[u] =
                        reinterpret_cast<const uint64_t*>(ring_scales)[r];
                } else if (u >= pad_left && u < pad_left + keep_rows) {
                    reinterpret_cast<uint64_t*>(ring_scales)[r] =
                        reinterpret_cast<const uint64_t*>(snap_scales)[u - pad_left];
                } else {
                    reinterpret_cast<uint64_t*>(ring_scales)[r] = 0ull;
                }
            } else {
                if (pack) {
                    reinterpret_cast<uint32_t*>(snap_scales)[u] =
                        reinterpret_cast<const uint32_t*>(ring_scales)[r];
                } else if (u >= pad_left && u < pad_left + keep_rows) {
                    reinterpret_cast<uint32_t*>(ring_scales)[r] =
                        reinterpret_cast<const uint32_t*>(snap_scales)[u - pad_left];
                } else {
                    reinterpret_cast<uint32_t*>(ring_scales)[r] = 0u;
                }
            }
        }
    }
}
