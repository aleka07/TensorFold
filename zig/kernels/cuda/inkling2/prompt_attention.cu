// Inkling 2 global-layer prompt attention: 128 (row, head) pairs share each K/V tile, with the split path's bits.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "common/qmm_frag.cuh"
#include "kv4.cuh"

namespace ink2p {

constexpr int kDim = 128;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kSub = 1024;
constexpr int kWarps = 8;
constexpr int kPairs = kWarps * 16;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = 3;
constexpr int kTile = kKeys * kDim;  // halves in a K or V tile: [key][128], 16-byte pieces swizzled by key
constexpr int kStage = 2 * kTile;    // a stage: its K tile, then its V tile
constexpr float kLog2e = 1.4426950408889634f;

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

__device__ __forceinline__ float fp8f(uint32_t byte) {
    __nv_fp8_e4m3 c;
    c.__x = static_cast<__nv_fp8_storage_t>(byte);
    return static_cast<float>(c);
}

// Eight e4m3 codes times their row's scale, each rounded to bf16 (attention.cu's deq8).
__device__ __forceinline__ uint4 deq8(uint2 c, float sc) {
    uint32_t w[4];
    const uint32_t in[2] = {c.x, c.y};
    for (int i = 0; i < 4; ++i) {
        const uint32_t word = in[i >> 1] >> ((i & 1) * 16);
        w[i] = pack(tobf(fp8f(word & 0xff) * sc), tobf(fp8f((word >> 8) & 0xff) * sc));
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// The half offset of a tile's 16-byte piece `c` (dims 8c..8c+7) of key `key`: pieces XOR-swizzled by key & 7.
__device__ __forceinline__ int piece(int key, int c) { return key * kDim + ((c ^ (key & 7)) << 3); }

// Packed int4 tile (64 keys): 4096 B K codes + 4096 B V codes + 512 B K scales + 512 B V scales = 9216 B.
constexpr int kPack4Codes = kKeys * (kDim / 2);
constexpr int kPack4Scales = kKeys * (kDim / kv4::kGroup) * 2;
constexpr int kPack4Bytes = 2 * kPack4Codes + 2 * kPack4Scales;  // 9216 B, 16-byte aligned

__device__ __forceinline__ void loadPacked4(uint8_t* dst, const uint16_t* __restrict__ kc,
                                            const uint16_t* __restrict__ vc, const __half* __restrict__ ksc4,
                                            const __half* __restrict__ vsc4, size_t head_base, int ring, int kt,
                                            int k_lo, int k_hi, int kv_heads, int kvh, int slot,
                                            const int* __restrict__ pt, int max_pages) {
    const size_t tile_base =
        pt ? (((static_cast<size_t>(pt[slot * max_pages + (kt >> 10)]) * kv_heads + kvh) << 10) + (kt & 1023)) * kDim
           : head_base + static_cast<size_t>(kt % ring) * kDim;
    uint8_t* kc_d = dst;
    uint8_t* vc_d = dst + kPack4Codes;
    uint8_t* ks_d = dst + 2 * kPack4Codes;
    uint8_t* vs_d = ks_d + kPack4Scales;
    const uint8_t* kc_g = reinterpret_cast<const uint8_t*>(kc);
    const uint8_t* vc_g = reinterpret_cast<const uint8_t*>(vc);
    // 256 threads x 16 B = 4096 B (each thread copies 16 B = 32 codes for 1 key, 1 scale group)
    const int key = threadIdx.x >> 2;
    const int grp = threadIdx.x & 3;
    const int kp = kt + key;
    const bool in = kp >= k_lo && kp <= k_hi;
    const size_t base = (tile_base + static_cast<size_t>(key) * kDim) / 2 + grp * 16;
    tf_common::cp16z(kc_d + key * 64 + grp * 16, kc_g + base, in);
    tf_common::cp16z(vc_d + key * 64 + grp * 16, vc_g + base, in);
    // 32 threads x 16 B = 512 B (2 keys x 4 half scales per thread; kt is a multiple of 64 inside page/ring)
    if (threadIdx.x < 32) {
        const int k0 = threadIdx.x * 2;
        const bool in_s = (kt + k0) <= k_hi && (kt + k0 + 1) >= k_lo;
        const size_t sb = (tile_base + static_cast<size_t>(k0) * kDim) / kv4::kGroup;
        tf_common::cp16z(ks_d + threadIdx.x * 16, ksc4 + sb, in_s);
        tf_common::cp16z(vs_d + threadIdx.x * 16, vsc4 + sb, in_s);
    }
    tf_common::cp_commit();
}

__device__ __forceinline__ void expandPacked4(uint16_t* ks, uint16_t* vs, const uint8_t* src, int kt, int k_lo,
                                              int k_hi) {
    const uint8_t* kc_s = src;
    const uint8_t* vc_s = src + kPack4Codes;
    const __half* ks_s = reinterpret_cast<const __half*>(src + 2 * kPack4Codes);
    const __half* vs_s = reinterpret_cast<const __half*>(src + 2 * kPack4Codes + kPack4Scales);
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, c = e & 15;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (in) {
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(kc_s + key * 64 + c * 4);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(vc_s + key * 64 + c * 4);
            const __half ksh = ks_s[key * 4 + (c >> 2)];
            const __half vsh = vs_s[key * 4 + (c >> 2)];
            kv = kv4::deqWord(kw, ksh);
            vv = kv4::deqWord(vw, vsh);
        }
        *reinterpret_cast<uint4*>(ks + piece(key, c)) = kv;
        *reinterpret_cast<uint4*>(vs + piece(key, c)) = vv;
    }
}

// The K/V tile load: keys kt..kt+63 of a key head into the stage's bf16 tiles, zeros outside [k_lo, k_hi] (async;
// KV8: fp8 codes dequantized and stored in place, the group committed empty so the stage count stays the same;
// KV4: int4 codes the same way, still in the rotated basis that prep gave q).
template <bool KV8, bool KV4 = false>
__device__ __forceinline__ void loadTile(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, size_t head_base, int ring, int kt,
                                         int k_lo, int k_hi, const float* __restrict__ ksc,
                                         const float* __restrict__ vsc, const __half* __restrict__ ksc4 = nullptr,
                                         const __half* __restrict__ vsc4 = nullptr) {
    const size_t slot0 = static_cast<size_t>(kt % ring);
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, col = (e & 15) * 8;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        if constexpr (KV4) {
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (in) {
                kv = kv4::deq8(reinterpret_cast<const uint8_t*>(kc), ksc4, at);
                vv = kv4::deq8(reinterpret_cast<const uint8_t*>(vc), vsc4, at);
            }
            *reinterpret_cast<uint4*>(ks + piece(key, e & 15)) = kv;
            *reinterpret_cast<uint4*>(vs + piece(key, e & 15)) = vv;
        } else if constexpr (KV8) {
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (in) {
                kv = deq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kc) + at), ksc[at / kDim]);
                vv = deq8(*reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(vc) + at), vsc[at / kDim]);
            }
            *reinterpret_cast<uint4*>(ks + piece(key, e & 15)) = kv;
            *reinterpret_cast<uint4*>(vs + piece(key, e & 15)) = vv;
        } else {
            tf_common::cp16z(ks + piece(key, e & 15), kc + at, in);
            tf_common::cp16z(vs + piece(key, e & 15), vc + at, in);
        }
    }
    tf_common::cp_commit();
}

// A block's prompt pairs (tile of kPairs pairs, key head, chunk).
template <bool KV8, bool KV4 = false>
__device__ __forceinline__ void promptTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                           const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                           const Seg* __restrict__ segs, float* __restrict__ part_o,
                                           float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                           int chunk, int c0, int chunks, float scale, uint16_t* smem,
                                           const float* __restrict__ ksc, const float* __restrict__ vsc,
                                           const __half* __restrict__ ksc4 = nullptr,
                                           const __half* __restrict__ vsc4 = nullptr,
                                           const int* __restrict__ pt = nullptr, int max_pages = 0) {
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + kPairs - 1, total - 1) / group;
    const int kvh = blockIdx.y;
    const int c = c0 + static_cast<int>(blockIdx.z);
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;
    int pos[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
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
    float O[16][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    // ldmatrix lanes: K rows 8j + (lane & 7), pieces 2k + lane / 8; V rows 16u + lane % 16, pieces n + lane / 16
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const uint16_t* k16 = kc;
    const uint16_t* v16 = vc;
    uint8_t* pack_base = reinterpret_cast<uint8_t*>(smem + kStage);
    if constexpr (KV4) {
        if (n_tiles > 0) loadPacked4(pack_base, k16, v16, ksc4, vsc4, head_base, ring, b_lo, b_lo, k_hi, kv_heads, kvh,
                                     s.pad, pt, max_pages);
    } else {
        for (int st = 0; st < kStages - 1; ++st) {
            if (st < n_tiles) loadTile<KV8, KV4>(smem + st * kStage, smem + st * kStage + kTile, k16, v16, head_base,
                                                 ring, b_lo + st * kKeys, b_lo, k_hi, ksc, vsc, ksc4, vsc4);
            else tf_common::cp_commit();
        }
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        const int s_lo = b_lo + (it / (kSub / kKeys)) * kSub, s_hi = s_lo + kSub - 1;
        if (it % (kSub / kKeys) == 0) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        const uint16_t* ks;
        const uint16_t* vs;
        if constexpr (KV4) {
            tf_common::cp_wait<0>();
            __syncthreads();  // packed tile `it` is in; every warp is past tile it-1 (ks/vs free)
            expandPacked4(smem, smem + kTile, pack_base + (it & 1) * kPack4Bytes, kt, b_lo, k_hi);
            if (it + 1 < n_tiles) {
                loadPacked4(pack_base + ((it + 1) & 1) * kPack4Bytes, k16, v16, ksc4, vsc4, head_base, ring,
                            kt + kKeys, b_lo, k_hi, kv_heads, kvh, s.pad, pt, max_pages);
            }
            __syncthreads();  // expanded BF16 ks/vs ready while packed tile it+1 streams in asynchronously
            ks = smem;
            vs = smem + kTile;
        } else {
            tf_common::cp_wait<kStages - 2>();
            __syncthreads();  // tile `it` is in; every warp is past tile it-1, whose stage the next load takes
            if (it + kStages - 1 < n_tiles) {
                uint16_t* nx = smem + ((it + kStages - 1) % kStages) * kStage;
                loadTile<KV8, KV4>(nx, nx + kTile, k16, v16, head_base, ring, kt + (kStages - 1) * kKeys, b_lo, k_hi, ksc,
                                   vsc, ksc4, vsc4);
            } else {
                tf_common::cp_commit();
            }
            ks = smem + (it % kStages) * kStage;
            vs = ks + kTile;
        }
        if (busy && kt <= w_last) {  // a tile past all of a warp's rows is an exact no-op
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if (full && kt + kKeys - 1 + kExtent <= w_first) {  // every key live, every bias 0
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const float bias = 0.0f;
                        sc[j][e] = (sc[j][e] * scale + bias) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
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
            uint32_t pk[8][2];  // P as the A fragments: pk[j][i] packs keys 8j+2t, +1 of row g + 8i
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (busy && (it % (kSub / kKeys) == kSub / kKeys - 1 || it == n_tiles - 1)) {
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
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
        if (!ok[i] || b_lo > pos[i]) continue;  // the merge reads chunks up to the row's own
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(M[i], L[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2(O[n][2 * i], O[n][2 * i + 1]);
    }
}

}  // namespace ink2p

#define TF_INK2_PROMPT_ARGS                                                                                       \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,             \
        const uint16_t *__restrict__ tab, const ink2p::Seg *__restrict__ segs, float *__restrict__ part_o,      \
        float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale

// One stream's prompt rows on a global layer with bf16 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt(TF_INK2_PROMPT_ARGS) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale,
                             smem, nullptr, nullptr);
}

// tf_ink2_attn_prompt over fp8 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt8(TF_INK2_PROMPT_ARGS, const float* __restrict__ ksc, const float* __restrict__ vsc) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale,
                            smem, ksc, vsc);
}

// tf_ink2_attn_prompt over int4 caches (q and the partials in the rotated basis; tf_ink2_merge4 rotates back).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt4(TF_INK2_PROMPT_ARGS, const __half* __restrict__ ksc, const __half* __restrict__ vsc,
                         const int* __restrict__ pt, int max_pages) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false, true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks,
                                   scale, smem, nullptr, nullptr, ksc, vsc, pt, max_pages);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
namespace ink2p_fp8 {

using namespace ink2p;

__device__ __forceinline__ int piece8(int row, int c16) {
    return row * 128 + ((c16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ int vpiece8(int dim, int c16) {
    return dim * 64 + ((c16 ^ (dim & 3)) << 4);
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack4_e4m3(float f0, float f1, float f2, float f3) {
    uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3));
    uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Convert 8 signed int4 nibbles (stored as 0..15 -> -8..+7) times half scale -> 8 e4m3 bytes (uint2)
// using fp16x2 arithmetic + cvt.rn.satfinite.e4m3x2.f16x2 (2 elements per instruction).
__device__ __forceinline__ uint2 deq8_to_e4m3_h2(uint32_t bits, __half2 sc2) {
    const uint32_t magic = 0x64006400u;
    const __half2 sub8 = __floats2half2_rn(-1032.0f, -1032.0f);
    uint32_t w0, w1;
    {
        uint32_t lo = ((bits & 0x000fu) | ((bits & 0x00f0u) << 12)) | magic;
        uint32_t hi = (((bits >> 8) & 0x000fu) | (((bits >> 8) & 0x00f0u) << 12)) | magic;
        __half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&lo), sub8), sc2);
        __half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&hi), sub8), sc2);
        uint16_t e0 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3));
        uint16_t e1 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3));
        w0 = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    }
    {
        uint32_t b2 = bits >> 16;
        uint32_t lo = ((b2 & 0x000fu) | ((b2 & 0x00f0u) << 12)) | magic;
        uint32_t hi = (((b2 >> 8) & 0x000fu) | (((b2 >> 8) & 0x00f0u) << 12)) | magic;
        __half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&lo), sub8), sc2);
        __half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&hi), sub8), sc2);
        uint16_t e0 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3));
        uint16_t e1 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3));
        w1 = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    }
    return make_uint2(w0, w1);
}

__device__ __forceinline__ void expandPacked4Fast(uint8_t* ks, uint8_t* vs, const uint8_t* src,
                                                  int kt, int k_lo, int k_hi) {
    const uint8_t* kc_s = src;
    const uint8_t* vc_s = src + kPack4Codes;
    const __half* ks_s = reinterpret_cast<const __half*>(src + 2 * kPack4Codes);
    const __half* vs_s = reinterpret_cast<const __half*>(src + 2 * kPack4Codes + kPack4Scales);
    const int tid = threadIdx.x;
    const __half2 h2 = __floats2half2_rn(2.0f, 2.0f);

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int e = tid + iter * kThreads;
        const int key = e >> 3;
        const int c16 = e & 7;
        const int kp = kt + key;
        uint4 out = make_uint4(0, 0, 0, 0);
        if (kp >= k_lo && kp <= k_hi) {
            const uint2 kw2 = *reinterpret_cast<const uint2*>(kc_s + key * 64 + c16 * 8);
            const __half2 sc2 = __hmul2(__half2half2(ks_s[key * 4 + (c16 >> 1)]), h2);
            uint2 r0 = deq8_to_e4m3_h2(kw2.x, sc2);
            uint2 r1 = deq8_to_e4m3_h2(kw2.y, sc2);
            out = make_uint4(r0.x, r0.y, r1.x, r1.y);
        }
        *reinterpret_cast<uint4*>(ks + piece8(key, c16)) = out;
    }

    // V: transposed [128][64] + key-permuted to match P fragment order without warp shuffles
    const int q = tid >> 4;
    const int d_oct = tid & 15;
    const int kbase = (q >> 2) * 16 + (q & 3) * 2;
    const int orig_k[4] = {kbase, kbase + 1, kbase + 8, kbase + 9};
    const int vc16 = q >> 2;
    const int voff = (q & 3) * 4;
    const int d0 = d_oct * 8;
    const int grp = d_oct >> 2;

    uint2 vb[4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int key = orig_k[ki];
        const int kp = kt + key;
        if (kp >= k_lo && kp <= k_hi) {
            const uint32_t bits = *reinterpret_cast<const uint32_t*>(vc_s + key * 64 + d_oct * 4);
            const __half2 sc2 = __hmul2(__half2half2(vs_s[key * 4 + grp]), h2);
            vb[ki] = deq8_to_e4m3_h2(bits, sc2);
        } else {
            vb[ki] = make_uint2(0u, 0u);
        }
    }
    {
        uint32_t r0 = vb[0].x, r1 = vb[1].x, r2 = vb[2].x, r3 = vb[3].x;
        uint32_t t01_lo = __byte_perm(r0, r1, 0x5140);
        uint32_t t23_lo = __byte_perm(r2, r3, 0x5140);
        uint32_t t01_hi = __byte_perm(r0, r1, 0x7362);
        uint32_t t23_hi = __byte_perm(r2, r3, 0x7362);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 0, vc16) + voff) = __byte_perm(t01_lo, t23_lo, 0x5410);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 1, vc16) + voff) = __byte_perm(t01_lo, t23_lo, 0x7632);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 2, vc16) + voff) = __byte_perm(t01_hi, t23_hi, 0x5410);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 3, vc16) + voff) = __byte_perm(t01_hi, t23_hi, 0x7632);
    }
    {
        uint32_t r0 = vb[0].y, r1 = vb[1].y, r2 = vb[2].y, r3 = vb[3].y;
        uint32_t t01_lo = __byte_perm(r0, r1, 0x5140);
        uint32_t t23_lo = __byte_perm(r2, r3, 0x5140);
        uint32_t t01_hi = __byte_perm(r0, r1, 0x7362);
        uint32_t t23_hi = __byte_perm(r2, r3, 0x7362);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 4, vc16) + voff) = __byte_perm(t01_lo, t23_lo, 0x5410);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 5, vc16) + voff) = __byte_perm(t01_lo, t23_lo, 0x7632);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 6, vc16) + voff) = __byte_perm(t01_hi, t23_hi, 0x5410);
        *reinterpret_cast<uint32_t*>(vs + vpiece8(d0 + 7, vc16) + voff) = __byte_perm(t01_hi, t23_hi, 0x7632);
    }
}

}  // namespace ink2p_fp8
#endif

// Blackwell native FP8 E4M3 m16n8k32 global prompt attention over int4 caches (34,816 B smem, 0 spills, ~1.35x-1.45x faster).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt4_fp8(TF_INK2_PROMPT_ARGS, const __half* __restrict__ ksc4, const __half* __restrict__ vsc4,
                             const int* __restrict__ pt, int max_pages) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using namespace ink2p_fp8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* ks = smem_raw;
    uint8_t* vs = smem_raw + 8192;
    uint8_t* pack_base = smem_raw + 16384;

    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + kPairs - 1, total - 1) / group;
    const int kvh = blockIdx.y;
    const int c = c0 + static_cast<int>(blockIdx.z);
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;

    int pos[2];
    bool ok[2];
    size_t prow[2];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }

    float q_scale[2];
    uint32_t qa8[4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float qf[32];
        float qmax = 0.0f;
        if (ok[i]) {
            const uint16_t* qrow = q + prow[i] * kDim;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint2 v0 = *reinterpret_cast<const uint2*>(qrow + 32 * k + 4 * t);
                const uint2 v1 = *reinterpret_cast<const uint2*>(qrow + 32 * k + 16 + 4 * t);
                qf[8 * k + 0] = bf(v0.x & 0xffffu); qf[8 * k + 1] = bf(v0.x >> 16);
                qf[8 * k + 2] = bf(v0.y & 0xffffu); qf[8 * k + 3] = bf(v0.y >> 16);
                qf[8 * k + 4] = bf(v1.x & 0xffffu); qf[8 * k + 5] = bf(v1.x >> 16);
                qf[8 * k + 6] = bf(v1.y & 0xffffu); qf[8 * k + 7] = bf(v1.y >> 16);
            }
            #pragma unroll
            for (int j = 0; j < 32; ++j) qmax = fmaxf(qmax, fabsf(qf[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) qf[j] = 0.0f;
        }
        qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 1));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 2));
        const float inv = (qmax > 0.0f) ? (448.0f / qmax) : 1.0f;
        q_scale[i] = (qmax > 0.0f) ? (qmax / 448.0f) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qa8[k][i]     = pack4_e4m3(qf[8*k+0]*inv, qf[8*k+1]*inv, qf[8*k+2]*inv, qf[8*k+3]*inv);
            qa8[k][i + 2] = pack4_e4m3(qf[8*k+4]*inv, qf[8*k+5]*inv, qf[8*k+6]*inv, qf[8*k+7]*inv);
        }
    }

    const float k_sc0 = scale * q_scale[0] * (1.0f / 2.0f);
    const float k_sc1 = scale * q_scale[1] * (1.0f / 2.0f);
    const float k_sc0_l2 = k_sc0 * kLog2e;
    const float k_sc1_l2 = k_sc1 * kLog2e;

    float acc[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int sub = lane >> 3;
    const int k_row = (sub >> 1) * 8 + (lane & 7);
    const int k_c16 = sub & 1;

    if (n_tiles > 0) loadPacked4(pack_base, kc, vc, ksc4, vsc4, head_base, ring, b_lo, b_lo, k_hi, kv_heads, kvh,
                                 s.pad, pt, max_pages);

    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        tf_common::cp_wait<0>();
        __syncthreads();
        expandPacked4Fast(ks, vs, pack_base + (it & 1) * kPack4Bytes, kt, b_lo, k_hi);
        if (it + 1 < n_tiles) {
            loadPacked4(pack_base + ((it + 1) & 1) * kPack4Bytes, kc, vc, ksc4, vsc4, head_base, ring,
                        kt + kKeys, b_lo, k_hi, kv_heads, kvh, s.pad, pt, max_pages);
        }
        __syncthreads();

        if (busy && kt <= w_last) {
            float sc[8][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[2 * j][0] = sc[2 * j][1] = sc[2 * j][2] = sc[2 * j][3] = 0.0f;
                sc[2 * j + 1][0] = sc[2 * j + 1][1] = sc[2 * j + 1][2] = sc[2 * j + 1][3] = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece8(16 * j + k_row, 2 * k + k_c16)));
                    mma_e4m3(sc[2 * j],     qa8[k][0], qa8[k][1], qa8[k][2], qa8[k][3], b[0], b[1]);
                    mma_e4m3(sc[2 * j + 1], qa8[k][0], qa8[k][1], qa8[k][2], qa8[k][3], b[2], b[3]);
                }
            }

            float mx[2] = {-INFINITY, -INFINITY};
            if (full && kt + kKeys - 1 + kExtent <= w_first) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sc[j][0] *= k_sc0_l2; mx[0] = fmaxf(mx[0], sc[j][0]);
                    sc[j][1] *= k_sc0_l2; mx[0] = fmaxf(mx[0], sc[j][1]);
                    sc[j][2] *= k_sc1_l2; mx[1] = fmaxf(mx[1], sc[j][2]);
                    sc[j][3] *= k_sc1_l2; mx[1] = fmaxf(mx[1], sc[j][3]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp <= pos[i] && kp >= b_lo && kp <= b_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                        const float ks_i = (i == 0) ? k_sc0 : k_sc1;
                        sc[j][e] = live ? (sc[j][e] * ks_i + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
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

            uint32_t pk8[2][4];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                float p00 = exp2f(sc[4*u+0][0] - mu[0]), p01 = exp2f(sc[4*u+0][1] - mu[0]);
                float p10 = exp2f(sc[4*u+1][0] - mu[0]), p11 = exp2f(sc[4*u+1][1] - mu[0]);
                float p20 = exp2f(sc[4*u+2][0] - mu[0]), p21 = exp2f(sc[4*u+2][1] - mu[0]);
                float p30 = exp2f(sc[4*u+3][0] - mu[0]), p31 = exp2f(sc[4*u+3][1] - mu[0]);
                l[0] += (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
                pk8[u][0] = pack4_e4m3(p00 * 256.0f, p01 * 256.0f, p10 * 256.0f, p11 * 256.0f);
                pk8[u][2] = pack4_e4m3(p20 * 256.0f, p21 * 256.0f, p30 * 256.0f, p31 * 256.0f);

                float q00 = exp2f(sc[4*u+0][2] - mu[1]), q01 = exp2f(sc[4*u+0][3] - mu[1]);
                float q10 = exp2f(sc[4*u+1][2] - mu[1]), q11 = exp2f(sc[4*u+1][3] - mu[1]);
                float q20 = exp2f(sc[4*u+2][2] - mu[1]), q21 = exp2f(sc[4*u+2][3] - mu[1]);
                float q30 = exp2f(sc[4*u+3][2] - mu[1]), q31 = exp2f(sc[4*u+3][3] - mu[1]);
                l[1] += (q00 + q01) + (q10 + q11) + (q20 + q21) + (q30 + q31);
                pk8[u][1] = pack4_e4m3(q00 * 256.0f, q01 * 256.0f, q10 * 256.0f, q11 * 256.0f);
                pk8[u][3] = pack4_e4m3(q20 * 256.0f, q21 * 256.0f, q30 * 256.0f, q31 * 256.0f);
            }

            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0]; acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1]; acc[n][3] *= alpha[1];
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(vs + vpiece8(8 * n + k_row, 2 * u + k_c16)));
                    mma_e4m3(acc[n],     pk8[u][0], pk8[u][1], pk8[u][2], pk8[u][3], b[0], b[1]);
                    mma_e4m3(acc[n + 1], pk8[u][0], pk8[u][1], pk8[u][2], pk8[u][3], b[2], b[3]);
                }
            }
        }
    }
    const float v_sc_final = 1.0f / (2.0f * 256.0f);
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (!ok[i] || b_lo > pos[i]) continue;
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(acc[n][2 * i] * v_sc_final, acc[n][2 * i + 1] * v_sc_final);
    }
#else
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false, true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks,
                                   scale, smem, nullptr, nullptr, ksc4, vsc4, pt, max_pages);
#endif
}

// TF_INKLING2_PROMPT4_PREEXP (Wave 5 P1): expand one 16K int4 KV chunk once per layer into a 16 MiB
// swizzled E4M3 K + transposed V slab (borrowed from idle expert scratch), eliminating 96x-192x redundant
// expandPacked4Fast conversions across query CTAs (bit-exact vs tf_ink2_attn_prompt4_fp8, 1.60x-1.69x faster).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 2)
    tf_ink2_expand_kv4_fp8(const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                           const __half* __restrict__ ksc4, const __half* __restrict__ vsc4,
                           const ink2p::Seg* __restrict__ segs, const int* __restrict__ pt, int max_pages,
                           int kv_heads, int ring, int chunk, int chunk_idx, uint8_t* __restrict__ out_slab) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using namespace ink2p;
    using namespace ink2p_fp8;
    const Seg s = segs[0];
    const int tile_hi = s.p0 + s.n - 1;
    const int b_lo = chunk_idx * chunk;
    const int b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int it = static_cast<int>(blockIdx.x);
    if (it >= n_tiles) return;
    const int kvh = static_cast<int>(blockIdx.y);
    const int full_tiles = chunk / kKeys;
    const int kt = b_lo + it * kKeys;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;

    __shared__ __align__(16) uint8_t pack[kPack4Bytes];
    loadPacked4(pack, kc, vc, ksc4, vsc4, head_base, ring, kt, b_lo, k_hi, kv_heads, kvh, s.pad, pt, max_pages);
    tf_common::cp_wait<0>();
    __syncthreads();

    uint8_t* tile_dst = out_slab + (static_cast<size_t>(kvh) * full_tiles + it) * 16384;
    expandPacked4Fast(tile_dst, tile_dst + 8192, pack, kt, b_lo, k_hi);
#endif
}

// Consumer for tf_ink2_expand_kv4_fp8: reads pre-expanded 16 KiB (ks, vs) tiles via 2-stage cp.async
// double buffering (32,768 B smem, 202 regs, 0 spills, bit-exact vs tf_ink2_attn_prompt4_fp8).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1)
    tf_ink2_attn_prompt4_fp8_preexp(TF_INK2_PROMPT_ARGS, const uint8_t* __restrict__ slab, int chunk_idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using namespace ink2p;
    using namespace ink2p_fp8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + kPairs - 1, total - 1) / group;
    const int kvh = blockIdx.y;
    const int c = chunk_idx;
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int full_tiles = chunk / kKeys;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;

    int pos[2];
    bool ok[2];
    size_t prow[2];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }

    float q_scale[2];
    uint32_t qa8[4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float qf[32];
        float qmax = 0.0f;
        if (ok[i]) {
            const uint16_t* qrow = q + prow[i] * kDim;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint2 v0 = *reinterpret_cast<const uint2*>(qrow + 32 * k + 4 * t);
                const uint2 v1 = *reinterpret_cast<const uint2*>(qrow + 32 * k + 16 + 4 * t);
                qf[8 * k + 0] = bf(v0.x & 0xffffu); qf[8 * k + 1] = bf(v0.x >> 16);
                qf[8 * k + 2] = bf(v0.y & 0xffffu); qf[8 * k + 3] = bf(v0.y >> 16);
                qf[8 * k + 4] = bf(v1.x & 0xffffu); qf[8 * k + 5] = bf(v1.x >> 16);
                qf[8 * k + 6] = bf(v1.y & 0xffffu); qf[8 * k + 7] = bf(v1.y >> 16);
            }
            #pragma unroll
            for (int j = 0; j < 32; ++j) qmax = fmaxf(qmax, fabsf(qf[j]));
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) qf[j] = 0.0f;
        }
        qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 1));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 2));
        const float inv = (qmax > 0.0f) ? (448.0f / qmax) : 1.0f;
        q_scale[i] = (qmax > 0.0f) ? (qmax / 448.0f) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qa8[k][i]     = pack4_e4m3(qf[8*k+0]*inv, qf[8*k+1]*inv, qf[8*k+2]*inv, qf[8*k+3]*inv);
            qa8[k][i + 2] = pack4_e4m3(qf[8*k+4]*inv, qf[8*k+5]*inv, qf[8*k+6]*inv, qf[8*k+7]*inv);
        }
    }

    const float k_sc0 = scale * q_scale[0] * (1.0f / 2.0f);
    const float k_sc1 = scale * q_scale[1] * (1.0f / 2.0f);
    const float k_sc0_l2 = k_sc0 * kLog2e;
    const float k_sc1_l2 = k_sc1 * kLog2e;

    float acc[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const int sub = lane >> 3;
    const int k_row = (sub >> 1) * 8 + (lane & 7);
    const int k_c16 = sub & 1;

    const uint8_t* head_slab = slab + static_cast<size_t>(kvh) * full_tiles * 16384;
    const int tid = threadIdx.x;
    auto issue_tile = [&](int it, uint8_t* dst) {
        const uint8_t* src = head_slab + static_cast<size_t>(it) * 16384;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int off16 = (p * kThreads + tid) * 16;
            tf_common::cp16(dst + off16, src + off16);
        }
        tf_common::cp_commit();
    };

    if (n_tiles > 0) issue_tile(0, smem_raw);

    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        if (it + 1 < n_tiles) {
            issue_tile(it + 1, smem_raw + ((it + 1) & 1) * 16384);
            tf_common::cp_wait<1>();
        } else {
            tf_common::cp_wait<0>();
        }
        __syncthreads();

        const uint8_t* ks = smem_raw + (it & 1) * 16384;
        const uint8_t* vs = ks + 8192;

        if (busy && kt <= w_last) {
            float sc[8][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[2 * j][0] = sc[2 * j][1] = sc[2 * j][2] = sc[2 * j][3] = 0.0f;
                sc[2 * j + 1][0] = sc[2 * j + 1][1] = sc[2 * j + 1][2] = sc[2 * j + 1][3] = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece8(16 * j + k_row, 2 * k + k_c16)));
                    mma_e4m3(sc[2 * j],     qa8[k][0], qa8[k][1], qa8[k][2], qa8[k][3], b[0], b[1]);
                    mma_e4m3(sc[2 * j + 1], qa8[k][0], qa8[k][1], qa8[k][2], qa8[k][3], b[2], b[3]);
                }
            }

            float mx[2] = {-INFINITY, -INFINITY};
            if (full && kt + kKeys - 1 + kExtent <= w_first) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sc[j][0] *= k_sc0_l2; mx[0] = fmaxf(mx[0], sc[j][0]);
                    sc[j][1] *= k_sc0_l2; mx[0] = fmaxf(mx[0], sc[j][1]);
                    sc[j][2] *= k_sc1_l2; mx[1] = fmaxf(mx[1], sc[j][2]);
                    sc[j][3] *= k_sc1_l2; mx[1] = fmaxf(mx[1], sc[j][3]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp <= pos[i] && kp >= b_lo && kp <= b_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                        const float ks_i = (i == 0) ? k_sc0 : k_sc1;
                        sc[j][e] = live ? (sc[j][e] * ks_i + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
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

            uint32_t pk8[2][4];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                float p00 = exp2f(sc[4*u+0][0] - mu[0]), p01 = exp2f(sc[4*u+0][1] - mu[0]);
                float p10 = exp2f(sc[4*u+1][0] - mu[0]), p11 = exp2f(sc[4*u+1][1] - mu[0]);
                float p20 = exp2f(sc[4*u+2][0] - mu[0]), p21 = exp2f(sc[4*u+2][1] - mu[0]);
                float p30 = exp2f(sc[4*u+3][0] - mu[0]), p31 = exp2f(sc[4*u+3][1] - mu[0]);
                l[0] += (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
                pk8[u][0] = pack4_e4m3(p00 * 256.0f, p01 * 256.0f, p10 * 256.0f, p11 * 256.0f);
                pk8[u][2] = pack4_e4m3(p20 * 256.0f, p21 * 256.0f, p30 * 256.0f, p31 * 256.0f);

                float q00 = exp2f(sc[4*u+0][2] - mu[1]), q01 = exp2f(sc[4*u+0][3] - mu[1]);
                float q10 = exp2f(sc[4*u+1][2] - mu[1]), q11 = exp2f(sc[4*u+1][3] - mu[1]);
                float q20 = exp2f(sc[4*u+2][2] - mu[1]), q21 = exp2f(sc[4*u+2][3] - mu[1]);
                float q30 = exp2f(sc[4*u+3][2] - mu[1]), q31 = exp2f(sc[4*u+3][3] - mu[1]);
                l[1] += (q00 + q01) + (q10 + q11) + (q20 + q21) + (q30 + q31);
                pk8[u][1] = pack4_e4m3(q00 * 256.0f, q01 * 256.0f, q10 * 256.0f, q11 * 256.0f);
                pk8[u][3] = pack4_e4m3(q20 * 256.0f, q21 * 256.0f, q30 * 256.0f, q31 * 256.0f);
            }

            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0]; acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1]; acc[n][3] *= alpha[1];
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(vs + vpiece8(8 * n + k_row, 2 * u + k_c16)));
                    mma_e4m3(acc[n],     pk8[u][0], pk8[u][1], pk8[u][2], pk8[u][3], b[0], b[1]);
                    mma_e4m3(acc[n + 1], pk8[u][0], pk8[u][1], pk8[u][2], pk8[u][3], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    const float v_sc_final = 1.0f / (2.0f * 256.0f);
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (!ok[i] || b_lo > pos[i]) continue;
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(acc[n][2 * i] * v_sc_final, acc[n][2 * i + 1] * v_sc_final);
    }
#endif
}
