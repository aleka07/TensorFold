// GLM dense linears, ours: one tensor-core kernel for any row count, 64-groups then K slices in order; row-stable bits.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "glm_pdl.cuh"
#include "w4a8_normalize.h"

namespace {

using namespace qmm_frag;

// 16 codes from a packed chunk (ops.cu's layout), stored + 2^(BITS-1)
template <int BITS>
__device__ __forceinline__ void codes16(const uint32_t* __restrict__ p, int (&q)[16]) {
    if constexpr (BITS == 4) {
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int)((p[i / 8] >> (4 * (i % 8))) & 15u) - 8;
    } else if constexpr (BITS == 8) {
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int)((p[i / 4] >> (8 * (i % 4))) & 255u) - 128;
    } else {
#pragma unroll
        for (int i = 0; i < 15; ++i) q[i] = (int)((p[i / 5] >> (6 * (i % 5))) & 63u) - 32;
        q[15] = (int)((p[0] >> 30) | ((p[1] >> 30) << 2) | ((p[2] >> 30) << 4)) - 32;
    }
}

template <int BITS>
__device__ __forceinline__ void pack16(const int (&q)[16], uint32_t* __restrict__ out) {
    constexpr int half = 1 << (BITS - 1);
    uint32_t w[BITS / 2];
#pragma unroll
    for (int i = 0; i < BITS / 2; ++i) w[i] = 0u;
    if constexpr (BITS == 4) {
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i / 8] |= (uint32_t)(q[i] + half) << (4 * (i % 8));
    } else if constexpr (BITS == 8) {
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i / 4] |= (uint32_t)(q[i] + half) << (8 * (i % 4));
    } else {
#pragma unroll
        for (int i = 0; i < 15; ++i) w[i / 5] |= (uint32_t)(q[i] + half) << (6 * (i % 5));
        const uint32_t last = (uint32_t)(q[15] + half);
#pragma unroll
        for (int j = 0; j < 3; ++j) w[j] |= ((last >> (2 * j)) & 3u) << 30;
    }
#pragma unroll
    for (int i = 0; i < BITS / 2; ++i) out[i] = w[i];
}

// input of value v (0..15) of lane ``lane``'s chunk within its group of 64
__device__ __forceinline__ int frag_k(int lane, int v) {
    const int t = lane & 3, kt = v >> 2, j = v & 3;
    return kt * 16 + 2 * t + (j & 1) + (j >> 1) * 8;
}

// the B-fragment bf16 pairs of a chunk: pairs 2 kt and 2 kt + 1 are step kt's b0 and b1
template <int BITS>
__device__ __forceinline__ void bpairs(const uint32_t* __restrict__ p, uint32_t (&b)[8]) {
    if constexpr (BITS == 16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = p[i];
    } else {
        int q[16];
        codes16<BITS>(p, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat162 h = __floats2bfloat162_rn((float)q[2 * i], (float)q[2 * i + 1]);   // exact integers
            b[i] = *reinterpret_cast<const uint32_t*>(&h);
        }
    }
}

template <int BITS, int BM, int WM, int STAGES>
struct Tile {
    static constexpr int WN = 4, BN = 64, NT = 2, MT = BM / WM / 16, THREADS = WM * WN * 32;
    static constexpr int WPC = BITS / 2;
    static constexpr int ROW = 128, CHUNKS = 8;               // a row's 64 inputs: 128 bytes, 8 chunks of 16
    static constexpr int X = BM * ROW;
    static constexpr int W = 8 * 32 * WPC * 4;                // 8 column tiles' chunks
    static constexpr int S = 8 * 8 * 2;                       // their scales (fp16)
    static constexpr int STAGE = X + W + S;
    static constexpr int SMEM = STAGES * STAGE;
};

// ROWS_FIRST: row blocks fastest, so the blocks reading one weight tile run together and share it in L2 (prompts).
// SWIZZLE: 2D tile-grouped CTA swizzle (group=8) over (row_blocks, cols) per K slice for packed prompt dispatches.
template <int BITS, int BM, int WM, int STAGES, bool ROWS_FIRST = false, bool SWIZZLE = false>
__device__ __forceinline__ void mm_kernel(const __nv_bfloat16* __restrict__ x, long long ldx,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK) {
    using T = Tile<BITS, BM, WM, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / T::WN, wn = warp % T::WN;
    const int KG = K >> 6, per = KG / SK, N8 = N >> 3;
    int m0, n0;
    if constexpr (SWIZZLE) {
        const int2 tile = tile_of((int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x, M, N, BM, T::BN, 8);
        m0 = tile.x;
        n0 = tile.y;
    } else {
        n0 = (ROWS_FIRST ? blockIdx.y : blockIdx.x) * T::BN;
        m0 = (ROWS_FIRST ? blockIdx.x : blockIdx.y) * BM;
    }
    const int slice = blockIdx.z, g0 = slice * per;
    const int t0 = n0 >> 3;                                   // the block's first column tile
    auto stage = [&](int st) { return buf + st * T::STAGE; };
    auto loadX = [&](int st, int g) {
        unsigned char* p = stage(st);
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, x + (long long)row * ldx + g * 64 + ch * 8, m0 + r < M);
        }
    };
    auto loadW = [&](int st, int g) {
        unsigned char* pw = stage(st) + T::X;
        constexpr int PER_TILE = 32 * T::WPC * 4 / 16;        // 16-byte pieces of one column tile's chunks
        for (int c = tid; c < 8 * PER_TILE; c += T::THREADS) {
            const int tt = c / PER_TILE, off = c % PER_TILE;
            if (t0 + tt >= N8) continue;
            const long long src = ((long long)(t0 + tt) * KG + g) * 32 * T::WPC * 4 + off * 16;
            cp16(pw + c * 16, reinterpret_cast<const unsigned char*>(w) + src);
        }
        if constexpr (BITS != 16) {
            unsigned char* ps = pw + T::W;
            for (int tt = tid; tt < 8; tt += T::THREADS) {
                if (t0 + tt >= N8) continue;
                cp16(ps + tt * 16, s + ((long long)(t0 + tt) * KG + g) * 8);
            }
        }
    };
    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    // dependent launch: first stages' weights stream in early; inputs and outputs only after griddepcontrol.wait
    grid_launch();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < per) loadW(st, g0 + st);
    grid_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < per) loadX(st, g0 + st);
        commit();
    }
    for (int it = 0; it < per; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) {
            loadX(next % STAGES, g0 + next);
            loadW(next % STAGES, g0 + next);
        }
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
        const __half* ps = reinterpret_cast<const __half*>(p + T::X + T::W);
        uint32_t b[T::NT][8];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) bpairs<BITS>(pw + ((wn * T::NT + j) * 32 + lane) * T::WPC, b[j]);
        float d[T::MT][T::NT][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    if (kt == 0) mma0(d[i][j], a[i], b[j][0], b[j][1]);
                    else mma(d[i][j], a[i], b[j][2 * kt], b[j][2 * kt + 1]);
                }
        }
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            float s0 = 1.0f, s1 = 1.0f;
            if constexpr (BITS != 16) {
                const __half2 h = *reinterpret_cast<const __half2*>(ps + (wn * T::NT + j) * 8 + (lane & 3) * 2);
                s0 = __low2float(h);
                s1 = __high2float(h);
            }
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
        }
    }
    wait<0>();
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + (wn * T::NT + j) * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (SK > 1) {
                    float* dst = part + ((long long)slice * M + row) * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else if (f32) {
                    float* dst = reinterpret_cast<float*>(out) + (long long)row * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (long long)row * N + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
}

}  // namespace

// The K slices' partials added in slice order, then rounded once.
extern "C" __global__ void glm_mm_reduce(const float* __restrict__ part, void* __restrict__ out, long long total, int SK, int f32) {
    glm_pdl::enter();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int sl = 1; sl < SK; ++sl) acc = acc + part[sl * total + i];
    if (f32) reinterpret_cast<float*>(out)[i] = acc;
    else reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
}

// one instance a (bits, row bucket): (16, 1 warp row), (32, 1), (64, 2), (128, 2); three stages
#define GLM_MM_ALL(B)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128) glm_mm##B##_16(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 16, 1, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }     \
    extern "C" __global__ void __launch_bounds__(128) glm_mm##B##_32(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 32, 1, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }     \
    extern "C" __global__ void __launch_bounds__(256) glm_mm##B##_64(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 64, 2, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }     \
    extern "C" __global__ void __launch_bounds__(256) glm_mm##B##_128(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 128, 2, 3, false, (B != 16)>(x, ldx, w, s, out, part, f32, M, N, K, SK); }
// prompts: 128-row blocks, row blocks fastest (one slice: a prompt's rows fill the GPU)
extern "C" __global__ void __launch_bounds__(256) glm_mm16_rows(const __nv_bfloat16* __restrict__ x, long long ldx,
    const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
    int f32, int M, int N, int K, int SK) { mm_kernel<16, 128, 2, 3, true>(x, ldx, w, s, out, part, f32, M, N, K, SK); }
GLM_MM_ALL(4)
GLM_MM_ALL(6)
GLM_MM_ALL(8)
GLM_MM_ALL(16)

// -- tiling at load: ops.cu's packed rows and fp16 scales [N][K / 64] -> the tiled chunks and scales ---------------
template <int BITS>
__device__ __forceinline__ void tile_packed(const uint32_t* __restrict__ src, const __half* __restrict__ ss,
                                            uint32_t* __restrict__ dst, __half* __restrict__ ds, int N, int K) {
    constexpr int WPC = BITS / 2;
    const int KG = K >> 6, N8 = N >> 3;
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // a destination chunk: (tile, group, lane)
    if (c >= (long long)N8 * KG * 32) return;
    const int lane = (int)(c & 31);
    const long long tg = c >> 5;
    const int g = (int)(tg % KG), tt = (int)(tg / KG);
    const int n = tt * 8 + (lane >> 2);
    const uint32_t* row = src + (long long)n * (K >> 4) * WPC;
    int q[16];
#pragma unroll
    for (int v = 0; v < 16; ++v) {
        const int k = g * 64 + frag_k(lane, v);
        int sq[16];
        codes16<BITS>(row + (long long)(k >> 4) * WPC, sq);
        q[v] = sq[k & 15];
    }
    pack16<BITS>(q, dst + c * WPC);
    if (lane < 8) ds[(tg * 8) + lane] = ss[(long long)(tt * 8 + lane) * KG + g];
}

extern "C" __global__ void glm_mm_tile4(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<4>(src, ss, dst, ds, N, K);
}
extern "C" __global__ void glm_mm_tile6(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<6>(src, ss, dst, ds, N, K);
}
extern "C" __global__ void glm_mm_tile8(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<8>(src, ss, dst, ds, N, K);
}

// bf16 rows [N][K] -> the tiled chunks (16 bf16 a chunk, in pair order)
extern "C" __global__ void glm_mm_tile16(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N, int K) {
    glm_pdl::enter_weights();
    const int KG = K >> 6, N8 = N >> 3;
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (long long)N8 * KG * 32) return;
    const int lane = (int)(c & 31);
    const long long tg = c >> 5;
    const int g = (int)(tg % KG), tt = (int)(tg / KG);
    const int n = tt * 8 + (lane >> 2);
#pragma unroll
    for (int v = 0; v < 16; ++v) dst[c * 16 + v] = src[(long long)n * K + g * 64 + frag_k(lane, v)];
}

// -- L7a: W8A8 INT8-IMMA prompt GEMM reading stock glm_mm_tile8 weights (^ 0x80808080u) ----------------------------
namespace glm_mm8i {

using namespace qmm_frag;

// Within each 32-input step, IMMA slot s holds input slot_input(s), matching glm_mm_tile8's frag_k(lane, v).
__host__ __device__ __forceinline__ int slot_input(int s) {
    const int q = (s & 15) >> 2, i = s & 3;
    return (s & 16) + 2 * q + (i & 1) + 8 * (i >> 1);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void quant_rows_body(const __nv_bfloat16* x, long long ldx,
                                                int8_t* xq, float* xa, long long xa_stride,
                                                int M, int K, unsigned* exceptional) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (g * 64 >= K) return;

    const __nv_bfloat16* src = x + (long long)row * ldx + g * 64;
    const int s0 = (2 * lane) & 31;
    const int step = lane >> 4;
    const float v0 = __bfloat162float(src[step * 32 + slot_input(s0)]);
    const float v1 = __bfloat162float(src[step * 32 + slot_input(s0 + 1)]);

    if (__any_sync(0xffffffffu, !isfinite(v0) || !isfinite(v1))) {
        if (lane == 0) {
            atomicOr(exceptional, 1u);
            xa[(long long)g * xa_stride + row] = 0.0f;
        }
        reinterpret_cast<uint16_t*>(xq + (long long)row * K + g * 64)[lane] = 0u;
        return;
    }

    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

    const float a = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 1.0f;
    if (__any_sync(0xffffffffu, !isfinite(a))) {
        if (lane == 0) {
            atomicOr(exceptional, 1u);
            xa[(long long)g * xa_stride + row] = 0.0f;
        }
        reinterpret_cast<uint16_t*>(xq + (long long)row * K + g * 64)[lane] = 0u;
        return;
    }

    const int q0 = __float2int_rn(tf_w4a8_normalized(v0, amax, inv));
    const int q1 = __float2int_rn(tf_w4a8_normalized(v1, amax, inv));
    const uint16_t packed = (uint16_t)((q0 & 0xFF) | ((q1 & 0xFF) << 8));
    reinterpret_cast<uint16_t*>(xq + (long long)row * K + g * 64)[lane] = packed;
    if (lane == 0) xa[(long long)g * xa_stride + row] = a;
}

template <int BM, int BN, int WM, int WN, int STAGES>
struct Tile8i {
    static constexpr int GS = 64;
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int TILES_N = BN / 8;
    static constexpr int X = BM * GS;
    static constexpr int XA = BM * 4;
    static constexpr int W = TILES_N * 32 * 4 * 4;
    static constexpr int S = TILES_N * 8 * 2;
    static constexpr int STAGE = X + XA + W + S;
    static constexpr int SMEM = STAGES * STAGE;
};

// Preserves glm_pdl_scan weight-first prologue: grid_launch(); loadW(...); grid_wait(); loadX(...); for (int it ...)
// No const __restrict__ on xq, xa, out (PDL activation buffers).
template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void mm_kernel(const int8_t* xq, const float* xa, long long xa_stride,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* out,
        int f32, int M, int N, int K, int group) {
    using T = Tile8i<BM, BN, WM, WN, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K >> 6, N8 = N >> 3;
    const int2 at = tile_of(blockIdx.x, M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y;
    const int t0 = n0 >> 3;

    auto stage = [&](int st) { return buf + st * T::STAGE; };

    auto loadW = [&](int st, int g) {
        unsigned char* pw = stage(st) + T::X + T::XA;
        constexpr int PER_TILE = 32;
        for (int c = tid; c < T::TILES_N * PER_TILE; c += T::THREADS) {
            const int tt = c / PER_TILE, off = c % PER_TILE;
            if (t0 + tt >= N8) continue;
            const long long src = ((long long)(t0 + tt) * KG + g) * 512 + off * 16;
            cp16(pw + c * 16, reinterpret_cast<const unsigned char*>(w) + src);
        }
        unsigned char* ps = pw + T::W;
        for (int tt = tid; tt < T::TILES_N; tt += T::THREADS) {
            if (t0 + tt >= N8) continue;
            cp16(ps + tt * 16, s + ((long long)(t0 + tt) * KG + g) * 8);
        }
    };

    auto loadX = [&](int st, int g) {
        unsigned char* p = stage(st);
        for (int c = tid; c < BM * 4; c += T::THREADS) {
            const int r = c >> 2, ch = c & 3;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * 64 + swz<4>(r, ch) * 16, xq + (long long)row * K + g * 64 + ch * 16, m0 + r < M);
        }
        float* pfa = reinterpret_cast<float*>(p + T::X);
        for (int c = tid; c < BM / 4; c += T::THREADS) {
            const int r = c * 4;
            if (m0 + r + 3 < M) {
                cp16(pfa + r, xa + (long long)g * xa_stride + m0 + r);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const bool ok = (m0 + r + e) < M;
                    if (ok) cp4(pfa + r + e, xa + (long long)g * xa_stride + m0 + r + e);
                    else pfa[r + e] = 0.0f;
                }
            }
        }
    };

    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    grid_launch();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < KG) loadW(st, st);
    grid_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < KG) loadX(st, st);
        commit();
    }

    for (int it = 0; it < KG; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) {
            loadX(next % STAGES, next);
            loadW(next % STAGES, next);
        }
        commit();

        const unsigned char* p = stage(it % STAGES);
        const float* pfa = reinterpret_cast<const float*>(p + T::X);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X + T::XA);
        const __half* ps = reinterpret_cast<const __half*>(p + T::X + T::XA + T::W);

#pragma unroll
        for (int i = 0; i < T::MT; ++i) {
            const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            uint32_t a0[4], a1[4];
            ldmatrix4(a0, p + r * 64 + swz<4>(r, (lane >> 4)) * 16);
            ldmatrix4(a1, p + r * 64 + swz<4>(r, 2 + (lane >> 4)) * 16);
            const int r0 = wm * (BM / WM) + i * 16 + (lane >> 2);
            const float ra0 = pfa[r0];
            const float ra1 = pfa[r0 + 8];
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const uint32_t* tp = pw + ((wn * T::NT + j) * 32 + lane) * 4;
                int iacc[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };
                mma_s8(iacc, a0, tp[0] ^ 0x80808080u, tp[1] ^ 0x80808080u);
                mma_s8(iacc, a1, tp[2] ^ 0x80808080u, tp[3] ^ 0x80808080u);
                const __half2 h = *reinterpret_cast<const __half2*>(ps + (wn * T::NT + j) * 8 + (lane & 3) * 2);
                const float s0 = __low2float(h);
                const float s1 = __high2float(h);
                acc[i][j][0] = __fmaf_rn((__int_as_float(iacc[0]) - 12582912.0f) * s0, ra0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn((__int_as_float(iacc[1]) - 12582912.0f) * s1, ra0, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn((__int_as_float(iacc[2]) - 12582912.0f) * s0, ra1, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn((__int_as_float(iacc[3]) - 12582912.0f) * s1, ra1, acc[i][j][3]);
            }
        }
    }
    wait<0>();

#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + (wn * T::NT + j) * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (f32) {
                    float* dst = reinterpret_cast<float*>(out) + (long long)row * N + col;
                    dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + (long long)row * N + col;
                    if (col + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else dst[0] = __float2bfloat16_rn(v0);
                }
            }
        }
}

}  // namespace glm_mm8i

using glm_mm8i::mm_kernel;

extern "C" __global__ void __launch_bounds__(128) glm_quant_rows_i8(
        const __nv_bfloat16* x, long long ldx, int8_t* xq, float* xa, long long xa_stride,
        int M, int K, unsigned* exceptional) {
    glm_pdl::enter();
    glm_mm8i::quant_rows_body(x, ldx, xq, xa, xa_stride, M, K, exceptional);
}

extern "C" __global__ void __launch_bounds__(256, 2) glm_mm8i_128(
        const int8_t* xq, const float* xa, long long xa_stride,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* out,
        int f32, int M, int N, int K, int group) {
    mm_kernel<128, 64, 2, 4, 3>(xq, xa, xa_stride, w, s, out, f32, M, N, K, group);
}
