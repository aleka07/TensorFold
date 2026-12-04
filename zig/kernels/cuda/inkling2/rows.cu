// Inkling 2's prompt-row kernels: the router's row dots in tiles (tf_ink2_rowdot's bits), the dense GEMM's epilogue.
#include <cstdint>
#include <cuda_bf16.h>

#include "exl3_candidate.cuh"

namespace ink2r {

constexpr int kRows = 32, kOuts = 16, kCols = 128;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }


// tf_ink2_rowdot_tiles2's tiles: bf16 in shared memory, filled by cp.async in two stages; a thread holds R rows x J
// outputs of one lane's column sums (columns lane, lane + 32, ..., each fmul then fadd as --fmad=false compiles
// tf_ink2_rowdot_tiles), then the same xor tree, so every output has tf_ink2_rowdot_tiles's bits.
constexpr int kCols2 = 128;
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

template <int R, int J, int WR>
__device__ __forceinline__ void rowdot2(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, float* __restrict__ out,
                                       int rows, int nJ, int C, int act, int out_bf16) {
    constexpr int WJ = 8 / WR, BR = WR * R, BJ = WJ * J, T = BR + BJ;
    __shared__ __align__(16) uint16_t sm[2][T][kCols2];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rg = warp % WR, og = warp / WR;
    const int j0 = blockIdx.x * BJ, r0 = blockIdx.y * BR;
    constexpr int L = (T * (kCols2 / 8) + 255) / 256;  // 16-byte copies a thread a stage
    const uint16_t* gp[L];
    unsigned sp[L];
    bool gok[L];
#pragma unroll
    for (int k = 0; k < L; ++k) {
        const int e = threadIdx.x + 256 * k, r = e / (kCols2 / 8), c = (e % (kCols2 / 8)) * 8;
        const bool wrow = r >= BR;
        const int src = wrow ? j0 + r - BR : r0 + r;
        gok[k] = e < T * (kCols2 / 8) && src < (wrow ? nJ : rows);
        gp[k] = (wrow ? W : x) + (gok[k] ? static_cast<size_t>(src) * C + c : 0);
        sp[k] = static_cast<unsigned>(__cvta_generic_to_shared(&sm[0][e < T * (kCols2 / 8) ? r : 0][c]));
    }
    auto load = [&](int st, int c0) {
#pragma unroll
        for (int k = 0; k < L; ++k) {
            if (T * (kCols2 / 8) % 256 != 0 && threadIdx.x + 256 * k >= T * (kCols2 / 8)) continue;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sp[k] + st * T * kCols2 * 2),
                         "l"(gp[k] + (gok[k] ? c0 : 0)), "r"(gok[k] ? 16 : 0));
        }
        commit();
    };
    float acc[R][J];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < J; ++j) acc[i][j] = 0.0f;
    const int n = C / kCols2;
    load(0, 0);
    for (int t = 0; t < n; ++t) {
        if (t + 1 < n) load((t + 1) & 1, (t + 1) * kCols2); else commit();
        wait1();
        __syncthreads();
        const int st = t & 1;
#pragma unroll
        for (int m = 0; m < kCols2 / 32; ++m) {
            const int c = m * 32 + lane;
            float xv[R], wv[J];
#pragma unroll
            for (int i = 0; i < R; ++i) xv[i] = bf(sm[st][rg * R + i][c]);
#pragma unroll
            for (int j = 0; j < J; ++j) wv[j] = bf(sm[st][BR + og * J + j][c]);
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int j = 0; j < J; ++j) acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn(xv[i], wv[j]));
        }
        __syncthreads();
    }
    // every lane ends the xor tree with the same bits (each step adds the same two values), so lane q % 32 keeps
    // output q and the sigmoid runs once a lane rather than once a warp an output
    constexpr int Q = (R * J + 31) / 32;
    float mine[Q];
#pragma unroll
    for (int q = 0; q < R * J; ++q) {
        float v = acc[q / J][q % J];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == q % 32) mine[q / 32] = v;
    }
#pragma unroll
    for (int k = 0; k < Q; ++k) {
        const int q = k * 32 + lane;
        if (q >= R * J) break;
        const int row = r0 + rg * R + q / J, col = j0 + og * J + q % J;
        if (row >= rows || col >= nJ) continue;
        const float s = mine[k];
        const float v = act == 1 ? 1.0f / (1.0f + expf(-s)) : s;
        if (out_bf16)  // tf_ink2_rowdot's bf16 store (attention sinks): round to nearest even
            reinterpret_cast<uint16_t*>(out)[static_cast<size_t>(row) * nJ + col] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
        else
            out[static_cast<size_t>(row) * nJ + col] = v;
    }
}
}  // namespace ink2r

// fp32 sigmoid?(x[row] . W[j]): lane l sums columns l, l + 32, ... then the xor tree, as tf_ink2_rowdot; C % 128 == 0.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles(const uint16_t* __restrict__ x,
                                                                       const uint16_t* __restrict__ W,
                                                                       float* __restrict__ out, int rows, int J,
                                                                       int C, int act) {
    using namespace ink2r;
    __shared__ float xs[kRows][kCols];
    __shared__ float ws[kOuts][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;
    float acc[4][kOuts];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;
    for (int c0 = 0; c0 < C; c0 += kCols) {
        __syncthreads();
        for (int e = threadIdx.x; e < (kRows + kOuts) * kCols / 8; e += 256) {
            const int r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;
            const bool wrow = r >= kRows;
            const int src = wrow ? j0 + r - kRows : r0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (src < (wrow ? J : rows))
                v = *reinterpret_cast<const uint4*>((wrow ? W : x) + static_cast<size_t>(src) * C + c0 + c);
            float* d = wrow ? &ws[r - kRows][c] : &xs[r][c];
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4; ++k) {
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));
            }
        }
        __syncthreads();
        for (int m = 0; m < kCols / 32; ++m) {
            const int c = m * 32 + lane;
            float xv[4], wv[kOuts];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = xs[warp * 4 + i][c];
#pragma unroll
            for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + warp * 4 + i;
#pragma unroll
        for (int j = 0; j < kOuts; ++j) {
            float s = acc[i][j];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane != 0 || row >= rows || j0 + j >= J) continue;
            out[static_cast<size_t>(row) * J + j0 + j] = act == 1 ? 1.0f / (1.0f + expf(-s)) : s;
        }
    }
}

// A warp a (row, 128-column block) of a prompt GEMM's fp32 sums: transform, svh, 2^-3 (tf_exl3_prompt_job's tail).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_prompt_tail(const float* __restrict__ z, const __half* svh,
                                                                     unsigned n, uint8_t* y, unsigned y_f32) {
    const unsigned lane = threadIdx.x, row = blockIdx.y, ob = blockIdx.x;
    float v[4];
    for (int q = 0; q < 4; ++q) v[q] = z[static_cast<uint64_t>(row) * n + ob * 128 + lane + 32 * q];
    tf_exl3_fwht(v, lane);
    for (int q = 0; q < 4; ++q) {
        const unsigned c = ob * 128 + lane + 32 * q;
        tf_exl3_store(y, static_cast<uint64_t>(row) * n + c, __fmul_rn(v[q], __fmul_rn(__half2float(svh[c]), 0.125f)), y_f32);
    }
}

// tf_ink2_rowdot_tiles's bits (TF_INKLING2_ROUTER_TILES2): 32 rows x 16 outputs a block, a warp 8 x 8; C % 128 == 0.
// out_bf16 = 1: tf_ink2_rowdot's bf16 outputs (out holds uint16_t).
// GB10, 4096 rows x 384 x 4608: 4.5 -> 2.35 ms. Grid: x = (J + 15) / 16, y = (rows + 31) / 32.
extern "C" __global__ void __launch_bounds__(256, 2) tf_ink2_rowdot_tiles2(const uint16_t* __restrict__ x,
                                                                          const uint16_t* __restrict__ W,
                                                                          float* __restrict__ out, int rows, int J,
                                                                          int C, int act, int out_bf16) {
    ink2r::rowdot2<8, 8, 4>(x, W, out, rows, J, C, act, out_bf16);
}
