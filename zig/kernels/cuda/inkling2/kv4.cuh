// Inkling 2's int4 attention caches (--kv-cache int4): a head vector rotated by H, the orthonormal 128-point
// Sylvester Hadamard (H = H^T = H^-1, entries +-1 / sqrt(128)), then symmetric int4 codes over 32-dim groups.
//
// The row format is adapted from gr8 (https://github.com/kindlingai/gr8), MIT License, Copyright (c) 2026 gr8 engine
// contributors (LICENSES/gr8-MIT.txt, THIRD_PARTY_NOTICES.md). Matt Mastracci authored gr8's 4-bit KV latent
// (`--kv-format int4`, gr8 #42, ad2adcc: the Sylvester Hadamard rotation before int4 codes with an fp16 scale per 32
// dims, amax / 7, codes -7..7 stored as q + 8, element 2i in the low nibble); Chuck (adapt-ai-systems) authored gr8's
// group-32 int4 Inkling 2 global KV cache (gr8 #682, 166e29a). The kernels are written for TensorFold's caches.
//
// Layout: element e of a cache (the bf16 cache's element index) is nibble e & 1 of byte e / 2 of the code plane, and
// its group's fp16 scale is element e / 32 of the scale plane: 64 code bytes and 8 scale bytes a (key head, slot) for
// K and as many for V, 144 bytes a key head and position in all.
//
// Since H is linear and its own inverse, q . k = (H q) . (H k) and sum_t p_t v_t = H sum_t p_t (H v_t): prep rotates
// q, k and v, the attention reads the rotated codes as bf16 like any cache, and the merge rotates its output back.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace kv4 {

constexpr int kDim = 128;
constexpr int kGroup = 32;
constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128)

// H of one head vector held 4 values a lane (lane L holds elements 4L..4L+3): index bits 0-1 within the lane, bits
// 2-6 across lanes by shuffles. No shared memory.
__device__ __forceinline__ void hadamard(float* x, int lane) {
    float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2;
    x[1] = a1 + a3;
    x[2] = a0 - a2;
    x[3] = a1 - a3;
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = lane & m;
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, x[i], m);
            x[i] = hi ? p - x[i] : x[i] + p;
        }
    }
    for (int i = 0; i < 4; ++i) x[i] *= kNorm;
}

// H across a 128-thread block, element d on thread d (every thread calls it): bits 0-4 by shuffles, 5-6 in `sh`.
__device__ __forceinline__ float hadamardBlock(float v, int d, float* sh) {
    for (int m = 1; m < 32; m <<= 1) {
        const float p = __shfl_xor_sync(0xffffffffu, v, m);
        v = (d & m) ? p - v : v + p;
    }
    for (int m = 32; m < kDim; m <<= 1) {
        sh[d] = v;
        __syncthreads();
        const float p = sh[d ^ m];
        __syncthreads();
        v = (d & m) ? p - v : v + p;
    }
    return v * kNorm;
}

// A lane's 4 values (elements 4 lane..) as int4 codes at `codes` (2 bytes a lane) and, from each group's first lane,
// its fp16 scale amax / 7 at `scale` (0 for an all-zero group, whose codes are then 8: zeros).
__device__ __forceinline__ void store(const float* x, int lane, uint8_t* codes, __half* scale) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    for (int o = 1; o < kGroup / 4; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half sh = __float2half_rn(amax * (1.0f / 7.0f));
    const float sc = __half2float(sh);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    uint32_t q[4];
    for (int i = 0; i < 4; ++i) q[i] = static_cast<uint32_t>(__float2int_rn(fminf(7.0f, fmaxf(-7.0f, x[i] * inv))) + 8);
    *reinterpret_cast<uint16_t*>(codes) = static_cast<uint16_t>(q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
    if ((lane & (kGroup / 4 - 1)) == 0) *scale = sh;
}

__device__ __forceinline__ uint16_t bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

// Eight codes (a 32-bit word of the code plane) times their group's fp16 scale, as bf16 (deq8's values).
__device__ __forceinline__ uint4 deqWord(uint32_t c, __half scale) {
    const float sc = __half2float(scale);
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = static_cast<float>(static_cast<int>((c >> (8 * i)) & 0xf) - 8) * sc;
        const float hi = static_cast<float>(static_cast<int>((c >> (8 * i + 4)) & 0xf) - 8) * sc;
        const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
        w[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Elements e..e+7 (e a multiple of 8) of a cache as bf16, the rotated values a bf16 tile holds.
__device__ __forceinline__ uint4 deq8(const uint8_t* __restrict__ codes, const __half* __restrict__ scale, size_t e) {
    return deqWord(*reinterpret_cast<const uint32_t*>(codes + e / 2), scale[e / kGroup]);
}

}  // namespace kv4
