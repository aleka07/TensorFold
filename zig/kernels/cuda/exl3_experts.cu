// EXL3 routed experts: grouping, grouped GEMMs, epilogues; port of tensorfold's experts.cu (ExLlamaV3, Turboderp).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "exl3_decode.cuh"
#include "exl3_plan.cuh"
#include "exl3_grouped.cuh"

// ---------------------------------------------------------------------------------------------------------------

// sm_120 and sm_121 read a warp's next k tile ahead, bit-equal (contract_exl3_grouped.zig); older SMs keep main's loop.
#if __CUDA_ARCH__ >= 1200
constexpr int GROUPED_LOAD = tf_exl3::AHEAD;
#else
constexpr int GROUPED_LOAD = tf_exl3::PLAIN;
#endif

// Defined before the others: nvcc 13.3 then leaves tf_exl3_grouped_2's sm_12x SASS as it was.
extern "C" __global__ void tf_exl3_grouped_wide_2(tf_exl3::GroupedArgs a) {  // mul1, 64 columns by 32 members
    tf_exl3::grouped_body<2, 4, 4, GROUPED_LOAD, 2>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_0(tf_exl3::GroupedArgs a) {  // 3inst, any width
    tf_exl3::grouped_body<0, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_1(tf_exl3::GroupedArgs a) {  // mcg, any width
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_2(tf_exl3::GroupedArgs a) {  // mul1, any width (RED-SNOW's experts)
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

namespace tf_exl3 {

// Grouping in one block: distinct experts (< E) in id order, members row * 32 + slot in row order, -1 after the last.
constexpr int GROUP_THREADS = 1024;
constexpr int GROUP_PER_THREAD = 4;

struct GroupArgs {
    const int* pick; // int32 [rows * slots]
    int* uids; // int32 [nexp_max]
    int* ucount; // int32 [1]
    int* members; // int32 [nexp_max, maxm]
    int rows, slots, experts, maxm;
};

extern "C" __global__ void __launch_bounds__(GROUP_THREADS) tf_exl3_group(const GroupArgs a) {
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[GROUP_THREADS / 32];
    const int n = a.rows * a.slots;
    for (int i = threadIdx.x; i < n; i += GROUP_THREADS) sh_pick[i] = a.pick[i];
    __syncthreads();
    int cnt[GROUP_PER_THREAD];
    int used = 0;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        int c = 0;
        if (e < a.experts)
            for (int i = 0; i < n; ++i) c += sh_pick[i] == e;
        cnt[q] = c;
        used += c > 0;
    }
    // exclusive scan of `used` over threads
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int v = warp_tot[lane];
        int s = v;
        for (int o = 1; o < 32; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v; // exclusive per warp
        if (lane == 31) a.ucount[0] = s;
    }
    __syncthreads();
    int place = warp_tot[warp] + inc - used;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        if (cnt[q] == 0) continue;
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        a.uids[place] = e;
        int j = 0;
        for (int i = 0; i < n && j < a.maxm; ++i)
            if (sh_pick[i] == e) a.members[place * a.maxm + j++] = (i / a.slots) * 32 + (i % a.slots);
        for (; j < a.maxm; ++j) a.members[place * a.maxm + j] = -1;
        ++place;
    }
}

// Program (slot, 128-block of K, matrix): Xh = fp16((x * suh) @ H) for gate and up of every routed slot (pick < E).
struct RotInArgs {
    const void* x; // bf16 or fp16 [rows, x_stride]
    int x_stride;
    int x_dtype; // 0: fp16, 1: bf16 (exl3.zig DType)
    const int* pick; // int32 [rows * slots]
    const half* suh0; // fp16 [E, K], gate
    const half* suh1; // fp16 [E, K], up
    half* out0; // fp16 [P, K]
    half* out1;
    int k, slots, experts;
};

extern "C" __global__ void tf_exl3_experts_rot_in(const RotInArgs a) {
    const int p = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int row = p / a.slots;
    const half* suh = (mat ? a.suh1 : a.suh0) + (size_t)e * a.k + blk * 128 + 4 * lane;
    const uint16_t* xr = reinterpret_cast<const uint16_t*>(a.x) + (size_t)row * a.x_stride + blk * 128 + 4 * lane;
    float v[4];
    if (a.x_dtype == 1) {
        const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]) * __half2float(suh[j]);
    } else {
        const half* xv = reinterpret_cast<const half*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(xv[j]) * __half2float(suh[j]);
    }
    fwht128(v, lane);
    half* o = (mat ? a.out1 : a.out0) + (size_t)p * a.k + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Program (slot, 128-block of the width): splits summed in order, rotated, * svh, SwiGLU (0: bf16, 1: fp32), then Xd.
struct GateUpArgs {
    const float* z; // [(mat * sk + split) * P + p] * N + col
    const int* pick; // int32 [P]
    const half* svh_g; // fp16 [E, N]
    const half* svh_u; // fp16 [E, N]
    const half* suh_d; // fp16 [E, N]
    half* xd; // fp16 [P, N]
    int p, n, sk, experts;
    float limit;
    int act_mode;
};

// The gate and up splits of pair p summed in order and rotated back (before the scales).
__device__ __forceinline__ void gateup_sums(const GateUpArgs& a, int p, int n, int lane, float (&gv)[4],
                                            float (&uv)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.f, su = 0.f;
        for (int s = 0; s < a.sk; ++s) {
            sg += a.z[((size_t)(0 * a.sk + s) * a.p + p) * a.n + n + j];
            su += a.z[((size_t)(1 * a.sk + s) * a.p + p) * a.n + n + j];
        }
        gv[j] = sg;
        uv[j] = su;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
}

// The activations rotated into the down projection's inputs.
__device__ __forceinline__ void gateup_store(const GateUpArgs& a, int p, int n, int lane, float (&v)[4]) {
    fwht128(v, lane);
    half* o = a.xd + (size_t)p * a.n + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

extern "C" __global__ void tf_exl3_gateup_epilogue(const GateUpArgs a) {
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
    gateup_sums(a, p, n, lane, gv, uv);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (a.act_mode == 0) {
            float gg = bf16r(gv[j] * HAD_SCALE * __half2float(a.svh_g[(size_t)e * a.n + n + j]));
            float uu = bf16r(uv[j] * HAD_SCALE * __half2float(a.svh_u[(size_t)e * a.n + n + j]));
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = gv[j] * HAD_SCALE * __half2float(a.svh_g[(size_t)e * a.n + n + j]);
            float uu = uv[j] * HAD_SCALE * __half2float(a.svh_u[(size_t)e * a.n + n + j]);
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = gg / (1.f + expf(-gg)) * uu;
        }
        v[j] = act * __half2float(a.suh_d[(size_t)e * a.n + n + j]);
    }
    gateup_store(a, p, n, lane, v);
}

// act_mode 3, Inkling 2's softcapped SwiGLU: gate_cap tanh(g / gate_cap) sigmoid(g) up_cap tanh(u / up_cap), fp32.
struct CappedArgs {
    GateUpArgs g;
    float gate_cap, up_cap;
};

template <bool PARITY>
__device__ __forceinline__ void gateup_capped_body(const CappedArgs& c, int parity_mode) {
    const GateUpArgs& a = c.g;
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    if constexpr (PARITY) {
        if (blk * 128 >= parity_width(a.n, e, parity_mode)) return;
    }
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
    gateup_sums(a, p, n, lane, gv, uv);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gv[j] * HAD_SCALE * __half2float(a.svh_g[(size_t)e * a.n + n + j]);
        const float u = uv[j] * HAD_SCALE * __half2float(a.svh_u[(size_t)e * a.n + n + j]);
        // Each product and the sum round on their own: core's flags would otherwise fuse them into FMAs.
        const float gs = __fmul_rn(__fmul_rn(c.gate_cap, tanhf(g / c.gate_cap)), 1.f / __fadd_rn(1.f, expf(-g)));
        const float act = __fmul_rn(__fmul_rn(gs, c.up_cap), tanhf(u / c.up_cap));
        v[j] = __fmul_rn(act, __half2float(a.suh_d[(size_t)e * a.n + n + j]));
    }
    gateup_store(a, p, n, lane, v);
}

extern "C" __global__ void tf_exl3_gateup_capped(const CappedArgs c) {
    gateup_capped_body<false>(c, 0);
}

extern "C" __global__ void tf_exl3_gateup_capped_parity(const CappedArgs c, int parity_mode) {
    gateup_capped_body<true>(c, parity_mode);
}

// Program (member row, 128-block of the width): down epilogue and combine in one launch, the same bits as the two.
struct DownArgs {
    const float* z; // [split * P + p] * D + col
    const int* pick; // int32 [P]
    const half* svh_d; // fp16 [E, D]
    float* y; // fp32 [P, D]
    const float* wts; // fp32 [rows, slots]
    float* out; // fp32 [rows, D]
    int p, d, sk, experts, slots;
};

extern "C" __global__ void tf_exl3_down_combine(const DownArgs a) {
    __shared__ float4 part[32][32]; // [slot][lane]: the slot's 4 outputs of the lane
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * a.slots + k;
    const int e = a.pick[p];
    float o[4];
    if (e >= 0 && e < a.experts) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.f;
            for (int q = 0; q < a.sk; ++q) s += a.z[((size_t)q * a.p + p) * a.d + n + j];
            v[j] = s;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = v[j] * HAD_SCALE * __half2float(a.svh_d[(size_t)e * a.d + n + j]);
            a.y[(size_t)p * a.d + n + j] = o[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = a.y[(size_t)p * a.d + n + j];
    }
    if (!a.wts) return; // runSlots reads the same post-rotation per-slot FP32 outputs without reducing them.
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < a.slots; ++q) {
        const float w = a.wts[r * a.slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) a.out[(size_t)r * a.d + n + j] = acc[j];
}

}  // namespace tf_exl3

extern "C" __global__ void tf_exl3_plan_rotate(const PlanStage a) {
    const int it = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    if (it >= a.counts[0]) return;
    const int e = a.items[3 * it], first = a.items[3 * it + 1], count = a.items[3 * it + 2];
    if (e == a.skip) return;
    const int lane = threadIdx.x;
    const half* su = (mat ? a.su1 : a.su0) + (size_t)e * a.k + blk * 128 + 4 * lane;
    for (int j = 0; j < count; ++j) {
        const int p = a.members[first + j], row = a.slots ? p / a.slots : p;
        const __nv_bfloat16* x = a.x + (size_t)row * a.stride + blk * 128 + 4 * lane;
        float v[4];
        for (int q = 0; q < 4; ++q) v[q] = __bfloat162float(x[q]) * __half2float(su[q]);
        tf_exl3::fwht128(v, lane);
        half* out = (mat ? a.x1 : a.x0) + (size_t)p * a.k + blk * 128 + 4 * lane;
        for (int q = 0; q < 4; ++q) out[q] = __float2half_rn(v[q] * tf_exl3::HAD_SCALE);
    }
}

extern "C" __global__ void tf_exl3_plan_finish(const PlanStage a) { tf_exl3::plan_finish<tf_exl3::FINISH_SERVED>(a); }
extern "C" __global__ void tf_exl3_plan_finish_after(const PlanStage a) { tf_exl3::plan_finish<tf_exl3::FINISH_SERVED, true>(a); }

// Transposed fp32 prompt accumulators in the shared EXL3 module; decode kernels above stay unchanged.
#include "exl3_prompt.cuh"
using namespace tf_exl3_prompt;
extern "C" __global__ void tf_exl3_prompt_rotate(const __nv_bfloat16* __restrict__ x, int x_stride, const half* __restrict__ suh,
        half* __restrict__ out, int K) {
    const int row = blockIdx.x, blk = blockIdx.y;
    const int lane = threadIdx.x;
    const half* sh = suh + blk * 128 + 4 * lane;
    const __nv_bfloat16* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(sh[j]);
    fwht128(v, lane);
    half* o = out + (size_t)row * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Gate and up of one width K2 (8: 4 bits, 6: 3 bits), the shared expert skipped before any payload read.
template <int K2>
__device__ __forceinline__ void prompt_gu(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {

    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];   // one buffer for either instantiation
    __shared__ int rows_sh[TPM];
    if (xdiv > 1) tgateup<TPM, K2>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
    else tgateup<2 * TPM, K2>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_raw, rows_sh);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    prompt_gu<8>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip);
}

// The same at 3 bits: gate and up both 3-bit mcg (tile_words<6>: 96-byte tiles), the arguments tf_exl3_prompt_gu's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k6(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    prompt_gu<6>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip);
}

// Block (256 model-width columns, item): y[row][slot][:] = the down epilogue of the item's pairs (this rank's share).
template <int K2>
__device__ __forceinline__ void prompt_down(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, int parity_mode = 0) {

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];
    __shared__ int rows_sh[TPM];
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e_K = parity_width(K, e, parity_mode);
    float acc[TMT][TNB][4];
    tmain<1, TPM, K2>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Ed, DN_ES, warp * TMT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                fwht128(v, lane);
                float* o = y + (size_t)p * D + n;
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    prompt_down<8>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

// The same at 3 bits (3-bit mcg down), the arguments tf_exl3_prompt_down's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k6(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    prompt_down<6>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

// Inkling 2 Small's mcg experts (2.55 bpw: gate and up 2 or 3 bits, down 3 or 4, one width a projection a layer). Defined
// after the others, so their SASS stays as it was.

#include "exl3_grouped_dec.cuh"
#include "common/pdl.cuh"

// mcg decode rows, 64 columns by 16 members: tf_exl3_grouped_1's sums (the same z), 3-bit tiles through a cp.async ring.
// Inkling 2's decode graphs launch it dependent (TF_INKLING2_PDL): the item plan, the rotated inputs and z only after
// tf_pdl::enter() (GroupedArgs' pointers carry no __restrict__, so their loads stay coherent and below the wait).
extern "C" __global__ void tf_exl3_grouped_dec_1(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_pdl::enter();
    tf_exl3::dec_body<1, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z, parity_mode);
}

// tf_exl3_grouped_dec_1 with the grid's x and y swapped (TF_INKLING2_EXL3_DEC_SWAP): x the 64-column block, y the item,
// so CTAs dispatched one after another read adjacent column strips of one expert. Each CTA's work and z are the same.
extern "C" __global__ void tf_exl3_grouped_dec_1t(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_pdl::enter();
    tf_exl3::dec_body<1, GROUPED_LOAD>(a, blockIdx.y, blockIdx.x, blockIdx.z, parity_mode);
}

// Shared-input gate/up decode: reads x0[r / slots] for both gate and up (16x less rot_in traffic).
extern "C" __global__ void tf_exl3_grouped_dec_1_si(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_pdl::enter();
    tf_exl3::dec_body<1, GROUPED_LOAD, true>(a, blockIdx.x, blockIdx.y, blockIdx.z, parity_mode);
}

extern "C" __global__ void tf_exl3_grouped_dec_1t_si(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_pdl::enter();
    tf_exl3::dec_body<1, GROUPED_LOAD, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, parity_mode);
}

// Gate and up of one mcg width (4: 2 bits, 6: 3 bits, 8: 4 bits), the softcapped SwiGLU (act_mode 3), 64-member items.
template <int K2>
__device__ __forceinline__ void prompt_gu_capped(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip, float gate_cap, float up_cap,
        int parity_mode) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    if (items[3 * item] == skip) return;
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];
    __shared__ int rows_sh[TPM];
    if (xdiv > 1) tgateup<TPM, K2, true>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh, gate_cap, up_cap, parity_mode);
    else tgateup<2 * TPM, K2, true>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_raw, rows_sh, gate_cap, up_cap, parity_mode);
}

#define TF_EXL3_PROMPT_GU_CAPPED(K2_)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_capped_k##K2_(const half* __restrict__ Xg,              \
            const half* __restrict__ Xu, const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,                         \
            const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,                        \
            const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, \
            int K, int N, int xdiv, float limit, int act_mode, int skip, float gate_cap, float up_cap, int parity_mode) {          \
        prompt_gu_capped<K2_>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip,  \
                              gate_cap, up_cap, parity_mode);                                                                      \
    }
TF_EXL3_PROMPT_GU_CAPPED(4)
TF_EXL3_PROMPT_GU_CAPPED(6)
TF_EXL3_PROMPT_GU_CAPPED(8)
#undef TF_EXL3_PROMPT_GU_CAPPED

// The down at 2 bits (2-bit mcg down), the arguments tf_exl3_prompt_down's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k4(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    prompt_down<4>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

// Parity-aware prompt down wrappers (Inkling 2 TP4 parity balancing; GLM's 10-arg tf_exl3_prompt_down* stay untouched).
#define TF_EXL3_PROMPT_DOWN_PARITY(K2_)                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_parity_k##K2_(const half* __restrict__ Xd,            \
            const uint64_t* __restrict__ Td, const int* __restrict__ items, const int* __restrict__ counts,                        \
            const int* __restrict__ members, const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int skip,        \
            int parity_mode) {                                                                                                     \
        prompt_down<K2_>(Xd, Td, items, counts, members, svh_d, y, K, D, skip, parity_mode);                                       \
    }
TF_EXL3_PROMPT_DOWN_PARITY(4)
TF_EXL3_PROMPT_DOWN_PARITY(6)
TF_EXL3_PROMPT_DOWN_PARITY(8)
#undef TF_EXL3_PROMPT_DOWN_PARITY

// Block (row, 128-block of the width): out[row] = sum over slots of wts * y[row * slots + slot], tf_exl3_down_combine's order.
extern "C" __global__ void tf_exl3_slots_combine(const float* __restrict__ y, const float* __restrict__ wts, float* __restrict__ out,
        int D, int slots) {
    const int r = blockIdx.x, n = blockIdx.y * 128 + 4 * threadIdx.x;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < slots; ++q) {
        const float w = wts[r * slots + q];
        const float4 u = *reinterpret_cast<const float4*>(y + ((size_t)r * slots + q) * D + n);
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
    *reinterpret_cast<float4*>(out + (size_t)r * D + n) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// TF_INKLING2_EXL3_PROMPT_128 (exl3_prompt.cuh's tf_exl3_prompt128): the capped gate/up and the down on 128-member
// items, 512 threads, the stages in dynamic shared memory (tf_exl3_prompt128_smem bytes, opted in at load). Defined
// last, so every kernel above keeps its SASS.
namespace tf_exl3_prompt128 {

template <int K2>
__device__ __forceinline__ void gu_capped(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K,
        int N, int xdiv, float limit, int act_mode, int skip, float gate_cap, float up_cap, int parity_mode) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    if (items[3 * item] == skip) return;
    extern __shared__ __align__(16) unsigned char smem_dyn[];
    __shared__ int rows_sh[TPM];
    if (xdiv > 1) tgateup<TPM, K2, true>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_dyn, rows_sh, gate_cap, up_cap, parity_mode);
    else tgateup<2 * TPM, K2, true>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_dyn, rows_sh, gate_cap, up_cap, parity_mode);
}

// tf_exl3_prompt_down's body on 128-member items.
template <int K2>
__device__ __forceinline__ void down(const half* __restrict__ Xd, const uint64_t* __restrict__ Td, const int* __restrict__ items,
        const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d, float* __restrict__ y, int K,
        int D, int skip, int parity_mode) {
    extern __shared__ __align__(16) unsigned char smem_dyn[];
    __shared__ int rows_sh[TPM];
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e_K = parity_width(K, e, parity_mode);
    float acc[TMT][TNB][4];
    tmain<1, TPM, K2>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_dyn), acc, e_K);
    float* Ed = reinterpret_cast<float*>(smem_dyn);
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Ed, DN_ES, warp * TMT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                fwht128(v, lane);
                float* o = y + (size_t)p * D + n;
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
            }
        }
    }
}

}  // namespace tf_exl3_prompt128

// The dynamic shared bytes each width's 128-member kernels take (k2 4, 6, 8), read by the host before it launches them.
extern "C" __device__ int tf_exl3_prompt128_smem[3] = {tf_exl3_prompt128::tsmem_bytes<4>(), tf_exl3_prompt128::tsmem_bytes<6>(),
                                                       tf_exl3_prompt128::tsmem_bytes<8>()};

#define TF_EXL3_PROMPT128(K2_)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(512, 1) tf_exl3_prompt128_gu_capped_k##K2_(const half* __restrict__ Xg,           \
            const half* __restrict__ Xu, const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,                         \
            const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,                        \
            const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, \
            int K, int N, int xdiv, float limit, int act_mode, int skip, float gate_cap, float up_cap, int parity_mode) {          \
        tf_exl3_prompt128::gu_capped<K2_>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit,     \
                                          act_mode, skip, gate_cap, up_cap, parity_mode);                                          \
    }                                                                                                                              \
    extern "C" __global__ void __launch_bounds__(512, 1) tf_exl3_prompt128_down_k##K2_(const half* __restrict__ Xd,                \
            const uint64_t* __restrict__ Td, const int* __restrict__ items, const int* __restrict__ counts,                        \
            const int* __restrict__ members, const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int skip,        \
            int parity_mode) {                                                                                                     \
        tf_exl3_prompt128::down<K2_>(Xd, Td, items, counts, members, svh_d, y, K, D, skip, parity_mode);                           \
    }
TF_EXL3_PROMPT128(4)
TF_EXL3_PROMPT128(6)
TF_EXL3_PROMPT128(8)
#undef TF_EXL3_PROMPT128

// Program (row, 128-block of K): Xh[row] = fp16((x[row] * suh) @ H), tf_exl3_experts_rot_in's arithmetic for one
// input-scale vector that every expert's gate and up share (Inkling 2 checkpoints; the loader checks the bytes). A row is
// rotated once for all its slots and both matrices, and the capped prompt kernels read it with xdiv = slots. Defined
// last, so the other kernels' SASS stays as it was.
struct RotRowsArgs {
    const void* x;     // bf16 or fp16 [rows, x_stride]
    int x_stride;
    int x_dtype;       // 0: fp16, 1: bf16
    const half* suh;   // fp16 [K], the shared vector
    half* out;         // fp16 [rows, K]
    int k;
};

extern "C" __global__ void tf_exl3_experts_rot_rows(const RotRowsArgs a) {
    const int row = blockIdx.x, blk = blockIdx.y;
    const int lane = threadIdx.x;
    const half* suh = a.suh + blk * 128 + 4 * lane;
    const uint16_t* xr = reinterpret_cast<const uint16_t*>(a.x) + (size_t)row * a.x_stride + blk * 128 + 4 * lane;
    float v[4];
    if (a.x_dtype == 1) {
        const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]) * __half2float(suh[j]);
    } else {
        const half* xv = reinterpret_cast<const half*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(xv[j]) * __half2float(suh[j]);
    }
    fwht128(v, lane);
    half* o = a.out + (size_t)row * a.k + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// TF_INKLING2_DOWN_FUSE: the tiled down with tf_exl3_slots_combine folded into its epilogue. After a warp has written
// its 8 members' 256-column slices (members warp + 8 l of the item, both 32-member halves), each of lanes 0..7 counts
// its pair in cnt[row][cb]; the warp whose count completes a row's 8 slots sums them as tf_exl3_slots_combine does
// (fmaf(w, y, acc) from +0 over the slots in order) and writes the row's fp32 slice of out. Pairs of a skip item count
// without writing (their y rows are read as the combine would read them). Integer counters and the same order: the bits
// of down + combine. Memory order: the slot stores, __threadfence + __syncwarp, an acq_rel add a counting lane; the
// completing lane's view reaches the loading lanes through __syncwarp + __threadfence, and the loads go to the L2.
// The launch is 1-D: every item of `band` column blocks before the next band, so a row's slots meet in the L2 sooner.
// The scheme follows MiaAI-Lab GLM-5.3-DERISKED-Cyber patch 0208 (TF_GLM_PF_DOWN_FUSE), after Matt Mastracci's fused
// expert combine (kindlingai/gr8 GR8_PF_WT_FUSE, MIT); written for these kernels' fp32 slot rows.
struct DownFuse {
    int* cnt;           // int32 [rows][D / 256], zero at launch
    const float* wts;   // fp32 [rows][8]
    float* out;         // fp32 [rows][D]
    int band, items;    // column blocks a band; the launch's items (its grid holds (D / 256) * items blocks)
};
constexpr int FUSE_SLOTS = 8;
static_assert(TPM == TNW * FUSE_SLOTS, "a warp's members of an item: one a lane of lanes 0..7");

__device__ __forceinline__ void down_fuse_arrive(const DownFuse& f, const float* y, int D, const int* rows_sh, int cnt, int cb,
        int warp, int lane) {
    __threadfence();
    __syncwarp();
    const int j = warp + TNW * lane;
    int row = -1;
    bool done = false;
    if (lane < FUSE_SLOTS && j < cnt) {
        row = rows_sh[j] / FUSE_SLOTS;
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(f.cnt + (size_t)row * (D >> 8) + cb) : "memory");
        done = old == FUSE_SLOTS - 1;
    }
    unsigned todo = __ballot_sync(0xffffffffu, done);
    if (!todo) return;
    __syncwarp();
    __threadfence();
    while (todo) {
        const int l = __ffs(todo) - 1;
        todo &= todo - 1;
        const int r = __shfl_sync(0xffffffffu, row, l);
        const float* yr = y + (size_t)r * FUSE_SLOTS * D;
        const float* w = f.wts + (size_t)r * FUSE_SLOTS;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int n = cb * 256 + blk * 128 + 4 * lane;
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int q = 0; q < FUSE_SLOTS; ++q) {
                const float wq = w[q];
                const float4 u = __ldcg(reinterpret_cast<const float4*>(yr + (size_t)q * D + n));
                a[0] = fmaf(wq, u.x, a[0]);
                a[1] = fmaf(wq, u.y, a[1]);
                a[2] = fmaf(wq, u.z, a[2]);
                a[3] = fmaf(wq, u.w, a[3]);
            }
            *reinterpret_cast<float4*>(f.out + (size_t)r * D + n) = make_float4(a[0], a[1], a[2], a[3]);
        }
    }
}

// prompt_down's main loop and epilogue, then down_fuse_arrive; (cb, item) from a 1-D launch in band order.
template <int K2, bool NB = false>
__device__ __forceinline__ void prompt_down_fuse(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, const DownFuse f, int parity_mode) {
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];
    __shared__ int rows_sh[TPM];
    const int per = f.band * f.items, at = (int)blockIdx.x % per;
    const int cb = (int)blockIdx.x / per * f.band + at % f.band, item = at / f.band;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (e != skip) {
        const int e_K = parity_width(K, e, parity_mode);
        float acc[TMT][TNB][4];
        if constexpr (NB) {
            switch ((cnt + 15) >> 4) {
                case 1: tmain<1, TPM, K2, 1>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
                case 2: tmain<1, TPM, K2, 2>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
                case 3: tmain<1, TPM, K2, 3>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
                default: tmain<1, TPM, K2, 4>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
            }
        } else {
            tmain<1, TPM, K2>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K);
        }
        float* Ed = reinterpret_cast<float*>(smem_raw);
        for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
            if (hf) __syncthreads();
            tspill(Ed, DN_ES, warp * TMT * 16, acc, hf);
            __syncthreads();
            for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
                const int p = rows_sh[hf * TPH + i];
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int n = cb * 256 + blk * 128 + 4 * lane;
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                    fwht128(v, lane);
                    float* o = y + (size_t)p * D + n;
#pragma unroll
                    for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
                }
            }
        }
    }
    down_fuse_arrive(f, y, D, rows_sh, cnt, cb, warp, lane);
}

#define TF_EXL3_PROMPT_DOWN_FUSE(NAME_, K2_)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME_(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,      \
            const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,                        \
            const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int skip, const DownFuse f, int parity_mode) {    \
        prompt_down_fuse<K2_>(Xd, Td, items, counts, members, svh_d, y, K, D, skip, f, parity_mode);                               \
    }
TF_EXL3_PROMPT_DOWN_FUSE(tf_exl3_prompt_down_k4_fuse, 4)
TF_EXL3_PROMPT_DOWN_FUSE(tf_exl3_prompt_down_k6_fuse, 6)
TF_EXL3_PROMPT_DOWN_FUSE(tf_exl3_prompt_down_fuse, 8)
#undef TF_EXL3_PROMPT_DOWN_FUSE

// Panel V5 round 6 P2 screen (after MiaAI-Lab GLM-5.3-DERISKED-Cyber 0078's per-block specialisation): the shared-input
// capped gate/up with the item's 16-member block count fixed at compile time (one branch an item, none in the k loop).
// The same tiles, MMA chain, epilogue and xd.
template <int K2>
__device__ __forceinline__ void prompt_gu_capped_nb(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip, float gate_cap, float up_cap,
        int parity_mode) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    if (items[3 * item] == skip) return;
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];
    __shared__ int rows_sh[TPM];
    const int nb = (items[3 * item + 2] + 15) >> 4;
    if (xdiv > 1) {
        switch (nb) {
#define TF_NB_CASE(B_) case B_: tgateup<TPM, K2, true, B_>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh, gate_cap, up_cap, parity_mode); break;
            TF_NB_CASE(1)
            TF_NB_CASE(2)
            TF_NB_CASE(3)
            default: TF_NB_CASE(4)
#undef TF_NB_CASE
        }
    } else {
        tgateup<2 * TPM, K2, true>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_raw, rows_sh, gate_cap, up_cap, parity_mode);
    }
}
#define TF_EXL3_PROMPT_GU_NB(K2_)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_capped_nb_k##K2_(const half* __restrict__ Xg,        \
            const half* __restrict__ Xu, const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,                         \
            const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,                        \
            const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, \
            int K, int N, int xdiv, float limit, int act_mode, int skip, float gate_cap, float up_cap, int parity_mode) {          \
        prompt_gu_capped_nb<K2_>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode,    \
                                 skip, gate_cap, up_cap, parity_mode);                                                             \
    }
TF_EXL3_PROMPT_GU_NB(4)
TF_EXL3_PROMPT_GU_NB(6)
#undef TF_EXL3_PROMPT_GU_NB

// Panel V5 round 6 P2: the down (plain and fused) with the item's block count fixed at compile time, the same bits.
template <int K2>
__device__ __forceinline__ void prompt_down_nb(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, int parity_mode) {
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];
    __shared__ int rows_sh[TPM];
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e_K = parity_width(K, e, parity_mode);
    float acc[TMT][TNB][4];
    switch ((cnt + 15) >> 4) {
        case 1: tmain<1, TPM, K2, 1>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
        case 2: tmain<1, TPM, K2, 2>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
        case 3: tmain<1, TPM, K2, 3>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
        default: tmain<1, TPM, K2, 4>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc, e_K); break;
    }
    float* Ed = reinterpret_cast<float*>(smem_raw);
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Ed, DN_ES, warp * TMT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                fwht128(v, lane);
                float* o = y + (size_t)p * D + n;
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
            }
        }
    }
}
#define TF_EXL3_PROMPT_DOWN_NB(NAME_, K2_)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME_(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,      \
            const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,                        \
            const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int skip, int parity_mode) {                      \
        prompt_down_nb<K2_>(Xd, Td, items, counts, members, svh_d, y, K, D, skip, parity_mode);                                    \
    }
TF_EXL3_PROMPT_DOWN_NB(tf_exl3_prompt_down_nb_k4, 4)
TF_EXL3_PROMPT_DOWN_NB(tf_exl3_prompt_down_nb_k6, 6)
TF_EXL3_PROMPT_DOWN_NB(tf_exl3_prompt_down_nb, 8)
#undef TF_EXL3_PROMPT_DOWN_NB
#define TF_EXL3_PROMPT_DOWN_FUSE_NB(NAME_, K2_)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME_(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,      \
            const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,                        \
            const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int skip, const DownFuse f, int parity_mode) {    \
        prompt_down_fuse<K2_, true>(Xd, Td, items, counts, members, svh_d, y, K, D, skip, f, parity_mode);                         \
    }
TF_EXL3_PROMPT_DOWN_FUSE_NB(tf_exl3_prompt_down_k4_fuse_nb, 4)
TF_EXL3_PROMPT_DOWN_FUSE_NB(tf_exl3_prompt_down_k6_fuse_nb, 6)
TF_EXL3_PROMPT_DOWN_FUSE_NB(tf_exl3_prompt_down_fuse_nb, 8)
#undef TF_EXL3_PROMPT_DOWN_FUSE_NB

namespace tf_exl3 {
// TF_INKLING2_EXL3_NO_SLOT_ROWS: tf_exl3_down_combine without the valid slots' fp32 y stores when wts is set (the
// weighted sum takes them from shared memory; nothing reads them after). Invalid slots still read y. The same out.
// After MiaAI-Lab GLM-5.3-DERISKED-Cyber-DGX-Sparks-TensorFold patch 0218 (tf_exl3_down_combine_nd). Defined last.
extern "C" __global__ void tf_exl3_down_combine_nd(const DownArgs a) {
    __shared__ float4 part[32][32]; // [slot][lane]: the slot's 4 outputs of the lane
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * a.slots + k;
    const int e = a.pick[p];
    float o[4];
    if (e >= 0 && e < a.experts) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.f;
            for (int q = 0; q < a.sk; ++q) s += a.z[((size_t)q * a.p + p) * a.d + n + j];
            v[j] = s;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = v[j] * HAD_SCALE * __half2float(a.svh_d[(size_t)e * a.d + n + j]);
            if (!a.wts) a.y[(size_t)p * a.d + n + j] = o[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = a.y[(size_t)p * a.d + n + j];
    }
    if (!a.wts) return; // runSlots reads the same post-rotation per-slot FP32 outputs without reducing them.
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < a.slots; ++q) {
        const float w = a.wts[r * a.slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) a.out[(size_t)r * a.d + n + j] = acc[j];
}

// Lossless direct-BF16 down combine for one-round BF16 RoCE all-reduce (0-ULP vs down_combine_nd + roce_allreduce_f32_to_bf16).
// Only invoked when a.wts != nullptr and the caller consumes BF16 directly into roce_allreduce_bf16.
extern "C" __global__ void tf_exl3_down_combine_nd_bf16(const DownArgs a) {
    __shared__ float4 part[32][32];
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * a.slots + k;
    const int e = a.pick[p];
    float o[4];
    if (e >= 0 && e < a.experts) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.f;
            for (int q = 0; q < a.sk; ++q) s += a.z[((size_t)q * a.p + p) * a.d + n + j];
            v[j] = s;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(a.svh_d[(size_t)e * a.d + n + j]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = a.y[(size_t)p * a.d + n + j];
    }
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < a.slots; ++q) {
        const float w = a.wts[r * a.slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
    uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(a.out) + (size_t)r * a.d + n) = packed;
}

// Parity-aware fallback for core mcg 128-col grouped kernel (when TF_INKLING2_EXL3_FAST=0 or TAIL_CORE!=0).
extern "C" __global__ void tf_exl3_grouped_1_parity(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 1, true>(a, blockIdx.x, blockIdx.y, blockIdx.z, parity_mode);
}

// Unified 8-warp ring-only mcg decode gate/up (k2 in {4, 6, 8}, SHARED_IN, sk=1, 0-ULP vs stock W=4 g_sk=2).
extern "C" __global__ void tf_exl3_grouped_dec_w8_1_si(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_pdl::enter();
    tf_exl3::dec_body_ring<1, 4, 8, 3, 2, true, true, 1>(a, blockIdx.x, blockIdx.y, blockIdx.z, parity_mode);
}

// Identical body and accumulation order (0-ULP guaranteed) with 4 CTAs/SM (<=64 regs, 192 CTAs/wave on 48-SM GB10)
// to eliminate the 16-CTA tail wave at TP4 width=640 for r <= 2 (160 CTAs -> 1 wave instead of 144 + 16).
extern "C" __global__ void __launch_bounds__(256, 4) tf_exl3_grouped_dec_w8_1_si_4cta(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_pdl::enter();
    tf_exl3::dec_body_ring<1, 4, 8, 3, 2, true, true, 1>(a, blockIdx.x, blockIdx.y, blockIdx.z, parity_mode);
}

// Swapped 4-warp ring-only mcg decode down (k2 in {4, 6, 8}, grid x=col_block y=item, 0-ULP vs grouped_1 & dec_1).
extern "C" __global__ void tf_exl3_grouped_dec_dn_1t(tf_exl3::GroupedArgs a, int parity_mode) {
    tf_pdl::enter();
    tf_exl3::dec_body_ring<1, 4, 4, 3, 1, false, false, 2>(a, blockIdx.y, blockIdx.x, blockIdx.z, parity_mode);
}
}  // namespace tf_exl3
