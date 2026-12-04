// One-shot RoCE all-gather after b12x (github.com/local-inference-lab/b12x, Apache-2.0): docs/roce-gather.md.

#include <stdint.h>
#include <cuda_bf16.h>

namespace {

constexpr int C_SEQ = 0, C_NBYTES = 1, C_ERROR = 5, C_HCA = 6, C_PEER = 7;  // ctrl words (C_NBYTES + slot, slots = 4)
// RS+AG ctrl words (disjoint from C_PROBE = 8..35): per-slot seq/rgen + continuation doorbells.
constexpr int C_RSAG_SEQ = 36;   // + slot (36..39)
constexpr int C_RSAG_GEN = 40;   // + slot (40..43)
constexpr int C_RSAG_P1_1 = 44;  // (rgen << 2) | slot
constexpr int C_RSAG_P2_0 = 45;
constexpr int C_RSAG_P2_1 = 46;
constexpr uint32_t RSAG_NBYTES_FLAG = 0x80000000u;
constexpr int RSAG_FLAGS_PER_CHUNK = 12;
constexpr int FLAG_STRIDE = 128;
// Single-stripe fast path threshold: <= 32 KiB (2048 x 16B packs) uses stripe 0 only (must match roce_layout.zig).
constexpr int SINGLE_STRIPE_MAX_PACKS = 2048;
// counters (device memory, u32): epoch, poison, stage[K_CLASSES], tail[K_CLASSES],
// then rsag_gen (14), 5 RS+AG arrival barriers x K_CLASSES (15..44), and MR RoCE+conv+mix barriers (45..47 <= 64).
constexpr int K_EPOCH = 0, K_POISON = 1, K_CLASSES = 6;
constexpr int K_RSAG_GEN = 14, K_RSAG_BAR_BASE = 15;
constexpr int K_MR_STAGE = 45, K_MR_TAIL = 46, K_MR_STATE_EPOCH = 47;

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_relaxed_sys4(const uint4* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_relaxed_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t arrive(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}
__device__ __forceinline__ uint32_t arrive_acq_rel_gpu(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}
__device__ __forceinline__ void fence_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }
__device__ __forceinline__ void fence_gpu() { asm volatile("fence.sc.gpu;" ::: "memory"); }
// Non-zero sequence ring (1..0xFFFFFFFF -> 1): skips 0 on u32 wrap so 0 stays reserved as "no error / unset".
__device__ __forceinline__ uint32_t next_seq_u32(uint32_t prev) {
    const uint32_t next = prev + 1u;
    return next == 0u ? 1u : next;
}
__device__ __forceinline__ uint32_t error_tag_u32(uint32_t seq) {
    return seq != 0u ? seq : 0xffffffffu;
}

}  // namespace

// in: this rank's shard (16-byte packs); out: every rank's in rank order; recv and flags: by peer number.
extern "C" __global__ void __launch_bounds__(512) roce_gather(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    const int tid = threadIdx.x;
    const int peers = world - 1;
    uint32_t* stage = counters + 2 + klass;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);  // 1. stage
    for (int i = at; i < packs; i += stride) mine[i] = in[i];
    __syncthreads();
    if (tid == 0) {  // 2. the doorbell, by the last block to stage
        if (gridDim.x == 1) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if ((arrive(stage) + 1u) % gridDim.x == 0u) {
                st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }
    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < peers * eff_stripes) {  // 3. every peer's active stripes: one thread a (peer, stripe) flag
        const int p = tid / eff_stripes, h = tid - p * eff_stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)h);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(p < rank ? p : p + 1));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {  // 4. every shard in rank order: this one from in, each peer's from its slot
        uint4* own_out = out + (long long)rank * packs;
        for (int i = at; i < packs; i += stride) {
            own_out[i] = in[i];
            for (int p = 0; p < peers; ++p) {
                const int r = p < rank ? p : p + 1;
                const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * peers + p) * slot_bytes);
                (out + (long long)r * packs)[i] = ld_relaxed_sys4(theirs + i);
            }
        }
    }
    if (gridDim.x == 1) {  // 5. the epoch, by the single block (or last block to finish)
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

namespace {

__device__ __forceinline__ void bf16x8_to_f32(uint4 v, float (&f)[8]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u[k]);
        const float2 p = __bfloat1622float2(b);
        f[2 * k] = p.x;
        f[2 * k + 1] = p.y;
    }
}

__device__ __forceinline__ uint4 f32_to_bf16x8(const float (&f)[8]) {
    uint32_t u[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
        u[k] = *reinterpret_cast<const uint32_t*>(&b);
    }
    return make_uint4(u[0], u[1], u[2], u[3]);
}

__device__ __forceinline__ uint4 f32x8_to_bf16x8(float4 a, float4 b) {
    const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return f32_to_bf16x8(f);
}

__device__ __forceinline__ uint4 reduce_bf16x8(uint4 self_v, int rank, int world, int i, const char* recv,
                                               uint32_t slot, long long slot_bytes) {
    const int peers = world - 1;
    if (world == 2) {
        const uint4* theirs = reinterpret_cast<const uint4*>(recv + (long long)slot * slot_bytes);
        const uint4 peer_v = ld_relaxed_sys4(theirs + i);
        float a[8], b[8];
        bf16x8_to_f32(self_v, a);
        bf16x8_to_f32(peer_v, b);
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] += b[k];
        return f32_to_bf16x8(a);
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int r = 0; r < world; ++r) {
        uint4 v;
        if (r == rank) {
            v = self_v;
        } else {
            const int p = r < rank ? r : r - 1;
            const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * peers + p) * slot_bytes);
            v = ld_relaxed_sys4(theirs + i);
        }
        float t[8];
        bf16x8_to_f32(v, t);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += t[k];
    }
    return f32_to_bf16x8(acc);
}

}  // namespace

// One-round BF16 RoCE all-reduce: exchanges packs x 16B of BF16, sums in FP32 in rank order, rounds to BF16 into out.
// Safe when in == out. Bit-identical across ranks.
extern "C" __global__ void __launch_bounds__(512) roce_allreduce_bf16(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    const int tid = threadIdx.x;
    const int peers = world - 1;
    uint32_t* stage = counters + 2 + klass;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
    for (int i = at; i < packs; i += stride) mine[i] = in[i];
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if ((arrive(stage) + 1u) % gridDim.x == 0u) {
                st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }
    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < peers * eff_stripes) {
        const int p = tid / eff_stripes, h = tid - p * eff_stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)h);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(p < rank ? p : p + 1));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = at; i < packs; i += stride) {
            out[i] = reduce_bf16x8(in[i], rank, world, i, recv, slot, slot_bytes);
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

// Split-phase BF16 RoCE all-reduce Phase 1 (stage): copies `in` -> `send[slot]`, rings doorbell `C_SEQ`, returns immediately
// without spinning or advancing `K_EPOCH`. Paired with `roce_ar_bf16_wait_reduce` on a high-priority side stream.
extern "C" __global__ void __launch_bounds__(512) roce_ar_bf16_stage(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)out; (void)rank; (void)recv; (void)flags; (void)spin_limit; (void)n_hca; (void)world;
    const int tid = threadIdx.x;
    uint32_t* stage = counters + 2 + klass;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
    for (int i = at; i < packs; i += stride) mine[i] = in[i];
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if ((arrive(stage) + 1u) % gridDim.x == 0u) {
                st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }
}

// Split-phase BF16 RoCE all-reduce Phase 2 (wait + canonical FP32 rank-ordered reduce + advance K_EPOCH).
// May launch with a smaller grid (klass) than `roce_ar_bf16_stage` so Side.hi leaves SMs free for concurrent compute.
extern "C" __global__ void __launch_bounds__(512) roce_ar_bf16_wait_reduce(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)send;
    const int tid = threadIdx.x;
    const int peers = world - 1;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < peers * eff_stripes) {
        const int p = tid / eff_stripes, h = tid - p * eff_stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)h);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(p < rank ? p : p + 1));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = at; i < packs; i += stride) {
            out[i] = reduce_bf16x8(in[i], rank, world, i, recv, slot, slot_bytes);
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

// One-round FP32->BF16 RoCE all-reduce: rounds FP32 partials to BF16 while staging (halving wire bytes), exchanges BF16,
// sums every rank's BF16 partial in FP32 in rank order, rounds to BF16 into out. `packs` is the BF16 16-byte pack count
// (8 elements per pack = 2 float4s in `in`). Safe when in == out. Bit-identical across ranks.
extern "C" __global__ void __launch_bounds__(512) roce_allreduce_f32_to_bf16(
    const float4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    const int tid = threadIdx.x;
    const int peers = world - 1;
    uint32_t* stage = counters + 2 + klass;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
    for (int i = at; i < packs; i += stride) {
        mine[i] = f32x8_to_bf16x8(in[2 * i], in[2 * i + 1]);
    }
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if ((arrive(stage) + 1u) % gridDim.x == 0u) {
                st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }
    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < peers * eff_stripes) {
        const int p = tid / eff_stripes, h = tid - p * eff_stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)h);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(p < rank ? p : p + 1));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = at; i < packs; i += stride) {
            out[i] = reduce_bf16x8(ld_relaxed_sys4(mine + i), rank, world, i, recv, slot, slot_bytes);
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

namespace {

// 30-bit non-zero RS+AG generation ring (1..0x3FFFFFFF -> 1): packed with 2-bit slot into continuation doorbells
// so two consecutive RS+AG calls never collide even after 2^32 - 1 intervening stock-AG decode collectives.
__device__ __forceinline__ uint32_t next_rgen_u30(uint32_t prev) {
    const uint32_t next = (prev + 1u) & 0x3fffffffu;
    return next == 0u ? 1u : next;
}

__device__ __forceinline__ void rsag_wait_flags(
    const char* flags, uint32_t slot, int chunk, int kind_base, uint32_t seq,
    uint32_t* ctrl, uint32_t* counters, uint32_t spin_limit) {
    if (threadIdx.x < 4 && ld_relaxed_gpu(counters + K_POISON) == 0u) {
        const int kind = kind_base + threadIdx.x;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(
            flags + (((long long)slot * 2 + chunk) * RSAG_FLAGS_PER_CHUNK + kind) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag + 3) != seq || ld_acquire_sys(flag) != seq) {
            if ((++polls & 1023u) == 0u && ld_relaxed_gpu(counters + K_POISON) != 0u) break;
            if (polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)kind);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)chunk);
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
}

// Canonical rank-ordered (0, 1, 2, 3) FP32 sum -> single BF16 rounding for one quarter-slice pack.
// Mathematically and bit-for-bit identical to reduce_bf16x8 for world == 4 on every BF16 input.
__device__ __forceinline__ uint4 rsag_reduce_quarter_bf16x8(
    uint4 self_v, int rank, int i, int base_p, const char* recv, uint32_t slot, long long slot_bytes) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint4 v;
        if (r == rank) {
            v = self_v;
        } else {
            const int p = r < rank ? r : r - 1;
            const uint4* theirs = reinterpret_cast<const uint4*>(
                recv + ((long long)slot * 3 + p) * slot_bytes) + base_p;
            v = ld_relaxed_sys4(theirs + i);
        }
        float t[8];
        bf16x8_to_f32(v, t);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += t[k];
    }
    return f32_to_bf16x8(acc);
}

template <bool kFromF32>
__device__ __forceinline__ void rsag_stage_impl(
    const void* in_raw, int packs, int rank, char* send, uint32_t* ctrl, long long slot_bytes,
    uint32_t* counters, int klass, uint32_t seq, uint32_t rgen, uint32_t slot, uint32_t rtag,
    int at, int stride, int q0, int q1, int c1_off) {
    const int tid = threadIdx.x;
    uint32_t* bar_s0 = counters + K_RSAG_BAR_BASE + 0 * K_CLASSES + klass;
    uint32_t* bar_s1 = counters + K_RSAG_BAR_BASE + 1 * K_CLASSES + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    // Step 1: Stage chunk 0 into send[slot] and ring Phase 1 chunk-0 doorbell (C_SEQ with RSAG_NBYTES_FLAG).
    if constexpr (kFromF32) {
        const float4* in_f32 = reinterpret_cast<const float4*>(in_raw);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int base = q * q0;
            for (int i = at; i < q0; i += stride) {
                const int pos = base + i;
                mine[pos] = f32x8_to_bf16x8(in_f32[2 * pos], in_f32[2 * pos + 1]);
            }
        }
    } else {
        const uint4* in_bf16 = reinterpret_cast<const uint4*>(in_raw);
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int q = p < rank ? p : p + 1;
            const int base = q * q0;
            for (int i = at; i < q0; i += stride) mine[base + i] = in_bf16[base + i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s0) + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, ((uint32_t)packs * 16u) | RSAG_NBYTES_FLAG);
            st_relaxed_sys(ctrl + C_RSAG_SEQ + slot, seq);
            st_relaxed_sys(ctrl + C_RSAG_GEN + slot, rgen);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }

    // Step 2: Stage chunk 1 into send[slot] and ring Phase 1 chunk-1 doorbell (overlapped with P1(0) wire).
    if constexpr (kFromF32) {
        const float4* in_f32 = reinterpret_cast<const float4*>(in_raw);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int base = c1_off + q * q1;
            for (int i = at; i < q1; i += stride) {
                const int pos = base + i;
                mine[pos] = f32x8_to_bf16x8(in_f32[2 * pos], in_f32[2 * pos + 1]);
            }
        }
    } else {
        const uint4* in_bf16 = reinterpret_cast<const uint4*>(in_raw);
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int q = p < rank ? p : p + 1;
            const int base = c1_off + q * q1;
            for (int i = at; i < q1; i += stride) mine[base + i] = in_bf16[base + i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s1) + 1u) % gridDim.x == 0u) {
            fence_sys();
            st_relaxed_sys(ctrl + C_RSAG_P1_1, rtag);
        }
    }
}

template <bool kFromF32>
__device__ __forceinline__ void rsag_wait_reduce_impl(
    const void* in_raw, uint4* out, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit,
    uint32_t seq, uint32_t rgen, uint32_t slot, uint32_t rtag, int at, int stride, int q0, int q1, int c1_off) {
    const int tid = threadIdx.x;
    uint32_t* bar_r0 = counters + K_RSAG_BAR_BASE + 2 * K_CLASSES + klass;
    uint32_t* bar_r1 = counters + K_RSAG_BAR_BASE + 3 * K_CLASSES + klass;
    uint32_t* bar_tail = counters + K_RSAG_BAR_BASE + 4 * K_CLASSES + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    // Step 3: Wait for Phase 1 chunk 0, canonically reduce own quarter S_0[rank], ring Phase 2 chunk-0 doorbell.
    rsag_wait_flags(flags, slot, 0, 0, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        const int own_base = rank * q0;
        if constexpr (kFromF32) {
            for (int i = at; i < q0; i += stride) {
                // Defer out write to Step 5 (after P2(0)) so in == out is race-free even under early peer arrival.
                mine[own_base + i] = rsag_reduce_quarter_bf16x8(
                    mine[own_base + i], rank, i, 0, recv, slot, slot_bytes);
            }
        } else {
            const uint4* in_bf16 = reinterpret_cast<const uint4*>(in_raw);
            for (int i = at; i < q0; i += stride) {
                const uint4 res = rsag_reduce_quarter_bf16x8(
                    in_bf16[own_base + i], rank, i, 0, recv, slot, slot_bytes);
                out[own_base + i] = res;
                mine[own_base + i] = res;
            }
        }
        __syncthreads();
        if (tid == 0) {
            fence_sys();
            if (gridDim.x == 1 || (arrive(bar_r0) + 1u) % gridDim.x == 0u) {
                fence_sys();
                st_relaxed_sys(ctrl + C_RSAG_P2_0, rtag);
            }
        }
    }

    // Step 4: Wait for Phase 1 chunk 1, canonically reduce own quarter S_1[rank], ring Phase 2 chunk-1 doorbell.
    rsag_wait_flags(flags, slot, 1, 0, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        const int own_base = c1_off + rank * q1;
        if constexpr (kFromF32) {
            for (int i = at; i < q1; i += stride) {
                mine[own_base + i] = rsag_reduce_quarter_bf16x8(
                    mine[own_base + i], rank, i, c1_off, recv, slot, slot_bytes);
            }
        } else {
            const uint4* in_bf16 = reinterpret_cast<const uint4*>(in_raw);
            for (int i = at; i < q1; i += stride) {
                const uint4 res = rsag_reduce_quarter_bf16x8(
                    in_bf16[own_base + i], rank, i, c1_off, recv, slot, slot_bytes);
                out[own_base + i] = res;
                mine[own_base + i] = res;
            }
        }
        __syncthreads();
        if (tid == 0) {
            fence_sys();
            if (gridDim.x == 1 || (arrive(bar_r1) + 1u) % gridDim.x == 0u) {
                fence_sys();
                st_relaxed_sys(ctrl + C_RSAG_P2_1, rtag);
            }
        }
    }

    // Step 5: Wait for Phase 2 chunk 0, gather peers' reduced quarters into out (and own quarter for f32_to_bf16).
    rsag_wait_flags(flags, slot, 0, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        if constexpr (kFromF32) {
            const int own_base = rank * q0;
            for (int i = at; i < q0; i += stride) out[own_base + i] = mine[own_base + i];
        }
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int r = p < rank ? p : p + 1;
            const uint4* theirs = reinterpret_cast<const uint4*>(
                recv + ((long long)slot * 3 + p) * slot_bytes) + (2 * q0);
            uint4* dst = out + r * q0;
            for (int i = at; i < q0; i += stride) dst[i] = ld_relaxed_sys4(theirs + i);
        }
    }

    // Step 6: Wait for Phase 2 chunk 1, gather peers' reduced quarters into out (and own quarter for f32_to_bf16).
    rsag_wait_flags(flags, slot, 1, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        if constexpr (kFromF32) {
            const int own_base = c1_off + rank * q1;
            for (int i = at; i < q1; i += stride) out[own_base + i] = mine[own_base + i];
        }
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int r = p < rank ? p : p + 1;
            const uint4* theirs = reinterpret_cast<const uint4*>(
                recv + ((long long)slot * 3 + p) * slot_bytes) + (c1_off + 2 * q1);
            uint4* dst = out + (c1_off + r * q1);
            for (int i = at; i < q1; i += stride) dst[i] = ld_relaxed_sys4(theirs + i);
        }
    }

    // Step 7: Tail arrival + advance K_RSAG_GEN and unified K_EPOCH.
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) {
            st_release_gpu(counters + K_RSAG_GEN, rgen);
            st_release_gpu(counters + K_EPOCH, seq);
        }
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(bar_tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) {
                st_release_gpu(counters + K_RSAG_GEN, rgen);
                st_release_gpu(counters + K_EPOCH, seq);
            }
        }
    }
}

template <bool kFromF32>
__device__ __forceinline__ void rsag_exec(
    const void* in_raw, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    if (world != 4 || packs < 16 || (packs & 7) != 0) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const uint32_t rtag = (rgen << 2) | slot;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int K = packs >> 3;
    const int k0 = (K + 1) >> 1;
    const int k1 = K - k0;
    const int q0 = k0 << 1;
    const int q1 = k1 << 1;
    const int c1_off = k0 << 3;

    rsag_stage_impl<kFromF32>(in_raw, packs, rank, send, ctrl, slot_bytes, counters, klass,
                              seq, rgen, slot, rtag, at, stride, q0, q1, c1_off);
    rsag_wait_reduce_impl<kFromF32>(in_raw, out, rank, recv, flags, send, ctrl, slot_bytes, counters, klass,
                                    spin_limit, seq, rgen, slot, rtag, at, stride, q0, q1, c1_off);
}

}  // namespace

// Bit-exact 1.75N 2-chunk pipelined Direct Reduce-Scatter + All-Gather for 4-node switchless rings (BF16 in/out).
// Safe when in == out. Produces 0 bit diffs vs roce_allreduce_bf16 across all BF16 inputs.
extern "C" __global__ void __launch_bounds__(512) roce_rsag_bf16(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)n_hca;
    rsag_exec<false>(in, out, packs, rank, recv, flags, send, ctrl, slot_bytes, counters, klass, spin_limit, world);
}

// Split-phase 1.75N Direct RS+AG Phase 1 (stage): stages Chunk 0 & 1 peer quarters, rings P1 doorbells, exits immediately.
extern "C" __global__ void __launch_bounds__(512) roce_rsag_bf16_stage(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)out; (void)recv; (void)flags; (void)spin_limit; (void)n_hca;
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    if (world != 4 || packs < 16 || (packs & 7) != 0) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const uint32_t rtag = (rgen << 2) | slot;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int K = packs >> 3;
    const int k0 = (K + 1) >> 1;
    const int k1 = K - k0;
    const int q0 = k0 << 1;
    const int q1 = k1 << 1;
    const int c1_off = k0 << 3;
    rsag_stage_impl<false>(in, packs, rank, send, ctrl, slot_bytes, counters, klass,
                           seq, rgen, slot, rtag, at, stride, q0, q1, c1_off);
}

// Split-phase 1.75N Direct RS+AG Phase 2 (wait + reduce + P2 broadcast + gather + advance epoch).
// Launches on Side.hi with low CTA count (e.g. 8 CTAs) so GPU compute runs concurrently on the main stream.
extern "C" __global__ void __launch_bounds__(512) roce_rsag_bf16_wait_reduce(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)n_hca;
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    if (world != 4 || packs < 16 || (packs & 7) != 0) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const uint32_t rtag = (rgen << 2) | slot;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int K = packs >> 3;
    const int k0 = (K + 1) >> 1;
    const int k1 = K - k0;
    const int q0 = k0 << 1;
    const int q1 = k1 << 1;
    const int c1_off = k0 << 3;
    rsag_wait_reduce_impl<false>(in, out, rank, recv, flags, send, ctrl, slot_bytes, counters, klass,
                                 spin_limit, seq, rgen, slot, rtag, at, stride, q0, q1, c1_off);
}

// Bit-exact 1.75N 2-chunk pipelined Direct Reduce-Scatter + All-Gather for 4-node switchless rings (FP32->BF16).
// Safe when in == out. Produces 0 bit diffs vs roce_allreduce_f32_to_bf16 across all FP32 inputs.
extern "C" __global__ void __launch_bounds__(512) roce_rsag_f32_to_bf16(
    const float4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)n_hca;
    rsag_exec<true>(in, out, packs, rank, recv, flags, send, ctrl, slot_bytes, counters, klass, spin_limit, world);
}

// ============================================================================
// Spin-hiding fused RoCE-allreduce + static-tap conv + AttnRes mix (r == 1, C == 4608, nb <= 8).
// Stages 9 KiB BF16 & rings CX7 doorbell immediately, preloads b.blocks[0..nb-1] + computes their
// exact 24-warp mix_cl_c4608_v2 ss/dot reductions during RDMA flight, then reduces + convs + blends
// in ~1.5 us post-flag with 0 B spills and 0 bit diffs vs separate roce_allreduce_bf16 + conv + mix_cl_c4608_v2.
// Dynamic SMEM: 77,616 B (must call allowDynamicShared(77616) before any graph capture).
// ============================================================================
struct RoceConvMixArgs {
    const uint4* ar_in;        // b.ao or b.moe (9216 B, 576 uint4 packs)
    uint16_t* blocks_base;     // b.blocks (nb_before blocks at stride 4608 bf16)
    uint16_t* bx;              // b.x (conv base for mode 1 when !boundary, boundary copy src, conv out for mode 2)
    float* resid;              // b.resid (conv out for mode 1, conv in for mode 2)
    float* conv_state;         // cv[2] or cv[3] slot-0 base (stride 3 * 4608 fp32)
    const uint16_t* conv_w;    // l.attn_conv or l.mlp_conv ([4608][4] bf16)
    float* conv_hist;          // optional decode hist[4608] fp32 (nullptr = none)
    const int4* conv_segs;     // conv_segs[0].z = state slot (nullptr = slot 0)
    const float* mix_query;    // [NQ][4608] fp32
    const uint16_t* mix_norm0; // norm[0] [4608] bf16
    const uint16_t* mix_norm1; // norm[1] [4608] bf16 (NQ == 3)
    const uint16_t* mix_norm2; // norm[2] [4608] bf16 (NQ == 3)
    uint16_t* mix_out;         // b.normed ([NQ][4608] bf16)
    int nb_before;             // completed blocks before optional boundary copy (0..8)
    int boundary;              // 1 = copy bx -> blocks_base[nb_before], conv base = 0, nb_eff = nb_before + 1 (mode 1)
    int mode;                  // 1 = attn_conv (resid = base + bfr(y)), 2 = mlp_conv (bx = bf16(resid + bfr(y)))
    float eps;                 // final RMSNorm eps (block rr uses 1e-6f matching tf_ink2_mix_cl_c4608_v2)
};

namespace {

__device__ __forceinline__ float cm_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ uint16_t cm_tobf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float cm_bf(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float cm_bfr(float f) {
    return cm_bf(cm_tobf(f));
}

template <int NQ>
__device__ __forceinline__ void roce_ar_conv_mix_impl(
    const RoceConvMixArgs cm, int rank, char* recv, char* flags, char* send, uint32_t* ctrl,
    long long slot_bytes, uint32_t* counters, uint32_t spin_limit, int n_hca, int world) {
    constexpr int kC = 4608;
    constexpr int kPacks = 576;  // 4608 * 2 / 16
    extern __shared__ uint8_t dyn_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(dyn_smem);                    // [8][576] = 73,728 B
    float* p_all = reinterpret_cast<float*>(dyn_smem + 73728);            // [9*4][24] = 3,456 B
    float* p_s   = reinterpret_cast<float*>(dyn_smem + 73728 + 3456);     // [3][24]   = 288 B
    float* wts_r = reinterpret_cast<float*>(dyn_smem + 73728 + 3744);     // [3][9]    = 108 B
    float* rr_s  = reinterpret_cast<float*>(dyn_smem + 73728 + 3852);     // [9]       = 36 B (total 77,616 B)

    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;

    // Map 768 threads identically to 8-CTA x 96-thread mix_cl_c4608_v2:
    // grp = 0..7, ltid = 0..95, act = (ltid < 72), pack_idx = grp*72 + ltid (0..575), w_global = tid >> 5 (0..23).
    const int grp = tid / 96;
    const int ltid = tid - grp * 96;
    const bool act = ltid < 72;
    const int pack_idx = grp * 72 + ltid;
    const int c0 = pack_idx * 8;
    const int w_global = tid >> 5;
    const int lane = tid & 31;

    // 1. Immediately stage 9 KiB BF16 into send[slot] and ring CX7 doorbell so RDMA flight begins ASAP.
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
    uint4 self_v = make_uint4(0u, 0u, 0u, 0u);
    if (act) {
        self_v = cm.ar_in[pack_idx];
        mine[pack_idx] = self_v;
    }
    __syncthreads();
    if (tid == 0) {
        st_relaxed_sys(ctrl + C_NBYTES + slot, static_cast<uint32_t>(kPacks * 16));
        fence_sys();
        st_relaxed_sys(ctrl + C_SEQ, seq);
    }

    // 2. DURING RDMA FLIGHT: boundary copy + preload b.blocks[0..nb_eff-1] into SMEM + 24-warp ss/dot reductions.
    const int nb_eff = cm.nb_before + (cm.boundary ? 1 : 0);
    uint4 bx_u = make_uint4(0u, 0u, 0u, 0u);
    if (act && cm.boundary) {
        bx_u = *reinterpret_cast<const uint4*>(cm.bx + c0);
        *reinterpret_cast<uint4*>(cm.blocks_base + static_cast<size_t>(cm.nb_before) * kC + c0) = bx_u;
    }

    for (int j = 0; j < nb_eff; ++j) {
        float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (act) {
            const uint4 u = (cm.boundary && j == cm.nb_before)
                                ? bx_u
                                : *reinterpret_cast<const uint4*>(cm.blocks_base + static_cast<size_t>(j) * kC + c0);
            sx_u4[j * kPacks + pack_idx] = u;
            bf16x8_to_f32(u, x);
        }
        float ss = 0.0f;
        if (act) {
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = fmaf(x[k], x[k], ss);
        }
        ss = cm_warp_sum(ss);
        if (lane == 0) p_all[(j * 4 + 0) * 24 + w_global] = ss;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d = 0.0f;
            if (act) {
                const float4* qp = reinterpret_cast<const float4*>(cm.mix_query + static_cast<size_t>(q) * kC + c0);
                const float4 q0 = __ldg(qp);
                const float4 q1 = __ldg(qp + 1);
                d = fmaf(q0.x, x[0], d); d = fmaf(q0.y, x[1], d);
                d = fmaf(q0.z, x[2], d); d = fmaf(q0.w, x[3], d);
                d = fmaf(q1.x, x[4], d); d = fmaf(q1.y, x[5], d);
                d = fmaf(q1.z, x[6], d); d = fmaf(q1.w, x[7], d);
            }
            d = cm_warp_sum(d);
            if (lane == 0) p_all[(j * 4 + 1 + q) * 24 + w_global] = d;
        }
    }
    __syncthreads();
    if (w_global < nb_eff) {
        const int j = w_global;
        const float ss = cm_warp_sum(lane < 24 ? p_all[(j * 4 + 0) * 24 + lane] : 0.0f);
        const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 4608.0f), 1e-6f));
        if (lane == 0) rr_s[j] = r;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float d = cm_warp_sum(lane < 24 ? p_all[(j * 4 + 1 + q) * 24 + lane] : 0.0f);
            if (lane == 0) wts_r[q * 9 + j] = __fmul_rn(__fmul_rn(d, r), rsqrtf(4608.0f));
        }
    }

    // 3. Acquire every peer/stripe RDMA flag (exact protocol + timeout/K_POISON handling).
    const int peers = world - 1;
    const int eff_stripes = (n_hca > 1 && kPacks <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < peers * eff_stripes) {
        const int p = tid / eff_stripes, h = tid - p * eff_stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(
            flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, static_cast<uint32_t>(h));
                st_relaxed_sys(ctrl + C_PEER, static_cast<uint32_t>(p < rank ? p : p + 1));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;  // never write outputs or advance K_EPOCH on K_POISON

    // 4. Post-flag critical path: canonical RoCE BF16 reduce -> exact static-tap conv -> partial mix_cl_v2.
    float part_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (act) {
        const uint4 red_u = reduce_bf16x8(self_v, rank, world, pack_idx, recv, slot, slot_bytes);
        float cx[8];
        bf16x8_to_f32(red_u, cx);
        if (cm.conv_hist) {
            *reinterpret_cast<float4*>(cm.conv_hist + c0) = make_float4(cx[0], cx[1], cx[2], cx[3]);
            *reinterpret_cast<float4*>(cm.conv_hist + c0 + 4) = make_float4(cx[4], cx[5], cx[6], cx[7]);
        }
        const int state_slot = cm.conv_segs ? cm.conv_segs[0].z : 0;
        float* st = cm.conv_state + static_cast<size_t>(state_slot) * (3 * kC);
        const float4 s0a = *reinterpret_cast<const float4*>(st + c0);
        const float4 s0b = *reinterpret_cast<const float4*>(st + c0 + 4);
        const float4 s1a = *reinterpret_cast<const float4*>(st + kC + c0);
        const float4 s1b = *reinterpret_cast<const float4*>(st + kC + c0 + 4);
        const float4 s2a = *reinterpret_cast<const float4*>(st + 2 * kC + c0);
        const float4 s2b = *reinterpret_cast<const float4*>(st + 2 * kC + c0 + 4);
        // Shift state: [0] <- h1, [1] <- h2, [2] <- cx
        *reinterpret_cast<float4*>(st + c0) = s1a;
        *reinterpret_cast<float4*>(st + c0 + 4) = s1b;
        *reinterpret_cast<float4*>(st + kC + c0) = s2a;
        *reinterpret_cast<float4*>(st + kC + c0 + 4) = s2b;
        *reinterpret_cast<float4*>(st + 2 * kC + c0) = make_float4(cx[0], cx[1], cx[2], cx[3]);
        *reinterpret_cast<float4*>(st + 2 * kC + c0 + 4) = make_float4(cx[4], cx[5], cx[6], cx[7]);

        const float h0[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
        const float h1[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};
        const float h2[8] = {s2a.x, s2a.y, s2a.z, s2a.w, s2b.x, s2b.y, s2b.z, s2b.w};

        const uint4* wp = reinterpret_cast<const uint4*>(cm.conv_w + static_cast<size_t>(c0) * 4);
        float yr[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 wu = __ldg(wp + k);
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
            const int i0 = 2 * k, i1 = 2 * k + 1;
            float v0 = __fadd_rn(__fmul_rn(p0.x, h0[i0]), __fmul_rn(p0.y, h1[i0]));
            v0 = __fadd_rn(v0, __fmul_rn(p1.x, h2[i0]));
            v0 = __fadd_rn(v0, __fmul_rn(p1.y, cx[i0]));
            yr[i0] = cm_bfr(__fdiv_rn(__fadd_rn(v0, cx[i0]), 2.2360679774997896f));
            float v1 = __fadd_rn(__fmul_rn(p2.x, h0[i1]), __fmul_rn(p2.y, h1[i1]));
            v1 = __fadd_rn(v1, __fmul_rn(p3.x, h2[i1]));
            v1 = __fadd_rn(v1, __fmul_rn(p3.y, cx[i1]));
            yr[i1] = cm_bfr(__fdiv_rn(__fadd_rn(v1, cx[i1]), 2.2360679774997896f));
        }

        if (cm.mode == 1) {
            if (cm.boundary) {
#pragma unroll
                for (int k = 0; k < 8; ++k) part_f[k] = __fadd_rn(0.0f, yr[k]);
            } else {
                float bv[8];
                bf16x8_to_f32(*reinterpret_cast<const uint4*>(cm.bx + c0), bv);
#pragma unroll
                for (int k = 0; k < 8; ++k) part_f[k] = __fadd_rn(bv[k], yr[k]);
            }
            *reinterpret_cast<float4*>(cm.resid + c0) = make_float4(part_f[0], part_f[1], part_f[2], part_f[3]);
            *reinterpret_cast<float4*>(cm.resid + c0 + 4) = make_float4(part_f[4], part_f[5], part_f[6], part_f[7]);
        } else {
            const float4 ra = *reinterpret_cast<const float4*>(cm.resid + c0);
            const float4 rb = *reinterpret_cast<const float4*>(cm.resid + c0 + 4);
            const float rv[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
            float sum_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) sum_v[k] = __fadd_rn(rv[k], yr[k]);
            const uint4 out_u = f32_to_bf16x8(sum_v);
            *reinterpret_cast<uint4*>(cm.bx + c0) = out_u;
            bf16x8_to_f32(out_u, part_f);  // exact BF16 round-trip matching mix_cl_c4608_v2 partial_bf16=1
        }
    }

    // 5. Partial (j = nb_eff) ss + dot(q, partial), softmax, blend from SMEM sx_u4 + part_f, RMSNorm -> mix_out.
    {
        float ss = 0.0f;
        if (act) {
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = fmaf(part_f[k], part_f[k], ss);
        }
        ss = cm_warp_sum(ss);
        if (lane == 0) p_all[(nb_eff * 4 + 0) * 24 + w_global] = ss;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d = 0.0f;
            if (act) {
                const float4* qp = reinterpret_cast<const float4*>(cm.mix_query + static_cast<size_t>(q) * kC + c0);
                const float4 q0 = __ldg(qp);
                const float4 q1 = __ldg(qp + 1);
                d = fmaf(q0.x, part_f[0], d); d = fmaf(q0.y, part_f[1], d);
                d = fmaf(q0.z, part_f[2], d); d = fmaf(q0.w, part_f[3], d);
                d = fmaf(q1.x, part_f[4], d); d = fmaf(q1.y, part_f[5], d);
                d = fmaf(q1.z, part_f[6], d); d = fmaf(q1.w, part_f[7], d);
            }
            d = cm_warp_sum(d);
            if (lane == 0) p_all[(nb_eff * 4 + 1 + q) * 24 + w_global] = d;
        }
    }
    __syncthreads();
    if (w_global == 0) {
        const float ss = cm_warp_sum(lane < 24 ? p_all[(nb_eff * 4 + 0) * 24 + lane] : 0.0f);
        const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 4608.0f), 1e-6f));
        if (lane == 0) rr_s[nb_eff] = r;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float d = cm_warp_sum(lane < 24 ? p_all[(nb_eff * 4 + 1 + q) * 24 + lane] : 0.0f);
            if (lane == 0) wts_r[q * 9 + nb_eff] = __fmul_rn(__fmul_rn(d, r), rsqrtf(4608.0f));
        }
        __syncwarp();
        if (lane < NQ) {
            const int n_tot = nb_eff + 1;
            float* l = wts_r + lane * 9;
            float m = -INFINITY, tt = 0.0f;
            for (int j = 0; j < n_tot; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n_tot; ++j) tt = __fadd_rn(tt, expf(__fsub_rn(l[j], m)));
            for (int j = 0; j < n_tot; ++j) l[j] = __fmul_rn(__fdiv_rn(expf(__fsub_rn(l[j], m)), tt), rr_s[j]);
        }
    }
    __syncthreads();

    const uint16_t* norms[3] = {cm.mix_norm0, cm.mix_norm1, cm.mix_norm2};
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float h[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (act) {
            for (int j = 0; j < nb_eff; ++j) {
                float x[8];
                bf16x8_to_f32(sx_u4[j * kPacks + pack_idx], x);
                const float wt = wts_r[q * 9 + j];
#pragma unroll
                for (int k = 0; k < 8; ++k) h[k] = fmaf(wt, x[k], h[k]);
            }
            const float wt = wts_r[q * 9 + nb_eff];
#pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = fmaf(wt, part_f[k], h[k]);
        }
        float s = 0.0f;
        if (act) {
#pragma unroll
            for (int k = 0; k < 8; ++k) s = fmaf(h[k], h[k], s);
        }
        s = cm_warp_sum(s);
        if (lane == 0) p_s[q * 24 + w_global] = s;
        __syncthreads();
        const float stot = cm_warp_sum(lane < 24 ? p_s[q * 24 + lane] : 0.0f);
        if (act) {
            const float r = rsqrtf(__fadd_rn(__fdiv_rn(stot, 4608.0f), cm.eps));
            const uint4 nu = __ldg(reinterpret_cast<const uint4*>(norms[q] + c0));
            float nv[8];
            bf16x8_to_f32(nu, nv);
            float ov[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = __fmul_rn(nv[k], __fmul_rn(h[k], r));
            *reinterpret_cast<uint4*>(cm.mix_out + static_cast<size_t>(q) * kC + c0) = f32_to_bf16x8(ov);
        }
    }

    // 6. Single-CTA epoch advance (only if no error occurred).
    __syncthreads();
    if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(768, 1) roce_ar_conv_mix_c4608_nq1(
    const RoceConvMixArgs cm, int rank, char* recv, char* flags, char* send, uint32_t* ctrl,
    long long slot_bytes, uint32_t* counters, uint32_t spin_limit, int n_hca, int world) {
    roce_ar_conv_mix_impl<1>(cm, rank, recv, flags, send, ctrl, slot_bytes, counters, spin_limit, n_hca, world);
}

extern "C" __global__ void __launch_bounds__(768, 1) roce_ar_conv_mix_c4608_nq3(
    const RoceConvMixArgs cm, int rank, char* recv, char* flags, char* send, uint32_t* ctrl,
    long long slot_bytes, uint32_t* counters, uint32_t spin_limit, int n_hca, int world) {
    roce_ar_conv_mix_impl<3>(cm, rank, recv, flags, send, ctrl, slot_bytes, counters, spin_limit, n_hca, world);
}

// ============================================================================
// Multi-row spin-hiding fused RoCE-allreduce + static-tap conv + AttnRes mix (r = 2..8, C == 4608, nb <= 8).
// Launches 1 CTA (768t, 77,616 B dyn SMEM) PER ROW (gridDim.x = n_rows <= 8) so BOTH multi-stream B=2..8 decode
// AND single-stream DSpark verify windows (r=5..8, n_segs=1) parallelize 100% across `n_rows` SMs:
// - Each CTA `r = blockIdx.x` stages row `r` into send[slot] and preloads conv_state[slot] (if local_t < 3)
//   BEFORE arriving at reset-on-last atom.acq_rel.gpu `K_MR_STAGE`; last-arriving CTA resets `K_MR_STAGE`,
//   releases `K_MR_STATE_EPOCH = seq` (guaranteeing WAR safety on conv_state for multi-row segments), and rings
//   the CX7 doorbell.
// - During RDMA flight: every CTA copies its own boundary row (if any) and preloads its own row's blocks + 24-warp
//   ss/dot into SMEM in parallel across all `n_rows` SMs.
// - Uses dynamic eff_stripes = (n_hca > 1 && total_packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca so r=2..3
//   takes single-stripe and r=4..8 takes dual-stripe, matching roce.zig post().
// - Post-flag: each CTA reduces its own row `r` (plus up to 3 preceding in-segment rows from L2-cached ar_in+recv
//   for non-recurrent causal depthwise conv), computes conv + residual + mix in parallel, and only the segment's
//   last row (`local_t == seg_cnt - 1`) writes updated `conv_state` after acquiring `K_MR_STATE_EPOCH == seq`.
// - 0-ULP bit-exact vs separate roce_allreduce_bf16 + tf_ink2_conv + tf_ink2_mix_cl_c4608_v2, 0 B spills.
// - Last-arriving CTA resets counters[K_MR_TAIL] and advances K_EPOCH iff C_ERROR == 0 && K_POISON == 0.
// ============================================================================
struct RoceConvMixMrArgs {
    const uint4* ar_in;        // b.ao or b.moe ([n_rows][4608] bf16)
    uint16_t* blocks_base;     // b.blocks ([nb][n_rows][4608] bf16)
    uint16_t* bx;              // b.x ([n_rows][4608] bf16)
    float* resid;              // b.resid ([n_rows][4608] fp32)
    float* conv_state;         // cv[2] or cv[3] slot-0 base (stride 3 * 4608 fp32)
    const uint16_t* conv_w;    // l.attn_conv or l.mlp_conv ([4608][4] bf16)
    float* conv_hist;          // optional decode hist ([n_rows][4608] fp32, nullptr = none)
    const int4* conv_segs;     // conv_segs[0..n_segs-1] = {row0, count, state_slot, 0} (nullptr -> {0, n_rows, 0, 0})
    const float* mix_query;    // [NQ][4608] fp32
    const uint16_t* mix_norm0; // norm[0] [4608] bf16
    const uint16_t* mix_norm1; // norm[1] [4608] bf16 (NQ == 3)
    const uint16_t* mix_norm2; // norm[2] [4608] bf16 (NQ == 3)
    uint16_t* mix_out;         // b.normed ([NQ][n_rows][4608] bf16)
    int nb_before;             // completed blocks before optional boundary copy (0..8)
    int boundary;              // 1 = copy bx -> blocks_base[nb_before], conv base = 0, nb_eff = nb_before + 1 (mode 1)
    int mode;                  // 1 = attn_conv, 2 = mlp_conv
    float eps;                 // final RMSNorm eps
    int n_rows;                // total rows in call (2..8), equals gridDim.x
    int n_segs;                // number of segments in conv_segs (1..8)
};

namespace {

template <int NQ>
__device__ __forceinline__ void roce_ar_conv_mix_mr_impl(
    const RoceConvMixMrArgs cm, int rank, char* recv, char* flags, char* send, uint32_t* ctrl,
    long long slot_bytes, uint32_t* counters, uint32_t spin_limit, int n_hca, int world) {
    constexpr int kC = 4608;
    constexpr int kPacks = 576;  // 4608 * 2 / 16
    extern __shared__ uint8_t dyn_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(dyn_smem);                    // [8][576] = 73,728 B
    float* p_all = reinterpret_cast<float*>(dyn_smem + 73728);            // [9*4][24] = 3,456 B
    float* p_s   = reinterpret_cast<float*>(dyn_smem + 73728 + 3456);     // [3][24]   = 288 B
    float* wts_r = reinterpret_cast<float*>(dyn_smem + 73728 + 3744);     // [3][9]    = 108 B
    float* rr_s  = reinterpret_cast<float*>(dyn_smem + 73728 + 3852);     // [9]       = 36 B (total 77,616 B)

    // 16 B static SMEM (CTA-uniform metadata): [0]=blk_abort, [1]=local_t, [2]=seg_cnt, [3]=state_slot.
    __shared__ int blk_meta[4];
    const int tid = threadIdx.x;
    const int n_rows = cm.n_rows;
    const int r = static_cast<int>(blockIdx.x);
    if (tid == 0) {
        const int poisoned = (ld_relaxed_gpu(counters + K_POISON) != 0u) ? 1 : 0;
        blk_meta[0] = poisoned;
        if (!poisoned) {
            int row0 = 0, seg_cnt = n_rows, state_slot = 0;
            if (cm.conv_segs) {
                const int ns = cm.n_segs > 0 ? cm.n_segs : 1;
                for (int s = 0; s < ns; ++s) {
                    const int4 sg = cm.conv_segs[s];
                    if (r >= sg.x && r < sg.x + sg.y) {
                        row0 = sg.x;
                        seg_cnt = sg.y;
                        state_slot = sg.z;
                        break;
                    }
                }
            }
            blk_meta[1] = r - row0;
            blk_meta[2] = seg_cnt;
            blk_meta[3] = state_slot;
        }
    }
    __syncthreads();
    if (blk_meta[0] != 0) return;

    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int total_packs = n_rows * kPacks;

    const int grp = tid / 96;
    const int ltid = tid - grp * 96;
    const bool act = ltid < 72;
    const int pack_idx = grp * 72 + ltid;
    const int c0 = pack_idx * 8;
    const int w_global = tid >> 5;
    const int lane = tid & 31;

    // 1. Stage this CTA's row `r` into send[slot] AND preload conv_state (if local_t < 3) BEFORE K_MR_STAGE
    //    so all readers finish reading conv_state before the segment-last CTA can ever overwrite it.
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
    const int p_idx = r * kPacks + pack_idx;
    uint4 self_v = make_uint4(0u, 0u, 0u, 0u);
    float4 st0a = make_float4(0.f, 0.f, 0.f, 0.f), st0b = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 st1a = make_float4(0.f, 0.f, 0.f, 0.f), st1b = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 st2a = make_float4(0.f, 0.f, 0.f, 0.f), st2b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act) {
        self_v = cm.ar_in[p_idx];
        mine[p_idx] = self_v;
        const int local_t = blk_meta[1];
        if (local_t < 3) {
            const float* st = cm.conv_state + static_cast<size_t>(blk_meta[3]) * (3 * kC);
            if (local_t == 0) {
                st0a = *reinterpret_cast<const float4*>(st + c0);
                st0b = *reinterpret_cast<const float4*>(st + c0 + 4);
            }
            if (local_t <= 1) {
                st1a = *reinterpret_cast<const float4*>(st + kC + c0);
                st1b = *reinterpret_cast<const float4*>(st + kC + c0 + 4);
            }
            st2a = *reinterpret_cast<const float4*>(st + 2 * kC + c0);
            st2b = *reinterpret_cast<const float4*>(st + 2 * kC + c0 + 4);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1) {
            st_release_gpu(counters + K_MR_STATE_EPOCH, seq);
            st_relaxed_sys(ctrl + C_NBYTES + slot, static_cast<uint32_t>(total_packs * 16));
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if (arrive_acq_rel_gpu(counters + K_MR_STAGE) + 1u == gridDim.x) {
                st_relaxed_gpu(counters + K_MR_STAGE, 0u);
                st_release_gpu(counters + K_MR_STATE_EPOCH, seq);
                st_relaxed_sys(ctrl + C_NBYTES + slot, static_cast<uint32_t>(total_packs * 16));
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }

    // 2. DURING RDMA FLIGHT: boundary copy for row `r` + preload row `r`'s blocks & 24-warp ss/dot into SMEM.
    const int nb_eff = cm.nb_before + (cm.boundary ? 1 : 0);
    const size_t row_off = static_cast<size_t>(r) * kC + c0;
    if (act && cm.boundary) {
        const uint4 bx_u = *reinterpret_cast<const uint4*>(cm.bx + row_off);
        *reinterpret_cast<uint4*>(cm.blocks_base + (static_cast<size_t>(cm.nb_before) * n_rows + r) * kC + c0) = bx_u;
        sx_u4[cm.nb_before * kPacks + pack_idx] = bx_u;
    }

    for (int j = 0; j < nb_eff; ++j) {
        float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (act) {
            const uint4 u = (cm.boundary && j == cm.nb_before)
                                ? sx_u4[j * kPacks + pack_idx]
                                : *reinterpret_cast<const uint4*>(
                                      cm.blocks_base + (static_cast<size_t>(j) * n_rows + r) * kC + c0);
            if (!(cm.boundary && j == cm.nb_before)) sx_u4[j * kPacks + pack_idx] = u;
            bf16x8_to_f32(u, x);
        }
        float ss = 0.0f;
        if (act) {
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = fmaf(x[k], x[k], ss);
        }
        ss = cm_warp_sum(ss);
        if (lane == 0) p_all[(j * 4 + 0) * 24 + w_global] = ss;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d = 0.0f;
            if (act) {
                const float4* qp = reinterpret_cast<const float4*>(cm.mix_query + static_cast<size_t>(q) * kC + c0);
                const float4 q0 = __ldg(qp);
                const float4 q1 = __ldg(qp + 1);
                d = fmaf(q0.x, x[0], d); d = fmaf(q0.y, x[1], d);
                d = fmaf(q0.z, x[2], d); d = fmaf(q0.w, x[3], d);
                d = fmaf(q1.x, x[4], d); d = fmaf(q1.y, x[5], d);
                d = fmaf(q1.z, x[6], d); d = fmaf(q1.w, x[7], d);
            }
            d = cm_warp_sum(d);
            if (lane == 0) p_all[(j * 4 + 1 + q) * 24 + w_global] = d;
        }
    }
    __syncthreads();
    if (w_global < nb_eff) {
        const int j = w_global;
        const float ss = cm_warp_sum(lane < 24 ? p_all[(j * 4 + 0) * 24 + lane] : 0.0f);
        const float r_inv = rsqrtf(__fadd_rn(__fdiv_rn(ss, 4608.0f), 1e-6f));
        if (lane == 0) rr_s[j] = r_inv;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float d = cm_warp_sum(lane < 24 ? p_all[(j * 4 + 1 + q) * 24 + lane] : 0.0f);
            if (lane == 0) wts_r[q * 9 + j] = __fmul_rn(__fmul_rn(d, r_inv), rsqrtf(4608.0f));
        }
    }

    // 3. Acquire every peer/stripe RDMA flag with a strictly CTA-uniform poison/timeout decision:
    //    thread 0 polls all peer/stripe flags and K_POISON (plus the bounded K_MR_STATE_EPOCH WAR guard
    //    for multi-row segments), writes the single agreed status into `__shared__ int blk_abort`, then
    //    `__syncthreads()`, so every thread in the CTA branches identically across all subsequent barriers.
    if (tid == 0) {
        const int peers = world - 1;
        const int eff_stripes = (n_hca > 1 && total_packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
        const int total_flags = peers * eff_stripes;
        int abort_flag = 0;
        for (int idx = 0; idx < total_flags; ++idx) {
            const int p = idx / eff_stripes;
            const int h = idx - p * eff_stripes;
            const uint32_t* flag = reinterpret_cast<const uint32_t*>(
                flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
            uint32_t polls = 0;
            while (ld_acquire_sys(flag) != seq) {
                if (ld_relaxed_gpu(counters + K_POISON) != 0u) {
                    abort_flag = 1;
                    break;
                }
                if (++polls >= spin_limit) {
                    const uint32_t err_tag = error_tag_u32(seq);
                    st_relaxed_sys(ctrl + C_HCA, static_cast<uint32_t>(h));
                    st_relaxed_sys(ctrl + C_PEER, static_cast<uint32_t>(p < rank ? p : p + 1));
                    st_relaxed_sys(ctrl + C_ERROR, err_tag);
                    st_release_gpu(counters + K_POISON, err_tag);
                    abort_flag = 1;
                    break;
                }
            }
            if (abort_flag) break;
        }
        if (!abort_flag && ld_acquire_gpu(counters + K_POISON) != 0u) {
            abort_flag = 1;
        }
        // WAR guard for multi-row segments: ensure every CTA in this launch completed pre-stage conv_state reads,
        // bounded by spin_limit + K_POISON so a stalled or poisoned launch can never hang.
        const int seg_cnt_s = blk_meta[2];
        if (!abort_flag && blk_meta[1] == seg_cnt_s - 1 && seg_cnt_s > 1) {
            uint32_t polls = 0;
            while (ld_acquire_gpu(counters + K_MR_STATE_EPOCH) != seq) {
                if (ld_relaxed_gpu(counters + K_POISON) != 0u) {
                    abort_flag = 1;
                    break;
                }
                if (++polls >= spin_limit) {
                    const uint32_t err_tag = error_tag_u32(seq);
                    st_relaxed_sys(ctrl + C_ERROR, err_tag);
                    st_release_gpu(counters + K_POISON, err_tag);
                    abort_flag = 1;
                    break;
                }
            }
        }
        blk_meta[0] = abort_flag;
    }
    __syncthreads();

    // 4. Post-flag parallel per-row conv + mix (CTA-uniform branch on blk_meta[0]; skips writes on abort
    //    while still reaching the tail barrier identically across all warps).
    if (blk_meta[0] == 0) {
        float part_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (act) {
            const int local_t = blk_meta[1];
            const bool is_seg_last = (local_t == blk_meta[2] - 1);
            float* st = cm.conv_state + static_cast<size_t>(blk_meta[3]) * (3 * kC);
            const auto reduce_row = [&](int rr, float (&out)[8]) {
                const int rp = rr * kPacks + pack_idx;
                const uint4 ov = (rr == r) ? self_v : cm.ar_in[rp];
                const uint4 ru = reduce_bf16x8(ov, rank, world, rp, recv, slot, slot_bytes);
                bf16x8_to_f32(ru, out);
            };
            float cx[8], h0[8], h1[8], h2[8];
            reduce_row(r, cx);
            if (cm.conv_hist) {
                *reinterpret_cast<float4*>(cm.conv_hist + row_off) = make_float4(cx[0], cx[1], cx[2], cx[3]);
                *reinterpret_cast<float4*>(cm.conv_hist + row_off + 4) = make_float4(cx[4], cx[5], cx[6], cx[7]);
            }
            const auto unpack_f4 = [](float4 a, float4 b, float (&out)[8]) {
                out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
                out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
            };
            if (local_t >= 1) reduce_row(r - 1, h2); else unpack_f4(st2a, st2b, h2);
            if (local_t >= 2) reduce_row(r - 2, h1); else if (local_t == 1) unpack_f4(st2a, st2b, h1); else unpack_f4(st1a, st1b, h1);
            if (local_t >= 3) reduce_row(r - 3, h0); else if (local_t == 2) unpack_f4(st2a, st2b, h0); else if (local_t == 1) unpack_f4(st1a, st1b, h0); else unpack_f4(st0a, st0b, h0);

            if (is_seg_last) {
                *reinterpret_cast<float4*>(st + c0) = make_float4(h1[0], h1[1], h1[2], h1[3]);
                *reinterpret_cast<float4*>(st + c0 + 4) = make_float4(h1[4], h1[5], h1[6], h1[7]);
                *reinterpret_cast<float4*>(st + kC + c0) = make_float4(h2[0], h2[1], h2[2], h2[3]);
                *reinterpret_cast<float4*>(st + kC + c0 + 4) = make_float4(h2[4], h2[5], h2[6], h2[7]);
                *reinterpret_cast<float4*>(st + 2 * kC + c0) = make_float4(cx[0], cx[1], cx[2], cx[3]);
                *reinterpret_cast<float4*>(st + 2 * kC + c0 + 4) = make_float4(cx[4], cx[5], cx[6], cx[7]);
            }

            const uint4* wp = reinterpret_cast<const uint4*>(cm.conv_w + static_cast<size_t>(c0) * 4);
            float yr[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 wu = __ldg(wp + k);
                const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
                const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
                const int i0 = 2 * k, i1 = 2 * k + 1;
                float v0 = __fadd_rn(__fmul_rn(p0.x, h0[i0]), __fmul_rn(p0.y, h1[i0]));
                v0 = __fadd_rn(v0, __fmul_rn(p1.x, h2[i0]));
                v0 = __fadd_rn(v0, __fmul_rn(p1.y, cx[i0]));
                yr[i0] = cm_bfr(__fdiv_rn(__fadd_rn(v0, cx[i0]), 2.2360679774997896f));
                float v1 = __fadd_rn(__fmul_rn(p2.x, h0[i1]), __fmul_rn(p2.y, h1[i1]));
                v1 = __fadd_rn(v1, __fmul_rn(p3.x, h2[i1]));
                v1 = __fadd_rn(v1, __fmul_rn(p3.y, cx[i1]));
                yr[i1] = cm_bfr(__fdiv_rn(__fadd_rn(v1, cx[i1]), 2.2360679774997896f));
            }

            if (cm.mode == 1) {
                if (cm.boundary) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) part_f[k] = __fadd_rn(0.0f, yr[k]);
                } else {
                    float bv[8];
                    bf16x8_to_f32(*reinterpret_cast<const uint4*>(cm.bx + row_off), bv);
#pragma unroll
                    for (int k = 0; k < 8; ++k) part_f[k] = __fadd_rn(bv[k], yr[k]);
                }
                *reinterpret_cast<float4*>(cm.resid + row_off) = make_float4(part_f[0], part_f[1], part_f[2], part_f[3]);
                *reinterpret_cast<float4*>(cm.resid + row_off + 4) = make_float4(part_f[4], part_f[5], part_f[6], part_f[7]);
            } else {
                const float4 ra = *reinterpret_cast<const float4*>(cm.resid + row_off);
                const float4 rb = *reinterpret_cast<const float4*>(cm.resid + row_off + 4);
                const float rv[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
                float sum_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) sum_v[k] = __fadd_rn(rv[k], yr[k]);
                const uint4 out_u = f32_to_bf16x8(sum_v);
                *reinterpret_cast<uint4*>(cm.bx + row_off) = out_u;
                bf16x8_to_f32(out_u, part_f);
            }
        }

        {
            float ss = 0.0f;
            if (act) {
#pragma unroll
                for (int k = 0; k < 8; ++k) ss = fmaf(part_f[k], part_f[k], ss);
            }
            ss = cm_warp_sum(ss);
            if (lane == 0) p_all[(nb_eff * 4 + 0) * 24 + w_global] = ss;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float d = 0.0f;
                if (act) {
                    const float4* qp = reinterpret_cast<const float4*>(cm.mix_query + static_cast<size_t>(q) * kC + c0);
                    const float4 q0 = __ldg(qp);
                    const float4 q1 = __ldg(qp + 1);
                    d = fmaf(q0.x, part_f[0], d); d = fmaf(q0.y, part_f[1], d);
                    d = fmaf(q0.z, part_f[2], d); d = fmaf(q0.w, part_f[3], d);
                    d = fmaf(q1.x, part_f[4], d); d = fmaf(q1.y, part_f[5], d);
                    d = fmaf(q1.z, part_f[6], d); d = fmaf(q1.w, part_f[7], d);
                }
                d = cm_warp_sum(d);
                if (lane == 0) p_all[(nb_eff * 4 + 1 + q) * 24 + w_global] = d;
            }
        }
        __syncthreads();
        if (w_global == 0) {
            const float ss = cm_warp_sum(lane < 24 ? p_all[(nb_eff * 4 + 0) * 24 + lane] : 0.0f);
            const float r_inv = rsqrtf(__fadd_rn(__fdiv_rn(ss, 4608.0f), 1e-6f));
            if (lane == 0) rr_s[nb_eff] = r_inv;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float d = cm_warp_sum(lane < 24 ? p_all[(nb_eff * 4 + 1 + q) * 24 + lane] : 0.0f);
                if (lane == 0) wts_r[q * 9 + nb_eff] = __fmul_rn(__fmul_rn(d, r_inv), rsqrtf(4608.0f));
            }
            __syncwarp();
            if (lane < NQ) {
                const int n_tot = nb_eff + 1;
                float* l = wts_r + lane * 9;
                float m = -INFINITY, tt = 0.0f;
                for (int j = 0; j < n_tot; ++j) m = fmaxf(m, l[j]);
                for (int j = 0; j < n_tot; ++j) tt = __fadd_rn(tt, expf(__fsub_rn(l[j], m)));
                for (int j = 0; j < n_tot; ++j) l[j] = __fmul_rn(__fdiv_rn(expf(__fsub_rn(l[j], m)), tt), rr_s[j]);
            }
        }
        __syncthreads();

        const uint16_t* norms[3] = {cm.mix_norm0, cm.mix_norm1, cm.mix_norm2};
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float h[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (act) {
                for (int j = 0; j < nb_eff; ++j) {
                    float x[8];
                    bf16x8_to_f32(sx_u4[j * kPacks + pack_idx], x);
                    const float wt = wts_r[q * 9 + j];
#pragma unroll
                    for (int k = 0; k < 8; ++k) h[k] = fmaf(wt, x[k], h[k]);
                }
                const float wt = wts_r[q * 9 + nb_eff];
#pragma unroll
                for (int k = 0; k < 8; ++k) h[k] = fmaf(wt, part_f[k], h[k]);
            }
            float s = 0.0f;
            if (act) {
#pragma unroll
                for (int k = 0; k < 8; ++k) s = fmaf(h[k], h[k], s);
            }
            s = cm_warp_sum(s);
            if (lane == 0) p_s[q * 24 + w_global] = s;
            __syncthreads();
            const float stot = cm_warp_sum(lane < 24 ? p_s[q * 24 + lane] : 0.0f);
            if (act) {
                const float r_inv = rsqrtf(__fadd_rn(__fdiv_rn(stot, 4608.0f), cm.eps));
                const uint4 nu = __ldg(reinterpret_cast<const uint4*>(norms[q] + c0));
                float nv[8];
                bf16x8_to_f32(nu, nv);
                float ov[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) ov[k] = __fmul_rn(nv[k], __fmul_rn(h[k], r_inv));
                *reinterpret_cast<uint4*>(cm.mix_out + (static_cast<size_t>(q) * n_rows + r) * kC + c0) = f32_to_bf16x8(ov);
            }
        }
    }

    // 5. Last-arriving CTA reset-on-last tail barrier and K_EPOCH advance iff no error/poison.
    __syncthreads();
    if (gridDim.x == 1) {
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u && ld_acquire_gpu(counters + K_POISON) == 0u) {
            st_release_gpu(counters + K_EPOCH, seq);
        }
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && arrive_acq_rel_gpu(counters + K_MR_TAIL) + 1u == gridDim.x) {
            st_relaxed_gpu(counters + K_MR_TAIL, 0u);
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u && ld_acquire_gpu(counters + K_POISON) == 0u) {
                st_release_gpu(counters + K_EPOCH, seq);
            }
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(768, 1) roce_ar_conv_mix_c4608_mr_nq1(
    const RoceConvMixMrArgs cm, int rank, char* recv, char* flags, char* send, uint32_t* ctrl,
    long long slot_bytes, uint32_t* counters, uint32_t spin_limit, int n_hca, int world) {
    roce_ar_conv_mix_mr_impl<1>(cm, rank, recv, flags, send, ctrl, slot_bytes, counters, spin_limit, n_hca, world);
}

extern "C" __global__ void __launch_bounds__(768, 1) roce_ar_conv_mix_c4608_mr_nq3(
    const RoceConvMixMrArgs cm, int rank, char* recv, char* flags, char* send, uint32_t* ctrl,
    long long slot_bytes, uint32_t* counters, uint32_t spin_limit, int n_hca, int world) {
    roce_ar_conv_mix_mr_impl<3>(cm, rank, recv, flags, send, ctrl, slot_bytes, counters, spin_limit, n_hca, world);
}

// ============================================================================
// TP=2 (world == 2) Sequence-Parallel prefill RoCE kernels using stock dual-rail
// C_NBYTES / C_SEQ / flags / K_EPOCH protocol (0 host-proxy changes):
// - roce_gather_wait: split-phase AG Phase 2 (paired with roce_ar_bf16_stage)
// - roce_rs_bf16_halo_stage_tp2 / roce_rs_bf16_halo_wait_reduce_tp2: 0.50N RS-only
//   with 0-RTT +3-row causal overlap halo (0-ULP bit-exact vs roce_allreduce_bf16)
// - roce_ag_xq_stage_tp2 / roce_ag_xq_wait_unpack_tp2: Half-BW E4M3 Xq+Xsc+pick+wts AG
// ============================================================================

// Split-phase All-Gather Phase 2 (paired with roce_ar_bf16_stage): waits RDMA flags, writes own and peer shards in
// rank order into `out`, and advances K_EPOCH on last block iff C_ERROR == 0.
extern "C" __global__ void __launch_bounds__(512) roce_gather_wait(
    const uint4* in, uint4* out, int packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)send;
    const int tid = threadIdx.x;
    const int peers = world - 1;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < peers * eff_stripes) {
        const int p = tid / eff_stripes, h = tid - p * eff_stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(
            flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)h);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(p < rank ? p : p + 1));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        uint4* own_out = out + (long long)rank * packs;
        for (int i = at; i < packs; i += stride) {
            own_out[i] = in[i];
            for (int p = 0; p < peers; ++p) {
                const int r = p < rank ? p : p + 1;
                const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * peers + p) * slot_bytes);
                (out + (long long)r * packs)[i] = ld_relaxed_sys4(theirs + i);
            }
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

namespace {

__device__ __forceinline__ int rs_halo_src_row_tp2(int target_rank, int row_in_q, int q_rows, int halo_rows) {
    if (row_in_q < halo_rows) {
        const int base = (target_rank == 0) ? (2 * q_rows) : q_rows;
        return base - halo_rows + row_in_q;
    }
    return target_rank * q_rows + (row_in_q - halo_rows);
}

__device__ __forceinline__ int rs_halo_dst_row_tp2(int rank, int row_in_q, int q_rows, int halo_rows) {
    // Rank 1 places [halo(1), owned(1)] at [0 .. halo_rows + q_rows).
    // Rank 0 places owned(0) at [halo_rows .. halo_rows + q_rows) and halo(0) (slice's last `halo_rows` rows)
    // directly into [q_rows + halo_rows .. q_rows + 2*halo_rows) = [0 .. halo_rows) of slice sl + 1!
    if (rank == 0 && row_in_q < halo_rows) return q_rows + halo_rows + row_in_q;
    return row_in_q;
}

__device__ __forceinline__ int ag_xq_global_row_tp2(int j, int r, int sl_start, int n_total) {
    const int rel_sl = j >> 10;          // non-final 2048-row slices have exactly 1024 SP rows/rank
    const int off_in_q = j - (rel_sl << 10);
    const int sl = sl_start + rel_sl;
    const int r0_sl = sl << 11;          // sl * 2048
    const int rem = n_total - r0_sl;
    const int m_sl = rem < 2048 ? rem : 2048;
    const int q_sl = m_sl >> 1;
    return r0_sl + r * q_sl + off_in_q;
}

}  // namespace

// TP=2 Split-phase RS-only Phase 1 (stage): packs peer (1 - rank)'s half + halo_rows causal overlap into send[slot]
// and rings stock C_NBYTES / C_SEQ doorbell. Does NOT advance K_EPOCH.
extern "C" __global__ void __launch_bounds__(512) roce_rs_bf16_halo_stage_tp2(
    const uint4* in, int row_packs, int q_rows, int halo_rows, int rank, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int q_ext = q_rows + halo_rows;
    const int packs = q_ext * row_packs;
    const long long bytes = (long long)packs * 16;
    if (world != 2 || q_rows < halo_rows || packs <= 0 || bytes > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int peer = 1 - rank;
    uint32_t* stage = counters + 2 + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    for (int i = at; i < packs; i += stride) {
        const int row_in_q = i / row_packs;
        const int col_p = i - row_in_q * row_packs;
        const int srow = rs_halo_src_row_tp2(peer, row_in_q, q_rows, halo_rows);
        mine[i] = in[(long long)srow * row_packs + col_p];
    }
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)bytes);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if ((arrive(stage) + 1u) % gridDim.x == 0u) {
                st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)bytes);
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }
}

// TP=2 Split-phase RS-only Phase 2 (wait + canonical FP32->BF16 reduce into out[:, col0_packs ..) + advance K_EPOCH).
extern "C" __global__ void __launch_bounds__(512) roce_rs_bf16_halo_wait_reduce_tp2(
    const uint4* in, uint4* out, int out_row_stride_packs, int col0_packs, int row_packs, int q_rows, int halo_rows,
    int rank, char* recv, char* flags, uint32_t* ctrl, long long slot_bytes, uint32_t* counters,
    int klass, uint32_t spin_limit, int n_hca, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int q_ext = q_rows + halo_rows;
    const int packs = q_ext * row_packs;
    const long long bytes = (long long)packs * 16;
    if (world != 2 || q_rows < halo_rows || packs <= 0 || bytes > slot_bytes ||
        col0_packs + row_packs > out_row_stride_packs) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;

    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < eff_stripes) {
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(
            flags + ((long long)slot * n_hca + tid) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(1 - rank));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = at; i < packs; i += stride) {
            const int row_in_q = i / row_packs;
            const int col_p = i - row_in_q * row_packs;
            const int srow = rs_halo_src_row_tp2(rank, row_in_q, q_rows, halo_rows);
            const uint4 res = reduce_bf16x8(
                in[(long long)srow * row_packs + col_p], rank, 2, i, recv, slot, slot_bytes);
            const int drow = rs_halo_dst_row_tp2(rank, row_in_q, q_rows, halo_rows);
            out[(long long)drow * out_row_stride_packs + col0_packs + col_p] = res;
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

// TP=2 Half-BW MoE input AG(Xq + Xsc + pick + wts) argument struct (matches AgXqTp2Args in roce.zig byte-for-byte).
struct RoceAgXqTp2Args {
    const uint4* xq_in;     // local SP E4M3 Xq [m_sub_sp, K]
    const uint8_t* xsc_in;  // local SP UE8M0 Xsc [m_sub_sp]
    const uint4* pick_in;   // local SP i32 pick [m_sub_sp, 8] (32B/row = 2 uint4)
    const uint4* wts_in;    // local SP f32 wts [m_sub_sp, 8] (32B/row = 2 uint4)
    uint4* xq_out;          // global E4M3 Xq [n_total, K]
    uint8_t* xsc_out;       // global UE8M0 Xsc [n_total]
    uint4* pick_out;        // global i32 pick [n_total, 8]
    uint4* wts_out;         // global f32 wts [n_total, 8]
    int row_packs;          // K / 16 (288 for K = 4608)
    int m_sub_sp;           // SP rows in [sl_start .. sl_end)
    int sl_start;           // first 2048-row slice index
    int n_total;            // total global rows n
};

// TP=2 Split-phase Half-BW AG(Xq + Xsc + pick + wts) Phase 1 (stage + stock doorbell).
extern "C" __global__ void __launch_bounds__(512) roce_ag_xq_stage_tp2(
    const RoceAgXqTp2Args a, char* send, uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int xq_packs = a.m_sub_sp * a.row_packs;
    const int xsc_pad_packs = (a.m_sub_sp + 15) >> 4;
    const int xsc_end_p = xq_packs + xsc_pad_packs;
    const int pick_end_p = xsc_end_p + a.m_sub_sp * 2;
    const int shard_packs = pick_end_p + a.m_sub_sp * 2;
    const long long bytes = (long long)shard_packs * 16;
    if (world != 2 || a.m_sub_sp <= 0 || a.row_packs <= 0 || bytes > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    uint32_t* stage = counters + 2 + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    for (int i = at; i < shard_packs; i += stride) {
        if (i < xq_packs) {
            mine[i] = a.xq_in[i];
        } else if (i < xsc_end_p) {
            const int b0 = (i - xq_packs) << 4;
            uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int idx = b0 + k;
                if (idx < a.m_sub_sp) {
                    w[k >> 2] |= static_cast<uint32_t>(a.xsc_in[idx]) << ((k & 3) * 8);
                }
            }
            mine[i] = make_uint4(w[0], w[1], w[2], w[3]);
        } else if (i < pick_end_p) {
            mine[i] = a.pick_in[i - xsc_end_p];
        } else {
            mine[i] = a.wts_in[i - pick_end_p];
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)bytes);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if ((arrive(stage) + 1u) % gridDim.x == 0u) {
                st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)bytes);
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }
}

// TP=2 Split-phase Half-BW AG(Xq + Xsc + pick + wts) Phase 2 (wait + unpack to global row order + advance K_EPOCH).
extern "C" __global__ void __launch_bounds__(512) roce_ag_xq_wait_unpack_tp2(
    const RoceAgXqTp2Args a, int rank, char* recv, char* flags, uint32_t* ctrl, long long slot_bytes,
    uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int xq_packs = a.m_sub_sp * a.row_packs;
    const int xsc_pad_packs = (a.m_sub_sp + 15) >> 4;
    const int xsc_end_p = xq_packs + xsc_pad_packs;
    const int pick_end_p = xsc_end_p + a.m_sub_sp * 2;
    const int shard_packs = pick_end_p + a.m_sub_sp * 2;
    const long long bytes = (long long)shard_packs * 16;
    if (world != 2 || a.m_sub_sp <= 0 || a.row_packs <= 0 || bytes > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;

    const int eff_stripes = (n_hca > 1 && shard_packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < eff_stripes) {
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(
            flags + ((long long)slot * n_hca + tid) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(1 - rank));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        const int peer = 1 - rank;
        const uint4* theirs = reinterpret_cast<const uint4*>(recv + (long long)slot * slot_bytes);
        for (int i = at; i < xq_packs; i += stride) {
            const int j = i / a.row_packs;
            const int col_p = i - j * a.row_packs;
            const int gr_own = ag_xq_global_row_tp2(j, rank, a.sl_start, a.n_total);
            const int gr_peer = ag_xq_global_row_tp2(j, peer, a.sl_start, a.n_total);
            a.xq_out[(long long)gr_own * a.row_packs + col_p] = a.xq_in[i];
            a.xq_out[(long long)gr_peer * a.row_packs + col_p] = ld_relaxed_sys4(theirs + i);
        }
        for (int j = at; j < a.m_sub_sp; j += stride) {
            const uint4 pv = ld_relaxed_sys4(theirs + xq_packs + (j >> 4));
            const int b = j & 15;
            const uint32_t word = (b < 4) ? pv.x : ((b < 8) ? pv.y : ((b < 12) ? pv.z : pv.w));
            const uint8_t psc = static_cast<uint8_t>((word >> ((b & 3) * 8)) & 0xffu);
            a.xsc_out[ag_xq_global_row_tp2(j, rank, a.sl_start, a.n_total)] = a.xsc_in[j];
            a.xsc_out[ag_xq_global_row_tp2(j, peer, a.sl_start, a.n_total)] = psc;
        }
        const int m2 = a.m_sub_sp * 2;
        for (int u = at; u < m2; u += stride) {
            const int j = u >> 1, sub = u & 1;
            const int gr_own = ag_xq_global_row_tp2(j, rank, a.sl_start, a.n_total);
            const int gr_peer = ag_xq_global_row_tp2(j, peer, a.sl_start, a.n_total);
            a.pick_out[(long long)gr_own * 2 + sub] = a.pick_in[u];
            a.pick_out[(long long)gr_peer * 2 + sub] = ld_relaxed_sys4(theirs + xsc_end_p + u);
            a.wts_out[(long long)gr_own * 2 + sub] = a.wts_in[u];
            a.wts_out[(long long)gr_peer * 2 + sub] = ld_relaxed_sys4(theirs + pick_end_p + u);
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

// TP=2 Multi-slice Band RS-only Phase 1 (stage): packs peer (1 - rank)'s SP half + 3-row causal overlap halo
// across slices [sl_start .. sl_start + sl_count) of a contiguous band buffer `in[n_rows, row_packs]` into send[slot]
// and rings stock C_NBYTES / C_SEQ doorbell. Does NOT advance K_EPOCH.
extern "C" __global__ void __launch_bounds__(512) roce_rs_band_stage_tp2(
    const uint4* in, int row_packs, int n_rows, int sl_start, int sl_count, int rank, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int last_sl = sl_start + sl_count - 1;
    const int rem_last = n_rows - (last_sl << 11);
    const int m_last = rem_last < 2048 ? rem_last : 2048;
    const int q_last = m_last >> 1;
    const int q_rows_ext = (sl_count - 1) * 1027 + (q_last + 3);
    const int packs = q_rows_ext * row_packs;
    const long long bytes = (long long)packs * 16;
    if (world != 2 || sl_count <= 0 || sl_start < 0 || row_packs <= 0 || q_last < 3 || packs <= 0 || bytes > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int peer = 1 - rank;
    uint32_t* stage = counters + 2 + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    for (int i = at; i < packs; i += stride) {
        const int erow = i / row_packs;
        const int col_p = i - erow * row_packs;
        const int ds = erow / 1027;
        const int row_in_q = erow - ds * 1027;
        const int sl = sl_start + ds;
        const int r0_sl = sl << 11;
        const int rem_sl = n_rows - r0_sl;
        const int m_sl = rem_sl < 2048 ? rem_sl : 2048;
        const int q_sl = m_sl >> 1;
        const int srow = r0_sl + rs_halo_src_row_tp2(peer, row_in_q, q_sl, 3);
        mine[i] = in[(long long)srow * row_packs + col_p];
    }
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)bytes);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if ((arrive(stage) + 1u) % gridDim.x == 0u) {
                st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)bytes);
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }
}

// TP=2 Multi-slice Band RS-only Phase 2 (wait + canonical FP32->BF16 reduce into out[:, col0_packs ..) + advance K_EPOCH).
// `out` points to the base of `sp_recv` ([m_sp + 3*S + 3, out_row_stride_packs]).
extern "C" __global__ void __launch_bounds__(512) roce_rs_band_wait_reduce_tp2(
    const uint4* in, uint4* out, int out_row_stride_packs, int col0_packs, int row_packs, int n_rows,
    int sl_start, int sl_count, int rank, char* recv, char* flags, uint32_t* ctrl, long long slot_bytes,
    uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int last_sl = sl_start + sl_count - 1;
    const int rem_last = n_rows - (last_sl << 11);
    const int m_last = rem_last < 2048 ? rem_last : 2048;
    const int q_last = m_last >> 1;
    const int q_rows_ext = (sl_count - 1) * 1027 + (q_last + 3);
    const int packs = q_rows_ext * row_packs;
    const long long bytes = (long long)packs * 16;
    if (world != 2 || sl_count <= 0 || sl_start < 0 || row_packs <= 0 || q_last < 3 || packs <= 0 ||
        bytes > slot_bytes || col0_packs + row_packs > out_row_stride_packs) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;

    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < eff_stripes) {
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(
            flags + ((long long)slot * n_hca + tid) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(1 - rank));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = at; i < packs; i += stride) {
            const int erow = i / row_packs;
            const int col_p = i - erow * row_packs;
            const int ds = erow / 1027;
            const int row_in_q = erow - ds * 1027;
            const int sl = sl_start + ds;
            const int r0_sl = sl << 11;
            const int rem_sl = n_rows - r0_sl;
            const int m_sl = rem_sl < 2048 ? rem_sl : 2048;
            const int q_sl = m_sl >> 1;
            const int srow = r0_sl + rs_halo_src_row_tp2(rank, row_in_q, q_sl, 3);
            const uint4 res = reduce_bf16x8(
                in[(long long)srow * row_packs + col_p], rank, 2, i, recv, slot, slot_bytes);
            const int drow = sl * 1027 + rs_halo_dst_row_tp2(rank, row_in_q, q_sl, 3);
            out[(long long)drow * out_row_stride_packs + col0_packs + col_p] = res;
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}

// Split-phase Band BF16 RoCE all-reduce Phase 2 (wait + canonical FP32 rank-ordered reduce into strided
// `out[row * out_row_stride_packs + col0_packs + col]` + advance K_EPOCH). Pairs with `roce_ar_bf16_stage` on
// contiguous `in[n_rows, row_packs]`. Used for non-SP async_roce 2-band fallback.
extern "C" __global__ void __launch_bounds__(512) roce_ar_bf16_band_wait_reduce(
    const uint4* in, uint4* out, int out_row_stride_packs, int col0_packs, int row_packs, int n_rows,
    int rank, char* recv, char* flags, uint32_t* ctrl, long long slot_bytes, uint32_t* counters,
    int klass, uint32_t spin_limit, int n_hca, int world) {
    const int tid = threadIdx.x;
    const int peers = world - 1;
    uint32_t* tail = counters + 2 + K_CLASSES + klass;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int packs = n_rows * row_packs;
    const long long bytes = (long long)packs * 16;
    if (row_packs <= 0 || n_rows <= 0 || packs <= 0 || bytes > slot_bytes ||
        col0_packs + row_packs > out_row_stride_packs) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    const int eff_stripes = (n_hca > 1 && packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
    if (tid < peers * eff_stripes) {
        const int p = tid / eff_stripes, h = tid - p * eff_stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + (((long long)slot * peers + p) * n_hca + h) * FLAG_STRIDE);
        uint32_t polls = 0;
        while (ld_acquire_sys(flag) != seq) {
            if (++polls >= spin_limit) {
                const uint32_t err_tag = error_tag_u32(seq);
                st_relaxed_sys(ctrl + C_HCA, (uint32_t)h);
                st_relaxed_sys(ctrl + C_PEER, (uint32_t)(p < rank ? p : p + 1));
                st_relaxed_sys(ctrl + C_ERROR, err_tag);
                st_release_gpu(counters + K_POISON, err_tag);
                break;
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = at; i < packs; i += stride) {
            const int row = i / row_packs;
            const int col_p = i - row * row_packs;
            out[(long long)row * out_row_stride_packs + col0_packs + col_p] =
                reduce_bf16x8(in[i], rank, world, i, recv, slot, slot_bytes);
        }
    }
    if (gridDim.x == 1) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && (arrive(tail) + 1u) % gridDim.x == 0u) {
            fence_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
        }
    }
}
