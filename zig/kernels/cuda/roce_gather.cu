// One-shot RoCE all-gather after b12x (github.com/local-inference-lab/b12x, Apache-2.0): docs/roce-gather.md.

#include <stdint.h>
#include <cuda_bf16.h>

namespace {

constexpr int C_SEQ = 0, C_NBYTES = 1, C_ERROR = 5, C_HCA = 6, C_PEER = 7;  // ctrl words (C_NBYTES + slot, slots = 4)
// RS+AG ctrl words (disjoint from C_PROBE = 8..35): per-slot seq/rgen + continuation doorbells.
constexpr int C_RSAG_SEQ = 36;   // + slot (36..39)
constexpr int C_RSAG_GEN = 40;   // + slot (40..43)
constexpr int C_RSAG_P1_1 = 44;  // + slot (44..47): (rgen << 2) | slot
constexpr int C_RSAG_P2_0 = 48;  // + slot (48..51)
constexpr int C_RSAG_P2_1 = 52;  // + slot (52..55)
constexpr uint32_t RSAG_MODE_AG_ONLY = 0x40000000u;
constexpr uint32_t RSAG_MODE_RSAG = 0x80000000u;
constexpr uint32_t RSAG_MODE_RS_ONLY = 0xC0000000u;
constexpr uint32_t RSAG_NBYTES_FLAG = RSAG_MODE_RSAG;
constexpr int RSAG_FLAGS_PER_CHUNK = 12;
constexpr int FLAG_STRIDE = 128;
// Single-stripe fast path threshold: <= 32 KiB (2048 x 16B packs) uses stripe 0 only (must match roce_layout.zig).
constexpr int SINGLE_STRIPE_MAX_PACKS = 2048;
// counters (device memory, u32): epoch (0), poison (1), stage[K_CLASSES] (2..7), tail[K_CLASSES] (8..13),
// rsag_gen (14), 5 RS+AG arrival barriers x K_CLASSES (15..44),
// multi-row conv-mix stage barriers for n=2..8 (45..51) and tail barriers for n=2..8 (52..58) <= 64.
constexpr int K_EPOCH = 0, K_POISON = 1, K_CLASSES = 6;
constexpr int K_RSAG_GEN = 14, K_RSAG_BAR_BASE = 15;
constexpr int K_CM_STAGE_BASE = 45, K_CM_TAIL_BASE = 52;

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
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
__device__ __forceinline__ uint32_t arrive(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}
__device__ __forceinline__ uint32_t arrive_acq_rel(uint32_t* p) {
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
#if __CUDA_ARCH__ >= 700
            asm volatile("nanosleep.u32 200;");
#endif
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
            st_relaxed_sys(ctrl + C_RSAG_P1_1 + slot, rtag);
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
                st_relaxed_sys(ctrl + C_RSAG_P2_0 + slot, rtag);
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
                st_relaxed_sys(ctrl + C_RSAG_P2_1 + slot, rtag);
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
// Spin-hiding fused RoCE-allreduce + static-tap conv + AttnRes mix (r in 1..8, C == 4608, nb <= 8).
// Launches gridDim.x = nextPow2(rows) CTAs (1 CTA per row, power-of-2 barriers on counters[45..58]):
//   - Preloads conv_state h0..h2 BEFORE arrive(bar_stage) doorbell so later last-CTA state writes never race;
//   - Stages rows * 9 KiB BF16 & rings CX7 doorbell immediately (1 stripe <=32 KiB for r<=3, 2 stripes for r=4..8);
//   - Preloads b.blocks[0..nb-1] + computes exact 24-warp mix_cl_c4608_v2 ss/dot reductions during RDMA flight;
//   - Post-flag reduces own row (and prior chain rows r-3..r-1 for drafted chains seg.n > 1), writes conv_hist,
//     commits conv_state ONLY on each segment's last CTA, blends mix_out[q][r], and advances K_EPOCH once via
//     bar_tail only when K_POISON == 0 && C_ERROR == 0.
// Dynamic SMEM: 96,048 B (must call allowDynamicShared(96048) before any graph capture; fits 99 KiB opt-in).
// ============================================================================
struct RoceConvMixArgs {
    const uint4* ar_in;        // b.ao or b.moe ([rows][576] uint4 packs)
    uint16_t* blocks_base;     // b.blocks ([nb_before][rows][4608] bf16)
    uint16_t* bx;              // b.x ([rows][4608] bf16: conv base for mode 1 when !boundary, boundary copy src, mode 2 out)
    float* resid;              // b.resid ([rows][4608] fp32: mode 1 out, mode 2 in)
    float* conv_state;         // cv[2] or cv[3] slot-0 base (stride 3 * 4608 fp32)
    const uint16_t* conv_w;    // l.attn_conv or l.mlp_conv ([4608][4] bf16)
    float* conv_hist;          // optional decode hist ([rows][4608] fp32, nullptr = none)
    const int4* conv_segs;     // per-stream (row0, len, state_slot, 0) x n_streams (nullptr = single seg (0, rows, 0))
    const float* mix_query;    // [NQ][4608] fp32
    const uint16_t* mix_norm0; // norm[0] [4608] bf16
    const uint16_t* mix_norm1; // norm[1] [4608] bf16 (NQ == 3)
    const uint16_t* mix_norm2; // norm[2] [4608] bf16 (NQ == 3)
    uint16_t* mix_out;         // b.normed ([NQ][rows][4608] bf16)
    int nb_before;             // completed blocks before optional boundary copy (0..8)
    int boundary;              // 1 = copy bx -> blocks_base[nb_before], conv base = 0, nb_eff = nb_before + 1 (mode 1)
    int mode;                  // 1 = attn_conv (resid = base + bfr(y)), 2 = mlp_conv (bx = bf16(resid + bfr(y)))
    float eps;                 // final RMSNorm eps (block rr uses 1e-6f matching tf_ink2_mix_cl_c4608_v2)
    int rows;                  // batch rows in 1..8
    int n_streams;             // number of segments in conv_segs (1..8)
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
    float* rr_s  = reinterpret_cast<float*>(dyn_smem + 73728 + 3852);     // [9]       = 36 B
    float* pre_s0_sm = reinterpret_cast<float*>(dyn_smem + 77616);        // [4608]    = 18,432 B (total 96,048 B)

    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int n_rows = cm.rows;
    const bool live_row = row < n_rows;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const uint32_t slot = seq & 3u;
    const int total_packs = n_rows * kPacks;
    uint32_t* bar_stage = (n_rows > 1) ? (counters + K_CM_STAGE_BASE + (n_rows - 2)) : nullptr;
    uint32_t* bar_tail = (n_rows > 1) ? (counters + K_CM_TAIL_BASE + (n_rows - 2)) : nullptr;

    // Map 768 threads identically to 8-CTA x 96-thread mix_cl_c4608_v2:
    // grp = 0..7, ltid = 0..95, act = (ltid < 72), pack_idx = grp*72 + ltid (0..575), w_global = tid >> 5 (0..23).
    const int grp = tid / 96;
    const int ltid = tid - grp * 96;
    const bool act = ltid < 72;
    const int pack_idx = grp * 72 + ltid;
    const int c0 = pack_idx * 8;
    const int w_global = tid >> 5;
    const int lane = tid & 31;

    // 0. Resolve this row's segment and PRELOAD needed conv_state entries BEFORE arrive(bar_stage) doorbell!
    //    This establishes a strict happens-before ordering so last-CTA conv_state writes post-flags never race
    //    with earlier CTAs in the same drafted chain (seg.y > 1).
    int seg_row0 = 0, seg_len = n_rows, state_slot = 0;
    if (live_row && cm.conv_segs != nullptr) {
        const int ns = cm.n_streams;
        for (int s = 0; s < ns; ++s) {
            const int4 sg = cm.conv_segs[s];
            if (row >= sg.x && row < sg.x + sg.y) {
                seg_row0 = sg.x;
                seg_len = sg.y;
                state_slot = sg.z;
                break;
            }
        }
    }
    const int local_idx = row - seg_row0;
    const bool is_last_in_seg = live_row && (local_idx == seg_len - 1);
    float* st_ptr = cm.conv_state + static_cast<size_t>(state_slot) * (3 * kC);
    float4 pre_s1a = make_float4(0.f, 0.f, 0.f, 0.f), pre_s1b = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 pre_s2a = make_float4(0.f, 0.f, 0.f, 0.f), pre_s2b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live_row && act) {
        if (local_idx == 0) {
            *reinterpret_cast<float4*>(pre_s0_sm + c0) = *reinterpret_cast<const float4*>(st_ptr + c0);
            *reinterpret_cast<float4*>(pre_s0_sm + c0 + 4) = *reinterpret_cast<const float4*>(st_ptr + c0 + 4);
        }
        if (local_idx <= 1) {
            pre_s1a = *reinterpret_cast<const float4*>(st_ptr + kC + c0);
            pre_s1b = *reinterpret_cast<const float4*>(st_ptr + kC + c0 + 4);
        }
        if (local_idx <= 2) {
            pre_s2a = *reinterpret_cast<const float4*>(st_ptr + 2 * kC + c0);
            pre_s2b = *reinterpret_cast<const float4*>(st_ptr + 2 * kC + c0 + 4);
        }
    }

    // 1. Immediately stage rows * 9 KiB BF16 into send[slot] and ring CX7 doorbell via power-of-2 stage barrier.
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
    uint4 self_v = make_uint4(0u, 0u, 0u, 0u);
    const int row_pack = row * kPacks + pack_idx;
    if (live_row && act) {
        self_v = cm.ar_in[row_pack];
        mine[row_pack] = self_v;
    }
    __syncthreads();
    if (tid == 0) {
        if (gridDim.x == 1u) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, static_cast<uint32_t>(total_packs * 16));
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        } else {
            fence_sys();
            if (((arrive_acq_rel(bar_stage) + 1u) & (gridDim.x - 1u)) == 0u) {
                fence_sys();
                st_relaxed_sys(ctrl + C_NBYTES + slot, static_cast<uint32_t>(total_packs * 16));
                fence_sys();
                st_relaxed_sys(ctrl + C_SEQ, seq);
            }
        }
    }

    if (live_row) {
        // 2. DURING RDMA FLIGHT: boundary copy + preload b.blocks[0..nb_eff-1][row] into SMEM + 24-warp ss/dot.
        const int nb_eff = cm.nb_before + (cm.boundary ? 1 : 0);
        const size_t row_off = static_cast<size_t>(row) * kC + c0;
        uint4 bx_u = make_uint4(0u, 0u, 0u, 0u);
        if (act && cm.boundary) {
            bx_u = *reinterpret_cast<const uint4*>(cm.bx + row_off);
            *reinterpret_cast<uint4*>(cm.blocks_base + (static_cast<size_t>(cm.nb_before) * n_rows + row) * kC + c0) = bx_u;
        }

        for (int j = 0; j < nb_eff; ++j) {
            float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (act) {
                const uint4 u = (cm.boundary && j == cm.nb_before)
                                    ? bx_u
                                    : *reinterpret_cast<const uint4*>(
                                          cm.blocks_base + (static_cast<size_t>(j) * n_rows + row) * kC + c0);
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

        // 3. Acquire every peer/stripe RDMA flag (1 stripe <=32 KiB for r<=3, 2 stripes for r=4..8; exact K_POISON).
        const int peers = world - 1;
        const int eff_stripes = (n_hca > 1 && total_packs <= SINGLE_STRIPE_MAX_PACKS) ? 1 : n_hca;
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

        if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
            // 4. Post-flag critical path: canonical RoCE BF16 reduce -> exact static-tap conv -> partial mix_cl_v2.
            float part_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (act) {
                const auto reduce_row = [&](int r_t, float (&dst)[8]) {
                    const int pidx = r_t * kPacks + pack_idx;
                    const uint4 sv = (r_t == row) ? self_v : cm.ar_in[pidx];
                    const uint4 ru = reduce_bf16x8(sv, rank, world, pidx, recv, slot, slot_bytes);
                    bf16x8_to_f32(ru, dst);
                };
                float cx[8], h0[8], h1[8], h2[8];
                reduce_row(row, cx);
                if (cm.conv_hist) {
                    *reinterpret_cast<float4*>(cm.conv_hist + row_off) = make_float4(cx[0], cx[1], cx[2], cx[3]);
                    *reinterpret_cast<float4*>(cm.conv_hist + row_off + 4) = make_float4(cx[4], cx[5], cx[6], cx[7]);
                }

                // Reconstruct exact (h0, h1, h2) from preloaded conv_state and prior reduced rows in this chain.
                if (local_idx >= 1) {
                    reduce_row(row - 1, h2);
                } else {
                    h2[0] = pre_s2a.x; h2[1] = pre_s2a.y; h2[2] = pre_s2a.z; h2[3] = pre_s2a.w;
                    h2[4] = pre_s2b.x; h2[5] = pre_s2b.y; h2[6] = pre_s2b.z; h2[7] = pre_s2b.w;
                }
                if (local_idx >= 2) {
                    reduce_row(row - 2, h1);
                } else if (local_idx == 1) {
                    h1[0] = pre_s2a.x; h1[1] = pre_s2a.y; h1[2] = pre_s2a.z; h1[3] = pre_s2a.w;
                    h1[4] = pre_s2b.x; h1[5] = pre_s2b.y; h1[6] = pre_s2b.z; h1[7] = pre_s2b.w;
                } else {
                    h1[0] = pre_s1a.x; h1[1] = pre_s1a.y; h1[2] = pre_s1a.z; h1[3] = pre_s1a.w;
                    h1[4] = pre_s1b.x; h1[5] = pre_s1b.y; h1[6] = pre_s1b.z; h1[7] = pre_s1b.w;
                }
                if (local_idx >= 3) {
                    reduce_row(row - 3, h0);
                } else if (local_idx == 2) {
                    h0[0] = pre_s2a.x; h0[1] = pre_s2a.y; h0[2] = pre_s2a.z; h0[3] = pre_s2a.w;
                    h0[4] = pre_s2b.x; h0[5] = pre_s2b.y; h0[6] = pre_s2b.z; h0[7] = pre_s2b.w;
                } else if (local_idx == 1) {
                    h0[0] = pre_s1a.x; h0[1] = pre_s1a.y; h0[2] = pre_s1a.z; h0[3] = pre_s1a.w;
                    h0[4] = pre_s1b.x; h0[5] = pre_s1b.y; h0[6] = pre_s1b.z; h0[7] = pre_s1b.w;
                } else {
                    const float4 s0a = *reinterpret_cast<const float4*>(pre_s0_sm + c0);
                    const float4 s0b = *reinterpret_cast<const float4*>(pre_s0_sm + c0 + 4);
                    h0[0] = s0a.x; h0[1] = s0a.y; h0[2] = s0a.z; h0[3] = s0a.w;
                    h0[4] = s0b.x; h0[5] = s0b.y; h0[6] = s0b.z; h0[7] = s0b.w;
                }

                // ONLY each segment's last CTA writes updated conv_state = [h1, h2, cx] (safe: preloaded before doorbell).
                if (is_last_in_seg) {
                    *reinterpret_cast<float4*>(st_ptr + c0) = make_float4(h1[0], h1[1], h1[2], h1[3]);
                    *reinterpret_cast<float4*>(st_ptr + c0 + 4) = make_float4(h1[4], h1[5], h1[6], h1[7]);
                    *reinterpret_cast<float4*>(st_ptr + kC + c0) = make_float4(h2[0], h2[1], h2[2], h2[3]);
                    *reinterpret_cast<float4*>(st_ptr + kC + c0 + 4) = make_float4(h2[4], h2[5], h2[6], h2[7]);
                    *reinterpret_cast<float4*>(st_ptr + 2 * kC + c0) = make_float4(cx[0], cx[1], cx[2], cx[3]);
                    *reinterpret_cast<float4*>(st_ptr + 2 * kC + c0 + 4) = make_float4(cx[4], cx[5], cx[6], cx[7]);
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
                    bf16x8_to_f32(out_u, part_f);  // exact BF16 round-trip matching mix_cl_c4608_v2 partial_bf16=1
                }
            }

            // 5. Partial (j = nb_eff) ss + dot(q, partial), softmax, blend from SMEM sx_u4 + part_f, RMSNorm -> mix_out[q][row].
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
                    *reinterpret_cast<uint4*>(cm.mix_out + (static_cast<size_t>(q) * n_rows + row) * kC + c0) = f32_to_bf16x8(ov);
                }
            }
        }
    }

    // 6. Single K_EPOCH advance after ALL CTAs finish (only if no K_POISON and no C_ERROR).
    if (gridDim.x == 1u) {
        __syncthreads();
        if (tid == 0 && ld_relaxed_gpu(counters + K_POISON) == 0u && ld_relaxed_sys(ctrl + C_ERROR) == 0u) {
            st_release_gpu(counters + K_EPOCH, seq);
        }
    } else {
        fence_gpu();
        __syncthreads();
        if (tid == 0 && ((arrive_acq_rel(bar_tail) + 1u) & (gridDim.x - 1u)) == 0u) {
            fence_gpu();
            if (ld_relaxed_gpu(counters + K_POISON) == 0u && ld_relaxed_sys(ctrl + C_ERROR) == 0u) {
                st_release_gpu(counters + K_EPOCH, seq);
            }
        }
    }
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
// Decoupled RS-only (1.00N, 0.50N/rail) and AG-only (0.75N, 0.375N/rail) kernels
// for Wave 3B TP4 Sequence-Parallel prefill (0-RTT +3-row causal conv overlap halo,
// half-BW E4M3 Xq+Xsc+pick+wts AG, and contiguous-shard AG for b.normed/b.x/cv).
// ============================================================================

namespace {

__device__ __forceinline__ int rs_halo_src_row(int q, int row_in_q, int m_sl, int halo_rows) {
    const int q_base = m_sl >> 2;
    const int q_rem = m_sl & 3;
    const int q_own = q_base + (q < q_rem ? 1 : 0);
    const int q_start = q * q_base + (q < q_rem ? q : q_rem);
    if (row_in_q < halo_rows) {
        const int base = (q == 0) ? m_sl : q_start;
        return base - halo_rows + row_in_q;
    }
    const int off = row_in_q - halo_rows;
    return off < q_own ? (q_start + off) : -1;
}

__device__ __forceinline__ int rs_halo_dst_row(int rank, int row_in_q, int q_rows, int halo_rows) {
    // Ranks 1..3 place [halo(r), owned(r)] at [0 .. halo_rows + q_rows).
    // Rank 0's halo(0) is the LAST `halo_rows` of this slice, which serves as Rank 0's causal halo for slice sl+1;
    // writing it at [q_rows + halo_rows .. q_rows + 2*halo_rows) lands it directly at [0 .. halo_rows) of slice sl+1!
    if (rank == 0 && row_in_q < halo_rows) return q_rows + halo_rows + row_in_q;
    return row_in_q;
}

__device__ __forceinline__ void ag_bytes_stage_impl(
    const uint4* in, int shard_packs, char* send, uint32_t* ctrl, long long slot_bytes,
    uint32_t* counters, int klass, uint32_t seq, uint32_t rgen, uint32_t slot, uint32_t rtag,
    int at, int stride, int q0_p) {
    const int tid = threadIdx.x;
    uint32_t* bar_s0 = counters + K_RSAG_BAR_BASE + 0 * K_CLASSES + klass;
    uint32_t* bar_s1 = counters + K_RSAG_BAR_BASE + 1 * K_CLASSES + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    for (int i = at; i < q0_p; i += stride) mine[i] = in[i];
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s0) + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, ((uint32_t)shard_packs * 16u) | RSAG_MODE_AG_ONLY);
            st_relaxed_sys(ctrl + C_RSAG_SEQ + slot, seq);
            st_relaxed_sys(ctrl + C_RSAG_GEN + slot, rgen);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }

    for (int i = q0_p + at; i < shard_packs; i += stride) mine[i] = in[i];
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s1) + 1u) % gridDim.x == 0u) {
            fence_sys();
            st_relaxed_sys(ctrl + C_RSAG_P2_1 + slot, rtag);
        }
    }
}

__device__ __forceinline__ void ag_bytes_wait_gather_impl(
    const uint4* in, uint4* out, int shard_packs, int rank, char* recv, char* flags,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit,
    uint32_t seq, uint32_t rgen, uint32_t slot, int at, int stride, int q0_p) {
    const int tid = threadIdx.x;
    uint32_t* bar_tail = counters + K_RSAG_BAR_BASE + 4 * K_CLASSES + klass;

    rsag_wait_flags(flags, slot, 0, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        uint4* own_out = out + (long long)rank * shard_packs;
        for (int i = at; i < q0_p; i += stride) own_out[i] = in[i];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int r = p < rank ? p : p + 1;
            const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
            uint4* dst = out + (long long)r * shard_packs;
            for (int i = at; i < q0_p; i += stride) dst[i] = ld_relaxed_sys4(theirs + i);
        }
    }

    rsag_wait_flags(flags, slot, 1, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        uint4* own_out = out + (long long)rank * shard_packs;
        for (int i = q0_p + at; i < shard_packs; i += stride) own_out[i] = in[i];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int r = p < rank ? p : p + 1;
            const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
            uint4* dst = out + (long long)r * shard_packs;
            for (int i = q0_p + at; i < shard_packs; i += stride) dst[i] = ld_relaxed_sys4(theirs + i);
        }
    }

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

}  // namespace

// Split-phase RS-only Phase 1 (stage): packs 3 peers' block-distributed quarters with +halo_rows causal overlap into
// send[slot], rings C_SEQ (mode 11 = RS_ONLY) for chunk 0 and C_RSAG_P1_1 for chunk 1. Supports arbitrary m_sl >= 4*halo.
extern "C" __global__ void __launch_bounds__(512) roce_rs_bf16_halo_stage(
    const uint4* in, int row_packs, int m_sl, int halo_rows, int rank, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int q_max = (m_sl + 3) >> 2;
    const int q_ext = q_max + halo_rows;
    const int q_packs = q_ext * row_packs;
    const long long total_bytes = (long long)4 * q_packs * 16;
    if (world != 4 || m_sl < 4 || m_sl < 4 * halo_rows || q_packs < 4 || (q_packs & 1) != 0 || total_bytes > slot_bytes) {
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
    const int k_tot = q_packs >> 1;
    const int k0 = (k_tot + 1) >> 1;
    const int q0_p = k0 << 1;

    uint32_t* bar_s0 = counters + K_RSAG_BAR_BASE + 0 * K_CLASSES + klass;
    uint32_t* bar_s1 = counters + K_RSAG_BAR_BASE + 1 * K_CLASSES + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int q = p < rank ? p : p + 1;
        uint4* dst_q = mine + (long long)q * q_packs;
        for (int i = at; i < q0_p; i += stride) {
            const int row_in_q = i / row_packs;
            const int col_p = i - row_in_q * row_packs;
            const int srow = rs_halo_src_row(q, row_in_q, m_sl, halo_rows);
            dst_q[i] = srow >= 0 ? in[(long long)srow * row_packs + col_p] : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s0) + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, ((uint32_t)total_bytes) | RSAG_MODE_RS_ONLY);
            st_relaxed_sys(ctrl + C_RSAG_SEQ + slot, seq);
            st_relaxed_sys(ctrl + C_RSAG_GEN + slot, rgen);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }

#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int q = p < rank ? p : p + 1;
        uint4* dst_q = mine + (long long)q * q_packs;
        for (int i = q0_p + at; i < q_packs; i += stride) {
            const int row_in_q = i / row_packs;
            const int col_p = i - row_in_q * row_packs;
            const int srow = rs_halo_src_row(q, row_in_q, m_sl, halo_rows);
            dst_q[i] = srow >= 0 ? in[(long long)srow * row_packs + col_p] : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s1) + 1u) % gridDim.x == 0u) {
            fence_sys();
            st_relaxed_sys(ctrl + C_RSAG_P1_1 + slot, rtag);
        }
    }
}

// Split-phase RS-only Phase 2 (wait + canonical (0+1+2+3) FP32->BF16 reduce into out + advance epoch).
// Supports strided column scatter (`out_row_stride_packs >= row_packs`), unaligned `m_sl`, and 0-RTT causal halo placement.
extern "C" __global__ void __launch_bounds__(512, 2) roce_rs_bf16_halo_wait_reduce(
    const uint4* in, uint4* out, int out_row_stride_packs, int row_packs, int m_sl, int halo_rows,
    int rank, char* recv, char* flags, uint32_t* ctrl, long long slot_bytes, uint32_t* counters,
    int klass, uint32_t spin_limit, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int q_base = m_sl >> 2;
    const int q_rem = m_sl & 3;
    const int q_own = q_base + (rank < q_rem ? 1 : 0);
    const int q_max = (m_sl + 3) >> 2;
    const int q_ext = q_max + halo_rows;
    const int q_packs = q_ext * row_packs;
    const long long total_bytes = (long long)4 * q_packs * 16;
    if (world != 4 || m_sl < 4 || m_sl < 4 * halo_rows || q_packs < 4 || (q_packs & 1) != 0 || total_bytes > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int k_tot = q_packs >> 1;
    const int k0 = (k_tot + 1) >> 1;
    const int q0_p = k0 << 1;
    uint32_t* bar_tail = counters + K_RSAG_BAR_BASE + 4 * K_CLASSES + klass;

    rsag_wait_flags(flags, slot, 0, 0, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = at; i < q0_p; i += stride) {
            const int row_in_q = i / row_packs;
            const int col_p = i - row_in_q * row_packs;
            const int srow = rs_halo_src_row(rank, row_in_q, m_sl, halo_rows);
            if (srow < 0) continue;
            const uint4 res = rsag_reduce_quarter_bf16x8(
                in[(long long)srow * row_packs + col_p], rank, i, 0, recv, slot, slot_bytes);
            const int drow = rs_halo_dst_row(rank, row_in_q, q_own, halo_rows);
            out[(long long)drow * out_row_stride_packs + col_p] = res;
        }
    }

    rsag_wait_flags(flags, slot, 1, 0, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        for (int i = q0_p + at; i < q_packs; i += stride) {
            const int row_in_q = i / row_packs;
            const int col_p = i - row_in_q * row_packs;
            const int srow = rs_halo_src_row(rank, row_in_q, m_sl, halo_rows);
            if (srow < 0) continue;
            const uint4 res = rsag_reduce_quarter_bf16x8(
                in[(long long)srow * row_packs + col_p], rank, i, 0, recv, slot, slot_bytes);
            const int drow = rs_halo_dst_row(rank, row_in_q, q_own, halo_rows);
            out[(long long)drow * out_row_stride_packs + col_p] = res;
        }
    }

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

// Monolithic block-distributed AG-only (0.75N, 0.375N/rail) for arbitrary m_sl >= 4: each rank stages its exact
// `q_own = (m_sl / 4) + (rank < m_sl % 4)` rows (zero-padded to `q_max = ceil(m_sl / 4)` with zero OOB reads)
// and gathers every rank's real rows contiguously into `out[0 .. m_sl * row_packs)`.
extern "C" __global__ void __launch_bounds__(512) roce_ag_rows(
    const uint4* in, uint4* out, int row_packs, int m_sl, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int q_base = m_sl >> 2;
    const int q_rem = m_sl & 3;
    const int q_max = (m_sl + 3) >> 2;
    const int shard_packs = q_max * row_packs;
    if (world != 4 || row_packs <= 0 || m_sl < 4 || shard_packs < 4 || (shard_packs & 1) != 0 ||
        (long long)shard_packs * 16 > slot_bytes) {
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
    const int q0_p = (((shard_packs >> 1) + 1) >> 1) << 1;
    const int my_packs = (q_base + (rank < q_rem ? 1 : 0)) * row_packs;

    uint32_t* bar_s0 = counters + K_RSAG_BAR_BASE + 0 * K_CLASSES + klass;
    uint32_t* bar_s1 = counters + K_RSAG_BAR_BASE + 1 * K_CLASSES + klass;
    uint32_t* bar_tail = counters + K_RSAG_BAR_BASE + 4 * K_CLASSES + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    for (int i = at; i < q0_p; i += stride) mine[i] = i < my_packs ? in[i] : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s0) + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, ((uint32_t)shard_packs * 16u) | RSAG_MODE_AG_ONLY);
            st_relaxed_sys(ctrl + C_RSAG_SEQ + slot, seq);
            st_relaxed_sys(ctrl + C_RSAG_GEN + slot, rgen);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }

    for (int i = q0_p + at; i < shard_packs; i += stride) mine[i] = i < my_packs ? in[i] : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s1) + 1u) % gridDim.x == 0u) {
            fence_sys();
            st_relaxed_sys(ctrl + C_RSAG_P2_1 + slot, rtag);
        }
    }

    const long long own_off = (long long)(rank * q_base + (rank < q_rem ? rank : q_rem)) * row_packs;
    rsag_wait_flags(flags, slot, 0, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        const int own_hi0 = q0_p < my_packs ? q0_p : my_packs;
        uint4* own_dst = out + own_off;
        for (int i = at; i < own_hi0; i += stride) own_dst[i] = in[i];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int r = p < rank ? p : p + 1;
            const int r_packs = (q_base + (r < q_rem ? 1 : 0)) * row_packs;
            const int r_hi0 = q0_p < r_packs ? q0_p : r_packs;
            const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
            uint4* dst = out + (long long)(r * q_base + (r < q_rem ? r : q_rem)) * row_packs;
            for (int i = at; i < r_hi0; i += stride) dst[i] = ld_relaxed_sys4(theirs + i);
        }
    }

    rsag_wait_flags(flags, slot, 1, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
        uint4* own_dst = out + own_off;
        for (int i = q0_p + at; i < my_packs; i += stride) own_dst[i] = in[i];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int r = p < rank ? p : p + 1;
            const int r_packs = (q_base + (r < q_rem ? 1 : 0)) * row_packs;
            const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
            uint4* dst = out + (long long)(r * q_base + (r < q_rem ? r : q_rem)) * row_packs;
            for (int i = q0_p + at; i < r_packs; i += stride) dst[i] = ld_relaxed_sys4(theirs + i);
        }
    }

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

// Monolithic AG-only (0.75N, 0.375N/rail): gathers each rank's contiguous `shard_packs * 16` bytes into
// rank-ordered `out[r * shard_packs .. (r + 1) * shard_packs)`. Single-stream launch (Main or Side.hi).
extern "C" __global__ void __launch_bounds__(512) roce_ag_bytes(
    const uint4* in, uint4* out, int shard_packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)n_hca;
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    if (world != 4 || shard_packs < 4 || (shard_packs & 1) != 0 || (long long)shard_packs * 16 > slot_bytes) {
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
    const int k_tot = shard_packs >> 1;
    const int q0_p = ((k_tot + 1) >> 1) << 1;

    ag_bytes_stage_impl(in, shard_packs, send, ctrl, slot_bytes, counters, klass, seq, rgen, slot, rtag, at, stride, q0_p);
    ag_bytes_wait_gather_impl(in, out, shard_packs, rank, recv, flags, ctrl, slot_bytes, counters, klass, spin_limit,
                              seq, rgen, slot, at, stride, q0_p);
}

// Split-phase AG-only Phase 1 (stage): copies local shard into send[slot] and rings P2 doorbells.
extern "C" __global__ void __launch_bounds__(512) roce_ag_bytes_stage(
    const uint4* in, uint4* out, int shard_packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)out; (void)rank; (void)recv; (void)flags; (void)spin_limit; (void)n_hca;
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    if (world != 4 || shard_packs < 4 || (shard_packs & 1) != 0 || (long long)shard_packs * 16 > slot_bytes) {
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
    const int k_tot = shard_packs >> 1;
    const int q0_p = ((k_tot + 1) >> 1) << 1;

    ag_bytes_stage_impl(in, shard_packs, send, ctrl, slot_bytes, counters, klass, seq, rgen, slot, rtag, at, stride, q0_p);
}

// Split-phase AG-only Phase 2 (wait + gather + advance epoch).
extern "C" __global__ void __launch_bounds__(512) roce_ag_bytes_wait_gather(
    const uint4* in, uint4* out, int shard_packs, int rank, char* recv, char* flags, char* send,
    uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, uint32_t spin_limit, int n_hca, int world) {
    (void)send; (void)n_hca;
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    if (world != 4 || shard_packs < 4 || (shard_packs & 1) != 0 || (long long)shard_packs * 16 > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int k_tot = shard_packs >> 1;
    const int q0_p = ((k_tot + 1) >> 1) << 1;

    ag_bytes_wait_gather_impl(in, out, shard_packs, rank, recv, flags, ctrl, slot_bytes, counters, klass, spin_limit,
                              seq, rgen, slot, at, stride, q0_p);
}

// Half-BW MoE input AG(Xq + Xsc + pick + wts) argument struct (matches RoceAgXqArgs in roce.zig byte-for-byte).
struct RoceAgXqArgs {
    const uint4* xq_in;     // local SP E4M3 Xq [m_sub_sp, K]
    const uint4* xsc_in;    // local SP UE8M0 Xsc [m_sub_sp]
    const uint4* pick_in;   // local SP i32 pick [m_sub_sp, 8] (32B/row = 2 uint4)
    const uint4* wts_in;    // local SP f32 wts [m_sub_sp, 8] (32B/row = 2 uint4)
    uint4* xq_out;          // global E4M3 Xq [n_total, K]
    uint4* xsc_out;         // global UE8M0 Xsc [n_total]
    uint4* pick_out;        // global i32 pick [n_total, 8]
    uint4* wts_out;         // global f32 wts [n_total, 8]
    int row_packs;          // K / 16 (288 for K = 4608)
    int m_sub_sp;           // SP rows in [sl_start .. sl_end) (multiple of 32)
    int sl_start;           // first 2048-row slice index
    int n_total;            // total global rows n
};

namespace {

__device__ __forceinline__ uint4 ag_xq_load_pack(const RoceAgXqArgs& a, int i, int xq_packs, int xsc_packs,
                                                 int xsc_end_p, int pick_end_p) {
    if (i < xq_packs) return a.xq_in[i];
    if (i < xsc_end_p) {
        const int u = i - xq_packs;
        return u < xsc_packs ? a.xsc_in[u] : make_uint4(0u, 0u, 0u, 0u);
    }
    if (i < pick_end_p) return a.pick_in[i - xsc_end_p];
    return a.wts_in[i - pick_end_p];
}

__device__ __forceinline__ int ag_xq_global_row(int j, int r, int sl_start, int n_total) {
    const int rel_sl = j >> 9;           // non-final slices have exactly 512 SP rows
    const int off_in_q = j - (rel_sl << 9);
    const int sl = sl_start + rel_sl;
    const int r0_sl = sl << 11;          // sl * 2048
    const int rem_tot = n_total - r0_sl;
    const int m_sl = rem_tot < 2048 ? rem_tot : 2048;
    const int q_base = m_sl >> 2;
    const int q_rem = m_sl & 3;
    const int q_own = q_base + (r < q_rem ? 1 : 0);
    if (off_in_q >= q_own) return -1;
    const int r_start = r * q_base + (r < q_rem ? r : q_rem);
    return r0_sl + r_start + off_in_q;
}

}  // namespace

// Split-phase Half-BW AG(Xq + Xsc + pick + wts) Phase 1 (stage): packs local SP shard into send[slot] and rings P2 doorbells.
extern "C" __global__ void __launch_bounds__(512) roce_ag_xq_stage(
    const RoceAgXqArgs a, char* send, uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int klass, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int xq_packs = a.m_sub_sp * a.row_packs;
    const int xsc_packs = a.m_sub_sp >> 4;
    const int xsc_pad_packs = ((a.m_sub_sp + 255) & ~255) >> 4;
    const int xsc_end_p = xq_packs + xsc_pad_packs;
    const int pick_end_p = xsc_end_p + a.m_sub_sp * 2;
    const int shard_packs = pick_end_p + a.m_sub_sp * 2;
    if (world != 4 || (a.m_sub_sp & 31) != 0 || shard_packs < 4 || (shard_packs & 1) != 0 ||
        (long long)shard_packs * 16 > slot_bytes) {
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
    const int q0_p = (((shard_packs >> 1) + 1) >> 1) << 1;

    uint32_t* bar_s0 = counters + K_RSAG_BAR_BASE + 0 * K_CLASSES + klass;
    uint32_t* bar_s1 = counters + K_RSAG_BAR_BASE + 1 * K_CLASSES + klass;
    uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);

    for (int i = at; i < q0_p; i += stride) {
        mine[i] = ag_xq_load_pack(a, i, xq_packs, xsc_packs, xsc_end_p, pick_end_p);
    }
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s0) + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES + slot, ((uint32_t)shard_packs * 16u) | RSAG_MODE_AG_ONLY);
            st_relaxed_sys(ctrl + C_RSAG_SEQ + slot, seq);
            st_relaxed_sys(ctrl + C_RSAG_GEN + slot, rgen);
            fence_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }

    for (int i = q0_p + at; i < shard_packs; i += stride) {
        mine[i] = ag_xq_load_pack(a, i, xq_packs, xsc_packs, xsc_end_p, pick_end_p);
    }
    __syncthreads();
    if (tid == 0) {
        fence_sys();
        if (gridDim.x == 1 || (arrive(bar_s1) + 1u) % gridDim.x == 0u) {
            fence_sys();
            st_relaxed_sys(ctrl + C_RSAG_P2_1 + slot, rtag);
        }
    }
}

// Split-phase Half-BW AG(Xq + Xsc + pick + wts) Phase 2 (wait + unpack into global row order + advance epoch).
extern "C" __global__ void __launch_bounds__(512) roce_ag_xq_wait_unpack(
    const RoceAgXqArgs a, int rank, char* recv, char* flags, uint32_t* ctrl, long long slot_bytes,
    uint32_t* counters, int klass, uint32_t spin_limit, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int xq_packs = a.m_sub_sp * a.row_packs;
    const int xsc_packs = a.m_sub_sp >> 4;
    const int xsc_pad_packs = ((a.m_sub_sp + 255) & ~255) >> 4;
    const int xsc_end_p = xq_packs + xsc_pad_packs;
    const int pick_end_p = xsc_end_p + a.m_sub_sp * 2;
    const int shard_packs = pick_end_p + a.m_sub_sp * 2;
    if (world != 4 || (a.m_sub_sp & 31) != 0 || shard_packs < 4 || (shard_packs & 1) != 0 ||
        (long long)shard_packs * 16 > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int q0_p = (((shard_packs >> 1) + 1) >> 1) << 1;
    uint32_t* bar_tail = counters + K_RSAG_BAR_BASE + 4 * K_CLASSES + klass;

    const auto unpack_range = [&](int lo, int hi) {
        // 1. Xq packs in [lo, min(hi, xq_packs))
        const int xq_hi = hi < xq_packs ? hi : xq_packs;
        for (int i = lo + at; i < xq_hi; i += stride) {
            const int j = i / a.row_packs;
            const int col_p = i - j * a.row_packs;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int grow = ag_xq_global_row(j, r, a.sl_start, a.n_total);
                if (grow < 0) continue;
                uint4 v;
                if (r == rank) {
                    v = a.xq_in[i];
                } else {
                    const int p = r < rank ? r : r - 1;
                    const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
                    v = ld_relaxed_sys4(theirs + i);
                }
                a.xq_out[(long long)grow * a.row_packs + col_p] = v;
            }
        }
        // 2. Xsc packs (16 consecutive SP rows per uint4 pack, all within the same slice & rank)
        uint8_t* xsc_out_b = reinterpret_cast<uint8_t*>(a.xsc_out);
        const int xsc_lo = lo > xq_packs ? lo : xq_packs;
        const int xsc_hi = hi < (xq_packs + xsc_packs) ? hi : (xq_packs + xsc_packs);
        for (int i = xsc_lo + at; i < xsc_hi; i += stride) {
            const int jp = i - xq_packs;
            const int j0 = jp << 4;
            const int rel_sl = j0 >> 9;
            const int off0 = j0 & 511;
            const int r0_sl = (a.sl_start + rel_sl) << 11;
            const int rem_tot = a.n_total - r0_sl;
            const int m_sl = rem_tot < 2048 ? rem_tot : 2048;
            const int q_base = m_sl >> 2;
            const int q_rem = m_sl & 3;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int q_own = q_base + (r < q_rem ? 1 : 0);
                const int valid = q_own - off0;
                if (valid <= 0) continue;
                const int grow0 = r0_sl + r * q_base + (r < q_rem ? r : q_rem) + off0;
                uint4 v;
                if (r == rank) {
                    v = a.xsc_in[jp];
                } else {
                    const int p = r < rank ? r : r - 1;
                    const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
                    v = ld_relaxed_sys4(theirs + i);
                }
                if ((grow0 & 15) == 0 && valid >= 16) {
                    a.xsc_out[grow0 >> 4] = v;
                } else {
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    const int cnt = valid < 16 ? valid : 16;
                    for (int b = 0; b < cnt; ++b) {
                        xsc_out_b[grow0 + b] = static_cast<uint8_t>((w[b >> 2] >> ((b & 3) * 8)) & 0xffu);
                    }
                }
            }
        }
        // 3. pick packs (2 uint4 packs = 32B per row)
        const int pick_lo = lo > xsc_end_p ? lo : xsc_end_p;
        const int pick_hi = hi < pick_end_p ? hi : pick_end_p;
        for (int i = pick_lo + at; i < pick_hi; i += stride) {
            const int u = i - xsc_end_p;
            const int j = u >> 1, sub = u & 1;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int grow = ag_xq_global_row(j, r, a.sl_start, a.n_total);
                if (grow < 0) continue;
                uint4 v;
                if (r == rank) {
                    v = a.pick_in[u];
                } else {
                    const int p = r < rank ? r : r - 1;
                    const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
                    v = ld_relaxed_sys4(theirs + i);
                }
                a.pick_out[(long long)grow * 2 + sub] = v;
            }
        }
        // 4. wts packs (2 uint4 packs = 32B per row)
        const int wts_lo = lo > pick_end_p ? lo : pick_end_p;
        const int wts_hi = hi < shard_packs ? hi : shard_packs;
        for (int i = wts_lo + at; i < wts_hi; i += stride) {
            const int u = i - pick_end_p;
            const int j = u >> 1, sub = u & 1;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int grow = ag_xq_global_row(j, r, a.sl_start, a.n_total);
                if (grow < 0) continue;
                uint4 v;
                if (r == rank) {
                    v = a.wts_in[u];
                } else {
                    const int p = r < rank ? r : r - 1;
                    const uint4* theirs = reinterpret_cast<const uint4*>(recv + ((long long)slot * 3 + p) * slot_bytes);
                    v = ld_relaxed_sys4(theirs + i);
                }
                a.wts_out[(long long)grow * 2 + sub] = v;
            }
        }
    };

    rsag_wait_flags(flags, slot, 0, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) unpack_range(0, q0_p);

    rsag_wait_flags(flags, slot, 1, 4, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) unpack_range(q0_p, shard_packs);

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

// Direct-to-send RS-only Phase 1 doorbell (1 CTA, 1 thread): after `tf_exl3_combine_band_bf16_sp_direct` writes all
// 4 rank quarters directly into send[slot], flushes GPU stores to system scope and rings BOTH P1(0) and P1(1).
extern "C" __global__ void __launch_bounds__(32) roce_rs_direct_doorbell(
    int total_bytes, uint32_t* ctrl, long long slot_bytes, uint32_t* counters, int world) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    if (world != 4 || total_bytes < 256 || (total_bytes & 127) != 0 || (long long)total_bytes > slot_bytes) {
        const uint32_t err_tag = error_tag_u32(seq);
        st_relaxed_sys(ctrl + C_ERROR, err_tag);
        st_release_gpu(counters + K_POISON, err_tag);
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const uint32_t rtag = (rgen << 2) | slot;
    fence_sys();
    st_relaxed_sys(ctrl + C_NBYTES + slot, ((uint32_t)total_bytes) | RSAG_MODE_RS_ONLY);
    st_relaxed_sys(ctrl + C_RSAG_SEQ + slot, seq);
    st_relaxed_sys(ctrl + C_RSAG_GEN + slot, rgen);
    fence_sys();
    st_relaxed_sys(ctrl + C_SEQ, seq);
    fence_sys();
    st_relaxed_sys(ctrl + C_RSAG_P1_1 + slot, rtag);
}

// Direct-to-send band-pipelined RS-only Phase 2 (wait + canonical (0+1+2+3) FP32->BF16 reduce from send[slot][rank]
// + 3 peers in recv[slot] + multi-slice 0-RTT causal halo scatter into out[:, col0_packs .. col0_packs + sub_row_packs)).
extern "C" __global__ void __launch_bounds__(512, 2) roce_rs_band_wait_reduce(
    uint4* out, int out_row_stride_packs, int col0_packs, int sub_row_packs, int q_tot_ext, int q_last,
    int num_slices, int rank, char* recv, char* flags, char* send, uint32_t* ctrl, long long slot_bytes,
    uint32_t* counters, int klass, uint32_t spin_limit, int world) {
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;
    const uint32_t seq = next_seq_u32(ld_relaxed_gpu(counters + K_EPOCH));
    const int q_packs = q_tot_ext * sub_row_packs;
    const long long total_bytes = (long long)4 * q_packs * 16;
    if (world != 4 || sub_row_packs <= 0 || q_tot_ext <= 0 || num_slices <= 0 ||
        q_packs < 4 || (q_packs & 1) != 0 || total_bytes > slot_bytes) {
        if (tid == 0 && blockIdx.x == 0) {
            const uint32_t err_tag = error_tag_u32(seq);
            st_relaxed_sys(ctrl + C_ERROR, err_tag);
            st_release_gpu(counters + K_POISON, err_tag);
        }
        return;
    }
    const uint32_t rgen = next_rgen_u30(ld_relaxed_gpu(counters + K_RSAG_GEN));
    const uint32_t slot = seq & 3u;
    const int at = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    const int q0_p = (((q_packs >> 1) + 1) >> 1) << 1;
    uint32_t* bar_tail = counters + K_RSAG_BAR_BASE + 4 * K_CLASSES + klass;
    const uint4* own_send = reinterpret_cast<const uint4*>(send + (long long)slot * slot_bytes) + (long long)rank * q_packs;

    const auto reduce_range = [&](int lo, int hi) {
        for (int i = lo + at; i < hi; i += stride) {
            const int q_row = i / sub_row_packs;
            const int col_p = i - q_row * sub_row_packs;
            const int sl = q_row / 515;
            const int row_in_q = q_row - sl * 515;
            const int q_sl = (sl + 1 < num_slices) ? 512 : q_last;
            if (row_in_q >= q_sl + 3) continue;
            const int drow = sl * 515 + ((rank == 0 && row_in_q < 3) ? (q_sl + 3 + row_in_q) : row_in_q);
            const uint4 res = rsag_reduce_quarter_bf16x8(ld_relaxed_sys4(own_send + i), rank, i, 0, recv, slot, slot_bytes);
            out[(long long)drow * out_row_stride_packs + col0_packs + col_p] = res;
        }
    };

    rsag_wait_flags(flags, slot, 0, 0, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) reduce_range(0, q0_p);

    rsag_wait_flags(flags, slot, 1, 0, seq, ctrl, counters, spin_limit);
    if (ld_relaxed_gpu(counters + K_POISON) == 0u) reduce_range(q0_p, q_packs);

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
