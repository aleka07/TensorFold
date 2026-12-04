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
// Single-stripe fast path threshold: <= 16 KiB (1024 x 16B packs) uses stripe 0 only (must match roce_layout.zig).
constexpr int SINGLE_STRIPE_MAX_PACKS = 1024;
// counters (device memory, u32): epoch, poison, stage[K_CLASSES], tail[K_CLASSES],
// then rsag_gen (14) and 5 RS+AG arrival barriers x K_CLASSES (15..44 <= 64).
constexpr int K_EPOCH = 0, K_POISON = 1, K_CLASSES = 6;
constexpr int K_RSAG_GEN = 14, K_RSAG_BAR_BASE = 15;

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
