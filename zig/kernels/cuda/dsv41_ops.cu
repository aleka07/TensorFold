// DeepSeek-V4.1 (zig/src/families/dsv41): the torch casts its served forward makes that torch_ops/ does not have.
// Built like torch_ops (no fast math, --fmad=false --ftz=false); raw device pointers, the caller's stream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

// `.float()` of fp16 values (exact): the MoE gate's weights before torch's fp32 GEMM (model.py moe, prompt rows).
extern "C" __global__ void tf_ds_f16_to_f32_kernel(const __half* input, float* output, uint64_t count) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) output[i] = __half2float(input[i]);
}

// Comm.sum of two ranks' fp32 partials, then `.to(bf16)`: acc = g0 + g1 (one fp32 add, rank order), rounded to nearest
// even into bf16 (model.py engram_apply: comm.sum(mm(engram_wkv, e, F32)).to(BF16)).
extern "C" __global__ void tf_ds_add2_bf16_kernel(const float* g0, const float* g1, __nv_bfloat16* output,
                                                  uint64_t count) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) output[i] = __float2bfloat16_rn(__fadd_rn(g0[i], g1[i]));
}

// A profile's GPU clock (ns, %globaltimer) when the stream reaches it, appended with its tag: buf[0] the count (reset
// first when `reset`), then (clock, tag) pairs, at most `cap` (round phase timing; in a graph like any kernel).
extern "C" __global__ void tf_ds_clock_kernel(uint64_t* buf, uint32_t tag, uint32_t reset, uint32_t cap) {
    if (threadIdx.x == 0) {
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        const uint64_t i = reset ? 0 : buf[0];
        if (i < cap) {
            buf[1 + 2 * i] = t;
            buf[2 + 2 * i] = tag;
            buf[0] = i + 1;
        }
    }
}

// torch's keys.topk(k, sorted=False).values for the indexer's int64 keys, a row a block (1024 threads): the k largest
// values are one multiset whatever the order (the keys are unique: score bits above, inverted index below), and
// _topk_finish sorts their indices. A radix select finds the k-th largest key (eight 8-bit digits from the top, signed
// order); every key above it is written to top [rows, k], then copies of it fill the rest (in no particular order).
// keys [rows, n] (row stride ks).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_topk_i64_kernel(const long long* keys, long long ks, int n, int k,
                                                                           long long* top) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned long long prefix_s, mask_s;
    __shared__ int want_s, count_s;
    const long long* row = keys + (long long)blockIdx.x * ks;
    long long* out = top + (long long)blockIdx.x * k;
    if (threadIdx.x == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        count_s = 0;
    }
    __syncthreads();
    for (int d = 7; d >= 0; --d) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned long long prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned long long u = (unsigned long long)row[i] ^ 0x8000000000000000ull;
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int want = want_s;
            int b = 255;
            for (; b > 0; --b) {
                if ((int)hist[b] >= want) break;
                want -= (int)hist[b];
            }
            want_s = want;
            prefix_s = prefix | ((unsigned long long)b << (8 * d));
            mask_s = mask | (0xffull << (8 * d));
        }
        __syncthreads();
    }
    const unsigned long long kth = prefix_s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned long long u = (unsigned long long)row[i] ^ 0x8000000000000000ull;
        if (u > kth) out[atomicAdd(&count_s, 1)] = row[i];   // fewer than k
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned long long u = (unsigned long long)row[i] ^ 0x8000000000000000ull;
        if (u == kth) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) out[at] = row[i];
        }
    }
}

// t[idx] = rows of whole rows (index_put_ with distinct indices: the window ring's and the positional store's slots):
// dst row idx[r] = src row r, `bytes` bytes a row (16-byte words when the rows are aligned so), a row a block.
extern "C" __global__ void tf_ds_scatter_rows_kernel(const uint8_t* src, long long src_ld, const long long* idx,
                                                     uint8_t* dst, long long dst_ld, long long bytes, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* s = src + (long long)r * src_ld;
    uint8_t* d = dst + idx[r] * dst_ld;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)bytes) & 15) == 0) {
        const uint4* s4 = (const uint4*)s;
        uint4* d4 = (uint4*)d;
        for (long long j = threadIdx.x; j < bytes / 16; j += blockDim.x) d4[j] = s4[j];
    } else {
        for (long long j = threadIdx.x; j < bytes; j += blockDim.x) d[j] = s[j];
    }
}

// topk_indices' key of score x at column j as an unsigned integer in the keys' signed order: x's bits (-0 as +0, as
// score + 0.0 makes it), ordered as signed integers, above the inverted column.
__device__ __forceinline__ unsigned long long tf_ds_score_key(float x, int j) {
    unsigned int bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;                        // + 0.0
    const int sb = (int)bits;
    const int ordered = sb < 0 ? (sb ^ 0x7FFFFFFF) : sb;
    const unsigned long long key = ((unsigned long long)(long long)ordered << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned int)j);
    return key ^ 0x8000000000000000ull;                       // signed order as unsigned
}

// kernels.topk_indices(score, k), then torch.where(top < vis, top, -1) (model.py attention_k, the candidate pool's
// layers), a row a block (1024 threads): each score's int64 key (its bits, -0 as +0 (score + 0.0), ordered as signed
// integers, above the inverted column: a total order, ties to the lower column), the k largest keys by a radix select
// (eight 8-bit digits from the top), their columns ascending (a bitonic sort), a column at or past vis[r] as -1.
// score [rows, n] fp32 (row stride ss), vis [rows] int64, out [rows, k] int64; k <= 2048 and k <= n (the candidate
// pool's top blocks: k = 2048).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_topk_indices_kernel(const float* score, long long ss, int n,
                                                                              int k, const long long* vis,
                                                                              long long* out) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned long long prefix_s, mask_s;
    __shared__ int want_s, count_s;
    __shared__ long long cols[2048];
    const float* row = score + (long long)blockIdx.x * ss;
    if (threadIdx.x == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        count_s = 0;
    }
    __syncthreads();
    for (int d = 7; d >= 0; --d) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned long long prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned long long u = tf_ds_score_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int want = want_s;
            int b = 255;
            for (; b > 0; --b) {
                if ((int)hist[b] >= want) break;
                want -= (int)hist[b];
            }
            want_s = want;
            prefix_s = prefix | ((unsigned long long)b << (8 * d));
            mask_s = mask | (0xffull << (8 * d));
        }
        __syncthreads();
    }
    const unsigned long long kth = prefix_s;   // the keys are unique: exactly k at or above it
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (tf_ds_score_key(row[i], i) >= kth) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) cols[at] = i;
        }
    }
    int p = 1;
    while (p < k) p <<= 1;
    for (int i = k + threadIdx.x; i < p; i += blockDim.x) cols[i] = 0x7FFFFFFFFFFFFFFFll;
    for (int size = 2; size <= p; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < p; i += blockDim.x) {   // (p up to 2048: two elements a thread)
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;
                    const long long a = cols[i], b = cols[j];
                    if ((a > b) == up) {
                        cols[i] = b;
                        cols[j] = a;
                    }
                }
            }
        }
    }
    __syncthreads();
    const long long v = vis[blockIdx.x];
    long long* o = out + (long long)blockIdx.x * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = cols[i] < v ? cols[i] : -1;
}

// The next kernels' weights touched into L2 ahead of them (the served build's paced l2_prefetch, as its trace shows it:
// a block of 128 threads on a stream of its own, up to 16 ranges a launch): every 128-byte line of each range, the
// ranges in order. It writes nothing.
struct TfDsPrefetch {
    const char* ptr[16];
    unsigned long long bytes[16];
    int n;
};
// The served paced prefetch (exl3/l2_prefetch.cu, its decode settings): after delay_ns (a gather's staging kernel
// launched beside it first runs undisturbed), one block issues a wave of blockDim 8 KiB bulk L2 prefetches every
// wave_ns, the ranges in order, so DRAM's queue holds about a wave and the latency-bound kernels running beside keep
// most of their load latency. Each range starts on a chunk of its own; its bytes are cut to whole 16-byte units.
// wave_ns 0: every chunk at once from the grid's blocks. Writes nothing.
extern "C" __global__ void __launch_bounds__(128) tf_ds_l2_prefetch_kernel(TfDsPrefetch a, long long delay_ns, long long wave_ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const long long chunk = 8 << 10;
    if (delay_ns > 0) {
        unsigned long long t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        for (;;) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 >= (unsigned long long)delay_ns) break;
            __nanosleep(500);
        }
    }
    long long end[16];
    long long total = 0;
    for (int t = 0; t < a.n; ++t) {
        total += ((long long)(a.bytes[t] / 16 * 16) + chunk - 1) / chunk;
        end[t] = total;
    }
    const long long stride = (long long)gridDim.x * blockDim.x;
    int r = 0;
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    long long wave = 0;
    for (long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x; c - threadIdx.x < total; c += stride) {
        if (wave_ns > 0) {
            __syncthreads();
            if (threadIdx.x == 0) {
                for (;;) {
                    unsigned long long t;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                    if (t - t0 >= (unsigned long long)(wave * wave_ns)) break;
                    __nanosleep(256);
                }
            }
            __syncthreads();
            ++wave;
        }
        if (c >= total) continue;
        while (c >= end[r]) ++r;
        const long long off = (c - (r ? end[r - 1] : 0)) * chunk;
        const long long left = (long long)(a.bytes[r] / 16 * 16) - off;
        const unsigned size = (unsigned)(left < chunk ? left : chunk);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.ptr[r] + off), "r"(size) : "memory");
    }
#else
    const unsigned long long step = (unsigned long long)blockDim.x * gridDim.x * 128ull;
    for (int t = 0; t < a.n; ++t) {
        for (unsigned long long off = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 128ull; off < a.bytes[t]; off += step)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ptr[t] + off));
    }
#endif
}

// The indexer's selection when its top-k takes every key it scans (nb <= index_topk): kernels.topk_indices of all nb
// keys is 0 .. nb - 1 whatever the scores, then the visible mask: out[r, j] = j if j < vis[r] else -1. vis [rows] int64,
// out [rows, nb] int64; grid (blocks, rows).
extern "C" __global__ void tf_ds_iota_vis_kernel(const long long* vis, long long* out, int nb) {
    const int r = blockIdx.y;
    const long long v = vis[r];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nb; j += gridDim.x * blockDim.x) {
        out[(long long)r * nb + j] = j < v ? (long long)j : -1;
    }
}

// rounds.py _candidates_fast where the pool takes every block (contexts up to nblocks * bsize keys): a row's block mask
// (torch's bool, as u8) = the block's maximum (amax: a NaN wins) above -inf, or the block is the row's newest,
// (vis - 1) // bsize (floor division). score [rows, nb * bsize] fp32 (row stride ss), vis [rows], out [rows, nb] (row
// stride os); grid (blocks, rows).
extern "C" __global__ void tf_ds_cand_fast_kernel(const float* score, long long ss, int nb, int bsize,
                                                  const long long* vis, uint8_t* out, long long os) {
    const int r = blockIdx.y;
    const long long t = vis[r] - 1;
    const long long last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (long long)r * ss + (long long)b * bsize;
        bool nan = false, above = false;
        for (int j = 0; j < bsize; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > -__int_as_float(0x7f800000)) above = true;
        }
        out[(long long)r * os + b] = (uint8_t)((!nan && above) || b == last);
    }
}

// model.py _candidates / rounds.py _candidate_blocks, their first step: a row's block maxima of the scores (amax over
// blocks of bsize, the last block padded with -inf, a NaN wins), its newest block, (vis - 1) // bsize (floor
// division), pinned to +inf. score [rows, width] fp32 (row stride ss), vis [rows] int64, out [rows, nb] fp32 (row
// stride os), nb = ceil(width / bsize); grid (blocks, rows).
extern "C" __global__ void tf_ds_block_max_kernel(const float* score, long long ss, int width, int bsize,
                                                  const long long* vis, float* out, long long os, int nb) {
    const int r = blockIdx.y;
    const long long t = vis[r] - 1;
    const long long last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    const float ninf = -__int_as_float(0x7f800000);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (long long)r * ss + (long long)b * bsize;
        float m = ninf;
        bool nan = false;
        for (int j = 0; j < bsize && b * bsize + j < width; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > m) m = x;
        }
        float v = nan ? __int_as_float(0x7fc00000) : m;
        if (b == last) v = __int_as_float(0x7f800000);
        out[(long long)r * os + b] = v;
    }
}

// The pool from a row's top blocks idx [rows, k] (kernels.topk_indices of the block maxima bmax [rows, nb], row stride
// bs): model.py _candidates' mask (u8 [rows, nb], row stride ms: zeros, then each picked block whose maximum is above
// -inf) and/or rounds.py _candidate_blocks' list (int32 [rows, k]: the block, or -1 when its maximum is not above -inf).
// A row a block of threads.
extern "C" __global__ void tf_ds_pool_pick_kernel(const float* bmax, long long bs, int nb, const long long* idx, int k,
                                                  uint8_t* mask, long long ms, int* cblk) {
    const int r = blockIdx.x;
    const float ninf = -__int_as_float(0x7f800000);
    if (mask != nullptr) {
        for (int b = threadIdx.x; b < nb; b += blockDim.x) mask[(long long)r * ms + b] = 0;
        __syncthreads();
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const long long c = idx[(long long)r * k + j];
        const bool ok = bmax[(long long)r * bs + c] > ninf;
        if (mask != nullptr && ok) mask[(long long)r * ms + c] = 1;
        if (cblk != nullptr) cblk[(long long)r * k + j] = ok ? (int)c : -1;
    }
}

// model.py apply_candidates: -inf at every position whose block the row's pool leaves out (mask u8 [rows, >= ceil(width
// / bsize)], row stride ms), in place. score [rows, width] fp32 (row stride ss); grid (blocks, rows).
extern "C" __global__ void tf_ds_apply_pool_kernel(float* score, long long ss, int width, int bsize, const uint8_t* mask,
                                                   long long ms) {
    const int r = blockIdx.y;
    const float ninf = -__int_as_float(0x7f800000);
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) {
        if (!mask[(long long)r * ms + j / bsize]) score[(long long)r * ss + j] = ninf;
    }
}

// Rows of n16 16-byte words: dst row r = src row r (row strides in words). torch_ops' tf_strided_copy takes a block a
// row and a byte a thread; this one a word a thread over grid (ceil(n16 / blockDim), rows). Every pointer, stride and
// row length a multiple of 16 bytes (ops.copyRows checks).
extern "C" __global__ void tf_ds_copy_rows16_kernel(const uint4* src, unsigned long long src_ld, uint4* dst,
                                                    unsigned long long dst_ld, unsigned long long n16) {
    const unsigned long long r = blockIdx.y;
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) dst[r * dst_ld + i] = src[r * src_ld + i];
}

// A greedy row's token as sampling.argmax takes it on the host (best = 0; best = i where row[i] > row[best]): the
// first index of the largest value, a NaN never larger, and 0 when the row's first value is NaN. logits [rows, n] fp32
// (row stride ld), out [rows] u32; a row a block (1024 threads).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_argmax_rows_kernel(const float* logits, unsigned long long ld,
                                                                             int n, unsigned* out) {
    const float* row = logits + (unsigned long long)blockIdx.x * ld;
    const float ninf = -__int_as_float(0x7f800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (v == v && (v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) out[blockIdx.x] = row[0] != row[0] ? 0u : (unsigned)bi;
}

// The decode plan's Track B (docs/UNIFIED-DECODE-IMPROVEMENTS.md, TF_DS_SAMPLE_CAND=1): a row's first `count` (value,
// id) in sampling.topCandidates' order (the larger value first, of equal values the lower id; +0 and -0 equal), on the
// GPU, so the host's draws read count candidates instead of the whole row. logits [rows, n] fp32 (row stride ld); out
// vals [rows, count] (the row's own values, signed zeros kept), ids [rows, count], flags [rows]: 1 when the row holds a
// NaN (no total order: the host takes the full-row path) or more ties at the cut than the tie buffer holds (2: the same).
// A row a block of 1024 threads: an exact radix select of the count-th largest key in four 8-bit passes, then the rows
// above it and the lowest ids of its ties, sorted in that order. count <= 64.
__device__ __forceinline__ unsigned cand_key(float v) {
    const unsigned u = __float_as_uint(v == 0.f ? 0.f : v);  // +0 and -0 one key
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ bool cand_before(float va, long long ia, float vb, long long ib) {
    return va > vb || (va == vb && ia < ib);
}
extern "C" __global__ void __launch_bounds__(1024) tf_ds_top_cand_rows_kernel(const float* logits, unsigned long long ld,
                                                                              int n, int count, float* vals,
                                                                              long long* ids, int* flags) {
    // (each pass's histogram is kept a warp: 32 x 256 counters; a warp's lanes that share a bin add once, by their
    // leader: the top bits of logits fall in a handful of bins, where one shared counter would serialize the row)
    constexpr int kTies = 2048, kWarps = 32;
    __shared__ unsigned whist[kWarps][256];
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask, s_left, s_above, s_ties;
    __shared__ float c_val[64];
    __shared__ int c_id[64];
    __shared__ int t_id[kTies];
    const float* row = logits + (unsigned long long)blockIdx.x * ld;
    const int k = count < n ? count : n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_left = (unsigned)k;
        s_above = 0u;
        s_ties = 0u;
    }
    // the k-th largest key, its bits from the top: a histogram of the next 8 bits among the keys matching the prefix
    // so far (the first pass also finds a NaN: the row then has no total order)
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < kWarps * 256; b += blockDim.x) (&whist[0][0])[b] = 0u;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        bool nan = false;
        // every lane of a warp runs the same trip count (__match_any_sync needs the whole warp)
        const int trips = (n + (int)blockDim.x - 1) / (int)blockDim.x;
        for (int t = 0; t < trips; t++) {
            const int i = t * (int)blockDim.x + (int)threadIdx.x;
            unsigned bin = 256u;  // none
            if (i < n) {
                const float v = row[i];
                if (shift == 24) nan |= v != v;
                const unsigned key = cand_key(v);
                if ((key & mask) == prefix) bin = (key >> shift) & 255u;
            }
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (bin != 256u && lane == __ffs(peers) - 1) atomicAdd(&whist[warp][bin], (unsigned)__popc(peers));
        }
        if (shift == 24 && __syncthreads_or(nan)) {
            if (threadIdx.x == 0) flags[blockIdx.x] = 1;
            return;
        }
        __syncthreads();
        for (int b = threadIdx.x; b < 256; b += blockDim.x) {
            unsigned sum = 0u;
            for (int w = 0; w < kWarps; w++) sum += whist[w][b];
            hist[b] = sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned left = s_left, above = 0u;
            int b = 255;
            for (; b > 0; b--) {
                if (above + hist[b] >= left) break;
                above += hist[b];
            }
            s_left = left - above;
            s_prefix = prefix | ((unsigned)b << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const unsigned cut = s_prefix;  // the k-th largest key; s_left of its ties are in the top k
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned key = cand_key(row[i]);
        if (key > cut) {
            const unsigned at = atomicAdd(&s_above, 1u);
            if (at < 64u) {
                c_val[at] = row[i];
                c_id[at] = i;
            }
        } else if (key == cut) {
            const unsigned at = atomicAdd(&s_ties, 1u);
            if (at < (unsigned)kTies) t_id[at] = i;
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const unsigned above = s_above, ties = s_ties, left = s_left;
    if (ties > (unsigned)kTies || above + left != (unsigned)k) {
        flags[blockIdx.x] = 2;
        return;
    }
    // the lowest `left` ids of the ties (selection: ties are few)
    for (unsigned j = 0; j < left; j++) {
        unsigned best = j;
        for (unsigned q = j + 1; q < ties; q++)
            if (t_id[q] < t_id[best]) best = q;
        const int tmp = t_id[j];
        t_id[j] = t_id[best];
        t_id[best] = tmp;
        c_val[above + j] = row[t_id[j]];
        c_id[above + j] = t_id[j];
    }
    // the k candidates in topCandidates' order (insertion: k <= 64)
    for (int a = 1; a < k; a++) {
        const float v = c_val[a];
        const int id = c_id[a];
        int b = a;
        while (b > 0 && cand_before(v, id, c_val[b - 1], c_id[b - 1])) {
            c_val[b] = c_val[b - 1];
            c_id[b] = c_id[b - 1];
            b--;
        }
        c_val[b] = v;
        c_id[b] = id;
    }
    for (int a = 0; a < k; a++) {
        vals[(size_t)blockIdx.x * count + a] = c_val[a];
        ids[(size_t)blockIdx.x * count + a] = c_id[a];
    }
    flags[blockIdx.x] = 0;
}

// L4b-exact: local argmax on a rank's vocabulary shard [rows, n] (global ids vocab_lo .. vocab_lo + n - 1),
// packing 16 B/row (4 x u32 = 1 float4 for all4 RDMA): [val_bits, global_id, row0_is_nan, 0].
// Matches tf_ds_argmax_rows_kernel / sampling.argmax 0-ULP including NaN and tie-breaking by lowest global id.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_local_argmax_rows_kernel(const float* logits,
                                                                                  unsigned long long ld, int n,
                                                                                  int vocab_lo, unsigned* pkt) {
    const float* row = logits + (unsigned long long)blockIdx.x * ld;
    const float ninf = -__int_as_float(0x7f800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        const int gid = vocab_lo + i;
        if (v == v && (v > bv || (v == bv && gid < bi))) {
            bv = v;
            bi = gid;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        unsigned* o = pkt + (size_t)blockIdx.x * 4;
        o[0] = __float_as_uint(bv);
        o[1] = (unsigned)bi;
        o[2] = (vocab_lo == 0 && n > 0 && row[0] != row[0]) ? 1u : 0u;
        o[3] = 0u;
    }
}

// L4b-exact: merge gathered [world, rows, 4] u32 local argmax packets into global [rows] u32.
// Independent of rank ordering in `gathered` because each packet carries exact global token id and row[0] NaN bit.
extern "C" __global__ void __launch_bounds__(256) tf_ds_merge_argmax_rows_kernel(const unsigned* gathered, int world,
                                                                                 int rows, unsigned* out) {
    const int r = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows) return;
    const float ninf = -__int_as_float(0x7f800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    bool row0_nan = false;
    for (int s = 0; s < world; ++s) {
        const unsigned* p = gathered + ((size_t)s * rows + (size_t)r) * 4;
        if (p[2] != 0u) row0_nan = true;
        const int oi = (int)p[1];
        if (oi != 0x7fffffff) {
            const float ov = __uint_as_float(p[0]);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
    }
    out[r] = row0_nan ? 0u : (unsigned)bi;
}

// L4b-exact: exact radix-select local top-K (K <= 64) on a rank's vocabulary shard [rows, n] BEFORE all4 RDMA gather.
// Packs each row into `pkt_u32` u32 words (multiple of 4 = 16B aligned, max 132 u32 = 528 B):
//   p[0] = flag (0 ok, 1 NaN, 2 > kTies local ties), p[1] = k,
//   p[2 + 2*a] = __float_as_uint(val[a]), p[2 + 2*a + 1] = (unsigned)(vocab_lo + local_id[a]).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_local_top_cand_rows_kernel(const float* logits,
                                                                                    unsigned long long ld, int n,
                                                                                    int vocab_lo, int count,
                                                                                    int pkt_u32, unsigned* pkt) {
    constexpr int kTies = 2048, kWarps = 32;
    __shared__ unsigned whist[kWarps][256];
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask, s_left, s_above, s_ties;
    __shared__ float c_val[64];
    __shared__ int c_id[64];
    __shared__ int t_id[kTies];
    const float* row = logits + (unsigned long long)blockIdx.x * ld;
    unsigned* out_p = pkt + (size_t)blockIdx.x * (size_t)pkt_u32;
    const int k = count < n ? count : n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_left = (unsigned)k;
        s_above = 0u;
        s_ties = 0u;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < kWarps * 256; b += blockDim.x) (&whist[0][0])[b] = 0u;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        bool nan = false;
        const int trips = (n + (int)blockDim.x - 1) / (int)blockDim.x;
        for (int t = 0; t < trips; t++) {
            const int i = t * (int)blockDim.x + (int)threadIdx.x;
            unsigned bin = 256u;
            if (i < n) {
                const float v = row[i];
                if (shift == 24) nan |= v != v;
                const unsigned key = cand_key(v);
                if ((key & mask) == prefix) bin = (key >> shift) & 255u;
            }
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (bin != 256u && lane == __ffs(peers) - 1) atomicAdd(&whist[warp][bin], (unsigned)__popc(peers));
        }
        if (shift == 24 && __syncthreads_or(nan)) {
            if (threadIdx.x == 0) {
                out_p[0] = 1u;
                out_p[1] = 0u;
            }
            return;
        }
        __syncthreads();
        for (int b = threadIdx.x; b < 256; b += blockDim.x) {
            unsigned sum = 0u;
            for (int w = 0; w < kWarps; w++) sum += whist[w][b];
            hist[b] = sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned left = s_left, above = 0u;
            int b = 255;
            for (; b > 0; b--) {
                if (above + hist[b] >= left) break;
                above += hist[b];
            }
            s_left = left - above;
            s_prefix = prefix | ((unsigned)b << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const unsigned cut = s_prefix;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned key = cand_key(row[i]);
        if (key > cut) {
            const unsigned at = atomicAdd(&s_above, 1u);
            if (at < 64u) {
                c_val[at] = row[i];
                c_id[at] = i;
            }
        } else if (key == cut) {
            const unsigned at = atomicAdd(&s_ties, 1u);
            if (at < (unsigned)kTies) t_id[at] = i;
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const unsigned above = s_above, ties = s_ties, left = s_left;
    if (ties > (unsigned)kTies || above + left != (unsigned)k) {
        out_p[0] = 2u;
        out_p[1] = 0u;
        return;
    }
    for (unsigned j = 0; j < left; j++) {
        unsigned best = j;
        for (unsigned q = j + 1; q < ties; q++)
            if (t_id[q] < t_id[best]) best = q;
        const int tmp = t_id[j];
        t_id[j] = t_id[best];
        t_id[best] = tmp;
        c_val[above + j] = row[t_id[j]];
        c_id[above + j] = t_id[j];
    }
    for (int a = 1; a < k; a++) {
        const float v = c_val[a];
        const int id = c_id[a];
        int b = a;
        while (b > 0 && cand_before(v, id, c_val[b - 1], c_id[b - 1])) {
            c_val[b] = c_val[b - 1];
            c_id[b] = c_id[b - 1];
            b--;
        }
        c_val[b] = v;
        c_id[b] = id;
    }
    out_p[0] = 0u;
    out_p[1] = (unsigned)k;
    for (int a = 0; a < k; a++) {
        out_p[2 + 2 * a] = __float_as_uint(c_val[a]);
        out_p[2 + 2 * a + 1] = (unsigned)(vocab_lo + c_id[a]);
    }
    for (int w = 2 + 2 * k; w < pkt_u32; w++) out_p[w] = 0u;
}

// L4b-exact: exact K-way merge of gathered [world, rows, pkt_u32] local top-K packets into [rows, count] vals & ids.
// 1 warp per row; shared cursor table avoids any local-memory stack frame or register spills.
extern "C" __global__ void __launch_bounds__(32) tf_ds_merge_top_cand_rows_kernel(const unsigned* gathered, int world,
                                                                                  int rows, int count, int pkt_u32,
                                                                                  float* vals, long long* ids,
                                                                                  int* flags) {
    __shared__ int pos[8];
    __shared__ int len[8];
    const int r = (int)blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    int fl = 0;
    for (int s = 0; s < world; ++s) {
        const unsigned* p = gathered + ((size_t)s * (size_t)rows + (size_t)r) * (size_t)pkt_u32;
        const int f = (int)p[0];
        if (f != 0 && (fl == 0 || f == 1)) fl = f;
        pos[s] = 0;
        len[s] = (int)p[1];
    }
    if (fl != 0) {
        flags[r] = fl;
        return;
    }
    for (int out_i = 0; out_i < count; ++out_i) {
        int best_s = -1;
        float best_v = 0.0f;
        long long best_id = 0;
        for (int s = 0; s < world; ++s) {
            const int cur = pos[s];
            if (cur >= len[s]) continue;
            const unsigned* p = gathered + ((size_t)s * (size_t)rows + (size_t)r) * (size_t)pkt_u32;
            const float v = __uint_as_float(p[2 + 2 * cur]);
            const long long id = (long long)p[2 + 2 * cur + 1];
            if (best_s < 0 || cand_before(v, id, best_v, best_id)) {
                best_s = s;
                best_v = v;
                best_id = id;
            }
        }
        if (best_s < 0) break;
        vals[(size_t)r * (size_t)count + out_i] = best_v;
        ids[(size_t)r * (size_t)count + out_i] = best_id;
        pos[best_s] += 1;
    }
    flags[r] = 0;
}

// ---- the vision tower (vit.zig): DeepSeek's ViT and aligner as the served lane runs them on torch, each torch op its
// own rounding point (this file builds with --fmad=false, so a product and a sum stay two roundings).

// get_vision_cos_sin on the GPU: a patch at grid row h, column w (row-major over n_w columns) gets
// freqs[c] = float(c < 16 ? h : w) * inv_freq[c % 16], inv_freq[j] = 1 / powf(theta, float(2j) / 32), then cosf, sinf;
// out [n, 32] fp32 each.
extern "C" __global__ void tf_ds_vrope_kernel(float* cos_out, float* sin_out, int n, int nw, float theta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 32) return;
    const int r = i / 32, c = i % 32, j = c % 16;
    const float t = float(2 * j) / 32.0f;
    const float inv = 1.0f / powf(theta, t);
    const float pos = float(c < 16 ? r / nw : r % nw);
    const float f = pos * inv;
    cos_out[i] = cosf(f);
    sin_out[i] = sinf(f);
}

// The attention's inputs from wqkv's output qkv bf16 [n, 3 * 16 * 64]: q and k rotated (apply_rotary: x.float(), halves
// x1 = x[:32], x2 = x[32:], cat(x1 * cos - x2 * sin, x2 * cos + x1 * sin).to(bf16)) and every value then .float() for the
// fp32 attention: q32, k32, v32 fp32 [n, 16, 64]. One thread a (row, head, d < 32) pair.
extern "C" __global__ void tf_ds_vrot_kernel(const __nv_bfloat16* qkv, const float* cosb, const float* sinb, float* q32,
                                             float* k32, float* v32, int n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n * 16 * 32) return;
    const long long r = i / 512;
    const int rem = int(i % 512), h = rem / 32, d = rem % 32;
    const float c = cosb[r * 32 + d], s = sinb[r * 32 + d];
    for (int which = 0; which < 2; ++which) {
        const __nv_bfloat16* x = qkv + r * 3072 + which * 1024 + h * 64;
        float* out = (which == 0 ? q32 : k32) + r * 1024 + h * 64;
        const float x1 = __bfloat162float(x[d]), x2 = __bfloat162float(x[d + 32]);
        const float o1 = x1 * c - x2 * s;
        const float o2 = x2 * c + x1 * s;
        out[d] = __bfloat162float(__float2bfloat16_rn(o1));
        out[d + 32] = __bfloat162float(__float2bfloat16_rn(o2));
    }
    const __nv_bfloat16* v = qkv + r * 3072 + 2048 + h * 64;
    v32[r * 1024 + h * 64 + d] = __bfloat162float(v[d]);
    v32[r * 1024 + h * 64 + d + 32] = __bfloat162float(v[d + 32]);
}

// `.to(bf16)` of count fp32 values (round to nearest even).
extern "C" __global__ void tf_ds_f32_to_bf16_kernel(const float* in, __nv_bfloat16* out, unsigned long long count) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x)
        out[i] = __float2bfloat16_rn(in[i]);
}

// x + y of bf16 values in place on x (torch's add: fp32 sum, rounded once).
extern "C" __global__ void tf_ds_add_bf16_kernel(__nv_bfloat16* x, const __nv_bfloat16* y, unsigned long long count) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x)
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

// The MLP's F.silu(gate) * up of w1's output gu bf16 [n, 2 * inter]: silu in fp32 (x / (1 + expf(-x))) rounded to bf16,
// then the bf16 product rounded again; out bf16 [n, inter].
extern "C" __global__ void tf_ds_vsilu_mul_kernel(const __nv_bfloat16* gu, __nv_bfloat16* out, int n, int inter) {
    const long long total = (long long)n * inter;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / inter, c = i % inter;
        const float g = __bfloat162float(gu[r * 2 * inter + c]);
        const __nv_bfloat16 sg = __float2bfloat16_rn(g / (1.0f + expf(-g)));
        const float u = __bfloat162float(gu[r * 2 * inter + inter + c]);
        out[i] = __float2bfloat16_rn(__bfloat162float(sg) * u);
    }
}

// The aligner's unfold of the tower's output x bf16 [n_h * n_w, dim] (row-major patch grid) padded with zeros to whole
// 3x3 cells: out bf16 [dim * 9, cells] (F.unfold's [C * k * k, L] layout), feature f = c * 9 + ki * 3 + kj of cell
// l = lh * cells_w + lw taking x at grid (3 * lh + ki, 3 * lw + kj), 0 outside the grid.
extern "C" __global__ void tf_ds_vunfold3_kernel(const __nv_bfloat16* x, __nv_bfloat16* out, int n_h, int n_w, int dim,
                                                 int cells_h, int cells_w) {
    const long long cells = (long long)cells_h * cells_w;
    const long long total = (long long)dim * 9 * cells;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long f = i / cells, l = i % cells;
        const int c = int(f / 9), k = int(f % 9), ki = k / 3, kj = k % 3;
        const int y = int(l / cells_w) * 3 + ki, xx = int(l % cells_w) * 3 + kj;
        out[i] = (y < n_h && xx < n_w) ? x[((long long)y * n_w + xx) * dim + c] : __float2bfloat16_rn(0.0f);
    }
}

// F.gelu (erf) of bf16 values in place: x * 0.5 * (1 + erf(x * M_SQRT1_2)) in fp32, rounded to bf16.
extern "C" __global__ void tf_ds_vgelu_kernel(__nv_bfloat16* x, unsigned long long count) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16_rn(v * 0.5f * (1.0f + erff(v * float(M_SQRT1_2))));
    }
}

// An image span's rows bf16 [tokens, dim]: IMAGE_START / IMAGE_NEW_LINE / IMAGE_END take their learned embedding,
// IMAGE the aligner's rows in reading order. types: 0 start, 1 image, 2 newline, 3 end.
extern "C" __global__ void tf_ds_vspan_kernel(const unsigned char* types, const __nv_bfloat16* rows, const __nv_bfloat16* start,
                                              const __nv_bfloat16* newline, const __nv_bfloat16* end, __nv_bfloat16* out,
                                              int tokens, int dim, const int* row_of) {
    const long long total = (long long)tokens * dim;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int t = int(i / dim), c = int(i % dim);
        const unsigned char ty = types[t];
        out[i] = ty == 1 ? rows[(long long)row_of[t] * dim + c] : ty == 0 ? start[c] : ty == 2 ? newline[c] : end[c];
    }
}

// TF_DS_2D_GU=parity (exl3/experts2d.py _rest_group_kernel): program i, a place of the window's grouping (uids, count,
// members [maxu, maxm]), goes to ruids / rmembers at its rank among the places whose expert's rest is this pair's
// (owner[e] == mine), their order kept, its member row copied; program 0 writes rcount. Data moves only.
extern "C" __global__ void tf_ds_rest_group_kernel(const int* uids, const int* count, const int* members, const int* owner,
                                                   int mine, int* ruids, int* rcount, int* rmembers, int maxu, int maxm) {
    __shared__ int k_sh, tot_sh;
    const int i = blockIdx.x;
    const int n = min(*count, maxu);
    if (threadIdx.x == 0) {
        int k = 0, tot = 0;
        for (int j = 0; j < n; ++j) {
            const int o = owner[uids[j]] == mine;
            k += (j < i) ? o : 0;
            tot += o;
        }
        k_sh = k;
        tot_sh = tot;
    }
    __syncthreads();
    if (i == 0 && threadIdx.x == 0) *rcount = tot_sh;
    if (i >= n) return;
    const int e = uids[i];
    if (owner[e] != mine) return;
    for (int c = threadIdx.x; c < maxm; c += blockDim.x) rmembers[(size_t)k_sh * maxm + c] = members[(size_t)i * maxm + c];
    if (threadIdx.x == 0) ruids[k_sh] = e;
}

// TF_DS_2D_GU=parity (exl3/experts2d.py rest_picks): out[i] = remap[pick[i]] (an expert another pair computes the rest
// of -> E, which the grouping skips).
extern "C" __global__ void tf_ds_remap_picks_kernel(const int* pick, const int* remap, int* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = remap[pick[i]];
}

// TF_DS_2D_GU=parity (exl3/experts2d.py assemble_rest): the half's intermediate out [P, 2 Ig + Ir] fp16 from the
// pairs' packs (pair p: its main rows [P, Ig], then its rest rows [P, Ir]): pair 0's main, pair 1's main, then each
// slot's rest from the pair that computed it (owner[pick]). One program a slot row; 16-byte moves.
extern "C" __global__ void tf_ds_assemble_rest_kernel(const uint4* part0, const uint4* part1, const int* pick,
                                                      const int* owner, uint4* out, int P, int ig8, int ir8) {
    const int row = blockIdx.x;
    if (row >= P) return;
    const int i8 = 2 * ig8 + ir8;
    const uint4* rest = (owner[pick[row]] == 0 ? part0 : part1) + (size_t)P * ig8 + (size_t)row * ir8;
    uint4* o = out + (size_t)row * i8;
    for (int c = threadIdx.x; c < ig8; c += blockDim.x) {
        o[c] = part0[(size_t)row * ig8 + c];
        o[ig8 + c] = part1[(size_t)row * ig8 + c];
    }
    for (int c = threadIdx.x; c < ir8; c += blockDim.x) o[2 * ig8 + c] = rest[c];
}

// ---- L2: Keyed Gumbel-Coupled DSpark Drafting (dsv41/draft.zig, dsv41/lanes.zig) ----
// Fixed-width per-stream sampling parameters uploaded into a fixed-address arena buffer before each pass (PassGraphs-safe).
struct TfDsPassSampling {
    uint64_t seed;
    double temperature;
    double top_p;
    double min_p;
    uint64_t q0;       // position of pending token; Markov step j predicts pos = q0 + 1 + j
    uint32_t top_k;    // requested top_k in [1, k_max] when eligible
    uint32_t flags;    // bit 0: 1 = keyed Gumbel-coupled sampled, 0 = greedy argmax
};

// Candidate pair gathered across ranks (8 bytes -> even k_max is 16-byte float4-aligned for RDMA).
struct TfDsMarkovCand {
    float val;
    uint32_t id;       // global vocabulary token ID (0..vocab-1); 0x7fffffffu = invalid/padding
};

__device__ __forceinline__ uint32_t tf_ds_float_ord(float v) {
    if (v != v) return 0u;  // NaN maps to 0 (strictly below every non-NaN, including -inf = 0x007fffff)
    const uint32_t u = __float_as_uint(v == 0.0f ? 0.0f : v);  // +0 and -0 equal
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float tf_ds_ord_to_float(uint32_t ord) {
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t tf_ds_markov_key(float v, uint32_t gid) {
    const uint32_t ord = tf_ds_float_ord(v);
    if (ord == 0u) return 0ull;
    return ((uint64_t)ord << 32) | (uint64_t)(0xFFFFFFFFu - gid);
}

// True shard-local top-K over Markov-biased draft logits (lg + bias_fp16) in exact (score desc, global_id asc) total order.
// Greedy/masked/unsupported streams (flags & 1 == 0) run a 1-pass argmax into slot 0 and pad slots 1..k_max-1 so the
// cross-rank gather stays fixed-shape for PassGraphs. Handles arbitrary ties (even all columns equal) with zero overflow.
// Grid: (N, 1, 1), Block: (1024, 1, 1).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_markov_topk_kernel(
    const float* __restrict__ lg,
    unsigned long long l_row,
    const long long* __restrict__ tok,
    int t_stride,
    const int* __restrict__ slot_tbl,
    const __half* __restrict__ cache,
    const __half* __restrict__ stage,
    int cols,
    int vocab,
    int vocab_lo,
    const TfDsPassSampling* __restrict__ params,
    TfDsMarkovCand* __restrict__ send,
    int k_max) {
    constexpr int kHistMax = 4096;
    constexpr int kCandCap = 1024;
    __shared__ unsigned int hist[kHistMax];
    __shared__ uint64_t cand[kCandCap];
    __shared__ uint64_t top_above[64];
    __shared__ unsigned int wsum[32];
    __shared__ unsigned int s_prefix, s_mask, s_left, s_bin_cnt, s_above_cnt, s_cand_cnt;
    __shared__ int s_done;

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float ninf = -__int_as_float(0x7f800000);
    const float* lg_row = lg + (unsigned long long)r * l_row;
    const long long tk = tok[(size_t)r * (size_t)t_stride];
    const int sl = (tk >= 0 && tk < (long long)vocab) ? slot_tbl[tk] : -1;
    const __half* bias_row = (sl >= 0 && cache != nullptr)
        ? (cache + (size_t)sl * (size_t)cols)
        : (stage + (size_t)r * (size_t)cols);
    const TfDsPassSampling p = params[r];
    const bool sampled = (p.flags & 1u) != 0u;
    TfDsMarkovCand* out_row = send + (size_t)r * (size_t)k_max;

    int k = sampled ? (int)p.top_k : 1;
    if (k < 1) k = 1;
    if (k > k_max) k = k_max;
    if (k > 64) k = 64;
    if (k > cols) k = cols;

    if (!sampled || k <= 1) {
        uint64_t best_key = 0ull;
        for (int c = tid; c < cols; c += 1024) {
            const float v = __fadd_rn(lg_row[c], __half2float(bias_row[c]));
            const uint64_t key = tf_ds_markov_key(v, (uint32_t)(vocab_lo + c));
            if (key > best_key) best_key = key;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t o = __shfl_down_sync(0xffffffffu, best_key, off);
            if (o > best_key) best_key = o;
        }
        if (lane == 0) cand[warp] = best_key;
        __syncthreads();
        if (warp == 0) {
            best_key = cand[lane];
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t o = __shfl_down_sync(0xffffffffu, best_key, off);
                if (o > best_key) best_key = o;
            }
            if (lane == 0 && k_max > 0) {
                if (best_key != 0ull && k > 0) {
                    out_row[0].val = tf_ds_ord_to_float((uint32_t)(best_key >> 32));
                    out_row[0].id = 0xFFFFFFFFu - (uint32_t)(best_key & 0xFFFFFFFFull);
                } else {
                    out_row[0].val = ninf;
                    out_row[0].id = 0x7fffffffu;
                }
            }
        }
        for (int j = tid + 1; j < k_max; j += 1024) {
            out_row[j].val = ninf;
            out_row[j].id = 0x7fffffffu;
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_left = (unsigned int)k;
        s_bin_cnt = 0u;
        s_above_cnt = 0u;
        s_cand_cnt = 0u;
        s_done = 0;
    }
    __syncthreads();

    const int trips = (cols + 1023) / 1024;
    for (int pass = 0; pass < 3; ++pass) {
        if (s_done) break;
        const int shift = (pass == 0) ? 20 : ((pass == 1) ? 10 : 0);
        const int nbins = (pass == 0) ? 4096 : 1024;
        const unsigned int bmask = (pass == 0) ? 4095u : 1023u;
        for (int b = tid; b < nbins; b += 1024) hist[b] = 0u;
        __syncthreads();

        const unsigned int prefix = s_prefix;
        const unsigned int mask = s_mask;
        for (int t = 0; t < trips; ++t) {
            const int c = t * 1024 + tid;
            unsigned int bin = 0xFFFFFFFFu;
            if (c < cols) {
                const float v = __fadd_rn(lg_row[c], __half2float(bias_row[c]));
                const unsigned int ord = tf_ds_float_ord(v);
                if ((ord & mask) == prefix) bin = (ord >> shift) & bmask;
            }
            const unsigned int peers = __match_any_sync(0xffffffffu, bin);
            if (bin != 0xFFFFFFFFu && lane == (__ffs((int)peers) - 1)) {
                atomicAdd(&hist[bin], (unsigned int)__popc(peers));
            }
        }
        __syncthreads();

        const int per_warp = nbins >> 5;
        unsigned int local_sum = 0u;
        const int w_lo = warp * per_warp;
        for (int j = lane; j < per_warp; j += 32) local_sum += hist[w_lo + j];
        for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        if (lane == 0) wsum[warp] = local_sum;
        __syncthreads();

        if (tid == 0) {
            unsigned int left = s_left;
            int target_w = 0;
            for (int w = 31; w >= 0; --w) {
                if (wsum[w] >= left) {
                    target_w = w;
                    break;
                }
                left -= wsum[w];
            }
            int b = (target_w + 1) * per_warp - 1;
            const int b_min = target_w * per_warp;
            for (; b > b_min; --b) {
                if (hist[b] >= left) break;
                left -= hist[b];
            }
            s_left = left;
            s_prefix = prefix | ((unsigned int)b << shift);
            s_mask = mask | (bmask << shift);
            s_bin_cnt = hist[b];
            if (hist[b] <= (unsigned int)kCandCap) s_done = 1;
        }
        __syncthreads();
    }

    const unsigned int cut_prefix = s_prefix;
    const unsigned int cut_mask = s_mask;
    const unsigned int need = s_left;
    const unsigned int bin_cnt = s_bin_cnt;

    if (bin_cnt <= (unsigned int)kCandCap) {
        for (int c = tid; c < cols; c += 1024) {
            const float v = __fadd_rn(lg_row[c], __half2float(bias_row[c]));
            const unsigned int ord = tf_ds_float_ord(v);
            const unsigned int masked = ord & cut_mask;
            if (masked > cut_prefix) {
                const unsigned int at = atomicAdd(&s_above_cnt, 1u);
                if (at < 64u) top_above[at] = tf_ds_markov_key(v, (uint32_t)(vocab_lo + c));
            } else if (masked == cut_prefix) {
                const unsigned int at = atomicAdd(&s_cand_cnt, 1u);
                if (at < (unsigned int)kCandCap) cand[at] = tf_ds_markov_key(v, (uint32_t)(vocab_lo + c));
            }
        }
        __syncthreads();

        const int cnt = (int)(s_cand_cnt < (unsigned int)kCandCap ? s_cand_cnt : (unsigned int)kCandCap);
        int pw = 1;
        while (pw < cnt) pw <<= 1;
        if (tid >= cnt && tid < pw) cand[tid] = 0ull;
        for (int size = 2; size <= pw; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                __syncthreads();
                if (tid < pw) {
                    const int j = tid ^ stride;
                    if (j > tid) {
                        const bool desc = (tid & size) == 0;
                        const uint64_t a = cand[tid];
                        const uint64_t b = cand[j];
                        if ((a < b) == desc) {
                            cand[tid] = b;
                            cand[j] = a;
                        }
                    }
                }
            }
        }
        __syncthreads();
        const unsigned int above = s_above_cnt;
        if ((unsigned int)tid < need && above + (unsigned int)tid < 64u) {
            top_above[above + (unsigned int)tid] = cand[tid];
        }
    } else {
        // Exact tie overflow (> kCandCap identical floats at cut_prefix, cut_mask == 0xffffffff):
        // collect strictly greater items and select the lowest `need` indices via exact prefix sum.
        const int chunk = (cols + 1023) / 1024;
        const int c_lo = tid * chunk;
        const int c_hi = (c_lo + chunk < cols) ? (c_lo + chunk) : cols;
        unsigned int my_ties = 0u;
        for (int c = c_lo; c < c_hi; ++c) {
            const float v = __fadd_rn(lg_row[c], __half2float(bias_row[c]));
            const unsigned int ord = tf_ds_float_ord(v);
            if (ord > cut_prefix) {
                const unsigned int at = atomicAdd(&s_above_cnt, 1u);
                if (at < 64u) top_above[at] = tf_ds_markov_key(v, (uint32_t)(vocab_lo + c));
            } else if (ord == cut_prefix) {
                ++my_ties;
            }
        }
        unsigned int w_incl = my_ties;
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned int up = __shfl_up_sync(0xffffffffu, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        const unsigned int w_excl = w_incl - my_ties;
        if (lane == 31) wsum[warp] = w_incl;
        __syncthreads();
        if (warp == 0) {
            unsigned int wt = wsum[lane];
            unsigned int wt_incl = wt;
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned int up = __shfl_up_sync(0xffffffffu, wt_incl, off);
                if (lane >= off) wt_incl += up;
            }
            wsum[lane] = wt_incl - wt;
        }
        __syncthreads();
        const unsigned int above = s_above_cnt;
        unsigned int base = wsum[warp] + w_excl;
        if (base < need && my_ties > 0u) {
            for (int c = c_lo; c < c_hi; ++c) {
                const float v = __fadd_rn(lg_row[c], __half2float(bias_row[c]));
                if (tf_ds_float_ord(v) == cut_prefix) {
                    if (above + base < 64u) top_above[above + base] = tf_ds_markov_key(v, (uint32_t)(vocab_lo + c));
                    ++base;
                    if (base >= need) break;
                }
            }
        }
    }

    __syncthreads();
    if (tid >= k && tid < 64) top_above[tid] = 0ull;
    // Final 64-element descending bitonic sort of top_above[0..63]
    for (int size = 2; size <= 64; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            if (tid < 64) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const bool desc = (tid & size) == 0;
                    const uint64_t a = top_above[tid];
                    const uint64_t b = top_above[j];
                    if ((a < b) == desc) {
                        top_above[tid] = b;
                        top_above[j] = a;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < k_max) {
        const uint64_t key = (tid < k) ? top_above[tid] : 0ull;
        if (key != 0ull) {
            out_row[tid].val = tf_ds_ord_to_float((uint32_t)(key >> 32));
            out_row[tid].id = 0xFFFFFFFFu - (uint32_t)(key & 0xFFFFFFFFull);
        } else {
            out_row[tid].val = ninf;
            out_row[tid].id = 0x7fffffffu;
        }
    }
}

__device__ __forceinline__ uint64_t tf_ds_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double tf_ds_uniform_f64(uint64_t seed, uint64_t position, uint64_t id) {
    uint64_t x = tf_ds_mix64(seed + 0x9E3779B97F4A7C15ull);
    x = tf_ds_mix64(x ^ (position * 0xD1B54A32D192ED03ull));
    x = tf_ds_mix64(x ^ id);
    return (double)(x >> 11) * 0x1p-53 + 0x1p-54;
}

__device__ __forceinline__ double tf_ds_pairwise_sum_f64(const double* a, int n) {
    if (n < 8) {
        double res = 0.0;
        for (int i = 0; i < n; ++i) res += a[i];
        return res;
    }
    double r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    double r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
    int i = 8;
    const int end = n - (n % 8);
    for (; i < end; i += 8) {
        r0 += a[i + 0]; r1 += a[i + 1]; r2 += a[i + 2]; r3 += a[i + 3];
        r4 += a[i + 4]; r5 += a[i + 5]; r6 += a[i + 6]; r7 += a[i + 7];
    }
    double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < n; ++i) res += a[i];
    return res;
}

// Merge gathered [world, N, k_max] sorted candidates across ranks (order-invariant for 0,1,3,2 ring layout),
// apply f64 top_p (strictly clamped keep <= k) and min_p, add exact f64 keyed splitmix64 Gumbel noise at
// pos = q0 + 1 + step, and write the picked global token ID to out[r * o_stride].
// Grid: (N, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64) tf_ds_markov_pick_keyed_kernel(
    const TfDsMarkovCand* __restrict__ mg,
    int world,
    int n_streams,
    int k_max,
    const TfDsPassSampling* __restrict__ params,
    int step,
    long long* __restrict__ out,
    int o_stride) {
    __shared__ TfDsMarkovCand s_in[256];
    __shared__ float s_val[64];
    __shared__ uint32_t s_id[64];
    __shared__ double s_scaled[64];
    __shared__ double s_probs[64];
    __shared__ double s_score[64];
    __shared__ int s_k;
    __shared__ double s_mx;
    __shared__ double s_sum;

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const TfDsPassSampling p = params[r];
    const bool sampled = (p.flags & 1u) != 0u;

    if (!sampled) {
        if (tid == 0) {
            float bv = -__int_as_float(0x7f800000);
            uint32_t bi = 0x7fffffffu;
            bool have = false;
            for (int w = 0; w < world; ++w) {
                const TfDsMarkovCand c = mg[((size_t)w * (size_t)n_streams + (size_t)r) * (size_t)k_max];
                if (c.id == 0x7fffffffu || c.val != c.val) continue;
                if (!have || c.val > bv || (c.val == bv && c.id < bi)) {
                    bv = c.val;
                    bi = c.id;
                    have = true;
                }
            }
            out[(size_t)r * (size_t)o_stride] = have ? (long long)bi : 0ll;
        }
        return;
    }

    int want = (int)p.top_k;
    if (want < 1) want = 1;
    if (want > k_max) want = k_max;
    if (want > 64) want = 64;

    // Coalesced parallel load of each rank's top `want` candidates into shared memory.
    for (int w = 0; w < world; ++w) {
        if (tid < want) {
            s_in[w * 64 + tid] = mg[((size_t)w * (size_t)n_streams + (size_t)r) * (size_t)k_max + (size_t)tid];
        }
    }
    __syncthreads();

    if (tid == 0) {
        int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        int got = 0;
        for (int j = 0; j < want; ++j) {
            int best_w = -1;
            float bv = -__int_as_float(0x7f800000);
            uint32_t bi = 0x7fffffffu;
            for (int w = 0; w < world; ++w) {
                const int idx = (w == 0) ? p0 : ((w == 1) ? p1 : ((w == 2) ? p2 : p3));
                if (idx >= want) continue;
                const TfDsMarkovCand c = s_in[w * 64 + idx];
                if (c.id == 0x7fffffffu || c.val != c.val) continue;
                if (best_w < 0 || c.val > bv || (c.val == bv && c.id < bi)) {
                    best_w = w;
                    bv = c.val;
                    bi = c.id;
                }
            }
            if (best_w < 0) break;
            s_val[got] = bv;
            s_id[got] = bi;
            ++got;
            if (best_w == 0) ++p0;
            else if (best_w == 1) ++p1;
            else if (best_w == 2) ++p2;
            else ++p3;
        }
        s_k = got;
    }
    __syncthreads();

    const int k = s_k;
    if (k == 0) {
        if (tid == 0) out[(size_t)r * (size_t)o_stride] = 0ll;
        return;
    }

    const double t = p.temperature > 1e-6 ? p.temperature : 1e-6;
    const uint64_t pos = p.q0 + 1ull + (uint64_t)step;
    if (tid < k) {
        const double sc = (double)s_val[tid] / t;
        s_scaled[tid] = sc;
        const double u = tf_ds_uniform_f64(p.seed, pos, (uint64_t)s_id[tid]);
        s_score[tid] = sc - log(-log(u));
    }
    __syncthreads();

    if (0.0 < p.top_p && p.top_p < 1.0) {
        if (tid == 0) {
            double mx = s_scaled[0];
            for (int j = 1; j < k; ++j) if (s_scaled[j] > mx) mx = s_scaled[j];
            s_mx = mx;
        }
        __syncthreads();
        if (tid < k) s_probs[tid] = exp(s_scaled[tid] - s_mx);
        __syncthreads();
        if (tid == 0) s_sum = tf_ds_pairwise_sum_f64(s_probs, k);
        __syncthreads();
        if (tid < k) s_probs[tid] /= s_sum;
        __syncthreads();
        if (tid == 0) {
            double acc = 0.0;
            int below = 0;
            for (int j = 0; j < k; ++j) {
                acc += s_probs[j];
                if (acc < p.top_p) ++below;
            }
            int keep = below + 1;
            if (keep > k) keep = k;
            const double ninf_d = -__longlong_as_double(0x7ff0000000000000ll);
            for (int j = keep; j < k; ++j) s_score[j] = ninf_d;
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (p.min_p > 0.0) {
            const double floor_v = s_scaled[0] + log(p.min_p);
            const double ninf_d = -__longlong_as_double(0x7ff0000000000000ll);
            for (int j = 0; j < k; ++j) {
                if (s_scaled[j] < floor_v) s_score[j] = ninf_d;
            }
        }
        int best = 0;
        for (int j = 1; j < k; ++j) {
            if (s_score[j] > s_score[best]) best = j;
        }
        out[(size_t)r * (size_t)o_stride] = (long long)s_id[best];
    }
}
