// The Metal engine's keyed draws (host references: lanes/gpu_rule.zig, gpu_full.zig), one 1,024-thread block a row.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "logprob_rows.cuh"
#include "common/reduce.cuh"

namespace tf_sample {

constexpr unsigned TG = 1024;
constexpr unsigned NSG = TG / 32;
constexpr unsigned C = 1024;
constexpr unsigned FULL = 0xFFFFFFFFu;
// tokens this far (in logits / T) below the row's max never win the race: its noise spans under 19.5
constexpr float NEVER = 24.0f;

// A sequence's rule: its seed, 1 / T, top_p, the candidates' near window, ln(min_p) and top_k (0: off).
struct Rule {
    unsigned long long seed;
    float inv_t, top_p, near, min_log;
    unsigned top_k, pad;
};

__device__ __forceinline__ unsigned key(float v) {
    const unsigned b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float val(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ unsigned long long mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float uniform(unsigned long long seed, unsigned pos, unsigned id) {
    unsigned long long x = mix(seed + 0x9E3779B97F4A7C15ull);
    x = mix(x ^ (static_cast<unsigned long long>(pos) * 0xD1B54A32D192ED03ull));
    x = mix(x ^ static_cast<unsigned long long>(id));
    return (static_cast<float>(static_cast<unsigned>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}

// uniform kept below 1: its top value rounds to 1.0, a score of +inf that would win from anywhere in the vocabulary
__device__ __forceinline__ float race_uniform(unsigned long long seed, unsigned pos, unsigned id) {
    return fminf(uniform(seed, pos, id), __uint_as_float(0x3F7FFFFFu));
}

using tf_common::warp_sum;
using tf_common::warp_max;

__device__ __forceinline__ unsigned warp_sum_u(unsigned x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(FULL, x, off);
    return x;
}

__device__ __forceinline__ unsigned warp_min_u(unsigned x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = min(x, __shfl_xor_sync(FULL, x, off));
    return x;
}

__device__ __forceinline__ unsigned warp_prefix_exclusive(unsigned x, unsigned lane) {
    unsigned incl = x;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned y = __shfl_up_sync(FULL, incl, off);
        if (lane >= static_cast<unsigned>(off)) incl += y;
    }
    return incl - x;
}

// A place in the (value desc, id asc) order; END is past every token.
struct Mark {
    unsigned key, id;
};

__device__ __forceinline__ Mark end_mark() { return Mark{0u, 0xFFFFFFFFu}; }

__device__ __forceinline__ bool at_or_before(unsigned k, unsigned i, Mark m) { return k > m.key || (k == m.key && i <= m.id); }

__device__ __forceinline__ bool after(unsigned k, unsigned i, Mark m) { return k < m.key || (k == m.key && i > m.id); }

__device__ __forceinline__ bool beats(float s, unsigned k, unsigned i, float bs, unsigned bk, unsigned bi) {
    return s > bs || (s == bs && (k > bk || (k == bk && i < bi)));
}

struct Shared {
    float fsh[NSG], fsh2[NSG];
    unsigned ush[NSG], ush2[NSG];
    unsigned hist[256];
    unsigned st[4];
    unsigned ck[C], ci[C];
    unsigned fill[2];
};

// One row of logits as the block reads it, and the thread's place in it.
struct Row {
    const __nv_bfloat16* L;
    unsigned V;
    float inv_t;
    unsigned t, lane, sg;
    __device__ __forceinline__ float v(unsigned i) const { return __bfloat162float(L[i]) * inv_t; }
};

// A block sum in tf_gpu_sample's order: warp butterflies, then warps in order; every thread gets it.
__device__ __forceinline__ float group_sum(float x, const Row& r, Shared& s) {
    x = warp_sum(x);
    if (r.lane == 0) s.fsh[r.sg] = x;
    __syncthreads();
    float z = 0.0f;
    for (unsigned i = 0; i < NSG; i++) z += s.fsh[i];
    __syncthreads();
    return z;
}

__device__ __forceinline__ float row_max(const Row& r, Shared& s) {
    float lm = -INFINITY;
    for (unsigned i = r.t; i < r.V; i += TG) lm = fmaxf(lm, r.v(i));
    lm = warp_max(lm);
    if (r.lane == 0) s.fsh[r.sg] = lm;
    __syncthreads();
    float m = -INFINITY;
    for (unsigned i = 0; i < NSG; i++) m = fmaxf(m, s.fsh[i]);
    __syncthreads();
    return m;
}

// The radix select of the `want` largest: the key they reach, how many lie above it, ties' id cut.
struct Top {
    unsigned key, above, need, idcut;
};

__device__ Top top_keys(const Row& r, unsigned want, Shared& s) {
    const unsigned t = r.t;
    unsigned prefix = 0u, pmask = 0u, need = min(want, r.V), above = 0u, ties = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) s.hist[t] = 0u;
        __syncthreads();
        for (unsigned i = t; i < r.V; i += TG) {
            const unsigned k = key(r.v(i));
            if ((k & pmask) == prefix) atomicAdd(&s.hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {
            unsigned cum = 0u;
            int b = 255;
            for (; b > 0; b--) {
                const unsigned c = s.hist[b];
                if (cum + c >= need) break;
                cum += c;
            }
            s.st[0] = static_cast<unsigned>(b);
            s.st[1] = cum;
            s.st[2] = s.hist[b];
        }
        __syncthreads();
        prefix |= s.st[0] << shift;
        pmask |= 255u << shift;
        above += s.st[1];
        need -= s.st[1];
        ties = s.st[2];
        __syncthreads();
    }
    unsigned idcut = 0xFFFFFFFFu;
    if (ties > need) {
        unsigned ipre = 0u, imask = 0u, ineed = need;
        for (int shift = 16; shift >= 0; shift -= 8) {
            if (t < 256) s.hist[t] = 0u;
            __syncthreads();
            for (unsigned i = t; i < r.V; i += TG) {
                if (key(r.v(i)) == prefix && (i & imask) == ipre) atomicAdd(&s.hist[(i >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (t == 0) {
                unsigned cum = 0u;
                unsigned b = 0u;
                for (; b < 255u; b++) {
                    const unsigned c = s.hist[b];
                    if (cum + c >= ineed) break;
                    cum += c;
                }
                s.st[0] = b;
                s.st[1] = cum;
            }
            __syncthreads();
            ipre |= s.st[0] << shift;
            imask |= 255u << shift;
            ineed -= s.st[1];
            __syncthreads();
        }
        idcut = ipre;
    }
    return Top{prefix, above, need, idcut};
}

// The candidates, sorted (value desc, id asc): a window near the max holding the rule's tokens, else the C largest.
__device__ unsigned first_block(const Row& r, float m, float top_p, float near, unsigned kw, float& z, Shared& s) {
    const unsigned t = r.t;
    float ls = 0.0f, lnear[3] = {0.0f, 0.0f, 0.0f};
    unsigned near_count[3] = {0u, 0u, 0u};
    for (unsigned i = t; i < r.V; i += TG) {
        const float v = r.v(i);
        const float e = expf(v - m);
        ls += e;
#pragma unroll
        for (int w = 0; w < 3; w++) {
            if (v >= m - near / static_cast<float>(1 << w)) {
                lnear[w] += e;
                near_count[w]++;
            }
        }
    }
    z = group_sum(ls, r, s);
    int window = -1;
    unsigned offset = 0u, n_near = 0u;
#pragma unroll
    for (int w = 0; w < 3; w++) {
        const float znear_part = warp_sum(lnear[w]);
        const unsigned before_in_warp = warp_prefix_exclusive(near_count[w], r.lane);
        const unsigned warp_count = warp_sum_u(near_count[w]);
        if (r.lane == 0) {
            s.fsh2[r.sg] = znear_part;
            s.ush[r.sg] = warp_count;
        }
        __syncthreads();
        float znear = 0.0f;
        unsigned off = before_in_warp, count = 0u;
        for (unsigned g = 0; g < NSG; g++) {
            znear += s.fsh2[g];
            if (g < r.sg) off += s.ush[g];
            count += s.ush[g];
        }
        __syncthreads();
        const bool holds = count <= C && (kw == 0u ? (top_p > 0.0f && top_p < 1.0f && znear >= (top_p + 1e-4f) * z)
                                                   : count >= min(kw, C));
        if (window < 0 && holds) {
            window = w;
            offset = off;
            n_near = count;
        }
    }
    const float floor_v = window < 0 ? INFINITY : m - near / static_cast<float>(1 << window);
    unsigned n_cand = 0u;
    unsigned sort_n = C;
    s.ck[t] = 0u;
    s.ci[t] = 0xFFFFFFFFu;
    __syncthreads();
    if (window >= 0) {
        unsigned at = offset;
        for (unsigned i = t; i < r.V; i += TG) {
            const float v = r.v(i);
            if (v >= floor_v) {
                s.ck[at] = key(v);
                s.ci[at] = i;
                at++;
            }
        }
        n_cand = n_near;
        sort_n = 32u;
        while (sort_n < n_near) sort_n <<= 1;
    } else {
        const unsigned want = (kw == 0u || kw > C) ? C : kw; // pick() only reads the first top_k candidates
        const Top top = top_keys(r, want, s);
        if (t == 0) {
            s.fill[0] = 0u;
            s.fill[1] = 0u;
        }
        __syncthreads();
        for (unsigned i = t; i < r.V; i += TG) {
            const unsigned k = key(r.v(i));
            if (k > top.key) {
                const unsigned at = atomicAdd(&s.fill[0], 1u);
                s.ck[at] = k;
                s.ci[at] = i;
            } else if (k == top.key && i <= top.idcut) {
                const unsigned at = top.above + atomicAdd(&s.fill[1], 1u);
                s.ck[at] = k;
                s.ci[at] = i;
            }
        }
        sort_n = 32u;
        while (sort_n < want) sort_n <<= 1;
        n_cand = top.above + top.need;
    }
    __syncthreads();
    for (unsigned k = 2; k <= sort_n; k <<= 1) {
        for (unsigned j = k >> 1; j > 0; j >>= 1) {
            const unsigned p = t ^ j;
            if (p > t && p < sort_n) {
                const unsigned ka = s.ck[t], kb = s.ck[p], ia = s.ci[t], ib = s.ci[p];
                const bool a_first = ka > kb || (ka == kb && ia < ib);
                if (a_first != ((t & k) == 0)) {
                    s.ck[t] = kb;
                    s.ck[p] = ka;
                    s.ci[t] = ib;
                    s.ci[p] = ia;
                }
            }
            __syncthreads();
        }
    }
    return min(n_cand, C);
}

// The probability mass (over `norm`) of the tokens after `b`, inside `top`, at or above `lo`, and inside `cut`.
__device__ float mass(const Row& r, float m, float norm, float lo, Mark b, Mark top, Mark cut, bool strict, Shared& s) {
    float x = 0.0f;
    for (unsigned i = r.t; i < r.V; i += TG) {
        const float v = r.v(i);
        if (!(v >= lo)) continue;
        const unsigned k = key(v);
        const bool inside = strict ? (k > cut.key || (k == cut.key && i < cut.id)) : at_or_before(k, i, cut);
        if (after(k, i, b) && at_or_before(k, i, top) && inside) x += expf(v - m) / norm;
    }
    return group_sum(x, r, s);
}

// The nucleus's last token past the block: the first place whose prefix reaches top_p, by bits of key then id.
__device__ Mark extend(const Row& r, float m, float norm, float lo, float top_p, float cum, Mark b, Mark top, Shared& s) {
    if (!(cum + mass(r, m, norm, lo, b, top, end_mark(), false, s) >= top_p)) return end_mark();
    unsigned k = 0u;
    for (int bit = 31; bit >= 0; bit--) {
        const unsigned cand = k | (1u << bit);
        if (cum + mass(r, m, norm, lo, b, top, Mark{cand, 0xFFFFFFFFu}, false, s) >= top_p) k = cand;
    }
    unsigned id = 0u;
    for (int bit = 31 - __clz(r.V - 1u); bit >= 0; bit--) {
        const unsigned cand = id | (1u << bit);
        if (cand >= r.V) continue;
        if (cum + mass(r, m, norm, lo, b, top, Mark{k, cand}, true, s) < top_p) id = cand;
    }
    return Mark{k, id};
}

// The nucleus's last token: the sequential sum over the first block, extended past it when it falls short.
__device__ Mark nucleus(const Row& r, float m, float lo, float top_p, float near, unsigned kc, bool whole, Mark top, Shared& s) {
    float z = 0.0f;
    const unsigned n = first_block(r, m, top_p, near, whole ? 0u : kc, z, s);
    const float norm = whole ? z : mass(r, m, 1.0f, -INFINITY, Mark{0xFFFFFFFFu, 0xFFFFFFFFu}, top, end_mark(), false, s);
    if (r.t == 0) {
        float cum = 0.0f;
        unsigned keep = 0u;
        for (unsigned j = 0; j < n; j++) {
            cum += expf(val(s.ck[j]) - m) / norm;
            if (cum >= top_p) {
                keep = j + 1;
                break;
            }
        }
        s.st[0] = keep;
        s.fsh2[0] = cum;
    }
    __syncthreads();
    const unsigned keep = s.st[0];
    const float cum = s.fsh2[0];
    const Mark last = keep > 0u ? Mark{s.ck[keep - 1u], s.ci[keep - 1u]} : Mark{s.ck[n - 1u], s.ci[n - 1u]};
    __syncthreads();
    return keep > 0u ? last : extend(r, m, norm, lo, top_p, cum, last, top, s);
}

// tf_gpu_sample's cuts and race over the sorted candidates in s.ck / s.ci (z: the row's mass, used with top_k off).
template <bool MAP>
__device__ void pick(const Rule& rl, float m, float z, unsigned n_cand, unsigned position, const long long* IDS, unsigned* TOK,
                     float* PROB, Shared& s) {
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
    const unsigned kc = rl.top_k;
    const unsigned cap = (kc == 0u || kc > C) ? C : kc;
    if (t == 0) {
        const unsigned n = min(n_cand, cap);
        float norm = z;
        if (kc != 0u) {
            norm = 0.0f;
            for (unsigned j = 0; j < n; j++) norm += expf(val(s.ck[j]) - m);
        }
        unsigned keep = n;
        if (rl.top_p > 0.0f && rl.top_p < 1.0f) {
            float cum = 0.0f;
            for (unsigned j = 0; j < n; j++) {
                cum += expf(val(s.ck[j]) - m) / norm;
                if (cum >= rl.top_p) {
                    keep = j + 1;
                    break;
                }
            }
        }
        if (rl.min_log > -INFINITY) {
            const float floor_p = m + rl.min_log;
            unsigned j = 0;
            while (j < keep && val(s.ck[j]) >= floor_p) j++;
            keep = j;
        }
        s.st[0] = keep;
        s.fsh2[0] = norm;
    }
    __syncthreads();
    const unsigned keep = s.st[0];
    const float norm = s.fsh2[0];
    float score = -INFINITY;
    unsigned best = 0xFFFFFFFFu;
    if (t < keep) {
        const unsigned id = MAP ? static_cast<unsigned>(IDS[s.ci[t]]) : s.ci[t];
        score = val(s.ck[t]) - logf(-logf(uniform(rl.seed, position, id)));
        best = t;
    }
    const float sm = warp_max(score);
    const unsigned pick = warp_min_u(score == sm ? best : 0xFFFFFFFFu);
    __syncthreads();
    if (lane == 0) {
        s.fsh[sg] = sm;
        s.ush[sg] = pick;
    }
    __syncthreads();
    if (t == 0) {
        float bs = -INFINITY;
        unsigned bj = 0xFFFFFFFFu;
        for (unsigned g = 0; g < NSG; g++) {
            if (s.fsh[g] > bs || (s.fsh[g] == bs && s.ush[g] < bj)) {
                bs = s.fsh[g];
                bj = s.ush[g];
            }
        }
        *TOK = MAP ? static_cast<unsigned>(IDS[s.ci[bj]]) : s.ci[bj];
        if (PROB) *PROB = expf(val(s.ck[bj]) - m) / norm;
    }
}

// tf_gpu_sample: the top_k candidates, the top_p and min_p cuts, then the race; PROB (if any) gets the pick's share.
template <bool MAP>
__device__ void gpu_sample(const __nv_bfloat16* L, unsigned V, const Rule& rl, unsigned position, const long long* IDS,
                           unsigned* TOK, float* PROB, Shared& s) {
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
    const Row r{L, V, rl.inv_t, t, lane, sg};
    const float m = row_max(r, s);
    float z = 0.0f;
    const unsigned n_cand = first_block(r, m, rl.top_p, rl.near, rl.top_k, z, s);
    pick<MAP>(rl, m, z, n_cand, position, IDS, TOK, PROB, s);
}

// The kept tokens' race over the whole row (value - log(-log(u)), ties to the earlier in the order).
template <bool MAP>
__device__ void race(const Row& r, float lo, Mark top, Mark cut, unsigned long long seed, unsigned position, const long long* IDS,
                     unsigned* TOK, Shared& s) {
    float bs = -INFINITY;
    unsigned bk = 0u, bi = 0xFFFFFFFFu;
    for (unsigned i = r.t; i < r.V; i += TG) {
        const float v = r.v(i);
        if (!(v >= lo)) continue;
        const unsigned k = key(v);
        if (!at_or_before(k, i, top) || !at_or_before(k, i, cut)) continue;
        const float score = v - logf(-logf(race_uniform(seed, position, MAP ? static_cast<unsigned>(IDS[i]) : i)));
        if (beats(score, k, i, bs, bk, bi)) {
            bs = score;
            bk = k;
            bi = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(FULL, bs, off);
        const unsigned ok = __shfl_xor_sync(FULL, bk, off), oi = __shfl_xor_sync(FULL, bi, off);
        if (beats(os, ok, oi, bs, bk, bi)) {
            bs = os;
            bk = ok;
            bi = oi;
        }
    }
    __syncthreads();
    if (r.lane == 0) {
        s.fsh[r.sg] = bs;
        s.ush[r.sg] = bk;
        s.ush2[r.sg] = bi;
    }
    __syncthreads();
    if (r.t == 0) {
        for (unsigned g = 0; g < NSG; g++) {
            if (beats(s.fsh[g], s.ush[g], s.ush2[g], bs, bk, bi)) {
                bs = s.fsh[g];
                bk = s.ush[g];
                bi = s.ush2[g];
            }
        }
        const unsigned pick = min(bi, r.V - 1u);
        *TOK = MAP ? static_cast<unsigned>(IDS[pick]) : pick;
        s.st[3] = bk;
    }
}

// Full-row filters precede the keyed race; PROB reports the selected probability.
template <bool MAP>
__device__ void sample_full(const __nv_bfloat16* L, unsigned V, const Rule& rl, unsigned position, const long long* IDS,
                            unsigned* TOK, float* PROB, Shared& s) {
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
    const Row r{L, V, rl.inv_t, t, lane, sg};
    const unsigned kc = rl.top_k;
    const float m = row_max(r, s);
    const float lo = fmaxf(m + rl.min_log, m - NEVER);
    const bool whole = kc == 0u || kc >= V;
    Mark top = end_mark();
    if (!whole) {
        const Top u = top_keys(r, kc, s);
        top = Mark{u.key, u.idcut};
    }
    const Mark cut = (rl.top_p > 0.0f && rl.top_p < 1.0f) ? nucleus(r, m, lo, rl.top_p, rl.near, kc, whole, top, s) : end_mark();
    race<MAP>(r, lo, top, cut, rl.seed, position, IDS, TOK, s);
    if (!PROB) return;
    __syncthreads();
    const float pick = val(s.st[3]);
    const float z = mass(r, m, 1.0f, -INFINITY, Mark{0xFFFFFFFFu, 0xFFFFFFFFu}, top, end_mark(), false, s);
    if (r.t == 0) *PROB = expf(pick - m) / z; // the pick's share of the top_k mass at T
}

// The Metal engine's choice: tf_sample_full for top_k off or past 1,024, else tf_gpu_sample; OWN: rule[r] and meta[r].
template <bool MAP, bool OWN = false>
__device__ void draw(const __nv_bfloat16* L, unsigned V, const Rule* rule, const int* meta, int offset, unsigned* TOK,
                     const long long* IDS, float* PROB) {
    __shared__ Shared s;
    const unsigned row = blockIdx.x;
    const Rule rl = rule[OWN ? row : 0u];
    const unsigned position = static_cast<unsigned>(meta[OWN ? row : 0u] + static_cast<int>(OWN ? 0u : row) + 1 + offset);
    const __nv_bfloat16* L_row = L + static_cast<size_t>(row) * V;
    if (rl.top_k == 0u || rl.top_k > C) {
        sample_full<MAP>(L_row, V, rl, position, IDS, TOK + row, PROB ? PROB + row : nullptr, s);
    } else {
        gpu_sample<MAP>(L_row, V, rl, position, IDS, TOK + row, PROB ? PROB + row : nullptr, s);
    }
}


}  // namespace tf_sample

// Rows of bf16 logits [rows, V] drawn under RULE; row r keys position meta[0] + r + 1 + offset; PROB optional.
extern "C" __global__ void __launch_bounds__(1024) tf_draw(const __nv_bfloat16* L, unsigned V, const tf_sample::Rule* rule,
                                                           const int* meta, int offset, unsigned* TOK, float* PROB) {
    tf_sample::draw<false>(L, V, rule, meta, offset, TOK, nullptr, PROB);
}

#include "sample_rows.cuh"

// The same over a column subset whose token ids are IDS (int64, a draft head's vocabulary): noise and token by id.
extern "C" __global__ void __launch_bounds__(1024) tf_draw_ids(const __nv_bfloat16* L, unsigned V, const tf_sample::Rule* rule,
                                                               const int* meta, int offset, unsigned* TOK, const long long* IDS,
                                                               float* PROB) {
    tf_sample::draw<true>(L, V, rule, meta, offset, TOK, IDS, PROB);
}

#include "pitched_draw.cuh"

// Logical-width sampling over pitched rows; both ID mappings use the same block-owned buffer.
extern "C" __global__ void __launch_bounds__(1024) tf_draw_pitched(const __nv_bfloat16* L, unsigned V, unsigned pitch,
    const tf_sample::Rule* rule, const int* meta, int offset, unsigned* TOK, const long long* IDS, float* PROB) {
    __shared__ tf_sample::Shared s;
    if (IDS) tf_sample::draw_pitched<true>(L, V, rule, meta, offset, TOK, IDS, PROB, pitch, s);
    else tf_sample::draw_pitched<false>(L, V, rule, meta, offset, TOK, nullptr, PROB, pitch, s);
}

// Rows of bf16 logits [rows, V]: row r's LP_WORDS words at OUT + r * LP_WORDS for PICK[r], k (at most 20) best, rank.
extern "C" __global__ void __launch_bounds__(1024) tf_logprob_rows(const __nv_bfloat16* L, unsigned V, const unsigned* PICK,
                                                                   unsigned k, unsigned rank, unsigned* OUT) {
    const unsigned row = blockIdx.x;
    tf_logprob::logprob_row(L + static_cast<size_t>(row) * V, V, PICK[row], k, rank != 0, OUT + static_cast<size_t>(row) * tf_logprob::LP_WORDS);
}

extern "C" __global__ void __launch_bounds__(256) tf_topk_slices(const __nv_bfloat16* L, unsigned V, unsigned k, unsigned slices, float* PV,
                                                                 unsigned* PI) {
    tf_logprob::topk_slice(L, V, k, slices, PV, PI);
}

extern "C" __global__ void __launch_bounds__(256) tf_topk_merge(const float* PV, const unsigned* PI, unsigned n, unsigned k, unsigned* OUT) {
    tf_logprob::topk_merge(PV, PI, n, k, OUT + static_cast<size_t>(blockIdx.x) * tf_logprob::LP_WORDS);
}

// Structured output: row r's disallowed tokens become -inf before its draw; W words a row, t at bit t % 32 of t / 32.
extern "C" __global__ void __launch_bounds__(256) tf_grammar_mask(__nv_bfloat16* L, unsigned V, const unsigned* BITS, unsigned W) {
    const unsigned row = blockIdx.x;
    __nv_bfloat16* x = L + static_cast<size_t>(row) * V;
    for (unsigned w = threadIdx.x; w < W; w += blockDim.x) {
        const unsigned allowed = BITS[static_cast<size_t>(row) * W + w];
        if (allowed == 0xFFFFFFFFu) continue;
        for (unsigned b = 0; b < 32u; b++) {
            const unsigned t = w * 32u + b;
            if (t < V && ((allowed >> b) & 1u) == 0u) x[t] = __ushort_as_bfloat16(static_cast<unsigned short>(0xFF80u));
        }
    }
}
#include "sample_penalties.cuh"
#include "sample_slices.cuh"

// TF_INKLING2_SHARD_SAMPLE (Wave 5 D3): TP-sharded unfiltered keyed Gumbel-max race directly over fp32 logits
// (rounded to bf16 identically to tf_ink2_tobf), writing 16-byte ShardWinner{score, key, global_id, 0} per row.
// Reduces RoCE gather payload from 201 KB/row to 16 B/row (6.43 MB -> 512 B at 32 rows), bit-exact vs tf_draw_rows.
struct ShardWinner {
    float score;
    unsigned key;
    unsigned id;
    unsigned pad;
};

extern "C" __global__ void __launch_bounds__(1024) tf_draw_shard_race(
    const float* __restrict__ L, unsigned stride, unsigned n_real, unsigned col_lo,
    const tf_sample::Rule* __restrict__ rules, const int* __restrict__ metas, int own_rule,
    ShardWinner* __restrict__ out) {
    using namespace tf_sample;
    __shared__ float fsh[NSG];
    __shared__ unsigned ush[NSG], ush2[NSG];
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
    const unsigned row = blockIdx.x;
    const Rule rl = rules[own_rule ? row : 0u];
    const unsigned position = static_cast<unsigned>(metas[own_rule ? row : 0u] + static_cast<int>(own_rule ? 0u : row) + 1);
    const float* L_row = L + static_cast<size_t>(row) * stride;

    float lm = -INFINITY;
    for (unsigned i = t; i < n_real; i += TG) {
        const float v = __bfloat162float(__float2bfloat16_rn(L_row[i])) * rl.inv_t;
        lm = fmaxf(lm, v);
    }
    lm = warp_max(lm);
    if (lane == 0) fsh[sg] = lm;
    __syncthreads();
    float m = -INFINITY;
    for (unsigned g = 0; g < NSG; ++g) m = fmaxf(m, fsh[g]);
    __syncthreads();

    const float lo = m - NEVER;
    float bs = -INFINITY;
    unsigned bk = 0u, bi = 0xFFFFFFFFu;
    for (unsigned i = t; i < n_real; i += TG) {
        const float v = __bfloat162float(__float2bfloat16_rn(L_row[i])) * rl.inv_t;
        if (!(v >= lo)) continue;
        const unsigned k = key(v);
        const unsigned gid = col_lo + i;
        const float score = v - logf(-logf(race_uniform(rl.seed, position, gid)));
        if (beats(score, k, gid, bs, bk, bi)) {
            bs = score;
            bk = k;
            bi = gid;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(FULL, bs, off);
        const unsigned ok = __shfl_xor_sync(FULL, bk, off), oi = __shfl_xor_sync(FULL, bi, off);
        if (beats(os, ok, oi, bs, bk, bi)) { bs = os; bk = ok; bi = oi; }
    }
    __syncthreads();
    if (lane == 0) { fsh[sg] = bs; ush[sg] = bk; ush2[sg] = bi; }
    __syncthreads();
    if (t == 0) {
        for (unsigned g = 0; g < NSG; ++g) {
            if (beats(fsh[g], ush[g], ush2[g], bs, bk, bi)) {
                bs = fsh[g]; bk = ush[g]; bi = ush2[g];
            }
        }
        out[row] = ShardWinner{bs, bk, bi, 0u};
    }
}

// Lever #1: Distributed exact top-K (1 <= top_k <= 64) and adaptive filtered (top_k == 0 with top_p/min_p)
// TP-sharded sampling directly over fp32 logits (rounded to bf16 identically to tf_ink2_tobf).
// Reduces RoCE gather from 402,048 B/row to K*8 B/row/rank (160 B/row/rank for K=20: 628x TP4, 1256x TP2),
// bit-exact vs tf_draw / tf_draw_rows.
namespace tf_sample {

constexpr unsigned SHARD_TOPK_MAX = 64u;

struct ShardCand {
    unsigned key;
    unsigned id;
};

struct ShardAdaptiveRow {
    float local_max;
    float local_z;
    float win_score;
    unsigned win_key;
    unsigned win_id;
    unsigned valid_count;
    unsigned pad0;
    unsigned pad1;
    ShardCand cands[SHARD_TOPK_MAX];
};
static_assert(sizeof(ShardCand) == 8, "ShardCand size");
static_assert(sizeof(ShardAdaptiveRow) == 544, "ShardAdaptiveRow size");

__device__ __forceinline__ float shard_v(const float* __restrict__ L_row, unsigned i, float inv_t) {
    return __bfloat162float(__float2bfloat16_rn(L_row[i])) * inv_t;
}

__device__ __forceinline__ bool shard_is_unfiltered(const Rule& rl) {
    return rl.top_k == 0u && (rl.top_p <= 0.0f || rl.top_p >= 1.0f) && rl.min_log <= -1.0e20f;
}

__device__ __forceinline__ void bitonic_sort_cands(Shared& s, unsigned sort_n, unsigned t) {
    for (unsigned k = 2u; k <= sort_n; k <<= 1) {
        for (unsigned j = k >> 1; j > 0u; j >>= 1) {
            const unsigned p = t ^ j;
            if (p > t && p < sort_n) {
                const unsigned ka = s.ck[t], kb = s.ck[p], ia = s.ci[t], ib = s.ci[p];
                const bool a_first = ka > kb || (ka == kb && ia < ib);
                if (a_first != ((t & k) == 0u)) {
                    s.ck[t] = kb;
                    s.ck[p] = ka;
                    s.ci[t] = ib;
                    s.ci[p] = ia;
                }
            }
            __syncthreads();
        }
    }
}

__device__ Top shard_top_keys(const float* __restrict__ L_row, unsigned n_real, float inv_t, unsigned want, Shared& s) {
    const unsigned t = threadIdx.x;
    unsigned prefix = 0u, pmask = 0u, need = want, above = 0u, ties = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256u) s.hist[t] = 0u;
        __syncthreads();
        for (unsigned i = t; i < n_real; i += TG) {
            const float v = shard_v(L_row, i, inv_t);
            if (isnan(v)) continue;
            const unsigned k = key(v);
            if ((k & pmask) == prefix) atomicAdd(&s.hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0u) {
            unsigned cum = 0u;
            int b = 255;
            for (; b > 0; b--) {
                const unsigned c = s.hist[b];
                if (cum + c >= need) break;
                cum += c;
            }
            s.st[0] = static_cast<unsigned>(b);
            s.st[1] = cum;
            s.st[2] = s.hist[b];
        }
        __syncthreads();
        prefix |= s.st[0] << shift;
        pmask |= 255u << shift;
        above += s.st[1];
        need -= s.st[1];
        ties = s.st[2];
        __syncthreads();
    }
    unsigned idcut = 0xFFFFFFFFu;
    if (ties > need) {
        unsigned ipre = 0u, imask = 0u, ineed = need;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256u) s.hist[t] = 0u;
            __syncthreads();
            for (unsigned i = t; i < n_real; i += TG) {
                const float v = shard_v(L_row, i, inv_t);
                if (isnan(v)) continue;
                if (key(v) == prefix && (i & imask) == ipre) atomicAdd(&s.hist[(i >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (t == 0u) {
                unsigned cum = 0u;
                unsigned b = 0u;
                for (; b < 255u; b++) {
                    const unsigned c = s.hist[b];
                    if (cum + c >= ineed) break;
                    cum += c;
                }
                s.st[0] = b;
                s.st[1] = cum;
            }
            __syncthreads();
            ipre |= s.st[0] << shift;
            imask |= 255u << shift;
            ineed -= s.st[1];
            __syncthreads();
        }
        idcut = ipre;
    }
    return Top{prefix, above, need, idcut};
}

// Extract exact local top-`want` (want <= 64) sorted by (key desc, id asc) into s.ck[0..n-1] / s.ci[0..n-1]
// (local ids in [0, n_real)); when out_hdr != nullptr, also writes local_max, local_z, valid_count into out_hdr.
__device__ unsigned shard_extract_topk(const float* __restrict__ L_row, unsigned n_real, float inv_t, unsigned req_k,
                                       bool need_z, ShardAdaptiveRow* __restrict__ out_hdr, Shared& s) {
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
    float lm = -INFINITY;
    unsigned lcnt = 0u;
    for (unsigned i = t; i < n_real; i += TG) {
        const float v = shard_v(L_row, i, inv_t);
        if (!isnan(v)) {
            lm = fmaxf(lm, v);
            lcnt++;
        }
    }
    lm = warp_max(lm);
    const unsigned wcnt_p1 = warp_sum_u(lcnt);
    if (lane == 0u) {
        s.fsh[sg] = lm;
        s.ush[sg] = wcnt_p1;
    }
    __syncthreads();
    float m = -INFINITY;
    unsigned valid_count = 0u;
    for (unsigned g = 0u; g < NSG; g++) {
        m = fmaxf(m, s.fsh[g]);
        valid_count += s.ush[g];
    }
    __syncthreads();
    if (out_hdr && t == 0u) {
        out_hdr->local_max = m;
        out_hdr->local_z = 0.0f;
        out_hdr->win_score = -INFINITY;
        out_hdr->win_key = 0u;
        out_hdr->win_id = 0xFFFFFFFFu;
        out_hdr->valid_count = valid_count;
        out_hdr->pad0 = 0u;
        out_hdr->pad1 = 0u;
    }

    if (valid_count == 0u || req_k == 0u) {
        return 0u;
    }

    const unsigned want = min(req_k, valid_count);
    const bool finite_m = isfinite(m);
    float ls = 0.0f;
    unsigned near0 = 0u, near1 = 0u, near2 = 0u;

    if (valid_count > want || need_z) {
        for (unsigned i = t; i < n_real; i += TG) {
            const float v = shard_v(L_row, i, inv_t);
            if (isnan(v)) continue;
            if (finite_m) {
                const float dm = v - m;
                if (need_z) ls += expf(dm);
                if (valid_count > want) {
                    if (dm >= -2.0f) near0++;
                    if (dm >= -8.0f) near1++;
                    if (dm >= -20.0f) near2++;
                }
            }
        }
        if (need_z && finite_m) {
            ls = warp_sum(ls);
            if (lane == 0u) s.fsh[sg] = ls;
            __syncthreads();
            if (out_hdr && t == 0u) {
                float z = 0.0f;
                for (unsigned g = 0u; g < NSG; g++) z += s.fsh[g];
                out_hdr->local_z = z;
            }
            __syncthreads();
        }
    }

    s.ck[t] = 0u;
    s.ci[t] = 0xFFFFFFFFu;
    __syncthreads();

    unsigned n_cand = 0u;
    unsigned sort_n = 32u;

    if (valid_count <= want) {
        const unsigned before_in_warp = warp_prefix_exclusive(lcnt, lane);
        const unsigned wc = warp_sum_u(lcnt);
        if (lane == 0u) s.ush[sg] = wc;
        __syncthreads();
        unsigned off = before_in_warp;
        for (unsigned g = 0u; g < sg; g++) off += s.ush[g];
        __syncthreads();
        unsigned at = off;
        for (unsigned i = t; i < n_real; i += TG) {
            const float v = shard_v(L_row, i, inv_t);
            if (!isnan(v)) {
                s.ck[at] = key(v);
                s.ci[at] = i;
                at++;
            }
        }
        n_cand = valid_count;
        while (sort_n < n_cand) sort_n <<= 1;
    } else {
        int window = -1;
        unsigned offset = 0u, n_near = 0u;
        if (finite_m) {
#pragma unroll 1
            for (int w = 0; w < 3; w++) {
                const unsigned nc_w = (w == 0) ? near0 : ((w == 1) ? near1 : near2);
                const unsigned before_in_warp = warp_prefix_exclusive(nc_w, lane);
                const unsigned wc = warp_sum_u(nc_w);
                if (lane == 0u) s.ush[sg] = wc;
                __syncthreads();
                unsigned off = before_in_warp, count = 0u;
                for (unsigned g = 0u; g < NSG; g++) {
                    if (g < sg) off += s.ush[g];
                    count += s.ush[g];
                }
                __syncthreads();
                if (window < 0 && count >= want && count <= C) {
                    window = w;
                    offset = off;
                    n_near = count;
                }
            }
        }
        if (window >= 0) {
            const float floor_v = m - ((window == 0) ? 2.0f : ((window == 1) ? 8.0f : 20.0f));
            unsigned at = offset;
            for (unsigned i = t; i < n_real; i += TG) {
                const float v = shard_v(L_row, i, inv_t);
                if (!isnan(v) && v >= floor_v) {
                    s.ck[at] = key(v);
                    s.ci[at] = i;
                    at++;
                }
            }
            n_cand = n_near;
            while (sort_n < n_near) sort_n <<= 1;
        } else {
            const Top top = shard_top_keys(L_row, n_real, inv_t, want, s);
            if (t == 0u) {
                s.fill[0] = 0u;
                s.fill[1] = 0u;
            }
            __syncthreads();
            for (unsigned i = t; i < n_real; i += TG) {
                const float v = shard_v(L_row, i, inv_t);
                if (isnan(v)) continue;
                const unsigned k = key(v);
                if (k > top.key) {
                    const unsigned at = atomicAdd(&s.fill[0], 1u);
                    s.ck[at] = k;
                    s.ci[at] = i;
                } else if (k == top.key && i <= top.idcut) {
                    const unsigned at = top.above + atomicAdd(&s.fill[1], 1u);
                    s.ck[at] = k;
                    s.ci[at] = i;
                }
            }
            n_cand = top.above + top.need;
            while (sort_n < want) sort_n <<= 1;
        }
    }
    __syncthreads();
    bitonic_sort_cands(s, sort_n, t);
    return min(n_cand, want);
}

// Race over kept sorted candidates s.ck[0..keep-1], s.ci[0..keep-1] using exact uniform (PLAIN_U=true, matching pick())
// or race_uniform (PLAIN_U=false, matching sample_full()).
template <bool PLAIN_U>
__device__ void shard_race_kept(const Rule& rl, unsigned position, unsigned keep, unsigned* TOK, Shared& s) {
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
    float score = -INFINITY;
    unsigned best = 0xFFFFFFFFu;
    if (t < keep) {
        const unsigned gid = s.ci[t];
        const float u = PLAIN_U ? uniform(rl.seed, position, gid) : race_uniform(rl.seed, position, gid);
        score = val(s.ck[t]) - logf(-logf(u));
        best = t;
    }
    const float sm = warp_max(score);
    const unsigned pk = warp_min_u(score == sm ? best : 0xFFFFFFFFu);
    __syncthreads();
    if (lane == 0u) {
        s.fsh[sg] = sm;
        s.ush[sg] = pk;
    }
    __syncthreads();
    if (t == 0u) {
        float bs = -INFINITY;
        unsigned bj = 0xFFFFFFFFu;
        for (unsigned g = 0u; g < NSG; g++) {
            if (s.fsh[g] > bs || (s.fsh[g] == bs && s.ush[g] < bj)) {
                bs = s.fsh[g];
                bj = s.ush[g];
            }
        }
        *TOK = bj < keep ? s.ci[bj] : s.ci[0];
    }
}

}  // namespace tf_sample

// Stage 1 (exact distributed top_k <= 64): extract this rank's local top-K sorted pairs into out[row * slot_k + j].
extern "C" __global__ void __launch_bounds__(1024) tf_draw_shard_topk_local(
    const float* __restrict__ L, unsigned stride, unsigned n_real, unsigned col_lo,
    const tf_sample::Rule* __restrict__ rules, int own_rule, unsigned slot_k,
    tf_sample::ShardCand* __restrict__ out) {
    using namespace tf_sample;
    __shared__ Shared s;
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x;
    const Rule rl = rules[own_rule ? row : 0u];
    const float* L_row = L + static_cast<size_t>(row) * stride;
    const unsigned req_k = min(rl.top_k, slot_k);
    const unsigned got = shard_extract_topk(L_row, n_real, rl.inv_t, req_k, false, nullptr, s);
    ShardCand* dst = out + static_cast<size_t>(row) * slot_k;
    if (t < slot_k) {
        if (t < got) dst[t] = ShardCand{s.ck[t], col_lo + s.ci[t]};
        else dst[t] = ShardCand{0u, 0xFFFFFFFFu};
    }
}

// Stage 2 (exact distributed top_k <= 64): merge world * slot_k gathered candidates, apply exact norm/top_p/min_p
// and keyed Gumbel-max race identically to sample.cu's pick().
extern "C" __global__ void __launch_bounds__(1024) tf_draw_shard_topk_merge(
    const tf_sample::ShardCand* __restrict__ all, unsigned world, unsigned rows, unsigned slot_k,
    const tf_sample::Rule* __restrict__ rules, const int* __restrict__ metas, int own_rule,
    unsigned* __restrict__ TOK) {
    using namespace tf_sample;
    __shared__ Shared s;
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x;
    const Rule rl = rules[own_rule ? row : 0u];
    const unsigned position = static_cast<unsigned>(metas[own_rule ? row : 0u] + static_cast<int>(own_rule ? 0u : row) + 1);
    const unsigned total = world * slot_k;
    if (t < total) {
        const unsigned q = t / slot_k;
        const unsigned j = t % slot_k;
        const ShardCand c = all[(static_cast<size_t>(q) * rows + row) * slot_k + j];
        s.ck[t] = c.key;
        s.ci[t] = c.id;
    } else {
        s.ck[t] = 0u;
        s.ci[t] = 0xFFFFFFFFu;
    }
    __syncthreads();
    unsigned sort_n = 32u;
    while (sort_n < total) sort_n <<= 1;
    bitonic_sort_cands(s, sort_n, t);

    if (t == 0u) {
        const unsigned cap = min(rl.top_k, total);
        unsigned n = 0u;
        while (n < cap && s.ci[n] != 0xFFFFFFFFu) n++;
        unsigned keep = n;
        if (n > 0u) {
            const float m = val(s.ck[0]);
            float norm = 0.0f;
            for (unsigned j = 0u; j < n; j++) norm += expf(val(s.ck[j]) - m);
            if (rl.top_p > 0.0f && rl.top_p < 1.0f) {
                float cum = 0.0f;
                for (unsigned j = 0u; j < n; j++) {
                    cum += expf(val(s.ck[j]) - m) / norm;
                    if (cum >= rl.top_p) {
                        keep = j + 1u;
                        break;
                    }
                }
            }
            if (rl.min_log > -INFINITY) {
                const float floor_p = m + rl.min_log;
                unsigned j = 0u;
                while (j < keep && val(s.ck[j]) >= floor_p) j++;
                keep = j > 0u ? j : 1u;
            }
        }
        s.st[0] = keep;
    }
    __syncthreads();
    const unsigned keep = s.st[0];
    if (keep == 0u) {
        if (t == 0u) TOK[row] = 0u;
        return;
    }
    shard_race_kept<true>(rl, position, keep, TOK + row, s);
}

// Stage 1 (adaptive filtered: top_k == 0 with top_p/min_p, or mixed batch with top_k <= 64 / unfiltered):
// extracts local_max, local_z, valid_count, unfiltered ShardWinner (when needed), and exact local top-64.
extern "C" __global__ void __launch_bounds__(1024) tf_draw_shard_adapt_local(
    const float* __restrict__ L, unsigned stride, unsigned n_real, unsigned col_lo,
    const tf_sample::Rule* __restrict__ rules, const int* __restrict__ metas, int own_rule,
    tf_sample::ShardAdaptiveRow* __restrict__ out) {
    using namespace tf_sample;
    __shared__ Shared s;
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
    const unsigned row = blockIdx.x;
    const Rule rl = rules[own_rule ? row : 0u];
    const float* L_row = L + static_cast<size_t>(row) * stride;

    if (shard_is_unfiltered(rl)) {
        const unsigned position = static_cast<unsigned>(metas[own_rule ? row : 0u] + static_cast<int>(own_rule ? 0u : row) + 1);
        float lm = -INFINITY;
        for (unsigned i = t; i < n_real; i += TG) {
            const float v = shard_v(L_row, i, rl.inv_t);
            lm = fmaxf(lm, v);
        }
        lm = warp_max(lm);
        if (lane == 0u) s.fsh[sg] = lm;
        __syncthreads();
        float m = -INFINITY;
        for (unsigned g = 0u; g < NSG; g++) m = fmaxf(m, s.fsh[g]);
        __syncthreads();
        const float lo = m - NEVER;
        float bs = -INFINITY;
        unsigned bk = 0u, bi = 0xFFFFFFFFu;
        for (unsigned i = t; i < n_real; i += TG) {
            const float v = shard_v(L_row, i, rl.inv_t);
            if (!(v >= lo)) continue;
            const unsigned k = key(v);
            const unsigned gid = col_lo + i;
            const float score = v - logf(-logf(race_uniform(rl.seed, position, gid)));
            if (beats(score, k, gid, bs, bk, bi)) {
                bs = score;
                bk = k;
                bi = gid;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(FULL, bs, off);
            const unsigned ok = __shfl_xor_sync(FULL, bk, off), oi = __shfl_xor_sync(FULL, bi, off);
            if (beats(os, ok, oi, bs, bk, bi)) { bs = os; bk = ok; bi = oi; }
        }
        __syncthreads();
        if (lane == 0u) { s.fsh[sg] = bs; s.ush[sg] = bk; s.ush2[sg] = bi; }
        __syncthreads();
        ShardAdaptiveRow* dst = out + row;
        if (t == 0u) {
            for (unsigned g = 0u; g < NSG; g++) {
                if (beats(s.fsh[g], s.ush[g], s.ush2[g], bs, bk, bi)) {
                    bs = s.fsh[g]; bk = s.ush[g]; bi = s.ush2[g];
                }
            }
            dst->local_max = m;
            dst->local_z = 0.0f;
            dst->win_score = bs;
            dst->win_key = bk;
            dst->win_id = bi;
            dst->valid_count = n_real;
            dst->pad0 = 0u;
            dst->pad1 = 0u;
        }
        if (t < SHARD_TOPK_MAX) dst->cands[t] = ShardCand{0u, 0xFFFFFFFFu};
        return;
    }

    const bool need_z = (rl.top_k == 0u);
    const unsigned req_k = (rl.top_k > 0u && rl.top_k <= SHARD_TOPK_MAX) ? rl.top_k : SHARD_TOPK_MAX;
    ShardAdaptiveRow* dst = out + row;
    const unsigned got = shard_extract_topk(L_row, n_real, rl.inv_t, req_k, need_z, dst, s);
    if (t < SHARD_TOPK_MAX) {
        if (t < got) dst->cands[t] = ShardCand{s.ck[t], col_lo + s.ci[t]};
        else dst->cands[t] = ShardCand{0u, 0xFFFFFFFFu};
    }
}

// Stage 2 (adaptive filtered): merges world * 64 candidates; sets fallback[row] = 1 iff a top_k == 0 filtered row
// needs more than 64 tokens or lands within 1e-4 of the top_p boundary (triggering lockstep gatherCols fallback).
extern "C" __global__ void __launch_bounds__(1024) tf_draw_shard_adapt_merge(
    const tf_sample::ShardAdaptiveRow* __restrict__ all, unsigned world, unsigned rows,
    const tf_sample::Rule* __restrict__ rules, const int* __restrict__ metas, int own_rule,
    unsigned* __restrict__ TOK, unsigned* __restrict__ FALLBACK) {
    using namespace tf_sample;
    __shared__ Shared s;
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x;
    const Rule rl = rules[own_rule ? row : 0u];
    const unsigned position = static_cast<unsigned>(metas[own_rule ? row : 0u] + static_cast<int>(own_rule ? 0u : row) + 1);

    if (shard_is_unfiltered(rl)) {
        if (t == 0u) {
            float bs = -INFINITY;
            unsigned bk = 0u, bi = 0xFFFFFFFFu;
            for (unsigned q = 0u; q < world; q++) {
                const ShardAdaptiveRow& r = all[static_cast<size_t>(q) * rows + row];
                if (beats(r.win_score, r.win_key, r.win_id, bs, bk, bi)) {
                    bs = r.win_score; bk = r.win_key; bi = r.win_id;
                }
            }
            TOK[row] = bi == 0xFFFFFFFFu ? 0u : bi;
            FALLBACK[row] = 0u;
        }
        return;
    }

    const unsigned total = world * SHARD_TOPK_MAX;
    if (t < total) {
        const unsigned q = t / SHARD_TOPK_MAX;
        const unsigned j = t % SHARD_TOPK_MAX;
        const ShardCand c = all[static_cast<size_t>(q) * rows + row].cands[j];
        s.ck[t] = c.key;
        s.ci[t] = c.id;
    } else {
        s.ck[t] = 0u;
        s.ci[t] = 0xFFFFFFFFu;
    }
    __syncthreads();
    unsigned sort_n = 32u;
    while (sort_n < total) sort_n <<= 1;
    bitonic_sort_cands(s, sort_n, t);

    if (rl.top_k > 0u && rl.top_k <= SHARD_TOPK_MAX) {
        if (t == 0u) {
            const unsigned cap = min(rl.top_k, total);
            unsigned n = 0u;
            while (n < cap && s.ci[n] != 0xFFFFFFFFu) n++;
            unsigned keep = n;
            if (n > 0u) {
                const float m = val(s.ck[0]);
                float norm = 0.0f;
                for (unsigned j = 0u; j < n; j++) norm += expf(val(s.ck[j]) - m);
                if (rl.top_p > 0.0f && rl.top_p < 1.0f) {
                    float cum = 0.0f;
                    for (unsigned j = 0u; j < n; j++) {
                        cum += expf(val(s.ck[j]) - m) / norm;
                        if (cum >= rl.top_p) {
                            keep = j + 1u;
                            break;
                        }
                    }
                }
                if (rl.min_log > -INFINITY) {
                    const float floor_p = m + rl.min_log;
                    unsigned j = 0u;
                    while (j < keep && val(s.ck[j]) >= floor_p) j++;
                    keep = j > 0u ? j : 1u;
                }
            }
            s.st[0] = keep;
            FALLBACK[row] = 0u;
        }
        __syncthreads();
        const unsigned keep = s.st[0];
        if (keep == 0u) {
            if (t == 0u) TOK[row] = 0u;
            return;
        }
        shard_race_kept<true>(rl, position, keep, TOK + row, s);
        return;
    }

    // rl.top_k == 0 && (top_p < 1.0 || min_p > 0.0): exact adaptive top-64 check matching sample_full().
    if (t == 0u) {
        unsigned n = 0u;
        const unsigned cap = min(SHARD_TOPK_MAX, total);
        while (n < cap && s.ci[n] != 0xFFFFFFFFu) n++;
        unsigned total_valid = 0u;
        float m = -INFINITY;
        for (unsigned q = 0u; q < world; q++) {
            const ShardAdaptiveRow& r = all[static_cast<size_t>(q) * rows + row];
            total_valid += r.valid_count;
            m = fmaxf(m, r.local_max);
        }
        if (n == 0u || !isfinite(m)) {
            s.st[0] = 0u;
            s.st[1] = 1u; // fallback on degenerate non-finite row
        } else {
            double z_d = 0.0;
            for (unsigned q = 0u; q < world; q++) {
                const ShardAdaptiveRow& r = all[static_cast<size_t>(q) * rows + row];
                if (isfinite(r.local_max) && r.local_z > 0.0f) {
                    z_d += static_cast<double>(r.local_z) * exp(static_cast<double>(r.local_max) - static_cast<double>(m));
                }
            }
            const float norm = static_cast<float>(z_d);
            const float lo = fmaxf(m + rl.min_log, m - NEVER);
            const bool has_top_p = (rl.top_p > 0.0f && rl.top_p < 1.0f);
            bool need_fb = !(norm > 0.0f && isfinite(norm));
            unsigned keep = n;
            if (!need_fb && has_top_p) {
                float cum = 0.0f;
                bool found = false;
                for (unsigned j = 0u; j < n; j++) {
                    const float next = cum + expf(val(s.ck[j]) - m) / norm;
                    if (next >= rl.top_p) {
                        // Guard against tiny float32 sum-order differences between shard Z and full-row group_sum
                        if (world > 1u && (cum > rl.top_p - 1.0e-4f || next < rl.top_p + 1.0e-4f)) {
                            need_fb = true;
                        } else {
                            keep = j + 1u;
                            found = true;
                        }
                        break;
                    }
                    cum = next;
                }
                if (!need_fb && !found) {
                    if (total_valid <= SHARD_TOPK_MAX) keep = n;
                    else need_fb = true;
                }
            } else if (!need_fb) {
                // min_p only (no top_p cut): exact iff no unseen token can reach >= lo
                if (total_valid > SHARD_TOPK_MAX && val(s.ck[SHARD_TOPK_MAX - 1u]) >= lo) {
                    need_fb = true;
                }
            }
            if (!need_fb) {
                unsigned j = 0u;
                while (j < keep && val(s.ck[j]) >= lo) j++;
                if (j == 0u) need_fb = true;
                else keep = j;
            }
            s.st[0] = need_fb ? 0u : keep;
            s.st[1] = need_fb ? 1u : 0u;
        }
        FALLBACK[row] = s.st[1];
    }
    __syncthreads();
    if (s.st[1] != 0u) {
        if (t == 0u) TOK[row] = 0u;
        return;
    }
    shard_race_kept<false>(rl, position, s.st[0], TOK + row, s);
}
