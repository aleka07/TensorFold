// Common EXL3 prompt helpers, after @BobClawblaw (#976) and MiaAI-Lab (Apache-2.0, patches 0004 and 0009).
#pragma once
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
namespace tf_exl3_prompt {
using namespace tf_exl3;
// One mcg tile of K2 half-bits a value (8: 4 bits, 6: 3 bits, 4: 2 bits) from shared memory into this lane's B fragments.
template <int K2>
__device__ __forceinline__ void decode_tile_p(const uint32_t* tile, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t w[lane_words<K2>()];
    int word, offset;
    lane_start<K2>(lane, word, offset);
    for (int i = 0; i < lane_words<K2>(); ++i) w[i] = tile[(word + i) % tile_words<K2>()];
    decode_lane<K2, CB_MCG>(w, lane, b0, b1);
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    tf_common::cp16z(dst, src, valid);
}
using tf_common::cp_commit;
using tf_common::cp_wait;
using qmm_frag::ldmatrix4;
}
namespace tf_exl3_prompt {

constexpr int TPM = 64, TNW = 8;
#include "exl3_prompt_tiles.cuh"

}  // namespace tf_exl3_prompt

// TF_INKLING2_EXL3_PROMPT_128: the same kernels on 128-member items, 16 warps a block (a weight tile a warp, its 64
// accumulators as the 64-member kernels' 8 warps of two tiles hold), the stages in dynamic shared memory. An item's
// weight tiles are decoded once for up to 128 of its expert's rows instead of once per 64; each member's sums run
// over K in the same order through the same mma per 8-member block, so its outputs are the 64-member kernels' bits.
namespace tf_exl3_prompt128 {
using namespace tf_exl3;
using tf_exl3_prompt::cp_async16;
using tf_exl3_prompt::cp_commit;
using tf_exl3_prompt::cp_wait;
using tf_exl3_prompt::decode_tile_p;
using tf_exl3_prompt::ldmatrix4;

constexpr int TPM = 128, TNW = 16;
#include "exl3_prompt_tiles.cuh"

}  // namespace tf_exl3_prompt128
