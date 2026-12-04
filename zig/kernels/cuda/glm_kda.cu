// GLM keeps its existing image, entry points, bounds and compiler flags.
#include "common/kda.cuh"
#include "common/kda_batch.cuh"
#include "common/kda_fused_exact.cuh"
#include "common/kda_wy.cuh"
#include "glm_pdl.cuh"

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_chain(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ G, int g_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm_w, float eps, float lower, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ state_out, float* __restrict__ k_save,
        __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save, float* __restrict__ b_save) {
    glm_pdl::enter();
    chain_kernel_body(
        H, P, p_stride, b_off, A, a_stride, G, g_stride, cs, cw, state_in, a_log, dt_bias, norm_w, eps, lower, rows,
        out, state_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay(
        int H, const float* __restrict__ state_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_kernel_body(H, state_in, k_save, v_save, g_save, b_save, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay_layers(
        int H, const float* __restrict__ state_in, size_t state_stride, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        size_t kv_stride, size_t b_stride, int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_layers_kernel_body(
        H, state_in, state_stride, k_save, v_save, g_save, b_save, kv_stride, b_stride, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_prep(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower, float* __restrict__ q_out,
        float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save,
        float* __restrict__ b_save) {
    glm_pdl::enter();
    prep_kernel_body(
        H, P, p_stride, b_off, A, a_stride, cs, cw, a_log, dt_bias, lower, q_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step(
        int H, const float* __restrict__ state_in, const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_kernel_body<8, 16>(H, state_in, q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
}

extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_out(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out) {
    glm_pdl::enter();
    out_kernel_body(H, y_in, G, g_stride, norm_w, eps, out);
}

// L7b: Single-kernel fused C=32 chunkwise WY KDA prefill (3-term BF16 MMA, 95,872 B dynamic smem, 0 spills).
// Grid: (H, 1, 1), Block: (512, 1, 1). Leaves P (for convShift) and state_in untouched; no const __restrict__ on producer buffers.
extern "C" __global__ void __launch_bounds__(512, 1) tf_glm_kda_wy_c32_bf16_3t(
        int H,
        const __nv_bfloat16* P, int p_stride, int b_off,
        const __nv_bfloat16* A, int a_stride,
        const __nv_bfloat16* G, int g_stride,
        const __nv_bfloat16* cs,
        const float* cw,
        const float* state_in,
        const float* a_log,
        const float* dt_bias,
        const __nv_bfloat16* norm_w,
        float eps, float lower, int rows,
        __nv_bfloat16* out,
        float* state_out) {
    glm_pdl::enter();
    glm_kda_wy::wy_c32_body<2, false>(
        H, P, p_stride, b_off, A, a_stride, G, g_stride,
        cs, cw, state_in, a_log, dt_bias, norm_w, eps, lower, rows, out, state_out);
}

// W3-3 (L7b-Exact): Single-kernel bit-exact (memcmp == 0) fused serial prep+step+out KDA prefill.
// Grid: (H, 1, 1), Block: (1024, 1, 1), static smem = 45,888 B, 0 spills.
// Leaves P (for convShift) and state_in untouched; zero const __restrict__ on producer-written buffers.
extern "C" __global__ void __launch_bounds__(1024, 1) tf_glm_kda_fused_prefill(
        int H,
        const __nv_bfloat16* P, int p_stride, int b_off,
        const __nv_bfloat16* A, int a_stride,
        const __nv_bfloat16* G, int g_stride,
        const __nv_bfloat16* cs,
        const float* cw,
        const float* state_in,
        const float* a_log,
        const float* dt_bias,
        const __nv_bfloat16* norm_w,
        float eps, float lower, int rows,
        __nv_bfloat16* out,
        float* state_out) {
    glm_pdl::enter();
    __shared__ __align__(16) unsigned char smem[glm_kda_exact::FUSED_SMEM_BYTES];
    glm_kda_exact::fused_prefill_body<glm_kda_exact::FUSED_TR>(
        H, P, p_stride, b_off, A, a_stride, G, g_stride,
        cs, cw, state_in, a_log, dt_bias, norm_w, eps, lower, rows, out, state_out, smem);
}

// W3-4 (L4c-Exact): Bit-exact batched multi-stream KDA decode (grid=(H, 1, S), block=1024, S <= 16).
// Passes per-segment descriptors by value in cuda.Args (1,152 B <= 2,048 B) and writes st.proj[0..3*H*DK-1] in-kernel.
extern "C" __global__ void __launch_bounds__(1024, 1) tf_glm_kda_batch_chain(
        int H,
        const __nv_bfloat16* P, int p_stride, int b_off,
        const __nv_bfloat16* A, int a_stride,
        const __nv_bfloat16* G, int g_stride,
        const float* cw,
        const float* a_log,
        const float* dt_bias,
        const __nv_bfloat16* norm_w,
        float eps, float lower,
        __nv_bfloat16* out,
        tf_glm_kda_batch_segs segs) {
    glm_pdl::enter();
    glm_kda_batch::batch_chain_body(
        H, P, p_stride, b_off, A, a_stride, G, g_stride,
        cw, a_log, dt_bias, norm_w, eps, lower, out, segs);
}
