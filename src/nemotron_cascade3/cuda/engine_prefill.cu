#include "engine_internal.cuh"

#include "cuda/core/arch/sm120/gqa_fa_wide.cuh"
#include "cuda/core/moe_grouped_csr.cuh"
#include "moe_core/expert_activation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strix::nemotron_cascade3::detail {
namespace {

__global__ void set_u32_scalar_kernel(unsigned* __restrict__ dst, unsigned val) {
    dst[0] = val;
}

__global__ void unpack_qkv_and_kv_append_batch_kernel(const float* __restrict__ qkv_f32,
                                                      float* __restrict__ q_f32,
                                                      __half* __restrict__ kv_cache,
                                                      std::uint32_t start_pos, std::uint32_t rows,
                                                      std::uint32_t q_w, std::uint32_t num_kv_heads,
                                                      std::uint32_t head_dim) {
    const std::uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const std::uint32_t kv_w = num_kv_heads * head_dim;
    const std::uint32_t qkv_w = q_w + 2U * kv_w;
    const float* src = qkv_f32 + static_cast<std::size_t>(row) * qkv_w;
    float* q_dst = q_f32 + static_cast<std::size_t>(row) * q_w;

    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t stride = gridDim.x * blockDim.x;
    for (std::uint32_t i = col; i < q_w; i += stride) {
        q_dst[i] = src[i];
    }
    const std::uint32_t pos = start_pos + row;
    for (std::uint32_t i = col; i < kv_w; i += stride) {
        const std::uint32_t kv_h = i / head_dim;
        const std::uint32_t d = i - kv_h * head_dim;
        const std::size_t dst_base =
            (static_cast<std::size_t>(pos) * num_kv_heads + kv_h) * (2U * head_dim);
        kv_cache[dst_base + d] = __float2half_rn(src[q_w + i]);
        kv_cache[dst_base + head_dim + d] = __float2half_rn(src[q_w + kv_w + i]);
    }
}

// Generic causal NoPE GQA prefill kernel for small chunks (< 16) or non-128 head_dim micro-fixtures.
// Grid: (num_q_heads, rows), Block: 128 (4 warps). Reads Q from qkv_f32 (stride qkv_w), writes out_f32 (stride q_w).
__global__ void nope_gqa_prefill_generic_kernel(const float* __restrict__ qkv_f32,
                                                const __half* __restrict__ kv_cache,
                                                std::uint32_t start_pos, std::uint32_t rows,
                                                std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
                                                std::uint32_t head_dim, float* __restrict__ out_f32) {
    const std::uint32_t q_h = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    if (q_h >= num_q_heads || row >= rows) return;

    const std::uint32_t group = num_q_heads / num_kv_heads;
    const std::uint32_t kv_h = q_h / group;
    const std::uint32_t seq_len = start_pos + row + 1U;
    const std::uint32_t q_w = num_q_heads * head_dim;
    const std::uint32_t kv_w = num_kv_heads * head_dim;
    const std::uint32_t qkv_w = q_w + 2U * kv_w;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    constexpr std::uint32_t kWarps = 4U;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;

    __shared__ float s_q[kMaxHeadDim];
    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps * kMaxHeadDim];

    const float* q_ptr = qkv_f32 + static_cast<std::size_t>(row) * qkv_w + static_cast<std::size_t>(q_h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    float q_reg[8];
    float o_reg[8];
    const std::uint32_t n_iters = (head_dim + 31U) >> 5U;
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        q_reg[it] = (d < head_dim) ? s_q[d] : 0.0f;
        o_reg[it] = 0.0f;
    }

    float m_val = c3_neg_inf();
    float l_val = 0.0f;
    const std::size_t kv_stride_pos = static_cast<std::size_t>(num_kv_heads) * (2U * head_dim);
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_h) * (2U * head_dim);

    for (std::uint32_t pos = warp; pos < seq_len; pos += kWarps) {
        const __half* k_ptr = kv_cache + pos * kv_stride_pos + kv_head_off;
        const __half* v_ptr = k_ptr + head_dim;
        float dot = 0.0f;
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) dot = fmaf(q_reg[it], __half2float(__ldg(k_ptr + d)), dot);
        }
        dot = c3_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_val, dot);
        const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) o_reg[it] = fmaf(p, __half2float(__ldg(v_ptr + d)), o_reg[it] * alpha);
        }
    }

    if (lane == 0U) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        if (d < head_dim) s_o[warp * head_dim + d] = o_reg[it];
    }
    __syncthreads();

    float* o_dst = out_f32 + static_cast<std::size_t>(row) * q_w + static_cast<std::size_t>(q_h) * head_dim;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float global_m = c3_neg_inf();
        for (std::uint32_t w = 0U; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) global_m = fmaxf(global_m, s_m[w]);
        }
        float total_l = 0.0f;
        float total_o = 0.0f;
        for (std::uint32_t w = 0U; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - global_m);
                total_l += s_l[w] * scale_w;
                total_o += s_o[w * head_dim + d] * scale_w;
            }
        }
        o_dst[d] = total_o / total_l;
    }
}

__global__ void gather_bf16_rows_kernel(const __nv_bfloat16* __restrict__ src,
                                        const std::uint32_t* __restrict__ tok_indices,
                                        __nv_bfloat16* __restrict__ dst,
                                        std::uint32_t total_rows, std::uint32_t hidden) {
    const std::uint32_t out_row = blockIdx.y;
    if (out_row >= total_rows) return;
    const std::uint32_t src_row = tok_indices[out_row];
    const __nv_bfloat16* s_ptr = src + static_cast<std::size_t>(src_row) * hidden;
    __nv_bfloat16* d_ptr = dst + static_cast<std::size_t>(out_row) * hidden;
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        d_ptr[i] = s_ptr[i];
    }
}

// Deterministic, atomic-free MoE routed gather + weighted sum + residual add into h.
__global__ void moe_gather_weighted_add_kernel(const float* __restrict__ sorted_down_f32,
                                               const std::uint32_t* __restrict__ tok_to_sorted,
                                               const float* __restrict__ topk_weights,
                                               float* __restrict__ h_inout,
                                               std::uint32_t rows, std::uint32_t top_k,
                                               std::uint32_t hidden) {
    const std::uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;

    float acc = 0.0f;
    const std::size_t base_k = static_cast<std::size_t>(row) * top_k;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const std::uint32_t sorted_slot = tok_to_sorted[base_k + k];
        const float wt = topk_weights[base_k + k];
        acc = fmaf(wt, sorted_down_f32[static_cast<std::size_t>(sorted_slot) * hidden + col], acc);
    }
    h_inout[static_cast<std::size_t>(row) * hidden + col] += acc;
}

// Helper: Row-major BF16 x BF16 -> FP32 GEMM via cuBLAS:
//   C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
void cublas_bf16_gemm_f32(cublasHandle_t cublas, const __nv_bfloat16* a_bf16,
                          const __nv_bfloat16* b_weight_bf16, float* c_f32,
                          std::uint32_t M, std::uint32_t N, std::uint32_t K,
                          float beta) {
    const float alpha = 1.0f;
    C3_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
        &alpha,
        b_weight_bf16, CUDA_R_16BF, static_cast<int>(K),
        a_bf16, CUDA_R_16BF, static_cast<int>(K),
        &beta,
        c_f32, CUDA_R_32F, static_cast<int>(N),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void ensure_moe_grouped_ptrs(CudaEngine::Impl& impl, std::uint32_t experts) {
    if (impl.d_moe_grp_ptrs != nullptr && impl.h_pinned_moe_grp_ptrs != nullptr &&
        impl.moe_grp_ptrs_experts >= experts) {
        return;
    }
    const std::size_t total_ptrs = static_cast<std::size_t>(experts) * 6U;
    impl.d_moe_grp_ptrs = impl.alloc_device_typed<void*>(total_ptrs);
    if (impl.h_pinned_moe_grp_ptrs != nullptr) {
        (void)cudaFreeHost(impl.h_pinned_moe_grp_ptrs);
        impl.h_pinned_moe_grp_ptrs = nullptr;
    }
    C3_CK(cudaMallocHost(&impl.h_pinned_moe_grp_ptrs, total_ptrs * sizeof(void*)));
    impl.moe_grp_ptrs_experts = experts;
}

struct MoeGroupedBf16HostScratch {
    std::vector<std::uint32_t> active_experts;
    std::vector<int> n_arr;
    std::vector<int> group_sizes;

    explicit MoeGroupedBf16HostScratch(std::uint32_t max_experts) {
        active_experts.reserve(max_experts);
        n_arr.resize(max_experts, 0);
        group_sizes.resize(max_experts, 0);
    }
};

// Launches BF16 x BF16 -> FP32 expert GEMMs grouped by equal token count via cublasGemmBatchedEx
// (exact CUDA_R_32F output; singleton groups fall directly through to cublas_bf16_gemm_f32).
void cublas_bf16_batched_groups_f32(cublasHandle_t cublas, const MoeGroupedBf16HostScratch& grp,
                                    int group_count, std::uint32_t out_dim, std::uint32_t in_dim,
                                    void* const* h_a_ptrs, void* const* h_b_ptrs, void* const* h_c_ptrs,
                                    void* const* d_a_ptrs, void* const* d_b_ptrs, void* const* d_c_ptrs) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    std::size_t offset = 0U;
    for (int g = 0; g < group_count; ++g) {
        const int batch = grp.group_sizes[static_cast<std::size_t>(g)];
        const int cnt = grp.n_arr[static_cast<std::size_t>(g)];
        if (batch == 1) {
            cublas_bf16_gemm_f32(
                cublas,
                static_cast<const __nv_bfloat16*>(h_b_ptrs[offset]),
                static_cast<const __nv_bfloat16*>(h_a_ptrs[offset]),
                static_cast<float*>(h_c_ptrs[offset]),
                static_cast<std::uint32_t>(cnt), out_dim, in_dim, 0.0f);
        } else {
            C3_CUBLAS(cublasGemmBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(out_dim), cnt, static_cast<int>(in_dim),
                &alpha,
                reinterpret_cast<const void* const*>(d_a_ptrs + offset), CUDA_R_16BF, static_cast<int>(in_dim),
                reinterpret_cast<const void* const*>(d_b_ptrs + offset), CUDA_R_16BF, static_cast<int>(in_dim),
                &beta,
                d_c_ptrs + offset, CUDA_R_32F, static_cast<int>(out_dim),
                batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        offset += static_cast<std::size_t>(batch);
    }
}

// Helper: Row-major FP8/NVFP4 weight projection via cuBLASLt FP8 Tensor Cores (output unscaled by weight row_scale).
void quant_gemm_raw_f32(CudaEngine::Impl& impl, const LinearWeight& w, std::size_t weight_row_offset,
                        const std::uint8_t* x_fp8, const float* x_scale_dev,
                        float* y_f32, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                        std::uint8_t* dequant_buf, void* lt_ws, std::size_t lt_ws_bytes,
                        cudaStream_t stream) {
    if (w.quant == WeightQuant::fp8) {
        const std::uint8_t* w_ptr = w.fp8.data + weight_row_offset * K;
        impl.fp8_lt.gemm_f32(w_ptr, x_fp8, x_scale_dev, 1.0f, y_f32, M, N, K, lt_ws, lt_ws_bytes, stream);
    } else {
        const std::uint8_t* fp4_ptr = w.nvfp4.data + weight_row_offset * (K >> 1U);
        const std::uint8_t* sc_ptr = w.nvfp4.scales + weight_row_offset * (K >> 4U);
        C3_CK(launch_dequant_nvfp4_to_fp8(fp4_ptr, sc_ptr, dequant_buf, N, K, stream));
        impl.fp8_lt.gemm_f32(dequant_buf, x_fp8, x_scale_dev, 6.0f, y_f32, M, N, K, lt_ws, lt_ws_bytes, stream);
    }
}

const float* linear_row_scale(const LinearWeight& w) noexcept {
    return (w.quant == WeightQuant::fp8) ? w.fp8.row_scale : w.nvfp4.row_scale;
}

cudaError_t launch_lm_head_gemv_prefill(const LinearWeight& w, const float* x, float* y,
                                        std::uint32_t vocab, std::uint32_t hidden, cudaStream_t stream) {
    switch (w.quant) {
    case WeightQuant::bf16:
        return launch_bf16_gemv(w.bf16, x, y, vocab, hidden, GemvEpilogue::none, stream);
    case WeightQuant::fp8:
        return launch_fp8_gemv(w.fp8, x, y, vocab, hidden, GemvEpilogue::none, stream);
    case WeightQuant::nvfp4:
        return launch_nvfp4_gemv(w.nvfp4, x, y, vocab, hidden, GemvEpilogue::none, stream);
    }
    return cudaErrorInvalidValue;
}

struct PrefillTimer {
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    PrefillTimer() {
        C3_CK(cudaEventCreate(&a));
        C3_CK(cudaEventCreate(&b));
    }
    ~PrefillTimer() {
        if (a) (void)cudaEventDestroy(a);
        if (b) (void)cudaEventDestroy(b);
    }
    void start(cudaStream_t s) { C3_CK(cudaEventRecord(a, s)); }
    double stop_ms(cudaStream_t s) {
        C3_CK(cudaEventRecord(b, s));
        C3_CK(cudaEventSynchronize(b));
        float ms = 0.0f;
        C3_CK(cudaEventElapsedTime(&ms, a, b));
        return static_cast<double>(ms);
    }
};

template <bool Profile>
void run_prefill_chunk(CudaEngine::Impl& impl, std::span<const std::uint32_t> chunk_tokens,
                       std::uint32_t start_pos, bool compute_logits,
                       PrefillProfile* prof = nullptr, PrefillTimer* timer = nullptr) {
    const Config& c = impl.config;
    const auto rows = static_cast<std::uint32_t>(chunk_tokens.size());
    const std::uint32_t H = c.hidden;
    const std::uint32_t d_inner = c.mamba_d_inner();
    const std::uint32_t in_proj_w = c.mamba_in_proj_width();
    const std::uint32_t q_w = c.attn_q_width();
    const std::uint32_t kv_w = c.attn_kv_width();
    const std::uint32_t qkv_w = q_w + 2U * kv_w;
    const std::uint32_t E = c.n_routed_experts;
    const std::uint32_t K = c.num_experts_per_tok;
    cudaStream_t stream = impl.stream;

    // Upload token IDs and run embedding lookup.
    if constexpr (Profile) timer->start(stream);
    C3_CK(cudaMemcpyAsync(impl.d_token_ids, chunk_tokens.data(),
                          static_cast<std::size_t>(rows) * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice, stream));
    C3_CK(launch_embedding_lookup_batch(impl.embeddings, impl.d_token_ids, rows, H, impl.d_h, stream));
    if constexpr (Profile) prof->embed_norm_ms += timer->stop_ms(stream);

    const WeightQuant body_q = impl.stats.quant;
    const bool use_quant = (body_q != WeightQuant::bf16);
    namespace devcsr = ::strix::cuda::core::moe_grouped_csr;
    const int sm_version = impl.stats.sm_major * 10 + impl.stats.sm_minor;
    // Sync-free device-CSR grouped Tensor Core MoE dispatch (default ON).
    // Rollback flag: STRIX_C3_CUDA_MOE_DEVCSR=0 restores the incumbent host-CSR + cuBLAS/cuBLASLt path.
    const bool devcsr_flag = ::strix::envcfg::strict_flag("STRIX_C3_CUDA_MOE_DEVCSR", true);
    const bool devcsr_shape_ok = [&]() {
        if (E == 0U || impl.d_moe_csr_ws == nullptr) return false;
        switch (body_q) {
        case WeightQuant::bf16:
            return devcsr::admits_bf16(c.moe_intermediate_size, H, E, sm_version) &&
                   devcsr::admits_bf16(H, c.moe_intermediate_size, E, sm_version);
        case WeightQuant::fp8:
            return devcsr::admits_fp8(c.moe_intermediate_size, H, E, sm_version) &&
                   devcsr::admits_fp8(H, c.moe_intermediate_size, E, sm_version);
        case WeightQuant::nvfp4:
            return devcsr::admits_nvfp4(c.moe_intermediate_size, H, E, sm_version) &&
                   devcsr::admits_nvfp4(H, c.moe_intermediate_size, E, sm_version);
        }
        return false;
    }();
    const bool use_devcsr_moe = devcsr_flag && devcsr_shape_ok;
    const std::uint32_t devcsr_tile_m = devcsr::select_tile_m(rows, K, E);
    const std::uint32_t devcsr_max_tiles =
        use_devcsr_moe ? devcsr::max_tiles_for(rows, K, E, devcsr_tile_m) : 0U;
    const std::uint32_t max_chunk = std::max(1U, impl.options.max_prefill_chunk);
    const devcsr::CsrPlan devcsr_plan =
        use_devcsr_moe ? devcsr::bind_csr_plan(impl.d_moe_csr_ws, max_chunk, K, E, devcsr_tile_m,
                                               impl.d_sorted_tok_idx, impl.d_tok_to_sorted)
                       : devcsr::CsrPlan{};

    // Host CSR bucketing scratch (only used on rollback / non-admitted shapes when !use_devcsr_moe).
    std::vector<std::uint32_t> expert_counts(use_devcsr_moe ? 0U : E, 0U);
    std::vector<std::uint32_t> expert_offsets(use_devcsr_moe ? 0U : (E + 1U), 0U);
    std::vector<std::uint32_t> expert_cursor(use_devcsr_moe ? 0U : E, 0U);

    // Secondary rollback flag on the host-CSR path: STRIX_C3_CUDA_MOE_GROUPED_GEMM=0 restores per-expert cublasGemmEx.
    const bool use_grouped_bf16_moe =
        !use_devcsr_moe && !use_quant && ::strix::envcfg::strict_flag("STRIX_C3_CUDA_MOE_GROUPED_GEMM", true);
    MoeGroupedBf16HostScratch grp_bf16(use_grouped_bf16_moe ? E : 0U);
    if (use_grouped_bf16_moe && E > 0U) {
        ensure_moe_grouped_ptrs(impl, E);
    }

    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const LayerDevice& ld = impl.layers[l];
        if constexpr (Profile) timer->start(stream);
        C3_CK(launch_rmsnorm_bf16_gain(impl.d_h, ld.norm_weight, c.rms_eps, rows, H,
                                       impl.d_normed_f32, use_quant ? nullptr : impl.d_normed_bf16, stream));
        if (use_quant) {
            C3_CK(launch_quantize_f32_to_fp8_tensor(
                impl.d_normed_f32, impl.d_normed_fp8, impl.d_normed_amax_state,
                static_cast<std::size_t>(rows) * H, stream));
        }
        if constexpr (Profile) prof->embed_norm_ms += timer->stop_ms(stream);

        switch (ld.kind) {
        case LayerKind::mamba2: {
            const std::uint32_t m = ld.kind_index;
            if constexpr (Profile) timer->start(stream);
            if (!use_quant) {
                cublas_bf16_gemm_f32(impl.cublas, impl.d_normed_bf16, ld.mamba.in_proj,
                                     impl.d_mamba_in_proj, rows, in_proj_w, H, 0.0f);
            } else {
                quant_gemm_raw_f32(impl, ld.mamba.in_proj_w, 0U, impl.d_normed_fp8,
                                   &impl.d_normed_amax_state->scale, impl.d_mamba_in_proj,
                                   rows, in_proj_w, H, impl.d_dequant_fp8_main,
                                   impl.d_lt_ws, CudaEngine::Impl::kLtWsPerStream, stream);
                C3_CK(launch_scale_cols_inplace_f32(
                    impl.d_mamba_in_proj, linear_row_scale(ld.mamba.in_proj_w), rows, in_proj_w, stream));
            }
            if constexpr (Profile) prof->mamba_proj_ms += timer->stop_ms(stream);

            if constexpr (Profile) timer->start(stream);
            cuda::mamba2::Mamba2ChunkArgs args{};
            args.weights.conv_weight = ld.mamba.conv_weight;
            args.weights.conv_bias = ld.mamba.conv_bias;
            args.weights.dt_bias = ld.mamba.dt_bias;
            args.weights.ssm_a = ld.mamba.ssm_a;
            args.weights.ssm_d = ld.mamba.ssm_d;
            args.weights.norm_weight = ld.mamba.norm_weight;
            args.in_proj = impl.d_mamba_in_proj;
            args.out = impl.d_mamba_out_f32;
            args.ssm_state = impl.mamba_ssm_states[m];
            args.conv_state = impl.mamba_conv_states[m];
            args.workspace = impl.d_mamba_chunk_ws;
            args.workspace_bytes = impl.mamba_chunk_ws_bytes;
            args.seq_len = rows;
            C3_CK(cuda::mamba2::enqueue_chunk(impl.mamba_params, args, stream));
            if constexpr (Profile) prof->mamba_chunk_ms += timer->stop_ms(stream);

            if constexpr (Profile) timer->start(stream);
            if (!use_quant) {
                C3_CK(launch_f32_to_bf16(impl.d_mamba_out_f32, impl.d_mamba_out_bf16,
                                         static_cast<std::size_t>(rows) * d_inner, stream));
                cublas_bf16_gemm_f32(impl.cublas, impl.d_mamba_out_bf16, ld.mamba.out_proj,
                                     impl.d_h, rows, H, d_inner, 1.0f);
            } else {
                C3_CK(launch_quantize_f32_to_fp8_tensor(
                    impl.d_mamba_out_f32, impl.d_act_fp8, impl.d_amax_state,
                    static_cast<std::size_t>(rows) * d_inner, stream));
                quant_gemm_raw_f32(impl, ld.mamba.out_proj_w, 0U, impl.d_act_fp8,
                                   &impl.d_amax_state->scale, impl.d_tmp_proj_f32,
                                   rows, H, d_inner, impl.d_dequant_fp8_main,
                                   impl.d_lt_ws, CudaEngine::Impl::kLtWsPerStream, stream);
                C3_CK(launch_scale_cols_add_residual_f32(
                    impl.d_tmp_proj_f32, linear_row_scale(ld.mamba.out_proj_w), impl.d_h, rows, H, stream));
            }
            if constexpr (Profile) prof->mamba_proj_ms += timer->stop_ms(stream);
            break;
        }
        case LayerKind::attention: {
            const std::uint32_t a = ld.kind_index;
            if constexpr (Profile) timer->start(stream);
            if (!use_quant) {
                cublas_bf16_gemm_f32(impl.cublas, impl.d_normed_bf16, ld.attn.qkv_proj,
                                     impl.d_attn_qkv_f32, rows, qkv_w, H, 0.0f);
            } else {
                quant_gemm_raw_f32(impl, ld.attn.qkv_proj_w, 0U, impl.d_normed_fp8,
                                   &impl.d_normed_amax_state->scale, impl.d_attn_qkv_f32,
                                   rows, qkv_w, H, impl.d_dequant_fp8_main,
                                   impl.d_lt_ws, CudaEngine::Impl::kLtWsPerStream, stream);
                C3_CK(launch_scale_cols_inplace_f32(
                    impl.d_attn_qkv_f32, linear_row_scale(ld.attn.qkv_proj_w), rows, qkv_w, stream));
            }
            if constexpr (Profile) prof->attn_proj_ms += timer->stop_ms(stream);

            if constexpr (Profile) timer->start(stream);
            const std::uint32_t max_w = std::max(q_w, kv_w);
            const dim3 unpack_grid((max_w + 255U) / 256U, rows);
            unpack_qkv_and_kv_append_batch_kernel<<<unpack_grid, 256U, 0, stream>>>(
                impl.d_attn_qkv_f32, impl.d_attn_q_f32, impl.attn_kv_caches[a],
                start_pos, rows, q_w, c.num_key_value_heads, c.head_dim);
            C3_CK(cudaGetLastError());

            const std::uint32_t gqa = c.attn_gqa_group();
            const bool use_fa_wide = (c.head_dim == 128U) && (gqa >= 2U) && ((gqa & 1U) == 0U) && (rows >= 16U);
            if (use_fa_wide) {
                set_u32_scalar_kernel<<<1U, 1U, 0, stream>>>(impl.d_attn_start, start_pos);
                C3_CK(cudaGetLastError());
                C3_CK(cuda::core::sm120::launch_gqa_fa_wide(
                    impl.d_attn_q_f32, /*gate=*/nullptr, impl.attn_kv_caches[a],
                    impl.d_attn_start, impl.options.max_positions, /*window=*/0U,
                    c.num_attention_heads, c.num_key_value_heads, rows, stream));
            } else {
                const dim3 attn_grid(c.num_attention_heads, rows);
                nope_gqa_prefill_generic_kernel<<<attn_grid, 128U, 0, stream>>>(
                    impl.d_attn_qkv_f32, impl.attn_kv_caches[a], start_pos, rows,
                    c.num_attention_heads, c.num_key_value_heads, c.head_dim, impl.d_attn_q_f32);
                C3_CK(cudaGetLastError());
            }
            if constexpr (Profile) prof->attn_fa_ms += timer->stop_ms(stream);

            if constexpr (Profile) timer->start(stream);
            if (!use_quant) {
                C3_CK(launch_f32_to_bf16(impl.d_attn_q_f32, impl.d_attn_out_bf16,
                                         static_cast<std::size_t>(rows) * q_w, stream));
                cublas_bf16_gemm_f32(impl.cublas, impl.d_attn_out_bf16, ld.attn.o_proj,
                                     impl.d_h, rows, H, q_w, 1.0f);
            } else {
                C3_CK(launch_quantize_f32_to_fp8_tensor(
                    impl.d_attn_q_f32, impl.d_act_fp8, impl.d_amax_state,
                    static_cast<std::size_t>(rows) * q_w, stream));
                quant_gemm_raw_f32(impl, ld.attn.o_proj_w, 0U, impl.d_act_fp8,
                                   &impl.d_amax_state->scale, impl.d_tmp_proj_f32,
                                   rows, H, q_w, impl.d_dequant_fp8_main,
                                   impl.d_lt_ws, CudaEngine::Impl::kLtWsPerStream, stream);
                C3_CK(launch_scale_cols_add_residual_f32(
                    impl.d_tmp_proj_f32, linear_row_scale(ld.attn.o_proj_w), impl.d_h, rows, H, stream));
            }
            if constexpr (Profile) prof->attn_proj_ms += timer->stop_ms(stream);
            break;
        }
        case LayerKind::moe: {
            // 1. Shared expert (unary ReLU^2)
            if (c.n_shared_experts > 0U) {
                if constexpr (Profile) timer->start(stream);
                if (!use_quant) {
                    cublas_bf16_gemm_f32(impl.cublas, impl.d_normed_bf16, ld.moe.shared_up,
                                         impl.d_shared_act_f32, rows, c.shared_intermediate_size, H, 0.0f);
                    moe_core::expert_activation::Args act_args{};
                    act_args.gate_up = impl.d_shared_act_f32;
                    act_args.output = reinterpret_cast<std::uint16_t*>(impl.d_shared_act_bf16);
                    act_args.rows = rows;
                    act_args.width = c.shared_intermediate_size;
                    act_args.gate_up_row = c.shared_intermediate_size;
                    act_args.output_row = c.shared_intermediate_size;
                    act_args.form = moe::ExpertActivation::relu2;
                    C3_CK(moe_core::expert_activation::launch(act_args, 0.0f, 0.0f, stream));

                    cublas_bf16_gemm_f32(impl.cublas, impl.d_shared_act_bf16, ld.moe.shared_down,
                                         impl.d_h, rows, H, c.shared_intermediate_size, 1.0f);
                } else {
                    quant_gemm_raw_f32(impl, ld.moe.shared_up_w, 0U, impl.d_normed_fp8,
                                       &impl.d_normed_amax_state->scale, impl.d_shared_act_f32,
                                       rows, c.shared_intermediate_size, H, impl.d_dequant_fp8_main,
                                       impl.d_lt_ws, CudaEngine::Impl::kLtWsPerStream, stream);
                    C3_CK(launch_scale_cols_relu2_f32(
                        impl.d_shared_act_f32, linear_row_scale(ld.moe.shared_up_w),
                        impl.d_shared_act_f32, rows, c.shared_intermediate_size, stream));
                    C3_CK(launch_quantize_f32_to_fp8_tensor(
                        impl.d_shared_act_f32, impl.d_act_fp8, impl.d_amax_state,
                        static_cast<std::size_t>(rows) * c.shared_intermediate_size, stream));
                    quant_gemm_raw_f32(impl, ld.moe.shared_down_w, 0U, impl.d_act_fp8,
                                       &impl.d_amax_state->scale, impl.d_tmp_proj_f32,
                                       rows, H, c.shared_intermediate_size, impl.d_dequant_fp8_main,
                                       impl.d_lt_ws, CudaEngine::Impl::kLtWsPerStream, stream);
                    C3_CK(launch_scale_cols_add_residual_f32(
                        impl.d_tmp_proj_f32, linear_row_scale(ld.moe.shared_down_w), impl.d_h, rows, H, stream));
                }
                if constexpr (Profile) prof->moe_shared_ms += timer->stop_ms(stream);
            }

            // 2. Exact FP32 router logits + device top-K + CSR bucketing
            const std::uint32_t total_slots = rows * K;
            if (use_devcsr_moe) {
                if constexpr (Profile) timer->start(stream);
                const float one = 1.0f, zero = 0.0f;
                C3_CUBLAS(cublasSgemm(
                    impl.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(E), static_cast<int>(rows), static_cast<int>(H),
                    &one,
                    ld.moe.router_weight, static_cast<int>(H),
                    impl.d_normed_f32, static_cast<int>(H),
                    &zero,
                    impl.d_router_logits, static_cast<int>(E)));

                C3_CK(launch_moe_router_topk_from_logits(
                    impl.d_router_logits, ld.moe.router_bias, rows, E, K,
                    c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
                    impl.d_topk_ids, impl.d_topk_weights, stream));

                // 3. Sync-free device-side CSR + tile schedule (zero D2H / cudaStreamSynchronize!)
                C3_CK(devcsr::enqueue_build_csr(impl.d_topk_ids, rows, K, E, devcsr_plan, stream));
                if constexpr (Profile) prof->moe_router_bucket_ms += timer->stop_ms(stream);

                // 4-7. Grouped Tensor Core up_proj (fused indirect gather + unary ReLU^2) & down_proj
                if (!use_quant) {
                    if constexpr (Profile) timer->start(stream);
                    C3_CK(devcsr::enqueue_grouped_bf16_up_relu2(
                        impl.d_normed_bf16, ld.moe.experts_up, impl.d_moe_act_bf16,
                        devcsr_plan, devcsr_max_tiles, c.moe_intermediate_size, H, stream));
                    C3_CK(devcsr::enqueue_grouped_bf16_down_f32(
                        impl.d_moe_act_bf16, ld.moe.experts_down, impl.d_moe_down_f32,
                        devcsr_plan, devcsr_max_tiles, H, c.moe_intermediate_size, stream));
                    if constexpr (Profile) prof->moe_routed_gemm_ms += timer->stop_ms(stream);
                } else {
                    if constexpr (Profile) timer->start(stream);
                    if (body_q == WeightQuant::fp8) {
                        C3_CK(devcsr::enqueue_grouped_fp8_up_relu2(
                            impl.d_normed_fp8, &impl.d_normed_amax_state->scale,
                            ld.moe.experts_up_w.fp8.data, ld.moe.experts_up_w.fp8.row_scale,
                            impl.d_moe_up_f32, devcsr_plan, devcsr_max_tiles,
                            c.moe_intermediate_size, H, stream));
                    } else {
                        C3_CK(devcsr::enqueue_grouped_nvfp4_up_relu2(
                            impl.d_normed_fp8, &impl.d_normed_amax_state->scale,
                            ld.moe.experts_up_w.nvfp4.data, ld.moe.experts_up_w.nvfp4.scales,
                            ld.moe.experts_up_w.nvfp4.row_scale,
                            impl.d_moe_up_f32, devcsr_plan, devcsr_max_tiles,
                            c.moe_intermediate_size, H, stream));
                    }
                    if constexpr (Profile) prof->moe_routed_gemm_ms += timer->stop_ms(stream);

                    if constexpr (Profile) timer->start(stream);
                    C3_CK(launch_quantize_f32_to_fp8_tensor(
                        impl.d_moe_up_f32, impl.d_act_fp8, impl.d_amax_state,
                        static_cast<std::size_t>(total_slots) * c.moe_intermediate_size, stream));
                    if constexpr (Profile) prof->moe_act_add_ms += timer->stop_ms(stream);

                    if constexpr (Profile) timer->start(stream);
                    if (body_q == WeightQuant::fp8) {
                        C3_CK(devcsr::enqueue_grouped_fp8_down_f32(
                            impl.d_act_fp8, &impl.d_amax_state->scale,
                            ld.moe.experts_down_w.fp8.data, impl.d_moe_down_f32,
                            devcsr_plan, devcsr_max_tiles, H, c.moe_intermediate_size, stream));
                    } else {
                        C3_CK(devcsr::enqueue_grouped_nvfp4_down_f32(
                            impl.d_act_fp8, &impl.d_amax_state->scale,
                            ld.moe.experts_down_w.nvfp4.data, ld.moe.experts_down_w.nvfp4.scales,
                            impl.d_moe_down_f32, devcsr_plan, devcsr_max_tiles,
                            H, c.moe_intermediate_size, stream));
                    }
                    if constexpr (Profile) prof->moe_routed_gemm_ms += timer->stop_ms(stream);
                }
            } else {
                std::chrono::steady_clock::time_point t_rb0;
                if constexpr (Profile) {
                    C3_CK(cudaStreamSynchronize(stream));
                    t_rb0 = std::chrono::steady_clock::now();
                }
                const float one = 1.0f, zero = 0.0f;
                C3_CUBLAS(cublasSgemm(
                    impl.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(E), static_cast<int>(rows), static_cast<int>(H),
                    &one,
                    ld.moe.router_weight, static_cast<int>(H),
                    impl.d_normed_f32, static_cast<int>(H),
                    &zero,
                    impl.d_router_logits, static_cast<int>(E)));

                C3_CK(launch_moe_router_topk_from_logits(
                    impl.d_router_logits, ld.moe.router_bias, rows, E, K,
                    c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
                    impl.d_topk_ids, impl.d_topk_weights, stream));

                // 3. Bucket token-expert pairs by expert on host (pinned transfer; rollback path)
                const std::size_t tk_bytes = static_cast<std::size_t>(total_slots) * sizeof(std::uint32_t);
                C3_CK(cudaMemcpyAsync(impl.h_pinned_topk_ids, impl.d_topk_ids, tk_bytes,
                                      cudaMemcpyDeviceToHost, stream));
                C3_CK(cudaStreamSynchronize(stream));

                std::fill(expert_counts.begin(), expert_counts.end(), 0U);
                for (std::uint32_t i = 0U; i < total_slots; ++i) {
                    ++expert_counts[impl.h_pinned_topk_ids[i]];
                }
                expert_offsets[0] = 0U;
                for (std::uint32_t e = 0U; e < E; ++e) {
                    expert_offsets[e + 1U] = expert_offsets[e] + expert_counts[e];
                    expert_cursor[e] = expert_offsets[e];
                }
                for (std::uint32_t r = 0U; r < rows; ++r) {
                    for (std::uint32_t k = 0U; k < K; ++k) {
                        const std::uint32_t flat = r * K + k;
                        const std::uint32_t e = impl.h_pinned_topk_ids[flat];
                        const std::uint32_t dst = expert_cursor[e]++;
                        impl.h_pinned_sorted_tok_idx[dst] = r;
                        impl.h_pinned_tok_to_sorted[flat] = dst;
                        if (use_quant) impl.h_pinned_sorted_expert_idx[dst] = e;
                    }
                }

                C3_CK(cudaMemcpyAsync(impl.d_sorted_tok_idx, impl.h_pinned_sorted_tok_idx, tk_bytes,
                                      cudaMemcpyHostToDevice, stream));
                C3_CK(cudaMemcpyAsync(impl.d_tok_to_sorted, impl.h_pinned_tok_to_sorted, tk_bytes,
                                      cudaMemcpyHostToDevice, stream));
                if (use_quant) {
                    C3_CK(cudaMemcpyAsync(impl.d_sorted_expert_idx, impl.h_pinned_sorted_expert_idx, tk_bytes,
                                          cudaMemcpyHostToDevice, stream));
                }

                // Build grouped BF16 cuBLAS pointer tables once per MoE layer (reused for both up_proj and down_proj).
                int grouped_bf16_groups = 0;
                std::size_t grouped_bf16_active = 0U;
                if (use_grouped_bf16_moe) {
                    grp_bf16.active_experts.clear();
                    for (std::uint32_t e = 0U; e < E; ++e) {
                        if (expert_counts[e] > 0U) grp_bf16.active_experts.push_back(e);
                    }
                    grouped_bf16_active = grp_bf16.active_experts.size();
                    if (grouped_bf16_active >= 2U) {
                        std::sort(grp_bf16.active_experts.begin(), grp_bf16.active_experts.end(),
                                  [&](std::uint32_t a, std::uint32_t b) {
                                      return expert_counts[a] != expert_counts[b]
                                                 ? (expert_counts[a] < expert_counts[b])
                                                 : (a < b);
                                  });
                        const std::size_t up_exp_stride = static_cast<std::size_t>(c.moe_intermediate_size) * H;
                        const std::size_t dn_exp_stride = static_cast<std::size_t>(H) * c.moe_intermediate_size;
                        void** const h_up_a = impl.h_pinned_moe_grp_ptrs;
                        void** const h_up_b = h_up_a + grouped_bf16_active;
                        void** const h_up_c = h_up_b + grouped_bf16_active;
                        void** const h_dn_a = h_up_c + grouped_bf16_active;
                        void** const h_dn_b = h_dn_a + grouped_bf16_active;
                        void** const h_dn_c = h_dn_b + grouped_bf16_active;
                        std::uint32_t prev_cnt = 0U;
                        bool any_batched_group = false;
                        for (std::size_t idx = 0U; idx < grouped_bf16_active; ++idx) {
                            const std::uint32_t e = grp_bf16.active_experts[idx];
                            const std::uint32_t cnt = expert_counts[e];
                            const std::uint32_t off = expert_offsets[e];
                            if (grouped_bf16_groups == 0 || cnt != prev_cnt) {
                                const auto g = static_cast<std::size_t>(grouped_bf16_groups++);
                                grp_bf16.n_arr[g] = static_cast<int>(cnt);
                                grp_bf16.group_sizes[g] = 1;
                                prev_cnt = cnt;
                            } else {
                                ++grp_bf16.group_sizes[static_cast<std::size_t>(grouped_bf16_groups - 1)];
                                any_batched_group = true;
                            }
                            h_up_a[idx] = const_cast<__nv_bfloat16*>(
                                ld.moe.experts_up + static_cast<std::size_t>(e) * up_exp_stride);
                            h_up_b[idx] = impl.d_moe_gathered_x + static_cast<std::size_t>(off) * H;
                            h_up_c[idx] = impl.d_moe_up_f32 + static_cast<std::size_t>(off) * c.moe_intermediate_size;
                            h_dn_a[idx] = const_cast<__nv_bfloat16*>(
                                ld.moe.experts_down + static_cast<std::size_t>(e) * dn_exp_stride);
                            h_dn_b[idx] = impl.d_moe_act_bf16 + static_cast<std::size_t>(off) * c.moe_intermediate_size;
                            h_dn_c[idx] = impl.d_moe_down_f32 + static_cast<std::size_t>(off) * H;
                        }
                        if (any_batched_group) {
                            C3_CK(cudaMemcpyAsync(impl.d_moe_grp_ptrs, impl.h_pinned_moe_grp_ptrs,
                                                  grouped_bf16_active * 6U * sizeof(void*),
                                                  cudaMemcpyHostToDevice, stream));
                        } else {
                            grouped_bf16_groups = 0;
                        }
                    }
                }

                // 4. Gather normalized inputs per expert bucket
                if (!use_quant) {
                    const dim3 gather_grid((H + 255U) / 256U, total_slots);
                    gather_bf16_rows_kernel<<<gather_grid, 256U, 0, stream>>>(
                        impl.d_normed_bf16, impl.d_sorted_tok_idx, impl.d_moe_gathered_x, total_slots, H);
                    C3_CK(cudaGetLastError());
                } else {
                    C3_CK(launch_gather_fp8_rows(
                        impl.d_normed_fp8, impl.d_sorted_tok_idx, impl.d_act_fp8, total_slots, H, stream));
                }
                if constexpr (Profile) {
                    C3_CK(cudaStreamSynchronize(stream));
                    prof->moe_router_bucket_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rb0).count();
                }

                // 5. Batched per-expert up_proj GEMMs (equal-count experts merged via cublasGemmBatchedEx)
                if constexpr (Profile) timer->start(stream);
                if (!use_quant) {
                    if (grouped_bf16_groups > 0) {
                        void* const* const h_up_a = impl.h_pinned_moe_grp_ptrs;
                        void* const* const h_up_b = h_up_a + grouped_bf16_active;
                        void* const* const h_up_c = h_up_b + grouped_bf16_active;
                        void* const* const d_up_a = impl.d_moe_grp_ptrs;
                        void* const* const d_up_b = d_up_a + grouped_bf16_active;
                        void* const* const d_up_c = d_up_b + grouped_bf16_active;
                        cublas_bf16_batched_groups_f32(
                            impl.cublas, grp_bf16, grouped_bf16_groups, c.moe_intermediate_size, H,
                            h_up_a, h_up_b, h_up_c, d_up_a, d_up_b, d_up_c);
                    } else {
                        const std::size_t up_exp_stride = static_cast<std::size_t>(c.moe_intermediate_size) * H;
                        for (std::uint32_t e = 0U; e < E; ++e) {
                            const std::uint32_t cnt = expert_counts[e];
                            if (cnt == 0U) continue;
                            const std::uint32_t off = expert_offsets[e];
                            cublas_bf16_gemm_f32(
                                impl.cublas,
                                impl.d_moe_gathered_x + static_cast<std::size_t>(off) * H,
                                ld.moe.experts_up + static_cast<std::size_t>(e) * up_exp_stride,
                                impl.d_moe_up_f32 + static_cast<std::size_t>(off) * c.moe_intermediate_size,
                                cnt, c.moe_intermediate_size, H, 0.0f);
                        }
                    }
                } else {
                    // Multi-stream concurrent FP8/NVFP4 expert dispatch (8 streams -> hides small-M tail gaps!)
                    C3_CK(cudaEventRecord(impl.moe_start_ev, stream));
                    for (std::uint32_t s = 0U; s < CudaEngine::Impl::kMoeStreams; ++s) {
                        C3_CK(cudaStreamWaitEvent(impl.moe_streams[s], impl.moe_start_ev, 0U));
                    }
                    auto* ws_base = static_cast<std::uint8_t*>(impl.d_lt_ws);
                    std::uint32_t active_idx = 0U;
                    for (std::uint32_t e = 0U; e < E; ++e) {
                        const std::uint32_t cnt = expert_counts[e];
                        if (cnt == 0U) continue;
                        const std::uint32_t off = expert_offsets[e];
                        const std::uint32_t s = (active_idx++) % CudaEngine::Impl::kMoeStreams;
                        quant_gemm_raw_f32(
                            impl, ld.moe.experts_up_w, static_cast<std::size_t>(e) * c.moe_intermediate_size,
                            impl.d_act_fp8 + static_cast<std::size_t>(off) * H,
                            &impl.d_normed_amax_state->scale,
                            impl.d_moe_up_f32 + static_cast<std::size_t>(off) * c.moe_intermediate_size,
                            cnt, c.moe_intermediate_size, H,
                            impl.d_dequant_fp8_moe[s],
                            ws_base + s * CudaEngine::Impl::kLtWsPerStream,
                            CudaEngine::Impl::kLtWsPerStream,
                            impl.moe_streams[s]);
                    }
                    for (std::uint32_t s = 0U; s < CudaEngine::Impl::kMoeStreams; ++s) {
                        C3_CK(cudaEventRecord(impl.moe_done_ev[s], impl.moe_streams[s]));
                        C3_CK(cudaStreamWaitEvent(stream, impl.moe_done_ev[s], 0U));
                    }
                }
                if constexpr (Profile) prof->moe_routed_gemm_ms += timer->stop_ms(stream);

                // 6. One fused unary ReLU^2 activation launch across all total_slots rows
                if constexpr (Profile) timer->start(stream);
                if (!use_quant) {
                    moe_core::expert_activation::Args act_args{};
                    act_args.gate_up = impl.d_moe_up_f32;
                    act_args.output = reinterpret_cast<std::uint16_t*>(impl.d_moe_act_bf16);
                    act_args.rows = total_slots;
                    act_args.width = c.moe_intermediate_size;
                    act_args.gate_up_row = c.moe_intermediate_size;
                    act_args.output_row = c.moe_intermediate_size;
                    act_args.form = moe::ExpertActivation::relu2;
                    C3_CK(moe_core::expert_activation::launch(act_args, 0.0f, 0.0f, stream));
                } else {
                    C3_CK(launch_moe_scale_relu2_f32(
                        impl.d_moe_up_f32, linear_row_scale(ld.moe.experts_up_w),
                        impl.d_sorted_expert_idx, impl.d_moe_up_f32,
                        total_slots, c.moe_intermediate_size, stream));
                    C3_CK(launch_quantize_f32_to_fp8_tensor(
                        impl.d_moe_up_f32, impl.d_act_fp8, impl.d_amax_state,
                        static_cast<std::size_t>(total_slots) * c.moe_intermediate_size, stream));
                }
                if constexpr (Profile) prof->moe_act_add_ms += timer->stop_ms(stream);

                // 7. Batched per-expert down_proj GEMMs (equal-count experts merged via cublasGemmBatchedEx)
                if constexpr (Profile) timer->start(stream);
                if (!use_quant) {
                    if (grouped_bf16_groups > 0) {
                        void* const* const h_dn_a = impl.h_pinned_moe_grp_ptrs + grouped_bf16_active * 3U;
                        void* const* const h_dn_b = h_dn_a + grouped_bf16_active;
                        void* const* const h_dn_c = h_dn_b + grouped_bf16_active;
                        void* const* const d_dn_a = impl.d_moe_grp_ptrs + grouped_bf16_active * 3U;
                        void* const* const d_dn_b = d_dn_a + grouped_bf16_active;
                        void* const* const d_dn_c = d_dn_b + grouped_bf16_active;
                        cublas_bf16_batched_groups_f32(
                            impl.cublas, grp_bf16, grouped_bf16_groups, H, c.moe_intermediate_size,
                            h_dn_a, h_dn_b, h_dn_c, d_dn_a, d_dn_b, d_dn_c);
                    } else {
                        const std::size_t dn_exp_stride = static_cast<std::size_t>(H) * c.moe_intermediate_size;
                        for (std::uint32_t e = 0U; e < E; ++e) {
                            const std::uint32_t cnt = expert_counts[e];
                            if (cnt == 0U) continue;
                            const std::uint32_t off = expert_offsets[e];
                            cublas_bf16_gemm_f32(
                                impl.cublas,
                                impl.d_moe_act_bf16 + static_cast<std::size_t>(off) * c.moe_intermediate_size,
                                ld.moe.experts_down + static_cast<std::size_t>(e) * dn_exp_stride,
                                impl.d_moe_down_f32 + static_cast<std::size_t>(off) * H,
                                cnt, H, c.moe_intermediate_size, 0.0f);
                        }
                    }
                } else {
                    C3_CK(cudaEventRecord(impl.moe_start_ev, stream));
                    for (std::uint32_t s = 0U; s < CudaEngine::Impl::kMoeStreams; ++s) {
                        C3_CK(cudaStreamWaitEvent(impl.moe_streams[s], impl.moe_start_ev, 0U));
                    }
                    auto* ws_base = static_cast<std::uint8_t*>(impl.d_lt_ws);
                    std::uint32_t active_idx = 0U;
                    for (std::uint32_t e = 0U; e < E; ++e) {
                        const std::uint32_t cnt = expert_counts[e];
                        if (cnt == 0U) continue;
                        const std::uint32_t off = expert_offsets[e];
                        const std::uint32_t s = (active_idx++) % CudaEngine::Impl::kMoeStreams;
                        quant_gemm_raw_f32(
                            impl, ld.moe.experts_down_w, static_cast<std::size_t>(e) * H,
                            impl.d_act_fp8 + static_cast<std::size_t>(off) * c.moe_intermediate_size,
                            &impl.d_amax_state->scale,
                            impl.d_moe_down_f32 + static_cast<std::size_t>(off) * H,
                            cnt, H, c.moe_intermediate_size,
                            impl.d_dequant_fp8_moe[s],
                            ws_base + s * CudaEngine::Impl::kLtWsPerStream,
                            CudaEngine::Impl::kLtWsPerStream,
                            impl.moe_streams[s]);
                    }
                    for (std::uint32_t s = 0U; s < CudaEngine::Impl::kMoeStreams; ++s) {
                        C3_CK(cudaEventRecord(impl.moe_done_ev[s], impl.moe_streams[s]));
                        C3_CK(cudaStreamWaitEvent(stream, impl.moe_done_ev[s], 0U));
                    }
                }
                if constexpr (Profile) prof->moe_routed_gemm_ms += timer->stop_ms(stream);
            }

            // 8. Deterministic atomic-free weighted sum + residual add into d_h
            if constexpr (Profile) timer->start(stream);
            if (!use_quant) {
                const dim3 add_grid((H + 255U) / 256U, rows);
                moe_gather_weighted_add_kernel<<<add_grid, 256U, 0, stream>>>(
                    impl.d_moe_down_f32, impl.d_tok_to_sorted, impl.d_topk_weights,
                    impl.d_h, rows, K, H);
                C3_CK(cudaGetLastError());
            } else {
                C3_CK(launch_moe_gather_weighted_add_scaled(
                    impl.d_moe_down_f32, linear_row_scale(ld.moe.experts_down_w),
                    impl.d_tok_to_sorted, impl.d_topk_ids, impl.d_topk_weights,
                    impl.d_h, rows, K, H, stream));
            }
            if constexpr (Profile) prof->moe_act_add_ms += timer->stop_ms(stream);
            break;
        }
        }
    }

    if (compute_logits) {
        if constexpr (Profile) timer->start(stream);
        const float* last_h = impl.d_h + static_cast<std::size_t>(rows - 1U) * H;
        C3_CK(launch_rmsnorm_bf16_gain(last_h, impl.norm_f, c.rms_eps, 1U, H,
                                       impl.d_normed_f32, nullptr, stream));
        C3_CK(launch_lm_head_gemv_prefill(impl.lm_head_w, impl.d_normed_f32, impl.d_logits,
                                          c.vocab, H, stream));
        C3_CK(launch_argmax_f32(impl.d_logits, c.vocab, impl.d_argmax_vals, impl.d_argmax_ids,
                                impl.d_out_token, stream));
        if constexpr (Profile) prof->lm_head_ms += timer->stop_ms(stream);
    }
}

}  // namespace

std::uint32_t run_prefill(CudaEngine::Impl& impl, std::span<const std::uint32_t> token_ids, bool compute_logits) {
    if (token_ids.empty()) return 0xFFFFFFFFU;
    if (impl.position + token_ids.size() > impl.options.max_positions) {
        throw std::runtime_error("nemotron_cascade3: prefill exceeded max_positions");
    }
    for (const std::uint32_t tok : token_ids) {
        if (tok >= impl.config.vocab) {
            throw std::out_of_range("nemotron_cascade3: prefill token_id out of vocab range");
        }
    }

    C3_CK(cudaSetDevice(impl.options.device_index));

    const std::uint32_t max_chunk = std::max(1U, impl.options.max_prefill_chunk);
    std::size_t offset = 0U;
    while (offset < token_ids.size()) {
        const std::size_t n = std::min<std::size_t>(max_chunk, token_ids.size() - offset);
        const bool is_last = (offset + n == token_ids.size());
        run_prefill_chunk<false>(impl, token_ids.subspan(offset, n), impl.position, compute_logits && is_last);
        impl.position += static_cast<std::uint32_t>(n);
        offset += n;
    }

    std::uint32_t next_token = 0xFFFFFFFFU;
    impl.last_step_screened = false;
    if (compute_logits) {
        C3_CK(cudaMemcpyAsync(impl.h_pinned_out_token, impl.d_out_token, sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost, impl.stream));
        C3_CK(cudaStreamSynchronize(impl.stream));
        next_token = *impl.h_pinned_out_token;
    } else {
        C3_CK(cudaStreamSynchronize(impl.stream));
    }
    return next_token;
}

PrefillProfile run_profile_prefill(CudaEngine::Impl& impl, std::span<const std::uint32_t> token_ids) {
    PrefillProfile prof{};
    prof.tokens = static_cast<std::uint32_t>(token_ids.size());
    if (token_ids.empty()) return prof;
    C3_CK(cudaSetDevice(impl.options.device_index));
    PrefillTimer timer;
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint32_t max_chunk = std::max(1U, impl.options.max_prefill_chunk);
    std::size_t offset = 0U;
    while (offset < token_ids.size()) {
        const std::size_t n = std::min<std::size_t>(max_chunk, token_ids.size() - offset);
        const bool is_last = (offset + n == token_ids.size());
        run_prefill_chunk<true>(impl, token_ids.subspan(offset, n), impl.position, is_last, &prof, &timer);
        impl.position += static_cast<std::uint32_t>(n);
        offset += n;
    }
    impl.last_step_screened = false;
    C3_CK(cudaStreamSynchronize(impl.stream));
    prof.total_wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return prof;
}

}  // namespace strix::nemotron_cascade3::detail
