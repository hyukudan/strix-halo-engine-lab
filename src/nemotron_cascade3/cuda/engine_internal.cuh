#pragma once
// Internal device structures and shared CUDA kernels for strix::nemotron_cascade3::CudaEngine.

#include "strix/nemotron_cascade3/cuda_engine.hpp"
#include "quant_kernels.cuh"

#include "cuda/core/mamba2_cuda.cuh"
#include "strix/env_flags.hpp"
#ifdef STRIX_HAS_CUDA_CORE_KERNELS
#include "cuda/core/head_screened.cuh"
#endif

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemotron_cascade3::detail {

inline void check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("nemotron_cascade3 CUDA error at line ") + std::to_string(line) +
                                 " (" + expr + "): " + cudaGetErrorString(err));
    }
}

inline void check_cublas(cublasStatus_t status, const char* expr, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("nemotron_cascade3 cuBLAS error at line ") + std::to_string(line) +
                                 " (" + expr + "): status " + std::to_string(static_cast<int>(status)));
    }
}

#define C3_CK(expr) ::strix::nemotron_cascade3::detail::check_cuda((expr), #expr, __LINE__)
#define C3_CUBLAS(expr) ::strix::nemotron_cascade3::detail::check_cublas((expr), #expr, __LINE__)

struct MambaLayerDevice {
    __nv_bfloat16* in_proj = nullptr;   // [in_proj_w, hidden] BF16 (when quant == bf16)
    __nv_bfloat16* out_proj = nullptr;  // [hidden, d_inner] BF16 (when quant == bf16)
    LinearWeight in_proj_w{};
    LinearWeight out_proj_w{};
    float* conv_weight = nullptr;       // [conv_ch, conv_kernel] FP32
    float* conv_bias = nullptr;         // [conv_ch] FP32 (nullptr if !config.conv_bias)
    float* dt_bias = nullptr;           // [mamba_num_heads] FP32
    float* ssm_a = nullptr;             // [mamba_num_heads] FP32 (-exp(A_log))
    float* ssm_d = nullptr;             // [mamba_num_heads] FP32
    float* norm_weight = nullptr;       // [d_inner] FP32
};

struct AttentionLayerDevice {
    __nv_bfloat16* qkv_proj = nullptr;  // [q_w + 2*kv_w, hidden] BF16 (when quant == bf16)
    __nv_bfloat16* o_proj = nullptr;    // [hidden, q_w] BF16 (when quant == bf16)
    LinearWeight qkv_proj_w{};
    LinearWeight o_proj_w{};
};

struct MoeLayerDevice {
    float* router_weight = nullptr;       // [n_routed_experts, hidden] FP32 (exact FP32 router matmul)
    float* router_bias = nullptr;         // [n_routed_experts] FP32 (e_score_correction_bias)
    __nv_bfloat16* shared_up = nullptr;   // [shared_inter, hidden] BF16 (when quant == bf16)
    __nv_bfloat16* shared_down = nullptr; // [hidden, shared_inter] BF16 (when quant == bf16)
    __nv_bfloat16* experts_up = nullptr;  // [n_routed_experts, moe_inter, hidden] BF16 (when quant == bf16)
    __nv_bfloat16* experts_down = nullptr;// [n_routed_experts, hidden, moe_inter] BF16 (when quant == bf16)
    LinearWeight shared_up_w{};
    LinearWeight shared_down_w{};
    LinearWeight experts_up_w{};
    LinearWeight experts_down_w{};
};

struct LayerDevice {
    LayerKind kind = LayerKind::mamba2;
    std::uint32_t kind_index = 0U;        // index within mamba / attention / moe list
    __nv_bfloat16* norm_weight = nullptr; // [hidden] BF16
    MambaLayerDevice mamba{};
    AttentionLayerDevice attn{};
    MoeLayerDevice moe{};
};

// Shared device helper: warp-level sum reduction.
__device__ __forceinline__ float c3_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffU, v, 16);
    v += __shfl_xor_sync(0xffffffffU, v, 8);
    v += __shfl_xor_sync(0xffffffffU, v, 4);
    v += __shfl_xor_sync(0xffffffffU, v, 2);
    v += __shfl_xor_sync(0xffffffffU, v, 1);
    return v;
}

__device__ __forceinline__ float c3_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 1));
    return v;
}

__device__ __forceinline__ float c3_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float c3_neg_inf() {
    return __uint_as_float(0xff800000U);
}

__device__ __forceinline__ float c3_relu2(float x) {
    const float r = x > 0.0f ? x : 0.0f;
    return r * r;
}

// Launch wrappers defined in engine.cu (shared by both decode and prefill).
cudaError_t launch_embedding_lookup_batch(const __nv_bfloat16* table, const std::uint32_t* token_ids,
                                          std::uint32_t rows, std::uint32_t hidden, float* out,
                                          cudaStream_t stream);

cudaError_t launch_rmsnorm_bf16_gain(const float* x, const __nv_bfloat16* gain, float eps,
                                     std::uint32_t rows, std::uint32_t hidden,
                                     float* out_f32, __nv_bfloat16* out_bf16, cudaStream_t stream);

cudaError_t launch_rmsnorm_bf16_gain_c1_f16(const float* x, const __nv_bfloat16* gain, float eps,
                                            std::uint32_t hidden, float* out_f32, __half* out_f16,
                                            cudaStream_t stream);

cudaError_t launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);

// Vectorized BF16 GEMV for C=1: y[o] = dot(W[o,:], x) [optionally + residual or relu2].
enum class GemvEpilogue : std::uint8_t { none = 0, add_inplace = 1, relu2 = 2 };

cudaError_t launch_bf16_gemv(const __nv_bfloat16* weight, const float* x, float* y,
                             std::uint32_t out_dim, std::uint32_t in_dim,
                             GemvEpilogue epilogue, cudaStream_t stream);

// Argmax over a single [vocab] FP32 logits row; deterministic lowest-index tie-break.
cudaError_t launch_argmax_f32(const float* logits, std::uint32_t vocab,
                              float* partial_vals, std::uint32_t* partial_ids,
                              std::uint32_t* out_id, cudaStream_t stream);

// Device-side router top-K selection over precomputed FP32 router logits [rows, E].
cudaError_t launch_moe_router_topk_from_logits(const float* router_logits, const float* router_bias,
                                               std::uint32_t rows, std::uint32_t n_experts,
                                               std::uint32_t top_k, std::uint32_t n_group,
                                               std::uint32_t topk_group, bool norm_topk_prob,
                                               float routed_scaling_factor,
                                               std::uint32_t* out_ids, float* out_weights,
                                               cudaStream_t stream);

// Forward declarations of decode and prefill entry points on CudaEngine::Impl.
std::uint32_t run_decode_step(CudaEngine::Impl& impl, std::uint32_t token_id, bool compute_logits);
void materialize_last_logits(CudaEngine::Impl& impl);
std::uint32_t run_prefill(CudaEngine::Impl& impl, std::span<const std::uint32_t> token_ids, bool compute_logits);
DecodeProfile run_profile_decode(CudaEngine::Impl& impl, std::uint32_t steps);
PrefillProfile run_profile_prefill(CudaEngine::Impl& impl, std::span<const std::uint32_t> token_ids);
void invalidate_decode_graph(CudaEngine::Impl& impl) noexcept;

}  // namespace strix::nemotron_cascade3::detail

struct strix::nemotron_cascade3::CudaEngine::Impl {
    Config config{};
    CudaEngineOptions options{};
    CudaEngineStats stats{};
    cuda::mamba2::Mamba2Params mamba_params{};
    std::uint32_t position = 0U;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    // CUDA Graph state for C=1 decode_step(..., compute_logits=true)
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_captured = false;

    // Resident global weights
    __nv_bfloat16* embeddings = nullptr;  // [vocab, hidden] BF16
    __nv_bfloat16* norm_f = nullptr;      // [hidden] BF16
    __nv_bfloat16* lm_head = nullptr;     // [vocab, hidden] BF16 (aliases embeddings if tie_word_embeddings & bf16)
    detail::LinearWeight lm_head_w{};
    bool lm_head_owned = false;

    // Opt-in quantized prefill & fast C=1 decode state (only allocated when options.quant != WeightQuant::bf16)
    static constexpr std::uint32_t kMoeStreams = 8U;
    static constexpr std::size_t kLtWsPerStream = 4ULL * 1024ULL * 1024ULL;
    detail::Fp8LtRunner fp8_lt{};
    cudaStream_t moe_streams[kMoeStreams]{};
    cudaEvent_t moe_start_ev = nullptr;
    cudaEvent_t moe_done_ev[kMoeStreams]{};
    void* d_lt_ws = nullptr;                   // [kMoeStreams * kLtWsPerStream]
    detail::Fp8AmaxState* d_amax_state = nullptr;
    detail::Fp8AmaxState* d_normed_amax_state = nullptr;
    std::uint8_t* d_normed_fp8 = nullptr;      // [chunk, hidden] E4M3
    std::uint8_t* d_act_fp8 = nullptr;         // [max(chunk*max_w, chunk*K*max(H, moe_inter))] E4M3
    float* d_tmp_proj_f32 = nullptr;           // [chunk, hidden] FP32
    std::uint32_t* d_sorted_expert_idx = nullptr; // [chunk * K] uint32
    std::uint32_t* h_pinned_sorted_expert_idx = nullptr;
    std::uint8_t* d_dequant_fp8_main = nullptr;    // NVFP4 -> FP8 scratch for dense layers
    std::uint8_t* d_dequant_fp8_moe[kMoeStreams]{}; // NVFP4 -> FP8 L2-resident scratch per MoE stream

    // Fast C=1 decode FP16 activation buffers & lock-free fusion counters
    __half* d_normed_f16 = nullptr;            // [hidden] FP16
    __half* d_mamba_out_f16 = nullptr;         // [d_inner] FP16
    __half* d_attn_out_f16 = nullptr;          // [q_w] FP16
    __half* d_routed_decode_act_f16 = nullptr; // [K, moe_inter] FP16 (pre-scaled by 1/8 for overflow safety)
    __half* d_shared_act_f16 = nullptr;        // [shared_inter] FP16 (pre-scaled by 1/8 for overflow safety)
    unsigned* d_router_done = nullptr;         // [1] lock-free counter for fused router+topk
    float* d_mamba_group_sq = nullptr;         // [n_groups] lock-free group sum-of-squares
    unsigned* d_mamba_group_done = nullptr;    // [n_groups] lock-free group finish counter

    // Per-layer weights
    std::vector<detail::LayerDevice> layers;

    // Persistent recurrent & KV state
    std::vector<float*> mamba_ssm_states;   // [mamba_count] each [H, P, N] FP32
    std::vector<float*> mamba_conv_states;  // [mamba_count] each [conv_ch, conv_state_taps] FP32
    std::vector<__half*> attn_kv_caches;    // [attn_count]  each [max_positions, kv_heads, 2 * head_dim] FP16

    // Reusable device scratch / activation workspace (sized for max_prefill_chunk)
    float* d_h = nullptr;                   // [chunk, hidden] FP32
    float* d_normed_f32 = nullptr;          // [chunk, hidden] FP32
    __nv_bfloat16* d_normed_bf16 = nullptr; // [chunk, hidden] BF16

    float* d_mamba_in_proj = nullptr;       // [chunk, in_proj_w] FP32
    float* d_mamba_out_f32 = nullptr;       // [chunk, d_inner] FP32
    __nv_bfloat16* d_mamba_out_bf16 = nullptr; // [chunk, d_inner] BF16
    void* d_mamba_decode_scratch = nullptr;
    std::size_t mamba_decode_scratch_bytes = 0U;
    void* d_mamba_chunk_ws = nullptr;
    std::size_t mamba_chunk_ws_bytes = 0U;

    float* d_attn_qkv_f32 = nullptr;        // [chunk, q_w + 2*kv_w] FP32
    float* d_attn_q_f32 = nullptr;          // [chunk, q_w] FP32 (in-place FlashAttention output)
    __nv_bfloat16* d_attn_out_bf16 = nullptr; // [chunk, q_w] BF16
    unsigned* d_attn_start = nullptr;       // [1] uint32 start position for gqa_fa_wide

    // MoE decode & prefill workspace
    float* d_router_logits = nullptr;       // [chunk, n_routed_experts] FP32
    std::uint32_t* d_topk_ids = nullptr;    // [chunk, K] uint32
    float* d_topk_weights = nullptr;        // [chunk, K] FP32
    float* d_shared_act_f32 = nullptr;      // [chunk, shared_inter] FP32
    __nv_bfloat16* d_shared_act_bf16 = nullptr; // [chunk, shared_inter] BF16
    float* d_routed_decode_act = nullptr;   // [K, moe_inter] FP32 (for C=1 decode)

    std::uint32_t* d_sorted_tok_idx = nullptr;  // [chunk * K] uint32
    std::uint32_t* d_tok_to_sorted = nullptr;   // [chunk * K] uint32
    void* d_moe_csr_ws = nullptr;               // device-side CSR metadata scratch (moe_grouped_csr)
    std::size_t moe_csr_ws_bytes = 0U;
    __nv_bfloat16* d_moe_gathered_x = nullptr;  // [chunk * K, hidden] BF16
    float* d_moe_up_f32 = nullptr;              // [chunk * K, moe_inter] FP32
    __nv_bfloat16* d_moe_act_bf16 = nullptr;    // [chunk * K, moe_inter] BF16
    float* d_moe_down_f32 = nullptr;            // [chunk * K, hidden] FP32

    // Logits + argmax + control scalars
    float* d_logits = nullptr;              // [vocab] FP32
    float* d_argmax_vals = nullptr;         // [256] FP32
    std::uint32_t* d_argmax_ids = nullptr;  // [256] uint32
    std::uint32_t* d_out_token = nullptr;   // [1] uint32
    std::uint32_t* d_token_ids = nullptr;   // [chunk] uint32
    std::uint32_t* d_decode_pos = nullptr;  // [1] uint32
#ifdef STRIX_HAS_CUDA_CORE_KERNELS
    // Opt-in EXACT Cauchy-Schwarz screened greedy LM head (cuda/core/head_screened.cuh, STRIX_CASCADE3_SCREENED_LM_HEAD=1).
    std::unique_ptr<::strix::cuda::core::head_screened::ResidentScreen> screened_head;
#endif
    mutable bool last_step_screened = false;

    // Pinned host buffers for zero-overhead D2H/H2D
    std::uint32_t* h_pinned_out_token = nullptr;
    std::uint32_t* h_pinned_topk_ids = nullptr;       // [chunk * K]
    std::uint32_t* h_pinned_sorted_tok_idx = nullptr; // [chunk * K]
    std::uint32_t* h_pinned_tok_to_sorted = nullptr;  // [chunk * K]

    // Lazily allocated pointer tables for BF16 cublasGemmBatchedEx ([6 * E]: up A/B/C, down A/B/C).
    void** d_moe_grp_ptrs = nullptr;
    void** h_pinned_moe_grp_ptrs = nullptr;
    std::uint32_t moe_grp_ptrs_experts = 0U;

    std::vector<void*> device_allocations;

    void* alloc_device(std::size_t bytes) {
        if (bytes == 0U) return nullptr;
        void* ptr = nullptr;
        detail::check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc", __LINE__);
        device_allocations.push_back(ptr);
        return ptr;
    }

    template <typename T>
    T* alloc_device_typed(std::size_t count) {
        return static_cast<T*>(alloc_device(count * sizeof(T)));
    }

    ~Impl() noexcept {
        if (decode_graph_exec != nullptr) {
            (void)cudaGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        if (decode_graph != nullptr) {
            (void)cudaGraphDestroy(decode_graph);
            decode_graph = nullptr;
        }
#ifdef STRIX_HAS_CUDA_CORE_KERNELS
        screened_head.reset();
#endif
        if (cublas != nullptr) {
            (void)cublasDestroy(cublas);
            cublas = nullptr;
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (moe_start_ev != nullptr) {
            (void)cudaEventDestroy(moe_start_ev);
            moe_start_ev = nullptr;
        }
        for (std::uint32_t s = 0U; s < kMoeStreams; ++s) {
            if (moe_done_ev[s] != nullptr) {
                (void)cudaEventDestroy(moe_done_ev[s]);
                moe_done_ev[s] = nullptr;
            }
            if (moe_streams[s] != nullptr) {
                (void)cudaStreamDestroy(moe_streams[s]);
                moe_streams[s] = nullptr;
            }
        }
        if (h_pinned_out_token != nullptr) (void)cudaFreeHost(h_pinned_out_token);
        if (h_pinned_topk_ids != nullptr) (void)cudaFreeHost(h_pinned_topk_ids);
        if (h_pinned_sorted_tok_idx != nullptr) (void)cudaFreeHost(h_pinned_sorted_tok_idx);
        if (h_pinned_tok_to_sorted != nullptr) (void)cudaFreeHost(h_pinned_tok_to_sorted);
        if (h_pinned_sorted_expert_idx != nullptr) (void)cudaFreeHost(h_pinned_sorted_expert_idx);
        if (h_pinned_moe_grp_ptrs != nullptr) (void)cudaFreeHost(h_pinned_moe_grp_ptrs);
        for (void* p : device_allocations) {
            if (p != nullptr) (void)cudaFree(p);
        }
        device_allocations.clear();
    }
};
