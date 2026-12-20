#pragma once
// NVIDIA Nemotron-Labs-Cascade-3-30B-A3B CUDA sm_120a inference engine.
// Supports loading BF16 safetensors checkpoints directly onto one CUDA GPU (or host reference weights
// for micro-shape parity checks), chunked SSD Mamba-2 + FlashAttention NoPE GQA + token-grouped
// unary ReLU^2 MoE prefill, and CUDA-Graph-captured single-token (C=1) decode.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "strix/nemotron_cascade3/config.hpp"
#include "strix/nemotron_cascade3/engine_types.hpp"
#include "strix/nemotron_cascade3/reference_cpu.hpp"

namespace strix::nemotron_cascade3 {

enum class WeightQuant : std::uint8_t {
    bf16 = 0,   // Exact BF16 reference weights (default, ~58.8 GiB)
    fp8 = 1,    // In-memory per-row FP8 E4M3 weights (~29.6 GiB)
    nvfp4 = 2,  // In-memory NVFP4 E2M1 + per-16 E4M3 block scale + per-row FP32 global scale (~17.5 GiB)
};

enum class LmHeadQuant : std::uint8_t {
    auto_match = 0,  // Matches body quant (bf16 -> bf16, fp8 -> fp8, nvfp4 -> nvfp4); overrideable
    bf16 = 1,
    fp8 = 2,
    nvfp4 = 3,
};

[[nodiscard]] inline WeightQuant resolve_lm_head_quant(WeightQuant body, LmHeadQuant lm) noexcept {
    switch (lm) {
    case LmHeadQuant::bf16: return WeightQuant::bf16;
    case LmHeadQuant::fp8: return WeightQuant::fp8;
    case LmHeadQuant::nvfp4: return WeightQuant::nvfp4;
    case LmHeadQuant::auto_match:
    default:
        return body;
    }
}

[[nodiscard]] inline const char* weight_quant_name(WeightQuant q) noexcept {
    switch (q) {
    case WeightQuant::bf16: return "bf16";
    case WeightQuant::fp8: return "fp8";
    case WeightQuant::nvfp4: return "nvfp4";
    }
    return "unknown";
}

struct CudaEngineOptions {
    int device_index = 0;                  // CUDA device ordinal (default: GPU 0)
    std::uint32_t max_positions = 16384U;  // Maximum sequence length (KV cache capacity per attention layer)
    std::uint32_t max_prefill_chunk = 2048U;  // Maximum tokens processed per prefill chunk
    bool use_cuda_graph = true;            // Capture and replay CUDA Graph for C=1 decode_step()
    bool quiet = false;                    // Suppress load progress messages
    WeightQuant quant = WeightQuant::bf16; // In-memory weight quantization (default: exact BF16)
    LmHeadQuant lm_head_quant = LmHeadQuant::auto_match;  // LM head quantization policy
};

struct CudaEngineStats {
    std::uint64_t weight_bytes = 0ULL;
    std::uint64_t state_bytes = 0ULL;
    std::uint64_t workspace_bytes = 0ULL;
    double load_seconds = 0.0;
    std::string device_name;
    int sm_major = 0;
    int sm_minor = 0;
    WeightQuant quant = WeightQuant::bf16;
    WeightQuant lm_head_quant = WeightQuant::bf16;
};

struct DecodeProfile {
    double embed_ms = 0.0;
    double rmsnorm_ms = 0.0;
    double mamba_in_proj_ms = 0.0;
    double mamba_ssm_core_ms = 0.0;
    double mamba_out_proj_ms = 0.0;
    double attn_qkv_proj_ms = 0.0;
    double attn_kv_gqa_ms = 0.0;
    double attn_o_proj_ms = 0.0;
    double moe_router_ms = 0.0;
    double moe_shared_ms = 0.0;
    double moe_routed_up_ms = 0.0;
    double moe_routed_down_ms = 0.0;
    double lm_head_ms = 0.0;
    double argmax_ms = 0.0;
    double total_gpu_ms = 0.0;
    std::uint32_t steps_averaged = 0U;
};

struct PrefillProfile {
    double embed_norm_ms = 0.0;
    double mamba_proj_ms = 0.0;
    double mamba_chunk_ms = 0.0;
    double attn_proj_ms = 0.0;
    double attn_fa_ms = 0.0;
    double moe_shared_ms = 0.0;
    double moe_router_bucket_ms = 0.0;
    double moe_routed_gemm_ms = 0.0;
    double moe_act_add_ms = 0.0;
    double lm_head_ms = 0.0;
    double total_wall_ms = 0.0;
    std::uint32_t tokens = 0U;
};

// Loads a Nemotron-H Hugging Face config.json into a validated Cascade-3 Config.
[[nodiscard]] Config config_from_hf_json(const std::filesystem::path& config_json_path);

class CudaEngine {
public:
    ~CudaEngine();
    CudaEngine(const CudaEngine&) = delete;
    CudaEngine& operator=(const CudaEngine&) = delete;
    CudaEngine(CudaEngine&&) noexcept;
    CudaEngine& operator=(CudaEngine&&) noexcept;

    // Loads BF16 safetensors shards from `model_dir` (expects config.json + model.safetensors[.index.json]).
    [[nodiscard]] static std::unique_ptr<CudaEngine> load_safetensors(const std::filesystem::path& model_dir,
                                                                      const CudaEngineOptions& options = {});

    // Uploads FP32 reference weights (converted to BF16 for matrix weights, FP32 for router/Mamba aux)
    // for micro-shape / synthetic parity testing against strix::nemotron_cascade3::ref::forward_tokens().
    [[nodiscard]] static std::unique_ptr<CudaEngine> from_host_weights(const Config& config,
                                                                       const ref::BackboneWeights& weights,
                                                                       const CudaEngineOptions& options = {});

    // Clears all Mamba-2 SSM/conv states and Attention KV caches and resets position() to 0.
    void reset();

    // Runs multi-token prefill starting at current position(), advancing position() by token_ids.size().
    // When compute_logits == true, computes logits for the last token and returns its greedy argmax ID;
    // otherwise returns UINT32_MAX.
    [[nodiscard]] std::uint32_t prefill(std::span<const std::uint32_t> token_ids, bool compute_logits = true);

    // Runs single-token (C=1) decode at current position(), advancing position() by 1.
    // Uses CUDA Graph capture/replay when using_cuda_graph() && compute_logits.
    [[nodiscard]] std::uint32_t decode_step(std::uint32_t token_id, bool compute_logits = true);

    // Copies the last computed logits [vocab] from device to `dst` (must have size == config().vocab).
    void copy_last_logits(std::span<float> dst) const;

    // Enables or disables CUDA Graph capture/replay for decode_step() without reloading weights.
    void set_use_cuda_graph(bool enabled);

    // Profiles per-component GPU time for C=1 decode (averaged over `steps` steps) and a prefill chunk.
    [[nodiscard]] DecodeProfile profile_decode(std::uint32_t steps = 8U);
    [[nodiscard]] PrefillProfile profile_prefill(std::span<const std::uint32_t> token_ids);

    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] const CudaEngineStats& stats() const noexcept;
    [[nodiscard]] std::uint32_t position() const noexcept;
    [[nodiscard]] bool using_cuda_graph() const noexcept;

    struct Impl;

private:
    explicit CudaEngine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::nemotron_cascade3
