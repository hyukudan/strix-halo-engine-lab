#pragma once
// NVIDIA Nemotron-Labs-Cascade-3-30B-A3B HIP (gfx1151 Wave32) inference engine.
// Supports loading BF16 safetensors checkpoints directly onto 1x Strix Halo (128 GiB UMA) or
// 2x Strix Halo TP2 (world_size = 2, rank = 0|1) with optional in-memory load-time quantization
// (BF16 / FP16 / Q8_0 / INT4, zero disk weight modifications), Wave32 Mamba-2 decode/chunked SSD,
// NoPE GQA decode + dense_flash_prefill, unary ReLU^2 MoE, and HIP-Graph-captured C=1 decode.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "strix/nemotron_cascade3/config.hpp"
#include "strix/nemotron_cascade3/engine_types.hpp"
#include "strix/nemotron_cascade3/reference_cpu.hpp"

namespace strix::nemotron_cascade3 {

// In-memory linear weight storage format (quantized at load time from BF16 safetensors; zero disk modifications).
enum class WeightFormat : std::uint8_t {
    bf16 = 0,  // Direct BF16 safetensors upload (2 B/weight)
    fp16 = 1,  // Load-time FP16 conversion (2 B/weight, native gfx1151 FP16 WMMA)
    q8_0 = 2,  // Load-time GGML Q8_0 (34 B / 32 weights, ~1.06 B/weight)
    int4 = 3,  // Load-time symmetric Q4_0 group-32 (18 B / 32 weights, ~0.56 B/weight)
};

[[nodiscard]] constexpr const char* weight_format_name(WeightFormat fmt) noexcept {
    switch (fmt) {
    case WeightFormat::bf16: return "bf16";
    case WeightFormat::fp16: return "fp16";
    case WeightFormat::q8_0: return "q8_0";
    case WeightFormat::int4: return "int4";
    }
    return "bf16";
}

[[nodiscard]] inline WeightFormat parse_weight_format(std::string_view text) {
    if (text == "bf16" || text == "BF16") return WeightFormat::bf16;
    if (text == "fp16" || text == "f16" || text == "FP16" || text == "F16") return WeightFormat::fp16;
    if (text == "q8_0" || text == "q8" || text == "Q8_0" || text == "Q8") return WeightFormat::q8_0;
    if (text == "int4" || text == "q4_0" || text == "q4" || text == "INT4" || text == "Q4_0") return WeightFormat::int4;
    throw std::invalid_argument("nemotron_cascade3: unsupported weight format '" + std::string(text) +
                                "' (expected bf16, fp16, q8_0, or int4)");
}

// MoE sharding strategy when world_size > 1 (both require exactly 1 all-reduce per MoE layer).
enum class MoeTpStrategy : std::uint8_t {
    tp_split = 0,    // Split intermediate widths (1856 -> 928 routed, 3712 -> 1856 shared): zero token skew
    ep_experts = 1,  // Shard routed experts across ranks (128 -> 64/rank) + split shared (3712 -> 1856)
};

[[nodiscard]] constexpr const char* moe_tp_strategy_name(MoeTpStrategy s) noexcept {
    return s == MoeTpStrategy::ep_experts ? "ep_experts" : "tp_split";
}

[[nodiscard]] inline MoeTpStrategy parse_moe_tp_strategy(std::string_view text) {
    if (text == "tp_split" || text == "tp") return MoeTpStrategy::tp_split;
    if (text == "ep_experts" || text == "ep") return MoeTpStrategy::ep_experts;
    throw std::invalid_argument("nemotron_cascade3: unsupported moe_tp_strategy '" + std::string(text) +
                                "' (expected tp_split or ep_experts)");
}

// Pluggable in-place FP32 All-Reduce (sum across all TP ranks) ordered on `hip_stream`.
// `device_buf` points to `count` FP32 values on the current HIP device.
// `tag_kind`: 1 = Mamba-2 out_proj, 2 = Attention o_proj, 3 = MoE combined (shared + routed).
using HipAllReduceFn = std::function<void(float* device_buf, std::size_t count, void* hip_stream,
                                          std::uint32_t layer_index, std::uint32_t tag_kind)>;

// Optional fused All-Reduce + residual add callback (`dst_h[i] += local_partial[i] + peer_partial[i]`)
// with `next_count` hint (0 on the final collective of a step) for USB4 GPU-direct `expect_next` pre-posting
// and wire compression (`BF16` / `INT8_G256` / `I4B64`). When set, preferred over `all_reduce`.
using HipAllReduceAddFn = std::function<void(float* local_partial, float* dst_h, std::size_t count,
                                             std::size_t next_count, void* hip_stream,
                                             std::uint32_t layer_index, std::uint32_t tag_kind)>;

// Optional descriptor for fusing the next layer's (or final) RMSNorm directly into the TP2
// all-reduce + residual-add kernel (`dst_h += rank0 + rank1; out_norm = rmsnorm(dst_h) * gain`).
struct HipNextNormHint {
    const std::uint16_t* norm_weight = nullptr;  // [hidden] BF16 gain (nullptr disables fusion)
    float eps = 1e-5f;
    std::uint32_t rows = 0U;
    std::uint32_t hidden = 0U;
    float* out_f32 = nullptr;                    // [rows, hidden] FP32 (written iff emit_f32 && out_f32 != nullptr)
    std::uint16_t* out_16 = nullptr;             // [rows, hidden] FP16/BF16 (written iff emit_16 && out_16 != nullptr)
    bool emit_f32 = true;                        // false skips redundant FP32 write on non-MoE layers
    bool emit_16 = false;
    bool out_is_f16 = true;
};

// Optional fused All-Reduce + residual add + next RMSNorm callback. Returns true if it fused
// the `next_norm` computation (caller skips the standalone RMSNorm launch), or false if it only
// performed the reduce+add.
using HipAllReduceAddNormFn = std::function<bool(float* local_partial, float* dst_h, std::size_t count,
                                                 std::size_t next_count, const HipNextNormHint& next_norm,
                                                 void* hip_stream, std::uint32_t layer_index,
                                                 std::uint32_t tag_kind)>;

// Optional symmetric 2-rank byte exchange on `hip_stream` (used for vocab-sharded TP2 LM head argmax & logits gather).
using HipExchangeBytesFn = std::function<void(const void* local_dev, void* remote_dev, std::size_t bytes,
                                              void* hip_stream, std::uint32_t layer_index, std::uint32_t tag_kind)>;

struct HipEngineOptions {
    int device_index = 0;                     // HIP device ordinal (default: GPU 0)
    std::uint32_t max_positions = 16384U;     // Maximum sequence length (KV cache capacity per attention layer)
    std::uint32_t max_prefill_chunk = 8192U;  // Maximum tokens processed per prefill chunk (1x expert weight pass at 8K!)
    WeightFormat weight_format = WeightFormat::bf16;  // In-memory linear matrix storage format
    bool quantize_lm_head = false;            // If false, keep lm_head in BF16 even when layer weights are quantized
    bool moe_iu4_turbo = false;               // Opt-in rotated IU4 W4A4 routed MoE prefill (STRIX_C3_MOE_IU4_TURBO=1)
    bool iu4_dense_turbo = false;             // Opt-in rotated IU4 W4A4 dense & shared expert prefill (STRIX_C3_IU4_DENSE_TURBO=1)
    bool use_hip_graph = true;                // Capture and replay HIP Graph for C=1 decode_step() (world_size == 1)
    bool use_tp2_graph = false;               // Opt-in segmented HIP Graph capture for TP2 C=1 decode
    std::size_t max_ring_chunk_bytes = 0U;    // Optional Cascade-3-scoped direct-ring subchunk cap (0 = disabled)
    std::uint32_t world_size = 1U;            // Tensor-parallel world size: 1 (single Strix Halo) or 2 (TP2 pair)
    std::uint32_t rank = 0U;                  // Local rank in [0, world_size)
    MoeTpStrategy moe_tp_strategy = MoeTpStrategy::tp_split;
    HipAllReduceFn all_reduce{};              // Required when world_size > 1 (unless all_reduce_add[_norm] is set)
    HipAllReduceAddFn all_reduce_add{};       // Optional fused reduce+add with expect_next hint & wire compression
    HipAllReduceAddNormFn all_reduce_add_norm{};  // Optional fused reduce+add+next RMSNorm (highest priority)
    HipExchangeBytesFn exchange_bytes{};      // Optional symmetric byte exchange (enables vocab-sharded TP2 LM head)
    bool shard_lm_head_tp = false;            // Shard lm_head across TP2 vocab rows when exchange_bytes is provided
    bool quiet = false;                       // Suppress load progress messages
    bool split_gqa_scores = false;           // Experimental tiled QK with ordered online BF16 decode
    // Optional transport verdict per decode step or prefill chunk, including calls without logits.
    std::function<void(void*)> enqueue_wire_status{};  // After all reductions, outside graph capture
    std::function<void(std::uint32_t)> settle_wire_status{};  // After stream completion, before commit
};

struct HipEngineStats {
    std::uint64_t weight_bytes = 0ULL;
    std::uint64_t state_bytes = 0ULL;
    std::uint64_t workspace_bytes = 0ULL;
    std::uint64_t all_reduces = 0ULL;
    double load_seconds = 0.0;
    std::string device_name;
    std::string gcn_arch_name;
    int compute_units = 0;
    WeightFormat weight_format = WeightFormat::bf16;
    std::uint32_t world_size = 1U;
    std::uint32_t rank = 0U;
};

class HipEngine {
public:
    ~HipEngine();
    HipEngine(const HipEngine&) = delete;
    HipEngine& operator=(const HipEngine&) = delete;
    HipEngine(HipEngine&&) noexcept;
    HipEngine& operator=(HipEngine&&) noexcept;

    // Loads a Nemotron-H Hugging Face config.json into a validated Cascade-3 Config.
    [[nodiscard]] static Config config_from_hf_json(const std::filesystem::path& config_json_path);

    // Loads BF16 safetensors shards from `model_dir` (expects config.json + model.safetensors[.index.json]),
    // applying rank-local TP sharding and optional in-memory quantization on load.
    [[nodiscard]] static std::unique_ptr<HipEngine> load_safetensors(const std::filesystem::path& model_dir,
                                                                     const HipEngineOptions& options = {});

    // Uploads FP32 reference weights (with TP sharding and optional in-memory quantization)
    // for micro-shape / synthetic parity testing against strix::nemotron_cascade3::ref::forward_tokens().
    [[nodiscard]] static std::unique_ptr<HipEngine> from_host_weights(const Config& config,
                                                                      const ref::BackboneWeights& weights,
                                                                      const HipEngineOptions& options = {});

    // Clears all Mamba-2 SSM/conv states and Attention KV caches and resets position() to 0.
    void reset();

    // Runs multi-token prefill starting at current position(), advancing position() by token_ids.size().
    // When compute_logits == true, computes logits for the last token and returns its greedy argmax ID;
    // otherwise returns UINT32_MAX.
    [[nodiscard]] std::uint32_t prefill(std::span<const std::uint32_t> token_ids, bool compute_logits = true);

    // Runs single-token (C=1) decode at current position(), advancing position() by 1.
    // Uses HIP Graph capture/replay when using_hip_graph() && compute_logits (segmented for TP2).
    [[nodiscard]] std::uint32_t decode_step(std::uint32_t token_id, bool compute_logits = true);

    // Copies the last computed logits [vocab] from device to `dst` (must have size == config().vocab).
    void copy_last_logits(std::span<float> dst) const;

    // Row-range state transfer helpers for context-parallel window ring prefill (strix/pair/window_ring.hpp).
    //   - mamba2 layers: full recurrent SSM + conv state (independent of [row_begin, row_end))
    //   - attention layers: K then V cache rows [row_begin, row_end) (position-major)
    //   - moe layers: 0 bytes (stateless; export/import are no-ops after argument validation)
    // Both export_state_rows and import_state_rows synchronize on the engine stream before returning.
    [[nodiscard]] std::size_t state_row_bytes(std::uint32_t layer, std::uint32_t row_begin,
                                              std::uint32_t row_end) const;
    void export_state_rows(std::uint32_t layer, std::uint32_t row_begin, std::uint32_t row_end,
                           void* host) const;
    void import_state_rows(std::uint32_t layer, std::uint32_t row_begin, std::uint32_t row_end,
                           const void* host);

    // True when this engine holds full (unsharded) layer weights on this rank (world_size == 1).
    // Context-parallel window_ring prefill requires full weights on both ranks.
    [[nodiscard]] bool has_full_weights() const noexcept;

    // Enables or disables HIP Graph capture/replay for decode_step() without reloading weights.
    void set_use_hip_graph(bool enabled);

    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] const HipEngineStats& stats() const noexcept;
    [[nodiscard]] std::uint32_t position() const noexcept;
    [[nodiscard]] bool using_hip_graph() const noexcept;
    [[nodiscard]] std::uint32_t world_size() const noexcept;
    [[nodiscard]] std::uint32_t rank() const noexcept;

    struct Impl;

private:
    explicit HipEngine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::nemotron_cascade3
