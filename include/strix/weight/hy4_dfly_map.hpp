#pragma once
// Hy4-flash / Hy4.1-flash DFly2 drafter: the official checkpoint shard (v4.0: model-00148-of-00148.safetensors,
// 87 BF16 tensors; v4.1: model-00132-of-00132.safetensors, 91 BF16 tensors, every tensor named model.dfly_layers.*)
// described as DATA on the shared tensor_map checker. The BF16 official drafter has no embedding and no head of its
// own (the target's are used). Roles on the shared parallel-block-drafter contract (strix/spec/block_parallel.hpp,
// presets hy4_dfly2 / hy4_dfly2_v41): component "dfly.fusion" = slot-0 or fuse012 fusion, "dfly.correction" = hidden
// correction, "dfly.logit_correction" = low-rank per-slot logit correction (v4.1), "dfly.attention.*" = the five MLA
// draft layers (shared MLA contract geometry, strix/hy4/presets.hpp dsa), "dfly.mlp.*" = dense SwiGLU,
// "dfly.confidence" = per-row confidence head, "dfly.norm" = norms.
#include <cstdint>
#include <string>
#include <vector>

#include "strix/weight/admission.hpp"
#include "strix/weight/tensor_map.hpp"

namespace strix::weight::tensor_map {

enum class Hy4DflyVersion : std::uint8_t { v4_0, v4_1 };

struct Hy4DflyInspection {
    Hy4DflyVersion version = Hy4DflyVersion::v4_0;
    bool fuse012 = false;                // mtp_fusion.{gate,gate1,gate2}
    bool has_hidden_correction = false;  // hidden_correction.*
    bool has_logit_correction = false;   // logit_correction.*
    bool has_confidence_head = false;    // confidence_head.proj.{weight,bias}
    bool confidence_with_lc = false;     // confidence_head.proj.weight width == hidden + lc_rank
    bool attn_post_proj_norm = false;    // self_attn.post_proj_norm.weight present
    std::uint32_t layers = 0;
    std::uint32_t hidden = 0;
    std::uint32_t ff = 0;
    std::uint32_t vocab = 0;
    std::uint32_t lc_ff = 0;
    std::uint32_t lc_rank = 0;
    std::uint32_t lc_slots = 0;
    std::uint32_t confidence_in = 0;
    std::uint32_t block_size = 6;
};

[[nodiscard]] std::span<const Entry> hy4_dfly2_table();
// Hy4.1-flash DFly2 v4.1 naming map (model-00132-of-00132.safetensors: 91 BF16 tensors, fuse012 + logit_correction +
// LC-augmented confidence head, without hidden_correction).
[[nodiscard]] std::span<const Entry> hy4_dfly2_v41_table();
// Hy4.1-flash DFly2 v4.1 naming map with optional hidden_correction.* tensors also present (96 BF16 tensors).
[[nodiscard]] std::span<const Entry> hy4_dfly2_v41_with_hc_table();
// Geometry of the official Hy4-flash v4.0 drafter (config.json text_config + dfly_num_hidden_layers 5, intermediate 9216).
[[nodiscard]] Model hy4_dfly2_model();
// Geometry of the official Hy4.1-flash v4.1 drafter (vocab 120832, lc_ff 3072, lc_rank 128, lc_slots 7, confidence_in 3200).
[[nodiscard]] Model hy4_dfly2_v41_model();
// Header-only inspection of a DFly2 safetensors TensorIndex: detects v4.0 vs v4.1 and extracts geometry & feature flags.
[[nodiscard]] bool inspect_hy4_dfly2(const TensorIndex& index, Hy4DflyInspection& out, std::string& error);
// Select the matching tensor_map table for an inspected DFly2 shard (v4.0, v4.1, or v4.1 + optional hidden_correction).
[[nodiscard]] std::span<const Entry> hy4_dfly2_table_for(const Hy4DflyInspection& info);
// Any safetensors index in the checker's form: extents reversed to GGUF order (contiguous axis first), dtype mapped to the
// GGML id (F32 0, F16 1, BF16 30). False + error for another dtype or an opaque (rank > 4) tensor.
[[nodiscard]] bool safetensors_infos(const TensorIndex& index, std::vector<gguf::TensorInfo>& out, std::string& error);

}  // namespace strix::weight::tensor_map
