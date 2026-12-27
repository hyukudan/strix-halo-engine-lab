#pragma once
// NemoChonk-Flash-422B Pixtral-style 30-layer vision tower adapter on the shared vision core.
//
// Everything model-specific lives here: params.json vision_encoder parsing and validation, the exact
// safetensors tensor inventory (dense-00001-of-00001.safetensors via consolidated.safetensors.index.json),
// Pixtral preprocessing (longest-edge aspect-preserving resize rounded to patch * spatial_merge_size,
// CLIP mean/std, raster patches), the projector graph (pre_mm_projector_norm -> 2x2 spatial patch merger ->
// vision_language_adapter w_in -> GELU(tanh) -> w_out), and the token framing helpers (10 / 12 / 13).
//
// Shared runtime:
//   - strix::vision::EncoderConfig / ReferenceEncoder / DenseOps (strix/vision/encoder.hpp)
//   - strix::vision::LookupWeights (strix/vision/lookup_weights.hpp)
//   - strix::vision::resize / normalize_div255 / patchify (strix/vision/preprocess.hpp)
//   - strix::vision::norm_rows (strix/vision/host_math.hpp)
#include "strix/gguf_reader.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/preprocess.hpp"
#include "strix/weight/tensor_access.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::nemochonk {

// Prefixes inside consolidated.safetensors.index.json belonging to the vision tower and projector.
inline constexpr std::array<std::string_view, 4> kVisionTensorPrefixes = {
    "vision_encoder.",
    "pre_mm_projector_norm.",
    "patch_merger.",
    "vision_language_adapter.",
};

// Validated vision_encoder configuration from params.json (+ text dim for vision_language_adapter).
struct VisionConfig {
    std::uint32_t image_token_id = 10;
    std::uint32_t image_break_token_id = 12;
    std::uint32_t image_end_token_id = 13;
    unsigned num_hidden_layers = 30;
    unsigned hidden_size = 2048;
    unsigned intermediate_size = 6144;
    unsigned num_attention_heads = 16;
    unsigned patch_size = 14;
    unsigned num_channels = 3;
    unsigned image_size = 1540;
    unsigned max_image_size = 1540;
    float rope_theta = 10000.0F;
    unsigned spatial_merge_size = 2;
    bool add_pre_mm_projector_layer_norm = true;
    bool adapter_bias = false;
    bool projector_gelu_tanh_approximate = true;
    unsigned text_hidden_size = 5632;
    float rms_norm_eps = 1e-5F;

    [[nodiscard]] unsigned head_dim() const noexcept {
        return num_attention_heads ? hidden_size / num_attention_heads : 0U;
    }
    [[nodiscard]] unsigned cell() const noexcept { return patch_size * spatial_merge_size; }
    [[nodiscard]] unsigned max_grid_tokens() const noexcept {
        const unsigned c = cell();
        if (c == 0U) return 0U;
        const unsigned side = max_image_size / c;
        return side * side;
    }
    [[nodiscard]] unsigned merge_input_size() const noexcept {
        return hidden_size * spatial_merge_size * spatial_merge_size;
    }
};

// Validates field ranges and invariants. Throws std::invalid_argument on any violation.
void validate_vision_config(const VisionConfig& cfg);

// Parses and validates vision_encoder (and top-level dim / norm_eps) from checkpoint params.json text.
[[nodiscard]] VisionConfig parse_vision_config(std::string_view params_json_text);

// GGUF reader limits for Pixtral/NemoChonk mmproj files (retains image_mean/image_std 3-element arrays).
[[nodiscard]] gguf::Limits vision_gguf_limits();

// Parses and validates a Pixtral mmproj GGUF header (e.g. NemoChonk-Nano-95B mmproj-BF16.gguf).
// When recipe_out is non-null, populates image mean/std and resampler from the GGUF metadata.
struct VisionRecipe;
[[nodiscard]] VisionConfig parse_gguf_vision_config(const gguf::FileInfo& info, VisionRecipe* recipe_out = nullptr);

// Exact safetensors inventory for the vision encoder + projector inside dense-00001-of-00001.safetensors.
// Every tensor is BF16 in the released checkpoint.
[[nodiscard]] std::vector<weight::TensorSpec> vision_tensor_specs(const VisionConfig& cfg);

// Preprocessing & graph parameters not stated explicitly inside params.json.
// Every field is serialized by exact bit pattern into identity() so cached rows can never collide.
struct VisionRecipe {
    // Standard Pixtral / CLIP RGB normalization (mean, std).
    std::array<float, 3> mean{0.48145466F, 0.4578275F, 0.40821073F};
    std::array<float, 3> stddev{0.26862954F, 0.26130258F, 0.27577711F};
    vision::Resampler resampler{vision::Filter::bicubic, true};
    bool swiglu_gate_first = true;  // w1 is SiLU gate, w3 is up projection
    vision::EncoderConfig::RopePairing rope_pairing = vision::EncoderConfig::RopePairing::adjacent;
    bool merge_row_major = true;  // slot = dy * merge + dx inside each merge x merge cell
    bool pixels_bf16 = false;     // keep FP32 normalized pixels entering patch_conv
    [[nodiscard]] std::string id() const;
};

class VisionAdapter final : public vision::VisionAdapter {
public:
    // weights_sha256_hex: 64 lower-case hex characters identifying the vision weights.
    VisionAdapter(VisionConfig config, std::string weights_sha256_hex, VisionRecipe recipe = {});

    vision::EncoderConfig config() const override;
    std::string identity() const override;
    vision::ResizeRule resize() const override;
    vision::PatchGrid patches(const vision::Image& image) const override;
    std::uint64_t rows_for_size(int width, int height) const override;
    void bind(vision::WeightSource& source, vision::EncoderWeights& weights) override;
    // Binds a Pixtral mmproj GGUF (v.*, mm.*) onto the same EncoderWeights / projector tensors.
    void bind_gguf(vision::WeightSource& source, vision::EncoderWeights& weights);
    void project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                 vision::ProjectedRows& out) override;
    vision::SpanLayout layout(const vision::PatchGrid& grid) const override;
    std::vector<std::pair<vision::Tensor, vision::Tensor>> projector_linears() const override;
    unsigned max_encoder_rows() const override;

    // Pixtral/Mistral target canvas: scales down only if either side exceeds max_image_size (aspect preserved),
    // then rounds each side up to a multiple of patch_size * spatial_merge_size (minimum one cell).
    [[nodiscard]] vision::Size target(int width, int height) const;
    [[nodiscard]] const VisionConfig& model() const noexcept { return config_; }
    [[nodiscard]] const VisionRecipe& recipe() const noexcept { return recipe_; }

private:
    [[nodiscard]] vision::MergedGrid checked_grid(const vision::PatchGrid& grid) const;

    VisionConfig config_;
    std::string sha_;
    VisionRecipe recipe_;
    vision::Tensor pre_norm_w_;
    vision::Tensor merge_w_;
    vision::Tensor adapter_w_in_, adapter_b_in_;
    vision::Tensor adapter_w_out_, adapter_b_out_;
};

// Builds Mistral/Pixtral image prompt framing tokens for a merged grid of (grid_h, grid_w):
//   [image_token_id x grid_w, image_break_token_id, ..., image_token_id x grid_w, image_end_token_id]
// Contains exactly grid_h * grid_w image_token_id entries (matching ProjectedRows::rows).
[[nodiscard]] std::vector<std::uint32_t> build_image_prompt_tokens(unsigned grid_h, unsigned grid_w,
                                                                   const VisionConfig& cfg);

// Opens and validates the vision subset of a NemoChonk-Flash-422B checkpoint directory using
// consolidated.safetensors.index.json (header-only admission; only the vision tensors are indexed).
[[nodiscard]] weight::Status open_vision_lookup(const std::string& checkpoint_dir, const VisionConfig& cfg,
                                                weight::TensorLookup& out);

}  // namespace strix::nemochonk
