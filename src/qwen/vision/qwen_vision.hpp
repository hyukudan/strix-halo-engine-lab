#pragma once
// Qwen image tower on the shared vision stack (Qwen4 35B-A3B; the same file format serves every Qwen MoE checkpoint of
// this tower class, the projection width selects the language model). The tower ships as a separate GGUF projector
// file (`general.architecture = clip`, `clip.projector_type = qwen3vl_merger`): a pre-norm ViT with LayerNorm (bias),
// fused qkv with bias, a GELU (tanh) MLP with bias, 2D rotary positions plus a learned position table resampled
// bilinearly (align corners) to the patch grid, two patch kernels over the two frames of an image, then a merger
// (per-patch LayerNorm, 2x2 merge in slot-major order, linear, GELU, linear) into the language width.
//
// This file declares only what is specific to the family: the file contract, the tensor names, the processor rule
// (smart resize), the span and the identity that keys caches. The tower runs in the shared encoder
// (strix/vision/encoder.hpp: ReferenceEncoder, HIP Encoder, CudaEncoder; head dimension 72), the projector in the
// shared MergeProjector (packed cells), the language-model positions in the shared M-RoPE rule
// (strix/vision/mrope.hpp).
//
// Provenance: the geometry is the checkpoint's config.json `vision_config` (models/qwen4-35b-a3b.toml [vision]); the
// processor and merger rules are those of the model definition in the transformers package (Apache-2.0). No source is
// copied.
#include "strix/gguf_reader.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "strix/vision/mrope.hpp"
#include "strix/vision/preprocess.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace strix::qwen_vision {

// Everything read from the projector file (metadata and tensor shapes).
struct VisionConfig {
    std::uint32_t layers = 0, width = 0, heads = 0, mlp_width = 0;
    std::uint32_t patch = 0, merge = 0;
    std::uint32_t pos_grid = 0;     // learned table is pos_grid x pos_grid rows
    std::uint32_t projection = 0;   // language width
    float eps = 0.0F;               // tower and merger LayerNorm
    std::array<float, 3> mean{}, stddev{};

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return heads ? width / heads : 0U; }
    [[nodiscard]] std::uint32_t cell() const noexcept { return patch * merge; }
    [[nodiscard]] std::uint32_t merged_width() const noexcept { return width * merge * merge; }
};

[[nodiscard]] gguf::Limits vision_gguf_limits();
// Strict: architecture and projector type, metadata keys with their types, value ranges, no DeepStack layer, and the
// exact tensor inventory (names, shapes, FP32 / FP16 / BF16 storage). Throws std::invalid_argument.
[[nodiscard]] VisionConfig validate_vision(const gguf::FileInfo& info);

// The language model this tower feeds. Qwen4 35B-A3B values: models/qwen4-35b-a3b.toml [vision] and [rope].
struct LanguageBinding {
    std::uint32_t hidden = 0, vocab = 0;
    std::uint32_t image_token = 0, vision_start = 0, vision_end = 0;
    vision::MropeSections mrope{};
};
[[nodiscard]] LanguageBinding qwen4_35b_a3b_binding();
[[nodiscard]] LanguageBinding qwen3_8_27b_binding();
[[nodiscard]] VisionConfig qwen3_8_27b_tower_config();
// Projection width equals the hidden width, token ids inside the vocabulary, tower geometry inside the binding's
// [vision] spec when given. Throws std::invalid_argument.
void require_vision_matches_language(const VisionConfig& vision, const LanguageBinding& lm);
// The tower geometry the Qwen4 35B-A3B checkpoint states (config.json vision_config): a projector file of another
// tower is refused before any weight is read.
void require_qwen4_35b_a3b_tower(const VisionConfig& vision);
// The tower geometry the Qwen3.8-27B checkpoint states (config.json vision_config): same ViT as Qwen4 with
// out_hidden_size = 5120.
void require_qwen3_8_27b_tower(const VisionConfig& vision);

// Loads a single BF16 `model.visual.*` safetensors file (e.g. qwen38-27b-visual-bf16.safetensors) through the shared
// weight::TensorLookup loader into the exact clip/qwen3vl_merger GgufWeights representation validated by
// validate_vision(). Splits `model.visual.patch_embed.proj.weight` [W, 3, 2, P, P] along its temporal axis into
// `v.patch_embd.weight` and `v.patch_embd.weight.1` so VisionAdapter::bind reuses the exact same path as GGUF.
[[nodiscard]] vision::GgufWeights load_qwen_vision_safetensors(const std::filesystem::path& path,
                                                               const VisionConfig& expected);
[[nodiscard]] vision::GgufWeights load_qwen_vision_safetensors(std::shared_ptr<const weight::Source> source,
                                                               const VisionConfig& expected);

// What the file does not state (the processor's rules). Each field is part of the adapter identity.
struct VisionRecipe {
    vision::Resampler resampler{vision::Filter::bicubic, true};
    double min_pixels = 65536.0, max_pixels = 16777216.0;  // smart-resize bounds of the processor
    std::uint32_t max_tokens = 16384;                       // image rows per image (also bounded by the context)
    float rope_theta = 10000.0F;
    float max_aspect = 200.0F;                              // the processor refuses a larger side ratio
    [[nodiscard]] std::string id() const;
};

class VisionAdapter final : public vision::VisionAdapter {
public:
    VisionAdapter(VisionConfig config, std::string weights_sha256_hex, LanguageBinding lm, VisionRecipe recipe = {});

    vision::EncoderConfig config() const override;
    std::string identity() const override;
    vision::ResizeRule resize() const override;
    vision::PatchGrid patches(const vision::Image& image) const override;
    std::uint64_t rows_for_size(int width, int height) const override;
    void bind(vision::WeightSource& source, vision::EncoderWeights& weights) override;
    // Learned addend: the table resampled at linspace(0, G - 1, n) per axis (FP32, as the framework's linspace forms
    // it), floor / ceil neighbours, weights (1 - d) and d, the four terms summed in corner order. Rotary angles:
    // FP32 position x FP32 inverse frequency 1 / theta^(2 i / (D / 2)), row angles then column angles.
    vision::PositionInputs positions(const vision::EncoderConfig& c, const vision::EncoderWeights& w,
                                     const vision::PatchGrid& g) const override;
    void project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                 vision::ProjectedRows& out) override;
    // The rows project() stores, before their BF16 rounding: [image rows][projection] FP32 (gates).
    [[nodiscard]] std::vector<float> project_f32(const vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                                                 vision::DenseOps& dense) const;
    // Image rows only (the start and end markers are vocabulary tokens of the prompt); lm_pos = (0, row, column) of
    // the merged grid, the M-RoPE coordinates of the span.
    vision::SpanLayout layout(const vision::PatchGrid& grid) const override;
    std::vector<std::pair<vision::Tensor, vision::Tensor>> projector_linears() const override;
    unsigned max_encoder_rows() const override;
    // project() reads the hidden rows only through DenseOps::merge_project (packed cells): they stay on the device
    // when the runner's packed-cell device projector is on (vision::EncoderForms::packed_project, default off).
    bool device_resident_hidden() const override;

    // Canvas of a width x height image (the whole image is resampled to it, no padding). Throws std::invalid_argument.
    [[nodiscard]] vision::Size target(int width, int height) const;
    [[nodiscard]] const VisionConfig& model() const noexcept { return config_; }
    [[nodiscard]] const LanguageBinding& language() const noexcept { return lm_; }
    [[nodiscard]] const VisionRecipe& recipe() const noexcept { return recipe_; }

private:
    [[nodiscard]] vision::MergedGrid checked_grid(const vision::PatchGrid& grid) const;
    VisionConfig config_;
    std::string sha_;
    LanguageBinding lm_;
    VisionRecipe recipe_;
    vision::Tensor fc1_w_, fc1_b_, fc2_w_, fc2_b_;
};

// Prompt token ids with each image expanded: every `image_token` id of `ids` (one placeholder per image, between the
// vision start and end markers of the chat template) becomes rows[n] copies of it for the n-th image. Returns the
// expanded ids and the index of each span's first row. Throws std::invalid_argument when the counts differ.
struct ExpandedPrompt {
    std::vector<std::uint32_t> ids;
    std::vector<std::size_t> span_first;
};
[[nodiscard]] ExpandedPrompt expand_image_placeholders(const std::vector<std::uint32_t>& ids, std::uint32_t image_token,
                                                       const std::vector<unsigned>& rows);

}  // namespace strix::qwen_vision
