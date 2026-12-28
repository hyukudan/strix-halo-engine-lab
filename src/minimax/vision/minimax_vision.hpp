#pragma once
// MiniMax-M3.1-Flash image tower adapter on the shared vision stack (strix::vision).
//
// Checkpoint contract (from D:\models\minimax-m3.1-flash-exl3-3.06bpw-L0-33):
//   - config.json: model_type="minimax_m3_vl", architectures=["MiniMaxM3SparseForConditionalGeneration"]
//   - vision_config: 32 layers, width 1280, 16 heads (head_dim 80), mlp_width 5120, LayerNorm (eps 1e-5),
//     exact GELU, patch_size 14, temporal_patch_size 2, spatial_merge_size 2, image_size 672,
//     projection_dim 6144, rope_theta 10000.0, rope_mode "3d", position_embedding_type "rope".
//   - preprocessor_config.json / image_processor.py: CLIP mean/std, bicubic resize, smart_resize with
//     factor = patch * merge = 28, min_pixels = 4 * 28 * 28 = 3136, max_pixels = 451584 (672 * 672),
//     max aspect ratio = 200, (channel, temporal, py, px) feature order, 2x2 merge block row order.
//   - added_tokens.json: image=200025 ("]<]image[>["), video=200026 ("]<]video[>["),
//     start_of_image=200029 ("]<]start of image[>["), end_of_image=200030 ("]<]end of image[>[").
//   - model.safetensors.index.json: 523 tensors in model-vision-00001-of-00001.safetensors (BF16, unquantized):
//       515 tower tensors:
//         vision_tower.vision_model.embeddings.patch_embedding.weight       (no bias)
//         vision_tower.vision_model.pre_layrnorm.{weight,bias}              (embed_norm; note HF typo)
//         vision_tower.vision_model.encoder.layers.{0..31}.*                (q/k/v/out/fc1/fc2/ln1/ln2 w+b)
//         (no post_layernorm -> final_norm = false)
//       8 projector tensors:
//         patch_merge_mlp.linear_1.{weight,bias}
//         patch_merge_mlp.linear_2.{weight,bias}
//         multi_modal_projector.linear_1.{weight,bias}
//         multi_modal_projector.linear_2.{weight,bias}
//
// Everything runs on the shared vision runtime (strix/vision/encoder.hpp, preprocess.hpp, api_media.hpp,
// embed_cache.hpp, lookup_weights.hpp). The projector's two chained 2-linear MLPs run through
// DenseOps::linear() with the shared FP64 activation formula (vision::activate), so device_options()
// sets host_projector = true and projector_linears() exposes all 4 linears for start-time panel build.
#include "strix/model/bind.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/preprocess.hpp"
#include "strix/weight/tensor_access.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::minimax {

// Confirmed token ids from config.json + added_tokens.json.
inline constexpr std::uint32_t kImageTokenId = 200025;       // "]<]image[>["
inline constexpr std::uint32_t kVideoTokenId = 200026;       // "]<]video[>["
inline constexpr std::uint32_t kImageBeginTokenId = 200029;  // "]<]start of image[>["
inline constexpr std::uint32_t kImageEndTokenId = 200030;    // "]<]end of image[>["
inline constexpr auto kLanguageHidden = static_cast<std::uint32_t>(model_data::minimax_m3_1_flash::dims::hidden);
inline constexpr auto kLanguageVocab = static_cast<std::uint32_t>(model_data::minimax_m3_1_flash::dims::vocab);
static_assert(kImageTokenId < kLanguageVocab && kVideoTokenId < kLanguageVocab &&
              kImageBeginTokenId < kLanguageVocab && kImageEndTokenId < kLanguageVocab);

inline constexpr std::array<std::string_view, 3> kVisionTensorPrefixes = {
    "vision_tower.",
    "patch_merge_mlp.",
    "multi_modal_projector.",
};

// Vision model configuration read from config.json (+ optional preprocessor_config.json).
struct VisionConfig {
    std::uint32_t layers = 32;
    std::uint32_t width = 1280;
    std::uint32_t heads = 16;
    std::uint32_t mlp_width = 5120;
    std::uint32_t patch = 14;
    std::uint32_t temporal = 2;
    std::uint32_t merge = 2;
    std::uint32_t channels = 3;
    std::uint32_t image_size = 672;
    std::uint32_t projection = kLanguageHidden;  // 6144
    std::uint32_t image_seq_length = 576;        // (672 / 28)^2
    std::uint32_t image_token_id = kImageTokenId;
    std::uint32_t video_token_id = kVideoTokenId;
    float eps = 1e-5F;
    float rope_theta = 10000.0F;
    bool embed_norm = true;       // vision_tower.vision_model.pre_layrnorm
    bool final_norm = false;      // absent in index.json
    bool patch_bias = false;      // absent in index.json
    bool qkv_bias = true;
    bool out_bias = true;
    bool mlp_bias = true;
    bool projector_bias = true;
    vision::EncoderConfig::Mlp mlp_act = vision::EncoderConfig::Mlp::gelu;
    vision::Activation projector_act = vision::Activation::gelu;
    // Discovered from projector tensor shapes in the safetensors header / bind() (not listed in config.json).
    std::uint32_t patch_merge_hidden = 0;
    std::uint32_t patch_merge_out = 0;
    std::uint32_t projector_mlp = 0;
    // Preprocessing bounds from preprocessor_config.json / image_processor.py.
    std::uint64_t min_pixels = 4ULL * 28ULL * 28ULL;  // 3136
    std::uint64_t max_pixels = 451584ULL;             // 672 * 672
    float max_aspect = 200.0F;
    std::array<float, 3> mean{0.48145466F, 0.4578275F, 0.40821073F};
    std::array<float, 3> stddev{0.26862954F, 0.26130258F, 0.27577711F};

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return heads ? width / heads : 0U; }
    [[nodiscard]] std::uint32_t cell() const noexcept { return patch * merge; }
    [[nodiscard]] std::uint64_t cell_pixels() const noexcept { return std::uint64_t{cell()} * cell(); }
    [[nodiscard]] std::uint32_t patch_dim() const noexcept { return channels * temporal * patch * patch; }
    [[nodiscard]] std::uint32_t max_image_tokens() const noexcept {
        return cell() ? static_cast<std::uint32_t>(max_pixels / cell_pixels()) : 0U;
    }
};

// Parse and validate config.json (and optionally merge preprocessor_config.json mean/std/size).
// Throws std::invalid_argument on any missing or unsupported field.
[[nodiscard]] VisionConfig parse_vision_spec(std::string_view config_json_text,
                                             std::string_view preprocessor_json_text = {});

// Validate that the vision config matches the MiniMax-M3.1-Flash language model.
void require_vision_matches_language(const VisionConfig& vision, std::uint32_t hidden = kLanguageHidden,
                                     std::uint32_t vocab = kLanguageVocab,
                                     std::uint32_t image_token_id = kImageTokenId);

// Exact tensor schema for the 515 tower tensors (shapes known from config.json alone).
// When patch_embedding_2d is false, uses the 5D Conv3d layout {W, C, T, P, P}; otherwise {W, C*T*P*P}.
[[nodiscard]] std::vector<weight::TensorSpec> vision_tower_tensor_specs(const VisionConfig& cfg,
                                                                        std::string_view wire_dtype = "BF16",
                                                                        bool patch_embedding_2d = false);

// Exact tensor schema for all 523 vision tensors (515 tower + 4 patch_merge_mlp + 4 multi_modal_projector).
// Requires cfg.patch_merge_hidden, cfg.patch_merge_out and cfg.projector_mlp to be non-zero.
[[nodiscard]] std::vector<weight::TensorSpec> vision_tensor_specs(const VisionConfig& cfg,
                                                                  std::string_view wire_dtype = "BF16",
                                                                  bool patch_embedding_2d = false);

// Open and strictly validate a standalone vision safetensors shard (e.g. model-vision-00001-of-00001.safetensors).
// Reads the header only, populates projector widths (patch_merge_hidden, patch_merge_out, projector_mlp) if zero,
// validates all 523 tensors via weight::validate_tensor_schema, and binds lookup without reading payloads.
[[nodiscard]] VisionConfig open_vision_shard(const std::filesystem::path& shard_path, VisionConfig cfg,
                                             weight::TensorLookup& lookup, std::string_view wire_dtype = "BF16");

// Processing policy not stated in config.json. Every field is included in VisionRecipe::id() so cache keys
// invalidate automatically if any assumption is revised once model-vision-00001-of-00001.safetensors is verified.
struct VisionRecipe {
    enum class RopeSplit : std::uint8_t {
        half_2d,  // UNCONFIRMED: standard 2D axial half-split (head_dim/4 h, head_dim/4 w); t=0 for images
    };
    vision::Resampler resampler{vision::Filter::bicubic, true};
    RopeSplit rope_split = RopeSplit::half_2d;               // UNCONFIRMED (shard absent on disk)
    bool merge_slot_major = true;                            // UNCONFIRMED: slot * W + c (vs c * 4 + slot)
    vision::Activation patch_merge_act = vision::Activation::gelu;  // UNCONFIRMED (matches projector_hidden_act)
    bool wrap_start_end = false;  // layout() emits image tokens only; ApiMediaOptions adds start/end framing text
    [[nodiscard]] std::string id() const;
};

class VisionAdapter final : public vision::VisionAdapter {
public:
    VisionAdapter(VisionConfig config, std::string weights_digest, VisionRecipe recipe = {});

    vision::EncoderConfig config() const override;
    std::string identity() const override;
    vision::ResizeRule resize() const override;
    vision::PatchGrid patches(const vision::Image& image) const override;
    std::uint64_t rows_for_size(int width, int height) const override;
    void bind(vision::WeightSource& source, vision::EncoderWeights& weights) override;
    vision::PositionInputs positions(const vision::EncoderConfig& c, const vision::EncoderWeights& w,
                                     const vision::PatchGrid& g) const override;
    void project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                 vision::ProjectedRows& out) override;
    [[nodiscard]] std::vector<float> project_f32(const vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                                                 vision::DenseOps& dense) const;
    vision::SpanLayout layout(const vision::PatchGrid& grid) const override;
    // All four projector linears after bind(): patch_merge_mlp.{1,2}, multi_modal_projector.{1,2}.
    std::vector<std::pair<vision::Tensor, vision::Tensor>> projector_linears() const override;
    // Projector chains two 2-linear MLPs on host via DenseOps::linear(), so mark host_projector = true.
    vision::EncoderOptions device_options() const override;
    unsigned max_encoder_rows() const override;

    // Smart-resize target (matches image_processor.py smart_resize with factor = patch * merge = 28).
    [[nodiscard]] vision::Size target(int width, int height) const;
    [[nodiscard]] const VisionConfig& model() const noexcept { return config_; }
    [[nodiscard]] const VisionRecipe& recipe() const noexcept { return recipe_; }

private:
    [[nodiscard]] vision::MergedGrid checked_grid(const vision::PatchGrid& grid) const;
    VisionConfig config_;
    std::string digest_;
    VisionRecipe recipe_;
    vision::Tensor merge_w1_, merge_b1_, merge_w2_, merge_b2_;
    vision::Tensor proj_w1_, proj_b1_, proj_w2_, proj_b2_;
};

}  // namespace strix::minimax
