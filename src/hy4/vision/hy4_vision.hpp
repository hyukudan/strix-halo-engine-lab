#pragma once
// Hy4-flash / Hy4.1-flash image tower adapter (strix::vision::VisionAdapter) on the shared vision stack.
// (Both releases share the exact same HYV4FlashForConditionalGeneration vision_config and 441 vit.* tensors.)
//
// Reads the checkpoint's config.json (HYV4FlashForConditionalGeneration, model_type = "hy_v4_flash"):
//   - 27 pre-LayerNorm ViT blocks: width 1152, 16 heads (head_dim 72), GELU MLP 4304, fused from separate
//     self_attn.{q,k,v}_proj.{weight,bias}, o_proj.{weight,bias}, mlp.{dense_h_to_4h,dense_4h_to_h}.{weight,bias},
//     patch_size 16 (temporal 1, 3 channels, with bias), learned position_embedding + 2D RoPE (theta 10000),
//     no embed_norm (remove_prenorm = true).
//   - rmsnorm_mlp_adapter projector (vit.perceive.*):
//       norm.weight (RMSNorm, rms_norm_eps = 1e-5; shape [merge^2 * width] post-merge or [width] pre-merge)
//       proj.0.{weight,bias} -> activation (GELU) -> proj.2.{weight,bias} -> out_hidden_size (3072)
//       image_newline [3072] appended at the end of each merged row when VisionRecipe::row_newlines is true.
//
// Every tower step runs in the shared encoder (strix/vision/encoder.hpp: ReferenceEncoder on CPU, Encoder on HIP,
// CudaEncoder on CUDA — head_dim 72 is supported by all three). Preprocessing uses strix/vision/preprocess.hpp.
// The projector's merge, RMSNorm, and activation run on the host in project_f32(), while both linear projections
// go through DenseOps::linear() (so EncoderOptions::host_projector is set on the device runner).
// Zero model weight edits: safetensors are bound via vision::LookupWeights (or any vision::WeightSource).
#include "strix/session/embed_rows.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/mrope.hpp"
#include "strix/vision/preprocess.hpp"
#include "strix/weight/tensor_access.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strix::hy4 {

// Vocabulary ids from D:\models\hy4-flash-official\config.json and tokenizer_config.json.
inline constexpr std::uint32_t kImageStartToken = 120118;    // <｜hy_image▁start:opensource｜>
inline constexpr std::uint32_t kImageEndToken = 120119;      // <｜hy_image▁end:opensource｜>
inline constexpr std::uint32_t kImageToken = 120120;         // <｜hy_image▁pad:opensource｜>
inline constexpr std::uint32_t kImageNewlineToken = 120121;  // <｜hy_image▁newline:opensource｜>
inline constexpr std::uint32_t kVideoStartToken = 120122;    // <｜hy_video▁start:opensource｜>
inline constexpr std::uint32_t kVideoEndToken = 120123;      // <｜hy_video▁end:opensource｜>
inline constexpr std::uint32_t kVideoToken = 120124;         // <｜hy_video▁pad:opensource｜>
inline constexpr std::uint32_t kLanguageHidden = 3072;
inline constexpr std::uint32_t kLanguageVocab = 120832;
inline constexpr std::array<std::uint32_t, 3> kMropeSection = {12U, 10U, 10U};

// Validated geometry and policy read from config.json (HYV4FlashForConditionalGeneration).
struct VisionConfig {
    std::uint32_t layers = 27;
    std::uint32_t width = 1152;
    std::uint32_t heads = 16;
    std::uint32_t kv_heads = 16;
    std::uint32_t mlp_width = 4304;
    std::uint32_t out_hidden = kLanguageHidden;
    std::uint32_t text_hidden = kLanguageHidden;
    std::uint32_t vocab_size = kLanguageVocab;
    std::uint32_t patch = 16;
    std::uint32_t merge = 2;
    std::uint32_t temporal = 1;
    std::uint32_t channels = 3;
    std::uint32_t min_image_size = 512;
    std::uint32_t max_image_size = 2048;
    std::uint32_t max_image_tokens = 4096;
    std::uint32_t max_vit_seq_len = 16384;
    std::uint32_t image_start_token_id = kImageStartToken;
    std::uint32_t image_end_token_id = kImageEndToken;
    std::uint32_t image_token_id = kImageToken;
    std::uint32_t image_newline_token_id = kImageNewlineToken;
    std::array<std::uint32_t, 3> mrope_section = kMropeSection;
    bool mrope_interleaved = true;
    bool patch_bias = true;
    bool remove_prenorm = true;
    bool perceive_pre_norm = true;
    bool perceive_post_norm = false;
    float rms_norm_eps = 1e-5F;
    float rope_theta = 10000.0F;
    float rope_2d_percent = 1.0F;
    std::uint32_t default_pos_grid = 128;  // overwritten dynamically from pos_embed.rows at bind() time

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return heads ? width / heads : 0U; }
    [[nodiscard]] std::uint32_t cell() const noexcept { return patch * merge; }
    [[nodiscard]] std::uint64_t cell_pixels() const noexcept { return std::uint64_t{cell()} * cell(); }
    [[nodiscard]] std::uint64_t min_pixels() const noexcept {
        return std::uint64_t{min_image_size} * min_image_size;
    }
    [[nodiscard]] std::uint64_t max_pixels() const noexcept {
        const std::uint64_t by_side = std::uint64_t{max_image_size} * max_image_size;
        const std::uint64_t by_tok = std::uint64_t{max_image_tokens} * cell_pixels();
        return by_side < by_tok ? by_side : by_tok;
    }
    [[nodiscard]] std::uint32_t merged_width() const noexcept { return merge * merge * width; }
    [[nodiscard]] std::uint32_t max_span_rows() const noexcept {
        // Worst case with per-row newlines across admitted aspect ratios: at mw == 1, mh can reach
        // max_image_tokens, giving mh * mw + mh == 2 * max_image_tokens rows, clamped to kEmbedMaxRows (16,384).
        const std::uint64_t worst = std::uint64_t{max_image_tokens} * 2U;
        return static_cast<std::uint32_t>(
            worst < session::kEmbedMaxRows ? worst : std::uint64_t{session::kEmbedMaxRows});
    }
};

// Parse and strictly validate config.json (throws std::invalid_argument on mismatch).
[[nodiscard]] VisionConfig parse_vision_config(const std::string& config_json_text);

// Hy4 M-RoPE frequency sections ([12, 10, 10], interleaved) and 32-pair axis lookup table
// shared by attention RoPE (qk_rope = 64 -> 32 pairs) and indexer RoPE (index_dim = 128 -> 32 pairs).
[[nodiscard]] inline vision::MropeSections mrope_sections(const VisionConfig& config = {}) noexcept {
    return {{config.mrope_section[0], config.mrope_section[1], config.mrope_section[2]}, config.mrope_interleaved};
}
[[nodiscard]] inline std::array<std::uint8_t, 32> mrope_axis(const VisionConfig& config = {}) {
    return vision::mrope_axis_table<32>(mrope_sections(config));
}

// Expected vit.* tensor specs for the official checkpoint inventory (441 tensors for 27 layers).
// Dynamic dimensions (position_embedding rows with optional leading CLS row, proj.0 output width,
// perceive.norm width, and 2D linear vs 4D Conv2d perceive projector weights) are passed in when
// known from the safetensors header / index; defaults use the canonical Hy4-flash layout.
[[nodiscard]] std::vector<weight::TensorSpec> vision_tensor_specs(const VisionConfig& config,
                                                                  std::uint64_t pos_grid = 128,
                                                                  std::uint64_t proj_hidden = 4608,
                                                                  bool norm_pre_merge = false,
                                                                  bool pos_has_cls = false,
                                                                  bool conv_projector = false);

// Processing policy fields NOT stated in config.json (explicitly tracked in identity()).
struct VisionRecipe {
    std::array<float, 3> mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> stddev{0.5F, 0.5F, 0.5F};
    vision::Resampler resampler{vision::Filter::bilinear, true};  // config.json: interpolate_mode = "bilinear"
    float block_ln_eps = 1e-5F;
    bool merge_slot_major = true;   // input feature index = (dy * merge + dx) * width + c
    bool row_newlines = true;       // append vit.perceive.image_newline after each merged row
    vision::Activation projector_act = vision::Activation::gelu;
    [[nodiscard]] std::string id() const;
};

class VisionAdapter final : public vision::VisionAdapter {
public:
    VisionAdapter(VisionConfig config, std::string weights_digest, VisionRecipe recipe = {});

    vision::EncoderConfig config() const override;
    std::string identity() const override;
    vision::ResizeRule resize() const override;
    std::uint64_t rows_for_size(int width, int height) const override;
    vision::PatchGrid patches(const vision::Image& image) const override;
    void bind(vision::WeightSource& source, vision::EncoderWeights& weights) override;
    void project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                 vision::ProjectedRows& out) override;
    // The FP32 rows written by project(), before BF16 rounding (gates and host tests).
    [[nodiscard]] std::vector<float> project_f32(const vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                                                 vision::DenseOps& dense) const;
    vision::SpanLayout layout(const vision::PatchGrid& grid) const override;
    // Projector linears run via DenseOps::linear while merge/RMSNorm/activation run on the host.
    vision::EncoderOptions device_options() const override;
    std::vector<std::pair<vision::Tensor, vision::Tensor>> projector_linears() const override;
    unsigned max_encoder_rows() const override;

    // Resized target dimensions (multiples of patch * merge, bounded by min/max pixels and token cap).
    [[nodiscard]] vision::Size target(int width, int height) const;
    [[nodiscard]] const VisionConfig& model() const noexcept { return config_; }
    [[nodiscard]] const VisionRecipe& recipe() const noexcept { return recipe_; }
    [[nodiscard]] std::uint32_t pos_grid() const noexcept { return pos_grid_; }
    [[nodiscard]] bool pos_has_cls() const noexcept { return pos_has_cls_; }
    [[nodiscard]] std::uint32_t proj_hidden() const noexcept { return proj_hidden_; }
    [[nodiscard]] bool norm_pre_merge() const noexcept { return norm_pre_merge_; }
    [[nodiscard]] bool bound() const noexcept { return bound_; }

private:
    [[nodiscard]] vision::MergedGrid checked_grid(const vision::PatchGrid& grid) const;
    [[nodiscard]] std::size_t span_row_count(const vision::MergedGrid& mg) const noexcept;

    VisionConfig config_;
    std::string digest_;
    VisionRecipe recipe_;
    std::uint32_t pos_grid_ = 0;
    bool pos_has_cls_ = false;
    std::uint32_t proj_hidden_ = 0;
    bool norm_pre_merge_ = false;
    bool bound_ = false;
    vision::Tensor perceive_norm_w_;
    vision::Tensor proj0_w_, proj0_b_;
    vision::Tensor proj2_w_, proj2_b_;
    vision::Tensor image_newline_;
    std::vector<float> perceive_norm_f32_;  // owned FP32 copy for vision::norm_rows
    std::vector<float> image_newline_f32_;  // owned FP32 copy for fast span assembly
};

}  // namespace strix::hy4
