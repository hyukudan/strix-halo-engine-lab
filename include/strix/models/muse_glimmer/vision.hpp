#pragma once

#include "strix/serve/api.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/api_media.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/preprocess.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::models::muse_glimmer {

struct MuseVisionConfig {
    unsigned layers = 50;
    unsigned width = 1536;
    unsigned heads = 16;
    unsigned mlp_width = 8960;
    float eps = 1e-5F;
    unsigned patch_size = 14;
    unsigned patch_temporal = 2;
    unsigned merge_size = 2;
    unsigned pos_emb_height = 32;
    unsigned pos_emb_width = 32;
    float rope_theta = 10000.0F;
    bool use_ij_pos_encoding = true;
    std::vector<bool> full_attention_layers;

    unsigned projector_hidden_size = 4096;
    vision::Activation projector_act = vision::Activation::gelu;
    unsigned text_hidden_size = 6656;
    std::uint32_t image_token_id = 200092;

    std::array<float, 3> image_mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> image_std{0.5F, 0.5F, 0.5F};
    unsigned max_image_tokens = 4096;
    vision::Filter resample = vision::Filter::lanczos;

    unsigned window_patches() const noexcept { return pos_emb_height; }
    unsigned factor() const noexcept { return patch_size * merge_size; }
    bool has_window_layers() const noexcept {
        for (bool f : full_attention_layers)
            if (!f) return true;
        return false;
    }
};

// Parse vision_config + processor_config.json from a Muse-Glimmer-1.5 checkpoint directory.
// Returns std::nullopt when the checkpoint has no vision_config.
std::optional<MuseVisionConfig> load_vision_config(const std::filesystem::path& directory);

// Returns true when the checkpoint index contains the vision tower, adapter, and projection weights.
bool has_vision_weights(const std::filesystem::path& directory);

// Dequantization helpers exposed for unit testing (matching packed_quant_config.json bit-for-bit).
void dequant_int4_affine_bf16(const std::uint8_t* packed, const std::uint16_t* scale_f16,
                              const std::uint16_t* min_f16, std::size_t rows, std::size_t cols,
                              std::size_t group_size, std::uint16_t* out_bf16);
void dequant_int8_sym_bf16(const std::int8_t* weights, const std::uint16_t* scale_f16,
                           std::size_t rows, std::size_t cols, std::size_t group_size,
                           std::uint16_t* out_bf16);
void dequant_fp8_e4m3_ue8m0_bf16(const std::uint8_t* weights_f8, const std::uint8_t* scale_inv_u8,
                                 std::size_t rows, std::size_t cols, std::size_t group_size,
                                 std::uint16_t* out_bf16);
void dequant_nvfp4_bf16(const std::uint8_t* packed, const std::uint8_t* scale_f8, float scale_2,
                        std::size_t rows, std::size_t cols, std::size_t group_size,
                        std::uint16_t* out_bf16);

// Unshuffle [grid_h][grid_w][width] patches into [mh * mw][width * merge * merge] in
// channel-first row-major cell order (feature c * merge^2 + dy * merge + dx).
void muse_unshuffle_cells(const float* raster_hidden, unsigned grid_h, unsigned grid_w,
                          unsigned width, unsigned merge, float* out_merged);

// Scatter window-ordered rows back into raster [grid_h][grid_w][width] order using (y, x).
void muse_window_to_raster(const float* src, unsigned rows, unsigned width,
                           std::span<const std::uint16_t> y, std::span<const std::uint16_t> x,
                           unsigned grid_h, unsigned grid_w, float* dst);

class MuseVisionAdapter final : public vision::VisionAdapter {
public:
    MuseVisionAdapter(MuseVisionConfig cfg, std::string identity);

    const MuseVisionConfig& muse_config() const noexcept { return cfg_; }
    vision::EncoderConfig config() const override;
    std::string identity() const override { return identity_; }
    vision::ResizeRule resize() const override;
    vision::PatchGrid patches(const vision::Image& image) const override;
    std::uint64_t rows_for_size(int width, int height) const override;
    void bind(vision::WeightSource& source, vision::EncoderWeights& weights) override;
    vision::PositionInputs positions(const vision::EncoderConfig& c, const vision::EncoderWeights& w,
                                     const vision::PatchGrid& g) const override;
    void project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                 vision::DenseOps& dense, vision::ProjectedRows& out) override;
    vision::SpanLayout layout(const vision::PatchGrid& grid) const override;
    std::vector<std::pair<vision::Tensor, vision::Tensor>> projector_linears() const override;
    unsigned max_encoder_rows() const override;
    bool device_resident_hidden() const override { return false; }

    // Bound after bind(): adapter.fc1, adapter.fc2, vision_projection
    vision::Tensor fc1_w_, fc2_w_, proj_w_;

private:
    MuseVisionConfig cfg_;
    std::string identity_;
};

// Owns all loaded BF16 vision tensors (allocated lazily on first image request).
class MuseVisionWeights final : public vision::WeightSource {
public:
    void load_from_checkpoint(const std::filesystem::path& directory, const MuseVisionConfig& cfg);
    void clear();
    void clear_bulk_keep_pos_embed();
    bool loaded() const noexcept { return loaded_; }
    std::string digest() const { return digest_; }

    bool has(std::string_view name) const override;
    vision::Tensor tensor(std::string_view name) override;

private:
    struct Entry {
        std::vector<std::uint16_t> bf16;
        std::size_t rows = 0, cols = 0;
    };
    std::map<std::string, Entry, std::less<>> tensors_;
    std::string digest_;
    bool loaded_ = false;
};

// Serving stack wired into strix::serve::ApiConfig::vision.
// Construction is lightweight (reads only config.json/processor_config.json); weights and the
// CUDA vision encoder are loaded lazily on the first image request.
struct MuseVisionStack {
    MuseVisionConfig cfg;
    std::filesystem::path directory;
    MuseVisionWeights source;
    std::unique_ptr<MuseVisionAdapter> adapter;
    vision::EncoderWeights weights;
    std::unique_ptr<vision::EncoderBackend> encoder;
    std::unique_ptr<vision::EmbedCache> cache;
    session::EmbedInterner interner;
    std::shared_ptr<vision::ApiMediaBridge> bridge;
};

// Returns nullptr when the checkpoint has no vision weights.
// When `use_cuda` is true and built with CUDA, runs CudaEncoder (with tensor_cores=true).
std::unique_ptr<MuseVisionStack> make_muse_vision_stack(
    const std::filesystem::path& directory,
    bool use_cuda,
    const serve::media::Limits& limits = {});

}  // namespace strix::models::muse_glimmer
