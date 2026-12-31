#pragma once
// Image VAE: shared scalar-policy CNN/ViT operators with image geometry and posterior policy.
#include <functional>
#include <memory>
#include "h3/block/safetensors.hpp"
#include "h3/vae/precision.hpp"
#include "h3/vae/image_pipeline.hpp"
#include "h3/vae/vae_plan.hpp"

namespace strix::h3::vae {
// Canonical raw RGB tile assembly (same halo/blend/crop policy as ImageVae).
// The callback receives the y-major tile index and pixel H,W.
std::vector<float> assemble_image_tiles(int height, int width,
    const std::function<std::vector<float>(std::size_t,int,int)>& tile);
// Keep the pair agreement words for both existing paths.
enum class ImageDecoder : unsigned { fp32_host = 0, fp16 = 1, fp32_gpu = 2 };
struct ImageDecoderPlan {
    std::uint64_t width;
    static constexpr unsigned side = DecodePlan::tile_size / DecodePlan::ratio;
    static constexpr unsigned rows = side * side + kSuffix;
    std::uint64_t matrix_elements() const { return (24 * 16 * width + 24 + 768) * width; }
    std::uint64_t input_elements() const { return rows * 4 * width; }
    std::uint64_t output_elements() const { return rows * 8 * width; }

    // UMA peak during preparation. Count resident matrices once, all vector
    // operands, temporary checkpoint conversion and the live device arena.
    std::uint64_t load_bytes(ImageDecoder path) const {
        const auto vectors = (24 * 17 + 7) * width + 768 + 24 * 25 + 48;
        const auto weights = matrix_elements() + vectors;
        const auto largest = 8 * width * width;
        if (path == ImageDecoder::fp16) {
            // One converted layer plus FP32 input, retained half head and
            // the decoder's video-capable scratch (including padded Q/K/V).
            constexpr std::uint64_t patches = 7 * side * side, tokens = patches + kSuffix;
            constexpr auto padded = (tokens + 63) / 64 * 64;
            const auto arena = (10 * tokens + 3 * padded) * width +
                               patches * (kProj + kLatentC) + 2 * tokens * kRotPairs;
            const auto layer = (16 * width + 17) * width;
            const auto head = weights - 24 * layer;
            return 2 * (weights + arena + layer + head) + 4 * largest;
        }
        // The FP32 product route drops each matrix as its upload completes.
        // Include one largest FP32 source plus half input, and both copies of
        // the transactionally bound head. Host only needs the half input.
        const auto extra = path == ImageDecoder::fp32_gpu
            ? largest + input_elements() + output_elements() + (24 + 768) * width + width + 768
            : 0;
        return 4 * (weights + extra) + 2 * largest;
    }
};

class ImageVae {
public:
    using TileFn = std::function<std::vector<float>(const std::vector<float>&, int, int)>;
    struct TileEval {
        std::function<std::vector<float>(std::size_t, std::size_t)> pull;
        std::vector<float> operator()(std::size_t i) const { return pull(i, i + 1); }
    };
    // Optional ownership/gather policy. Sizes are raw FP32 RGB element counts.
    // Evaluate only owned indices, then return every tile in canonical order.
    using TileDispatch = std::function<std::vector<std::vector<float>>(const std::vector<std::size_t>&, const TileEval&)>;
    // Validate the entire decoder inventory without reading its matrices.
    // Reference encoding and external tile decoders only need statistics and post_quant.
    explicit ImageVae(const std::string& weights);
    using BindProduct = std::function<void(LinearT<float>&)>;
    void prepare_decoder(const BindProduct& bind = {});
    int decoder_width() const { return head_.x_embed.out; }
    ImageDecoderPlan plan() const { return {static_cast<unsigned>(decoder_width())}; }
    bool decoder_ready() const { return !layers_.empty(); }
    void release_encoder() { encoder_.reset(); }
    // Normalized latent [24][H/16][W/16] and RGB planar pixels [3][H][W] in [0,1].
    std::vector<float> encode(const std::vector<float>& pixels, int height, int width, const TileFn& moments = {});
    std::vector<float> decode(const std::vector<float>& latent, int height, int width, const TileFn& decoder = {},
                              const TileDispatch& dispatch = {}, ImageTilePipeline* pipeline = nullptr);
    // Materialize the head alone for callers inspecting its operands.
    const HeadT<float>& head() const;
    static std::vector<float> posterior(const std::vector<float>& moments, const std::vector<float>& noise,
                                       const std::vector<float>& mean, const std::vector<float>& sd);
private:
    block::SafeTensors st_;
    mutable HeadT<float> head_;
    std::vector<LayerT<float>> layers_;
    int rope_axes_=3;
    std::unique_ptr<enc::WeightsT<float>> encoder_;
    void load_encoder();
};
}
