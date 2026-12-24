#pragma once
// Host-only serving integration for Hy4-flash / Hy4.1-flash image input (mirrors src/glm/serve/glm_serve_vision.hpp):
//   VisionStack   rank 0: VisionConfig + VisionAdapter + shared EncoderWeights + TowerChoice + EncoderBackend
//                 (FP32 ReferenceEncoder or linked device tower via vision::make_tower_backend) + EmbedCache +
//                 EmbedInterner + shared vision::ApiMediaBridge (axes = 3 for M-RoPE [12, 10, 10]).
//   PromptEmbeds  per-prompt resolution: virtual ids -> vocabulary ids + vision::ImagePromptPlan (M-RoPE KV-aligned
//                 positions) + vision::image_cache_key. Text-only prompts never enter the embed path.
#include "hy4/vision/hy4_vision.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/vision/api_media.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/lookup_weights.hpp"
#include "strix/vision/tower_backend.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::hy4::serve {

inline constexpr const char* kImageStartText = "<｜hy_image▁start:opensource｜>";
inline constexpr const char* kImageText = "<｜hy_image▁pad:opensource｜>";
inline constexpr const char* kImageEndText = "<｜hy_image▁end:opensource｜>";
inline constexpr const char* kImageNewlineText = "<｜hy_image▁newline:opensource｜>";

// Members are ordered by destruction dependency: bridge before encoder before weights before source.
struct VisionStack {
    std::unique_ptr<vision::WeightSource> source;
    VisionConfig model;
    std::unique_ptr<VisionAdapter> adapter;
    vision::EncoderWeights weights;
    vision::TowerChoice tower;
    std::unique_ptr<vision::EncoderBackend> encoder;
    std::unique_ptr<vision::EmbedCache> cache;
    session::EmbedInterner interner;
    std::shared_ptr<vision::ApiMediaBridge> bridge;
};

struct VisionTowerPlan {
    vision::TowerChoice choice;
    std::string arithmetic;
    std::uint64_t device_bytes = 0;
};

[[nodiscard]] inline VisionTowerPlan plan_vision_tower(const VisionConfig& model, const vision::TowerRequest& request,
                                                       std::uint64_t proj_hidden = 4608) {
    const VisionAdapter adapter(model, std::string(64, '0'));
    const vision::EncoderConfig cfg = adapter.config();
    VisionTowerPlan plan;
    plan.choice = vision::choose_tower(cfg, request);
    plan.arithmetic = plan.choice.device ? vision::Encoder::effective_arithmetic(adapter.device_options())
                                         : vision::ReferenceEncoder::kArithmetic;
    if (!plan.choice.device) return plan;
    const unsigned largest = adapter.max_encoder_rows();
    const vision::EncoderPlan tower = vision::plan(cfg, largest ? largest : 1024U, 1U, adapter.device_options());
    const std::uint64_t projector =
        proj_hidden * std::uint64_t{model.merged_width()} + std::uint64_t{model.out_hidden} * proj_hidden;
    plan.device_bytes = std::uint64_t{tower.weight_bytes} + tower.workspace_bytes() + projector * 2U;
    return plan;
}

[[nodiscard]] inline std::unique_ptr<VisionStack> make_vision_stack(
    const VisionConfig& model, std::unique_ptr<vision::WeightSource> source, std::string weights_digest,
    const std::function<std::vector<std::uint32_t>(const std::string&)>& encode,
    const vision::DecodeLimits& limits, vision::TowerRequest tower = {},
    const vision::DeviceTowerFactory& device = {}, VisionRecipe recipe = {}) {
    if (!source) throw std::invalid_argument("hy4 vision: weight source is required");
    if (encode(kImageText) != std::vector<std::uint32_t>{model.image_token_id} ||
        encode(kImageStartText) != std::vector<std::uint32_t>{model.image_start_token_id} ||
        encode(kImageEndText) != std::vector<std::uint32_t>{model.image_end_token_id}) {
        throw std::runtime_error("hy4 vision: tokenizer does not map the image tokens to the config.json ids");
    }
    auto st = std::make_unique<VisionStack>();
    st->source = std::move(source);
    st->model = model;
    st->adapter = std::make_unique<VisionAdapter>(model, std::move(weights_digest), std::move(recipe));
    st->adapter->bind(*st->source, st->weights);
    tower.device_linked = tower.device_linked && static_cast<bool>(device);
    st->tower = vision::choose_tower(st->adapter->config(), tower);
    st->cache = std::make_unique<vision::EmbedCache>(vision::EmbedCache::budget_from_env());

    vision::ApiMediaOptions o;
    o.placeholder = kImageText;
    o.part_prefix = kImageStartText;
    o.part_suffix = kImageEndText;
    o.max_rows = st->adapter->resize().max_rows;
    o.lm_width = model.out_hidden;
    o.axes = 3U;  // M-RoPE [12, 10, 10]
    o.limits = limits;

    vision::TowerLazyLoad lazy;
    st->encoder = vision::make_tower_backend(*st->adapter, st->weights, st->tower, device, lazy);
    o.on_first_encode = std::move(lazy.load);
    o.on_first_encode_failure = std::move(lazy.rollback);
    st->bridge = std::make_shared<vision::ApiMediaBridge>(*st->adapter, *st->encoder, st->weights, st->cache.get(),
                                                          st->interner, std::move(o));
    return st;
}

class PromptEmbeds {
public:
    explicit PromptEmbeds(const VisionConfig& model = {}) : binding_{model.out_hidden, model.image_token_id, true} {}

    [[nodiscard]] static bool holds_virtual_ids(std::span<const std::uint32_t> tokens) noexcept {
        return session::has_embed_ids(tokens);
    }

    [[nodiscard]] const vision::ImagePromptBinding& binding() const noexcept { return binding_; }

    // Plan an image prompt (virtual ids -> vocabulary ids, BF16 rows, spans, KV-aligned M-RoPE positions).
    // Fast-path: caller checks holds_virtual_ids() first so text-only prompts never invoke this.
    [[nodiscard]] vision::ImagePromptPlan plan(std::span<const std::uint32_t> ids,
                                               const std::shared_ptr<const session::EmbedTable>& table,
                                               std::uint64_t context) const {
        return vision::plan_image_prompt(ids, table, binding_, context);
    }

    [[nodiscard]] static std::vector<std::uint32_t> cache_key(const vision::ImagePromptPlan& p) {
        return vision::image_cache_key(p);
    }

private:
    vision::ImagePromptBinding binding_;
};

}  // namespace strix::hy4::serve
