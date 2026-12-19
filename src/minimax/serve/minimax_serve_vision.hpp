#pragma once
// Image input of strix-minimax-serve (host half, no device code), mirroring src/glm/serve/glm_serve_vision.hpp:
//   VisionStack   rank 0: the safetensors vision shard (TensorLookup + LookupWeights), the MiniMax adapter on the
//                 tower backend chosen by strix::vision::choose_tower (device tower of the build or FP32 host
//                 reference), the shared EmbedCache and ApiMediaBridge;
//   PromptEmbeds  every rank: prompt embed table, pair embed frame encode/receive and chunk splice resolution.
#include "minimax/vision/minimax_vision.hpp"
#include "strix/pair/embed_frame.hpp"
#include "strix/serve/media.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/session/embed_splice.hpp"
#include "strix/vision/api_media.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/lookup_weights.hpp"
#include "strix/vision/tower_backend.hpp"
#include "strix/weight/tensor_access.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::minimax::serve {

inline constexpr const char* kImageBeginText = "]<]start of image[>[";
inline constexpr const char* kImageText = "]<]image[>[";
inline constexpr const char* kImageEndText = "]<]end of image[>[";

// Members are declared in dependency order: the bridge refers to everything above it.
struct VisionStack {
    weight::TensorLookup lookup;
    std::unique_ptr<vision::LookupWeights> source;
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

[[nodiscard]] inline VisionTowerPlan plan_vision_tower(const VisionConfig& model, const vision::TowerRequest& request) {
    require_vision_matches_language(model, kLanguageHidden, kLanguageVocab, kImageTokenId);
    const VisionAdapter adapter(model, std::string(64, '0'));  // geometry only
    const vision::EncoderConfig config = adapter.config();
    VisionTowerPlan plan;
    plan.choice = vision::choose_tower(config, request);
    plan.arithmetic = plan.choice.device ? vision::Encoder::effective_arithmetic(adapter.device_options())
                                         : vision::ReferenceEncoder::kArithmetic;
    if (!plan.choice.device) return plan;
    const unsigned largest = adapter.max_encoder_rows();
    const vision::EncoderPlan tower = vision::plan(config, largest ? largest : 2304U, 1U, adapter.device_options());
    const std::uint64_t merge_in = std::uint64_t{model.width} * model.merge * model.merge;
    const std::uint64_t projector =
        std::uint64_t{model.patch_merge_hidden} * merge_in +
        std::uint64_t{model.patch_merge_out} * model.patch_merge_hidden +
        std::uint64_t{model.projector_mlp} * model.patch_merge_out +
        std::uint64_t{model.projection} * model.projector_mlp;
    plan.device_bytes = std::uint64_t{tower.weight_bytes} + tower.workspace_bytes() + projector * 2U;
    return plan;
}

[[nodiscard]] inline std::unique_ptr<VisionStack> make_vision_stack(
    const std::filesystem::path& shard_path, const VisionConfig& base_config, std::string weights_digest,
    const std::function<std::vector<std::uint32_t>(const std::string&)>& encode,
    const strix::serve::media::Limits& limits, vision::TowerRequest tower = {},
    const vision::DeviceTowerFactory& device = {}, VisionRecipe recipe = {}, std::string_view wire_dtype = "BF16") {
    if (encode(kImageText) != std::vector<std::uint32_t>{kImageTokenId} ||
        encode(kImageBeginText) != std::vector<std::uint32_t>{kImageBeginTokenId} ||
        encode(kImageEndText) != std::vector<std::uint32_t>{kImageEndTokenId})
        throw std::runtime_error("--vision: the tokenizer does not hold the MiniMax image tokens");

    auto st = std::make_unique<VisionStack>();
    st->model = open_vision_shard(shard_path, base_config, st->lookup, wire_dtype);
    require_vision_matches_language(st->model, kLanguageHidden, kLanguageVocab, kImageTokenId);
    st->source = std::make_unique<vision::LookupWeights>(st->lookup);
    st->adapter = std::make_unique<VisionAdapter>(st->model, std::move(weights_digest), std::move(recipe));
    st->adapter->bind(*st->source, st->weights);

    tower.device_linked = tower.device_linked && static_cast<bool>(device);
    st->tower = vision::choose_tower(st->adapter->config(), tower);
    st->cache = std::make_unique<vision::EmbedCache>(vision::EmbedCache::budget_from_env());

    vision::ApiMediaOptions o;
    o.placeholder = kImageText;
    o.part_prefix = kImageBeginText;
    o.part_suffix = kImageEndText;
    o.max_rows = st->adapter->resize().max_rows;
    o.lm_width = kLanguageHidden;
    o.limits.max_bytes = limits.max_image_bytes;
    o.limits.max_pixels = limits.max_pixels;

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
    explicit PromptEmbeds(pair::EmbedFrameCrc crc = nullptr) : crc_(crc) {}

    [[nodiscard]] static constexpr std::uint32_t row_width() noexcept { return kLanguageHidden; }

    void bind(std::shared_ptr<const session::EmbedTable> table) { table_ = std::move(table); }
    [[nodiscard]] std::vector<std::byte> frame(std::span<const std::uint32_t> ids) {
        if (!table_) throw std::logic_error("embed frame: no table is bound");
        return pair::encode_embed_frame(*table_, ids, ledger_, crc_);
    }
    void received(std::span<const std::byte> frame, std::vector<std::uint32_t>& ids) {
        if (!receiver_) receiver_.emplace();
        auto got = receiver_->receive(frame, ids, crc_);
        table_ = std::move(got.table);
        ids = std::move(got.ids);
    }
    [[nodiscard]] session::ResolvedEmbedRun resolve(std::span<const std::uint32_t> tokens) const {
        session::EmbedResolveRules rules;
        rules.width = kLanguageHidden;
        return session::resolve_embed_run(tokens, table_, rules);
    }
    [[nodiscard]] static bool holds_virtual_ids(std::span<const std::uint32_t> tokens) noexcept {
        for (const std::uint32_t id : tokens)
            if (session::is_embed_id(id)) return true;
        return false;
    }

private:
    pair::EmbedFrameCrc crc_;
    std::shared_ptr<const session::EmbedTable> table_;
    pair::EmbedFrameLedger ledger_;
    std::optional<pair::EmbedFrameReceiver> receiver_;
};

}  // namespace strix::minimax::serve
