#pragma once
// Host-only serving integration for Hy4-flash / Hy4.1-flash image input (mirrors src/glm/serve/glm_serve_vision.hpp):
//   VisionStack   rank 0: VisionConfig + VisionAdapter + shared EncoderWeights + TowerChoice + EncoderBackend
//                 (FP32 ReferenceEncoder or linked device tower via vision::make_tower_backend) + EmbedCache +
//                 EmbedInterner + shared vision::ApiMediaBridge (axes = 3 for M-RoPE [12, 10, 10]).
//   PromptEmbeds  per-prompt resolution: virtual ids -> vocabulary ids + vision::ImagePromptPlan (M-RoPE KV-aligned
//                 positions) + vision::image_cache_key. Text-only prompts never enter the embed path.
#include "hy4/vision/hy4_vision.hpp"
#include "strix/serve/media.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/vision/api_media.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/lookup_weights.hpp"
#include "strix/vision/tower_backend.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/tensor_access.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::hy4::serve {

inline constexpr const char* kImageStartText = "<｜hy_image▁start:opensource｜>";
inline constexpr const char* kImageText = "<｜hy_image▁pad:opensource｜>";
inline constexpr const char* kImageEndText = "<｜hy_image▁end:opensource｜>";
inline constexpr const char* kImageNewlineText = "<｜hy_image▁newline:opensource｜>";

struct ImageTokenTexts {
    std::string start;
    std::string pad;
    std::string end;
    std::string newline;
};

[[nodiscard]] inline ImageTokenTexts image_token_texts(std::string_view dialect_suffix = ":opensource") {
    if (dialect_suffix.empty() || dialect_suffix == ":opensource")
        return {kImageStartText, kImageText, kImageEndText, kImageNewlineText};
    const std::string bar = "<\xef\xbd\x9c";
    const std::string close = "\xef\xbd\x9c>";
    const std::string sp = "\xe2\x96\x81";
    const std::string suf(dialect_suffix);
    return {
        bar + "hy_image" + sp + "start" + suf + close,
        bar + "hy_image" + sp + "pad" + suf + close,
        bar + "hy_image" + sp + "end" + suf + close,
        bar + "hy_image" + sp + "newline" + suf + close,
    };
}

// WeightSource owning a validated TensorLookup + LookupWeights (for safetensors checkpoints / shards).
class OwningLookupWeights final : public vision::WeightSource {
public:
    explicit OwningLookupWeights(weight::TensorLookup&& lookup)
        : lookup_(std::move(lookup)), weights_(lookup_) {}
    bool has(std::string_view name) const override { return weights_.has(name); }
    vision::Tensor tensor(std::string_view name) override { return weights_.tensor(name); }

private:
    weight::TensorLookup lookup_;
    vision::LookupWeights weights_;
};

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
    const vision::DeviceTowerFactory& device = {}, VisionRecipe recipe = {},
    std::string_view dialect_suffix = ":opensource") {
    if (!source) throw std::invalid_argument("hy4 vision: weight source is required");
    const auto tok_text = image_token_texts(dialect_suffix);
    if (encode(tok_text.pad) != std::vector<std::uint32_t>{model.image_token_id} ||
        encode(tok_text.start) != std::vector<std::uint32_t>{model.image_start_token_id} ||
        encode(tok_text.end) != std::vector<std::uint32_t>{model.image_end_token_id}) {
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
    o.placeholder = tok_text.pad;
    o.part_prefix = tok_text.start;
    o.part_suffix = tok_text.end;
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

// Opens a Hy4-flash / Hy4.1-flash vision asset from disk:
//   - Checkpoint directory (config.json + model.safetensors.index.json / model.safetensors)
//   - Single .safetensors vision shard (optional sibling config.json)
//   - .gguf projector file (optional sibling config.json)
// Validates the exact 441-tensor vit.* schema (dynamic pos_grid / proj_hidden / perceive.norm width)
// and builds the shared VisionStack.
[[nodiscard]] inline std::unique_ptr<VisionStack> make_vision_stack_from_path(
    const std::filesystem::path& path, const std::function<std::vector<std::uint32_t>(const std::string&)>& encode,
    const vision::DecodeLimits& limits, vision::TowerRequest tower = {},
    const vision::DeviceTowerFactory& device = {}, VisionRecipe recipe = {},
    std::string_view dialect_suffix = ":opensource") {
    if (path.empty() || !std::filesystem::exists(path))
        throw std::invalid_argument("--vision: path does not exist: " + path.string());
    const bool is_dir = std::filesystem::is_directory(path);
    const std::filesystem::path cfg_path = is_dir ? (path / "config.json") : (path.parent_path() / "config.json");
    VisionConfig model;
    if (std::filesystem::is_regular_file(cfg_path)) {
        std::ifstream in(cfg_path, std::ios::binary);
        std::ostringstream ss;
        ss << in.rdbuf();
        model = parse_vision_config(ss.str());
    }
    if (!is_dir && path.extension() == ".gguf") {
        auto gguf = std::make_unique<vision::GgufWeights>(path);
        const auto digest = strix::serve::media::hex(strix::serve::media::sha256(std::string_view(
            reinterpret_cast<const char*>(gguf->bytes().data()), gguf->bytes().size())));
        return make_vision_stack(model, std::move(gguf), digest, encode, limits, tower,
                                 device, std::move(recipe), dialect_suffix);
    }

    std::filesystem::path cp_path = path;
    if (is_dir && !std::filesystem::is_regular_file(path / "model.safetensors.index.json") &&
        std::filesystem::is_regular_file(path / "model.safetensors")) {
        cp_path = path / "model.safetensors";
    }
    weight::PackCheckpoint cp;
    if (const auto st = weight::PackCheckpoint::open(cp_path.string(), cp); !st)
        throw std::invalid_argument("--vision: cannot open checkpoint " + path.string() + ": " + st.detail);

    weight::TensorIndex vit_index;
    vit_index.container = weight::Container::safetensors;
    vit_index.schema = "safetensors@1";
    for (const auto& t : cp.tensors()) {
        if (t.name.starts_with("vit.")) vit_index.tensors.push_back(t);
    }
    if (vit_index.tensors.empty())
        throw std::invalid_argument("--vision: no vit.* tensors found in " + path.string() +
                                    " (pass a Hy4/Hy4.1 checkpoint directory, safetensors shard, or GGUF projector with vit.* weights)");

    const auto find_vit = [&](std::string_view name) -> const weight::RawTensor* {
        for (const auto& t : vit_index.tensors)
            if (t.name == name) return &t;
        return nullptr;
    };
    const auto* pos_t = find_vit("vit.embeddings.position_embedding.weight");
    const auto* norm_t = find_vit("vit.perceive.norm.weight");
    const auto* p0_t = find_vit("vit.perceive.proj.0.weight");
    const auto* p2_t = find_vit("vit.perceive.proj.2.weight");
    if (!pos_t || !norm_t || !p0_t || !p2_t)
        throw std::invalid_argument("--vision: missing required vit.embeddings/perceive tensors in " + path.string());

    std::uint64_t pos_elems = 1U;
    for (const auto d : pos_t->extents) pos_elems *= d;
    if (model.width == 0U || pos_elems % model.width != 0U)
        throw std::invalid_argument("--vision: invalid position_embedding shape");
    const std::uint64_t pos_rows = pos_elems / model.width;
    bool pos_has_cls = false;
    std::uint64_t pos_grid = static_cast<std::uint64_t>(std::llround(std::sqrt(static_cast<double>(pos_rows))));
    if (pos_grid == 0U || pos_grid * pos_grid != pos_rows) {
        if (pos_rows > 1U) {
            const auto g = static_cast<std::uint64_t>(std::llround(std::sqrt(static_cast<double>(pos_rows - 1U))));
            if (g > 0U && g * g == pos_rows - 1U) {
                pos_grid = g;
                pos_has_cls = true;
            }
        }
        if (!pos_has_cls)
            throw std::invalid_argument("--vision: position_embedding rows must form a square grid (or 1 + square grid)");
    }

    std::uint64_t norm_elems = 1U;
    for (const auto d : norm_t->extents) norm_elems *= d;
    const bool norm_pre_merge = (norm_elems == model.width);
    if (!norm_pre_merge && norm_elems != model.merged_width())
        throw std::invalid_argument("--vision: vit.perceive.norm.weight length disagrees with vision config");

    bool conv_projector = false;
    std::uint64_t proj_hidden = 0U;
    if (p0_t->extents.size() == 2U && p0_t->extents[0] > 0U && p0_t->extents[1] == model.merged_width() &&
        p2_t->extents.size() == 2U && p2_t->extents[0] == model.out_hidden && p2_t->extents[1] == p0_t->extents[0]) {
        proj_hidden = p0_t->extents[0];
        conv_projector = false;
    } else if (p0_t->extents.size() == 4U && p0_t->extents[0] > 0U && p0_t->extents[1] == model.width &&
               p0_t->extents[2] == model.merge && p0_t->extents[3] == model.merge &&
               p2_t->extents.size() == 4U && p2_t->extents[0] == model.out_hidden &&
               p2_t->extents[1] == p0_t->extents[0] && p2_t->extents[2] == 1U && p2_t->extents[3] == 1U) {
        proj_hidden = p0_t->extents[0];
        conv_projector = true;
        // 4D Conv2d [out_ch, in_ch, merge, merge] flattens input features as (c, dy, dx) = channel-major.
        recipe.merge_slot_major = false;
    } else {
        throw std::invalid_argument("--vision: vit.perceive.proj.{0,2}.weight shapes disagree with vision config");
    }

    auto specs = vision_tensor_specs(model, pos_grid, proj_hidden, norm_pre_merge, pos_has_cls, conv_projector);
    // Allow BF16 / F32 / F16 wire dtypes matching each tensor as stored in the checkpoint (static views).
    for (auto& spec : specs) {
        if (const auto* raw = find_vit(spec.name)) {
            if (raw->wire_dtype == "BF16") spec.wire_dtype = "BF16";
            else if (raw->wire_dtype == "F32") spec.wire_dtype = "F32";
            else if (raw->wire_dtype == "F16") spec.wire_dtype = "F16";
        }
    }

    weight::TensorLookup lookup;
    const weight::TensorSchema schema{weight::Container::safetensors, "safetensors@1", specs, {}};
    if (const auto st = lookup.bind(std::move(vit_index), schema); !st)
        throw std::invalid_argument("--vision: schema check failed: " + st.detail);

    // Content-addressed digest over every vit.* tensor name, dtype, shape and payload bytes.
    std::string digest_material;
    digest_material.reserve(specs.size() * 128U);
    for (const auto& spec : specs) {
        const auto* raw = lookup.find(spec.name);
        if (!raw) throw std::logic_error("--vision: bound tensor vanished");
        digest_material.append(raw->name);
        digest_material.push_back('\0');
        digest_material.append(raw->wire_dtype);
        digest_material.push_back('\0');
        std::vector<std::byte> buf(raw->payload.range.bytes);
        if (!buf.empty()) {
            if (const auto st = weight::read_slice(raw->payload, buf); !st)
                throw std::runtime_error("--vision: failed to read " + raw->name + ": " + st.detail);
        }
        digest_material.append(strix::serve::media::hex(strix::serve::media::sha256(
            std::string_view(reinterpret_cast<const char*>(buf.data()), buf.size()))));
    }
    const auto digest = strix::serve::media::hex(strix::serve::media::sha256(digest_material));
    auto source = std::make_unique<OwningLookupWeights>(std::move(lookup));
    return make_vision_stack(model, std::move(source), digest, encode, limits, tower, device, std::move(recipe),
                             dialect_suffix);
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
