// Host test for strix::hy4::serve (src/hy4/serve/hy4_serve_vision.hpp):
// verifies VisionStack -> ApiMediaBridge (decode/resize/cache/intern) -> PromptEmbeds (M-RoPE KV-aligned plan &
// image_cache_key) and ensures text-only prompts never trigger the embed path.
#include "hy4/serve/hy4_serve_vision.hpp"
#include "strix/model_data/hy4_1_flash.hpp"
#include "strix/vision/encoder.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                          \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << '\n';       \
            ++failures;                                                                      \
        }                                                                                    \
    } while (0)

struct MemSource final : strix::vision::WeightSource {
    struct Entry {
        std::vector<float> data;
        std::size_t rows = 0, cols = 0;
    };
    std::map<std::string, Entry, std::less<>> map;
    void add(const std::string& name, std::size_t rows, std::size_t cols, float base) {
        Entry e{std::vector<float>(rows * cols), rows, cols};
        for (std::size_t i = 0; i < e.data.size(); ++i)
            e.data[i] = base + 0.005F * static_cast<float>((static_cast<int>(i % 13U) - 6));
        map.emplace(name, std::move(e));
    }
    bool has(std::string_view name) const override { return map.find(name) != map.end(); }
    strix::vision::Tensor tensor(std::string_view name) override {
        auto it = map.find(name);
        if (it == map.end()) throw std::out_of_range(std::string(name));
        return {it->second.data.data(), strix::vision::Tensor::Type::f32, it->second.rows, it->second.cols};
    }
};

std::string read_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

int main() try {
    strix::hy4::VisionConfig cfg;
    cfg.layers = 1;
    cfg.width = 16;
    cfg.heads = 2;
    cfg.kv_heads = 2;
    cfg.mlp_width = 32;
    cfg.out_hidden = 24;
    cfg.text_hidden = 24;
    cfg.vocab_size = 120832;
    cfg.patch = 4;
    cfg.merge = 2;
    cfg.min_image_size = 8;
    cfg.max_image_size = 16;
    cfg.max_image_tokens = 4;
    cfg.default_pos_grid = 4;

    auto src = std::make_unique<MemSource>();
    const std::size_t W = cfg.width, M = cfg.mlp_width, MD = cfg.merged_width(), O = cfg.out_hidden, H = 32;
    src->add("vit.embeddings.patch_embedding.weight", W, 3U * 16U, 0.04F);
    src->add("vit.embeddings.patch_embedding.bias", W, 1, 0.0F);
    src->add("vit.embeddings.position_embedding.weight", 16U, W, 0.01F);
    src->add("vit.layers.0.input_layernorm.weight", W, 1, 1.0F);
    src->add("vit.layers.0.input_layernorm.bias", W, 1, 0.0F);
    src->add("vit.layers.0.post_attention_layernorm.weight", W, 1, 1.0F);
    src->add("vit.layers.0.post_attention_layernorm.bias", W, 1, 0.0F);
    for (const char* qkv : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
        src->add(std::string("vit.layers.0.self_attn.") + qkv + ".weight", W, W, 0.02F);
        src->add(std::string("vit.layers.0.self_attn.") + qkv + ".bias", W, 1, 0.0F);
    }
    src->add("vit.layers.0.mlp.dense_h_to_4h.weight", M, W, 0.02F);
    src->add("vit.layers.0.mlp.dense_h_to_4h.bias", M, 1, 0.0F);
    src->add("vit.layers.0.mlp.dense_4h_to_h.weight", W, M, 0.02F);
    src->add("vit.layers.0.mlp.dense_4h_to_h.bias", W, 1, 0.0F);
    src->add("vit.perceive.norm.weight", MD, 1, 1.0F);
    src->add("vit.perceive.proj.0.weight", H, MD, 0.03F);
    src->add("vit.perceive.proj.0.bias", H, 1, 0.0F);
    src->add("vit.perceive.proj.2.weight", O, H, 0.03F);
    src->add("vit.perceive.proj.2.bias", O, 1, 0.0F);
    src->add("vit.perceive.image_newline", O, 1, 0.1F);

    const auto tok = [&](const std::string& s) -> std::vector<std::uint32_t> {
        if (s == strix::hy4::serve::kImageStartText) return {cfg.image_start_token_id};
        if (s == strix::hy4::serve::kImageText) return {cfg.image_token_id};
        if (s == strix::hy4::serve::kImageEndText) return {cfg.image_end_token_id};
        return {1U};
    };

    const auto tower_plan = strix::hy4::serve::plan_vision_tower(cfg, {});
    CHECK(!tower_plan.choice.device);
    CHECK(tower_plan.device_bytes == 0U);
    CHECK(tower_plan.arithmetic == strix::vision::ReferenceEncoder::kArithmetic);

    auto stack = strix::hy4::serve::make_vision_stack(cfg, std::move(src), std::string(64, 'c'), tok, {});
    CHECK(stack && stack->bridge);
    CHECK(stack->bridge->placeholder() == strix::hy4::serve::kImageText);
    CHECK(stack->bridge->part_text(0) ==
          std::string(strix::hy4::serve::kImageStartText) + strix::hy4::serve::kImageText +
              strix::hy4::serve::kImageEndText);

    // Text-only fast path check.
    strix::hy4::serve::PromptEmbeds pe(cfg);
    const std::vector<std::uint32_t> text_only = {120000U, 42U, 43U};
    CHECK(!strix::hy4::serve::PromptEmbeds::holds_virtual_ids(text_only));

    const std::filesystem::path fixture = std::filesystem::path(STRIX_VISION_FIXTURE_DIR) / "rgb_noise.png";
    strix::serve::media::MediaItem item;
    item.bytes = read_bytes(fixture);
    CHECK(!item.bytes.empty());
    item.digest = strix::serve::media::sha256(item.bytes);

    const auto span1 = stack->bridge->encode(item, 64U);
    CHECK(!span1.cache_hit);
    CHECK(span1.lease && !span1.layout.empty());
    const auto span2 = stack->bridge->encode(item, 64U);
    CHECK(span2.cache_hit);
    const auto st = stack->bridge->stats();
    CHECK(st.encodes == 1U && st.lease_hits == 1U);

    // Resolve virtual ids through PromptEmbeds -> KV-aligned M-RoPE positions & prefix cache key.
    std::vector<std::uint32_t> ids;
    ids.push_back(120000U);
    ids.push_back(cfg.image_start_token_id);
    ids.insert(ids.end(), span1.layout.begin(), span1.layout.end());
    ids.push_back(cfg.image_end_token_id);
    ids.push_back(99U);
    CHECK(strix::hy4::serve::PromptEmbeds::holds_virtual_ids(ids));

    const auto table = std::make_shared<const strix::session::EmbedTable>(
        std::vector<strix::session::EmbedLease>{span1.lease});
    const auto plan = pe.plan(ids, table, 128U);
    CHECK(!plan.empty());
    CHECK(plan.spans.size() == 1U);
    CHECK(plan.spans[0].count == span1.layout.size());
    CHECK(plan.positions.size() == 128U);
    const auto key = strix::hy4::serve::PromptEmbeds::cache_key(plan);
    CHECK(key.size() == ids.size());
    CHECK((key[0] & 0x80000000U) != 0U);  // multi-axis plan keys rows before native_from() outside vocab
    CHECK((key[2] & 0x80000000U) != 0U);  // image row keyed outside vocab
    if (plan.native_from() < key.size()) CHECK(key.back() == 99U);
    // Text-only key stays untouched.
    const auto text_plan = pe.plan(text_only, nullptr, 128U);
    CHECK(text_plan.empty());
    CHECK(strix::hy4::serve::PromptEmbeds::cache_key(text_plan) == text_only);

    // Verify Hy4.1-flash full geometry from model_data resolves through the shared modular tower planner.
    {
        namespace v41 = strix::model_data::hy4_1_flash::vision;
        strix::hy4::VisionConfig full;
        full.layers = static_cast<std::uint32_t>(v41::depth);
        full.width = static_cast<std::uint32_t>(v41::hidden_size);
        full.heads = static_cast<std::uint32_t>(v41::num_heads);
        full.kv_heads = static_cast<std::uint32_t>(v41::num_heads);
        full.mlp_width = static_cast<std::uint32_t>(v41::intermediate_size);
        full.out_hidden = static_cast<std::uint32_t>(v41::out_hidden_size);
        full.text_hidden = static_cast<std::uint32_t>(v41::out_hidden_size);
        full.patch = static_cast<std::uint32_t>(v41::patch_size);
        full.merge = static_cast<std::uint32_t>(v41::spatial_merge_size);
        full.image_start_token_id = static_cast<std::uint32_t>(v41::image_start_token_id);
        full.image_end_token_id = static_cast<std::uint32_t>(v41::image_end_token_id);
        full.image_token_id = static_cast<std::uint32_t>(v41::image_token_id);
        full.image_newline_token_id = static_cast<std::uint32_t>(v41::image_newline_token_id);
        const auto full_plan = strix::hy4::serve::plan_vision_tower(full, {});
        CHECK(!full_plan.choice.device);
        CHECK(full_plan.arithmetic == strix::vision::ReferenceEncoder::kArithmetic);
        const strix::hy4::serve::PromptEmbeds full_pe(full);
        CHECK(full_pe.binding().width == 3072U);
        CHECK(full_pe.binding().image_token == 120120U);
        CHECK(full_pe.binding().multi_axis);
    }

    // Verify make_vision_stack_from_path opens a safetensors directory (config.json + model.safetensors) cleanly.
    {
        const auto dir = std::filesystem::temp_directory_path() / "strix-hy4-vision-path-test";
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);

        // Write minimal valid config.json matching tiny cfg.
        {
            std::ofstream out(dir / "config.json", std::ios::binary);
            out << R"({"model_type":"hy_v4_flash","image_start_token_id":120118,"image_end_token_id":120119,"image_token_id":120120,"image_newline_token_id":120121,)"
                << R"("vision_config":{"model_type":"hy_v4_flash","num_hidden_layers":1,"hidden_size":16,"num_attention_heads":2,"intermediate_size":32,"out_hidden_size":24,"text_hidden_size":24,"patch_size":4,"spatial_merge_size":2,"min_image_size":8,"max_image_size":16,"img_max_token_num":4},)"
                << R"("text_config":{"hidden_size":24,"vocab_size":120832,"qk_rope_head_dim":64,"rope_parameters":{"sliding_attention":{"mrope_interleaved":true,"mrope_section":[12,10,10]}}}})";
        }
        // Write valid safetensors shard containing all vit.* tensors of tiny cfg in F32.
        {
            const auto specs = strix::hy4::vision_tensor_specs(cfg, 4U, 32U, false);
            std::string hdr = "{";
            std::vector<float> payload;
            std::size_t byte_off = 0;
            for (std::size_t i = 0; i < specs.size(); ++i) {
                const auto& s = specs[i];
                std::size_t elems = 1U;
                for (auto d : s.extents) elems *= static_cast<std::size_t>(d);
                const std::size_t bytes = elems * sizeof(float);
                if (i) hdr += ",";
                hdr += "\"" + s.name + "\":{\"dtype\":\"F32\",\"shape\":[";
                for (std::size_t j = 0; j < s.extents.size(); ++j) {
                    if (j) hdr += ",";
                    hdr += std::to_string(s.extents[j]);
                }
                hdr += "],\"data_offsets\":[" + std::to_string(byte_off) + "," + std::to_string(byte_off + bytes) + "]}";
                byte_off += bytes;
                for (std::size_t k = 0; k < elems; ++k)
                    payload.push_back(0.02F + 0.001F * static_cast<float>(k % 7U));
            }
            hdr += "}";
            const std::uint64_t hdr_len = hdr.size();
            std::ofstream out(dir / "model.safetensors", std::ios::binary);
            out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
            out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size() * sizeof(float)));
        }

        auto disk_stack = strix::hy4::serve::make_vision_stack_from_path(dir, tok, {});
        CHECK(disk_stack && disk_stack->bridge);
        CHECK(disk_stack->model.layers == 1U && disk_stack->model.out_hidden == 24U);
        CHECK(!disk_stack->adapter->pos_has_cls());
        CHECK(disk_stack->adapter->recipe().merge_slot_major);
        const auto dspan = disk_stack->bridge->encode(item, 64U);
        CHECK(!dspan.cache_hit && dspan.lease && !dspan.layout.empty());

        // Also verify official Hy4.1-flash-INT4 safetensors layout: 1 + G*G position_embedding (CLS at row 0),
        // pre-merge perceive norm [W], and 4D Conv2d perceive.proj.{0,2}.weight ([H,W,2,2], [O,H,1,1]).
        {
            const auto specs = strix::hy4::vision_tensor_specs(cfg, 4U, 32U, true, true, true);
            std::string hdr = "{";
            std::vector<float> payload;
            std::size_t byte_off = 0;
            for (std::size_t i = 0; i < specs.size(); ++i) {
                const auto& s = specs[i];
                std::size_t elems = 1U;
                for (auto d : s.extents) elems *= static_cast<std::size_t>(d);
                const std::size_t bytes = elems * sizeof(float);
                if (i) hdr += ",";
                hdr += "\"" + s.name + "\":{\"dtype\":\"F32\",\"shape\":[";
                for (std::size_t j = 0; j < s.extents.size(); ++j) {
                    if (j) hdr += ",";
                    hdr += std::to_string(s.extents[j]);
                }
                hdr += "],\"data_offsets\":[" + std::to_string(byte_off) + "," + std::to_string(byte_off + bytes) + "]}";
                byte_off += bytes;
                for (std::size_t k = 0; k < elems; ++k)
                    payload.push_back(0.02F + 0.001F * static_cast<float>(k % 7U));
            }
            hdr += "}";
            const std::uint64_t hdr_len = hdr.size();
            std::ofstream out(dir / "model.safetensors", std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
            out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size() * sizeof(float)));
        }
        auto conv_stack = strix::hy4::serve::make_vision_stack_from_path(dir, tok, {});
        CHECK(conv_stack && conv_stack->bridge);
        CHECK(conv_stack->adapter->pos_has_cls());
        CHECK(conv_stack->adapter->norm_pre_merge());
        CHECK(!conv_stack->adapter->recipe().merge_slot_major);
        const auto cspan = conv_stack->bridge->encode(item, 64U);
        CHECK(!cspan.cache_hit && cspan.lease && !cspan.layout.empty());
        std::filesystem::remove_all(dir, ec);
    }

    if (failures == 0) {
        std::cout << "hy4-serve-vision tests PASS\n";
        return 0;
    }
    std::cerr << "hy4-serve-vision tests FAILED (" << failures << ")\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << "hy4-serve-vision tests EXCEPTION: " << e.what() << '\n';
    return 1;
}
