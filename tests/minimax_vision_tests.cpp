// Host test of MiniMax-M3.1-Flash vision adapter and serving glue on the shared strix::vision pipeline.
// Covers:
//   - config.json / preprocessor_config.json parsing & validation (including real model config when present)
//   - exact 523-tensor schema matching model.safetensors.index.json
//   - smart_resize / temporal=2 / merge=2 patchify / positions / layout geometry
//   - standalone BF16 safetensors shard validation (open_vision_shard) + error rejections
//   - end-to-end LookupWeights -> VisionAdapter -> ReferenceEncoder -> EmbedCache -> ApiMediaBridge -> PromptEmbeds
// Zero GPU required.
#include "minimax/serve/minimax_serve_vision.hpp"
#include "minimax/vision/minimax_vision.hpp"
#include "strix/serve/json.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/image.hpp"
#include "strix/vision/lookup_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include <crtdbg.h>
#endif

namespace {

int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

template <class Fn>
bool throws_invalid(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    const std::streamoff n = f.tellg();
    std::vector<std::uint8_t> out(static_cast<std::size_t>(std::max<std::streamoff>(0, n)));
    if (n > 0) f.seekg(0).read(reinterpret_cast<char*>(out.data()), n);
    return out;
}

// Deterministic tiny BF16 safetensors shard matching MiniMax's exact tensor naming & layout.
void write_toy_shard(const std::filesystem::path& path, const strix::minimax::VisionConfig& cfg, bool patch_2d = false,
                     std::string_view wire_dtype = "BF16") {
    const auto specs = strix::minimax::vision_tensor_specs(cfg, wire_dtype, patch_2d);
    std::string payload;
    std::string header = "{";
    std::uint32_t seed = 1234567U;
    const auto next_val = [&seed]() {
        seed = seed * 1664525U + 1013904223U;
        return (static_cast<float>((seed >> 16U) & 0xFFU) - 127.5F) * 0.002F;
    };

    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        std::size_t elems = 1;
        for (const std::uint64_t d : s.extents) elems *= static_cast<std::size_t>(d);
        const std::size_t off0 = payload.size();
        const bool is_norm_w = s.name.ends_with("layrnorm.weight") || s.name.ends_with("layer_norm1.weight") ||
                               s.name.ends_with("layer_norm2.weight");
        const bool is_bias = s.name.ends_with(".bias");
        for (std::size_t e = 0; e < elems; ++e) {
            const float v = is_norm_w ? 1.0F : (is_bias ? 0.0F : next_val());
            const std::uint16_t bf = strix::vision::to_bf16(v);
            payload.push_back(static_cast<char>(bf & 0xFFU));
            payload.push_back(static_cast<char>((bf >> 8U) & 0xFFU));
        }
        const std::size_t off1 = payload.size();
        if (i > 0) header.push_back(',');
        header += "\"" + s.name + "\":{\"dtype\":\"" + std::string(s.wire_dtype) + "\",\"shape\":[";
        for (std::size_t d = 0; d < s.extents.size(); ++d) {
            if (d > 0) header.push_back(',');
            header += std::to_string(s.extents[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(off0) + "," + std::to_string(off1) + "]}";
    }
    header.push_back('}');
    while (header.size() % 8U) header.push_back(' ');

    std::ofstream f(path, std::ios::binary);
    const std::uint64_t n = header.size();
    char len[8];
    for (unsigned i = 0; i < 8; ++i) len[i] = static_cast<char>((n >> (8U * i)) & 0xFFU);
    f.write(len, 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
}

constexpr const char* kSampleConfigJson = R"({
  "model_type": "minimax_m3_vl",
  "text_config": { "hidden_size": 6144 },
  "vision_config": {
    "hidden_size": 1280,
    "num_attention_heads": 16,
    "num_hidden_layers": 32,
    "intermediate_size": 5120,
    "patch_size": 14,
    "image_size": 672,
    "projection_dim": 6144,
    "position_embedding_type": "rope",
    "rope_mode": "3d",
    "rope_theta": 10000.0,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-05,
    "num_channels": 3,
    "img_token_compression_config": {
      "image_token_compression_method": "patch_merge",
      "spatial_merge_size": 2,
      "temporal_patch_size": 2
    }
  },
  "image_seq_length": 576,
  "image_token_index": 200025,
  "video_token_index": 200026,
  "multimodal_projector_bias": true,
  "projector_hidden_act": "gelu",
  "projector_hidden_size": 6144
})";

constexpr const char* kSamplePreprocJson = R"({
  "image_mean": [0.48145466, 0.4578275, 0.40821073],
  "image_std": [0.26862954, 0.26130258, 0.27577711],
  "size": [672, 672]
})";

}  // namespace

int main() {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    namespace mm = strix::minimax;
    namespace vis = strix::vision;
    try {

    // 1. Parse embedded sample config + preprocessor config.
    {
        const mm::VisionConfig cfg = mm::parse_vision_spec(kSampleConfigJson, kSamplePreprocJson);
        mm::require_vision_matches_language(cfg);
        CHECK(cfg.layers == 32U && cfg.width == 1280U && cfg.heads == 16U && cfg.head_dim() == 80U);
        CHECK(cfg.mlp_width == 5120U && cfg.patch == 14U && cfg.temporal == 2U && cfg.merge == 2U);
        CHECK(cfg.patch_dim() == 1176U && cfg.projection == 6144U && cfg.max_image_tokens() == 576U);
        CHECK(cfg.embed_norm && !cfg.final_norm && !cfg.patch_bias);
        CHECK(cfg.qkv_bias && cfg.out_bias && cfg.mlp_bias && cfg.projector_bias);

        const auto tower_specs = mm::vision_tower_tensor_specs(cfg);
        CHECK(tower_specs.size() == 515U);

        mm::VisionConfig full = cfg;
        full.patch_merge_hidden = 5120U;
        full.patch_merge_out = 5120U;
        full.projector_mlp = 6144U;
        const auto all_specs = mm::vision_tensor_specs(full);
        CHECK(all_specs.size() == 523U);

        // Shared backend compatibility + host_projector arithmetic identity.
        const mm::VisionAdapter adapter(cfg, std::string(64, 'a'));
        const vis::EncoderConfig ecfg = adapter.config();
        std::string why;
        CHECK(vis::hip_supported(ecfg, &why));
        CHECK(adapter.device_options().host_projector);
        const std::string arith = vis::Encoder::effective_arithmetic(adapter.device_options());
        CHECK(arith.find("project-device-f64-v1") == std::string::npos);

        // Geometry checks.
        CHECK(adapter.target(672, 672) == (vis::Size{672, 672}));
        CHECK(adapter.rows_for_size(672, 672) == 576U);
        CHECK(adapter.target(1344, 1344) == (vis::Size{672, 672}));
        CHECK(adapter.target(16, 16).width >= 56 && adapter.target(16, 16).height >= 56);
        CHECK(throws_invalid([&] { (void)adapter.target(10000, 10); }));  // > MAX_RATIO 200

        // Plan bytes: 0 for host reference, >0 for device tower request.
        const auto host_plan = mm::serve::plan_vision_tower(full, {false, false, false});
        CHECK(!host_plan.choice.device && host_plan.device_bytes == 0U);
        const auto dev_plan = mm::serve::plan_vision_tower(full, {true, false, false});
        CHECK(dev_plan.choice.device && dev_plan.device_bytes > 0U);
    }

    // 2. Reject invalid configs.
    {
        CHECK(throws_invalid([] { (void)mm::parse_vision_spec(R"({"model_type":"other"})"); }));
        CHECK(throws_invalid([] {
            (void)mm::parse_vision_spec(R"({
              "model_type":"minimax_m3_vl",
              "text_config":{"hidden_size":4096},
              "vision_config":{
                "hidden_size":1280,"num_attention_heads":16,"num_hidden_layers":32,
                "intermediate_size":5120,"patch_size":14,"projection_dim":6144
              }
            })");
        }));
    }

    // 3. Validate against the real checkpoint files on disk when available (read-only header/json check).
    {
        const std::filesystem::path model_dir = R"(D:\models\minimax-m3.1-flash-exl3-3.06bpw-L0-33)";
        const auto cfg_path = model_dir / "config.json";
        const auto pp_path = model_dir / "preprocessor_config.json";
        const auto idx_path = model_dir / "model.safetensors.index.json";
        if (std::filesystem::exists(cfg_path) && std::filesystem::exists(pp_path)) {
            const mm::VisionConfig real = mm::parse_vision_spec(read_file(cfg_path), read_file(pp_path));
            mm::require_vision_matches_language(real);
            CHECK(real.width == 1280U && real.heads == 16U && real.layers == 32U && real.projection == 6144U);
            CHECK(real.image_token_id == 200025U && real.video_token_id == 200026U);
            if (std::filesystem::exists(idx_path)) {
                const auto idx_json = strix::serve::parse_json(read_file(idx_path));
                const auto* wm = idx_json.find("weight_map");
                CHECK(wm != nullptr && wm->is_object());
                std::set<std::string> idx_vis;
                if (wm && wm->is_object()) {
                    for (const auto& [k, v] : wm->as_object()) {
                        if (v.is_string() && v.as_string() == "model-vision-00001-of-00001.safetensors")
                            idx_vis.insert(k);
                    }
                }
                CHECK(idx_vis.size() == 523U);
                mm::VisionConfig real_full = real;
                real_full.patch_merge_hidden = 1U;
                real_full.patch_merge_out = 1U;
                real_full.projector_mlp = 1U;
                std::set<std::string> spec_names;
                for (const auto& s : mm::vision_tensor_specs(real_full)) spec_names.insert(s.name);
                CHECK(spec_names == idx_vis);
            }
        }
    }

    // 4. End-to-end host pipeline on a synthetic tiny BF16 safetensors shard (real head_dim = 80).
    const auto shard = std::filesystem::temp_directory_path() / "strix_minimax_vision_toy.safetensors";
    {
        mm::VisionConfig toy;
        toy.layers = 1U;
        toy.width = 160U;   // heads=2 -> head_dim=80 (matches real MiniMax!)
        toy.heads = 2U;
        toy.mlp_width = 64U;
        toy.patch = 2U;
        toy.temporal = 2U;
        toy.merge = 2U;
        toy.channels = 3U;
        toy.image_size = 16U;
        toy.projection = 32U;
        toy.patch_merge_hidden = 24U;
        toy.patch_merge_out = 16U;
        toy.projector_mlp = 20U;
        toy.min_pixels = 16ULL;
        toy.max_pixels = 256ULL;

        write_toy_shard(shard, toy, false, "BF16");

        // Header-only validation discovers projector widths when omitted.
        mm::VisionConfig discover = toy;
        discover.patch_merge_hidden = 0U;
        discover.patch_merge_out = 0U;
        discover.projector_mlp = 0U;
        strix::weight::TensorLookup lookup;
        const mm::VisionConfig loaded = mm::open_vision_shard(shard, discover, lookup, "BF16");
        CHECK(loaded.patch_merge_hidden == 24U && loaded.patch_merge_out == 16U && loaded.projector_mlp == 20U);

        // Wrong dtype rejected.
        {
            strix::weight::TensorLookup bad_lookup;
            CHECK(throws_invalid([&] { (void)mm::open_vision_shard(shard, discover, bad_lookup, "F32"); }));
        }

        vis::LookupWeights source(lookup);
        mm::VisionAdapter adapter(loaded, std::string(64, 'b'));
        vis::EncoderWeights weights;
        adapter.bind(source, weights);
        CHECK(adapter.projector_linears().size() == 4U);
        CHECK(weights.patch_w && !weights.patch_b && weights.embed_norm_w && weights.embed_norm_b && !weights.final_norm_w);

        // Use fixture PNG via ApiMediaBridge + EmbedCache + ReferenceEncoder.
        const auto png_path = std::filesystem::path(STRIX_VISION_FIXTURE_DIR) / "rgb_noise.png";
        const std::string png_str = read_file(png_path);
        const auto png_bytes = read_bytes(png_path);
        CHECK(!png_str.empty() && !png_bytes.empty());

        vis::ReferenceEncoder ref(adapter.config(), weights);
        vis::EmbedCache cache(4U << 20U);
        strix::session::EmbedInterner interner;
        vis::ApiMediaOptions opts;
        opts.placeholder = mm::serve::kImageText;
        opts.part_prefix = mm::serve::kImageBeginText;
        opts.part_suffix = mm::serve::kImageEndText;
        opts.max_rows = adapter.resize().max_rows;
        opts.lm_width = loaded.projection;
        vis::ApiMediaBridge bridge(adapter, ref, weights, &cache, interner, std::move(opts));

        CHECK(bridge.placeholder() == "]<]image[>[");
        CHECK(bridge.part_text(0) == "]<]start of image[>[]<]image[>[]<]end of image[>[");

        strix::serve::media::MediaItem item;
        item.bytes = png_str;
        item.digest.fill(0x42U);
        const auto span1 = bridge.encode(item, 64U);
        CHECK(span1.lease && !span1.layout.empty() && span1.layout == span1.lease.ids());
        CHECK(span1.layout.size() <= adapter.resize().max_rows);
        CHECK(span1.lease.rows().width == loaded.projection);
        CHECK(span1.lease.rows().real_token_id == mm::kImageTokenId);
        CHECK(!span1.cache_hit && bridge.stats().encodes == 1U);

        // Repeated encode hits live lease without re-encoding.
        const auto span2 = bridge.encode(item, 64U);
        CHECK(span2.cache_hit && span2.layout == span1.layout);
        CHECK(bridge.stats().encodes == 1U && bridge.stats().lease_hits == 1U);

        // Verify all rows are finite and match projection width via direct encode/project.
        const vis::Image img = vis::decode(png_bytes);
        const vis::PatchGrid grid = adapter.patches(img);
        CHECK(grid.patch_dim == loaded.patch_dim());
        const vis::PositionInputs pos = adapter.positions(adapter.config(), weights, grid);
        vis::EncoderOutput enc = ref.encode(grid, pos);
        vis::ProjectedRows proj;
        adapter.project(enc, grid, ref, proj);
        CHECK(proj.rows == span1.layout.size() && proj.width == loaded.projection);
        bool all_finite = true;
        for (const std::uint16_t b : proj.bf16)
            if (!std::isfinite(vis::from_bf16(b))) all_finite = false;
        CHECK(all_finite);

        // Verify virtual ids are recognized and round-trip through EmbedTable + pair::encode_embed_frame.
        CHECK(mm::serve::PromptEmbeds::holds_virtual_ids(span1.layout));
        const auto test_crc = [](std::span<const std::byte> bytes) noexcept -> std::uint32_t {
            std::uint32_t h = 2166136261U;
            for (const std::byte b : bytes) h = (h ^ static_cast<std::uint32_t>(b)) * 16777619U;
            return h;
        };
        const auto table = std::make_shared<const strix::session::EmbedTable>(
            std::vector<strix::session::EmbedLease>{span1.lease});
        strix::pair::EmbedFrameLedger ledger;
        const auto frame = strix::pair::encode_embed_frame(*table, span1.layout, ledger, test_crc);
        CHECK(!frame.empty());
        strix::pair::EmbedFrameReceiver receiver;
        std::vector<std::uint32_t> remote_ids(span1.layout.begin(), span1.layout.end());
        const auto got = receiver.receive(frame, remote_ids, test_crc);
        CHECK(got.table != nullptr && got.ids.size() == span1.layout.size());
        strix::session::EmbedResolveRules rules;
        rules.width = loaded.projection;
        const auto lead_run = strix::session::resolve_embed_run(span1.layout, table, rules);
        const auto recv_run = strix::session::resolve_embed_run(got.ids, got.table, rules);
        CHECK(lead_run.splice.segments.size() == 1U && recv_run.splice.segments.size() == 1U);
        CHECK(lead_run.splice.segments[0].rows == proj.rows && recv_run.splice.segments[0].rows == proj.rows);
        CHECK(std::memcmp(lead_run.splice.segments[0].data, recv_run.splice.segments[0].data,
                          std::size_t{proj.rows} * proj.width * 2U) == 0);
    }
    {
        std::error_code ec;
        std::filesystem::remove(shard, ec);
    }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }

    if (failures) {
        std::fprintf(stderr, "minimax-vision: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("minimax-vision: PASS\n");
    return 0;
}
