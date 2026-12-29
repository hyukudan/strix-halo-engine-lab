#pragma once

#include "strix/models/magi2/magi2_geometry.hpp"
#include "strix/serve/json.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace strix::magi2 {

// Only model numerics live here. Asset locations use the separate path manifest.
struct ModelConfig {
    int steps = 16;
    float shift = 7, audio_shift = 3, route_scale = default_route_scale;
    float audio_latent_fps = 43.066f, time_pos_fps = 5;
    bool multimodal_rope = true;
    static constexpr int sinkhorn_iterations = 20;
    static constexpr float sinkhorn_epsilon = 1e-12f;

    void validate() const {
        if (steps <= 0) throw std::invalid_argument("invalid MAGI-2 step count");
        for (auto v : {shift, audio_shift, route_scale, audio_latent_fps, time_pos_fps})
            if (!std::isfinite(v) || v <= 0)
                throw std::invalid_argument("expected positive finite MAGI-2 parameter");
    }
};

inline ModelConfig load_magi2_config(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open MAGI-2 config " + path.string());
    const std::string data(std::istreambuf_iterator<char>{input}, {});
    const auto root = serve::parse_json_unique(data);
    auto field = [](const serve::Json& object, const char* key) -> const serve::Json& {
        if (const auto* v = object.find(key)) return *v;
        throw std::runtime_error(std::string("missing MAGI-2 parameter ") + key);
    };
    const auto& arch = field(root, "arch_config");
    const auto& moe = field(arch, "moe_config");
    const auto& eval = field(root, "evaluation_config");
    const auto& proxy = field(eval, "data_proxy_config");
    if (field(moe, "num_heads").as_int() != router_heads ||
        field(moe, "num_experts").as_int() != experts_per_head ||
        field(moe, "top_k").as_int() != 8 || field(arch, "num_layers").as_int() != 40 ||
        field(arch, "video_in_channels").as_int() != 48 || field(arch, "audio_in_channels").as_int() != 64 ||
        field(field(arch, "mhc_config"), "num_stream").as_int() != 4)
        throw std::runtime_error("unsupported MAGI-2 architecture");
    const auto steps = field(eval, "num_inference_steps").as_int();
    if (steps <= 0 || steps > INT32_MAX) throw std::runtime_error("invalid MAGI-2 steps");
    ModelConfig cfg;
    cfg.steps = static_cast<int>(steps);
    cfg.shift = static_cast<float>(field(eval, "shift").as_double());
    cfg.audio_shift = static_cast<float>(field(eval, "audio_shift").as_double());
    cfg.route_scale = static_cast<float>(field(moe, "route_scale").as_double());
    cfg.audio_latent_fps = static_cast<float>(field(proxy, "audio_latent_fps").as_double());
    cfg.time_pos_fps = static_cast<float>(field(proxy, "time_pos_fps").as_double());
    cfg.multimodal_rope = field(arch, "use_multimodal_rope").as_bool();
    cfg.validate();
    return cfg;
}

inline ModelConfig model_config(const std::filesystem::path& directory) {
    const auto path = directory / "magi2.json";
    return std::filesystem::exists(path) ? load_magi2_config(path) : ModelConfig{};
}
} // namespace strix::magi2
