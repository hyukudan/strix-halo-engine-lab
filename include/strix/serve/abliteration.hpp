#pragma once

#include "strix/weight_archive.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::serve {

enum class SteeringMode : std::uint8_t {
    Off = 0,
    DirectionProj = 1,
    LowRankDelta = 2,
};

[[nodiscard]] inline std::string_view steering_mode_name(SteeringMode mode) noexcept {
    switch (mode) {
        case SteeringMode::Off: return "off";
        case SteeringMode::DirectionProj: return "direction";
        case SteeringMode::LowRankDelta: return "lowrank";
    }
    return "off";
}

[[nodiscard]] inline SteeringMode parse_steering_mode(std::string_view name) {
    if (name == "off") return SteeringMode::Off;
    if (name == "direction" || name == "direction_proj") return SteeringMode::DirectionProj;
    if (name == "lowrank" || name == "lowrank_delta") return SteeringMode::LowRankDelta;
    throw std::runtime_error("steering sidecar has unknown mode: " + std::string(name));
}

struct SteeringRequest {
    bool enabled = false;
    float scale = 0.0f;

    [[nodiscard]] bool active() const noexcept {
        return enabled && scale > 0.0f;
    }

    [[nodiscard]] float effective_scale() const noexcept {
        return enabled ? scale : 0.0f;
    }

    void validate(bool sidecar_loaded) const {
        if (!std::isfinite(scale) || scale < 0.0f || scale > 1.0f) {
            throw std::invalid_argument("steering_scale must be a finite number in [0.0, 1.0]");
        }
        if (enabled && !sidecar_loaded) {
            throw std::invalid_argument("abliterate requested but no steering sidecar is loaded");
        }
    }
};

struct SteeringLayerVector {
    std::uint32_t layer = 0;
    std::string site = "residual";
    std::vector<float> direction; // Unit-normalized: ||r_l||_2 == 1.0
};

namespace detail {

[[nodiscard]] inline std::uint32_t parse_strict_u32(std::string_view text, const char* field) {
    if (text.empty()) {
        throw std::runtime_error(std::string("steering sidecar metadata field is empty: ") + field);
    }
    std::uint64_t val = 0;
    for (const char ch : text) {
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(std::string("steering sidecar metadata field is not an unsigned integer: ") + field);
        }
        val = val * 10ULL + static_cast<std::uint64_t>(ch - '0');
        if (val > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error(std::string("steering sidecar metadata field overflows uint32: ") + field);
        }
    }
    return static_cast<std::uint32_t>(val);
}

[[nodiscard]] inline bool parse_direction_tensor_name(
    std::string_view name,
    std::uint32_t& out_layer,
    std::string& out_site)
{
    constexpr std::string_view kPrefix = "layer.";
    constexpr std::string_view kSuffix = ".direction";
    if (!name.starts_with(kPrefix) || !name.ends_with(kSuffix)) {
        return false;
    }
    const std::string_view body = name.substr(kPrefix.size(), name.size() - kPrefix.size() - kSuffix.size());
    const std::size_t dot = body.find('.');
    if (dot == std::string_view::npos || dot == 0U || dot + 1U >= body.size()) {
        return false;
    }
    const std::string_view layer_str = body.substr(0U, dot);
    const std::string_view site_str = body.substr(dot + 1U);
    out_layer = parse_strict_u32(layer_str, "layer");
    out_site.assign(site_str);
    return true;
}

inline void normalize_direction_vector(std::vector<float>& vec, const std::string& tensor_name) {
    double norm_sq = 0.0;
    for (const float v : vec) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("steering sidecar tensor contains non-finite value: " + tensor_name);
        }
        norm_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double norm = std::sqrt(norm_sq);
    if (!std::isfinite(norm) || norm <= 0.0) {
        throw std::runtime_error("steering sidecar direction vector has zero or non-finite norm: " + tensor_name);
    }
    const double inv = 1.0 / norm;
    for (float& v : vec) {
        v = static_cast<float>(static_cast<double>(v) * inv);
    }
}

} // namespace detail

struct SteeringPlan {
    static constexpr std::string_view kFormat = "strix_steering_v1";

    SteeringMode mode = SteeringMode::Off;
    std::uint32_t hidden = 0;
    std::uint32_t num_layers = 0;
    std::uint32_t rank = 0;
    std::vector<SteeringLayerVector> vectors;

    [[nodiscard]] bool loaded() const noexcept {
        return mode != SteeringMode::Off;
    }

    [[nodiscard]] const SteeringLayerVector* find(
        std::uint32_t layer,
        std::string_view site = "residual") const noexcept
    {
        for (const auto& entry : vectors) {
            if (entry.layer == layer && entry.site == site) {
                return &entry;
            }
        }
        return nullptr;
    }

    [[nodiscard]] static SteeringPlan load(
        const std::filesystem::path& path,
        std::uint32_t expected_hidden = 0,
        std::uint32_t expected_num_layers = 0)
    {
        const weights::SafeFile safe = weights::read_safetensors(path);

        std::unordered_map<std::string, std::string> meta;
        meta.reserve(safe.index.metadata.size());
        for (const auto& [k, v] : safe.index.metadata) {
            meta[k] = v;
        }

        const auto require_meta = [&meta](const char* key) -> std::string_view {
            const auto it = meta.find(key);
            if (it == meta.end()) {
                throw std::runtime_error(std::string("steering sidecar missing required metadata key: ") + key);
            }
            return it->second;
        };

        const std::string_view format = require_meta("format");
        if (format != kFormat) {
            throw std::runtime_error(
                "steering sidecar format mismatch: expected '" + std::string(kFormat) +
                "', got '" + std::string(format) + "'");
        }

        SteeringPlan plan;
        plan.mode = parse_steering_mode(require_meta("mode"));
        plan.hidden = detail::parse_strict_u32(require_meta("hidden"), "hidden");
        plan.num_layers = detail::parse_strict_u32(require_meta("num_layers"), "num_layers");
        if (plan.hidden == 0U) {
            throw std::runtime_error("steering sidecar metadata 'hidden' must be > 0");
        }
        if (plan.num_layers == 0U) {
            throw std::runtime_error("steering sidecar metadata 'num_layers' must be > 0");
        }
        if (const auto it = meta.find("rank"); it != meta.end() && !it->second.empty()) {
            plan.rank = detail::parse_strict_u32(it->second, "rank");
        }

        if (expected_hidden != 0U && plan.hidden != expected_hidden) {
            throw std::runtime_error(
                "steering sidecar hidden mismatch: expected " + std::to_string(expected_hidden) +
                ", got " + std::to_string(plan.hidden));
        }
        if (expected_num_layers != 0U && plan.num_layers != expected_num_layers) {
            throw std::runtime_error(
                "steering sidecar num_layers mismatch: expected " + std::to_string(expected_num_layers) +
                ", got " + std::to_string(plan.num_layers));
        }

        if (plan.mode == SteeringMode::DirectionProj) {
            for (const auto& t : safe.tensors) {
                std::uint32_t layer = 0;
                std::string site;
                if (!detail::parse_direction_tensor_name(t.name, layer, site)) {
                    throw std::runtime_error("steering sidecar unexpected tensor name in direction mode: " + t.name);
                }
                if (layer >= plan.num_layers) {
                    throw std::runtime_error(
                        "steering sidecar tensor layer index out of range: " + t.name +
                        " (num_layers=" + std::to_string(plan.num_layers) + ")");
                }
                if (t.dtype != "F32") {
                    throw std::runtime_error(
                        "steering sidecar direction tensor must have dtype F32: " + t.name + " (got " + t.dtype + ")");
                }
                if (t.shape.size() != 1U || t.shape[0] != plan.hidden) {
                    throw std::runtime_error(
                        "steering sidecar direction tensor shape mismatch for " + t.name +
                        ": expected [" + std::to_string(plan.hidden) + "]");
                }
                const std::uint64_t expected_bytes = static_cast<std::uint64_t>(plan.hidden) * sizeof(float);
                if (t.bytes != expected_bytes || t.offset > safe.storage->size() ||
                    t.bytes > safe.storage->size() - t.offset) {
                    throw std::runtime_error("steering sidecar direction tensor byte range invalid: " + t.name);
                }
                if (plan.find(layer, site) != nullptr) {
                    throw std::runtime_error("steering sidecar duplicate direction tensor for " + t.name);
                }

                SteeringLayerVector vec;
                vec.layer = layer;
                vec.site = std::move(site);
                vec.direction.resize(plan.hidden);
                std::memcpy(vec.direction.data(), safe.storage->data() + t.offset, static_cast<std::size_t>(expected_bytes));
                detail::normalize_direction_vector(vec.direction, t.name);
                plan.vectors.push_back(std::move(vec));
            }
            if (plan.vectors.empty()) {
                throw std::runtime_error("steering sidecar in direction mode contains no layer vectors");
            }
            std::sort(plan.vectors.begin(), plan.vectors.end(),
                      [](const SteeringLayerVector& a, const SteeringLayerVector& b) {
                          return (a.layer != b.layer) ? (a.layer < b.layer) : (a.site < b.site);
                      });
        }

        return plan;
    }
};

// Exact host reference for Mode A activation-space direction projection:
//   h <- h - alpha * dot(h, r_l) * r_l
// When alpha == 0.0f, returns immediately leaving h bitwise identical.
inline void apply_direction_proj_host(
    float* h,
    unsigned hidden,
    const float* r_l,
    float alpha) noexcept
{
    if (alpha == 0.0f || hidden == 0U || h == nullptr || r_l == nullptr) {
        return;
    }
    double dot = 0.0;
    for (unsigned i = 0; i < hidden; ++i) {
        dot += static_cast<double>(h[i]) * static_cast<double>(r_l[i]);
    }
    const double coeff = static_cast<double>(alpha) * dot;
    for (unsigned i = 0; i < hidden; ++i) {
        h[i] = static_cast<float>(static_cast<double>(h[i]) - coeff * static_cast<double>(r_l[i]));
    }
}

} // namespace strix::serve
