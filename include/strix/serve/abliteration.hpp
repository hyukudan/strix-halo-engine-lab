#pragma once

#include "strix/core/loop_adapter.hpp"
#include "strix/weight_archive.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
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
    static constexpr float kDefaultScale = 1.0f;
    static constexpr float kMaxScale = 2.0f; // Allows Heretic's typical 0.8-1.5 range.

    bool enabled = false;
    float scale = kDefaultScale;

    [[nodiscard]] bool active() const noexcept {
        return enabled && scale > 0.0f;
    }

    [[nodiscard]] float effective_scale() const noexcept {
        return enabled ? scale : 0.0f;
    }

    void validate(bool sidecar_loaded) const {
        if (!std::isfinite(scale) || scale < 0.0f || scale > kMaxScale) {
            throw std::invalid_argument("steering_scale must be a finite number in [0.0, 2.0]");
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

// Low-rank delta factor pair for Mode B: y += alpha * B(A(x)).
// Reuses strix::core::AdapterMatrix (row-major [rows][cols] = [outputs][inputs]):
//   a = {name}.lora_B [rank, in_dim]   (right SVD factor: z = A * x)
//   b = {name}.lora_A [out_dim, rank]  (left SVD factor:  y += alpha * B * z)
// Matching tools/extract_delta.py (--mode lowrank) where lora_A @ lora_B ~= delta.
struct SteeringLowRankDelta {
    static constexpr std::uint32_t kNoLayer = std::numeric_limits<std::uint32_t>::max();

    std::string name;
    std::uint32_t layer = kNoLayer;
    std::uint32_t rank = 0;
    std::uint32_t in_dim = 0;
    std::uint32_t out_dim = 0;
    core::AdapterMatrix a; // [rank, in_dim]
    core::AdapterMatrix b; // [out_dim, rank]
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

[[nodiscard]] inline bool parse_lowrank_tensor_name(
    std::string_view name,
    std::string& out_base,
    bool& out_is_left_factor)
{
    constexpr std::string_view kSuffixA = ".lora_A";
    constexpr std::string_view kSuffixB = ".lora_B";
    if (name.ends_with(kSuffixA) && name.size() > kSuffixA.size()) {
        out_base.assign(name.substr(0U, name.size() - kSuffixA.size()));
        out_is_left_factor = true;
        return true;
    }
    if (name.ends_with(kSuffixB) && name.size() > kSuffixB.size()) {
        out_base.assign(name.substr(0U, name.size() - kSuffixB.size()));
        out_is_left_factor = false;
        return true;
    }
    return false;
}

// Mirrors tools/extract_delta.py LAYER_RE = r"(?:^|\.)layers?\.(\d+)\.".
[[nodiscard]] inline std::uint32_t parse_optional_layer_index(std::string_view name) {
    std::size_t pos = 0;
    while (pos < name.size()) {
        const bool at_boundary = (pos == 0U || name[pos - 1U] == '.');
        if (at_boundary) {
            std::size_t prefix_len = 0U;
            if (name.substr(pos).starts_with("layers.")) {
                prefix_len = 7U;
            } else if (name.substr(pos).starts_with("layer.")) {
                prefix_len = 6U;
            }
            if (prefix_len > 0U) {
                const std::size_t num_start = pos + prefix_len;
                std::size_t num_end = num_start;
                while (num_end < name.size() && name[num_end] >= '0' && name[num_end] <= '9') {
                    ++num_end;
                }
                if (num_end > num_start && num_end < name.size() && name[num_end] == '.') {
                    return parse_strict_u32(name.substr(num_start, num_end - num_start), "layer");
                }
            }
        }
        const std::size_t next_dot = name.find('.', pos);
        if (next_dot == std::string_view::npos) {
            break;
        }
        pos = next_dot + 1U;
    }
    return SteeringLowRankDelta::kNoLayer;
}

[[nodiscard]] inline std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b, const std::string& tensor_name) {
    if (a != 0U && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::runtime_error("steering sidecar tensor element count overflows uint64: " + tensor_name);
    }
    return a * b;
}

inline void validate_finite_f32(const std::vector<float>& values, const std::string& tensor_name) {
    for (const float v : values) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("steering sidecar tensor contains non-finite value: " + tensor_name);
        }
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
    std::vector<SteeringLowRankDelta> lowrank_deltas;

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

    [[nodiscard]] const SteeringLowRankDelta* find_lowrank(
        std::string_view name) const noexcept
    {
        for (const auto& entry : lowrank_deltas) {
            if (entry.name == name) {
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
        } else if (plan.mode == SteeringMode::LowRankDelta) {
            if (plan.rank == 0U) {
                throw std::runtime_error("steering sidecar metadata 'rank' must be > 0 in lowrank mode");
            }

            struct PendingPair {
                bool has_left = false;  // .lora_A [out, r]
                bool has_right = false; // .lora_B [r, in]
                core::AdapterMatrix left;
                core::AdapterMatrix right;
            };
            std::map<std::string, PendingPair> pending;

            for (const auto& t : safe.tensors) {
                std::string base_name;
                bool is_left = false;
                if (!detail::parse_lowrank_tensor_name(t.name, base_name, is_left)) {
                    throw std::runtime_error("steering sidecar unexpected tensor name in lowrank mode: " + t.name);
                }
                if (t.dtype != "F32") {
                    throw std::runtime_error(
                        "steering sidecar lowrank tensor must have dtype F32: " + t.name + " (got " + t.dtype + ")");
                }
                if (t.shape.size() != 2U || t.shape[0] == 0U || t.shape[1] == 0U) {
                    throw std::runtime_error(
                        "steering sidecar lowrank tensor must be non-empty 2D matrix: " + t.name);
                }
                if (t.shape[0] > std::numeric_limits<std::uint32_t>::max() ||
                    t.shape[1] > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::runtime_error(
                        "steering sidecar lowrank tensor dimension overflows uint32: " + t.name);
                }
                const std::uint64_t elem_count = detail::checked_mul_u64(t.shape[0], t.shape[1], t.name);
                const std::uint64_t expected_bytes = detail::checked_mul_u64(elem_count, sizeof(float), t.name);
                if (t.bytes != expected_bytes || t.offset > safe.storage->size() ||
                    t.bytes > safe.storage->size() - t.offset) {
                    throw std::runtime_error("steering sidecar lowrank tensor byte range invalid: " + t.name);
                }

                PendingPair& pair = pending[base_name];
                if (is_left ? pair.has_left : pair.has_right) {
                    throw std::runtime_error("steering sidecar duplicate lowrank tensor: " + t.name);
                }

                core::AdapterMatrix mat;
                mat.rows = static_cast<unsigned>(t.shape[0]);
                mat.cols = static_cast<unsigned>(t.shape[1]);
                mat.w.resize(static_cast<std::size_t>(elem_count));
                std::memcpy(mat.w.data(), safe.storage->data() + t.offset, static_cast<std::size_t>(expected_bytes));
                detail::validate_finite_f32(mat.w, t.name);

                if (is_left) {
                    pair.left = std::move(mat);
                    pair.has_left = true;
                } else {
                    pair.right = std::move(mat);
                    pair.has_right = true;
                }
            }

            if (pending.empty()) {
                throw std::runtime_error("steering sidecar in lowrank mode contains no (A, B) pairs");
            }

            plan.lowrank_deltas.reserve(pending.size());
            for (auto& [base_name, pair] : pending) {
                if (!pair.has_left || !pair.has_right) {
                    throw std::runtime_error(
                        "steering sidecar missing matching .lora_A/.lora_B pair for: " + base_name);
                }
                const unsigned rank_left = pair.left.cols;   // .lora_A is [out, r]
                const unsigned rank_right = pair.right.rows; // .lora_B is [r, in]
                if (rank_left != rank_right) {
                    throw std::runtime_error(
                        "steering sidecar lowrank inner rank mismatch for " + base_name +
                        ": lora_A cols=" + std::to_string(rank_left) +
                        " vs lora_B rows=" + std::to_string(rank_right));
                }
                if (rank_left == 0U || rank_left > plan.rank) {
                    throw std::runtime_error(
                        "steering sidecar lowrank effective rank out of range for " + base_name +
                        ": got " + std::to_string(rank_left) + " (metadata rank=" + std::to_string(plan.rank) + ")");
                }
                const std::uint32_t layer = detail::parse_optional_layer_index(base_name);
                if (layer != SteeringLowRankDelta::kNoLayer && layer >= plan.num_layers) {
                    throw std::runtime_error(
                        "steering sidecar tensor layer index out of range: " + base_name +
                        " (num_layers=" + std::to_string(plan.num_layers) + ")");
                }

                SteeringLowRankDelta entry;
                entry.name = base_name;
                entry.layer = layer;
                entry.rank = static_cast<std::uint32_t>(rank_left);
                entry.in_dim = static_cast<std::uint32_t>(pair.right.cols);
                entry.out_dim = static_cast<std::uint32_t>(pair.left.rows);
                // Map extract_delta.py factors into AdapterMatrix convention: y += alpha * b(a(x)).
                entry.a = std::move(pair.right); // [rank, in_dim]
                entry.b = std::move(pair.left);  // [out_dim, rank]
                plan.lowrank_deltas.push_back(std::move(entry));
            }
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

// Exact host reference for batched module-output projection:
//   y'[row, i] = y[row, i] - lambda * r[i] * dot(r, y[row])
// Equivalent to applying the rank-1 weight edit W' = W - lambda * r * r^T * W:
//   W'x = (W - lambda * r * r^T * W)x = y - lambda * r * (r . y).
// Accumulates dot products in FP64 for tight accuracy.
// When lambda == 0.0f (or dims/pointers are empty/null), returns immediately
// leaving y bitwise identical.
inline void apply_module_output_proj_host(
    float* y,
    unsigned rows,
    unsigned out_dim,
    const float* r,
    float lambda) noexcept
{
    if (lambda == 0.0f || rows == 0U || out_dim == 0U || y == nullptr || r == nullptr) {
        return;
    }
    const double lambda_d = static_cast<double>(lambda);
    for (unsigned row = 0U; row < rows; ++row) {
        float* y_row = y + static_cast<std::size_t>(row) * static_cast<std::size_t>(out_dim);
        double dot = 0.0;
        for (unsigned i = 0U; i < out_dim; ++i) {
            dot += static_cast<double>(r[i]) * static_cast<double>(y_row[i]);
        }
        const double coeff = lambda_d * dot;
        for (unsigned i = 0U; i < out_dim; ++i) {
            y_row[i] = static_cast<float>(static_cast<double>(y_row[i]) - coeff * static_cast<double>(r[i]));
        }
    }
}

// Exact host reference for Mode B low-rank delta injection:
//   y[row, o] += alpha * sum_k B[o, k] * (sum_i A[k, i] * x[row, i])
// where A is row-major [rank, in_dim] and B is row-major [out_dim, rank].
// Accumulates in FP64 for tight accuracy.
// When alpha == 0.0f (or dims/pointers are empty/null), returns immediately with
// zero heap allocation and leaves y bitwise identical.
inline void apply_lowrank_delta_host(
    float* y,
    unsigned rows,
    unsigned out_dim,
    const float* x,
    unsigned in_dim,
    const float* a,
    const float* b,
    unsigned rank,
    float alpha)
{
    if (alpha == 0.0f || rows == 0U || out_dim == 0U || in_dim == 0U || rank == 0U ||
        y == nullptr || x == nullptr || a == nullptr || b == nullptr) {
        return;
    }

    constexpr unsigned kStackRankCap = 64U;
    double z_stack[kStackRankCap];
    std::vector<double> z_heap;
    double* z = z_stack;
    if (rank > kStackRankCap) {
        z_heap.resize(rank);
        z = z_heap.data();
    }

    const double alpha_d = static_cast<double>(alpha);
    for (unsigned row = 0U; row < rows; ++row) {
        const float* x_row = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);
        float* y_row = y + static_cast<std::size_t>(row) * static_cast<std::size_t>(out_dim);

        for (unsigned k = 0U; k < rank; ++k) {
            const float* a_row = a + static_cast<std::size_t>(k) * static_cast<std::size_t>(in_dim);
            double acc = 0.0;
            for (unsigned i = 0U; i < in_dim; ++i) {
                acc += static_cast<double>(a_row[i]) * static_cast<double>(x_row[i]);
            }
            z[k] = acc;
        }

        for (unsigned o = 0U; o < out_dim; ++o) {
            const float* b_row = b + static_cast<std::size_t>(o) * static_cast<std::size_t>(rank);
            double acc = 0.0;
            for (unsigned k = 0U; k < rank; ++k) {
                acc += static_cast<double>(b_row[k]) * z[k];
            }
            y_row[o] = static_cast<float>(static_cast<double>(y_row[o]) + alpha_d * acc);
        }
    }
}

inline void apply_lowrank_delta_host(
    float* y,
    unsigned rows,
    const float* x,
    const SteeringLowRankDelta& delta,
    float alpha)
{
    if (alpha == 0.0f || rows == 0U || y == nullptr || x == nullptr) {
        return;
    }
    apply_lowrank_delta_host(
        y,
        rows,
        delta.out_dim,
        x,
        delta.in_dim,
        delta.a.w.data(),
        delta.b.w.data(),
        delta.rank,
        alpha);
}

} // namespace strix::serve
