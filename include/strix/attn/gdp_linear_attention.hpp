#pragma once
#include "strix/attn/checked_size.hpp"
#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>
namespace strix::attn {
namespace gdp {
using Row = std::span<const float>;
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
struct Geometry {
    unsigned heads, key, value, taps, reflections;
    float decay_floor, eps;
    bool separate_reflections = false;
    float qk_eps = 1e-6f;
};
enum class StateDtype { fp32, bf16, fp16 };
struct Capabilities {
    unsigned heads, key, value, taps, reflections, width_multiple;
    bool separate_reflections;
    StateDtype state_dtype;
    std::size_t workspace_limit;
};
struct Plan {
    std::string_view refusal{};
    std::size_t channels_per_head{}, recurrent_bytes{}, history_bytes{}, workspace_bytes{};
    constexpr bool supported() const { return refusal.empty(); }
};

constexpr bool valid_geometry(Geometry g) {
    return g.heads && g.key && g.value && g.taps && g.reflections && g.eps > 0 &&
           g.qk_eps > 0 && g.decay_floor <= 0;
}

// Per sequence and layer, [head,value,key] memory plus oldest-first
// channel-major FP32 history. StateDtype applies only to recurrent memory.
constexpr Plan state_sizes(Geometry g, StateDtype dtype) {
    if (!valid_geometry(g))
        return {"invalid GDP geometry"};
    if (dtype != StateDtype::fp32 && dtype != StateDtype::bf16 && dtype != StateDtype::fp16)
        return {"unknown recurrent state dtype"};
    std::size_t width = g.key, memory = g.heads, history = g.heads;
    if (!detail::add(width, g.value) ||
        !detail::multiply(width, g.separate_reflections ? g.reflections : 1U) ||
        !detail::add(width, g.key) || !detail::multiply(memory, g.key) ||
        !detail::multiply(memory, g.value) ||
        !detail::multiply(memory, dtype == StateDtype::fp32 ? 4U : 2U) ||
        !detail::multiply(history, width) || !detail::multiply(history, g.taps) ||
        !detail::multiply(history, sizeof(float)))
        return {"GDP state size overflow"};
    auto total = memory;
    if (!detail::add(total, history))
        return {"GDP workspace overflow"};
    return {{}, width, memory, history, total};
}

constexpr Plan plan(Geometry g, StateDtype dtype, const Capabilities &cap) {
    const auto sizes = state_sizes(g, dtype);
    if (!sizes.supported())
        return sizes;
    if (!cap.width_multiple || g.key % cap.width_multiple || g.value % cap.width_multiple)
        return {"unaligned GDP width"};
    if (g.heads != cap.heads || g.key != cap.key || g.value != cap.value || g.taps != cap.taps ||
        g.reflections != cap.reflections || g.separate_reflections != cap.separate_reflections)
        return {"unsupported GDP dimensions or reflection layout"};
    if (dtype != cap.state_dtype)
        return {"unsupported recurrent state dtype"};
    if (sizes.workspace_bytes > cap.workspace_limit)
        return {"GDP workspace limit exceeded"};
    return sizes;
}

// One state per layer and sequence. Convolution history is channel-major, oldest first.
class State {
    Geometry g;
    std::vector<float> memory, history;

  public:
    explicit State(Geometry dims) : g(dims) {
        const auto sizes = state_sizes(g, StateDtype::fp32);
        if (!sizes.supported()) {
            if (!valid_geometry(g))
                throw std::invalid_argument("GDP geometry");
            throw std::length_error("GDP state size");
        }
        if (sizes.recurrent_bytes / sizeof(float) > memory.max_size() ||
            sizes.history_bytes / sizeof(float) > history.max_size())
            throw std::length_error("GDP state size");
        memory.resize(sizes.recurrent_bytes / sizeof(float));
        history.resize(sizes.history_bytes / sizeof(float));
    }
    Row recurrent() const { return memory; }
    // Projected Q,K,V per head, depthwise kernel per channel. Draft convention:
    // per head [Q, K..., V...], optional distinct K/V and per-head norm gains.
    std::vector<float> step(Row qkv, Row kernel, Row beta, Row decay, Row a_log, Row dt_bias, Row gate,
                            Row norm) {
        const std::size_t k = g.key, v = g.value, h = g.heads, t = g.taps, width = history.size() / h / t;
        const auto copies = g.separate_reflections ? g.reflections : 1U;
        if (qkv.size() != h * width || kernel.size() != history.size() || beta.size() != h * g.reflections ||
            decay.size() != h || a_log.size() != h || dt_bias.size() != h || gate.size() != h * v ||
            norm.size() != (g.separate_reflections ? h * v : v))
            throw std::invalid_argument("GDP operands");
        std::vector<float> x(qkv.size()), out(h * v);
        for (std::size_t c = 0; c < x.size(); ++c) {
            auto p = history.data() + c * t;
            std::move(p + 1, p + t, p);
            p[t - 1] = qkv[c];
            for (std::size_t j = 0; j < t; ++j)
                x[c] += p[j] * kernel[c * t + j];
            x[c] = silu(x[c]);
        }
        for (std::size_t b = 0; b < h; ++b) {
            auto q = x.data() + b * width;
            for (std::size_t a = 0; a <= copies; ++a) {
                auto row = q + a * k;
                float ss = g.qk_eps;
                for (std::size_t i = 0; i < k; ++i)
                    ss += row[i] * row[i];
                for (std::size_t i = 0; i < k; ++i)
                    row[i] /= std::sqrt(ss);
            }
            float dt = decay[b] + dt_bias[b];
            float softplus = std::max(dt, 0.f) + std::log1p(std::exp(-std::abs(dt)));
            float retain = std::exp(std::max(g.decay_floor, -std::exp(a_log[b]) * softplus));
            float ss = 0;
            for (std::size_t j = 0; j < v; ++j) {
                auto s = memory.data() + (b * v + j) * k;
                for (std::size_t i = 0; i < k; ++i)
                    s[i] *= retain;
                for (unsigned r = 0; r < g.reflections; ++r) {
                    auto a = g.separate_reflections ? r : 0U;
                    auto key = q + (1 + a) * k;
                    float delta = q[(1 + copies) * k + a * v + j];
                    for (std::size_t i = 0; i < k; ++i)
                        delta -= key[i] * s[i];
                    delta *= sigmoid(beta[b * g.reflections + r]);
                    for (std::size_t i = 0; i < k; ++i)
                        s[i] += key[i] * delta;
                }
                auto &y = out[b * v + j];
                for (std::size_t i = 0; i < k; ++i)
                    y += q[i] * s[i];
                y *= silu(gate[b * v + j]) / std::sqrt(static_cast<float>(k));
                ss += y * y;
            }
            for (std::size_t j = 0; j < v; ++j)
                out[b * v + j] *= norm[g.separate_reflections ? b * v + j : j] /
                                  std::sqrt(ss / static_cast<float>(v) + g.eps);
        }
        return out;
    }
};
} // namespace gdp
inline std::vector<float> wide_read(gdp::Row lanes, gdp::Row read) {
    if (read.empty() || lanes.empty() || lanes.size() % read.size())
        throw std::invalid_argument("residual read geometry");
    std::vector<float> result(lanes.size() / read.size());
    for (std::size_t i = 0; i < read.size(); ++i) {
        float weight = gdp::sigmoid(read[i]);
        for (std::size_t j = 0; j < result.size(); ++j)
            result[j] += weight * lanes[i * result.size() + j];
    }
    return result;
}
// Independent sigmoid reads and bounded-forget sigmoid write, lane-major FP32 reference.
inline std::vector<float> wide_residual(std::span<float> lanes, gdp::Row read, gdp::Row write,
                                        gdp::Row retention, gdp::Row update, float max_forget) {
    const auto n = read.size();
    if (!n || update.empty() || lanes.size() != n * update.size() || write.size() != n ||
        retention.size() != n || !(max_forget >= 0 && max_forget <= 1))
        throw std::invalid_argument("residual geometry");
    auto result = wide_read(lanes, read);
    for (std::size_t i = 0; i < n; ++i) {
        float retain = 1 - max_forget * gdp::sigmoid(-retention[i]);
        float gain = 2 * gdp::sigmoid(write[i]);
        for (std::size_t j = 0; j < update.size(); ++j) {
            auto &x = lanes[i * update.size() + j];
            x = retain * x + gain * update[j];
        }
    }
    return result;
}
} // namespace strix::attn
