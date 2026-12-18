#pragma once
#include "strix/attn/gdp_linear_attention.hpp"
#include "strix/attn/group_pool.hpp"
#include "strix/attn/selected_mqa_reference.hpp"
#include "strix/moe/planar_experts.hpp"
#include "strix/weight/reference_checkpoint.hpp"
#include <map>

namespace strix::nemochonk {
using Vec = std::vector<float>;
using Row = std::span<const float>;
constexpr unsigned D = 5632;
constexpr moe::latent::Contract contract{D, 1536, 7168, 512, 10, 3.16f, 1e-5f, 16};
constexpr std::size_t block_bytes = std::size_t(7168) * 1536 / 32 * 34 * 512;

struct Reference {
    weight::ReferenceCheckpoint w;
    attn::gdp::State state{{40, 128, 64, 4, 3, -20, 1e-5f, true}};
    attn::MqaHistory history;
    explicit Reference(const std::string &index) : w(index) {}
    Vec linear(const std::string &key, Row x, unsigned rows) const {
        return moe::latent::project(w.dense(key + ".weight", {rows, x.size()}), x, rows);
    }
    Vec norm(const std::string &key, Vec x, bool centered = false) const {
        auto gain = w.dense(key + ".weight", {x.size()});
        Vec bias(x.size());
        if (centered) {
            bias = w.dense(key + ".bias", {x.size()});
            float mean = std::accumulate(x.begin(), x.end(), 0.f) / float(x.size());
            for (auto &a : x)
                a -= mean;
        }
        float inv =
            attn::group_pool::rms_inv(x.data(), static_cast<unsigned>(x.size()), centered ? 1e-6f : 1e-5f);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = x[i] * inv * gain[i] + bias[i];
        return x;
    }
    Vec read(const std::string &key, const Vec &lanes) const {
        auto logits = w.dense(key + ".read_logit", {3});
        return attn::wide_read(lanes, logits);
    }
    void write(const std::string &key, Vec &lanes, const Vec &y) const {
        attn::wide_residual(lanes, w.dense(key + ".reader.read_logit", {3}),
                            w.dense(key + ".writer.write_logit", {3}),
                            w.dense(key + ".writer.discount.retention_logit", {3}), y, .1f);
    }
    // Head-major K/V reflection axis. One causal update per token.
    Vec layer0(unsigned id) {
        auto e = w.embedding("tok_embeddings.weight", 262144, D, id);
        Vec lanes;
        for (int i = 0; i < 3; ++i)
            lanes.insert(lanes.end(), e.begin(), e.end());
        gdp_layer("layers.0.", lanes, state,
                  [this](const std::string &k, Row x, unsigned n) { return linear(k, x, n); });
        return lanes;
    }
    template <class State, class Project>
    void gdp_layer(const std::string &prefix, Vec &lanes, State &recurrent, Project project_row) const {
        std::string a = prefix + "attention";
        auto x = norm(a + "_norm", read(a + "_connection.reader", lanes));
        a += ".";
        Vec qkv(40 * 704), kernel(qkv.size() * 4);
        unsigned offset = 0;
        for (auto [name, width] : {std::pair{"q", 128U}, {"k", 384U}, {"v", 192U}}) {
            auto y = project_row(a + "w" + name, x, 40 * width);
            auto taps = w.dense(a + name + "_conv1d.weight", {40 * width, 4});
            for (unsigned h = 0; h < 40; ++h) {
                auto dst = h * 704 + offset;
                std::copy_n(y.data() + h * width, width, qkv.data() + dst);
                std::copy_n(taps.data() + h * width * 4, width * 4, kernel.data() + dst * 4);
            }
            offset += width;
        }
        auto y =
            recurrent.step(qkv, kernel, project_row(a + "w_beta", x, 120), project_row(a + "w_decay", x, 40),
                           w.dense(a + "decay.A_log", {40}), w.dense(a + "decay.dt_bias", {40}),
                           project_row(a + "wo_gate", x, 2560), w.dense(a + "o_norm.weight", {2560}));
        write(prefix + "attention_connection", lanes, project_row(a + "wo", y, D));
    }
    // Standalone first DSA/MoE block, with caller-provided residual streams.
    Vec layer5(Vec lanes, moe::latent::Bytes packed) {
        std::string p = "layers.5.", a = p + "attention.", i = a + "indexer.";
        auto shortcut = norm(p + "shortcut_moe_pre_norm", read(p + "shortcut_moe_reader", lanes));
        auto x = norm(p + "attention_norm", read(p + "attention_connection.reader", lanes));
        auto y = history.step({32, 1, 256, 8, 128, 2048, true, false, false}, linear(a + "wq", x, 8192),
                              {linear(a + "wk", x, 256), linear(a + "wv", x, 256),
                               norm(i + "k_norm", linear(i + "wk", x, 128), true)},
                              linear(i + "wq_b", norm(i + "q_input_norm", x, true), 1024),
                              linear(i + "weights_proj", x, 8));
        write(p + "attention_connection", lanes, linear(a + "wo", y, D));
        x = norm(p + "ffn_norm", read(p + "ffn_connection.reader", lanes));
        auto experts = moe::latent::planar_experts(contract, packed);
        auto z = moe::latent::forward(contract,
                                      {w.dense(p + "gate.weight", {512, D}),
                                       w.dense(p + "router_biases", {512}, "F32"),
                                       w.dense(p + "routed_expert_down_proj.weight", {1536, D}),
                                       w.dense(p + "routed_expert_norm.weight", {1536}),
                                       w.dense(p + "routed_expert_up_proj.weight", {D, 1536}),
                                       w.dense(p + "shared_experts.w1.weight", {7168, D}),
                                       w.dense(p + "shared_experts.w2.weight", {D, 7168}), experts},
                                      x, shortcut);
        write(p + "ffn_connection", lanes, z);
        return lanes;
    }
    struct Draft {
        Vec fusion, norm, embedding_norm, hidden_norm;
        std::map<std::string, weight::Slice> layer;
        static constexpr unsigned depth = 3;
    };
    Draft load_mtp() const {
        Draft draft{w.dense("mtp_linear.weight", {D, 2 * D}),
                    w.dense("mtp_norm.weight", {D}),
                    w.dense("mtp_norm_e.weight", {D}),
                    w.dense("mtp_norm_h.weight", {D}),
                    {}};
        auto bind = [&](const std::string &key, weight::ReferenceCheckpoint::Shape shape,
                        std::string_view type = "BF16") {
            draft.layer.emplace(key, w.require("mtp_layers.0." + key, shape, type).payload);
        };
        for (auto [key, n] : {std::pair{"attention.wq", 8192U},
                              {"attention.wk", 256U},
                              {"attention.wv", 256U},
                              {"attention.indexer.wq_b", 1024U},
                              {"attention.indexer.wk", 128U},
                              {"attention.indexer.weights_proj", 8U},
                              {"gate", 512U},
                              {"routed_expert_down_proj", 1536U},
                              {"shared_experts.w1", 7168U}})
            bind(std::string(key) + ".weight", {n, D});
        bind("attention.wo.weight", {D, 8192});
        bind("shared_experts.w2.weight", {D, 7168});
        bind("routed_expert_up_proj.weight", {D, 1536});
        bind("routed_expert_norm.weight", {1536});
        bind("router_biases", {512}, "F32");
        for (auto key : {"attention_norm.weight", "ffn_norm.weight", "attention.indexer.q_input_norm.weight",
                         "attention.indexer.q_input_norm.bias"})
            bind(key, {D});
        for (auto key : {"attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias"})
            bind(key, {128});
        for (unsigned e = 0; e < 512; ++e) {
            auto p = "experts." + std::to_string(e) + ".";
            bind(p + "w1.weight", {7168, 768}, "U8");
            bind(p + "w1.weight_scale", {7168, 48}, "U8");
            bind(p + "w2.weight", {1536, 3584}, "U8");
            bind(p + "w2.weight_scale", {1536, 224}, "U8");
        }
        return draft;
    }
};
} // namespace strix::nemochonk
