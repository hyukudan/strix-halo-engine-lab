#pragma once

#include "strix/weight/tensor_rank.hpp"

#include <stdexcept>
#include <string>

namespace strix::models::nemochonk::nano_dsa {

template<class Config>
bool skip_indexer(const Config &cfg, unsigned ctx, bool force_append = false) {
    if (!ctx || !cfg.hidden || cfg.idx_heads != 4 || cfg.idx_dim != 128 || cfg.idx_top_k != 2048)
        throw std::invalid_argument("Nano DSA requires positive capacity and hidden size, 4x128, top-2048");
    // Reserve K from position zero whenever the session can become sparse.
    return ctx <= cfg.idx_top_k && !force_append;
}

struct Binding {
    std::string attn_q, attn_k, proj;
    const float *q_norm, *q_bias, *k_norm, *k_bias;

    // Reuse the runner's LayerNorm and projection dispatch. K is normalized
    // and appended separately, including during dense prefix processing.
    template<class Norm, class Project>
    void prepare(const float *xa, float *xq, float *q, float *weights,
                 Norm normalize, Project project) const {
        normalize(xa, xq, q_norm, q_bias);
        project(attn_q, xq, q, 512U);
        project(proj, xa, weights, 4U);
    }
};

// Resolve once per resident MQA layer. GGUF dimensions are input-first.
template<class Store, class Config>
Binding bind(const Store &store, const std::string &prefix, const Config &cfg) {
    (void)skip_indexer(cfg, 1);
    const auto name = prefix + "indexer.";
    const auto check = [&](const std::string &key, unsigned width, unsigned height) {
        const auto &t = store.req(key);
        if (!t.info || !t.dev || !t.dev->p ||
            !strix::weight::rank_at_most(t.info->dims, height ? 2U : 1U) ||
            t.info->dims[0] != width || (height && t.info->dims[1] != height))
            throw std::invalid_argument("Nano DSA invalid tensor " + key);
        return key;
    };
    const auto norm = [&](const char *suffix, unsigned width) {
        return store.f32(check(name + suffix, width, 0));
    };
    const auto query = name + (store.map.count(name + "attn_q.weight") ? "attn_q.weight" : "attn_q_b.weight");
    return {check(query, cfg.hidden, 512), check(name + "attn_k.weight", cfg.hidden, 128),
            check(name + "proj.weight", cfg.hidden, 4),
            norm("q_norm.weight", cfg.hidden), norm("q_norm.bias", cfg.hidden),
            norm("k_norm.weight", 128), norm("k_norm.bias", 128)};
}
} // namespace strix::models::nemochonk::nano_dsa
