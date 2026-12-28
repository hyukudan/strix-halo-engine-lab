#pragma once
#include "strix/attn/dsa_mqa_traits.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>

namespace strix::attn {
// Causal prefix, newest row last. FP32 before cache quantization.
struct MqaHistory {
    using Vec = std::vector<float>;
    struct Entry {
        Vec k, v, index;
    };
    std::vector<Entry> rows;
    Vec step(DsaMqaTraits g, const Vec &q, Entry row, const Vec &iq, const Vec &weights) {
        const std::size_t d = g.head_dim, m = g.index_dim;
        if (!g.valid() || q.size() != g.n_heads * d || row.k.size() != d || row.v.size() != d ||
            row.index.size() != m || iq.size() != g.index_heads * m || weights.size() != g.index_heads)
            throw std::invalid_argument("MQA projection geometry");
        rows.push_back(std::move(row));
        std::vector<std::size_t> ids(rows.size());
        std::iota(ids.begin(), ids.end(), 0U);
        Vec scores(rows.size());
        for (auto i : ids) {
            auto &r = rows[i];
            if (r.index.size() != m || r.k.size() != d || r.v.size() != d)
                throw std::invalid_argument("MQA history");
            for (std::size_t h = 0; h < weights.size(); ++h) {
                auto p = iq.data() + h * m;
                scores[i] += weights[h] * std::max(0.f, std::inner_product(p, p + m, r.index.begin(), 0.f));
            }
        }
        if (ids.size() > g.topk) {
            std::partial_sort(ids.begin(), ids.begin() + g.topk, ids.end(), [&](auto a, auto b) {
                return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
            });
            ids.resize(g.topk);
        }
        Vec out(q.size());
        for (std::size_t h = 0; h < g.n_heads; ++h) {
            auto p = q.data() + h * d;
            float peak = -INFINITY, total = 0;
            for (auto i : ids) {
                scores[i] = std::inner_product(p, p + d, rows[i].k.begin(), 0.f) / std::sqrt(float(d));
                peak = std::max(peak, scores[i]);
            }
            for (auto i : ids)
                total += scores[i] = std::exp(scores[i] - peak);
            for (auto i : ids)
                for (std::size_t j = 0; j < d; ++j)
                    out[h * d + j] += scores[i] / total * rows[i].v[j];
        }
        return out;
    }
};
} // namespace strix::attn
