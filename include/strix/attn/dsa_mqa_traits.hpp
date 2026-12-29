#pragma once
#include "strix/attn/checked_size.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <vector>
namespace strix::attn {
struct DsaMqaTraits {
    unsigned n_heads, n_kv_heads, head_dim, index_heads, index_dim, topk;
    bool nope, fp8_indexer, fp8_kv_cache;
    constexpr bool valid() const {
        return n_heads && n_kv_heads == 1 && head_dim && index_heads && index_dim && topk && nope;
    }
};
// One compiled MQA specialization. The binding supplies the effective device
// limits. A zero cache end selects the general selector for all sparse rows.
struct DsaCapabilities {
    DsaMqaTraits shape;
    unsigned dim_multiple, key_alignment, cached_end;
    std::size_t score_budget;
    float index_scale;
};
struct DsaPlan {
    std::string_view refusal{};
    std::size_t workspace_bytes{}; // FP32 score chunk only, excludes output indices
    unsigned chunk_rows{}, dense_rows{}, cached_rows{}, general_rows{};
    constexpr bool supported() const { return refusal.empty(); }
};

// Contiguous index keys, zero-based query positions [base, base + rows).
// key_alignment is the guaranteed byte alignment of the first key.
constexpr DsaPlan plan_dsa(DsaMqaTraits g, const DsaCapabilities &cap, unsigned base, unsigned rows,
                           unsigned ld, unsigned key_alignment, float index_scale) {
    if (!g.valid())
        return {"requires nonzero NoPE MQA geometry and one KV head"};
    if (!rows || base > ld || rows > ld - base)
        return {"invalid score window"};
    if (!cap.dim_multiple || g.head_dim % cap.dim_multiple || g.index_dim % cap.dim_multiple)
        return {"unaligned head width"};
    if (!cap.key_alignment || !key_alignment || key_alignment % cap.key_alignment ||
        (g.fp8_indexer && g.index_dim % cap.key_alignment))
        return {"unaligned index keys"};
    const auto &s = cap.shape;
    if (g.n_heads != s.n_heads || g.n_kv_heads != s.n_kv_heads || g.head_dim != s.head_dim ||
        g.index_heads != s.index_heads || g.index_dim != s.index_dim || g.topk != s.topk)
        return {"unsupported attention or selector dimensions"};
    if (g.nope != s.nope || g.fp8_indexer != s.fp8_indexer || g.fp8_kv_cache != s.fp8_kv_cache)
        return {"unsupported attention layout or codec"};
    if (!(index_scale > 0 && index_scale <= std::numeric_limits<float>::max()) ||
        index_scale != cap.index_scale)
        return {"unsupported index scale"};

    std::size_t stride = ld;
    if (!detail::multiply(stride, sizeof(float)))
        return {"score stride overflow"};
    const auto chunk = std::min<std::size_t>(rows, cap.score_budget / stride);
    if (!chunk)
        return {"score budget below one row"};
    const unsigned dense = base < g.topk ? std::min(rows, g.topk - base) : 0;
    const unsigned sparse = base + dense;
    const unsigned cached = sparse < cap.cached_end ? std::min(rows - dense, cap.cached_end - sparse) : 0;
    // Division above bounds the product by score_budget.
    return {{}, chunk * stride, static_cast<unsigned>(chunk), dense, cached, rows - dense - cached};
}

struct IndexerSharing {
    static constexpr auto inactive = std::string_view::npos;
    std::vector<std::size_t> owner;
    std::size_t full{}, shared{};
    // Only active consumers inherit the most recent full index. Other off slots have no owner.
    static IndexerSharing parse(std::string_view csv, std::string_view consumers, char active = 'E') {
        IndexerSharing result;
        auto anchor = inactive;
        for (std::size_t i = 0; i < consumers.size(); ++i) {
            auto sep = csv.find(',');
            auto word = csv.substr(0, sep);
            if ((sep == inactive) != (i + 1 == consumers.size()) || (word != "off" && word != "full"))
                throw std::invalid_argument("invalid sharing ledger");
            if (word == "full") {
                if (consumers[i] != active)
                    throw std::invalid_argument("inactive index anchor");
                anchor = i;
                ++result.full;
            } else if (consumers[i] == active) {
                if (anchor == inactive)
                    throw std::invalid_argument("missing index anchor");
                ++result.shared;
            }
            result.owner.push_back(consumers[i] == active ? anchor : inactive);
            if (sep != inactive)
                csv.remove_prefix(sep + 1);
        }
        if (consumers.empty())
            throw std::invalid_argument("empty ledger");
        return result;
    }
};
} // namespace strix::attn
