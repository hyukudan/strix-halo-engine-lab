#pragma once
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
