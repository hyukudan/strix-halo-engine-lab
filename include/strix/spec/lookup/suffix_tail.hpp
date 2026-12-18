#pragma once

#include "strix/spec/suffix_automaton.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

namespace strix::spec {

struct SuffixTailPolicy {
    // Total costs indexed by verify rows, including the anchor. Index zero is unused.
    std::span<const double> cost;
    double survival = 1.;       // probability of reaching the end of the neural prefix
    double expected = 1.;       // expected output tokens including correction or bonus
    double prior = 1.;          // conditional copy acceptance before frequency evidence
    unsigned max_total_rows = 0;
    unsigned top_k = 1;
    unsigned route_budget = 0;  // zero disables the additional routed-row limit
    unsigned min_match = 4;
    unsigned wide_match = 8;
    unsigned max_tail = kSamMaxDraft;
};

// The caller admits the neural chain first. A miss, a price cliff or an
// exhausted budget can only suppress new rows, never censor a neural draw.
// The index contains committed history through the anchor, excluding chain.
template<class Draft>
[[nodiscard]] unsigned append_suffix_tail(const DualSam& sam, std::vector<Draft>& chain,
                                          const SuffixTailPolicy& policy) {
    static_assert(std::is_same_v<Draft, TokenDraft> || std::is_same_v<Draft, std::uint32_t>);
    auto cap = policy.max_total_rows;
    if (!policy.top_k || chain.empty() || policy.cost.empty() ||
        !(policy.survival > 0 && policy.survival <= 1 && policy.prior > 0 && policy.prior <= 1 &&
          policy.expected >= 1 && std::isfinite(policy.expected))) return 0;
    if (policy.route_budget) cap = std::min(cap, policy.route_budget / policy.top_k);
    cap = static_cast<unsigned>(std::min<std::size_t>(cap, policy.cost.size() - 1));
    if (chain.size() >= cap || !policy.max_tail) return 0;
    auto rows = static_cast<unsigned>(chain.size()) + 1U;
    if (rows >= cap) return 0;
    const auto limit = std::min({cap - rows, policy.max_tail, kSamMaxDraft});
    std::vector<std::uint32_t> extra;
    extra.reserve(chain.size() + limit);
    for (const auto& draft : chain) {
        if constexpr (std::is_same_v<Draft, TokenDraft>) extra.push_back(draft.token);
        else extra.push_back(draft);
    }
    const auto copy = sam.propose(limit, extra);
    if (!copy.count || !copy.hit_count || copy.match_len < policy.min_match) return 0;

    double survival = policy.survival, expected = policy.expected;
    const bool wide = copy.match_len >= policy.wide_match && copy.hit_count >= 2;
    unsigned added = 0;
    for (auto token : copy.ids()) {
        extra.push_back(token);
        // In the winning index each occurrence of anchor + copied prefix
        // maps to one anchor occurrence. Losing even one vote (including
        // truncation at the index boundary) forbids a wide continuation.
        const auto next = sam.propose(1, extra);
        const auto votes = next.source == copy.source && next.match_len == copy.match_len + added + 1U
                         ? next.hit_count : 0U;
        if (added && votes != copy.hit_count) break;
        // The selected occurrence witnesses the first successor even if
        // that successor itself is terminal and hence absent from the SAM.
        const double confidence = static_cast<double>(std::max(1U, votes)) / copy.hit_count;
        const double gain = survival * policy.prior * confidence;
        const double current = policy.cost[rows], following = policy.cost[rows + 1];
        if (!(current > 0 && following > 0 && std::isfinite(current) && std::isfinite(following) &&
              gain > expected * (following - current) / current)) break;
        if constexpr (std::is_same_v<Draft, TokenDraft>) {
            chain.push_back(TokenDraft{chain.back().position + 1, token,
                make_token_distribution_from_probabilities(std::array{token}, std::array{1.}), {}});
        } else {
            chain.push_back(token);
        }
        ++added;
        ++rows;
        expected += gain;
        survival = gain;
        if (!wide || votes != copy.hit_count) break;
    }
    return added;
}

} // namespace strix::spec
