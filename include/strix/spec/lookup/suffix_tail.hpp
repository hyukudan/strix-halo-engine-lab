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
    unsigned wide_single_match = 12;
};

namespace detail {
// The caller admits the neural chain first. A miss, a price cliff or an
// exhausted budget can only suppress new rows, never censor a neural draw.
// The index contains committed history through the anchor, excluding chain.
template<class Draft>
[[nodiscard]] unsigned scan_suffix_tail(const DualSam& sam, std::vector<Draft>& chain,
                                          const SuffixTailPolicy& policy,
                                          double* best_rate) {
    static_assert(std::is_same_v<Draft, TokenDraft> || std::is_same_v<Draft, std::uint32_t>);
    auto cap = policy.max_total_rows;
    if (!policy.top_k || (chain.empty() && (!best_rate || std::is_same_v<Draft, TokenDraft>)) || policy.cost.empty() ||
        !(policy.survival > 0 && policy.survival <= 1 && policy.prior > 0 && policy.prior <= 1 &&
          policy.expected >= 1 && std::isfinite(policy.expected))) return 0;
    if (policy.route_budget) cap = std::min(cap, policy.route_budget / policy.top_k);
    cap = static_cast<unsigned>(std::min<std::size_t>(cap, policy.cost.size() - 1));
    if (chain.size() >= cap || !policy.max_tail) return 0;
    auto rows = static_cast<unsigned>(chain.size()) + 1U;
    if (rows >= cap) return 0;
    const auto limit = std::min({cap - rows, policy.max_tail, kSamMaxDraft});
    std::array<std::uint32_t, 32> prefix_stack{};
    std::vector<std::uint32_t> prefix_heap;
    std::span<const std::uint32_t> prefix;
    if constexpr (std::is_same_v<Draft, std::uint32_t>) {
        prefix = std::span<const std::uint32_t>(chain);
    } else if (chain.size() <= prefix_stack.size()) {
        for (std::size_t i = 0; i < chain.size(); ++i) prefix_stack[i] = chain[i].token;
        prefix = std::span<const std::uint32_t>(prefix_stack.data(), chain.size());
    } else {
        prefix_heap.reserve(chain.size());
        for (const auto& draft : chain) prefix_heap.push_back(draft.token);
        prefix = prefix_heap;
    }
    DualSam::ProbeState probe{};
    const auto copy = sam.begin_probe(limit, prefix, probe);
    if (!copy.count || !copy.hit_count || copy.match_len < policy.min_match) return 0;

    double survival = policy.survival, expected = policy.expected;
    const bool wide = (copy.match_len >= policy.wide_match && copy.hit_count >= 2) ||
                      copy.match_len >= policy.wide_single_match;
    unsigned added = 0, selected = 0;
    for (auto token : copy.ids()) {
        // In the winning index each occurrence of anchor + copied prefix
        // maps to one anchor occurrence. Losing even one vote (including
        // truncation at the index boundary) forbids a wide continuation.
        // Advance (gen, stat) cursors incrementally in O(1)/token (bit-identical to sam.propose(1, extra)).
        const auto next = sam.advance_probe(probe, token);
        const auto votes = next.source == copy.source && next.match_len == copy.match_len + added + 1U
                         ? next.hit_count : 0U;
        if (added && votes != copy.hit_count) break;
        // The selected occurrence witnesses the first successor even if
        // that successor itself is terminal and hence absent from the SAM.
        const double confidence = static_cast<double>(std::max(1U, votes)) / copy.hit_count;
        const double gain = survival * policy.prior * confidence;
        const double current = policy.cost[rows], following = policy.cost[rows + 1];
        if (!(current > 0 && following > 0 && std::isfinite(current) && std::isfinite(following) &&
              (best_rate || gain > expected * (following - current) / current))) break;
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
        // Packed prices can dip after a costly intermediate row. In greedy
        // search score each supported endpoint against the incumbent.
        if (best_rate && expected / following > *best_rate) {
            *best_rate = expected / following;
            selected = added;
        }
        if (!wide || votes != copy.hit_count) break;
    }
    if (best_rate) {
        chain.erase(chain.end() - (added - selected), chain.end());
        return selected;
    }
    return added;
}

} // namespace detail

template<class Draft>
[[nodiscard]] unsigned append_suffix_tail(const DualSam& sam, std::vector<Draft>& chain,
                                          const SuffixTailPolicy& policy) {
    return detail::scan_suffix_tail(sam, chain, policy, nullptr);
}

// Greedy only. Compare a continuation and an independent copy against
// the admitted neural window. Ties preserve the earlier proposal.
inline unsigned greedy_suffix_window(const DualSam& sam, std::vector<std::uint32_t>& chain,
                                     SuffixTailPolicy policy) {
    const auto rows = chain.size() + 1;
    if (rows > policy.max_total_rows || rows >= policy.cost.size() ||
        !(policy.cost[rows] > 0 && std::isfinite(policy.cost[rows]))) return 0;
    double rate = policy.expected / policy.cost[rows];
    const auto tail = detail::scan_suffix_tail(sam, chain, policy, &rate);
    if (rows == 1) return tail;
    std::vector<std::uint32_t> independent;
    policy.expected = policy.survival = 1.;
    const auto copied = detail::scan_suffix_tail(sam, independent, policy, &rate);
    if (!copied) return tail;
    chain.swap(independent);
    return copied;
}

struct DepthSurvival {
    static constexpr std::array depths{4U, 8U, 12U, 15U};
    std::array<std::uint64_t, depths.size()> proposed{}, survived{};

    void observe(unsigned drafts, unsigned accepted) {
        for (std::size_t i = 0; i < depths.size(); ++i) {
            proposed[i] += drafts >= depths[i];
            survived[i] += accepted >= depths[i];
        }
    }
};

inline unsigned accepted_suffix_rows(unsigned neural, unsigned suffix, unsigned accepted) {
    return accepted > neural ? std::min(suffix, accepted - neural) : 0U;
}

} // namespace strix::spec
