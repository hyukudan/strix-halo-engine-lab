#pragma once

#include "strix/dist/cooperative_decode.hpp"
#include "strix/pair/expert_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace strix::dist::coop {

// Replicated banks: keep repeated experts on one rank for the whole window.
// Each Job retains the original flat slot, even when the compute order changes.
// Use run_expert_step with this plan for sharded input and native slot return.
inline auto slot_plan(unsigned experts, unsigned top_k, std::span<const unsigned> ids, Peer peer) {
    namespace ep = pair::experts;
    if (!top_k || ids.empty() || ids.size() % top_k || ids.size() / top_k > max_rows || top_k > experts)
        throw std::invalid_argument("invalid cooperative route window");
    ep::ExpertPartition partition;
    partition.owner.resize(experts);
    if (peer == Peer::idle) {
        const auto bank = ep::Residency::from_bounds({0U, experts / 2U, experts});
        std::vector<unsigned> all(experts);
        std::iota(all.begin(), all.end(), 0U);
        const auto owners = ep::assign_slots_dual(bank, ep::Replicas::of(experts, all), ids, top_k);
        for (std::size_t i = 0; i < ids.size(); ++i) partition.owner[ids[i]] = owners[i];
    }
    const std::vector<unsigned> owner(ids.size() / top_k, 0U);
    return ep::dispatch_experts(partition, ids, top_k, owner);
}

// R1 on fully replicated banks. Keep slot identity through the sort and
// split only after establishing the incumbent expert-major order. No bank
// census or heap allocation on this per-visit path.
template<std::size_t K>
struct GroupedSlots {
    static_assert(K > 0 && K % 2 == 0);
    std::array<std::array<unsigned, K / 2>, 2> banks{};
    std::array<unsigned, K> order{};
    std::array<float, K> scales{};
};

template<std::size_t K>
[[nodiscard]] GroupedSlots<K> grouped_slots(unsigned experts, const std::array<unsigned, K>& ids,
                                           const std::array<float, K>& weights) {
    std::array<unsigned, K> slots{};
    std::iota(slots.begin(), slots.end(), 0U);
    std::sort(slots.begin(), slots.end(), [&](unsigned a, unsigned b) { return ids[a] < ids[b]; });
    GroupedSlots<K> layout;
    for (std::size_t i = 0; i < K; ++i) {
        const auto slot = slots[i];
        if (ids[slot] >= experts || (i && ids[slot] == ids[slots[i - 1]]) || !std::isfinite(weights[slot]))
            throw std::invalid_argument("invalid grouped expert slot");
        // Interleave to distribute the expert-id range across both banks.
        const auto rank = i % 2U;
        const auto row = i / 2U;
        const auto index = rank * (K / 2U) + row;
        layout.banks[rank][row] = ids[slot];
        layout.order[i] = static_cast<unsigned>(index);
        layout.scales[index] = weights[slot];
    }
    return layout;
}

} // namespace strix::dist::coop
