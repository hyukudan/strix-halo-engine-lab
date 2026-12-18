#pragma once

#include "strix/device/topology.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::plan {

struct RankDevice {
    std::uint64_t memory_bytes = 0;
    double memory_gbytes_ps = 0.0;
    std::uint32_t units = 0;
    bool operator==(const RankDevice&) const = default;
};
using PairDevices = std::array<RankDevice, 2>;

[[nodiscard]] inline PairDevices rank_devices(const device::Topology* topology) {
    PairDevices ranks{};
    if (topology && topology->nodes.size() == ranks.size()) {
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& node = topology->nodes[i];
            ranks[i] = {node.placement_bytes(), node.memory_gbytes_ps, node.units};
            if (node.observation.free_bytes && !ranks[i].memory_bytes)
                throw std::invalid_argument("rank split: no available device memory");
        }
    }
    return ranks;
}

[[nodiscard]] inline bool asymmetric_bandwidth(const PairDevices& ranks) {
    const auto a = ranks[0].memory_gbytes_ps;
    const auto b = ranks[1].memory_gbytes_ps;
    return std::isfinite(a) && std::isfinite(b) && a > 0.0 && b > 0.0 && a != b;
}

[[nodiscard]] constexpr bool asymmetric_capacity(const PairDevices& ranks) {
    const auto a = ranks[0].memory_bytes;
    const auto b = ranks[1].memory_bytes;
    return a != 0U && b != 0U && a != b;
}

// Both factors are 1 on the legacy path. Compute units stay descriptive: without a bandwidth
// observation for both ranks, a unit count alone cannot predict the rate of memory-bound work.
[[nodiscard]] inline std::array<double, 2> bandwidth_scale(const PairDevices& ranks) {
    if (!asymmetric_bandwidth(ranks)) return {1.0, 1.0};
    const auto a = ranks[0].memory_gbytes_ps;
    const auto b = ranks[1].memory_gbytes_ps;
    const auto fastest = std::max(a, b);
    return {a / fastest, b / fastest};
}

struct RankRange {
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
    [[nodiscard]] constexpr std::uint32_t count() const { return end - begin; }
};

[[nodiscard]] constexpr RankRange rank_range(std::uint32_t total, std::uint32_t cut, std::uint32_t rank) {
    return rank == 0U ? RankRange{0, cut} : RankRange{cut, total};
}

// For protocols and packed tensors whose layout fixes equal subdivisions.
[[nodiscard]] constexpr std::uint32_t uniform_rank_cut(std::uint32_t total, std::uint32_t ranks = 2U) {
    return total / ranks;
}

[[nodiscard]] constexpr RankRange uniform_rank_range(std::uint32_t total, std::uint32_t ranks, std::uint32_t rank) {
    const auto width = uniform_rank_cut(total, ranks);
    const auto begin = rank * width;
    return {begin, begin + width};
}

// The adapter supplies the old cut (which may account for a head, mixed layers or packing).
// On unequal ranks find the feasible cut with the shortest predicted bottleneck time. Work
// is counted in layer or expert units. Prefer the legacy cut on a time tie.
template<class Fits>
[[nodiscard]] inline std::uint32_t rank_cut(std::uint32_t total, std::uint32_t legacy_cut,
                                            const PairDevices& ranks, Fits fits) {
    if (legacy_cut == 0U || legacy_cut >= total) throw std::invalid_argument("rank split: invalid legacy cut");
    const bool uneven = asymmetric_bandwidth(ranks);
    if (!uneven && fits(legacy_cut)) return legacy_cut;
    if (ranks[0] == ranks[1]) throw std::invalid_argument("rank split: legacy cut exceeds rank capacity");

    const auto rates = bandwidth_scale(ranks);
    double best_time = std::numeric_limits<double>::infinity();
    std::uint32_t best = 0;
    const auto distance = [legacy_cut](std::uint32_t cut) {
        return cut > legacy_cut ? cut - legacy_cut : legacy_cut - cut;
    };
    for (std::uint32_t cut = 1; cut < total; ++cut) {
        if (!fits(cut)) continue;
        // Multiplying by the peer's rate ranks candidates like dividing by the local rate.
        const double time = std::max(cut * rates[1], (total - cut) * rates[0]);
        if (time < best_time || (time == best_time && distance(cut) < distance(best))) {
            best_time = time;
            best = cut;
        }
    }
    if (best == 0U) throw std::invalid_argument("rank split: no cut fits both ranks");
    return best;
}

[[nodiscard]] inline std::uint32_t rank_cut(std::uint32_t total, std::uint32_t legacy_cut,
                                            const PairDevices& ranks) {
    return rank_cut(total, legacy_cut, ranks, [](std::uint32_t) { return true; });
}

struct RankMemory {
    std::uint64_t fixed_bytes = 0;
    std::uint64_t bytes_per_expert = 0;
    std::uint64_t bytes_per_slot = 0;  // whole KV context plus any other per-slot state
};

struct RankCapacity {
    bool fits = false;
    bool known = false;
    std::uint64_t resident_experts = 0;
    std::uint64_t kv_budget_bytes = 0;  // all bytes left for slot state after resident experts
    std::uint64_t slots = 0;
};

// Admit the requested expert and slot minima before advertising capacity. An unknown capacity
// cannot advertise headroom. A zero slot or expert size describes a resource with no byte cost.
[[nodiscard]] constexpr RankCapacity rank_capacity(const RankDevice& rank, const RankMemory& demand,
                                                   std::uint32_t experts, std::uint32_t min_slots) {
    if (rank.memory_bytes == 0U) return {true, false, experts, 0, min_slots};
    if (demand.fixed_bytes > rank.memory_bytes) return {false, true};
    const auto available = rank.memory_bytes - demand.fixed_bytes;
    if (demand.bytes_per_slot != 0U && min_slots > available / demand.bytes_per_slot) return {false, true};
    const auto expert_budget = available - min_slots * demand.bytes_per_slot;
    const auto resident = demand.bytes_per_expert == 0U ? experts : expert_budget / demand.bytes_per_expert;
    if (experts > resident) return {false, true};
    const auto kv_budget = available - experts * demand.bytes_per_expert;
    const auto slots = demand.bytes_per_slot == 0U ? min_slots : kv_budget / demand.bytes_per_slot;
    return {true, true, resident, kv_budget, slots};
}

struct LayerMemory {
    std::uint64_t resident_bytes = 0;
    std::uint64_t slot_bytes = 0;
};

// The adapter accounts for fixed buffers and each layer's state for the requested context.
[[nodiscard]] inline RankCapacity layer_capacity(const RankDevice& rank, LayerMemory fixed,
                                                  std::span<const LayerMemory> layers, std::uint32_t slots = 1) {
    for (const auto& layer : layers) {
        if (layer.resident_bytes > std::numeric_limits<std::uint64_t>::max() - fixed.resident_bytes ||
            layer.slot_bytes > std::numeric_limits<std::uint64_t>::max() - fixed.slot_bytes)
            throw std::overflow_error("rank split: layer memory overflow");
        fixed.resident_bytes += layer.resident_bytes;
        fixed.slot_bytes += layer.slot_bytes;
    }
    return rank_capacity(rank, {fixed.resident_bytes, 0, fixed.slot_bytes}, 0, slots);
}

[[nodiscard]] inline bool layer_cut_fits(const PairDevices& ranks, const std::array<LayerMemory, 2>& fixed,
                                        std::span<const LayerMemory> layers, std::uint32_t cut) {
    return layer_capacity(ranks[0], fixed[0], layers.first(cut)).fits &&
           layer_capacity(ranks[1], fixed[1], layers.subspan(cut)).fits;
}

} // namespace strix::plan
