#pragma once

#include "strix/dist/cooperative_decode.hpp"
#include "strix/pair/expert_dispatch.hpp"
#include "strix/pair/device_gain.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#include "strix/pair/split_plan.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace strix::dist::coop {

enum class WireMode : unsigned { exact_slots, fast_bf16_reduce, fast_int8_g256_reduce };
[[nodiscard]] constexpr pair::split::Join join(WireMode mode) {
    return mode == WireMode::exact_slots ? pair::split::Join::slots : pair::split::Join::reduce;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::size_t int8_g256_groups(std::size_t elems) noexcept {
    constexpr std::size_t g = pair::int8_g256_wire::kGroupElems;
    return elems == 0U ? 0U : (elems + g - 1U) / g;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::size_t int8_g256_wire_bytes(std::size_t elems) noexcept {
    const std::size_t g = int8_g256_groups(elems);
    return (g * pair::int8_g256_wire::kWordsPerGroup + (g + 1U) / 2U) * sizeof(std::uint32_t);
}

static_assert(int8_g256_wire_bytes(0U) == pair::int8_g256_wire::wire_bytes(0U));
static_assert(int8_g256_wire_bytes(1U) == pair::int8_g256_wire::wire_bytes(1U));
static_assert(int8_g256_wire_bytes(256U) == pair::int8_g256_wire::wire_bytes(256U));
static_assert(int8_g256_wire_bytes(513U) == pair::int8_g256_wire::wire_bytes(513U));
static_assert(int8_g256_wire_bytes(4096U) == pair::int8_g256_wire::wire_bytes(4096U));

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned reply_bytes_for(WireMode mode, unsigned rows, unsigned slots, unsigned width) noexcept {
    if (slots == 0U) return 4U;
    if (mode == WireMode::exact_slots) return slots * width * 4U;
    if (mode == WireMode::fast_int8_g256_reduce)
        return static_cast<unsigned>(int8_g256_wire_bytes(std::size_t{rows} * width));
    return rows * width * 2U;
}

[[nodiscard]] constexpr const char* wire_mode_name(WireMode mode) noexcept {
    switch (mode) {
    case WireMode::exact_slots: return "exact_slots";
    case WireMode::fast_bf16_reduce: return "fast_bf16_reduce";
    case WireMode::fast_int8_g256_reduce: return "int8_g256";
    }
    return "unknown";
}

// Resolves --coop-wire. "auto" honors STRIX_TP2_WIRE_INT8 (exact match), falling back to
// fast_int8_g256_reduce in turbo and fast_bf16_reduce outside turbo.
[[nodiscard]] inline WireMode resolve_wire_mode(std::string_view value, bool turbo = false) {
    if (value == "exact_slots") return WireMode::exact_slots;
    if (value == "fast_bf16_reduce") return WireMode::fast_bf16_reduce;
    if (value == "int8_g256" || value == "fast_int8_g256_reduce") return WireMode::fast_int8_g256_reduce;
    if (value == "auto")
        return pair::int8_g256_wire::int8_wire_enabled(turbo) ? WireMode::fast_int8_g256_reduce
                                                              : WireMode::fast_bf16_reduce;
    throw std::invalid_argument("--coop-wire expects exact_slots, fast_bf16_reduce, int8_g256, or auto");
}

// Default --coop-wire when omitted: honors STRIX_TP2_WIRE_INT8 (exact match); when unset/empty
// defaults to INT8_G256 only in turbo, keeping exact_slots outside turbo for exact parity.
[[nodiscard]] inline WireMode default_wire_mode(bool turbo = false) {
    return pair::int8_g256_wire::int8_wire_enabled(turbo) ? WireMode::fast_int8_g256_reduce
                                                          : WireMode::exact_slots;
}

// Equal-rate specialization of split::assign_slots. Ties give rank zero
// fewer experts. A fractional extra slot cannot change that integer cut.
struct SlotBalance {
    std::uint64_t slot_bytes = 1, extra_slot_bytes = 0;
    [[nodiscard]] unsigned extra() const {
        if (!slot_bytes) throw std::invalid_argument("zero expert bytes");
        return static_cast<unsigned>(std::min<std::uint64_t>(extra_slot_bytes / slot_bytes, UINT32_MAX));
    }
};
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned local_experts(unsigned unique, unsigned extra) {
    return unique > extra ? (unique - extra) / 2U : 0U;
}

// Both device timings exclude communication. Charge a measured round trip
// and its tail before consulting the shared gain gate.
struct WidthAdmission {
    LinkCost link{};
    std::array<pair::planner::DeviceGain, max_rows + 1U> compute{};
    void predict(unsigned top_k, unsigned experts, SlotBalance balance, double owner_gbps, double peer_gbps) {
        compute = {};
        if (!(owner_gbps > 0 && peer_gbps > 0) || !std::isfinite(owner_gbps) || !std::isfinite(peer_gbps)) return;
        pair::split::Stage stage{};
        stage.units = top_k;
        stage.pool = experts;
        const double mb = static_cast<double>(balance.slot_bytes) / 1e6;
        const double extra_mb = static_cast<double>(balance.extra_slot_bytes) / 1e6;
        for (unsigned r = 1; r <= max_rows; ++r) {
            const unsigned total = pair::split::touched_slots(stage, r);
            const unsigned own = local_experts(total, balance.extra());
            compute[r] = {(total * mb + extra_mb) / owner_gbps,
                std::max((own * mb + extra_mb) / owner_gbps, (total - own) * mb / peer_gbps), 0};
        }
    }
    [[nodiscard]] bool admits_rows(unsigned rows, std::uint64_t tx, std::uint64_t rx) const {
        if (!rows || rows > max_rows || !link.valid()) return false;
        auto gain = compute[rows];
        if (!gain.clears()) return false;
        gain.multi_ms += link.exchange_us(tx + rx) / 1000.0;
        gain.multi_uncertainty_ms += link.tail_us / 1000.0;
        return gain.clears();
    }
};

// Replicated banks: keep repeated experts on one rank for the whole window.
// Each Job retains the original flat slot, even when the compute order changes.
// Use run_expert_step with this plan for sharded input and native slot return.
inline auto slot_plan(unsigned experts, unsigned top_k, std::span<const unsigned> ids, Peer peer, SlotBalance balance = {}) {
    namespace ep = pair::experts;
    if (!top_k || ids.empty() || ids.size() % top_k || ids.size() / top_k > max_rows || top_k > experts)
        throw std::invalid_argument("invalid cooperative route window");
    for (std::size_t base = 0; base < ids.size(); base += top_k)
        for (unsigned i = 0; i < top_k; ++i)
            for (unsigned j = 0; j < i; ++j)
                if (ids[base + i] == ids[base + j]) throw std::invalid_argument("duplicate expert in row");
    ep::ExpertPartition partition;
    partition.owner.resize(experts);
    std::vector<unsigned> touched(ids.begin(), ids.end());
    std::sort(touched.begin(), touched.end());
    if (touched.back() >= experts) throw std::invalid_argument("expert id outside bank");
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
    if (peer == Peer::idle) {
        const auto cut = local_experts(static_cast<unsigned>(touched.size()), balance.extra());
        for (std::size_t i = cut; i < touched.size(); ++i) partition.owner[touched[i]] = 1U;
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
        layout.banks[i / (K / 2U)][i % (K / 2U)] = ids[slot];
        layout.order[i] = static_cast<unsigned>(i);
        layout.scales[i] = weights[slot];
    }
    return layout;
}

} // namespace strix::dist::coop
