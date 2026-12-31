#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::moe {

inline constexpr std::uint32_t ep2_invalid_id = UINT32_MAX;

template <std::size_t N>
struct Ep2Routes {
    bool ok;
    std::uint32_t local_inter_width;
    std::size_t local_count;
    std::size_t unique_count;
    bool owned[N];
    std::uint32_t local_ids[N];    // Slot aligned. Check owned before indexing weights.
    std::uint32_t compact_ids[N];  // First local_count entries, including repeats.
    std::uint32_t unique_ids[N];   // First unique_count entries, in first-use order.
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_EP2_FILTER_HD __host__ __device__
#else
#define STRIX_EP2_FILTER_HD
#endif

// TP splits the intermediate dimension only. Supply the full expert domain
// explicitly to bypass shard ownership without admitting invalid router IDs.
struct TpSplit {
    std::uint32_t total_experts; // Zero keeps EP ownership.
};

// N bounds the flattened token-major buffer. Only its active prefix is read.
// Width describes the local intermediate dimension and never changes ownership.
// Invalid geometry returns an empty result with ok=false. Empty shards are valid.
template <std::size_t N, class Id>
[[nodiscard]] STRIX_EP2_FILTER_HD constexpr Ep2Routes<N> ep2_route_filter(
    const Id (&global_ids)[N], std::size_t slots, std::uint32_t exp_start,
    std::uint32_t exp_count, std::uint32_t local_inter_width = 4096,
    TpSplit split = TpSplit{0}) noexcept {
    static_assert(std::is_integral_v<Id> && sizeof(Id) <= sizeof(std::uint64_t));
    Ep2Routes<N> out{};
    out.local_inter_width = local_inter_width;
    for (std::size_t i = 0; i < N; ++i) {
        out.local_ids[i] = out.compact_ids[i] = out.unique_ids[i] = ep2_invalid_id;
    }
    // Reserve UINT32_MAX even when the shard ends at the ID space boundary.
    if (slots > N || exp_count > ep2_invalid_id - exp_start || local_inter_width == 0)
        return out;

    if (split.total_experts) {
        if (exp_start + exp_count > split.total_experts) return out;
        exp_start = 0;
        exp_count = split.total_experts;
    }
    out.ok = true;
    for (std::size_t i = 0; i < slots; ++i) {
        // Signed negatives widen outside the valid domain. Never index by a raw ID.
        const auto id = static_cast<std::uint64_t>(global_ids[i]);
        if (id < exp_start || id - exp_start >= exp_count)
            continue;
        const auto local = static_cast<std::uint32_t>(id - exp_start);
        out.owned[i] = true;
        out.local_ids[i] = local;
        out.compact_ids[out.local_count++] = local;

        std::size_t j = 0;
        while (j < out.unique_count && out.unique_ids[j] != local)
            ++j;
        if (j == out.unique_count)
            out.unique_ids[out.unique_count++] = local;
    }
    return out;
}

#undef STRIX_EP2_FILTER_HD

}  // namespace strix::moe
