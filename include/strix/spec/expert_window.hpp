#pragma once
#include "strix/spec/cost/miss_budget_controller.hpp"


#include <algorithm>
#include <cmath>
#include <span>
#include <cstdint>

namespace strix::spec {

struct PrefetchGatePolicy {
    double p_min_warm = 0.055;
    double p_min_disk = 0.12;
    unsigned max_inflight_disk_prefetch = 2;
    double p_min_warm_second = 0.085;
    double p_min_disk_third = 0.16;
    unsigned max_warm_per_layer = 3;

    [[nodiscard]] constexpr bool warm(double p, unsigned issued, unsigned horizon = 1) const {
        return issued < max_warm_per_layer && p <= 1.0 && (horizon == 1 || horizon == 2) &&
               p >= (horizon == 1 ? p_min_warm : p_min_warm_second);
    }

    // Include demand reads in inflight. A draft-window prediction has a
    // full verification pass of lead time and uses the two-layer gate.
    [[nodiscard]] constexpr bool disk(double p, unsigned inflight, unsigned horizon = 2) const {
        return inflight < max_inflight_disk_prefetch && p <= 1.0 && (horizon == 2 || horizon == 3) &&
               p >= (horizon == 2 ? p_min_disk : p_min_disk_third);
    }
};

// Row zero is the anchor. Inputs include it and use the same time unit.
// Charge a new cold expert once, at its first use. A tie keeps the row.
[[nodiscard]] inline std::size_t causal_suffix_truncate_row(
    std::span<const double> survival, double verify_per_accepted,
    std::span<const double> stall, std::size_t j_min = 3) {
    if (survival.size() != stall.size() || !(verify_per_accepted > 0) || !std::isfinite(verify_per_accepted))
        return survival.size();
    for (auto j = std::max<std::size_t>(1, j_min); j < survival.size(); ++j)
        if (survival[j] >= 0 && survival[j] <= 1 && std::isfinite(stall[j]) &&
            stall[j] > survival[j] * verify_per_accepted)
            return j;
    return survival.size();
}

// Independent uniform top-k sets across rows, distinct experts within a row.
// The base pass already pays for its union. Price only previously unseen weights.
struct ExpertWindow {
    std::uint32_t experts = 0, active = 0;
    double bytes_per_expert = 0.0;  // rank-local share summed across routed layers
    double bytes_per_second = 0.0;
    // Exposed wait per additional row, separate from the transfer volume
    // already priced by seconds(). Zero disables predictive suffix cuts.
    double cold_wait_per_row = 0.0;
    std::uint32_t min_verify_rows = 3;

    MissSample retired{};
    bool budget_drafts = false;

    // Aggregate the expected cold bytes of one additional expert per
    // layer. Unmeasured layers contribute no speculative I/O penalty.
    [[nodiscard]] static ExpertWindow streamed(std::uint32_t count, std::uint32_t top_k, double unit_bytes,
                                               std::span<const double> hit_rates, double nvme_gbps) {
        if (!(nvme_gbps > 0.0) || !std::isfinite(nvme_gbps)) return {};
        double cold = 0.0;
        for (const double hit : hit_rates)
            if (hit >= 0.0 && hit <= 1.0) cold += 1.0 - hit;
        return {count, top_k, cold * unit_bytes, nvme_gbps * 1.0e9};
    }

    [[nodiscard]] double missed(std::uint32_t rows) const {
        return std::pow(1.0 - static_cast<double>(active) / experts, static_cast<double>(rows));
    }

    [[nodiscard]] double marginal_bytes(std::uint32_t base, std::uint32_t total) const {
        if (!experts || !active || active > experts || total <= base) return 0.0;
        return bytes_per_expert * experts * (missed(base) - missed(total));
    }

    // Measured slopes already include weight traffic. Never add it a second time.
    [[nodiscard]] double seconds(std::uint32_t base, std::uint32_t total, double incumbent) const {
        if (!(bytes_per_second > 0.0)) return incumbent;
        return std::max(incumbent, marginal_bytes(base, total) / bytes_per_second);
    }
};

}  // namespace strix::spec
