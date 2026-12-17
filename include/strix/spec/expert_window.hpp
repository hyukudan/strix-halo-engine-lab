#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <cstdint>

namespace strix::spec {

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
