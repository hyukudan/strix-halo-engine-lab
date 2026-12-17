#pragma once

#include <cstdint>

namespace strix::spec {

// Cumulative (unconditional) survival, in the same time units for every cost.
// Publish a shadow result only. Width includes the anchor.
struct MarginalMissCutter {
    static constexpr unsigned max_rows = 8;
    struct Prices {
        double pass{}, service{};
        double survival[max_rows]{}, slack[max_rows]{};
    };
    struct Shadow {
        Prices prices{};
        unsigned cold[max_rows]{};
        unsigned rows{}, suggested{};
    };

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    static unsigned width(const Shadow& s) {
        const auto& p = s.prices;
        if (s.rows > max_rows || !(p.service > 0) || !(p.pass > 0)) return s.rows;
        double expected = 1, elapsed = p.pass;
        for (unsigned d = 1; d < s.rows; ++d) {
            const double cost = s.cold[d] * p.service - p.slack[d];
            if (cost > 0 && cost * expected > p.survival[d] * elapsed) return d;
            if (cost > 0) elapsed += cost;
            expected += p.survival[d];
        }
        return s.rows;
    }

    // Learn only after verification, so the current decision cannot see its outcome.
    void observe(unsigned rows, unsigned accepted, double pass, double wait, std::uint64_t reads);
    Prices prices() const;
private:
    double service_{}, pass_{};
    std::uint64_t seen_[max_rows]{}, hits_[max_rows]{};
};

} // namespace strix::spec
