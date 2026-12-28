#pragma once

#include <cstdint>

namespace strix::spec {

// Forecast before launching the parallel output head. Each sample is
// the number of first, non-ready occurrences at this depth across layers.
// Censored suffixes keep their previous estimate.
struct IncrementalStop {
    static constexpr unsigned capacity = 8;
    bool enabled{};
    double cold[capacity]{}, compute[capacity]{}, service{};
    unsigned samples[capacity]{};
    void observe(unsigned rows, const unsigned* misses, double seconds, double exposed_wait) {
        if (!rows || rows > capacity) return;
        unsigned total = 0;
        for (unsigned j = 0; j < rows; ++j) {
            total += misses[j];
            cold[j] += (misses[j] - cold[j]) / (samples[j] ? 8. : 1.);
            ++samples[j];
        }
        if (total) service += (exposed_wait / total - service) / (service > 0 ? 8. : 1.);
        const auto i = rows - 1;
        if (seconds > exposed_wait)
            compute[i] += (seconds - exposed_wait - compute[i]) / (compute[i] > 0 ? 8. : 1.);
    }

    template<class Probability, class Verify>
    unsigned limit(unsigned heads, double launch, Probability probability, Verify verify) const {
        if (!enabled || heads >= capacity) return heads;
        double expected = 1, survival = 1;
        double elapsed = compute[0] > 0 ? compute[0] + cold[0] * service : verify(1U);
        for (unsigned j = 1; j <= heads; ++j) {
            if (!samples[j]) return heads; // collect missing depths
            survival *= probability(j - 1);
            // Use the exposed time per new ID. Strip measured waits from
            // the compute curve so they are never charged twice.
            const double delta = compute[j] > 0 && compute[j-1] > 0
                ? compute[j] - compute[j-1] : verify(j+1) - verify(j) - cold[j] * service;
            const double cost = (j == 1 ? launch : 0.) + (delta > 0 ? delta : 0.) + cold[j] * service;
            if (cost * expected > survival * elapsed) return j - 1;
            elapsed += cost;
            expected += survival;
        }
        return heads;
    }
};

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
