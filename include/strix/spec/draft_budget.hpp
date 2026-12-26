#pragma once

#include "strix/spec/marginal_miss_cutter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace strix::spec {

// Incremental draft admission on the marginal-miss cutter. Row zero is the
// anchor and draft d verifies as row d. A speculative row is charged its
// first-use cold reads, its marginal verify time and its draft step, in the
// cutter's time unit. The survival of a row is the smaller of the learned
// acceptance and the chain confidence of the drafts that produce its input.
// The budget only chooses how many rows are verified. It never changes a token.
struct DraftBudget {
    using Cutter = MarginalMissCutter;
    unsigned limit = 3;
    bool dynamic = false;
    Cutter cutter;
    double cold[Cutter::max_rows]{};
    double pass[Cutter::max_rows + 1]{};
    double draft = 0;
    std::uint64_t windows = 0, drafted = 0, accepted = 0, refused = 0, dropped = 0;

    // Marginal verify time of one more row. Without a one-row sample every
    // row is charged an equal share of the measured window.
    [[nodiscard]] double row() const {
        for (unsigned n = Cutter::max_rows; n > 1; --n)
            if (pass[n] > 0)
                return pass[1] > 0 ? std::max(0., pass[n] - pass[1]) / (n - 1) : pass[n] / n;
        return pass[1];
    }
    [[nodiscard]] bool worth(unsigned rows, double confidence) const {
        if (!dynamic || rows < 2)
            return true;
        if (rows > Cutter::max_rows)
            return false;
        Cutter::Shadow s{};
        s.prices = cutter.prices();
        // Price the row itself before any cold read has been timed.
        if (!(s.prices.service > 0))
            s.prices.service = std::numeric_limits<double>::min();
        s.rows = rows;
        for (unsigned d = 1; d < rows; ++d) {
            s.cold[d] = static_cast<unsigned>(std::lround(cold[d]));
            s.prices.slack[d] = -(row() + draft);
        }
        s.prices.survival[rows - 1] = std::min(s.prices.survival[rows - 1], confidence);
        return Cutter::width(s) == rows;
    }
    // Before draft step `drafts + 1`. Its own confidence is still unknown.
    bool extend(unsigned drafts, double chain) {
        if (drafts >= limit)
            return false;
        const bool ok = worth(drafts + 2, chain);
        refused += !ok;
        return ok;
    }
    // After draft step `drafts`, with its confidence folded into the chain.
    bool keep(unsigned drafts, double chain) {
        const bool ok = worth(drafts + 1, chain);
        dropped += !ok;
        return ok;
    }
    // After verification. hot excludes wait, the time spent on cold reads.
    void observe(unsigned rows, unsigned kept, double hot, double wait, std::span<const unsigned> first_cold,
                 double draft_step) {
        if (!rows || rows > Cutter::max_rows)
            return;
        const auto blend = [](double &mean, double sample) {
            if (sample >= 0)
                mean = mean > 0 ? (mean * 7 + sample) / 8 : sample;
        };
        blend(pass[rows], hot);
        if (rows > 1)
            blend(draft, draft_step);
        std::uint64_t reads = 0;
        for (unsigned d = 0; d < rows && d < first_cold.size(); ++d) {
            reads += first_cold[d];
            cold[d] = (cold[d] * 7 + first_cold[d]) / 8;
        }
        const double anchor = pass[1] > 0 ? pass[1] : hot / rows;
        cutter.observe(rows, kept, anchor + wait, wait, reads);
        ++windows;
        drafted += rows - 1;
        accepted += kept;
    }
};

} // namespace strix::spec
