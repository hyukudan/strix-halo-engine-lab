#include "strix/spec/marginal_miss_cutter.hpp"

#include <algorithm>

namespace strix::spec {

void MarginalMissCutter::observe(unsigned rows, unsigned accepted, double pass, double wait, std::uint64_t reads) {
    const auto update = [](double& mean, double sample) {
        if (sample >= 0) mean = mean > 0 ? (mean * 7 + sample) / 8 : sample;
    };
    if (reads) update(service_, wait / static_cast<double>(reads));
    update(pass_, pass - wait);
    for (unsigned d = 1; d < std::min(rows, max_rows); ++d) {
        ++seen_[d];
        if (accepted >= d) ++hits_[d];
    }
}

MarginalMissCutter::Prices MarginalMissCutter::prices() const {
    Prices result{pass_, service_};
    double previous = 1;
    for (unsigned d = 1; d < max_rows; ++d) {
        previous = std::min(previous, (1. + static_cast<double>(hits_[d])) / (2. + static_cast<double>(seen_[d])));
        result.survival[d] = previous;
    }
    return result;
}

} // namespace strix::spec
