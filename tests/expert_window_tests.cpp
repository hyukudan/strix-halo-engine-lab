#include "strix/spec/expert_window.hpp"
#include <array>
#include <limits>

int main() {
    constexpr strix::spec::PrefetchGatePolicy gate;
    static_assert(gate.warm(0.055, 2) && !gate.warm(0.054, 0) && !gate.warm(1, 3));
    static_assert(!gate.warm(0.08, 0, 2) && gate.warm(0.085, 0, 2));
    static_assert(gate.disk(0.12, 1) && !gate.disk(0.119, 0) && !gate.disk(1, 2));
    static_assert(!gate.disk(1, 0, 1) && !gate.disk(0.15, 0, 3) && gate.disk(0.16, 0, 3));
    static_assert(!gate.disk(std::numeric_limits<double>::quiet_NaN(), 0));

    using strix::spec::causal_suffix_truncate_row;
    constexpr std::array p{1.0, 0.8, 0.6, 0.5, 0.4, 0.25, 0.1};
    std::array<double, p.size()> stall{};
    stall[0] = 100;
    if (causal_suffix_truncate_row(p, 4, stall, 0) != p.size()) return 1;
    stall[5] = 1;
    if (causal_suffix_truncate_row(p, 4, stall) != p.size()) return 2;
    stall[5] = 1.01;
    if (causal_suffix_truncate_row(p, 4, stall) != 5) return 3;
    stall[3] = 3;
    if (causal_suffix_truncate_row(p, 4, stall, 3) != 3) return 4;
    if (causal_suffix_truncate_row(p, 4, stall, 4) != 5) return 5;
    if (causal_suffix_truncate_row(p, 0, stall) != p.size()) return 6;
    if (causal_suffix_truncate_row({}, 4, {}) != 0) return 7;
}
