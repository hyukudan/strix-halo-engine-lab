#include "attn_core/alpha_skip_pv_share.hpp"
#include <cmath>
#include <limits>

int main() {
    using strix::attn_core::alpha_skip_pv::can_skip_alpha;
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float values[] = {-inf, -2.f, -0.f, 0.f, 1.f, inf, nan};
    for (float m : values) {
        for (float score : values) {
            const bool skip = can_skip_alpha(m, score);
            if (skip != (std::isfinite(m) && std::isfinite(score) && score <= m)) return 1;
            if (skip && std::exp(m - std::fmax(m, score)) != 1.f) return 2;
        }
    }
    return 0;
}
