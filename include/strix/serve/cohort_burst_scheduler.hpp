#pragma once
#include "strix/serve/prefill_group.hpp"

namespace strix::serve {

inline PrefillGroupPolicy burst_policy(PrefillGroupPolicy policy, unsigned slots, unsigned pass_rows) {
    return slots > 1U ? policy.sized_to_pass(pass_rows) : policy;
}

constexpr bool balanced_width(std::size_t lanes) { return lanes >= 4U; }

// A wide verification pass can cost several plain passes on UMA. Price
// committed tokens (including the anchor), independently by live width.
// Probe the losing arm once per 32 rounds and draft new lanes together.
struct WindowPrice {
    bool admit(std::size_t lanes, unsigned rows, bool fresh) {
        return !balanced_width(lanes) || (lanes <= rows / 2U && choose(fresh));
    }
    double plain = 0.0, draft = 0.0;
    unsigned rounds = 0;
    bool choose(bool fresh) {
        ++rounds;
        if (fresh || draft == 0.0) return true;
        if (plain == 0.0) return false;
        return (draft <= plain) != (rounds % 32U == 0U);
    }
    void observe(bool wide, double seconds, std::size_t emitted) {
        if (!emitted) return;
        auto& price = wide ? draft : plain;
        const double sample = seconds / static_cast<double>(emitted);
        price = price != 0.0 ? 0.8 * price + 0.2 * sample : sample;
    }
};
} // namespace strix::serve
