#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace strix::core::gdp_verify {

// One sequence, per rank. Counts exclude projections and conditional restore copies.
// Pack, causal convolution + SiLU, Q/K normalization and gates become one launch.
// Recurrence and output RMSNorm remain separate. Each launch covers all T rows.
struct Launches {
    std::uint64_t before, after;
    constexpr std::uint64_t saved() const { return before - after; }
};

struct Plan {
    static constexpr unsigned key = 128, value = 64, reflections = 3, taps = 4;
    static constexpr unsigned channels = key + reflections * (key + value);
    unsigned tokens, heads;

    constexpr Launches launches(unsigned layers) const {
        return {6ULL * layers, (tokens == 1 ? 6ULL : 3ULL) * layers};
    }

    // Strides in elements, independent of storage precision. Allocate T slots
    // per plane. Only payload elements may be written. Padding is a canary.
    // History [token, head, channel, tap] includes the last token.
    // Memory [token, head, value, key] leaves the entire last slot untouched.
    constexpr unsigned history_size() const { return heads * channels * taps; }
    constexpr unsigned memory_size() const { return heads * value * key; }
    unsigned history_stride, memory_stride;

    // Token zero is mandatory. A rejected suffix restores both post-token
    // planes at accepted. Full acceptance uses live state, never the sentinel.
    struct Prefix {
        unsigned committed;
        std::optional<unsigned> restore_slot;
    };
    constexpr std::optional<Prefix> prefix(unsigned accepted) const {
        if (tokens < 2 || tokens > 4 || accepted >= tokens) return {};
        Prefix result{accepted + 1, {}};
        if (result.committed < tokens) result.restore_slot = accepted;
        return result;
    }
};

// T=1 is a serial control. T=5..8 exercise the bounded preparation schedule
// without extending speculative rollback beyond three proposals.
constexpr std::optional<Plan> make_plan(unsigned tokens, unsigned heads,
                                       unsigned history_padding = 0, unsigned memory_padding = 0) {
    if (!tokens || tokens > 8 || (heads != 12 && heads != 24)) return {};
    Plan p{tokens, heads, 0, 0};
    if (history_padding > UINT32_MAX / tokens - p.history_size() ||
        memory_padding > UINT32_MAX / tokens - p.memory_size()) return {};
    p.history_stride = p.history_size() + history_padding;
    p.memory_stride = p.memory_size() + memory_padding;
    return p;
}

} // namespace strix::core::gdp_verify
