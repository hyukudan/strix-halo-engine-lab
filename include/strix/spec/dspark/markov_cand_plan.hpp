#pragma once
// Host plan of the DSpark candidate Markov chain over a whole-vocabulary domain (backend-neutral, no device code): the
// shared part of binding an engine's Markov readout to the candidate kernels (src/spec/dspark/device/markov_cand_kernels.hpp)
// with the device admission of strix/spec/dspark/markov_cand_gate.hpp.
//
// The domain is ids [0, n) split in two halves by position (half = (n + 1) / 2: ids [0, half) and [half, n)). Each chained
// row scores each half's top-C logits plus H, the |H| ids of largest Markov-head row sum of squares (ranking by the row
// norms, ties by lower id), with the chain kernels' per-candidate arithmetic; the full readout runs instead when a half
// holds fewer than C positions, the Markov matrices are not BF16-exact rows, or (at draft time) a chained row holds a
// nonfinite logit. The candidate chain is a different draft identity from the full readout whenever the full winner is not
// a candidate or the dot order changes a near tie: the target verifies every drafted token, so served ids never depend on it.
#include "strix/spec/dspark/markov_cand_gate.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::spec::dspark::markov_cand_plan {

// C and |H| of the chain.
struct Counts {
    std::uint32_t C = 4096, H = 8192;
};

// A count switch: unset or "" -> fallback; otherwise a decimal in [1, most] (anything else is refused, never ignored).
[[nodiscard]] inline std::uint32_t parse_count(const char* raw, std::string_view name, std::uint32_t fallback,
                                               std::uint32_t most) {
    if (raw == nullptr || raw[0] == '\0') return fallback;
    std::uint64_t n = 0;
    for (const char* c = raw; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9' || n > most) throw std::invalid_argument(std::string(name) + " must be 1.." + std::to_string(most));
        n = n * 10U + static_cast<std::uint64_t>(*c - '0');
    }
    if (n == 0U || n > most) throw std::invalid_argument(std::string(name) + " must be 1.." + std::to_string(most));
    return static_cast<std::uint32_t>(n);
}

// Halves of a domain of n ids.
[[nodiscard]] constexpr std::uint32_t half_of(std::uint32_t n) noexcept { return (n + 1U) / 2U; }

struct Resolution {
    bool on = false;
    const char* reason = "off";
};
// The readout form at load. markov_bf16: the Markov matrices are BF16 rows of `rank` elements the kernels can read
// (format, row pitch, 16-byte aligned); w1_bf16: the transition matrix's values are BF16-exact (its device copy is BF16).
[[nodiscard]] constexpr Resolution resolve(bool requested, bool markov_bf16, bool w1_bf16, std::uint32_t vocab,
                                           std::uint32_t C) noexcept {
    if (!requested) return {false, "off"};
    if (!markov_bf16) return {false, "markov-format"};
    if (!w1_bf16) return {false, "w1-not-bf16"};
    if (C == 0U || vocab - half_of(vocab) < C) return {false, "half-below-C"};
    return {true, "cand"};
}

// Every value has a zero low half (the value is its BF16 bits << 16).
[[nodiscard]] inline bool bf16_exact(std::span<const float> values) noexcept {
    for (const float v : values) {
        std::uint32_t b = 0;
        std::memcpy(&b, &v, sizeof b);
        if ((b & 0xffffU) != 0U) return false;
    }
    return true;
}
// BF16 bits of BF16-exact values (bf16_exact must hold).
[[nodiscard]] inline std::uint16_t bf16_bits(float v) noexcept {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof b);
    return static_cast<std::uint16_t>(b >> 16U);
}

// Ids by row sum of squares descending, ties by lower id.
[[nodiscard]] inline std::vector<std::uint32_t> norm_order(std::span<const float> norms) {
    std::vector<std::uint32_t> order(norms.size());
    for (std::uint32_t v = 0; v < order.size(); ++v) order[v] = v;
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return norms[a] > norms[b] || (norms[a] == norms[b] && a < b);
    });
    return order;
}

// H over the whole domain [0, n): its ids per half and their positions within the half (in norm order).
struct HSplit {
    std::vector<std::uint32_t> id[2], pos[2];
    std::uint32_t hmax = 0;
};
[[nodiscard]] inline HSplit split_h(std::span<const std::uint32_t> order, std::uint32_t H, std::uint32_t n) {
    HSplit out;
    const std::uint32_t half = half_of(n);
    std::uint32_t found = 0;
    for (const auto id : order) {
        if (found == H) break;
        if (id >= n) continue;
        const std::uint32_t h = id < half ? 0U : 1U;
        out.id[h].push_back(id);
        out.pos[h].push_back(id - (h == 0U ? 0U : half));
        ++found;
    }
    out.hmax = static_cast<std::uint32_t>(std::max(out.id[0].size(), out.id[1].size()));
    return out;
}

// The block rows one lane's chain reads: proposal rows j = 0..depth-1 must be consecutive (row0 + j) and fit the
// payload's `rows` rows. Returns row0, or -1 when the chain cannot take them (the caller keeps the row-by-row readout).
[[nodiscard]] inline long long chain_first_row(std::span<const unsigned> proposal_rows, unsigned rows) noexcept {
    if (proposal_rows.empty()) return -1;
    const unsigned row0 = proposal_rows[0];
    for (std::size_t j = 0; j < proposal_rows.size(); ++j)
        if (proposal_rows[j] != row0 + j) return -1;
    if (std::uint64_t{row0} + proposal_rows.size() > rows) return -1;
    return static_cast<long long>(row0);
}

// Host words of one lane's device-admitted chain in its reply: counts of both halves (rows words each) then the chain's
// tokens [anchor, pick_0 .. pick_{rows-1}].
struct LaneWords {
    static constexpr std::size_t words(unsigned rows) noexcept { return 2U * std::size_t{rows} + rows + 1U; }
    const std::uint32_t* p;
    unsigned rows;
    [[nodiscard]] const std::uint32_t* own_counts() const noexcept { return p; }
    [[nodiscard]] const std::uint32_t* peer_counts() const noexcept { return p + rows; }
    [[nodiscard]] const std::uint32_t* tokens() const noexcept { return p + 2U * rows; }
    // The chain of `depth` rows was admitted on the device (markov_cand_gate.hpp admitted): its picks are tokens()[1..].
    [[nodiscard]] bool admitted(std::uint32_t depth, std::uint32_t C) const noexcept {
        return markov_gate::admitted(own_counts(), peer_counts(), depth, C);
    }
};

}  // namespace strix::spec::dspark::markov_cand_plan
