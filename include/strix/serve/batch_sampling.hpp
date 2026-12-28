#pragma once

#include "strix/exec/cohort_limits.hpp"

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::serve {

// The control plane publishes row indices. Only the lead owns sampler state.
inline constexpr std::size_t kSamplingRowCapacity = exec::kCohortTableMaxRows;
using SamplingRowMask = std::bitset<kSamplingRowCapacity>;

// Adapters with a fixed-width control frame check the projection before sending it.
[[nodiscard]] inline std::uint32_t sampling_row_wire_mask(const SamplingRowMask& mask) {
    constexpr auto wire_rows = std::numeric_limits<std::uint32_t>::digits;
    if ((mask >> wire_rows).any()) throw std::invalid_argument("sampling rows exceed the wire mask");
    return static_cast<std::uint32_t>(mask.to_ulong());
}

[[nodiscard]] inline std::uint64_t sampling_row_wire_mask64(const SamplingRowMask& mask) {
    constexpr auto wire_rows = std::numeric_limits<std::uint64_t>::digits;
    if ((mask >> wire_rows).any()) throw std::invalid_argument("sampling rows exceed the 64-bit wire mask");
    return static_cast<std::uint64_t>(mask.to_ullong());
}

template<class Rows, class Emits, class Samplers>
[[nodiscard]] SamplingRowMask sampling_row_mask(const Rows& rows, const Emits& emits, const Samplers& samplers) {
    // Reject malformed batches before indexing caller-owned arrays.
    if (rows.size() > kSamplingRowCapacity || emits.size() != rows.size())
        throw std::invalid_argument("sampling row mask capacity or emits size mismatch");
    SamplingRowMask mask;
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].slot >= samplers.size())
            throw std::invalid_argument("sampling row slot exceeds sampler count");
        if (emits[row] && samplers[rows[row].slot]) mask.set(row);
    }
    return mask;
}

// A row consumes its input token and decides the token at the next position.
[[nodiscard]] constexpr std::uint64_t sampled_position(std::uint64_t input_position, std::uint32_t row_in_request) noexcept {
    return input_position + row_in_request + 1U;
}

// Consume a compact rank-0 result in ascending step-row order.
template<class Write>
void apply_sampled_tokens(const SamplingRowMask& mask, std::span<const std::uint32_t> tokens, Write write) {
    // Check the entire compact result before any write: a short result must not partially publish a step.
    if (tokens.size() != mask.count())
        throw std::invalid_argument("sampled token count differs from row mask");
    std::size_t next = 0;
    for (std::size_t row = 0; next < tokens.size(); ++row)
        if (mask[row]) write(row, tokens[next++]);
}

}  // namespace strix::serve
