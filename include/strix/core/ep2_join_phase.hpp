#pragma once

#include "strix/pair/int8_g256_wire.hpp"

#include <cstddef>
#include <limits>

namespace strix::core {

enum class Ep2JoinPhase { Prefill, Decode, VerifyK1 };

// One native, contiguous reduction. The caller supplies the effective wire
// after tier admission and the same ordered layer/operation tags on both ranks.
struct Ep2Join {
    using Wire = pair::int8_g256_wire::WireFormat;

    Ep2JoinPhase phase;
    unsigned active_c; // Live slots after compaction, including non-powers of two.
    unsigned rows;
    unsigned tag;
    std::size_t elements_per_row;
    Wire wire;
    bool direct;

    constexpr bool operator==(const Ep2Join&) const noexcept = default;

    [[nodiscard]] constexpr bool uses_prefill_exchange() const noexcept {
        return phase == Ep2JoinPhase::Prefill;
    }

    [[nodiscard]] constexpr bool valid_shape() const noexcept {
        if (active_c == 0 || active_c > 64 || rows == 0) return false;
        switch (phase) {
        case Ep2JoinPhase::Prefill: return true; // Independent prompt tile length.
        case Ep2JoinPhase::Decode: return rows == active_c;
        case Ep2JoinPhase::VerifyK1: return rows == 2 * active_c;
        }
        return false;
    }

    // Zero refuses the join. Native packing pads scales once per reduction.
    [[nodiscard]] constexpr std::size_t payload_bytes() const noexcept {
        namespace codec = pair::int8_g256_wire;
        if (!valid_shape() || !elements_per_row ||
            elements_per_row > std::numeric_limits<std::size_t>::max() / sizeof(float) / rows)
            return 0;
        const auto elements = elements_per_row * rows;
        if (wire == Wire::int8_g256) {
            if (elements % codec::kGroupElems != 0) return 0;
        } else if (uses_prefill_exchange() || direct ||
                   (wire != Wire::fp32 && wire != Wire::bf16)) {
            return 0;
        }
        return codec::wire_payload_bytes(wire, elements);
    }
};

struct Ep2JoinRank {
    unsigned rank;
    Ep2Join join;
    // Usable full payload storage (minimum of TX and RX), before chunking.
    std::size_t capacity_bytes;
};

// Compare at each join in lockstep, before posting either transfer.
[[nodiscard]] constexpr bool ep2_join_agrees(const Ep2JoinRank& a,
                                             const Ep2JoinRank& b) noexcept {
    if (a.rank > 1 || b.rank > 1 || a.rank == b.rank || a.join != b.join) return false;
    const auto bytes = a.join.payload_bytes();
    return bytes != 0 && bytes <= a.capacity_bytes && bytes <= b.capacity_bytes;
}

} // namespace strix::core
