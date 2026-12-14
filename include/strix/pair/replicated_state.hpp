#pragma once
#include "strix/fnv.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::pair {

inline constexpr char kReplicatedStateEnv[] = "STRIX_PAIR_STATE_DIGEST";

// Use the existing plan field to agree on the extra collective before it can
// be issued. OFF preserves the historical plan word.
[[nodiscard]] constexpr std::uint64_t replicated_state_plan(std::uint64_t plan, bool enabled) noexcept {
    return enabled ? plan ^ 0x14e7a688316d523bULL : plan;
}

// Diagnostic for canonical replicated bytes at one seam. Rank-owned shards
// have different contents by design and are outside this comparison.
[[nodiscard]] inline std::uint64_t replicated_state_digest(std::span<const std::byte> bytes) noexcept {
    auto digest = host_fnv::word(host_fnv::offset64, bytes.size());
    for (const auto byte : bytes) digest = host_fnv::byte(digest, std::to_integer<unsigned char>(byte));
    return digest;
}

template<class Exchange>
[[nodiscard]] bool exchange_matching_state_digest(std::uint64_t local, Exchange&& exchange) {
    std::uint64_t peer = 0;
    exchange(std::as_bytes(std::span(&local, 1)), std::as_writable_bytes(std::span(&peer, 1)));
    return peer == local;
}

// Per-rank state producers may differ. The logical image always identifies
// both SHA-256 digests in rank order, independently of the current RAM limit.
struct StateRetention {
    std::array<std::uint8_t, 64> producers{};
    std::uint64_t budget = 0;
};

template<class Exchange>
[[nodiscard]] StateRetention agree_state_retention(std::uint32_t rank, std::span<const std::uint8_t, 32> producer,
                                                   std::uint64_t budget, Exchange&& exchange) {
    if (rank > 1U) throw std::invalid_argument("pair state: rank out of range");
    // Fixed little-endian frame, including a version and the sending rank.
    std::array<std::uint8_t, 42> out{1U, static_cast<std::uint8_t>(rank)}, peer{};
    std::copy(producer.begin(), producer.end(), out.begin() + 2);
    for (unsigned i = 0; i < 8; ++i) out[34U + i] = static_cast<std::uint8_t>(budget >> (8U * i));
    exchange(std::as_bytes(std::span(out)), std::as_writable_bytes(std::span(peer)));
    if (peer[0] != out[0] || peer[1] != 1U - rank)
        throw std::runtime_error("pair state: incompatible retention frame");
    std::uint64_t other = 0;
    for (unsigned i = 0; i < 8; ++i) other |= std::uint64_t{peer[34U + i]} << (8U * i);
    StateRetention agreed;
    agreed.budget = std::min(budget, other);
    std::copy_n(out.begin() + 2, 32, agreed.producers.begin() + 32 * rank);
    std::copy_n(peer.begin() + 2, 32, agreed.producers.begin() + 32 * (1U - rank));
    return agreed;
}

}  // namespace strix::pair
