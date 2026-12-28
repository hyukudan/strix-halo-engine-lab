#pragma once

#include "strix/env_flags.hpp"
#include "strix/spec/verify/device_window_accept.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MTP_FRONTIER_RING_HD __host__ __device__
#else
#define STRIX_MTP_FRONTIER_RING_HD
#endif

namespace strix::spec {

inline constexpr char mtp_frontier_ring_env[] = "STRIX_MTP_FRONTIER_RING";

// Default ON (bitwise EXACT): backs HipMtpWindowGraph fixed-chain launches with a
// 4-slot device frontier ring and a 1-thread resolver kernel at node 0 so
// STRIX_MTP_CONTINUATION=1 replays one captured graph across alternating
// HipMtpDeviceAccept continuation slots without recapture. Set 0 to restore
// the single-slot non-continuation FixedChainFrontier path.
[[nodiscard]] inline bool mtp_frontier_ring_enabled() {
    static const bool enabled = envcfg::flag(mtp_frontier_ring_env, true, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr std::uint32_t kMtpFrontierRingDepth = 4U; // power of 2 >= 2 * continuation_slots.size()
inline constexpr std::uint32_t kMtpFrontierRingMask = kMtpFrontierRingDepth - 1U;
inline constexpr std::uint32_t kMtpFrontierMaxPositions = 16U;

static_assert((kMtpFrontierRingDepth & kMtpFrontierRingMask) == 0U && kMtpFrontierRingDepth >= 4U,
    "MtpFrontierRing depth must be a power of two >= 4");

struct alignas(64) MtpFrontierRingSlot {
    std::uint64_t expected_pos0 = 0;               // next_source (expected predictor_position at k=0)
    const std::uint32_t* device_token0 = nullptr;  // optional device token word (device_seed.input)
    std::uint32_t fallback_token0 = 0;             // checkpoint.pending
    std::uint32_t depth = 0;                       // 1..kMtpFrontierMaxPositions
    MtpContinuationRead continuation{};            // {packet*, epoch, token, commit}; packet may alternate or be null
};

struct alignas(64) MtpResolvedFrontier {
    std::uint64_t positions[kMtpFrontierMaxPositions]{};
    std::uint32_t token0 = 0;
    std::uint32_t matched = 0; // diagnostic: 1 if mtp_continuation_matches, 0 if fallback
};

struct alignas(64) MtpFrontierRing {
    alignas(64) std::uint64_t device_cursor = 0; // incremented only by the resolver kernel inside the graph
    MtpFrontierRingSlot slots[kMtpFrontierRingDepth]{};
    MtpResolvedFrontier active{};                // fixed device address read by all downstream graph kernels
};

static_assert(std::is_trivially_copyable_v<MtpFrontierRingSlot>);
static_assert(std::is_trivially_copyable_v<MtpResolvedFrontier>);
static_assert(std::is_trivially_copyable_v<MtpFrontierRing>);
static_assert(alignof(MtpFrontierRing) >= alignof(std::uint64_t));
static_assert(offsetof(MtpFrontierRing, slots) >= 64U);
static_assert(offsetof(MtpFrontierRing, active) >=
    offsetof(MtpFrontierRing, slots) + sizeof(MtpFrontierRingSlot) * kMtpFrontierRingDepth);

[[nodiscard]] STRIX_MTP_FRONTIER_RING_HD constexpr std::uint32_t mtp_frontier_ring_slot_index(
    std::uint64_t cursor) noexcept {
    return static_cast<std::uint32_t>(cursor & kMtpFrontierRingMask);
}

[[nodiscard]] STRIX_MTP_FRONTIER_RING_HD constexpr MtpFrontierRingSlot make_mtp_frontier_ring_slot(
    std::uint64_t expected_pos0, std::uint32_t fallback_token0, std::uint32_t depth,
    MtpContinuationRead continuation = {}, const std::uint32_t* device_token0 = nullptr) noexcept {
    MtpFrontierRingSlot slot{};
    slot.expected_pos0 = expected_pos0;
    slot.device_token0 = device_token0;
    slot.fallback_token0 = fallback_token0;
    slot.depth = depth;
    slot.continuation = continuation;
    return slot;
}

STRIX_MTP_FRONTIER_RING_HD constexpr void resolve_mtp_frontier_slot(
    const MtpFrontierRingSlot& slot, MtpResolvedFrontier& out) noexcept {
    const bool ok = mtp_continuation_matches(slot.continuation, slot.expected_pos0);
    const std::uint64_t pos0 = ok ? slot.continuation.packet->predictor_position : slot.expected_pos0;
    out.token0 = ok ? slot.continuation.packet->plan.next_input
                    : (slot.device_token0 ? *slot.device_token0 : slot.fallback_token0);
    out.matched = ok ? 1U : 0U;
    const std::uint32_t count = slot.depth <= kMtpFrontierMaxPositions ? slot.depth : kMtpFrontierMaxPositions;
    for (std::uint32_t k = 0U; k < count; ++k) out.positions[k] = pos0 + k;
}

STRIX_MTP_FRONTIER_RING_HD constexpr void resolve_mtp_frontier_ring(MtpFrontierRing& ring) noexcept {
    const std::uint64_t seq = ring.device_cursor;
    ring.device_cursor = seq + 1U;
    resolve_mtp_frontier_slot(ring.slots[mtp_frontier_ring_slot_index(seq)], ring.active);
}

} // namespace strix::spec

#undef STRIX_MTP_FRONTIER_RING_HD
