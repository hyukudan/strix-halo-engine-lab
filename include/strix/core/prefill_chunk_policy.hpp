#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_CHUNK_POLICY_HD __host__ __device__
#else
#define STRIX_CHUNK_POLICY_HD
#endif

namespace strix::core {

enum class PrefillRoute : std::uint8_t { cuda_single, hip_single, halo_ep2, halo_tp2 };

enum class PrefillRefusal : std::uint8_t {
    none, invalid_route, empty_prompt, position_overflow, invalid_alignment,
    zero_row_cost, headroom_exceeds_free, workspace_overflow, insufficient_memory
};

// Supply the minimum free bytes and worst row cost across participating ranks.
// Headroom includes fixed workspace and any memory reserved for other users of UMA.
struct PrefillChunkRequest {
    PrefillRoute route;
    std::uint32_t remaining;
    std::uint64_t free_bytes;
    std::uint64_t headroom_bytes;
    std::uint64_t bytes_per_row;
    std::uint32_t pos0 = 0;
    std::uint32_t alignment = 0; // 0 selects the route default, otherwise 64 or 128.
};

struct PrefillChunkDecision {
    PrefillRefusal reason;
    std::uint32_t rows = 0;
    std::uint64_t workspace_bytes = 0; // Active rows only, excluding headroom.
};

// Only a final chunk may be unaligned. The caller must support unpadded tails.
[[nodiscard]] STRIX_CHUNK_POLICY_HD constexpr PrefillChunkDecision select_prefill_chunk(
    const PrefillChunkRequest& request) noexcept {
    using Error = PrefillRefusal;
    bool pair = false;
    switch (request.route) {
    case PrefillRoute::cuda_single:
    case PrefillRoute::hip_single: break;
    case PrefillRoute::halo_ep2:
    case PrefillRoute::halo_tp2: pair = true; break;
    default: return {Error::invalid_route};
    }
    if (!request.remaining) return {Error::empty_prompt};
    if (request.remaining > UINT32_MAX - request.pos0) return {Error::position_overflow};
    const auto alignment = request.alignment ? request.alignment : (pair ? 128U : 64U);
    if (alignment != 64U && alignment != 128U) return {Error::invalid_alignment};
    if (!request.bytes_per_row) return {Error::zero_row_cost};
    if (request.headroom_bytes > request.free_bytes) return {Error::headroom_exceeds_free};

    const auto ceiling = pair ? 4096U : 2048U;
    auto rows = request.remaining < ceiling ? request.remaining : ceiling;
    if (request.bytes_per_row > UINT64_MAX / rows) return {Error::workspace_overflow};

    const auto affordable = (request.free_bytes - request.headroom_bytes) / request.bytes_per_row;
    if (affordable < rows) {
        rows = static_cast<std::uint32_t>(affordable);
        rows -= rows % alignment;
        if (!rows) return {Error::insufficient_memory};
    }
    return {Error::none, rows, rows * request.bytes_per_row};
}

} // namespace strix::core

#undef STRIX_CHUNK_POLICY_HD
