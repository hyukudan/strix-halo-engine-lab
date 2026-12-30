#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_EXPERT_TILE_HD __host__ __device__
#else
#define STRIX_EXPERT_TILE_HD
#endif

namespace strix::moe {

enum class TileReason {
    ok, unsupported_m, bad_offsets, overflow, out_of_range, padding,
    unknown_target, unknown_projection, empty_shape
};

struct ExpertTile {
    bool valid;
    TileReason reason;
    unsigned m = 0;
    unsigned shift = 0;
};

STRIX_EXPERT_TILE_HD constexpr ExpertTile expert_tile_lookup(std::uint64_t m) noexcept {
    constexpr ExpertTile table[] = {
        {true, TileReason::ok, 8, 3}, {true, TileReason::ok, 16, 4},
        {true, TileReason::ok, 32, 5}, {true, TileReason::ok, 64, 6},
        {true, TileReason::ok, 128, 7}
    };
    for (const auto& entry : table)
        if (entry.m == m) return entry;
    return {false, TileReason::unsupported_m};
}

enum class TileTarget { sm_120a, gfx1151 };
enum class TileProjection { w1_gate_up, w2_down };

// Draft scheduling candidates only. Halve the single-pass row budget for
// the two W1 weight streams at fixed N and K. Round a short expert up to
// the smallest covering tile. No kernel availability or speed is implied.
STRIX_EXPERT_TILE_HD constexpr ExpertTile select_expert_tile(
    TileTarget target, TileProjection projection, std::uint64_t rows_per_expert) noexcept {
    unsigned budget = 0;
    switch (target) {
        case TileTarget::sm_120a: budget = 128; break;
        case TileTarget::gfx1151: budget = 64; break;
        default: return {false, TileReason::unknown_target};
    }
    switch (projection) {
        case TileProjection::w1_gate_up: budget /= 2; break;
        case TileProjection::w2_down: break;
        default: return {false, TileReason::unknown_projection};
    }
    if (!rows_per_expert) return {false, TileReason::empty_shape};
    unsigned m = 8;
    while (m < budget && m < rows_per_expert) m *= 2;
    return expert_tile_lookup(m);
}

struct ExpertTileRange {
    bool valid;
    TileReason reason;
    std::uint32_t expert = 0;
    std::uint32_t start = 0;
    std::uint32_t end = 0; // exclusive tile end, clipped to the expert
};

// Validate once before dispatch. The caller owns count readable offsets
// (experts + 1) and must keep them alive and immutable throughout lookup.
class ExpertTileGrid {
    const std::uint32_t* offsets_ = nullptr;
    std::uint32_t experts_ = 0;
    std::uint32_t size_ = 0;
    unsigned shift_ = 0;
    TileReason reason_ = TileReason::bad_offsets;

public:
    STRIX_EXPERT_TILE_HD constexpr ExpertTileGrid(
        std::uint64_t m, const std::uint32_t* offsets, std::uint64_t count) noexcept {
        const auto tile = expert_tile_lookup(m);
        if (!tile.valid) {
            reason_ = tile.reason;
            return;
        }
        if (!offsets || count < 2) return;
        if (count - 1 > UINT32_MAX) {
            reason_ = TileReason::overflow;
            return;
        }
        if (offsets[0] != 0) return;
        for (std::uint64_t i = 1; i < count; ++i)
            if (offsets[i] < offsets[i - 1]) return;
        const std::uint64_t rows = offsets[count - 1];
        const auto blocks = count - 1 + ((rows + tile.m - 1) >> tile.shift);
        if (blocks > UINT32_MAX) {
            reason_ = TileReason::overflow;
            return;
        }
        offsets_ = offsets;
        experts_ = static_cast<std::uint32_t>(count - 1);
        size_ = static_cast<std::uint32_t>(blocks);
        shift_ = tile.shift;
        reason_ = TileReason::ok;
    }

    STRIX_EXPERT_TILE_HD constexpr TileReason reason() const noexcept { return reason_; }
    STRIX_EXPERT_TILE_HD constexpr std::uint32_t size() const noexcept { return size_; }

    STRIX_EXPERT_TILE_HD constexpr ExpertTileRange lookup(std::uint64_t index) const noexcept {
        if (reason_ != TileReason::ok) return {false, reason_};
        if (index >= size_) return {false, TileReason::out_of_range};
        // Expert e starts at e + floor(offset[e] / M). The extra slot
        // per expert makes these keys strictly increasing even for empty runs.
        std::uint32_t lo = 0, hi = experts_;
        while (hi - lo > 1) {
            const auto mid = lo + (hi - lo) / 2;
            if (mid + (offsets_[mid] >> shift_) <= index) lo = mid;
            else hi = mid;
        }
        const auto base = offsets_[lo];
        const auto limit = offsets_[lo + 1];
        const auto local = index - lo - (base >> shift_);
        const auto start = base + (local << shift_);
        if (start >= limit) return {false, TileReason::padding};
        const auto end = start + (1ULL << shift_);
        return {true, TileReason::ok, lo, static_cast<std::uint32_t>(start),
                end < limit ? static_cast<std::uint32_t>(end) : limit};
    }
};

} // namespace strix::moe

#undef STRIX_EXPERT_TILE_HD
