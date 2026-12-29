#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace strix::serve {

inline constexpr std::uint32_t packed_tile_rows = 16;

struct PackedPrompt {
    std::uint32_t lane;
    std::uint32_t start_pos;
    std::span<const std::uint32_t> tokens;
    bool final = true;
};

// State is indexed by physical lane. Offsets and tile indices are pass-relative.
struct PackedSegment {
    std::uint32_t lane, start_pos, offset, rows;
    bool first, final;
    std::uint32_t first_tile, tile_count;

    [[nodiscard]] constexpr std::uint32_t last_row() const { return offset + (rows - 1); }
};

struct TileEntry {
    std::uint32_t segment, first_row, rows, local_row;
    bool operator==(const TileEntry&) const = default;
};

struct PackedSegments {
    std::vector<std::uint32_t> tokens;
    std::vector<PackedSegment> segments;
    std::vector<TileEntry> tiles;

    // Check an externally supplied pass before binding device state. Exact
    // prefix sums exclude holes, overlaps and unreferenced rows or tiles.
    void validate(std::uint32_t pass_rows, std::uint32_t lane_ctx) const {
        if (tokens.empty() || tokens.size() > pass_rows)
            throw std::invalid_argument("invalid packed pass size");
        std::unordered_set<std::uint32_t> lanes;
        std::uint32_t row = 0, tile = 0;
        for (std::size_t i = 0; i < segments.size(); ++i) {
            const auto& s = segments[i];
            if (!lanes.insert(s.lane).second || s.first != (s.start_pos == 0) ||
                s.start_pos >= lane_ctx || !s.rows || s.rows > lane_ctx - s.start_pos ||
                s.offset != row || s.rows > tokens.size() - row ||
                s.first_tile != tile || s.tile_count != 1 + (s.rows - 1) / packed_tile_rows)
                throw std::invalid_argument("invalid packed segment");
            for (std::uint32_t local = 0; local < s.rows;) {
                const auto n = std::min(packed_tile_rows, s.rows - local);
                if (tile >= tiles.size() ||
                    tiles[tile] != TileEntry{static_cast<std::uint32_t>(i), row + local, n, local})
                    throw std::invalid_argument("invalid packed tile");
                ++tile;
                local += n;
            }
            row += s.rows;
        }
        if (row != tokens.size() || tile != tiles.size())
            throw std::invalid_argument("incomplete packed coverage");
    }
};

// One remaining piece per lane, in caller order. The caller admits cuts
// and owns lane availability. A split resumes on the next pass without reset.
// Each segment starts a fresh tile sequence, with no padding in tokens.
[[nodiscard]] inline std::vector<PackedSegments> partition_packed_prefill(
    std::span<const PackedPrompt> prompts, std::uint32_t pass_rows, std::uint32_t lane_ctx) {
    if (!pass_rows || !lane_ctx) throw std::invalid_argument("invalid packed prefill capacity");
    std::unordered_set<std::uint32_t> lanes;
    for (const auto& p : prompts) {
        if (!lanes.insert(p.lane).second || p.tokens.empty() || p.start_pos >= lane_ctx ||
            p.tokens.size() > lane_ctx - p.start_pos)
            throw std::invalid_argument("invalid packed prompt or duplicate lane");
    }

    std::vector<PackedSegments> passes;
    for (const auto& p : prompts) {
        auto remaining = p.tokens;
        auto pos = p.start_pos;
        while (!remaining.empty()) {
            if (passes.empty() || passes.back().tokens.size() == pass_rows) passes.emplace_back();
            auto& pass = passes.back();
            // Counts fit because each segment and tile owns at least one row.
            const auto offset = static_cast<std::uint32_t>(pass.tokens.size());
            const auto index = static_cast<std::uint32_t>(pass.segments.size());
            const auto first_tile = static_cast<std::uint32_t>(pass.tiles.size());
            const auto rows = std::min(pass_rows - offset, static_cast<std::uint32_t>(remaining.size()));
            const auto piece = remaining.first(rows);
            pass.tokens.insert(pass.tokens.end(), piece.begin(), piece.end());
            remaining = remaining.subspan(rows);
            pass.segments.push_back({p.lane, pos, offset, rows, pos == 0, p.final && remaining.empty(),
                                     first_tile, 1 + (rows - 1) / packed_tile_rows});
            for (std::uint32_t local = 0; local < rows;) {
                const auto n = std::min(packed_tile_rows, rows - local);
                pass.tiles.push_back({index, offset + local, n, local});
                local += n;
            }
            pos += rows;
        }
    }
    return passes;
}

} // namespace strix::serve
