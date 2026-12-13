#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace strix::pair {

// For an explicit comparison, preserve the one-node tile and require at
// least two complete windows so there is stage overlap and no retiled tail.
[[nodiscard]] inline std::uint64_t fixed_prefill_windows(std::uint64_t prompt, std::uint32_t rows) {
    if (rows == 0U || prompt / rows < 2U || prompt % rows != 0U)
        throw std::invalid_argument("pair prefill requires at least two complete native tiles");
    return prompt / rows;
}

// The pair owns complete native frames. The decoder owns the untouched
// suffix, provided the engine's solo cursor confirms the same boundary.
[[nodiscard]] inline std::uint64_t native_prefill_prefix(std::uint64_t prompt, std::uint32_t rows) {
    if (rows == 0U) throw std::invalid_argument("pair prefill requires a native tile");
    return prompt / rows < 2U ? 0U : prompt - prompt % rows;
}

// A frame is a physical tiled unit. A serial row contributes to the cursor
// position but has no seam. Keep its count so callers can reject such a plan
// before either rank starts the pipe.
struct PrefillFramePlan {
    std::uint64_t units = 0, rows = 0, serial_rows = 0, identity = 1469598103934665603ULL;
    std::vector<std::uint64_t> unit_rows;

    void append(std::uint64_t begin, std::uint64_t end, std::uint32_t owner_rows, bool merged) {
        if ((next_ && begin != *next_) || end <= begin || owner_rows == 0U)
            throw std::invalid_argument("pair prefill: invalid cursor unit");
        const auto count = end - begin;
        if (owner_rows != 1U) unit_rows.push_back(count);
        if (!next_) starts_at_zero_ = begin == 0U;
        next_ = end;
        if (owner_rows == 1U) {
            serial_rows += count;
            return;
        }
        ++units;
        rows += count;
        partial_owner_ |= merged || count != owner_rows;
        for (const auto word : {begin, end, std::uint64_t{owner_rows}, std::uint64_t{merged}})
            identity = (identity ^ word) * 1099511628211ULL;
    }

    void check_frame(std::uint64_t sequence, std::uint64_t count) const {
        if (sequence >= units || count != unit_rows[sequence])
            throw std::logic_error("pair prefill: execution left the agreed frame plan");
    }

    // The cursor ran the frame schedule the route chose: a first frame of `first` rows (0: none), then `frame`-row
    // frames, then at most the remainder's units (each shorter than a frame). Both ranks check their own cold plan.
    void check_frame_schedule(std::uint32_t frame, std::uint32_t first) const {
        if (frame == 0U || serial_rows || !starts_at_zero_ || unit_rows.empty())
            throw std::invalid_argument("pair prefill cursor left the frame schedule");
        std::size_t at = 0;
        if (first != 0U && first < frame && rows > first) {
            if (unit_rows[0] != first) throw std::invalid_argument("pair prefill cursor changed the short first frame");
            at = 1;
        }
        bool remainder = false;
        for (; at < unit_rows.size(); ++at) {
            if (unit_rows[at] > frame || (remainder && unit_rows[at] == frame))
                throw std::invalid_argument("pair prefill cursor changed the frame schedule");
            remainder |= unit_rows[at] < frame;
        }
    }

    void check_fixed_tiles(std::uint64_t prompt, std::uint32_t tile) const {
        if (units != fixed_prefill_windows(prompt, tile) || serial_rows || !starts_at_zero_ ||
            next_ != prompt || partial_owner_ ||
            !std::ranges::all_of(unit_rows, [tile](std::uint64_t count) { return count == tile; }))
            throw std::invalid_argument("pair prefill cursor changed the fixed native tile schedule");
    }

private:
    std::optional<std::uint64_t> next_;
    bool starts_at_zero_ = false, partial_owner_ = false;
};

} // namespace strix::pair
