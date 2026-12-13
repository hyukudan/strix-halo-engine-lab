#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::spec {

// A resident reader also accepts the host path. One host-only reader in a
// grouped pass requires host rows for the entire pass.
enum class TapRequest { none, resident, host };
[[nodiscard]] constexpr TapRequest merge(TapRequest a, TapRequest b) { return std::max(a, b); }

// Borrowed from one prefill pass until the next pass. Only the accelerator
// binding dereferences data. The producer owns its queue and ready event.
struct DeviceTapRows {
    const float* data = nullptr;
    std::size_t rows = 0, width = 0;
    void* ready = nullptr;
    void* producer = nullptr;

    [[nodiscard]] explicit operator bool() const noexcept { return data != nullptr; }
    [[nodiscard]] bool valid() const noexcept {
        return data && ready && producer && rows && width &&
               rows <= std::numeric_limits<std::size_t>::max() / sizeof(float) / width;
    }
    [[nodiscard]] DeviceTapRows slice(std::size_t first, std::size_t count) const {
        if (!valid() || !count || first >= rows || count > rows - first)
            throw std::invalid_argument("invalid device tap range");
        return {data + first * width, count, width, ready, producer};
    }
};

struct PromptGroup {
    std::span<const float> taps;
    DeviceTapRows device;
    std::span<const float> hidden;
    std::span<const std::uint32_t> next;
    std::span<const std::uint64_t> positions;
    bool first, last;
};

// Hidden can be absent, one final row, or one row per position. A single
// target transaction covers all groups. The first projection must succeed
// before commit and no group may publish until commit succeeds.
struct PromptRows {
    std::size_t tap_width, hidden_width;
    std::span<const float> taps;
    DeviceTapRows device;
    std::span<const float> hidden;

    void validate(std::size_t rows, TapRequest request, bool finite_checked) const {
        const auto whole = [rows](std::size_t values, std::size_t width) {
            return width && values % width == 0U && values / width == rows;
        };
        if (!rows || !tap_width || !hidden_width ||
            (!hidden.empty() && hidden.size() != hidden_width && !whole(hidden.size(), hidden_width)))
            throw std::invalid_argument("invalid prompt row layout");
        if (device) {
            if (!device.valid() || !finite_checked || request == TapRequest::host || !taps.empty() ||
                device.rows != rows || device.width != tap_width)
                throw std::invalid_argument("invalid resident prompt taps");
            return;
        }
        if (!whole(taps.size(), tap_width) && !(request == TapRequest::none && taps.empty()))
            throw std::invalid_argument("invalid prompt taps");
        if (!finite_checked)
            for (float value : taps)
                if (!std::isfinite(value)) throw std::invalid_argument("nonfinite backend taps");
    }

    template<unsigned Block, class Stage, class Commit, class Publish, class Discard>
    void append(std::uint64_t position, std::span<const std::uint32_t> next,
                Stage stage, Commit commit, Publish publish, Discard discard) const {
        static_assert(Block > 0U);
        if (next.empty() || next.size() > std::numeric_limits<std::uint64_t>::max() - position)
            throw std::invalid_argument("invalid prompt positions");
        validate(next.size(), TapRequest::none, true); // guard all subspans even for direct callers
        std::array<std::uint64_t, Block> positions;
        try {
            for (std::size_t offset = 0; offset < next.size();) {
                const auto count = std::min<std::size_t>(Block, next.size() - offset);
                const bool first = offset == 0U, last = offset + count == next.size();
                for (std::size_t i = 0; i < count; ++i) positions[i] = position + offset + i;
                const auto group_hidden = hidden.size() > hidden_width ? hidden.subspan(offset * hidden_width, count * hidden_width)
                                        : last ? hidden : std::span<const float>{};
                stage(PromptGroup{taps.empty() ? taps : taps.subspan(offset * tap_width, count * tap_width),
                                  device ? device.slice(offset, count) : DeviceTapRows{}, group_hidden,
                                  next.subspan(offset, count), {positions.data(), count}, first, last});
                if (first) commit();
                publish();
                offset += count;
            }
        } catch (...) {
            discard();
            throw;
        }
    }
};

}  // namespace strix::spec
