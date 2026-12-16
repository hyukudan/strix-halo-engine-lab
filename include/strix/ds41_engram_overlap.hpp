#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::ds41 {

// The packed projection already has four independent output quarters. Finish one
// quarter before starting another so its unpacked weights survive between gaps.
struct EngramOverlap {
    static constexpr unsigned slice = 128, capacity = 2048, quarters = 4;
    unsigned start = 0, rows = 0, piece = 0, done = 0;
    std::vector<std::uint32_t> tokens;

    struct Slice { unsigned layer, quarter, row; };
    // Called only for an admitted, nonempty piece. layer == layer count ends submission.
    [[nodiscard]] Slice next() const {
        const unsigned block = done / piece;
        return {block / quarters, block % quarters, done % piece};
    }
    [[nodiscard]] unsigned prefix(unsigned layer, unsigned quarter) const {
        const auto offset = (layer * quarters + quarter) * piece;
        return done > offset ? std::min(piece, done - offset) : 0U;
    }
    template<class Requests>
    [[nodiscard]] bool matches(unsigned position, std::span<const std::uint32_t> input,
                               const Requests& expected, const Requests& actual) const {
        return done && position && position == start && std::ranges::equal(tokens, input) &&
            std::ranges::equal(expected, actual, [](const auto& a, const auto& b) {
                return a.table == b.table && a.row == b.row;
            });
    }
    // WMMA scans the whole piece for FP16 overflow. A sliced scan must make
    // the same decision. Finite E4M3 magnitudes <= 448 scaled by <= 2^7 fit.
    static bool safe(std::span<const std::uint8_t> bytes) {
        if (bytes.size() % 264U) return false;
        for (std::size_t i = 0; i < bytes.size(); i += 264U) {
            for (unsigned j = 256; j < 264; ++j)
                if (bytes[i + j] > 134U) return false;
            for (unsigned j = 0; j < 256; ++j)
                if ((bytes[i + j] & 127U) == 127U) return false;
        }
        return true;
    }
};

}  // namespace strix::ds41
