#pragma once

#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::weight::rot_lut::mixed {

struct Arena {
    unsigned width;
    std::size_t slot_bytes{};  // W1 followed by W2 for one expert
    std::size_t slots{};
    std::size_t bytes{};
};

struct Layer {
    std::size_t arena;
    std::size_t first_slot;
};

struct Plan {
    std::array<Arena, 3> arenas{{{225}, {275}, {325}}};
    std::vector<Layer> layers;
    std::size_t total_bytes{};
    double bpw{};
};

// Full residency, payload only. Local slot numbers follow input layer order
// within each width. File headers and TierStream control storage are separate.
[[nodiscard]] inline Plan plan(std::span<const unsigned> widths, std::uint32_t rows,
                               std::uint32_t columns, std::uint32_t experts) {
    if (widths.empty() || !experts) throw std::invalid_argument("rot-lut: empty pack");
    Plan result;
    const auto stride = [=]<class Shape>() {
        const auto w1 = Shape{rows, columns}.bytes();
        const auto w2 = Shape{columns, rows}.bytes();
        if (!w1 || !w2) throw std::invalid_argument("rot-lut: invalid pair shape");
        if (w1 > SIZE_MAX - w2) throw std::overflow_error("rot-lut: slot overflow");
        return w1 + w2;
    };
    result.arenas[0].slot_bytes = stride.template operator()<core::rot_lut225::Shape>();
    result.arenas[1].slot_bytes = stride.template operator()<core::rot_lut275::Shape>();
    result.arenas[2].slot_bytes = stride.template operator()<core::rot_lut325::Shape>();
    for (const auto width : widths) {
        std::size_t index = 0;
        while (index < result.arenas.size() && result.arenas[index].width != width) ++index;
        if (index == result.arenas.size()) throw std::invalid_argument("rot-lut: unsupported width");
        auto& arena = result.arenas[index];
        if (experts > (SIZE_MAX - result.total_bytes) / arena.slot_bytes)
            throw std::overflow_error("rot-lut: arena total overflow");
        result.layers.push_back({index, arena.slots});
        arena.slots += experts;
        arena.bytes += experts * arena.slot_bytes;
        result.total_bytes += experts * arena.slot_bytes;
    }
    result.bpw = 8.0 * static_cast<double>(result.total_bytes) /
                 (2.0 * rows * columns * experts * static_cast<double>(widths.size()));
    return result;
}

// The backend returns an owning RAII handle, success flag and actual layout.
// Any failed or partial allocation unwinds all earlier arenas.
template<class Handle>
struct Allocation {
    Handle handle;
    bool success;
    std::size_t slots;
    std::size_t slot_bytes;
};

template<class Allocate>
[[nodiscard]] auto allocate(const Plan& layout, Allocate request) {
    using Receipt = decltype(request(layout.arenas.front()));
    std::array<Receipt, 3> allocations{};
    for (std::size_t i = 0; i < layout.arenas.size(); ++i) {
        const auto& arena = layout.arenas[i];
        if (!arena.slots) continue;
        auto receipt = request(arena);
        if (!receipt.success || !receipt.handle || receipt.slots != arena.slots ||
            receipt.slot_bytes != arena.slot_bytes)
            throw std::runtime_error("rot-lut: failed or mismatched arena for width " + std::to_string(arena.width));
        allocations[i] = std::move(receipt);
    }
    return allocations;
}

}  // namespace strix::weight::rot_lut::mixed
