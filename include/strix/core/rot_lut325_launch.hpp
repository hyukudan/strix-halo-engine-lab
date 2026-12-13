#pragma once

#include "strix/core/rot_lut325.hpp"

namespace strix::core::rot_lut325 {

// Row-major [inputs, top_k]. Empty ids select the dense path. With no
// coefficients the caller gets individual projections (gate/up). With
// coefficients, reduce slots in order (down). Slot inputs are [R,top_k,K]
// instead of the usual gather from [R,K].
struct Routes {
    std::span<const std::uint32_t> ids{};
    std::span<const float> coefficients{};
    bool slot_inputs{};
};

struct Plan {
    unsigned top_k{}, input_rows{}, projections{}, panels{}, steps{};
    std::size_t x_floats{}, output_floats{}, scratch_floats{};
    [[nodiscard]] explicit constexpr operator bool() const noexcept { return steps != 0; }
};

[[nodiscard]] constexpr Plan plan(Shape s, unsigned inputs, unsigned top_k = 0,
                                  bool slot_inputs = false, bool combine = false) noexcept {
    if (!s.bytes() || !inputs || inputs > kMaxInputs || top_k > s.experts ||
        (!top_k && (s.experts != 1 || slot_inputs || combine)) ||
        top_k > 65535U / inputs) return {};  // grid.y
    const auto slots = inputs * (top_k ? top_k : 1U);
    const auto rows = slot_inputs ? slots : inputs;
    const auto x = std::uint64_t{rows} * s.columns;
    const auto projected = std::uint64_t{slots} * s.rows;
    const auto scratch = x + (combine ? projected : 0U);
    if (scratch > SIZE_MAX / sizeof(float) || projected > SIZE_MAX / sizeof(float)) return {};
    return {top_k, rows, slots, s.rows / (kLanes / s.lanes()), s.groups() / s.lanes(),
            static_cast<std::size_t>(x), static_cast<std::size_t>(combine ? std::uint64_t{inputs} * s.rows : projected),
            static_cast<std::size_t>(scratch)};
}

[[nodiscard]] constexpr Plan plan(Shape shape, unsigned inputs, Routes routes) noexcept {
    if (!inputs || routes.ids.size() > 65535U || routes.ids.size() % inputs ||
        (!routes.coefficients.empty() && routes.coefficients.size() != routes.ids.size())) return {};
    return plan(shape, inputs, static_cast<unsigned>(routes.ids.size() / inputs),
                routes.slot_inputs, !routes.coefficients.empty());
}

// All spans here refer to device memory. Upload an admitted View's bytes
// unchanged. The caller retains the buffers through stream completion.
// scratch holds the rotated inputs and, for combine, the slot projections.
struct Launch {
    Shape shape;
    unsigned inputs;
    std::span<const std::uint8_t> image;
    std::span<const float> x;
    std::span<float> output;
    std::span<float> scratch;
    Routes routes{};

    [[nodiscard]] Plan checked_plan() const noexcept {
        const auto p = plan(shape, inputs, routes);
        if (!p || image.size() != shape.bytes() || x.size() != p.x_floats ||
            output.size() != p.output_floats || scratch.size() < p.scratch_floats) return {};
        const auto aligned = [](const void* ptr, unsigned n) {
            return ptr && reinterpret_cast<std::uintptr_t>(ptr) % n == 0;
        };
        if (!aligned(image.data(), kAlignment) || !aligned(scratch.data(), 16) ||
            !aligned(x.data(), alignof(float)) || !aligned(output.data(), alignof(float)) ||
            (p.top_k && !aligned(routes.ids.data(), alignof(std::uint32_t))) ||
            (!routes.coefficients.empty() && !aligned(routes.coefficients.data(), alignof(float)))) return {};
        const auto overlaps = [](auto a, auto b) {
            if (a.empty() || b.empty()) return false;
            const auto u = reinterpret_cast<std::uintptr_t>(a.data());
            const auto v = reinterpret_cast<std::uintptr_t>(b.data());
            return u <= v ? v - u < a.size_bytes() : u - v < b.size_bytes();
        };
        for (auto dest : {output, scratch.first(p.scratch_floats)})
            if (overlaps(dest, image) || overlaps(dest, x) || overlaps(dest, routes.ids) ||
                overlaps(dest, routes.coefficients)) return {};
        return overlaps(output, scratch.first(p.scratch_floats)) ? Plan{} : p;
    }
};

// CPU counterpart for the gather and ordered combine with host spans.
void moe(View matrix, std::span<const float> x, unsigned inputs, Routes routes, std::span<float> output);

}  // namespace strix::core::rot_lut325
