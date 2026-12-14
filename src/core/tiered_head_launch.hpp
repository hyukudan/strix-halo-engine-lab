#pragma once

#include "core/byte_range.hpp"
#include "core/tiered_head_math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::core::tiered_head {

// Borrowed device pointers. The plane and its native image must be the same
// immutable binding. A different checkpoint, row order or format needs a rebuild.
struct Image {
    Shape shape;
    Layout layout;
    const std::uint8_t* weights;
    const std::uint32_t* masks;
    const std::uint16_t* scales;
    const Radius* radii;
    const std::uint32_t* ids;
    float checked_softcap = 0.0F;  // Nonzero only after the backend's monotonicity check.
};

inline constexpr unsigned tile = 4096U;
inline constexpr unsigned threads = 256U;
inline constexpr unsigned waves = 4U;
constexpr unsigned tiles(unsigned rows) { return (rows + tile - 1U) / tile; }

struct Candidate { unsigned key, id; float upper; };
struct Workspace {
    detail::Norms* norms;
    detail::Activation* activations;
    Estimate* estimates;
    Candidate* local;
    float* omitted;
    unsigned* ids;
    float* logits;
    Receipt* receipts;
};

struct Scratch {
    std::size_t norms, activations, estimates, local, omitted, ids, logits, receipts, bytes;
};

// The native row pitch is always V. On a certified lane only the first M
// slots are live and use the explicit ids. On replay all V slots are live
// in vocabulary order. No caller ever reads proposals as native logits.
constexpr Scratch scratch_layout(Layout layout, unsigned lanes) {
    if (!lanes || lanes > max_lanes || !layout.rows || layout.rows >= (1U << 30U) ||
        !layout.width || layout.width > max_width || layout.width % group ||
        layout.hot > layout.rows || !layout.shortlist || layout.shortlist > std::min(max_shortlist, layout.rows))
        return {};
    Scratch s{};
    const auto reserve = [&](std::size_t row_bytes) {
        const auto offset = s.bytes;
        s.bytes += (row_bytes * lanes + 255U) / 256U * 256U;
        return offset;
    };
    s.norms = reserve(sizeof(detail::Norms));
    s.activations = reserve(sizeof(detail::Activation) * layout.groups());
    s.estimates = reserve(sizeof(Estimate) * layout.rows);
    s.local = reserve(sizeof(Candidate) * tiles(layout.rows) * layout.shortlist);
    s.omitted = reserve(sizeof(float) * tiles(layout.rows));
    s.ids = reserve(sizeof(unsigned) * layout.shortlist);
    s.logits = reserve(sizeof(float) * layout.rows);
    s.receipts = reserve(sizeof(Receipt));
    return s;
}

struct Launch {
    Image image;
    const float* x;
    unsigned lanes, stride;
    std::uint8_t* scratch;
    std::size_t bytes;
    TokenSamplingPolicy policy{};

    [[nodiscard]] Workspace workspace() const noexcept {
        const auto s = scratch_layout(image.layout, lanes);
        return {reinterpret_cast<detail::Norms*>(scratch + s.norms),
                reinterpret_cast<detail::Activation*>(scratch + s.activations),
                reinterpret_cast<Estimate*>(scratch + s.estimates),
                reinterpret_cast<Candidate*>(scratch + s.local), reinterpret_cast<float*>(scratch + s.omitted),
                reinterpret_cast<unsigned*>(scratch + s.ids), reinterpret_cast<float*>(scratch + s.logits),
                reinterpret_cast<Receipt*>(scratch + s.receipts)};
    }
};

inline bool valid(const Launch& launch) noexcept {
    const auto& p = launch.image;
    const auto l = p.layout;
    const auto bytes = scratch_layout(l, launch.lanes).bytes;
    const auto aligned = [](const void* ptr, unsigned a) {
        return ptr && reinterpret_cast<std::uintptr_t>(ptr) % a == 0U;
    };
    if (!bytes || bytes > launch.bytes || !supported(p.shape) || p.checked_softcap != p.shape.softcap ||
        p.shape.rows != l.rows || p.shape.width != l.width ||
        launch.stride < l.width || launch.stride % 4U != 0U || !aligned(launch.x, 16U) ||
        !aligned(launch.scratch, 256U) || !aligned(p.weights, 16U) || !aligned(p.masks, 16U) ||
        !aligned(p.scales, 2U) || !aligned(p.radii, 4U) || (p.ids && !aligned(p.ids, 4U))) return false;
    const ByteRange scratch{launch.scratch, bytes};
    if (!byte_range_valid(scratch)) return false;
    const auto readable = [&](ByteRange range) {
        return byte_range_valid(range) && !byte_ranges_overlap(range, scratch);
    };
    const auto x_count = std::size_t{launch.lanes - 1U} * launch.stride + l.width;
    return readable({launch.x, x_count * sizeof(float)}) &&
           readable({p.weights, p.shape.row_bytes * l.rows}) &&
           readable({p.masks, l.words() * sizeof(unsigned)}) &&
           readable({p.scales, l.scales() * sizeof(std::uint16_t)}) &&
           readable({p.radii, sizeof(Radius) * l.rows}) && (!p.ids || readable({p.ids, sizeof(unsigned) * l.rows}));
}

// These are the kernel arguments of both backends. Only the validated host
// launch carries a sampling policy. Logarithms in the cutoff are host-side.
struct Args {
    Image image;
    Workspace work;
    const float* x;
    unsigned lanes, stride, tile_count;
    Filter filter;
};

}  // namespace strix::core::tiered_head
