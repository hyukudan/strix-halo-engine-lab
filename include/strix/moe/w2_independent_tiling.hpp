#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_W2_TILE_HD __host__ __device__
#else
#define STRIX_W2_TILE_HD
#endif

namespace strix::moe {

namespace independent_tiling {
using Count = std::uint64_t;

struct Device {
    Count units, l2_bytes;
};

struct Tile {
    Count bm, bn, bk, split_k;
};

struct Problem {
    Count hidden, intermediate;
    const Count* rows; // Per expert, including empty buckets.
    Count experts;
    Device device;
    Count w1_reads = 2; // Fused gate + up, or 1 for up only.
    Count block_elements = 32, block_bytes = 17; // MXFP4 including scale.
    Count input_bytes = 2, output_bytes = 2, partial_bytes = 4;
};

enum class Status { ok, invalid_problem, invalid_tile, overflow };

struct Score {
    Tile tile{};
    Count weight_bytes{}, activation_bytes{}, store_bytes{}, reduction_bytes{}, bytes{};
    Count blocks{}, waves{}, slots{}; // Utilization = blocks / slots.
    Count panel_bytes{}; // One full A+B panel per block.
    bool wave_fits_l2{};
    Count numerator{}, denominator{}; // bytes / utilization
};

struct Plan {
    Status status = Status::invalid_problem;
    Score w1{}, w2{};
};

namespace detail {
STRIX_W2_TILE_HD constexpr bool multiply(Count& x, Count y) noexcept {
    if (y && x > UINT64_MAX / y) return false;
    x *= y;
    return true;
}

STRIX_W2_TILE_HD constexpr bool add(Count& x, Count y) noexcept {
    if (x > UINT64_MAX - y) return false;
    x += y;
    return true;
}

STRIX_W2_TILE_HD constexpr Count ceil_div(Count x, Count y) noexcept {
    return x / y + (x % y != 0);
}

STRIX_W2_TILE_HD constexpr Count gcd(Count a, Count b) noexcept {
    while (b) {
        const Count r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Compare positive fractions by successive reciprocals without cross products.
STRIX_W2_TILE_HD constexpr bool less(Count a, Count b, Count c, Count d) noexcept {
    for (;;) {
        if (a / b != c / d) return a / b < c / d;
        const Count r = a % b, s = c % d;
        if (!r || !s) return r == 0 && s != 0;
        a = d;
        d = r;
        c = b;
        b = s;
    }
}

STRIX_W2_TILE_HD constexpr bool better(const Score& x, const Score& y) noexcept {
    if (!y.blocks) return true;
    if (x.numerator != y.numerator || x.denominator != y.denominator)
        return less(x.numerator, x.denominator, y.numerator, y.denominator);
    if (x.bytes != y.bytes) return x.bytes < y.bytes;
    if (x.wave_fits_l2 != y.wave_fits_l2) return x.wave_fits_l2;
    const Tile a = x.tile, b = y.tile;
    if (a.split_k != b.split_k) return a.split_k < b.split_k;
    if (a.bk != b.bk) return a.bk > b.bk;
    if (a.bm != b.bm) return a.bm < b.bm;
    return a.bn < b.bn;
}

// Logical traffic with masked edges. Each M tile reads the expert weights,
// each N tile reads the input once. Disjoint K splits write and reread one
// partial per projection before the final fused store. No assumed cache hits.
STRIX_W2_TILE_HD constexpr Status evaluate(const Problem& p, Tile t, Count n,
                                           Count k, Count reads, Score& s) noexcept {
    if (!t.bm || !t.bn || !t.bk || !t.split_k || t.bk % p.block_elements ||
        t.split_k > ceil_div(k, t.bk)) return Status::invalid_tile;
    s.tile = t;
    Count rows = 0, tiles = 0;
    for (Count i = 0; i < p.experts; ++i) {
        if (!add(rows, p.rows[i]) || !add(tiles, ceil_div(p.rows[i], t.bm)))
            return Status::overflow;
    }
    if (!rows) return Status::invalid_problem;
    const Count columns = ceil_div(n, t.bn);
    s.blocks = tiles;
    if (!multiply(s.blocks, columns) || !multiply(s.blocks, t.split_k))
        return Status::overflow;
    s.waves = ceil_div(s.blocks, p.device.units);
    s.slots = s.waves;
    if (!multiply(s.slots, p.device.units)) return Status::overflow;

    s.weight_bytes = k / p.block_elements;
    s.activation_bytes = rows;
    s.store_bytes = rows;
    if (!multiply(s.weight_bytes, p.block_bytes) || !multiply(s.weight_bytes, n) ||
        !multiply(s.weight_bytes, reads) || !multiply(s.weight_bytes, tiles) ||
        !multiply(s.activation_bytes, k) || !multiply(s.activation_bytes, columns) ||
        !multiply(s.activation_bytes, p.input_bytes) || !multiply(s.store_bytes, n))
        return Status::overflow;
    if (t.split_k > 1) {
        s.reduction_bytes = s.store_bytes;
        if (!multiply(s.reduction_bytes, t.split_k) || !multiply(s.reduction_bytes, reads) ||
            !multiply(s.reduction_bytes, p.partial_bytes) || !multiply(s.reduction_bytes, 2))
            return Status::overflow;
    }
    if (!multiply(s.store_bytes, p.output_bytes) || !add(s.bytes, s.weight_bytes) ||
        !add(s.bytes, s.activation_bytes) || !add(s.bytes, s.store_bytes) ||
        !add(s.bytes, s.reduction_bytes)) return Status::overflow;

    // Conservative capacity tie-break, one concurrent block per active unit.
    Count weights = t.bk / p.block_elements;
    s.panel_bytes = t.bm;
    if (!multiply(weights, t.bn) || !multiply(weights, p.block_bytes) ||
        !multiply(weights, reads) || !multiply(s.panel_bytes, t.bk) ||
        !multiply(s.panel_bytes, p.input_bytes) || !add(s.panel_bytes, weights))
        return Status::overflow;
    const Count active = s.blocks < p.device.units ? s.blocks : p.device.units;
    s.wave_fits_l2 = s.panel_bytes <= p.device.l2_bytes / active;
    const Count g = gcd(s.slots, s.blocks);
    const Count h = gcd(s.bytes, s.blocks / g);
    s.denominator = s.blocks / g / h;
    s.numerator = s.bytes / h;
    return multiply(s.numerator, s.slots / g) ? Status::ok : Status::overflow;
}
} // namespace detail
} // namespace independent_tiling

// Common candidate set, independent minima. Refuse the entire search on any
// malformed or unrepresentable score so a partial winner cannot escape.
[[nodiscard]] STRIX_W2_TILE_HD constexpr independent_tiling::Plan
w2_independent_tiling(const independent_tiling::Problem& p,
                      const independent_tiling::Tile* candidates,
                      std::uint64_t count) noexcept {
    using namespace independent_tiling;
    if (!p.hidden || !p.intermediate || !p.rows || !p.experts || !p.device.units ||
        !p.device.l2_bytes || (p.w1_reads != 1 && p.w1_reads != 2) ||
        !p.block_elements || !p.block_bytes || !p.input_bytes || !p.output_bytes ||
        !p.partial_bytes || p.hidden % p.block_elements || p.intermediate % p.block_elements ||
        !candidates || !count) return {};
    Plan result{Status::ok};
    for (Count i = 0; i < count; ++i) {
        Score up{}, down{};
        const auto a = independent_tiling::detail::evaluate(
            p, candidates[i], p.intermediate, p.hidden, p.w1_reads, up);
        if (a != Status::ok) return Plan{a};
        const auto b = independent_tiling::detail::evaluate(
            p, candidates[i], p.hidden, p.intermediate, 1, down);
        if (b != Status::ok) return Plan{b};
        if (independent_tiling::detail::better(up, result.w1)) result.w1 = up;
        if (independent_tiling::detail::better(down, result.w2)) result.w2 = down;
    }
    return result;
}

} // namespace strix::moe

#undef STRIX_W2_TILE_HD
