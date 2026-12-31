#pragma once

#include <cstddef>
#include <span>

namespace strix::moe::expert_group {

using Index = std::size_t;
inline constexpr Index padding = static_cast<Index>(-1);

struct Bucket {
    Index expert, begin, size, padded_size;
    constexpr bool operator==(const Bucket&) const = default;
};

struct Schedule {
    std::span<const Bucket> buckets;
    std::span<const Index> slots;    // grouped position -> original slot or padding
    std::span<const Index> inverse;  // original slot -> grouped position
    Index experts;
    Index multiple;
};

constexpr bool precedes(const Bucket& a, const Bucket& b) noexcept {
    return a.size != b.size ? a.size > b.size : a.expert < b.expert;
}

// All buffers must be disjoint. Scratch length declares the dense expert domain.
// On failure only scratch may change. Empty experts consume no output space.
// O(slots + experts + active^2 + padding rows), for small active sets.
constexpr bool build(std::span<const Index> ids, std::span<Index> scratch,
                     std::span<Bucket> buckets, std::span<Index> slots,
                     std::span<Index> inverse, Schedule& result,
                     Index multiple = 1) noexcept {
    if (!multiple || inverse.size() < ids.size()) return false;
    for (auto& count : scratch) count = 0;
    for (const auto id : ids) {
        if (id >= scratch.size()) return false;
        ++scratch[id];
    }

    Index active = 0, total = 0;
    for (const auto count : scratch) {
        if (!count) continue;
        if (++active > buckets.size() || count > slots.size() - total) return false;
        total += count;
        const Index extra = multiple - 1 - (count - 1) % multiple;
        if (extra > slots.size() - total) return false;
        total += extra;
    }

    Index used = 0;
    for (Index id = 0; id < scratch.size(); ++id) {
        const Index count = scratch[id];
        if (!count) continue;
        const Bucket b{id, 0, count, ((count - 1) / multiple + 1) * multiple};
        Index j = used++;
        while (j && precedes(b, buckets[j - 1])) {
            buckets[j] = buckets[j - 1];
            --j;
        }
        buckets[j] = b;
    }
    Index next = 0;
    for (auto& b : buckets.first(active)) {
        b.begin = next;
        scratch[b.expert] = next;  // reuse counts as write cursors
        next += b.padded_size;
        for (Index j = b.begin + b.size; j < next; ++j) slots[j] = padding;
    }
    for (Index i = 0; i < ids.size(); ++i) {
        const Index pos = scratch[ids[i]]++;
        slots[pos] = i;
        inverse[i] = pos;
    }
    result = {buckets.first(active), slots.first(total), inverse.first(ids.size()),
              scratch.size(), multiple};
    return true;
}

constexpr bool verify(std::span<const Index> ids, const Schedule& s) noexcept {
    if (!s.multiple || s.inverse.size() != ids.size()) return false;
    Index pos = 0, live = 0;
    for (Index i = 0; i < s.buckets.size(); ++i) {
        const auto& b = s.buckets[i];
        if (b.expert >= s.experts || !b.size || b.begin != pos ||
            b.padded_size > s.slots.size() - pos || b.padded_size < b.size ||
            b.padded_size % s.multiple || b.padded_size - b.size >= s.multiple ||
            (i && !precedes(s.buckets[i - 1], b))) return false;
        for (const auto& prior : s.buckets.first(i))
            if (prior.expert == b.expert) return false;
        for (Index j = 0; j < b.size; ++j, ++pos) {
            const Index slot = s.slots[pos];
            if (slot >= ids.size() || ids[slot] != b.expert || s.inverse[slot] != pos ||
                (j && slot <= s.slots[pos - 1])) return false;
        }
        live += b.size;
        for (Index j = b.size; j < b.padded_size; ++j)
            if (s.slots[pos++] != padding) return false;
    }
    // Inverse equality proves injectivity, so equal cardinality proves coverage.
    return pos == s.slots.size() && live == ids.size();
}

struct Tile {
    Index bm, bn, bk, split_k;
    constexpr bool operator==(const Tile&) const = default;
};

// Host prediction, one independently schedulable wave per tile. Preserve M reuse
// (one weight traversal for <=16 rows), then choose the widest N covering all
// units. If coverage is impossible, maximize available work at minimum N.
// Tail tiles are masked. Split only whole K tiles, with explicit reduction support.
// An all-zero result rejects invalid inputs.
constexpr Tile select_tile(Index cu_or_sm_count, Index wave_size, Index bucket_size,
                           Index out_dim, Index k_dim, Index max_split = 1) noexcept {
    if (!cu_or_sm_count || (wave_size != 32 && wave_size != 64) ||
        !bucket_size || !out_dim || !k_dim || !max_split) return {};
    const auto ceil_div = [](Index n, Index d) { return 1 + (n - 1) / d; };
    const Index bm = bucket_size < 16 ? bucket_size : 16;
    const Index bk = k_dim < wave_size ? k_dim : wave_size;
    const Index target = ceil_div(cu_or_sm_count, ceil_div(bucket_size, bm));
    for (Index width = wave_size * 4; ; width /= 2) {
        const Index bn = out_dim < width ? out_dim : width;
        const Index needed = ceil_div(target, ceil_div(out_dim, bn));
        if (needed == 1) return {bm, bn, bk, 1};
        if (width == wave_size) {
            const Index blocks = ceil_div(k_dim, bk);
            const Index limit = blocks < max_split ? blocks : max_split;
            return {bm, bn, bk, needed < limit ? needed : limit};
        }
    }
}

}  // namespace strix::moe::expert_group
