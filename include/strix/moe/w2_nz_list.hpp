#pragma once

#include <strix/moe/w2_col_readers.hpp>

namespace strix::moe {

// Packed W1 ballots [slots, ceil(mid/32)], low bit first, after storage
// rounding. Map active slots to [0, unique), inactive slots to ~0U.
// A null map means one list per slot. Output buffers are disjoint from
// inputs and sized [unique, capacity] and [unique] respectively.
struct NzUnionArgs {
    const std::uint32_t* masks;
    const unsigned* slot_to_list;
    unsigned slots, unique, mid;
    std::uint16_t* idx;
    std::uint16_t* count;
    unsigned capacity;
    unsigned dense_at = 0; // First count to scan instead. Zero means mid.
};

namespace detail {

// One independent writer per expert. A count of mid always selects the
// full scan, even if the buffer could hold the entire dense union.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline void build_nz_row(NzUnionArgs a, unsigned row) {
    if (row >= a.unique || !a.count) return;
    a.count[row] = static_cast<std::uint16_t>(a.mid > 65535U ? 65535U : a.mid);
    if (!a.mid || a.mid > 65535U || !a.idx || !a.masks) return;

    unsigned members[32];
    unsigned m = 0;
    for (unsigned s = 0; s < a.slots; ++s) {
        if ((a.slot_to_list ? a.slot_to_list[s] : s) != row) continue;
        if (m == 32) return;
        members[m++] = s;
    }

    const unsigned words = (a.mid + 31) / 32;
    unsigned n = 0;
    for (unsigned w = 0; w < words; ++w) {
        std::uint32_t bits = 0;
        for (unsigned i = 0; i < m; ++i)
            bits |= a.masks[std::size_t(members[i]) * words + w];
        const unsigned left = a.mid - w * 32;
        if (left < 32) bits &= (1U << left) - 1;
        while (bits) {
            if (n == a.capacity || n + 1 == a.mid || n + 1 == a.dense_at) return;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const unsigned bit = static_cast<unsigned>(__ffs(static_cast<int>(bits)) - 1);
#else
            unsigned bit = 0;
            while (((bits >> bit) & 1U) == 0) ++bit;
#endif
            a.idx[std::size_t(row) * a.capacity + n++] =
                static_cast<std::uint16_t>(w * 32 + bit);
            bits &= bits - 1;
        }
    }
    a.count[row] = static_cast<std::uint16_t>(n);
}

} // namespace detail

inline NzView build_nz_union_list(NzUnionArgs a) {
    for (unsigned row = 0; row < a.unique; ++row)
        detail::build_nz_row(a, row);
    return {a.idx, a.count, a.slot_to_list, a.capacity};
}

} // namespace strix::moe
