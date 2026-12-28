#pragma once
#include "strix/attn/hybrid_rope.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROW_HD __host__ __device__ inline
#else
#define STRIX_ROW_HD inline
#endif

namespace strix::attn {

// A decode row can be materialized. Long spans instead carry the position
// stream and one double per pair. Group positions round down before scaling.
template<class Row>
struct HybridRows {
    const Row* rows = nullptr;
    const std::uint64_t* positions = nullptr;
    const RopeFreqs32* frequencies = nullptr;
    std::uint64_t mask = ~std::uint64_t{0};

    HybridRows(const Row* data = nullptr) : rows(data) {}
    HybridRows(const std::uint64_t* pos, const RopeFreqs32* freq, bool grouped = false)
        : positions(pos), frequencies(freq), mask(grouped ? ~std::uint64_t{1} : ~std::uint64_t{0}) {}
    HybridRows operator+(std::size_t first) const {
        auto result = *this;
        if (rows) result.rows += first;
        else result.positions += first;
        return result;
    }
    struct Rotation {
        const Row* row;
        const RopeFreqs32* freq;
        std::uint64_t position;
        STRIX_ROW_HD void pair(unsigned index, float& c, float& s) const {
            if (row) { c = row->c[index]; s = row->s[index]; return; }
            RopePhase{freq, position}.pair(index, c, s);
        }
    };
    STRIX_ROW_HD Rotation operator[](std::size_t i) const {
        return {rows ? rows + i : nullptr, frequencies, rows ? 0U : positions[i] & mask};
    }
};

} // namespace strix::attn
#undef STRIX_ROW_HD
