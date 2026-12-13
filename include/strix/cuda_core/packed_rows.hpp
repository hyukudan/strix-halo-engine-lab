#pragma once

#include <cstdint>

namespace strix::cuda_core {

// Prefix ends for up to four independent row projections. An empty interval
// represents a direct writer with no reduction blocks.
struct PackedRows {
    static constexpr unsigned capacity = 4;
    unsigned end[capacity]{};
    unsigned size{};

    constexpr bool append(unsigned groups, unsigned splits) {
        const auto next = blocks() + static_cast<std::uint64_t>(groups) * splits;
        if (size == capacity || next > 0x7fffffffU) return false;
        end[size++] = static_cast<unsigned>(next);
        return true;
    }
    constexpr unsigned blocks() const { return size ? end[size - 1U] : 0U; }

    struct Block { unsigned job, local; };
#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr Block locate(unsigned x) const {
        unsigned job = 0, begin = 0;
        for (unsigned i = 0; i + 1U < capacity; ++i) {
            if (i + 1U < size && x >= end[i]) {
                job = i + 1U;
                begin = end[i];
            }
        }
        return {job, x - begin};
    }
};

}  // namespace strix::cuda_core
