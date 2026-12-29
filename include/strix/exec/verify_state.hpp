#pragma once

#include <cstddef>

namespace strix::exec {

// The final row updates the live bank in place. Intermediate rows occupy
// successive banks skipping live, so a shorter round can follow any rejection.
// With two rows the only possible rejection exchanges the two banks.
struct VerifyState {
    unsigned live = 0;

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr unsigned snapshot(unsigned row) const {
        return row + unsigned(row >= live);
    }

    // Caller validates 1 <= kept <= total <= allocated bank count.
    constexpr void commit(unsigned kept, unsigned total) {
        if (kept < total) live = snapshot(kept - 1U);
    }

    template<class T>
    constexpr T* current(T* base, std::size_t stride) const {
        return base + live * stride;
    }
};

} // namespace strix::exec
