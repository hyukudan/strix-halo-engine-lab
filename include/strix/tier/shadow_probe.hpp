#pragma once

#include <cstddef>
#include <cstdint>

namespace strix::tier {

struct ShadowProbePolicy {
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr unsigned tier(unsigned file_misses) {
        return file_misses >= 4 ? 2 : file_misses >= 2 ? 1 : 0;
    }

    // Older device views expose slot readiness only. A missing slot can
    // still be a RAM hit, so it cannot safely stand in for a file miss.
    template<class View>
    static const std::uint32_t* counters(const View& view) {
        if constexpr (requires { view.file_misses; }) return view.file_misses;
        return nullptr;
    }
};

// Read-only sources. Only the side stream's prediction buffers are writable.
struct ShadowInputs {
    const float *residual{}, *mix{}, *shared{}, *norm{}, *router{}, *bias{};
    const std::uint8_t *band{}, *ring{};
    const std::uint64_t* pos{};
    std::size_t pitch{};
    unsigned capacity{}, hidden{}, experts{};
    const std::int32_t* frozen{};
    const std::uint32_t* ids{};
    const float *weights{}, *raw{};
    unsigned top_k{};
};

}  // namespace strix::tier
