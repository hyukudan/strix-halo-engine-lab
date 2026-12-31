#pragma once

#include <strix/moe/w2_pair_packed.cuh>
#if defined(__HIPCC__)
#include <strix/core/moe_wave32_gemv.cuh>
#include <strix/hip/legacy_intrinsics.hpp>

namespace strix::moe {
struct PairDot32 {
    float xl;
    float sums[4]{};

    static __device__ __forceinline__ unsigned vote(float x) {
        return STRIX_HIP_BALLOT32(x != 0.f);
    }

    __device__ __forceinline__ void add(unsigned t, unsigned codes) {
        const float x = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(xl), int(t)));
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            sums[i] = fmaf(core::moe_wave32::e2m1_lut(codes >> (8*i)), x, sums[i]);
    }

    __device__ __forceinline__ float result(unsigned i) const { return sums[i]; }
};

template<class... Route>
__device__ __forceinline__ void packed_down(const std::uint8_t* codes, const std::uint8_t* exps,
                                            const float* x, float* y, unsigned mid,
                                            unsigned width, const unsigned* ids, Route... route) {
    w2_pair_detail::routed_four<PairDot32, 2>(codes, exps, x, y, mid, width, ids, route...);
}
} // namespace strix::moe
#endif
