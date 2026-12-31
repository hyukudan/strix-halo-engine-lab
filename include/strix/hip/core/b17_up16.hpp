#pragma once

namespace strix::hip::core::b17 {

#if defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
float fast_up16(float v) {
    // Match fmaxf(v, 0), including NaNs. At x=5 even the squared
    // result exceeds the FP16 midpoint 255.9375.
    if (!(v > 0.0f)) return 0.0f;
    if (v >= 80.0f) return 256.0f;

    // Avoid cancellation near zero. For x=v/16 < 1/16 the first
    // omitted term relative to x is at most 2*(1/16)^4/15.
    float y;
    if (v < 1.0f) {
        y = v * (1.0f - v * v * (1.0f / 768.0f));
    } else {
        const float z = v * (2.0f * 1.4426950408889634f / 16.0f);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const float inv = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(z));
#else
        // CPU numerical model, without hardware approximation errors.
        const float inv = 1.0f / (1.0f + __builtin_exp2f(z));
#endif
        y = 16.0f - 32.0f * inv;
    }
    return y * y;
}

#if defined(__HIPCC__)
// Only selected for REGW Up with a uniform clamp of 16.
template<class Ops>
struct FastUp16Ops : Ops {
    template<bool Up>
    static __device__ __forceinline__ void store(void *out, __SIZE_TYPE__ idx, float v, float) {
        static_assert(Up);
        static_cast<_Float16 *>(out)[idx] = static_cast<_Float16>(fast_up16(v));
    }
};
#endif

} // namespace strix::hip::core::b17
