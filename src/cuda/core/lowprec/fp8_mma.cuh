#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core::lowprec {

// The same m16n8k32 register layout is used by the dense and attention bodies.
// The architecture-specific form keeps the established SM120 dense instruction.
template <bool AIsE5M2 = false, bool BIsE5M2 = false, bool UseSm120Kind = false>
__device__ __forceinline__ void mma_fp8(float (&acc)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#define STRIX_FP8_MMA(kind, atype, btype) \
    asm volatile("mma.sync.aligned." kind "m16n8k32.row.col.f32." atype "." btype ".f32 " \
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1))
    if constexpr (UseSm120Kind) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
        static_assert(!AIsE5M2 && !BIsE5M2);
        STRIX_FP8_MMA("kind::f8f6f4.", "e4m3", "e4m3");
#else
        __trap();
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        if constexpr (AIsE5M2 && BIsE5M2) {
            STRIX_FP8_MMA("", "e5m2", "e5m2");
        } else if constexpr (AIsE5M2) {
            STRIX_FP8_MMA("", "e5m2", "e4m3");
        } else if constexpr (BIsE5M2) {
            STRIX_FP8_MMA("", "e4m3", "e5m2");
        } else {
            STRIX_FP8_MMA("", "e4m3", "e4m3");
        }
#else
        __trap();
#endif
    }
#undef STRIX_FP8_MMA
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
    (void)acc;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

}  // namespace strix::cuda::core::lowprec
