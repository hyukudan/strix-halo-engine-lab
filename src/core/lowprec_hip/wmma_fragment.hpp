#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace strix::core::wmma_lds {
// Keep the caller's 16-byte load type. Dword fragments avoid true16 repacking.
typedef std::uint32_t Frag __attribute__((ext_vector_type(8), aligned(16)));
template <class U4>
__device__ __forceinline__ Frag staged_fragment(const std::uint32_t* p) noexcept {
    static_assert(sizeof(U4) == 16);
    struct { U4 l, h; } v{*reinterpret_cast<const U4*>(p), *reinterpret_cast<const U4*>(p + 4)};
    return __builtin_bit_cast(Frag, v);
}
}  // namespace strix::core::wmma_lds
