#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>

namespace strix::xport::hip {
// Disjoint 16-byte aligned slices, n FP32 values (a multiple of eight).
// Pack rounds to nearest even. Unpack widens the received BF16 words.
template<bool Pack>
hipError_t convert_bf16_wire(void* dst, const void* src, std::size_t n, hipStream_t stream);
}  // namespace strix::xport::hip
