#include "bf16_exchange_hip.hpp"
#include "exchange_format_hip.hpp"

namespace strix::xport::hip {
// Stream-ordered conversion of disjoint, aligned wire slices. No publication
// flag is needed when the communicator orders its copy on the producer stream.
template<bool Pack>
__global__ __launch_bounds__(256) void convert_bf16_wire_kernel(void* dst, const void* src, std::size_t n) {
    if constexpr (Pack) {
        (void)pack_half_grid<ExchangeFormat::bf16>(dst, static_cast<const float*>(src), n);
    } else {
        const auto i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
        if (i < n / 8U) widen_bf16x8(static_cast<const uint4*>(src)[i], static_cast<float*>(dst) + 8U * i);
    }
}
template<bool Pack>
hipError_t convert_bf16_wire(void* dst, const void* src, std::size_t n, hipStream_t stream) {
    if (n == 0U) return hipSuccess;
    if (n % 8U != 0U) return hipErrorInvalidValue;
    const auto blocks = static_cast<unsigned>((n / 8U + 255U) / 256U);
    convert_bf16_wire_kernel<Pack><<<blocks, 256U, 0, stream>>>(dst, src, n);
    return hipGetLastError();
}

template hipError_t convert_bf16_wire<true>(void*, const void*, std::size_t, hipStream_t);
template hipError_t convert_bf16_wire<false>(void*, const void*, std::size_t, hipStream_t);
}  // namespace strix::xport::hip
