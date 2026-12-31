#pragma once

#include "strix/decode_weight_sweep.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace strix::hip::core {

// One wave per consumer block. Use cached volatile reads so the compiler
// retains the touch and the following GEMV can reuse the line.
template <unsigned BlockBytes, unsigned LineBytes>
__global__ void routed_step_reader(const std::uint32_t* routes, const void* weights,
                                   unsigned blocks_per_slot, unsigned experts, const std::uint32_t* status) {
    static_assert(BlockBytes % LineBytes == 0 && LineBytes % 4U == 0);
    if (*status != 0U) return;
    const unsigned expert = routes[blockIdx.x / blocks_per_slot];
    if (expert >= experts) return;
    const auto block = static_cast<std::uint64_t>(expert) * blocks_per_slot + blockIdx.x % blocks_per_slot;
    const auto* src = static_cast<const volatile std::uint32_t*>(weights) + block * (BlockBytes / 4U);
    for (unsigned i = threadIdx.x; i < BlockBytes / LineBytes; i += blockDim.x)
        (void)src[i * (LineBytes / 4U)];
    if (threadIdx.x == 0U && reinterpret_cast<std::uintptr_t>(src) % LineBytes != 0U)
        (void)src[BlockBytes / 4U - 1U];
}

template <unsigned BlockBytes, unsigned LineBytes>
inline void enqueue_step_reader(const std::uint32_t* routes, const void* weights, unsigned blocks_per_slot,
                                unsigned slots, unsigned experts, const std::uint32_t* status,
                                unsigned cache_bytes, hipStream_t stream) {
    const unsigned lead = decode::routed_lead_blocks(blocks_per_slot, slots, BlockBytes, cache_bytes);
    if (!lead) return;
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(routed_step_reader<BlockBytes, LineBytes>),
                         dim3(lead), dim3(32), 0, stream, routes, weights, blocks_per_slot, experts, status);
    ::strix::hip_check(hipGetLastError(), "routed weight step reader");
}

}  // namespace strix::hip::core
