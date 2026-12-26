#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace strix::moe_core {

// Only for whole layers held until the last consumer completes. A live
// decode token can publish individual slots and must use its original map.
// The caller supplies three control words followed by count slot indices.
template<class View>
__global__ void snapshot_held_routes(View src, unsigned count, std::uint32_t* dst) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned base = src.unit_base ? src.unit_base[src.layer] : 0U;
    const unsigned size = src.unit_base ? src.unit_base[src.layer + 1U] - base : count;
    if (id == 0) {
        dst[0] = 0;
        dst[1] = min(size, count);
        dst[2] = src.abort ? __hip_atomic_load(src.abort, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : 0U;
    }
    if (id < count && id < size)
        reinterpret_cast<std::int32_t*>(dst + 3)[id] =
            __hip_atomic_load(src.slot_of + base + id, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

template<class View>
hipError_t stage_held_routes(View& view, unsigned count, std::uint32_t* scratch, hipStream_t stream) {
    if (!count || !scratch || !view.slot_of) return hipErrorInvalidValue;
    hipLaunchKernelGGL(snapshot_held_routes<View>, dim3((count + 255U) / 256U), dim3(256), 0, stream, view, count, scratch);
    const auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    view.frozen = true;
    view.layer = 0;
    view.unit_base = scratch;
    view.abort = scratch + 2;
    view.slot_of = reinterpret_cast<const std::int32_t*>(scratch + 3);
    return hipSuccess;
}

} // namespace strix::moe_core
