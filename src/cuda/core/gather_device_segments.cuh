#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace strix::cuda::core {

// One carried piece: n bytes from device src to offset dst of the staging buffer. The table goes as a kernel parameter
// (no descriptor upload: no copy that could queue behind other transfers).
struct CopySegment {
    const std::uint8_t* src;
    std::uint64_t dst, n;
};
constexpr std::uint32_t kSegmentBatch = 320;  // 7.7 KB of parameters (sm_70+ / CUDA 12.1+: up to 32 KB)

// The caller supplies disjoint destinations and keeps all device storage live until the stream completes.
cudaError_t gather_device_segments(std::span<const CopySegment> segments, std::uint8_t* dst, cudaStream_t stream);

}  // namespace strix::cuda::core
