#include "gather_device_segments.cuh"

#include <algorithm>

namespace strix::cuda::core {
namespace {

struct SegmentTable {
    CopySegment s[kSegmentBatch];
};

__global__ void gather_segments(const SegmentTable table, std::uint8_t* dst) {
    const CopySegment s = table.s[blockIdx.y];
    const std::uint64_t stride = std::uint64_t{blockDim.x} * gridDim.x;
    for (std::uint64_t i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < s.n; i += stride) dst[s.dst + i] = s.src[i];
}

}  // namespace

cudaError_t gather_device_segments(std::span<const CopySegment> segs, std::uint8_t* dst, cudaStream_t stream) {
    for (std::size_t at = 0; at < segs.size(); at += kSegmentBatch) {
        SegmentTable t{};
        const auto n = static_cast<std::uint32_t>(std::min<std::size_t>(kSegmentBatch, segs.size() - at));
        std::uint64_t most = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            t.s[i] = segs[at + i];
            most = std::max(most, t.s[i].n);
        }
        const auto blocks = static_cast<unsigned>(std::clamp<std::uint64_t>((most + 4095U) / 4096U, 1U, 64U));
        gather_segments<<<dim3(blocks, n), 256, 0, stream>>>(t, dst);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

}  // namespace strix::cuda::core
