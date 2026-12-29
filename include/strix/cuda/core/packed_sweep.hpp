#pragma once

#include "strix/cuda/core/staged_upload.hpp"

#include <array>
#include <stop_token>

namespace strix::cuda::core {
// Dedicated ring, two non-overlapping device banks. Group adjacent records
// into ranges; the ring splits them into aligned chunks for parallel workers.
template<class Ring, class Offset>
void upload_records(Ring& ring, const PositionedFile& file, std::span<const std::uint64_t> keys,
                    Offset offset, std::size_t stride, std::span<std::byte> dst,
                    std::stop_token stop) {
    if (!stride || (!keys.empty() && !dst.data()) || keys.size() > dst.size() / stride)
        throw std::invalid_argument("insufficient sweep storage");
    std::vector<typename Ring::FileRange> ranges;
    try {
        for (std::size_t i = 0; i < keys.size() && !stop.stop_requested();) {
            ranges.clear();
            // Bound cancellation latency to one batch of parallel reads.
            const auto end = i + std::min<std::size_t>(64, keys.size() - i);
            for (; i < end; ++i) {
                const auto pos = offset(keys[i]);
                if (!ranges.empty() && ranges.back().file_offset + ranges.back().bytes == pos)
                    ranges.back().bytes += stride;
                else
                    ranges.push_back({&file, pos, dst.data() + i * stride, stride});
            }
            ring.upload_file_ranges(ranges);
        }
    } catch (...) {
        ring.drain();
        throw;
    }
    ring.drain();
}

#ifdef STRIX_CUDA_STAGED_UPLOAD_HAS_RUNTIME
template<class Offset>
auto packed_sweep_upload(int device, PinnedUploadRing& ring, const PositionedFile& file,
                         Offset offset, std::size_t stride, std::array<std::span<std::byte>, 2> banks) {
    return [=, &ring, &file](std::span<const std::uint64_t> keys, std::size_t bank, std::stop_token stop) {
        if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("sweep device selection failed");
        upload_records(ring, file, keys, offset, stride, banks.at(bank), stop);
    };
}
#endif
} // namespace strix::cuda::core
