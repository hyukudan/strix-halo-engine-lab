#pragma once

#include "kv_publication_plan.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <cstddef>

namespace strix::attn_core::kv_publication {

[[maybe_unused]] static __device__ void publish_rows(float* k, float* v, std::uint64_t* tags, const float* ok, const float* ov,
                             std::uint64_t start, unsigned rows, unsigned slots, unsigned width, bool global) {
    // One block per producer: rows published in position order even if a prompt spans a ring.
    for (unsigned r = 0; r < rows; ++r) {
        const auto p = start + r, slot = global ? p : p % slots;
        for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
            k[slot * width + i] = ok[std::size_t(r) * width + i];
            v[slot * width + i] = ov[std::size_t(r) * width + i];
        }
        __syncthreads();
        if (threadIdx.x == 0)
            tags[slot] = p;
        __syncthreads();
    }
}
[[maybe_unused]] static __global__ void publish_ordered_kernel(float* k, float* v, std::uint64_t* tags, const float* ok, const float* ov,
                               std::uint64_t start, unsigned rows, unsigned slots, unsigned width, bool global) {
    publish_rows(k, v, tags, ok, ov, start, rows, slots, width, global);
}
[[maybe_unused]] static __global__ void publish_batch_kernel(const Publication* descriptors, std::uint64_t start, unsigned rows) {
    const auto d = descriptors[blockIdx.x];
    if (d.width)
        publish_rows(d.k, d.v, d.tags, d.overlay_k, d.overlay_v, start, rows, d.slots, d.width, d.global);
}
// One block per (row, producer). The committed state equals the ordered loop above: every row of a commit owns a
// distinct slot except on a ring that the commit itself wraps, where only the last `slots` rows survive the ordered
// loop, so earlier rows are skipped here. Each row's tag is stored after that row's K/V; nothing reads the cache
// before commit synchronizes the queue.
[[maybe_unused]] static __global__ void publish_grid_kernel(const Publication* descriptors, std::uint64_t start, unsigned rows) {
    const auto d = descriptors[blockIdx.y];
    const unsigned r = blockIdx.x;
    if (!d.width || (!d.global && rows - r > d.slots))
        return;
    const auto p = start + r;
    const auto slot = d.global ? p : p % d.slots;
    const std::size_t dst = std::size_t(slot) * d.width, src = std::size_t(r) * d.width;
    if (d.width % 4 == 0) {
        const auto* ok = reinterpret_cast<const float4*>(d.overlay_k + src);
        const auto* ov = reinterpret_cast<const float4*>(d.overlay_v + src);
        auto* k = reinterpret_cast<float4*>(d.k + dst);
        auto* v = reinterpret_cast<float4*>(d.v + dst);
        for (unsigned i = threadIdx.x; i < d.width / 4; i += blockDim.x) {
            const float4 a = ok[i], b = ov[i];
            k[i] = a;
            v[i] = b;
        }
    } else
        for (unsigned i = threadIdx.x; i < d.width; i += blockDim.x) {
            const float a = d.overlay_k[src + i], b = d.overlay_v[src + i];
            d.k[dst + i] = a;
            d.v[dst + i] = b;
        }
    __syncthreads();
    if (threadIdx.x == 0)
        d.tags[slot] = p;
}
template <class Destinations>
__global__ void store_overlay_kernel(const float* k, const float* v, const Destinations* dst, unsigned width) {
    const auto r = blockIdx.x;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        dst[r].k[std::size_t(dst[r].row) * width + i] = k[std::size_t(r) * width + i];
        dst[r].v[std::size_t(dst[r].row) * width + i] = v[std::size_t(r) * width + i];
    }
}

// Element-tiled publication of staged K/V into disjoint ring slots. The
// tagged form publishes one layer. The other uses a grid-y layer index.
// Readers must wait for the publication's stream before consuming K/V or tags.
template <unsigned FixedSlots = 0U>
__global__ void publish_ring_kernel(float* k, float* v, const float* staged_k, const float* staged_v,
                                    const std::uint64_t* positions, unsigned rows, unsigned width,
                                    unsigned slots, std::uint64_t* tags) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const unsigned row = i / width, d = i % width;
    if constexpr (FixedSlots == 0U) {
        const auto slot = std::size_t(positions[row] % slots);
        k[slot * width + d] = staged_k[i];
        v[slot * width + d] = staged_v[i];
        if (d == 0) tags[slot] = positions[row];
    } else {
        const unsigned layer = blockIdx.y;
        const auto dest = (std::size_t(layer) * FixedSlots + positions[row] % FixedSlots) * width + d;
        k[dest] = staged_k[std::size_t(layer) * rows * width + i];
        v[dest] = staged_v[std::size_t(layer) * rows * width + i];
    }
}

}  // namespace strix::attn_core::kv_publication
