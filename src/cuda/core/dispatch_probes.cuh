#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::dispatch_probes {

struct Stamp {
    std::uint64_t start, end;
};

static __device__ std::uint64_t timestamp() {
    std::uint64_t ticks;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ticks) :: "memory");
    return ticks;
}

struct StampArgs {
    Stamp* stamps;
    std::uint32_t index;
    bool pdl;
};

static __global__ void stamp_node(StampArgs args) {
    const auto start = timestamp();
    if (args.pdl) {
        // Trigger after waiting so at most one successor occupies the pre-wait region.
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
    }
    const auto end = timestamp();
    args.stamps[args.index] = {start, end};
}

static __global__ void read_probe(const uint4* data, std::size_t vectors, unsigned* sink) {
    const auto first = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const auto stride = std::size_t{gridDim.x} * blockDim.x;
    unsigned sum = 0;
    for (auto i = first; i < vectors; i += stride) {
        const uint4 loaded = data[i];
        sum += loaded.x + loaded.y + loaded.z + loaded.w;
    }
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffffU, sum, offset);
    if (threadIdx.x % 32U == 0) sink[first / 32U] = sum;
}

static __device__ unsigned mix_bits(unsigned value) {
    value = (value ^ (value >> 16U)) * 0x7feb352dU;
    value = (value ^ (value >> 15U)) * 0x846ca68bU;
    return value ^ (value >> 16U);
}

static __global__ void seed_probe(uint4* data, std::size_t vectors) {
    const auto first = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const auto stride = std::size_t{gridDim.x} * blockDim.x;
    for (auto i = first; i < vectors; i += stride) {
        const auto word = static_cast<unsigned>(i * 4);
        data[i] = make_uint4(mix_bits(word), mix_bits(word + 1), mix_bits(word + 2), mix_bits(word + 3));
    }
}

}  // namespace strix::cuda::core::dispatch_probes
