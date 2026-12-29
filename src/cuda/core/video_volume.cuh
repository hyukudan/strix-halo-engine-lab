#pragma once
#include "strix/exec/video_volume.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace strix::exec::volume {
template <class Op> __global__ void apply_volume(size_t n, Op op, B *dst) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        op(i, dst);
}

// Synchronous baseline on the caller's current device. No device selection.
struct Cuda {
    static void check(cudaError_t status) {
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
    static Buffer allocate(size_t n) {
        B *ptr = nullptr;
        check(cudaMalloc(&ptr, n * sizeof(B)));
        return Buffer(ptr, [](B *p) { cudaFree(p); });
    }
    static Buffer upload(std::span<const B> src) {
        auto p = allocate(src.size());
        check(cudaMemcpy(p.get(), src.data(), src.size_bytes(), cudaMemcpyHostToDevice));
        return p;
    }
    template <class Op> static Buffer run(size_t n, Op op, size_t stride = 1) {
        const auto blocks = (n + 255) / 256;
        if (blocks > 0x7fffffffU)
            throw std::length_error("volume exceeds CUDA grid");
        auto p = allocate(n * stride);
        apply_volume<<<unsigned(blocks), 256>>>(n, op, p.get());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr));
        return p;
    }
    static std::vector<B> download(const Buffer &p, size_t n) {
        std::vector<B> dst(n);
        check(cudaMemcpy(dst.data(), p.get(), n * sizeof(B), cudaMemcpyDeviceToHost));
        return dst;
    }
};
} // namespace strix::exec::volume
