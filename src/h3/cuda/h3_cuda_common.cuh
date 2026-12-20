#pragma once
// Shared CUDA helpers for MiniMax-H3-Image sm_120a backend.
// Reuses strix::cuda::core::ptx wrappers from src/cuda/core/ptx.cuh.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../cuda/core/ptx.cuh"

namespace strix::h3::cuda {

inline void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("h3 cuda: ") + what + ": " + cudaGetErrorString(e));
    }
}

inline void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("h3 cuda launch: ") + what + ": " + cudaGetErrorString(e));
    }
}

inline unsigned div_up(std::uint64_t n, unsigned d) {
    return static_cast<unsigned>((n + d - 1ULL) / d);
}

struct DevBuf {
    void* p = nullptr;
    std::size_t bytes = 0;

    DevBuf() = default;
    explicit DevBuf(std::size_t n) { alloc(n); }
    ~DevBuf() { reset(); }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) {
        o.p = nullptr;
        o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            p = o.p;
            bytes = o.bytes;
            o.p = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    void alloc(std::size_t n) {
        if (n <= bytes) return;
        reset();
        if (n == 0) return;
        cuda_check(cudaMalloc(&p, n), "cudaMalloc");
        bytes = n;
    }

    void reset() {
        if (p) {
            cudaFree(p);
            p = nullptr;
            bytes = 0;
        }
    }

    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

template <class T>
inline DevBuf upload_vec(const std::vector<T>& v, cudaStream_t s = nullptr) {
    DevBuf b;
    if (v.empty()) return b;
    b.alloc(v.size() * sizeof(T));
    cuda_check(cudaMemcpyAsync(b.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s), "H2D upload");
    return b;
}

template <class T>
inline std::vector<T> download_vec(const void* src, std::size_t n, cudaStream_t s = nullptr) {
    std::vector<T> out(n);
    if (n == 0) return out;
    cuda_check(cudaMemcpyAsync(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost, s), "D2H download");
    cuda_check(cudaStreamSynchronize(s), "D2H sync");
    return out;
}

// Bitwise BF16 <-> FP32 helpers for device code (RNE rounding, matches ref.hpp)
__device__ __forceinline__ float dev_bf16_to_f32(std::uint16_t b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16U);
}

__device__ __forceinline__ std::uint16_t dev_f32_to_bf16_rne(float f) {
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
    }
    const unsigned lsb = (u >> 16U) & 1U;
    return static_cast<std::uint16_t>((u + 0x7fffU + lsb) >> 16U);
}

__device__ __forceinline__ float dev_f16_to_f32(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ std::uint16_t dev_f32_to_f16_rne(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

}  // namespace strix::h3::cuda
