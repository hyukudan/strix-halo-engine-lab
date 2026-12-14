#include "cuda/core/head_tiered.cuh"

#include "cuda/core/dense/row_dot.cuh"
#include "core/tiered_head_device.hpp"

namespace strix::cuda::core::head_tiered {
namespace {

using th::Format;

struct Warp {
    using Stream = cudaStream_t;
    static constexpr auto success = cudaSuccess;
    static constexpr auto invalid = cudaErrorInvalidValue;
    static constexpr bool prefetch8 = false;
    static constexpr unsigned residency = 2U;  // blocks per SM
    static cudaError_t status() { return cudaGetLastError(); }
    __device__ static __forceinline__ void barrier() { __syncthreads(); }
    static bool admitted(th::Shape s) {
        if (s.format == Format::q8_0) return s.order == th::Order::q8_block && s.row_bytes % 2U == 0U;
        if (s.format == Format::bf16) {
#ifdef CC_DENSE_FMA
            return s.order == th::Order::dense8_fma && s.row_bytes % 16U == 0U;
#else
            return s.order == th::Order::dense8 && s.row_bytes % 16U == 0U;
#endif
        }
        return s.order == th::Order::dense8;
    }

    template <class T>
    __device__ static __forceinline__ T exchange(T value, int distance) {
        return __shfl_xor_sync(0xffffffffU, value, distance);
    }
    __device__ static __forceinline__ unsigned up(unsigned value, unsigned distance) {
        return __shfl_up_sync(0xffffffffU, value, distance);
    }
    __device__ static __forceinline__ unsigned ballot(bool flag) {
        return __ballot_sync(0xffffffffU, flag);
    }

    template <Format F, bool Prefetch>
    __device__ static __forceinline__ void project(const th::Image& p, const float* x, float* out,
                                                   const unsigned* ids, unsigned count, unsigned block) {
        static_assert(!Prefetch);
        const int lane = static_cast<int>(threadIdx.x % 32U);
        const unsigned i = block * th::waves + threadIdx.x / 32U;
        if (i >= count) return;
        const auto* row = p.weights + (ids ? ids[i] : i) * p.shape.row_bytes;
        float y;
        if constexpr (F == Format::bf16) {
            float acc[1][1]{};
            cuda_core::row_dot::dot_bf16<1, 1>(reinterpret_cast<const std::uint16_t*>(row),
                                                p.shape.width, x, p.shape.width, 1U, lane, acc);
            y = cuda_core::warp_sum_xor(acc[0][0]);
        } else if constexpr (F == Format::q8_0) {
            float acc[1]{};
            cuda_core::row_dot::dot_q8<1>(row, x, p.shape.width, 1U, lane, acc);
            y = cuda_core::warp_sum_xor(acc[0]);
        } else {
            y = th::device::scalar_dot<Warp, F, 8U>(row, x, p.shape.width);
        }
        if (!lane) out[i] = y;
    }
};

}  // namespace

bool admitted(th::Shape shape) noexcept {
    return th::supported(shape) && Warp::admitted(shape);
}

cudaError_t check_cap(float cap, unsigned* rejected, cudaStream_t stream) {
    return th::device::launch_check_cap<Warp>(cap, rejected, stream);
}

cudaError_t enqueue(const th::Launch& launch, cudaStream_t stream) {
    return th::device::enqueue<Warp>(launch, stream);
}

}  // namespace strix::cuda::core::head_tiered
