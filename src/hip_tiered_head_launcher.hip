#include "core/hip_tiered_head.hpp"

#include "core/dense_linear.hpp"
#include "core/hip_q8_c1_gemv.hpp"
#include "core/lds_barrier.hpp"
#include "core/tiered_head_device.hpp"

namespace strix::core::hip_tiered_head {
namespace {

namespace th = tiered_head;
using th::Format;

struct Wave32 {
    using Stream = hipStream_t;
    static constexpr auto success = hipSuccess;
    static constexpr auto invalid = hipErrorInvalidValue;
    static constexpr bool prefetch8 = true;
    static constexpr unsigned residency = 16U;  // waves per execution unit
    static hipError_t status() { return hipGetLastError(); }
    // All cross-wave communication is through LDS. Global buffers are
    // consumed only by subsequent kernels on the same stream.
    __device__ static __forceinline__ void barrier() { lds_barrier(); }
    static bool admitted(th::Shape s) {
        if (s.order == th::Order::q8_prefetch8) return s.format == Format::q8_0;
        if (s.order != th::Order::dense16) return false;
        if (s.format == Format::bf16) return s.row_bytes % 16U == 0U;
        if (s.format == Format::q8_0) return s.row_bytes % 2U == 0U;
        return true;
    }

    template <class T>
    __device__ static __forceinline__ T exchange(T value, int distance) {
        return __shfl_xor(value, distance, 32);
    }
    __device__ static __forceinline__ unsigned up(unsigned value, unsigned distance) {
        return __shfl_up(value, distance, 32);
    }
    __device__ static __forceinline__ unsigned ballot(bool flag) {
        return static_cast<unsigned>(__ballot(flag));
    }

    template <Format F, bool Prefetch>
    __device__ static __forceinline__ void project(const th::Image& p, const float* x, float* out,
                                                   const unsigned* ids, unsigned count, unsigned block) {
        if constexpr (F == Format::bf16 || (F == Format::q8_0 && !Prefetch)) {
            const dense_linear::View w{p.weights, p.shape.width, count, p.shape.row_bytes};
            dense_linear::body<1U, 1U, F, dense_linear::Epilogue::store_mapped>(w, w, x, out, 1U, block, ids);
        } else {
            const unsigned lane = threadIdx.x % 32U;
            const unsigned i = block * th::waves + threadIdx.x / 32U;
            if (i >= count) return;
            const auto* row = p.weights + (ids ? ids[i] : i) * p.shape.row_bytes;
            if constexpr (Prefetch) {
                // Eight chains per lane, descending lane tree, then the
                // incumbent 4,2,1 leaf tree. x contains the widened input.
                float partial[q8_c1::leaves]{};
                for (unsigned k = lane * q8_c1::leaves; k < p.shape.width; k += q8_c1::group_features) {
#pragma unroll
                    for (unsigned j = 0; j < q8_c1::leaves; ++j)
                        partial[j] += th::detail::decode<F>(row, k + j) * x[k + j];
                }
                const auto add = [](float a, float b) { return a + b; };
                q8_c1::lane_tree(partial, lane, add);
                if (!lane) out[i] = q8_c1::leaf_tree(partial, add);
            } else {
                const float y = th::device::scalar_dot<Wave32, F, 16U>(row, x, p.shape.width);
                if (!lane) out[i] = y;
            }
        }
    }
};

}  // namespace

bool admitted(tiered_head::Shape shape) noexcept {
    return tiered_head::supported(shape) && Wave32::admitted(shape);
}

hipError_t check_cap(float cap, unsigned* rejected, hipStream_t stream) {
    return tiered_head::device::launch_check_cap<Wave32>(cap, rejected, stream);
}

hipError_t enqueue(const tiered_head::Launch& launch, hipStream_t stream) {
    return tiered_head::device::enqueue<Wave32>(launch, stream);
}

}  // namespace strix::core::hip_tiered_head
