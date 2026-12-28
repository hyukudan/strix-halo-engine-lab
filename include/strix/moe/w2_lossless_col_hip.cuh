#pragma once

#include <strix/moe/sparse_w2_hip.cuh>
#include <strix/moe/w2_lossless_col.hpp>

#include <type_traits>

namespace strix::moe {

#if defined(__HIPCC__)
namespace sparse_w2_hip_detail {

// Each wave ballots one MX block at a time. Even lanes past the output
// boundary participate in the ballot and supply values to the shuffle.
template <unsigned Rows>
__global__ __launch_bounds__(kSparseW2HipGemvThreadsPerBlock)
void lossless_col_kernel(const std::uint8_t* __restrict__ codes,
                         const std::uint8_t* __restrict__ scales,
                         const float* __restrict__ h, float* __restrict__ out,
                         const unsigned* __restrict__ expert_ids,
                         unsigned experts, unsigned mid, unsigned width) {
#pragma clang fp contract(off)
    static_assert(Rows == 4 || Rows == 2);
    const unsigned slot = blockIdx.y;
    const unsigned e = expert_ids ? expert_ids[slot] : slot;
    if (e >= experts) return;

    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = (blockIdx.x * kSparseW2HipGemvThreadsPerBlock + threadIdx.x) * Rows;
    const std::size_t base = std::size_t(e) * mid;
    const float* x = h + std::size_t(slot) * mid;
    float sum[Rows] = {};
    for (unsigned k = 0; k < mid; k += 32U) {
        const float local = x[k + lane];
        const auto ballot = static_cast<std::uint64_t>(
            __ballot((__float_as_uint(local) & 0x7fffffffU) != 0U));
        unsigned mask = static_cast<unsigned>(
            warpSize == 64 && (threadIdx.x & 32U) ? ballot >> 32U : ballot);
        if (!mask) continue;

        // One original exponent per row, shared by all live columns in this block.
        float scale[Rows] = {};
        if (r < width) {
            const auto* p = scales + ((base + k) / 32U) * width + r;
            using ScaleWord = std::conditional_t<Rows == 4, std::uint32_t, std::uint16_t>;
            ScaleWord bytes;
            __builtin_memcpy(&bytes, p, sizeof(bytes));
#pragma unroll
            for (unsigned i = 0; i < Rows; ++i)
                scale[i] = decode_e8m0(static_cast<std::uint8_t>(bytes >> (8U * i)));
        }
        while (mask) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= mask - 1U;
            const float a = __shfl(local, bit, 32);
            if (r < width) {
                const auto col = base + k + static_cast<unsigned>(bit);
                const auto* p = codes + col * (width / 2U) + r / 2U;
                using CodeWord = std::conditional_t<Rows == 4, std::uint16_t, std::uint8_t>;
                CodeWord packed;
                __builtin_memcpy(&packed, p, sizeof(packed));
#pragma unroll
                for (unsigned i = 0; i < Rows; ++i) {
                    const float w = decode_e2m1(unsigned(packed) >> (4U * i)) * scale[i];
                    sum[i] += w * a;
                }
            }
        }
    }
    if (r < width) {
#pragma unroll
        for (unsigned i = 0; i < Rows; ++i)
            out[std::size_t(slot) * width + r + i] = sum[i];
    }
}

} // namespace sparse_w2_hip_detail
#endif

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
// d_weights is the single buffer returned by transpose_w2_lossless_col.
// h[slots, mid] and out[slots, out_dim] are disjoint. Invalid mapped IDs
// leave their slot untouched. Without a mapping, slot selects the expert.
[[nodiscard]] inline hipError_t launch_sparse_w2_lossless_col_hip(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_h, float* d_out, unsigned slots,
    hipStream_t stream = nullptr, const unsigned* d_expert_ids = nullptr) noexcept {
    constexpr auto limit = std::numeric_limits<unsigned>::max();
    if (!d_weights || !d_h || !d_out || !slots || slots > kSparseW2HipMaxSlots ||
        (!d_expert_ids && slots > layout.num_experts) || layout.num_experts > limit ||
        layout.mid_dim > limit || layout.out_dim > limit)
        return hipErrorInvalidValue;
#if defined(__HIPCC__)
    const auto launch = [&]<unsigned Rows>() {
        constexpr unsigned threads = kSparseW2HipGemvThreadsPerBlock;
        const auto width = static_cast<unsigned>(layout.out_dim);
        const dim3 grid(1U + (width - 1U) / (threads * Rows), slots);
        sparse_w2_hip_detail::lossless_col_kernel<Rows><<<grid, threads, 0, stream>>>(
            d_weights, d_weights + layout.codes_bytes, d_h, d_out, d_expert_ids,
            static_cast<unsigned>(layout.num_experts), static_cast<unsigned>(layout.mid_dim), width);
        return hipGetLastError();
    };
    return layout.out_dim % 4U == 0 ? launch.template operator()<4>() : launch.template operator()<2>();
#else
    (void)stream;
    return hipErrorNotSupported;
#endif
}
#endif

} // namespace strix::moe
