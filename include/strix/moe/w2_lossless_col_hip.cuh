#pragma once

#include <strix/moe/sparse_w2_hip.cuh>
#include <strix/moe/w2_lossless_col.hpp>
#include <strix/moe/w2_col_readers.hpp>

#include <type_traits>

namespace strix::moe {

#if defined(__HIPCC__)
namespace sparse_w2_hip_detail {

// Each wave ballots one MX block at a time. Even lanes past the output
// boundary participate in the ballot and supply values to the shuffle.
template<unsigned Rows, bool S2, bool List>
__global__ __launch_bounds__(kSparseW2HipGemvThreadsPerBlock)
void lossless_col_kernel(const std::uint8_t* __restrict__ codes,
                         const std::uint8_t* __restrict__ scales,
                         const float* __restrict__ h, float* __restrict__ out,
                         const unsigned* __restrict__ expert_ids,
                         unsigned experts, unsigned mid, unsigned width, NzView nz) {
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
    auto cursor = W2NzCursor::begin<List>(nz, slot, mid);
    for (unsigned k = 0; k < mid; k += 32U) {
        const bool listed = !List || (cursor.mask(k) & (1U << lane));
        const float local = listed ? x[k + lane] : 0.0F;
        const auto ballot = static_cast<std::uint64_t>(
            __ballot((__float_as_uint(local) & 0x7fffffffU) != 0U));
        unsigned mask = static_cast<unsigned>(
            warpSize == 64 && (threadIdx.x & 32U) ? ballot >> 32U : ballot);
        if (!mask) continue;

        // One original exponent per row, shared by all live columns in this block.
        float scale[Rows] = {};
        if constexpr (S2) {
            if (r < width) {
#pragma unroll
                for (unsigned i = 0; i < Rows; ++i)
                    scale[i] = decode_e8m0(w2_scale<S2>(scales, experts, mid / 32, width, e, k / 32, r + i));
            }
        } else if (r < width) {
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

// One owner per (expert, output tile). No LDS or cross-wave reduction.
// Rows divides width, so even the final tile contains only whole lane vectors.
template<unsigned T, unsigned Rows, bool S2, bool List>
__global__ __launch_bounds__(kSparseW2HipGemvThreadsPerBlock)
void lossless_col_vec_kernel(const std::uint8_t* __restrict__ codes,
                             const std::uint8_t* __restrict__ scales,
                             const float* __restrict__ h, float* __restrict__ out,
                             const unsigned* __restrict__ ids, unsigned slots,
                             unsigned experts, unsigned mid, unsigned width, NzView nz) {
#pragma clang fp contract(off)
    static_assert(T >= 1 && T <= 8);
    static_assert(Rows == 2 || Rows == 8 || (Rows == 16 && T == 1));
    const unsigned owner = blockIdx.y;
    const unsigned e = ids ? ids[owner] : owner;
    if (e >= experts) return;
    unsigned hits = 1U << owner;
    if (ids && T > 1) {
#pragma unroll
        for (unsigned t = 0; t < T; ++t)
            if (t < slots && ids[t] == e) hits |= 1U << t;
        if (hits & ((1U << owner) - 1U)) return;
    }

    const unsigned lane = threadIdx.x & 31U;
    const std::size_t r =
        (std::size_t(blockIdx.x) * kSparseW2HipGemvThreadsPerBlock + threadIdx.x) * Rows;
    if (r - lane * Rows >= width) return; // whole logical wave only
    const std::size_t base = std::size_t(e) * mid;
    float sum[T][Rows] = {};
    auto cursor = W2NzCursor::begin<List>(nz, owner, mid);
    for (unsigned k = 0; k < mid; k += 32U) {
        const bool listed = !List || (cursor.mask(k) & (1U << lane));
        float local[T] = {};
        unsigned live = 0;
#pragma unroll
        for (unsigned t = 0; t < T; ++t) {
            if (listed && (hits & (1U << t))) {
                local[t] = h[std::size_t(t) * mid + k + lane];
                live |= __float_as_uint(local[t]) & 0x7fffffffU;
            }
        }
        const auto ballot = static_cast<std::uint64_t>(__ballot(live != 0U));
        unsigned mask = static_cast<unsigned>(
            warpSize == 64 && (threadIdx.x & 32U) ? ballot >> 32U : ballot);
        if (!mask) continue;

        float scale[Rows] = {};
        if constexpr (S2) {
            if (r < width) {
#pragma unroll
                for (unsigned i = 0; i < Rows; ++i)
                    scale[i] = decode_e8m0(w2_scale<S2>(scales, experts, mid / 32, width, e, k / 32, r + i));
            }
        } else if (r < width) {
            const auto* p = scales + ((base + k) / 32U) * width + r;
            using Scales = std::conditional_t<Rows == 16, uint4,
                           std::conditional_t<Rows == 8, uint2, std::uint16_t>>;
            Scales bytes;
            if constexpr (Rows == 2)
                __builtin_memcpy(&bytes, p, Rows);
            else
                __builtin_memcpy(&bytes, __builtin_assume_aligned(p, Rows), Rows);
#pragma unroll
            for (unsigned i = 0; i < Rows; ++i)
                scale[i] = decode_e8m0(reinterpret_cast<const std::uint8_t*>(&bytes)[i]);
        }
        // Union of active columns, consumed in ascending k order. All lanes
        // shuffle, including lanes that only supply activations in a tail wave.
        while (mask) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= mask - 1U;
            float a[T];
#pragma unroll
            for (unsigned t = 0; t < T; ++t)
                a[t] = __shfl(local[t], bit, 32);
            if (r >= width) continue;
            const auto col = base + k + static_cast<unsigned>(bit);
            const auto* p = codes + col * (width / 2U) + r / 2U;
            using Codes = std::conditional_t<Rows == 16, std::uint64_t,
                          std::conditional_t<Rows == 8, std::uint32_t, std::uint8_t>>;
            Codes packed;
            __builtin_memcpy(&packed, __builtin_assume_aligned(p, Rows / 2U), sizeof(packed));
#pragma unroll
            for (unsigned i = 0; i < Rows; ++i) {
                const float w = decode_e2m1(static_cast<unsigned>(packed >> (4U * i))) * scale[i];
#pragma unroll
                for (unsigned t = 0; t < T; ++t)
                    if (__float_as_uint(a[t]) & 0x7fffffffU)
                        sum[t][i] += w * a[t];
            }
        }
    }
    if (r >= width) return;
#pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        if (!(hits & (1U << t))) continue;
#pragma unroll
        for (unsigned i = 0; i < Rows; ++i)
            out[std::size_t(t) * width + r + i] = sum[t][i];
    }
}

} // namespace sparse_w2_hip_detail
#endif

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
// d_weights is the single buffer returned by transpose_w2_lossless_col.
// h[slots, mid] and out[slots, out_dim] are disjoint. Invalid mapped IDs
// leave their slot untouched. Without a mapping, slot selects the expert.
// S2 selects pack_s2 storage. List consumes device-resident union indices.
template<bool S2, bool List>
[[nodiscard]] inline hipError_t launch_sparse_w2_lossless_col_hip(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_h, float* d_out, unsigned slots,
    hipStream_t stream, const unsigned* d_expert_ids, NzView nz) noexcept {
    if (S2 && layout.mid_dim < 16 * 32) return hipErrorInvalidValue;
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
        sparse_w2_hip_detail::lossless_col_kernel<Rows, S2, List><<<grid, threads, 0, stream>>>(
            d_weights, d_weights + layout.codes_bytes, d_h, d_out, d_expert_ids,
            static_cast<unsigned>(layout.num_experts), static_cast<unsigned>(layout.mid_dim), width, nz);
        return hipGetLastError();
    };
    return layout.out_dim % 4U == 0 ? launch.template operator()<4>() : launch.template operator()<2>();
#else
    (void)stream;
    (void)nz;
    return hipErrorNotSupported;
#endif
}

[[nodiscard]] inline hipError_t launch_sparse_w2_lossless_col_hip(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_h, float* d_out, unsigned slots,
    hipStream_t stream = nullptr, const unsigned* d_expert_ids = nullptr) noexcept {
    return launch_sparse_w2_lossless_col_hip<false, false>(layout, d_weights, d_h, d_out, slots, stream, d_expert_ids, {});
}

// Same buffers and ID semantics as launch_sparse_w2_lossless_col_hip, for
// 1..8 total slots. For finite activations and decoded weights, use IEEE FP32
// with FTZ and fast math off: skip both signed zeros, round code * scale,
// then weight * activation, then add separately in increasing input order.
// S2 selects pack_s2 storage. List consumes device-resident union indices.
template<bool S2, bool List>
[[nodiscard]] inline hipError_t launch_sparse_w2_lossless_col_dot_vec(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_h, float* d_out, unsigned slots,
    hipStream_t stream, const unsigned* d_expert_ids, NzView nz) noexcept {
    if (S2 && layout.mid_dim < 16 * 32) return hipErrorInvalidValue;
    constexpr auto limit = std::numeric_limits<unsigned>::max();
    if (!d_weights || !d_h || !d_out || !slots || slots > 8U ||
        (!d_expert_ids && slots > layout.num_experts) || layout.num_experts > limit ||
        !layout.mid_dim || layout.mid_dim % 32U || layout.mid_dim > limit ||
        !layout.out_dim || layout.out_dim % 2U || layout.out_dim > limit)
        return hipErrorInvalidValue;
#if defined(__HIPCC__)
    const auto width = static_cast<unsigned>(layout.out_dim);
    const auto address = reinterpret_cast<std::uintptr_t>(d_weights);
    const auto launch = [&]<unsigned T, unsigned Rows>() {
        constexpr unsigned threads = kSparseW2HipGemvThreadsPerBlock;
        const dim3 grid(1U + (width - 1U) / (threads * Rows), slots);
        sparse_w2_hip_detail::lossless_col_vec_kernel<T, Rows, S2, List><<<grid, threads, 0, stream>>>(
            d_weights, d_weights + layout.codes_bytes, d_h, d_out, d_expert_ids, slots,
            static_cast<unsigned>(layout.num_experts), static_cast<unsigned>(layout.mid_dim), width, nz);
        return hipGetLastError();
    };
    const auto dispatch = [&]<unsigned T>() {
        if constexpr (T == 1) {
            if ((address | width) % 16U == 0) return launch.template operator()<T, 16>();
        }
        if ((address | width) % 8U == 0) return launch.template operator()<T, 8>();
        return launch.template operator()<T, 2>();
    };
    if (slots == 1) return dispatch.template operator()<1>();
    if (slots == 2) return dispatch.template operator()<2>();
    if (slots <= 4) return dispatch.template operator()<4>();
    return dispatch.template operator()<8>();
#else
    (void)stream;
    (void)nz;
    return hipErrorNotSupported;
#endif
}

[[nodiscard]] inline hipError_t launch_sparse_w2_lossless_col_dot_vec(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_h, float* d_out, unsigned slots,
    hipStream_t stream = nullptr, const unsigned* d_expert_ids = nullptr) noexcept {
    return launch_sparse_w2_lossless_col_dot_vec<false, false>(layout, d_weights, d_h, d_out, slots, stream, d_expert_ids, {});
}
#endif

} // namespace strix::moe
