#pragma once

#include <strix/moe/w2_lossless_col.hpp>
#include <strix/moe/w2_col_readers.hpp>
#include <cuda_runtime.h>
#include <cuda_fp4.h>

namespace strix::moe {
namespace w2_col_detail {

inline constexpr unsigned threads = 128;
static_assert(kMxfp4BlockElements == 32);

__device__ __forceinline__ float scale_float(unsigned s) {
    // E8M0 byte zero is 2^-127, a subnormal in FP32.
    return __uint_as_float(s == 0 ? 0x00400000U : s == 255 ? 0x7fc00000U : s << 23);
}

template<unsigned Rows, bool S2, bool List>
__global__ __launch_bounds__(threads) void gather(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, const int* ids,
    std::size_t experts, std::size_t mid, std::size_t out, NzView nz) {
    const std::size_t slot = blockIdx.y;
    const int id = ids ? ids[slot] : static_cast<int>(slot);
    const std::size_t e = static_cast<std::size_t>(id);
    const std::size_t r = (std::size_t(blockIdx.x) * threads + threadIdx.x) * Rows;
    const unsigned lane = threadIdx.x & 31U;
    if (r - lane * Rows >= out) return; // Only whole warps may exit before shuffles.

    float sum[Rows] = {};
    if (id >= 0 && e < experts) {
        const auto stride = out / 2;
        auto cursor = W2NzCursor::begin<List>(nz, slot, mid);
        for (std::size_t k = 0; k < mid; k += 32) {
            const bool live = !List || (cursor.mask(k) & (1U << lane));
            const float a = live ? x[slot * mid + k + lane] : 0.0F;
            unsigned mask = __ballot_sync(0xffffffffU, a != 0.0F);
            if (!mask) continue;
            const auto base = e * mid + k;
            unsigned s = 0;
            if constexpr (S2) {
                if (r < out) {
#pragma unroll
                    for (unsigned i = 0; i < Rows; ++i)
                        s |= unsigned(w2_scale<S2>(scales, experts, mid / 32, out, e, k / 32, r + i)) << (8 * i);
                }
            } else if (r < out) {
                const auto* p = scales + (base / 32) * out + r;
                if constexpr (Rows == 4) s = *reinterpret_cast<const unsigned*>(p);
                else s = *reinterpret_cast<const unsigned short*>(p);
            }
            float scale[Rows];
#pragma unroll
            for (unsigned i = 0; i < Rows; ++i)
                scale[i] = scale_float((s >> (8 * i)) & 255U);

            while (mask) {
                const unsigned j = __ffs(mask) - 1;
                mask &= mask - 1;
                const float v = __shfl_sync(0xffffffffU, a, j);
                if (r >= out) continue;
                const auto* p = codes + (base + j) * stride + r / 2;
                unsigned packed;
                if constexpr (Rows == 4) packed = *reinterpret_cast<const unsigned short*>(p);
                else packed = *p;
#pragma unroll
                for (unsigned i = 0; i < Rows; i += 2) {
                    const __half2 h = __nv_cvt_fp4x2_to_halfraw2(
                        static_cast<unsigned char>(packed >> (4 * i)), __NV_E2M1);
                    const float2 f = __half22float2(h);
                    // Match the non-contracted host dot, including product rounding.
                    const float lo = __fmul_rn(f.x, scale[i]);
                    const float hi = __fmul_rn(f.y, scale[i + 1]);
                    sum[i] = __fadd_rn(sum[i], __fmul_rn(lo, v));
                    sum[i + 1] = __fadd_rn(sum[i + 1], __fmul_rn(hi, v));
                }
            }
        }
    }
    if (r < out) {
#pragma unroll
        for (unsigned i = 0; i < Rows; ++i) y[slot * out + r + i] = sum[i];
    }
}
// One CTA per (first occurrence of expert, 64 outputs). Each of eight
// warps supplies one activation mask and consumes only its own set bits.
template<bool Grouped, bool S2, bool List>
__global__ void gather_vec(const std::uint8_t* codes, const std::uint8_t* scales,
                           const float* x, float* y, const int* ids,
                           std::size_t experts, std::size_t mid, std::size_t out,
                           unsigned slots, NzView nz) {
    constexpr unsigned Warps = 8;
    const unsigned slot = blockIdx.y;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const auto r = std::size_t(blockIdx.x) * 64;
    const int id = ids ? ids[slot] : static_cast<int>(slot);
    if (id < 0 || static_cast<std::size_t>(id) >= experts) {
        if (tid < 64) y[slot * out + r + tid] = 0.0F;
        return;
    }
    if constexpr (Grouped) {
        for (unsigned i = 0; i < slot; ++i)
            if (ids[i] == id) return;
    }
    // Without grouping all warps ballot the same slot, but only warp zero
    // consumes the tile. With grouping, warp t owns slot t.
    const unsigned t = Grouped ? warp : slot;
    const bool match = Grouped ? (t < slots && ids[t] == id) : warp == 0;
    const auto base = static_cast<std::size_t>(id) * mid;
    // Stage four scale blocks together to overlap independent global loads.
    constexpr unsigned batch = 4;
    __shared__ unsigned masks[batch][Warps];
    __shared__ unsigned words[batch][32][8];
    __shared__ unsigned exponents[batch][16];
    auto cursor = W2NzCursor::begin<List>(nz, match ? t : slot, mid);
    float lo = 0, hi = 0;
    for (std::size_t k = 0; k < mid; k += 32 * batch) {
        float a[batch];
        unsigned mask[batch];
#pragma unroll
        for (unsigned b = 0; b < batch; ++b) {
            const bool live = !List || (cursor.mask(k + 32 * b) & (1U << lane));
            a[b] = live && (!Grouped || match) && k + 32 * b < mid
                       ? x[t * mid + k + 32 * b + lane] : 0.0F;
            mask[b] = __ballot_sync(0xffffffffU, a[b] != 0.0F);
        }
        // Finish reading the previous tile before recycling its storage.
        __syncthreads();
        if constexpr (Grouped) {
#pragma unroll
            for (unsigned b = 0; b < batch; ++b)
                if (!lane) masks[b][warp] = mask[b];
            __syncthreads();
        }
#pragma unroll
        for (unsigned b = 0; b < batch; ++b) {
            unsigned active = mask[b];
            if constexpr (Grouped) {
#pragma unroll
                for (unsigned i = 0; i < Warps; ++i) active |= masks[b][i];
            }
            const auto row = base + k + 32 * b;
            if (active && tid < 16) {
                if constexpr (S2) {
                    unsigned word = 0;
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i)
                        word |= unsigned(w2_scale<S2>(scales, experts, mid / 32, out,
                            static_cast<unsigned>(id), k / 32 + b, r + tid * 4 + i)) << (8 * i);
                    exponents[b][tid] = word;
                } else {
                    const auto* p = scales + (row / 32) * out + r;
                    exponents[b][tid] = reinterpret_cast<const unsigned*>(p)[tid];
                }
            }
            // Eight adjacent lanes cover one group of 64 E2M1 codes.
            const unsigned j = tid / 8;
            if (active & (1U << j)) {
                const auto* p = codes + (row + j) * (out / 2) + r / 2;
                words[b][j][tid % 8] = reinterpret_cast<const unsigned*>(p)[tid % 8];
            }
        }
        __syncthreads();
        if (!match) continue;
#pragma unroll
        for (unsigned b = 0; b < batch; ++b) {
            if (!mask[b]) continue;
            const unsigned s = exponents[b][lane / 2] >> (16 * (lane % 2));
            const float sl = scale_float(s & 255U), sh = scale_float((s >> 8) & 255U);
            while (mask[b]) {
                const unsigned j = __ffs(mask[b]) - 1;
                mask[b] &= mask[b] - 1;
                const float v = __shfl_sync(0xffffffffU, a[b], j);
                const auto pair = static_cast<unsigned char>(
                    words[b][j][lane / 4] >> (8 * (lane % 4)));
                const __half2 h = __nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1);
                const float2 f = __half22float2(h);
                // E2M1 is exact in half. Round each FP32 operation as in gather.
                lo = __fadd_rn(lo, __fmul_rn(__fmul_rn(f.x, sl), v));
                hi = __fadd_rn(hi, __fmul_rn(__fmul_rn(f.y, sh), v));
            }
        }
    }
    if (match) {
        y[t * out + r + lane * 2] = lo;
        y[t * out + r + lane * 2 + 1] = hi;
    }
}
} // namespace w2_col_detail

// Non-overlapping device buffers: contiguous layout planes, x[slots,mid], y[slots,out].
// Null IDs select expert = slot. Invalid explicit IDs produce a zero output row.
// Use finite weights and activations, FTZ off and a non-contracting host reference.
// S2 selects pack_s2 storage. List consumes device-resident union indices.
template<bool S2, bool List>
[[nodiscard]] inline cudaError_t launch_sparse_w2_lossless_col_dot(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_x, float* d_y, std::size_t slots,
    const int* d_expert_ids, cudaStream_t stream, NzView nz) {
    if (S2 && layout.mid_dim < 16 * 32) return cudaErrorInvalidValue;
    using namespace w2_col_detail;
    if (!d_weights || !d_x || !d_y || !slots || slots > 65535 ||
        (!d_expert_ids && slots > layout.num_experts) ||
        layout.mid_dim > SIZE_MAX / sizeof(float) / slots ||
        layout.out_dim > SIZE_MAX / sizeof(float) / slots ||
        (reinterpret_cast<std::uintptr_t>(d_weights) & 1U)) return cudaErrorInvalidValue;
    const bool wide = layout.out_dim % 4 == 0 &&
                      (reinterpret_cast<std::uintptr_t>(d_weights) & 3U) == 0;
    const auto blocks = (layout.out_dim - 1) / (threads * (wide ? 4 : 2)) + 1;
    if (blocks > 0x7fffffffU) return cudaErrorInvalidConfiguration;
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(slots));
    const auto* scales = d_weights + layout.codes_bytes;
    if (wide)
        gather<4, S2, List><<<grid, threads, 0, stream>>>(d_weights, scales, d_x, d_y, d_expert_ids,
                                               layout.num_experts, layout.mid_dim, layout.out_dim, nz);
    else
        gather<2, S2, List><<<grid, threads, 0, stream>>>(d_weights, scales, d_x, d_y, d_expert_ids,
                                               layout.num_experts, layout.mid_dim, layout.out_dim, nz);
    return cudaGetLastError();
}

[[nodiscard]] inline cudaError_t launch_sparse_w2_lossless_col_dot(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_x, float* d_y, std::size_t slots,
    const int* d_expert_ids = nullptr, cudaStream_t stream = nullptr) {
    return launch_sparse_w2_lossless_col_dot<false, false>(layout, d_weights, d_x, d_y, slots, d_expert_ids, stream, {});
}

// Same contract as the scalar launcher. Reuse across all matching IDs for
// up to eight slots on word-aligned, full tiles. Other shapes use gather.
// S2 selects pack_s2 storage. List consumes device-resident union indices.
template<bool S2, bool List>
[[nodiscard]] inline cudaError_t launch_sparse_w2_lossless_col_dot_vec(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_x, float* d_y, std::size_t slots,
    const int* d_expert_ids, cudaStream_t stream, NzView nz) {
    if (S2 && layout.mid_dim < 16 * 32) return cudaErrorInvalidValue;
    using namespace w2_col_detail;
    if (!d_weights || !d_x || !d_y || !slots || slots > 8 ||
        (!d_expert_ids && slots > layout.num_experts) ||
        layout.mid_dim > SIZE_MAX / sizeof(float) / slots ||
        layout.out_dim > SIZE_MAX / sizeof(float) / slots ||
        layout.out_dim % 64 || layout.out_dim / 64 > 0x7fffffffU ||
        (reinterpret_cast<std::uintptr_t>(d_weights) & 3U))
        return launch_sparse_w2_lossless_col_dot<S2, List>(layout, d_weights, d_x, d_y, slots,
                                                 d_expert_ids, stream, nz);
    const auto n = static_cast<unsigned>(slots);
    const dim3 grid(static_cast<unsigned>(layout.out_dim / 64), n);
    const auto* scales = d_weights + layout.codes_bytes;
    if (n == 1 || !d_expert_ids)
        gather_vec<false, S2, List><<<grid, 256, 0, stream>>>(d_weights, scales, d_x, d_y, d_expert_ids,
                                              layout.num_experts, layout.mid_dim, layout.out_dim, n, nz);
    else
        gather_vec<true, S2, List><<<grid, 256, 0, stream>>>(d_weights, scales, d_x, d_y, d_expert_ids,
                                               layout.num_experts, layout.mid_dim, layout.out_dim, n, nz);
    return cudaGetLastError();
}

[[nodiscard]] inline cudaError_t launch_sparse_w2_lossless_col_dot_vec(
    const W2LosslessColLayout& layout, const std::uint8_t* d_weights,
    const float* d_x, float* d_y, std::size_t slots,
    const int* d_expert_ids = nullptr, cudaStream_t stream = nullptr) {
    return launch_sparse_w2_lossless_col_dot_vec<false, false>(layout, d_weights, d_x, d_y, slots, d_expert_ids, stream, {});
}
} // namespace strix::moe
