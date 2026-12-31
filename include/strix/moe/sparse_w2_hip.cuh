#pragma once

// HIP (gfx1151, wave32) port of sparse_w2 CUDA kernels.
// On HIP TUs, include the HIP runtime header before standard library headers so
// math/string device overloads are visible.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
#include <hip/hip_runtime_api.h>
#endif

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "strix/moe/sparse_w2.hpp"

namespace strix::moe {

inline constexpr unsigned kSparseW2HipWaveSize = 32U;
inline constexpr unsigned kSparseW2HipMaskWarpsPerBlock = 8U;
inline constexpr unsigned kSparseW2HipMaskThreadsPerBlock =
    kSparseW2HipMaskWarpsPerBlock * kSparseW2HipWaveSize; // 256
inline constexpr unsigned kSparseW2HipGemvWarpsPerBlock = 4U;
inline constexpr unsigned kSparseW2HipGemvThreadsPerBlock =
    kSparseW2HipGemvWarpsPerBlock * kSparseW2HipWaveSize; // 128
inline constexpr unsigned kSparseW2HipMaxSlots = 65535U;

#if defined(__HIPCC__)
inline constexpr bool kSparseW2HipEnabled = true;
#else
inline constexpr bool kSparseW2HipEnabled = false;
#endif

static_assert(kMxfp4BlockElements == kSparseW2HipWaveSize,
              "sparse_w2_hip assumes 32-element MXFP4 blocks matching wave32");

// Host-safe argument validation shared by HIP launchers and non-HIP callers/tests.
[[nodiscard]] inline bool sparse_w2_hip_mask_args_valid(
    const float* d_h,
    const std::uint32_t* d_h_nz_mask,
    unsigned slots,
    unsigned mid) noexcept {
    return d_h != nullptr && d_h_nz_mask != nullptr &&
           slots > 0U && slots <= kSparseW2HipMaxSlots && mid > 0U;
}

[[nodiscard]] inline bool sparse_w2_hip_gemv_args_valid(
    const std::uint8_t* d_w2_col_codes,
    const std::uint8_t* d_w2_col_scales,
    const float* d_h,
    const std::uint32_t* d_h_nz_mask,
    const float* d_out,
    unsigned slots,
    unsigned out_dim,
    unsigned mid_dim,
    const unsigned* d_expert_ids = nullptr,
    unsigned num_experts = 0U) noexcept {
    return d_w2_col_codes != nullptr && d_w2_col_scales != nullptr &&
           d_h != nullptr && d_h_nz_mask != nullptr && d_out != nullptr &&
           slots > 0U && slots <= kSparseW2HipMaxSlots &&
           out_dim > 0U && mid_dim > 0U &&
           (out_dim % kMxfp4BlockElements) == 0U &&
           (mid_dim % kMxfp4BlockElements) == 0U &&
           mxfp4_is_aligned(d_w2_col_codes, kMxfp4SoaAlignment) &&
           (d_expert_ids == nullptr || num_experts > 0U);
}

#if defined(__HIPCC__)

#if !defined(__CUDACC__)
// Host staging for separate device planes on HIP-only builds (mirrors sparse_w2_cuda.cuh).
struct W2ColPlanes {
    W2ColLayout layout;
    std::vector<std::uint8_t> codes, scales;
};

[[nodiscard]] inline W2ColPlanes prepare_w2_col(
    std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
    std::size_t experts, std::size_t rows, std::size_t cols) {
    const auto layout = make_w2_col_layout(experts, rows, cols);
    if (codes.size() != layout.total_codes_bytes || scales.size() != layout.total_scales_bytes) {
        throw std::invalid_argument("prepare_w2_col: wrong plane sizes");
    }
    W2ColPlanes out{layout, std::vector<std::uint8_t>(codes.size()),
                    std::vector<std::uint8_t>(scales.size())};
    transpose_mxfp4_row_to_col(codes, scales, out.codes, out.scales, layout);
    return out;
}
#endif

namespace sparse_w2_hip_detail {

// Pack 1-bit nonzero mask of post-activation hidden vectors h[slots, mid] into
// mask[slots, mask_words(mid)]. Both +0.0F and -0.0F are inactive; tail bits
// beyond mid in the final word are guaranteed zero.
// Native wave32 on gfx1151 (1 wave32 per 32-bit word); also safe on wave64.
__global__ __launch_bounds__(kSparseW2HipMaskThreadsPerBlock)
void pack_mask_kernel(const float* __restrict__ h,
                      std::uint32_t* __restrict__ mask,
                      unsigned mid,
                      unsigned words) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned word =
        blockIdx.x * kSparseW2HipMaskWarpsPerBlock + (threadIdx.x >> 5U);
    if (warpSize == 32 && word >= words) return;

    const std::size_t col = std::size_t(word) * 32U + lane;
    const bool active =
        col < std::size_t(mid) &&
        (__float_as_uint(h[std::size_t(blockIdx.y) * mid + col]) & 0x7fffffffU) != 0U;

    const std::uint64_t ballot = static_cast<std::uint64_t>(__ballot(active ? 1 : 0));
    const std::uint32_t bits = static_cast<std::uint32_t>(
        (warpSize == 64 && (threadIdx.x & 32U) != 0U) ? (ballot >> 32U) : ballot);

    if (lane == 0U && word < words) {
        mask[std::size_t(blockIdx.y) * words + word] = bits;
    }
}

// Exact OCP MX E8M0 scale decode matching mxfp4_soa.hpp and sparse_w2_cuda.cuh:
// - 0xFF -> quiet NaN (0x7fc00000)
// - 0x00 -> 2^-127 subnormal (0x00400000)
// - 1..254 -> 2^(exponent - 127)
__device__ __forceinline__ float decode_e8m0(std::uint8_t exponent) {
    if (exponent == 0xFFU) return __uint_as_float(0x7fc00000U);
    return __uint_as_float(exponent ? (static_cast<unsigned>(exponent) << 23U) : 0x00400000U);
}

// Branchless OCP MX E2M1 nibble decode matching mxfp4_soa.hpp:
// magnitudes {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 is sign.
// Encoded as 4-bit half-units {0, 1, 2, 3, 4, 6, 8, 12} packed in 0xC8643210U.
__device__ __forceinline__ float decode_e2m1(unsigned nibble) {
    const unsigned half_units = (0xC8643210U >> ((nibble & 0x07U) << 2U)) & 0x0FU;
    const float mag = static_cast<float>(half_units) * 0.5F;
    return __uint_as_float(__float_as_uint(mag) | ((nibble & 0x08U) << 28U));
}

template <unsigned WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * kSparseW2HipWaveSize)
void sparse_w2_gemv_kernel(
    const std::uint8_t* __restrict__ w2_col_codes,
    const std::uint8_t* __restrict__ w2_col_scales,
    const float* __restrict__ h,
    const std::uint32_t* __restrict__ h_nz_mask,
    float* __restrict__ out,
    const unsigned* __restrict__ expert_ids,
    unsigned out_dim,
    unsigned mid_dim,
    unsigned out_blocks,
    unsigned mask_words_per_slot,
    unsigned num_experts) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned rb = blockIdx.x * WarpsPerBlock + warp;
    if (rb >= out_blocks) return;

    const unsigned slot = blockIdx.y;
    const unsigned expert = expert_ids ? __ldg(expert_ids + slot) : slot;
    if (expert_ids && expert >= num_experts) return;

    const std::size_t expert_scales_bytes = std::size_t(mid_dim) * out_blocks;
    const std::size_t expert_codes_bytes = expert_scales_bytes * kMxfp4CodeBytesPerBlock;

    const std::uint8_t* __restrict__ exp_codes =
        w2_col_codes + std::size_t(expert) * expert_codes_bytes;
    const std::uint8_t* __restrict__ exp_scales =
        w2_col_scales + std::size_t(expert) * expert_scales_bytes;
    const float* __restrict__ slot_h = h + std::size_t(slot) * mid_dim;
    const std::uint32_t* __restrict__ slot_mask =
        h_nz_mask + std::size_t(slot) * mask_words_per_slot;

    // Each group of 8 lanes shares one coalesced uint32_t (4 packed bytes = 8 nibbles),
    // covering all 32 contiguous output elements of block rb in a single 16B load.
    const unsigned word_idx = lane >> 3U;
    const unsigned nibble_shift = (lane & 7U) * 4U;
    const std::size_t out_block_base = rb;

    float acc = 0.0F;
    for (unsigned w = 0U; w < mask_words_per_slot; ++w) {
        std::uint32_t mask = __ldg(slot_mask + w);
        if (mask == 0U) continue;
        const unsigned k_base = w * 32U;
        while (mask != 0U) {
            const unsigned bit = static_cast<unsigned>(__ffs(static_cast<int>(mask)) - 1);
            mask &= (mask - 1U);
            const unsigned k = k_base + bit;
            const float h_val = __ldg(slot_h + k);
            const std::size_t blk_idx = std::size_t(k) * out_blocks + out_block_base;
            const float scale = decode_e8m0(__ldg(exp_scales + blk_idx));
            const auto* codes_u32 = reinterpret_cast<const std::uint32_t*>(
                exp_codes + blk_idx * kMxfp4CodeBytesPerBlock);
            const std::uint32_t packed = __ldg(codes_u32 + word_idx);
            const unsigned nib = (packed >> nibble_shift) & 0x0FU;
            acc = fmaf(h_val * scale, decode_e2m1(nib), acc);
        }
    }

    out[std::size_t(slot) * out_dim + std::size_t(rb) * kMxfp4BlockElements + lane] = acc;
}

} // namespace sparse_w2_hip_detail

#if !defined(__CUDACC__)
// Expose decode helpers under sparse_w2_detail on HIP-only builds for parity with
// sparse_w2_cuda.cuh (e.g. GPU row->col transpose helpers).
namespace sparse_w2_detail {
using sparse_w2_hip_detail::decode_e8m0;
using sparse_w2_hip_detail::decode_e2m1;
} // namespace sparse_w2_detail
#endif

// Enqueue after post-activation W1 on the same HIP stream. Each slot overwrites
// mask_words(mid) uint32_t words, zeroing any tail bits beyond mid. Both +0.0F
// and -0.0F are treated as inactive.
[[nodiscard]] inline hipError_t launch_w1_nz_mask_hip(
    const float* d_h,
    std::uint32_t* d_h_nz_mask,
    unsigned slots,
    unsigned mid,
    hipStream_t stream = nullptr) {
    if (!sparse_w2_hip_mask_args_valid(d_h, d_h_nz_mask, slots, mid)) {
        return hipErrorInvalidValue;
    }
    const auto words = static_cast<unsigned>(mask_words(mid));
    const dim3 grid((words + kSparseW2HipMaskWarpsPerBlock - 1U) / kSparseW2HipMaskWarpsPerBlock,
                    slots);
    const dim3 block(kSparseW2HipMaskThreadsPerBlock);
    sparse_w2_hip_detail::pack_mask_kernel<<<grid, block, 0, stream>>>(
        d_h, d_h_nz_mask, mid, words);
    return hipGetLastError();
}

// Sparse column-gathering W2 GEMV over transposed W2ColLayout planar MXFP4_SOA experts:
//   out[slot, r] = sum_{k: h_nz_mask[slot, k] == 1} h[slot, k] * W2_col[expert, k, r]
// where expert = d_expert_ids ? d_expert_ids[slot] : slot.
//
// Requirements:
// - out_dim and mid_dim must be positive multiples of 32.
// - d_w2_col_codes must be 16-byte aligned (guaranteed by hipMalloc).
// - If d_expert_ids != nullptr, num_experts must be > 0; out-of-bounds expert ids are skipped.
[[nodiscard]] inline hipError_t launch_sparse_w2_gemv_hip(
    const std::uint8_t* d_w2_col_codes,
    const std::uint8_t* d_w2_col_scales,
    const float* d_h,
    const std::uint32_t* d_h_nz_mask,
    float* d_out,
    unsigned slots,
    unsigned out_dim,
    unsigned mid_dim,
    hipStream_t stream = nullptr,
    const unsigned* d_expert_ids = nullptr,
    unsigned num_experts = 0) {
    if (!sparse_w2_hip_gemv_args_valid(d_w2_col_codes, d_w2_col_scales, d_h, d_h_nz_mask, d_out,
                                       slots, out_dim, mid_dim, d_expert_ids, num_experts)) {
        return hipErrorInvalidValue;
    }

    constexpr unsigned kWarpsPerBlock = kSparseW2HipGemvWarpsPerBlock;
    constexpr unsigned kThreadsPerBlock = kSparseW2HipGemvThreadsPerBlock;
    const unsigned out_blocks = out_dim / static_cast<unsigned>(kMxfp4BlockElements);
    const unsigned words = static_cast<unsigned>(mask_words(mid_dim));
    const dim3 grid((out_blocks + kWarpsPerBlock - 1U) / kWarpsPerBlock, slots);
    const dim3 block(kThreadsPerBlock);

    sparse_w2_hip_detail::sparse_w2_gemv_kernel<kWarpsPerBlock><<<grid, block, 0, stream>>>(
        d_w2_col_codes, d_w2_col_scales, d_h, d_h_nz_mask, d_out,
        d_expert_ids, out_dim, mid_dim, out_blocks, words, num_experts);
    return hipGetLastError();
}

#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)

// Host-only HIP-API declarations when compiled by a non-HIPCC host compiler with
// HIP runtime API headers available.
[[nodiscard]] inline hipError_t launch_w1_nz_mask_hip(
    const float* /*d_h*/,
    std::uint32_t* /*d_h_nz_mask*/,
    unsigned /*slots*/,
    unsigned /*mid*/,
    hipStream_t /*stream*/ = nullptr) noexcept {
    return hipErrorNotSupported;
}

[[nodiscard]] inline hipError_t launch_sparse_w2_gemv_hip(
    const std::uint8_t* /*d_w2_col_codes*/,
    const std::uint8_t* /*d_w2_col_scales*/,
    const float* /*d_h*/,
    const std::uint32_t* /*d_h_nz_mask*/,
    float* /*d_out*/,
    unsigned /*slots*/,
    unsigned /*out_dim*/,
    unsigned /*mid_dim*/,
    hipStream_t /*stream*/ = nullptr,
    const unsigned* /*d_expert_ids*/ = nullptr,
    unsigned /*num_experts*/ = 0) noexcept {
    return hipErrorNotSupported;
}

#endif

} // namespace strix::moe
