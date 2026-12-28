#pragma once

#include "strix/moe/sparse_w2.hpp"
#include <cuda_runtime.h>
#include <vector>

namespace strix::moe {

// Host staging for separate device planes. Regrouping scales is lossy.
struct W2ColPlanes {
    W2ColLayout layout;
    std::vector<std::uint8_t> codes, scales;
};

[[nodiscard]] inline W2ColPlanes prepare_w2_col(
    std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
    std::size_t experts, std::size_t rows, std::size_t cols) {
    const auto layout = make_w2_col_layout(experts, rows, cols);
    if (codes.size() != layout.total_codes_bytes || scales.size() != layout.total_scales_bytes)
        throw std::invalid_argument("prepare_w2_col: wrong plane sizes");
    W2ColPlanes out{layout, std::vector<std::uint8_t>(codes.size()),
                    std::vector<std::uint8_t>(scales.size())};
    transpose_mxfp4_row_to_col(codes, scales, out.codes, out.scales, layout);
    return out;
}

#if defined(__CUDACC__)
#include <atomic>
#include <math_constants.h>
namespace sparse_w2_detail {
template<bool Pdl>
__global__ void pack_mask(const float* h, std::uint32_t* mask, unsigned mid, unsigned words) {
#if CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Pdl) cudaGridDependencySynchronize();
#endif
    const unsigned lane = threadIdx.x & 31U;
    const unsigned word = blockIdx.x * (blockDim.x / 32U) + threadIdx.x / 32U;
    if (word < words) {
        const unsigned col = word * 32U + lane;
        const bool active = col < mid && (__float_as_uint(h[std::size_t(blockIdx.y) * mid + col])
                                          & 0x7fffffffU) != 0;
        const unsigned bits = __ballot_sync(0xffffffffU, active);
        if (lane == 0) mask[std::size_t(blockIdx.y) * words + word] = bits;
    }
#if CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Pdl) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float decode_e8m0(std::uint8_t exponent) {
    if (exponent == 0xFFU) return CUDART_NAN_F;
    return __uint_as_float(exponent ? (static_cast<unsigned>(exponent) << 23U) : 0x00400000U);
}

__device__ __forceinline__ float decode_e2m1(unsigned nibble) {
    // Branchless E2M1 magnitude lookup matching mxfp4_soa.hpp:
    // {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    const unsigned m = nibble & 0x07U;
    float mag;
    switch (m) {
        case 0U: mag = 0.0F; break;
        case 1U: mag = 0.5F; break;
        case 2U: mag = 1.0F; break;
        case 3U: mag = 1.5F; break;
        case 4U: mag = 2.0F; break;
        case 5U: mag = 3.0F; break;
        case 6U: mag = 4.0F; break;
        default: mag = 6.0F; break;
    }
    return (nibble & 0x08U) ? -mag : mag;
}

template<unsigned WarpsPerBlock, bool Pdl>
__global__ void sparse_w2_gemv_kernel(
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
#if CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Pdl) cudaGridDependencySynchronize();
#endif
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned rb = blockIdx.x * WarpsPerBlock + warp;
    if (rb >= out_blocks) return;

    const unsigned slot = blockIdx.y;
    const unsigned expert = expert_ids ? __ldg(expert_ids + slot) : slot;
    if (expert_ids && expert >= num_experts) {
        out[std::size_t(slot) * out_dim + std::size_t(rb) * kMxfp4BlockElements + lane] = 0.0F;
        return;
    }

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
    for (unsigned w = 0; w < mask_words_per_slot; ++w) {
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

#if CUDART_VERSION >= 12000
inline cudaError_t check_sm120_pdl_support() {
    static std::atomic<int> cache[64]{}; // 0 = unknown, 1 = sm_120, 2 = not sm_120
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    if (device >= 0 && device < 64) {
        const int cached = cache[device].load(std::memory_order_relaxed);
        if (cached != 0) return cached == 1 ? cudaSuccess : cudaErrorNotSupported;
    }
    int major = 0, minor = 0;
    status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (status != cudaSuccess) return status;
    const bool ok = (major == 12 && minor == 0);
    if (device >= 0 && device < 64) {
        cache[device].store(ok ? 1 : 2, std::memory_order_relaxed);
    }
    return ok ? cudaSuccess : cudaErrorNotSupported;
}
#endif

} // namespace sparse_w2_detail

// Enqueue after post-activation W1 on the same stream. Each slot overwrites
// mask_words(mid) words, including zero tail bits. Both signs of zero are inactive.
// PDL requires a native sm_120a build; pack_mask<true> triggers downstream PDL consumers.
[[nodiscard]] inline cudaError_t launch_w1_nz_mask(
    const float* d_h, std::uint32_t* d_h_nz_mask, unsigned slots, unsigned mid,
    cudaStream_t stream, bool pdl = false) {
    if (!d_h || !d_h_nz_mask || !slots || slots > 65535U || !mid)
        return cudaErrorInvalidValue;
    const auto words = static_cast<unsigned>(mask_words(mid));
    const dim3 grid((words + 7U) / 8U, slots);
    if (!pdl) {
        sparse_w2_detail::pack_mask<false><<<grid, 256, 0, stream>>>(d_h, d_h_nz_mask, mid, words);
        return cudaGetLastError();
    }
#if CUDART_VERSION >= 12000
    const cudaError_t status = sparse_w2_detail::check_sm120_pdl_support();
    if (status != cudaSuccess) return status;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, sparse_w2_detail::pack_mask<true>, d_h, d_h_nz_mask, mid, words);
#else
    return cudaErrorNotSupported;
#endif
}

// Sparse column-gathering W2 GEMV over transposed W2ColLayout planar MXFP4_SOA experts:
//   out[slot, r] = sum_{k: h_nz_mask[slot, k] == 1} h[slot, k] * W2_col[expert, k, r]
// where expert = d_expert_ids ? d_expert_ids[slot] : slot.
//
// Requirements:
// - out_dim and mid_dim must be positive multiples of 32.
// - d_w2_col_codes must be 16-byte aligned (guaranteed by cudaMalloc).
// - If d_expert_ids != nullptr, num_experts must be > 0; out-of-bounds expert ids write 0.0f.
// - If d_expert_ids == nullptr and num_experts > 0, slots must be <= num_experts.
// - PDL requires a native sm_120a build and a producer trigger on the same stream.
[[nodiscard]] inline cudaError_t launch_sparse_w2_gemv(
    const std::uint8_t* d_w2_col_codes,
    const std::uint8_t* d_w2_col_scales,
    const float* d_h,
    const std::uint32_t* d_h_nz_mask,
    float* d_out,
    unsigned slots,
    unsigned out_dim,
    unsigned mid_dim,
    cudaStream_t stream = nullptr,
    const unsigned* d_expert_ids = nullptr,
    unsigned num_experts = 0,
    bool pdl = false) {
    if (!d_w2_col_codes || !d_w2_col_scales || !d_h || !d_h_nz_mask || !d_out ||
        slots == 0U || slots > 65535U || out_dim == 0U || mid_dim == 0U ||
        (out_dim % kMxfp4BlockElements) != 0U || (mid_dim % kMxfp4BlockElements) != 0U ||
        !mxfp4_is_aligned(d_w2_col_codes, kMxfp4SoaAlignment) ||
        (d_expert_ids != nullptr && num_experts == 0U) ||
        (d_expert_ids == nullptr && num_experts > 0U && slots > num_experts)) {
        return cudaErrorInvalidValue;
    }

    constexpr unsigned kWarpsPerBlock = 4U;
    constexpr unsigned kThreadsPerBlock = kWarpsPerBlock * 32U;
    const unsigned out_blocks = out_dim / static_cast<unsigned>(kMxfp4BlockElements);
    const unsigned words = static_cast<unsigned>(mask_words(mid_dim));
    const dim3 grid((out_blocks + kWarpsPerBlock - 1U) / kWarpsPerBlock, slots);

    if (!pdl) {
        sparse_w2_detail::sparse_w2_gemv_kernel<kWarpsPerBlock, false>
            <<<grid, kThreadsPerBlock, 0, stream>>>(
                d_w2_col_codes, d_w2_col_scales, d_h, d_h_nz_mask, d_out,
                d_expert_ids, out_dim, mid_dim, out_blocks, words, num_experts);
        return cudaGetLastError();
    }
#if CUDART_VERSION >= 12000
    const cudaError_t status = sparse_w2_detail::check_sm120_pdl_support();
    if (status != cudaSuccess) return status;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kThreadsPerBlock);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(
        &cfg, sparse_w2_detail::sparse_w2_gemv_kernel<kWarpsPerBlock, true>,
        d_w2_col_codes, d_w2_col_scales, d_h, d_h_nz_mask, d_out,
        d_expert_ids, out_dim, mid_dim, out_blocks, words, num_experts);
#else
    return cudaErrorNotSupported;
#endif
}
#endif
} // namespace strix::moe
