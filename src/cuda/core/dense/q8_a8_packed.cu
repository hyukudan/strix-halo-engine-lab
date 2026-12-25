#include "q8_a8_packed.cuh"
#include "a8_helpers.cuh"
#include "../common.cuh"
#include "../../arch/capability.hpp"

#include "strix/numeric/declared.hpp"

namespace strix::cuda::core::dense {
namespace {

constexpr unsigned kFull = 0xffffffffU;

// ---- A8 ------------------------------------------------------------------------------------------------------------
// One warp per (row, group): lane j holds element j. amax ignores NaN as std::max(amax, |v|) does from 0; the clamp is
// std::min(127, std::max(-127, rint(v / delta))) with its comparison order (a NaN quotient gives -127).
__global__ void quantize_a8_kernel(const float* __restrict__ x, std::uint32_t rows, std::uint32_t groups, std::uint32_t x_stride,
                                   std::int8_t* __restrict__ codes, float* __restrict__ deltas, std::int32_t* __restrict__ sums,
                                   std::uint32_t out_stride) {
    // no early PDL trigger: a dependent GEMV launched at this kernel's entry sat resident beside it and slowed this
    // latency-bound kernel ~2x on the PRO; every CTA triggers implicitly when it exits
    const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32U, lane = threadIdx.x & 31U;
    if (warp >= rows * groups) return;
    const std::uint32_t r = warp / groups, g = warp % groups;
    const float v = x[std::size_t{r} * x_stride + g * 32U + lane];
    detail::store_a8_group(v, codes, deltas, sums, std::size_t{r} * (out_stride / 32U) + g, lane);
}

// ---- Q8_0 x A8 decode product -------------------------------------------------------------------------------------
// One warp per output row. The weight row is read in chunks of 32 blocks (1088 bytes) staged in shared memory by
// 16-byte loads; lane l then owns block c0 + l, i.e. the lane class of product_q8_0: groups l, l + 32, ... in ascending
// order, acc = acc + float(dot) * (scale * delta) from 0, then the butterfly v += shfl_xor(v, d), d = 16 .. 1.
constexpr unsigned kQ8Warps = 8, kChunkBytes = 32U * 34U, kChunkPad = 16U;

__device__ __forceinline__ std::uint32_t lds_u32(const std::uint8_t* p) { return *reinterpret_cast<const std::uint32_t*>(p); }

template <int R, bool Aligned16, unsigned Warps = kQ8Warps>
__global__ void __launch_bounds__(Warps * 32)
q8_0_a8_kernel(const std::uint8_t* __restrict__ weight, std::size_t row_bytes, std::uint32_t first, std::uint32_t count,
               std::uint32_t per_group, std::uint32_t k_offset, std::uint32_t width, const std::int8_t* __restrict__ codes,
               const float* __restrict__ deltas, std::uint32_t x_stride, float* __restrict__ out, std::uint32_t out_stride,
               bool accumulate) {
    __shared__ __align__(16) std::uint8_t stage[Warps][kChunkBytes + kChunkPad];
    const std::uint32_t wib = threadIdx.x / 32U, lane = threadIdx.x & 31U;
    const std::uint32_t o = blockIdx.x * Warps + wib;
    const std::uint32_t groups = width / 32U;
    const std::uint8_t* wrow = o < count ? weight + std::size_t{first + o} * row_bytes + std::size_t{k_offset / 32U} * 34U
                                         : nullptr;
    // Chunk c + 1 is loaded into registers (at most 3 x 16 bytes per lane) while chunk c is computed from shared memory.
    // Issue chunk 0's immutable weight prefetch before pdl_wait so HBM latency overlaps the preceding A8 quantize/norm.
    uint4 pf[3];
    auto prefetch = [&](std::uint32_t c0) {
        if constexpr (Aligned16) {
            const std::uint32_t n = groups - c0 < 32U ? groups - c0 : 32U, v16 = n * 34U / 16U;
            const uint4* src = reinterpret_cast<const uint4*>(wrow + std::size_t{c0} * 34U);
#pragma unroll
            for (int k = 0; k < 3; ++k)
                if (lane + 32U * k < v16) pf[k] = __ldg(src + lane + 32U * k);
        }
    };
    if (o < count) prefetch(0);
    (void)::strix::cuda_core::pdl_wait();
    if (o >= count) return;
    const std::uint32_t xg = o / per_group;
    const std::int8_t* xc[R];
    const float* xd[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        xc[r] = codes + std::size_t(r) * x_stride + std::size_t{xg} * width;
        xd[r] = deltas + (std::size_t(r) * x_stride + std::size_t{xg} * width) / 32U;
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0F;
    std::uint8_t* s = stage[wib];
    for (std::uint32_t c0 = 0; c0 < groups; c0 += 32U) {
        const std::uint32_t n = groups - c0 < 32U ? groups - c0 : 32U, bytes = n * 34U;
        if constexpr (Aligned16) {
            const std::uint32_t v16 = bytes / 16U;
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 3; ++k)
                if (lane + 32U * k < v16) reinterpret_cast<uint4*>(s)[lane + 32U * k] = pf[k];
            for (std::uint32_t i = v16 * 8U + lane; i < bytes / 2U; i += 32U)  // tail of a partial chunk (n % 8 != 0)
                reinterpret_cast<std::uint16_t*>(s)[i] =
                    __ldg(reinterpret_cast<const std::uint16_t*>(wrow + std::size_t{c0} * 34U) + i);
            __syncwarp();
            if (c0 + 32U < groups) prefetch(c0 + 32U);
        } else {
            // Alignment-safe path for non-16B-aligned rows (e.g. MLA attn_k_b head_in=192 -> 204 B/row, 4B aligned).
            const std::uint8_t* src_b = wrow + std::size_t{c0} * 34U;
            __syncwarp();
            if ((reinterpret_cast<std::uintptr_t>(src_b) & 3U) == 0U) {
                const std::uint32_t v4 = bytes >> 2U;
                const auto* src32 = reinterpret_cast<const std::uint32_t*>(src_b);
                auto* dst32 = reinterpret_cast<std::uint32_t*>(s);
                for (std::uint32_t i = lane; i < v4; i += 32U) dst32[i] = __ldg(src32 + i);
                if ((bytes & 2U) != 0U && lane == 0U) {
                    reinterpret_cast<std::uint16_t*>(s)[v4 * 2U] =
                        __ldg(reinterpret_cast<const std::uint16_t*>(src_b) + v4 * 2U);
                }
            } else {
                const std::uint32_t v2 = bytes >> 1U;
                const auto* src16 = reinterpret_cast<const std::uint16_t*>(src_b);
                auto* dst16 = reinterpret_cast<std::uint16_t*>(s);
                for (std::uint32_t i = lane; i < v2; i += 32U) dst16[i] = __ldg(src16 + i);
            }
            __syncwarp();
        }
        if (lane < n) {
            const std::uint32_t off = lane * 34U, cstart = off + 2U, base = cstart & ~3U, sh = (cstart & 3U) * 8U;
            const std::uint32_t dword = lds_u32(s + (off & ~3U));
            const auto dbits = static_cast<std::uint16_t>((off & 3U) ? dword >> 16U : dword & 0xffffU);
            const float scale = numeric::f16_to_float(dbits);
            int wc[8];
            std::uint32_t prev = lds_u32(s + base);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::uint32_t next = lds_u32(s + base + 4U * (j + 1));
                wc[j] = static_cast<int>(__funnelshift_r(prev, next, sh));
                prev = next;
            }
            const std::uint32_t g = c0 + lane;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int4 a0 = __ldg(reinterpret_cast<const int4*>(xc[r] + 32U * g));
                const int4 a1 = __ldg(reinterpret_cast<const int4*>(xc[r] + 32U * g + 16U));
                int dot = 0;
                dot = __dp4a(wc[0], a0.x, dot); dot = __dp4a(wc[1], a0.y, dot);
                dot = __dp4a(wc[2], a0.z, dot); dot = __dp4a(wc[3], a0.w, dot);
                dot = __dp4a(wc[4], a1.x, dot); dot = __dp4a(wc[5], a1.y, dot);
                dot = __dp4a(wc[6], a1.z, dot); dot = __dp4a(wc[7], a1.w, dot);
                const float term = static_cast<float>(dot) * (scale * __ldg(xd[r] + g));
                acc[r] = acc[r] + term;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        for (unsigned d = 16U; d; d >>= 1U) v = v + __shfl_xor_sync(kFull, v, d);
        if (lane == 0) {
            float* y = out + std::size_t(r) * out_stride + o;
            *y = accumulate ? *y + v : v;
        }
    }
}

template <int R>
cudaError_t launch_q8(const PackedQ8A8Rows& v, std::uint32_t row0,
                      cudaStream_t stream) {
    const std::uintptr_t w_base =
        reinterpret_cast<std::uintptr_t>(v.weight + std::size_t{v.first} * v.weight_row_bytes +
                                         std::size_t{v.k_offset / 32U} * 34U);
    const bool aligned16 = ((w_base & 15U) == 0U) && ((v.weight_row_bytes & 15U) == 0U);
    // Use 4 warps/CTA for R=1 medium-output shapes (e.g. out=3072 -> 768 CTAs instead of 384 on 188-SM Blackwell,
    // avoiding the 8-CTA wave tail and raising warp residency/SM).
    const bool use_warps4 = aligned16 && (R == 1) && (v.count >= 1024U) && (v.count <= 4096U);
    const unsigned warps = use_warps4 ? 4U : kQ8Warps;
    const dim3 grid((v.count + warps - 1U) / warps), block(warps * 32U);
    const auto* codes = v.codes + std::size_t{row0} * v.x_stride;
    const auto* deltas = v.deltas + std::size_t{row0} * v.x_stride / 32U;
    auto* out = v.out + std::size_t{row0} * v.out_stride;
    if (aligned16) {
        if constexpr (R == 1) {
            if (use_warps4) {
                return ::strix::cuda_core::launch_pdl_smem_if(
                    ::strix::cuda::arch::has_pdl(), q8_0_a8_kernel<1, true, 4U>, grid, block, 0U, stream,
                    v.weight, v.weight_row_bytes, v.first, v.count, v.per_group, v.k_offset, v.width,
                    codes, deltas, v.x_stride, out, v.out_stride, v.accumulate);
            }
        }
        return ::strix::cuda_core::launch_pdl_smem_if(
            ::strix::cuda::arch::has_pdl(), q8_0_a8_kernel<R, true, kQ8Warps>, grid, block, 0U, stream,
            v.weight, v.weight_row_bytes, v.first, v.count, v.per_group, v.k_offset, v.width,
            codes, deltas, v.x_stride, out, v.out_stride, v.accumulate);
    }
    return ::strix::cuda_core::launch_pdl_smem_if(
        ::strix::cuda::arch::has_pdl(), q8_0_a8_kernel<R, false, kQ8Warps>, grid, block, 0U, stream,
        v.weight, v.weight_row_bytes, v.first, v.count, v.per_group, v.k_offset, v.width,
        codes, deltas, v.x_stride, out, v.out_stride, v.accumulate);
}

}  // namespace

cudaError_t launch_quantize_a8(const float* x, std::uint32_t rows, std::uint32_t groups, std::uint32_t x_stride,
                               std::int8_t* codes, float* deltas, std::int32_t* sums, std::uint32_t out_stride,
                               cudaStream_t stream) {
    const std::uint32_t warps = rows * groups;
    quantize_a8_kernel<<<(warps + 7U) / 8U, 256, 0, stream>>>(x, rows, groups, x_stride, codes, deltas, sums, out_stride);
    return cudaGetLastError();
}

cudaError_t launch_packed_q8_a8(const PackedQ8A8Rows& v, cudaStream_t stream) {
    for (std::uint32_t r0 = 0; r0 < v.rows; r0 += 8U) {
        const std::uint32_t n = v.rows - r0 < 8U ? v.rows - r0 : 8U;
        cudaError_t status = cudaSuccess;
        switch (n) {
        case 1: status = launch_q8<1>(v, r0, stream); break;
        case 2: status = launch_q8<2>(v, r0, stream); break;
        case 3: status = launch_q8<3>(v, r0, stream); break;
        case 4: status = launch_q8<4>(v, r0, stream); break;
        case 5: status = launch_q8<5>(v, r0, stream); break;
        case 6: status = launch_q8<6>(v, r0, stream); break;
        case 7: status = launch_q8<7>(v, r0, stream); break;
        default: status = launch_q8<8>(v, r0, stream); break;
        }
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

}  // namespace strix::cuda::core::dense
