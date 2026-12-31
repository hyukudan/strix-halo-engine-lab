#include "q8_a8_packed.cuh"
#include "a8_helpers.cuh"
#include "ops/glu/glu.hpp"
#include "../common.cuh"
#include "../ptx.cuh"
#include "../../arch/capability.hpp"

#include "strix/env_flags.hpp"
#include "strix/numeric/declared.hpp"

#include <atomic>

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

// ---- 2-stage cp.async SMEM-tiled Raw Q8_0 x A8 IMMA (m16n8k32.s8) Prefill GEMM -------------------------------------
// Computes BM=64 activation rows x BN in {64, 128} output rows across BK=64 (2 Q8_0 blocks) per stage.
// 8 warps = 2 warp-rows (32 rows/warp = 2 M-tiles) x 4 warp-cols (BN/4 outputs/warp = (BN/32) N-tiles):
//   - BN=128: acc[2][4][4] (32 regs -> 3 CTAs/SM), 28.6 KB 2-stage SMEM, 16 IMMA ops/stage, 2x X reuse!
//   - BN=64:  acc[2][2][4] (16 regs -> 4-5 CTAs/SM), 20.0 KB 2-stage SMEM, for count < 128 or per_group % 128 != 0.
// Zero integer div-by-17: 16-word half-warp coalesced cp.async.ca + 1-word tail; bank-conflict-free s_x[2][64][20]
// (16B-aligned for cp.async.cg) and s_raw[2][BN][17]; inline hardware __half2float scale decode (zero s_ws SMEM).
template <unsigned BN, bool RoundBf16, bool HasBias>
__global__ __launch_bounds__(256) void q8_0_a8_gemm_tiled_kernel(
    const std::uint8_t* __restrict__ weight, const float* __restrict__ bias,
    std::size_t weight_row_bytes, std::uint32_t count, std::uint32_t per_group, std::uint32_t width,
    const std::int8_t* __restrict__ codes, const float* __restrict__ deltas,
    std::uint32_t rows, std::uint32_t x_stride, float* __restrict__ out, std::uint16_t* __restrict__ out_bf16,
    std::uint32_t out_stride, std::uint32_t out_group_stride,
    std::uint32_t tiles_x, std::uint32_t tiles_y, std::uint32_t group_sz) {
    static_assert(BN == 64U || BN == 128U);
    constexpr unsigned kWarpN = BN / 4U;
    constexpr unsigned kNTiles = kWarpN / 8U;
    constexpr unsigned kRawPasses = (BN * 16U) / 256U;

    const std::uint32_t per = group_sz * tiles_y;
    const std::uint32_t grp = blockIdx.x / per;
    const std::uint32_t rem = blockIdx.x - grp * per;
    const std::uint32_t gsz = min(group_sz, tiles_x - grp * group_sz);
    const std::uint32_t ty = rem / gsz;
    const std::uint32_t tx = grp * group_sz + (rem - ty * gsz);

    const std::uint32_t o0 = tx * BN;
    const std::uint32_t r0 = ty * 64U;
    const std::uint32_t xg = o0 / per_group;
    const std::size_t xoff = std::size_t{xg} * width;
    const std::uint32_t num_steps = width >> 6U;  // width / 64

    __shared__ __align__(16) std::uint32_t s_x[2][64][20];    // stride 20 -> 16B-aligned & bank-conflict-free
    __shared__ __align__(16) std::uint32_t s_raw[2][BN][17];  // stride 17 -> bank-conflict-free
    __shared__ __align__(8) float s_xd[2][64][2];

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2U;     // 0: rows 0..31, 1: rows 32..63
    const unsigned wn = warp & 3U;      // 0..3: outs wn*kWarpN .. (wn+1)*kWarpN-1
    const unsigned gid = lane >> 2U;
    const unsigned tig = lane & 3U;

    const unsigned x_ri = t >> 2U;
    const unsigned x_c4 = t & 3U;
    const std::uint32_t x_rr = r0 + x_ri;
    const bool x_valid = (x_rr < rows);
    const std::int8_t* x_row_base = codes + static_cast<std::size_t>(x_rr) * x_stride + xoff + x_c4 * 16U;

    const std::uint32_t d_rr = r0 + t;
    const bool d_valid = (d_rr < rows);
    const float* d_row_base = deltas + (static_cast<std::size_t>(d_rr) * x_stride + xoff) / 32U;

    auto issue_stage = [&](std::uint32_t g0, unsigned buf) {
        ptx::cp_async16_zfill(ptx::smem_addr(&s_x[buf][x_ri][x_c4 * 4U]),
                              x_row_base + static_cast<std::size_t>(g0) * 32U, x_valid);
        if (t < 64U) {
            ptx::cp_async4_zfill(ptx::smem_addr(&s_xd[buf][t][0]), d_row_base + g0, d_valid);
            ptx::cp_async4_zfill(ptx::smem_addr(&s_xd[buf][t][1]), d_row_base + g0 + 1U, d_valid);
        }
        const std::size_t g_off = static_cast<std::size_t>(g0) * 34U;
#pragma unroll
        for (unsigned p = 0U; p < kRawPasses; ++p) {
            const unsigned idx = t + p * 256U;
            const unsigned oi = idx >> 4U;
            const unsigned wi = idx & 15U;
            const std::uint32_t oo = o0 + oi;
            const auto* wp = reinterpret_cast<const std::uint32_t*>(
                weight + static_cast<std::size_t>(oo) * weight_row_bytes + g_off) + wi;
            ptx::cp_async4_zfill(ptx::smem_addr(&s_raw[buf][oi][wi]), wp, oo < count);
        }
        if (t < BN) {
            const std::uint32_t oo = o0 + t;
            const auto* wp = reinterpret_cast<const std::uint32_t*>(
                weight + static_cast<std::size_t>(oo) * weight_row_bytes + g_off) + 16U;
            ptx::cp_async4_zfill(ptx::smem_addr(&s_raw[buf][t][16]), wp, oo < count);
        }
        ptx::cp_async_commit();
    };

    float acc[2][kNTiles][4];
#pragma unroll
    for (unsigned mt = 0U; mt < 2U; ++mt)
#pragma unroll
        for (unsigned nt = 0U; nt < kNTiles; ++nt)
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) acc[mt][nt][el] = 0.0F;

    issue_stage(0U, 0U);

    for (std::uint32_t step = 0U; step < num_steps; ++step) {
        const unsigned cur = step & 1U;
        if (step + 1U < num_steps) {
            issue_stage((step + 1U) * 2U, cur ^ 1U);
            ptx::cp_async_wait<1>();
        } else {
            ptx::cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (unsigned sub = 0U; sub < 2U; ++sub) {
            const unsigned xw = sub * 8U;
            uint4 a_frag[2];
            float d0[2], d1[2];
#pragma unroll
            for (unsigned mt = 0U; mt < 2U; ++mt) {
                const unsigned ra = wm * 32U + mt * 16U + gid;
                a_frag[mt] = make_uint4(
                    s_x[cur][ra][xw + tig], s_x[cur][ra + 8U][xw + tig],
                    s_x[cur][ra][xw + 4U + tig], s_x[cur][ra + 8U][xw + 4U + tig]);
                d0[mt] = s_xd[cur][ra][sub];
                d1[mt] = s_xd[cur][ra + 8U][sub];
            }
#pragma unroll
            for (unsigned nt = 0U; nt < kNTiles; ++nt) {
                const unsigned nb = wn * kWarpN + nt * 8U;
                const unsigned ob = nb + gid;
                std::uint32_t b0, b1;
                if (sub == 0U) {
                    b0 = __funnelshift_r(s_raw[cur][ob][tig], s_raw[cur][ob][tig + 1U], 16U);
                    b1 = __funnelshift_r(s_raw[cur][ob][4U + tig], s_raw[cur][ob][5U + tig], 16U);
                } else {
                    b0 = s_raw[cur][ob][9U + tig];
                    b1 = s_raw[cur][ob][13U + tig];
                }
                const unsigned sw_word = (sub == 0U) ? 0U : 8U;
                const std::uint32_t w_sc0 = s_raw[cur][nb + 2U * tig][sw_word];
                const std::uint32_t w_sc1 = s_raw[cur][nb + 2U * tig + 1U][sw_word];
                const float sc0 = __half2float(__ushort_as_half(
                    static_cast<std::uint16_t>((sub == 0U) ? (w_sc0 & 0xFFFFU) : (w_sc0 >> 16U))));
                const float sc1 = __half2float(__ushort_as_half(
                    static_cast<std::uint16_t>((sub == 0U) ? (w_sc1 & 0xFFFFU) : (w_sc1 >> 16U))));
#pragma unroll
                for (unsigned mt = 0U; mt < 2U; ++mt) {
                    int c[4];
                    ptx::mma_s8(a_frag[mt], static_cast<int>(b0), static_cast<int>(b1), c);
                    acc[mt][nt][0] = __fmaf_rn(static_cast<float>(c[0]), sc0 * d0[mt], acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn(static_cast<float>(c[1]), sc1 * d0[mt], acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn(static_cast<float>(c[2]), sc0 * d1[mt], acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn(static_cast<float>(c[3]), sc1 * d1[mt], acc[mt][nt][3]);
                }
            }
        }
        if (step + 1U < num_steps) __syncthreads();
    }

    // Coalesced epilogue with fused optional bias + BF16 rounding (or direct BF16 u16 strided-group store).
    const std::uint32_t g_out_base = xg * out_group_stride;
    const std::uint32_t g_in_base = xg * per_group;
#pragma unroll
    for (unsigned nt = 0U; nt < kNTiles; ++nt) {
        const std::uint32_t o_lo = o0 + wn * kWarpN + nt * 8U + 2U * tig;
        const std::uint32_t o_hi = o_lo + 1U;
        const bool v_lo = (o_lo < count);
        const bool v_hi = (o_hi < count);
        const std::uint32_t d_lo = g_out_base + (o_lo - g_in_base);
        const std::uint32_t d_hi = d_lo + 1U;
        float b_lo = 0.0F, b_hi = 0.0F;
        if constexpr (HasBias) {
            if (v_lo) b_lo = __ldg(bias + o_lo);
            if (v_hi) b_hi = __ldg(bias + o_hi);
        }
#pragma unroll
        for (unsigned mt = 0U; mt < 2U; ++mt) {
            const std::uint32_t r_lo = r0 + wm * 32U + mt * 16U + gid;
            const std::uint32_t r_hi = r_lo + 8U;
            auto finish = [](float v, float b) -> float {
                if constexpr (HasBias) v = v + b;
                if constexpr (RoundBf16) v = numeric::round_to_bf16(v);
                return v;
            };
            if (out_bf16 != nullptr) {
                auto to_bf16 = [](float v, float b) -> std::uint16_t {
                    if constexpr (HasBias) v = v + b;
                    return static_cast<std::uint16_t>(__float_as_uint(numeric::round_to_bf16(v)) >> 16U);
                };
                if (r_lo < rows) {
                    std::uint16_t* yr = out_bf16 + static_cast<std::size_t>(r_lo) * out_stride;
                    if (v_lo) yr[d_lo] = to_bf16(acc[mt][nt][0], b_lo);
                    if (v_hi) yr[d_hi] = to_bf16(acc[mt][nt][1], b_hi);
                }
                if (r_hi < rows) {
                    std::uint16_t* yr = out_bf16 + static_cast<std::size_t>(r_hi) * out_stride;
                    if (v_lo) yr[d_lo] = to_bf16(acc[mt][nt][2], b_lo);
                    if (v_hi) yr[d_hi] = to_bf16(acc[mt][nt][3], b_hi);
                }
            } else {
                if (r_lo < rows) {
                    float* yr = out + static_cast<std::size_t>(r_lo) * out_stride;
                    if (v_lo) yr[d_lo] = finish(acc[mt][nt][0], b_lo);
                    if (v_hi) yr[d_hi] = finish(acc[mt][nt][1], b_hi);
                }
                if (r_hi < rows) {
                    float* yr = out + static_cast<std::size_t>(r_hi) * out_stride;
                    if (v_lo) yr[d_lo] = finish(acc[mt][nt][2], b_lo);
                    if (v_hi) yr[d_hi] = finish(acc[mt][nt][3], b_hi);
                }
            }
        }
    }
}

template <unsigned BN>
cudaError_t launch_gemm_tiled_bn(const RawQ8A8GemmDesc& v, std::uint32_t per_group, std::uint32_t out_stride,
                                 std::uint32_t out_group_stride, cudaStream_t stream) {
    const std::uint32_t tiles_x = (v.count + BN - 1U) / BN;
    const std::uint32_t tiles_y = (v.rows + 63U) / 64U;
    const std::uint32_t group_sz = (tiles_x < 8U) ? tiles_x : 8U;
    const unsigned grid = tiles_x * tiles_y;
    const bool has_bias = (v.bias != nullptr);
    if (v.round_bf16 && has_bias) {
        q8_0_a8_gemm_tiled_kernel<BN, true, true><<<grid, 256U, 0, stream>>>(
            v.weight, v.bias, v.weight_row_bytes, v.count, per_group, v.width,
            v.codes, v.deltas, v.rows, v.x_stride, v.out, v.out_bf16, out_stride, out_group_stride,
            tiles_x, tiles_y, group_sz);
    } else if (v.round_bf16) {
        q8_0_a8_gemm_tiled_kernel<BN, true, false><<<grid, 256U, 0, stream>>>(
            v.weight, nullptr, v.weight_row_bytes, v.count, per_group, v.width,
            v.codes, v.deltas, v.rows, v.x_stride, v.out, v.out_bf16, out_stride, out_group_stride,
            tiles_x, tiles_y, group_sz);
    } else if (has_bias) {
        q8_0_a8_gemm_tiled_kernel<BN, false, true><<<grid, 256U, 0, stream>>>(
            v.weight, v.bias, v.weight_row_bytes, v.count, per_group, v.width,
            v.codes, v.deltas, v.rows, v.x_stride, v.out, v.out_bf16, out_stride, out_group_stride,
            tiles_x, tiles_y, group_sz);
    } else {
        q8_0_a8_gemm_tiled_kernel<BN, false, false><<<grid, 256U, 0, stream>>>(
            v.weight, nullptr, v.weight_row_bytes, v.count, per_group, v.width,
            v.codes, v.deltas, v.rows, v.x_stride, v.out, v.out_bf16, out_stride, out_group_stride,
            tiles_x, tiles_y, group_sz);
    }
    return cudaGetLastError();
}

// ---- Shared V2 Helpers: Dynamic SMEM Opt-In, Coalesced Epilogue, Env Rollback --------------------------------------

__device__ __forceinline__ void cp_async16_l2_128b_zfill(std::uint32_t dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
#else
    ptx::cp_async16_zfill(dst, src, valid);
#endif
}

__device__ __forceinline__ void st_global_cs_f2(float* p, float a, float b) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b));
}

__device__ __forceinline__ void st_global_cs_u32(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(v));
}

__device__ __forceinline__ std::uint32_t pack_f32x2_to_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    std::uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    const std::uint32_t lo = __float_as_uint(numeric::round_to_bf16(a)) >> 16U;
    const std::uint32_t hi = __float_as_uint(numeric::round_to_bf16(b)) >> 16U;
    return lo | (hi << 16U);
#endif
}

bool q8_a8_prefill_v2_enabled() {
    static const bool on = ::strix::envcfg::flag("STRIX_CUDA_Q8_A8_PREFILL_V2", true, ::strix::EnvFlagMatch::exact);
    return on;
}

template <auto Kernel, std::size_t SmemBytes>
cudaError_t ensure_dynamic_smem() {
    if constexpr (SmemBytes <= 48ULL * 1024ULL) {
        return cudaSuccess;
    } else {
        static std::atomic<std::uint64_t> configured_mask{0ULL};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            return cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(SmemBytes));
        }
        const std::uint64_t bit = 1ULL << static_cast<unsigned>(dev);
        if ((configured_mask.load(std::memory_order_acquire) & bit) != 0ULL) return cudaSuccess;
        const cudaError_t err = cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     static_cast<int>(SmemBytes));
        if (err == cudaSuccess) configured_mask.fetch_or(bit, std::memory_order_release);
        return err;
    }
}

template <unsigned kMTiles, unsigned kNTiles, unsigned kWarpM, unsigned kWarpN, bool RoundBf16, bool HasBias>
__device__ __forceinline__ void store_q8_epilogue(
    const float (&acc)[kMTiles][kNTiles][4],
    const float* __restrict__ bias,
    float* __restrict__ out,
    std::uint16_t* __restrict__ out_bf16,
    std::uint32_t rows, std::uint32_t count, std::uint32_t out_stride,
    std::uint32_t xg, std::uint32_t per_group, std::uint32_t out_group_stride,
    std::uint32_t r0, std::uint32_t o0,
    unsigned wm, unsigned wn, unsigned gid, unsigned tig) {
    const bool aligned8_bias =
        HasBias && ((reinterpret_cast<std::uintptr_t>(bias) & 7U) == 0U);
    const std::uint32_t g_out_base = xg * out_group_stride;
    const std::uint32_t g_in_base = xg * per_group;

    if (out_bf16 != nullptr) {
        const bool aligned4_bf16 =
            ((reinterpret_cast<std::uintptr_t>(out_bf16) & 3U) == 0U) &&
            ((out_stride & 1U) == 0U) && ((out_group_stride & 1U) == 0U);
        auto add_bias = [](float v, float b) -> float {
            if constexpr (HasBias) v = v + b;
            return v;
        };
#pragma unroll
        for (unsigned nt = 0U; nt < kNTiles; ++nt) {
            const std::uint32_t o_lo = o0 + wn * kWarpN + nt * 8U + 2U * tig;
            const std::uint32_t o_hi = o_lo + 1U;
            const bool v_lo = (o_lo < count);
            const bool v_hi = (o_hi < count);
            const std::uint32_t d_lo = g_out_base + (o_lo - g_in_base);
            float b_lo = 0.0F, b_hi = 0.0F;
            if constexpr (HasBias) {
                if (v_hi && aligned8_bias) {
                    const float2 b2 = __ldg(reinterpret_cast<const float2*>(bias + o_lo));
                    b_lo = b2.x;
                    b_hi = b2.y;
                } else {
                    if (v_lo) b_lo = __ldg(bias + o_lo);
                    if (v_hi) b_hi = __ldg(bias + o_hi);
                }
            }
#pragma unroll
            for (unsigned mt = 0U; mt < kMTiles; ++mt) {
                const std::uint32_t r_lo = r0 + wm * kWarpM + mt * 16U + gid;
                const std::uint32_t r_hi = r_lo + 8U;
                if (r_lo < rows) {
                    std::uint16_t* yr = out_bf16 + static_cast<std::size_t>(r_lo) * out_stride;
                    if (v_hi && aligned4_bf16) {
                        st_global_cs_u32(
                            reinterpret_cast<std::uint32_t*>(yr + d_lo),
                            pack_f32x2_to_bf16x2(add_bias(acc[mt][nt][0], b_lo), add_bias(acc[mt][nt][1], b_hi)));
                    } else {
                        if (v_lo) {
                            yr[d_lo] = static_cast<std::uint16_t>(
                                __float_as_uint(numeric::round_to_bf16(add_bias(acc[mt][nt][0], b_lo))) >> 16U);
                        }
                        if (v_hi) {
                            yr[d_lo + 1U] = static_cast<std::uint16_t>(
                                __float_as_uint(numeric::round_to_bf16(add_bias(acc[mt][nt][1], b_hi))) >> 16U);
                        }
                    }
                }
                if (r_hi < rows) {
                    std::uint16_t* yr = out_bf16 + static_cast<std::size_t>(r_hi) * out_stride;
                    if (v_hi && aligned4_bf16) {
                        st_global_cs_u32(
                            reinterpret_cast<std::uint32_t*>(yr + d_lo),
                            pack_f32x2_to_bf16x2(add_bias(acc[mt][nt][2], b_lo), add_bias(acc[mt][nt][3], b_hi)));
                    } else {
                        if (v_lo) {
                            yr[d_lo] = static_cast<std::uint16_t>(
                                __float_as_uint(numeric::round_to_bf16(add_bias(acc[mt][nt][2], b_lo))) >> 16U);
                        }
                        if (v_hi) {
                            yr[d_lo + 1U] = static_cast<std::uint16_t>(
                                __float_as_uint(numeric::round_to_bf16(add_bias(acc[mt][nt][3], b_hi))) >> 16U);
                        }
                    }
                }
            }
        }
        return;
    }

    const bool aligned8_out =
        ((reinterpret_cast<std::uintptr_t>(out) & 7U) == 0U) &&
        ((out_stride & 1U) == 0U) && ((out_group_stride & 1U) == 0U);
    auto finish = [](float v, float b) -> float {
        if constexpr (HasBias) v = v + b;
        if constexpr (RoundBf16) v = numeric::round_to_bf16(v);
        return v;
    };
#pragma unroll
    for (unsigned nt = 0U; nt < kNTiles; ++nt) {
        const std::uint32_t o_lo = o0 + wn * kWarpN + nt * 8U + 2U * tig;
        const std::uint32_t o_hi = o_lo + 1U;
        const bool v_lo = (o_lo < count);
        const bool v_hi = (o_hi < count);
        const std::uint32_t d_lo = g_out_base + (o_lo - g_in_base);
        float b_lo = 0.0F, b_hi = 0.0F;
        if constexpr (HasBias) {
            if (v_hi && aligned8_bias) {
                const float2 b2 = __ldg(reinterpret_cast<const float2*>(bias + o_lo));
                b_lo = b2.x;
                b_hi = b2.y;
            } else {
                if (v_lo) b_lo = __ldg(bias + o_lo);
                if (v_hi) b_hi = __ldg(bias + o_hi);
            }
        }
#pragma unroll
        for (unsigned mt = 0U; mt < kMTiles; ++mt) {
            const std::uint32_t r_lo = r0 + wm * kWarpM + mt * 16U + gid;
            const std::uint32_t r_hi = r_lo + 8U;
            if (r_lo < rows) {
                float* yr = out + static_cast<std::size_t>(r_lo) * out_stride;
                if (v_hi && aligned8_out) {
                    st_global_cs_f2(yr + d_lo, finish(acc[mt][nt][0], b_lo), finish(acc[mt][nt][1], b_hi));
                } else {
                    if (v_lo) yr[d_lo] = finish(acc[mt][nt][0], b_lo);
                    if (v_hi) yr[d_lo + 1U] = finish(acc[mt][nt][1], b_hi);
                }
            }
            if (r_hi < rows) {
                float* yr = out + static_cast<std::size_t>(r_hi) * out_stride;
                if (v_hi && aligned8_out) {
                    st_global_cs_f2(yr + d_lo, finish(acc[mt][nt][2], b_lo), finish(acc[mt][nt][3], b_hi));
                } else {
                    if (v_lo) yr[d_lo] = finish(acc[mt][nt][2], b_lo);
                    if (v_hi) yr[d_lo + 1U] = finish(acc[mt][nt][3], b_hi);
                }
            }
        }
    }
}

template <unsigned kMTiles, unsigned kNTiles, unsigned kWarpM, unsigned kWarpN, bool RoundBf16>
__device__ __forceinline__ void store_q8_epilogue_multi(
    const float (&acc)[kMTiles][kNTiles][4],
    const Q8A8MultiOut& mo,
    std::uint32_t rows, std::uint32_t count,
    std::uint32_t r0, std::uint32_t o0,
    unsigned wm, unsigned wn, unsigned gid, unsigned tig) {
    auto finish = [](float v) -> float {
        if constexpr (RoundBf16) v = numeric::round_to_bf16(v);
        return v;
    };
    auto select_seg = [&](std::uint32_t o, float*& dst, std::uint32_t& stride,
                          std::uint32_t& base, std::uint32_t& end) {
        if (o < mo.row_end[0]) {
            dst = mo.out[0]; stride = mo.out_stride[0]; base = 0U; end = mo.row_end[0];
        } else if (mo.n == 2U || o < mo.row_end[1]) {
            dst = mo.out[1]; stride = mo.out_stride[1]; base = mo.row_end[0]; end = mo.row_end[1];
        } else if (mo.n == 3U || o < mo.row_end[2]) {
            dst = mo.out[2]; stride = mo.out_stride[2]; base = mo.row_end[1]; end = mo.row_end[2];
        } else {
            dst = mo.out[3]; stride = mo.out_stride[3]; base = mo.row_end[2]; end = mo.row_end[3];
        }
    };
#pragma unroll
    for (unsigned nt = 0U; nt < kNTiles; ++nt) {
        const std::uint32_t o_lo = o0 + wn * kWarpN + nt * 8U + 2U * tig;
        const std::uint32_t o_hi = o_lo + 1U;
        if (o_lo >= count) continue;
        float* dst_lo = nullptr;
        std::uint32_t stride_lo = 0U, base_lo = 0U, end_lo = 0U;
        select_seg(o_lo, dst_lo, stride_lo, base_lo, end_lo);
        const std::uint32_t col_lo = o_lo - base_lo;
        const bool same_pair = (o_hi < end_lo);
        const bool aligned8_pair =
            same_pair && ((reinterpret_cast<std::uintptr_t>(dst_lo + col_lo) & 7U) == 0U) && ((stride_lo & 1U) == 0U);
        float* dst_hi = dst_lo;
        std::uint32_t stride_hi = stride_lo;
        std::uint32_t col_hi = col_lo + 1U;
        const bool v_hi = (o_hi < count);
        if (v_hi && !same_pair) {
            std::uint32_t base_hi = 0U, end_hi = 0U;
            select_seg(o_hi, dst_hi, stride_hi, base_hi, end_hi);
            col_hi = o_hi - base_hi;
        }
#pragma unroll
        for (unsigned mt = 0U; mt < kMTiles; ++mt) {
            const std::uint32_t r_lo = r0 + wm * kWarpM + mt * 16U + gid;
            const std::uint32_t r_hi = r_lo + 8U;
            if (r_lo < rows) {
                float* yr = dst_lo + static_cast<std::size_t>(r_lo) * stride_lo;
                if (aligned8_pair) {
                    st_global_cs_f2(yr + col_lo, finish(acc[mt][nt][0]), finish(acc[mt][nt][1]));
                } else {
                    yr[col_lo] = finish(acc[mt][nt][0]);
                    if (v_hi) dst_hi[static_cast<std::size_t>(r_lo) * stride_hi + col_hi] = finish(acc[mt][nt][1]);
                }
            }
            if (r_hi < rows) {
                float* yr = dst_lo + static_cast<std::size_t>(r_hi) * stride_lo;
                if (aligned8_pair) {
                    st_global_cs_f2(yr + col_lo, finish(acc[mt][nt][2]), finish(acc[mt][nt][3]));
                } else {
                    yr[col_lo] = finish(acc[mt][nt][2]);
                    if (v_hi) dst_hi[static_cast<std::size_t>(r_hi) * stride_hi + col_hi] = finish(acc[mt][nt][3]);
                }
            }
        }
    }
}

// ---- V2 3-stage cp.async.cg + ldmatrix.x4 Raw Q8_0 x A8 IMMA Prefill GEMM ------------------------------------------
// Computes BM in {64, 128} activation rows x BN in {64, 128} output rows across BK=64 (2 Q8_0 blocks) per stage.
// 8 warps = 2 warp-rows (BM/2 rows/warp = kMTiles of 16) x 4 warp-cols (BN/4 outputs/warp = kNTiles of 8):
//   - BM=128, BN=128: kMTiles=4, kNTiles=4 (64 acc regs, 57.0 KiB 3-stage SMEM -> 2 CTAs/SM on sm_120!).
//   - B-outer / A-inner compute schedule + compact index derivation keeps register count <= 128 with 0 spills!
//   - s_x uses XOR-swizzled 16B chunks ((r >> 1) & 3) for 0-bank-conflict ldmatrix.x4 and 0 padding bytes.
//   - s_raw uses 5 x 16B cp.async.cg loads/row (80 B/row, stride 20 u32 -> 0-bank-conflict) covering every 68B Q8_0 pair
//     with 0 OOB bytes whenever weight is 16B-aligned and (count * weight_row_bytes) % 16 == 0 (incl. k_b 204 B/row!).
//   - 3-stage pipeline with ONLY 1 __syncthreads() per K-step and 2 stages continuously in flight during compute.
template <unsigned BM, unsigned BN, unsigned Stages>
constexpr std::size_t raw_v2_smem_bytes() noexcept {
    // s_x: Stages * BM * 4 * 16B + s_raw: Stages * BN * 20 * 4B + s_xd: Stages * BM * 2 * 4B
    return static_cast<std::size_t>(Stages) *
           (static_cast<std::size_t>(BM) * 64ULL + static_cast<std::size_t>(BN) * 80ULL +
            static_cast<std::size_t>(BM) * 8ULL);
}

template <unsigned BM, unsigned BN, unsigned Stages, bool RowAligned16, bool RoundBf16, bool HasBias>
__global__ __launch_bounds__((BM == 128U && BN == 128U) ? 512 : 256, (BM == 128U && BN == 128U) ? 1 : 2)
void q8_0_a8_gemm_v2_kernel(
    const std::uint8_t* __restrict__ weight, const float* __restrict__ bias,
    std::size_t weight_row_bytes, std::uint32_t count, std::uint32_t per_group, std::uint32_t width,
    const std::int8_t* __restrict__ codes, const float* __restrict__ deltas,
    std::uint32_t rows, std::uint32_t x_stride, float* __restrict__ out, std::uint16_t* __restrict__ out_bf16,
    std::uint32_t out_stride, std::uint32_t out_group_stride,
    std::uint32_t tiles_x, std::uint32_t tiles_y, std::uint32_t group_sz) {
    static_assert(BM == 64U || BM == 128U);
    static_assert(BN == 64U || BN == 128U);
    static_assert(Stages == 3U);

    // For BM=128xBN=128 (512 threads = 16 warps): use 2 warp-rows x 8 warp-cols (MT=4, NT=2, 32 acc regs, 0 spills!)
    // so every raw Q8_0 B-tile (scalar LDS + __funnelshift_r + FP16 scale decode) is reused across 4 M-tiles (2x less B work!).
    constexpr unsigned kThreads = (BM == 128U && BN == 128U) ? 512U : 256U;
    constexpr unsigned kWarpRows = 2U;
    constexpr unsigned kWarpCols = (kThreads == 512U) ? 8U : 4U;
    constexpr unsigned kWarpM = BM / kWarpRows;
    constexpr unsigned kMTiles = kWarpM / 16U;
    constexpr unsigned kWarpN = BN / kWarpCols;
    constexpr unsigned kNTiles = kWarpN / 8U;
    constexpr unsigned kPassRows = kThreads / 4U;
    constexpr unsigned kXPasses = (BM * 4U) / kThreads;
    constexpr unsigned kRawTotal16 = BN * 5U;
    constexpr unsigned kRawPasses = (kRawTotal16 + kThreads - 1U) / kThreads;
    constexpr unsigned kXStageElems = BM * 4U;
    constexpr unsigned kRawStageWords = BN * 20U;
    constexpr unsigned kXdStageFloats = BM * 2U;
    constexpr unsigned kXStageBytes = kXStageElems * 16U;
    constexpr unsigned kRawStageBytes = kRawStageWords * 4U;
    constexpr unsigned kXdStageBytes = kXdStageFloats * 4U;

    extern __shared__ __align__(16) std::uint8_t smem_buf[];
    auto* s_x = reinterpret_cast<uint4*>(smem_buf);
    auto* s_raw = reinterpret_cast<std::uint32_t*>(smem_buf + static_cast<std::size_t>(Stages) * kXStageBytes);
    auto* s_xd = reinterpret_cast<float*>(smem_buf + static_cast<std::size_t>(Stages) * (kXStageBytes + kRawStageBytes));

    const std::uint32_t per = group_sz * tiles_y;
    const std::uint32_t grp = blockIdx.x / per;
    const std::uint32_t rem = blockIdx.x - grp * per;
    const std::uint32_t gsz = min(group_sz, tiles_x - grp * group_sz);
    const std::uint32_t ty = rem / gsz;
    const std::uint32_t tx = grp * group_sz + (rem - ty * gsz);

    const std::uint32_t o0 = tx * BN;
    const std::uint32_t r0 = ty * BM;
    const std::uint32_t xg = o0 / per_group;
    const std::size_t xoff = static_cast<std::size_t>(xg) * width;
    const std::uint32_t num_steps = width >> 6U;  // width / 64

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = (kWarpCols == 8U) ? (warp >> 3U) : (warp >> 2U);
    const unsigned wn = warp & (kWarpCols - 1U);
    const unsigned gid = lane >> 2U;
    const unsigned tig = lane & 3U;

    const unsigned x_ri0 = t >> 2U;
    const unsigned x_c4 = t & 3U;
    const std::uint32_t s_x_off0 = (x_ri0 * 4U + (x_c4 ^ ((x_ri0 >> 1U) & 3U))) * 16U;
    const std::int8_t* x_base0 = codes + static_cast<std::size_t>(r0 + x_ri0) * x_stride + xoff + x_c4 * 16U;
    const float* d_base = deltas + (static_cast<std::size_t>(r0 + (t >> 1U)) * x_stride + xoff) / 32U + (t & 1U);

    auto issue_stage = [&](std::uint32_t step, unsigned buf) {
        const std::uint32_t smem_base = ptx::smem_addr(smem_buf);
        const std::size_t x_off = static_cast<std::size_t>(step) * 64ULL;
        const std::uint32_t sx_off = smem_base + s_x_off0 + buf * kXStageBytes;
#pragma unroll
        for (unsigned p = 0U; p < kXPasses; ++p) {
            const bool valid = (r0 + x_ri0 + p * kPassRows < rows);
            cp_async16_l2_128b_zfill(sx_off + p * (kPassRows * 64U),
                                     x_base0 + static_cast<std::size_t>(p * kPassRows) * x_stride + x_off, valid);
        }
        if (t < BM * 2U) {
            const bool valid = (r0 + (t >> 1U) < rows);
            const std::uint32_t xd_off = smem_base + Stages * (kXStageBytes + kRawStageBytes) + buf * kXdStageBytes;
            ptx::cp_async4_zfill(xd_off + t * 4U, d_base + static_cast<std::size_t>(step) * 2ULL, valid);
        }
        const std::size_t g_off = static_cast<std::size_t>(step) * 68ULL;
        const std::size_t g_off_a16 = g_off & ~std::size_t{15U};
        const std::uint32_t sr_off = smem_base + Stages * kXStageBytes + buf * kRawStageBytes;
#pragma unroll
        for (unsigned p = 0U; p < kRawPasses; ++p) {
            const unsigned idx = t + p * kThreads;
            if (idx < kRawTotal16) {
                const unsigned oi = (idx * 52429U) >> 18U;  // exact idx / 5 for idx < 65536
                const unsigned ci = idx - oi * 5U;
                const std::uint32_t oo = o0 + oi;
                const bool valid = (oo < count);
                std::size_t aligned_pos;
                if constexpr (RowAligned16) {
                    aligned_pos = (valid ? static_cast<std::size_t>(oo) * weight_row_bytes : 0ULL) + g_off_a16;
                } else {
                    const std::size_t byte_pos = (valid ? static_cast<std::size_t>(oo) * weight_row_bytes : 0ULL) + g_off;
                    aligned_pos = byte_pos & ~std::size_t{15U};
                }
                cp_async16_l2_128b_zfill(sr_off + (oi * 20U + ci * 4U) * 4U,
                                         weight + aligned_pos + static_cast<std::size_t>(ci) * 16ULL, valid);
            }
        }
        ptx::cp_async_commit();
    };

    float acc[kMTiles][kNTiles][4];
#pragma unroll
    for (unsigned mt = 0U; mt < kMTiles; ++mt)
#pragma unroll
        for (unsigned nt = 0U; nt < kNTiles; ++nt)
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) acc[mt][nt][el] = 0.0F;

    issue_stage(0U, 0U);
    if (1U < num_steps) issue_stage(1U, 1U);
    if (2U < num_steps) issue_stage(2U, 2U);
    if (num_steps >= 3U) {
        ptx::cp_async_wait<2>();
    } else if (num_steps == 2U) {
        ptx::cp_async_wait<1>();
    } else {
        ptx::cp_async_wait<0>();
    }
    __syncthreads();

    const unsigned row_bytes_w4 = RowAligned16 ? 0U : ((static_cast<unsigned>(weight_row_bytes) & 15U) >> 2U);
    const unsigned a_lane_row = lane & 15U;
    const unsigned a_lane_c16 = lane >> 4U;

    unsigned cur = 0U;
    for (std::uint32_t step = 0U; step < num_steps; ++step) {
        const uint4* s_x_cur = s_x + cur * kXStageElems;
        const std::uint32_t* s_raw_cur = s_raw + cur * kRawStageWords;
        const float* s_xd_cur = s_xd + cur * kXdStageFloats;

        const unsigned w0_b = RowAligned16 ? (step & 3U) : ((((gid & 3U) * row_bytes_w4) + step) & 3U);
        const unsigned w0_sc0 = RowAligned16 ? (step & 3U) : (((((2U * tig) & 3U) * row_bytes_w4) + step) & 3U);
        const unsigned w0_sc1 = RowAligned16 ? (step & 3U) : (((((2U * tig + 1U) & 3U) * row_bytes_w4) + step) & 3U);

#pragma unroll
        for (unsigned sub = 0U; sub < 2U; ++sub) {
            int b0_arr[kNTiles], b1_arr[kNTiles];
            float sc0_arr[kNTiles], sc1_arr[kNTiles];
            const unsigned sw_word = (sub == 0U) ? 0U : 8U;
#pragma unroll
            for (unsigned nt = 0U; nt < kNTiles; ++nt) {
                const unsigned nb = wn * kWarpN + nt * 8U;
                const std::uint32_t* row_p = &s_raw_cur[(nb + gid) * 20U + w0_b];
                if (sub == 0U) {
                    b0_arr[nt] = static_cast<int>(__funnelshift_r(row_p[tig], row_p[tig + 1U], 16U));
                    b1_arr[nt] = static_cast<int>(__funnelshift_r(row_p[4U + tig], row_p[5U + tig], 16U));
                } else {
                    b0_arr[nt] = static_cast<int>(row_p[9U + tig]);
                    b1_arr[nt] = static_cast<int>(row_p[13U + tig]);
                }
                const std::uint32_t w_sc0 = s_raw_cur[(nb + 2U * tig) * 20U + w0_sc0 + sw_word];
                const std::uint32_t w_sc1 = s_raw_cur[(nb + 2U * tig + 1U) * 20U + w0_sc1 + sw_word];
                sc0_arr[nt] = __half2float(__ushort_as_half(
                    static_cast<std::uint16_t>((sub == 0U) ? (w_sc0 & 0xFFFFU) : (w_sc0 >> 16U))));
                sc1_arr[nt] = __half2float(__ushort_as_half(
                    static_cast<std::uint16_t>((sub == 0U) ? (w_sc1 & 0xFFFFU) : (w_sc1 >> 16U))));
            }
            // Preload all kMTiles A-fragments via ldmatrix.x4 (hiding SMEM latency across MMAs).
            uint4 a_frag[kMTiles];
            float d0_arr[kMTiles], d1_arr[kMTiles];
#pragma unroll
            for (unsigned mt = 0U; mt < kMTiles; ++mt) {
                const unsigned row_tile = wm * kWarpM + mt * 16U;
                const unsigned r_ld = row_tile + a_lane_row;
                const unsigned c_swz = (sub * 2U + a_lane_c16) ^ ((r_ld >> 1U) & 3U);
                unsigned af[4];
                ptx::ldsm_x4(af, &s_x_cur[r_ld * 4U + c_swz]);
                a_frag[mt] = make_uint4(af[0], af[1], af[2], af[3]);
                const unsigned ra = row_tile + gid;
                d0_arr[mt] = s_xd_cur[ra * 2U + sub];
                d1_arr[mt] = s_xd_cur[(ra + 8U) * 2U + sub];
            }
#pragma unroll
            for (unsigned mt = 0U; mt < kMTiles; ++mt) {
                int c0[4], c1[4];
                ptx::mma_s8(a_frag[mt], b0_arr[0], b1_arr[0], c0);
#pragma unroll
                for (unsigned nt = 0U; nt < kNTiles; ++nt) {
                    if (nt + 1U < kNTiles) {
                        ptx::mma_s8(a_frag[mt], b0_arr[nt + 1U], b1_arr[nt + 1U], ((nt & 1U) == 0U) ? c1 : c0);
                    }
                    const int* c_cur = ((nt & 1U) == 0U) ? c0 : c1;
                    const float s00 = sc0_arr[nt] * d0_arr[mt];
                    const float s10 = sc1_arr[nt] * d0_arr[mt];
                    const float s01 = sc0_arr[nt] * d1_arr[mt];
                    const float s11 = sc1_arr[nt] * d1_arr[mt];
                    acc[mt][nt][0] = __fmaf_rn(static_cast<float>(c_cur[0]), s00, acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn(static_cast<float>(c_cur[1]), s10, acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn(static_cast<float>(c_cur[2]), s01, acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn(static_cast<float>(c_cur[3]), s11, acc[mt][nt][3]);
                }
            }
        }

        if (step + 1U < num_steps) {
            if (step + 2U < num_steps) {
                ptx::cp_async_wait<1>();
            } else {
                ptx::cp_async_wait<0>();
            }
            __syncthreads();
            if (step + 3U < num_steps) {
                issue_stage(step + 3U, cur);
            }
            cur = (cur + 1U == Stages) ? 0U : (cur + 1U);
        }
    }

    store_q8_epilogue<kMTiles, kNTiles, kWarpM, kWarpN, RoundBf16, HasBias>(
        acc, bias, out, out_bf16, rows, count, out_stride, xg, per_group, out_group_stride, r0, o0, wm, wn, gid, tig);
}

template <unsigned BM, unsigned BN, bool RowAligned16>
cudaError_t launch_gemm_raw_v2_aligned(const RawQ8A8GemmDesc& v, std::uint32_t per_group, std::uint32_t out_stride,
                                       std::uint32_t out_group_stride, cudaStream_t stream) {
    constexpr unsigned kStages = 3U;
    constexpr unsigned kThreads = (BM == 128U && BN == 128U) ? 512U : 256U;
    constexpr std::size_t kSmemBytes = raw_v2_smem_bytes<BM, BN, kStages>();
    const std::uint32_t tiles_x = (v.count + BN - 1U) / BN;
    const std::uint32_t tiles_y = (v.rows + BM - 1U) / BM;
    const std::uint32_t group_sz = (tiles_x < 8U) ? tiles_x : 8U;
    const unsigned grid = tiles_x * tiles_y;
    const bool has_bias = (v.bias != nullptr);

    auto dispatch = [&]<auto Kernel>() -> cudaError_t {
        if (const cudaError_t err = ensure_dynamic_smem<Kernel, kSmemBytes>(); err != cudaSuccess) return err;
        Kernel<<<grid, kThreads, kSmemBytes, stream>>>(
            v.weight, has_bias ? v.bias : nullptr, v.weight_row_bytes, v.count, per_group, v.width,
            v.codes, v.deltas, v.rows, v.x_stride, v.out, v.out_bf16, out_stride, out_group_stride,
            tiles_x, tiles_y, group_sz);
        return cudaGetLastError();
    };
    if (v.round_bf16 && has_bias)
        return dispatch.template operator()<q8_0_a8_gemm_v2_kernel<BM, BN, kStages, RowAligned16, true, true>>();
    if (v.round_bf16)
        return dispatch.template operator()<q8_0_a8_gemm_v2_kernel<BM, BN, kStages, RowAligned16, true, false>>();
    if (has_bias)
        return dispatch.template operator()<q8_0_a8_gemm_v2_kernel<BM, BN, kStages, RowAligned16, false, true>>();
    return dispatch.template operator()<q8_0_a8_gemm_v2_kernel<BM, BN, kStages, RowAligned16, false, false>>();
}

template <unsigned BM, unsigned BN>
cudaError_t launch_gemm_raw_v2(const RawQ8A8GemmDesc& v, std::uint32_t per_group, std::uint32_t out_stride,
                               std::uint32_t out_group_stride, cudaStream_t stream) {
    if ((v.weight_row_bytes & 15U) == 0U) {
        return launch_gemm_raw_v2_aligned<BM, BN, true>(v, per_group, out_stride, out_group_stride, stream);
    }
    return launch_gemm_raw_v2_aligned<BM, BN, false>(v, per_group, out_stride, out_group_stride, stream);
}

// ---- Q8SplitPack: Repack Kernel + 3-Stage cp.async.cg + Dual-ldmatrix.x4 IMMA Prefill GEMM -------------------------

__global__ void q8_0_split_pack_kernel(const std::uint8_t* __restrict__ raw_weight, std::size_t raw_row_bytes,
                                       std::uint32_t rows, std::uint32_t groups,
                                       std::int8_t* __restrict__ out_codes, std::uint16_t* __restrict__ out_scales) {
    const std::size_t warp = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::size_t total_blocks = static_cast<std::size_t>(rows) * groups;
    if (warp >= total_blocks) return;
    const std::size_t r = warp / groups;
    const std::size_t g = warp - r * groups;
    const std::uint8_t* blk = raw_weight + r * raw_row_bytes + g * 34ULL;
    out_codes[(r * groups + g) * 32ULL + lane] = static_cast<std::int8_t>(blk[2U + lane]);
    if (lane == 0U) {
        out_scales[r * groups + g] =
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8U));
    }
}

template <unsigned BM, unsigned BN, unsigned Stages>
__host__ __device__ constexpr std::size_t split_smem_bytes() noexcept {
    // s_x: Stages * BM * 64B + s_w: Stages * BN * 64B + s_xd: Stages * BM * 8B + s_ws: Stages * BN * 4B
    return static_cast<std::size_t>(Stages) *
           (static_cast<std::size_t>(BM) * 64ULL + static_cast<std::size_t>(BN) * 64ULL +
            static_cast<std::size_t>(BM) * 8ULL + static_cast<std::size_t>(BN) * 4ULL);
}

template <unsigned BM, unsigned BN, unsigned Stages, bool RoundBf16, bool HasBias, bool MultiOut = false, bool GateA8 = false>
__global__ __launch_bounds__((BM == 128U && BN == 128U) ? 512 : 256, (BM == 128U && BN == 128U) ? 1 : 2)
void q8_0_split_a8_gemm_kernel(
    const std::int8_t* __restrict__ w_codes, const std::uint16_t* __restrict__ w_scales,
    const float* __restrict__ bias, std::uint32_t count, std::uint32_t per_group, std::uint32_t width,
    const std::int8_t* __restrict__ codes, const float* __restrict__ deltas,
    std::uint32_t rows, std::uint32_t x_stride, float* __restrict__ out, std::uint16_t* __restrict__ out_bf16,
    std::uint32_t out_stride, std::uint32_t out_group_stride, Q8A8MultiOut multi_out, SigmoidGateA8 gated,
    std::uint32_t tiles_x, std::uint32_t tiles_y, std::uint32_t group_sz) {
    static_assert(BM == 64U || BM == 128U);
    static_assert(BN == 64U || BN == 128U);
    static_assert(Stages == 3U);

    constexpr unsigned kThreads = (BM == 128U && BN == 128U) ? 512U : 256U;
    constexpr unsigned kWarpRows = kThreads / 128U;  // 4 (512t) or 2 (256t)
    constexpr unsigned kWarpM = BM / kWarpRows;
    constexpr unsigned kMTiles = kWarpM / 16U;
    constexpr unsigned kWarpN = BN / 4U;
    constexpr unsigned kNTiles = kWarpN / 8U;
    constexpr unsigned kPassRows = kThreads / 4U;
    constexpr unsigned kXPasses = (BM * 4U) / kThreads;
    constexpr unsigned kWPasses = (BN * 4U) / kThreads;
    constexpr unsigned kXStageElems = BM * 4U;
    constexpr unsigned kWStageElems = BN * 4U;
    constexpr unsigned kXdStageFloats = BM * 2U;
    constexpr unsigned kWsStageWords = BN;
    constexpr unsigned kXStageBytes = kXStageElems * 16U;
    constexpr unsigned kWStageBytes = kWStageElems * 16U;
    constexpr unsigned kXdStageBytes = kXdStageFloats * 4U;
    constexpr unsigned kWsStageBytes = kWsStageWords * 4U;

    extern __shared__ __align__(16) std::uint8_t smem_buf[];
    auto* s_x = reinterpret_cast<uint4*>(smem_buf);
    auto* s_w = reinterpret_cast<uint4*>(smem_buf + static_cast<std::size_t>(Stages) * kXStageBytes);
    auto* s_xd = reinterpret_cast<float*>(smem_buf + static_cast<std::size_t>(Stages) * (kXStageBytes + kWStageBytes));
    auto* s_ws = reinterpret_cast<std::uint32_t*>(
        smem_buf + static_cast<std::size_t>(Stages) * (kXStageBytes + kWStageBytes + kXdStageBytes));

    const std::uint32_t per = group_sz * tiles_y;
    const std::uint32_t grp = blockIdx.x / per;
    const std::uint32_t rem = blockIdx.x - grp * per;
    const std::uint32_t gsz = min(group_sz, tiles_x - grp * group_sz);
    const std::uint32_t ty = rem / gsz;
    const std::uint32_t tx = grp * group_sz + (rem - ty * gsz);

    const std::uint32_t o0 = tx * BN;
    const std::uint32_t r0 = ty * BM;
    const std::uint32_t xg = o0 / per_group;
    const std::size_t xoff = static_cast<std::size_t>(xg) * width;
    const std::uint32_t num_steps = width >> 6U;  // width / 64
    const std::uint32_t groups_per_row = width >> 5U;

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2U;
    const unsigned wn = warp & 3U;
    const unsigned gid = lane >> 2U;
    const unsigned tig = lane & 3U;

    const unsigned a_lane_row = lane & 15U;
    const unsigned a_lane_c16 = lane >> 4U;
    const unsigned b_lane_row = ((lane >> 4U) << 3U) + (lane & 7U);
    const unsigned b_lane_c16 = (lane >> 3U) & 1U;

    const unsigned ri0 = t >> 2U;
    const unsigned c4 = t & 3U;
    const std::uint32_t s_xw_off0 = (ri0 * 4U + (c4 ^ ((ri0 >> 1U) & 3U))) * 16U;
    const std::int8_t* x_base0 = codes + static_cast<std::size_t>(r0 + ri0) * x_stride + xoff + c4 * 16U;
    const std::int8_t* w_base0 = w_codes + static_cast<std::size_t>(o0 + ri0) * width + c4 * 16U;
    const float* d_base = deltas + (static_cast<std::size_t>(r0 + (t >> 1U)) * x_stride + xoff) / 32U + (t & 1U);
    constexpr unsigned kWsBaseT = (kThreads == 512U) ? 256U : 0U;
    const bool ws_slot_ok = (kWsBaseT == 0U) ? (t < BN) : (t >= kWsBaseT && (t - kWsBaseT) < BN);
    const unsigned ws_ti = ws_slot_ok ? (t - kWsBaseT) : 0U;
    const std::uint16_t* ws_base = w_scales + static_cast<std::size_t>(o0 + ws_ti) * groups_per_row;

    auto issue_stage = [&](std::uint32_t step, unsigned buf) {
        const std::uint32_t smem_base = ptx::smem_addr(smem_buf);
        const std::size_t k_off = static_cast<std::size_t>(step) * 64ULL;
        const std::uint32_t sx_off = smem_base + s_xw_off0 + buf * kXStageBytes;
        const std::uint32_t sw_off = smem_base + Stages * kXStageBytes + s_xw_off0 + buf * kWStageBytes;
#pragma unroll
        for (unsigned p = 0U; p < kXPasses; ++p) {
            cp_async16_l2_128b_zfill(sx_off + p * (kPassRows * 64U),
                                     x_base0 + static_cast<std::size_t>(p * kPassRows) * x_stride + k_off,
                                     (r0 + ri0 + p * kPassRows) < rows);
        }
#pragma unroll
        for (unsigned p = 0U; p < kWPasses; ++p) {
            cp_async16_l2_128b_zfill(sw_off + p * (kPassRows * 64U),
                                     w_base0 + static_cast<std::size_t>(p * kPassRows) * width + k_off,
                                     (o0 + ri0 + p * kPassRows) < count);
        }
        if (t < BM * 2U) {
            const std::uint32_t xd_off = smem_base + Stages * (kXStageBytes + kWStageBytes) + buf * kXdStageBytes;
            ptx::cp_async4_zfill(xd_off + t * 4U,
                                 d_base + static_cast<std::size_t>(step) * 2ULL,
                                 (r0 + (t >> 1U)) < rows);
        }
        if (ws_slot_ok) {
            const std::uint32_t ws_off =
                smem_base + Stages * (kXStageBytes + kWStageBytes + kXdStageBytes) + buf * kWsStageBytes;
            ptx::cp_async4_zfill(ws_off + ws_ti * 4U,
                                 ws_base + static_cast<std::size_t>(step) * 2ULL,
                                 (o0 + ws_ti) < count);
        }
        ptx::cp_async_commit();
    };

    float acc[kMTiles][kNTiles][4];
#pragma unroll
    for (unsigned mt = 0U; mt < kMTiles; ++mt)
#pragma unroll
        for (unsigned nt = 0U; nt < kNTiles; ++nt)
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) acc[mt][nt][el] = 0.0F;

    issue_stage(0U, 0U);
    if (1U < num_steps) issue_stage(1U, 1U);
    if (2U < num_steps) issue_stage(2U, 2U);
    if (num_steps >= 3U) {
        ptx::cp_async_wait<2>();
    } else if (num_steps == 2U) {
        ptx::cp_async_wait<1>();
    } else {
        ptx::cp_async_wait<0>();
    }
    __syncthreads();

    unsigned cur = 0U;
    for (std::uint32_t step = 0U; step < num_steps; ++step) {
        const uint4* s_x_cur = s_x + cur * kXStageElems;
        const uint4* s_w_cur = s_w + cur * kWStageElems;
        const float* s_xd_cur = s_xd + cur * kXdStageFloats;
        const std::uint32_t* s_ws_cur = s_ws + cur * kWsStageWords;

#pragma unroll
        for (unsigned sub = 0U; sub < 2U; ++sub) {
            int b0_arr[kNTiles], b1_arr[kNTiles];
            float sc0_arr[kNTiles], sc1_arr[kNTiles];
#pragma unroll
            for (unsigned nt2 = 0U; nt2 < kNTiles; nt2 += 2U) {
                const unsigned nb0 = wn * kWarpN + nt2 * 8U;
                const unsigned r_ld = nb0 + b_lane_row;
                const unsigned c_swz = (sub * 2U + b_lane_c16) ^ ((r_ld >> 1U) & 3U);
                unsigned bf[4];
                ptx::ldsm_x4(bf, &s_w_cur[r_ld * 4U + c_swz]);
#pragma unroll
                for (unsigned pair = 0U; pair < 2U; ++pair) {
                    const unsigned nt = nt2 + pair;
                    const unsigned nb = nb0 + pair * 8U;
                    b0_arr[nt] = static_cast<int>(bf[pair * 2U]);
                    b1_arr[nt] = static_cast<int>(bf[pair * 2U + 1U]);
                    const uint2 sc_pair = *reinterpret_cast<const uint2*>(&s_ws_cur[nb + 2U * tig]);
                    sc0_arr[nt] = __half2float(__ushort_as_half(
                        static_cast<std::uint16_t>((sub == 0U) ? (sc_pair.x & 0xFFFFU) : (sc_pair.x >> 16U))));
                    sc1_arr[nt] = __half2float(__ushort_as_half(
                        static_cast<std::uint16_t>((sub == 0U) ? (sc_pair.y & 0xFFFFU) : (sc_pair.y >> 16U))));
                }
            }
            uint4 a_frag[kMTiles];
            float d0_arr[kMTiles], d1_arr[kMTiles];
#pragma unroll
            for (unsigned mt = 0U; mt < kMTiles; ++mt) {
                const unsigned row_tile = wm * kWarpM + mt * 16U;
                const unsigned r_ld = row_tile + a_lane_row;
                const unsigned c_swz = (sub * 2U + a_lane_c16) ^ ((r_ld >> 1U) & 3U);
                unsigned af[4];
                ptx::ldsm_x4(af, &s_x_cur[r_ld * 4U + c_swz]);
                a_frag[mt] = make_uint4(af[0], af[1], af[2], af[3]);
                const unsigned ra = row_tile + gid;
                d0_arr[mt] = s_xd_cur[ra * 2U + sub];
                d1_arr[mt] = s_xd_cur[(ra + 8U) * 2U + sub];
            }
#pragma unroll
            for (unsigned mt = 0U; mt < kMTiles; ++mt) {
                int c0[4], c1[4];
                ptx::mma_s8(a_frag[mt], b0_arr[0], b1_arr[0], c0);
#pragma unroll
                for (unsigned nt = 0U; nt < kNTiles; ++nt) {
                    if (nt + 1U < kNTiles) {
                        ptx::mma_s8(a_frag[mt], b0_arr[nt + 1U], b1_arr[nt + 1U], ((nt & 1U) == 0U) ? c1 : c0);
                    }
                    const int* c_cur = ((nt & 1U) == 0U) ? c0 : c1;
                    const float s00 = sc0_arr[nt] * d0_arr[mt];
                    const float s10 = sc1_arr[nt] * d0_arr[mt];
                    const float s01 = sc0_arr[nt] * d1_arr[mt];
                    const float s11 = sc1_arr[nt] * d1_arr[mt];
                    acc[mt][nt][0] = __fmaf_rn(static_cast<float>(c_cur[0]), s00, acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn(static_cast<float>(c_cur[1]), s10, acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn(static_cast<float>(c_cur[2]), s01, acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn(static_cast<float>(c_cur[3]), s11, acc[mt][nt][3]);
                }
            }
        }

        if (step + 1U < num_steps) {
            if (step + 2U < num_steps) {
                ptx::cp_async_wait<1>();
            } else {
                ptx::cp_async_wait<0>();
            }
            __syncthreads();
            if (step + 3U < num_steps) {
                issue_stage(step + 3U, cur);
            }
            cur = (cur + 1U == Stages) ? 0U : (cur + 1U);
        }
    }

    if constexpr (GateA8) {
        // Reuse the drained pipeline to transpose MMA fragments into contiguous A8 warps.
        static_assert(BM * BN * sizeof(std::uint16_t) <= split_smem_bytes<BM, BN, Stages>());
        __syncthreads();
        auto* tile = reinterpret_cast<std::uint16_t*>(smem_buf);
        // Spread eight MMA rows across disjoint four-bank groups, keeping BF16 halves paired.
        const auto tile_index = [](unsigned row, unsigned col) {
            const unsigned pair = (col >> 1U) ^ ((row & 7U) << 2U);
            return row * BN + pair * 2U + (col & 1U);
        };
#pragma unroll
        for (unsigned mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
            for (unsigned nt = 0; nt < kNTiles; ++nt) {
                const unsigned row = wm * kWarpM + mt * 16U + gid;
                const unsigned col = wn * kWarpN + nt * 8U + tig * 2U;
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float v = numeric::round_to_bf16(acc[mt][nt][j]);
                    tile[tile_index(row + (j >> 1U) * 8U, col + (j & 1U))] =
                        static_cast<std::uint16_t>(__float_as_uint(v) >> 16U);
                }
            }
        }
        __syncthreads();
        // Stage four independent groups before the first sigmoid and warp reduction.
        constexpr unsigned kGroups = 4U;
        for (unsigned base = t; base < BM * BN; base += kGroups * kThreads) {
            bool valid[kGroups];
            std::size_t idx[kGroups];
            float gate[kGroups];
            std::uint16_t bits[kGroups];
#pragma unroll
            for (unsigned j = 0; j < kGroups; ++j) {
                const unsigned i = base + j * kThreads;
                const unsigned row = r0 + i / BN;
                const unsigned col = o0 + i % BN;
                valid[j] = i < BM * BN && row < rows && col < count;
                if (!valid[j]) continue;
                idx[j] = static_cast<std::size_t>(row) * count + col;
                gate[j] = gated.gate[idx[j]];
                bits[j] = tile[tile_index(i / BN, i % BN)];
            }
#pragma unroll
            for (unsigned j = 0; j < kGroups; ++j) {
                if (!valid[j]) continue;
                const float v = __uint_as_float(static_cast<unsigned>(bits[j]) << 16U);
                const float val = ::strix::ops::glu::sigmoid_gate<::strix::ops::glu::DeclaredExp,
                    ::strix::ops::glu::Round::bf16>(v, gate[j]);
                detail::store_a8_group(val, gated.codes, gated.deltas, nullptr, idx[j] / 32U, lane);
            }
        }
    } else if constexpr (MultiOut) {
        store_q8_epilogue_multi<kMTiles, kNTiles, kWarpM, kWarpN, RoundBf16>(
            acc, multi_out, rows, count, r0, o0, wm, wn, gid, tig);
    } else {
        store_q8_epilogue<kMTiles, kNTiles, kWarpM, kWarpN, RoundBf16, HasBias>(
            acc, bias, out, out_bf16, rows, count, out_stride, xg, per_group, out_group_stride,
            r0, o0, wm, wn, gid, tig);
    }
}

template <unsigned BM, unsigned BN>
cudaError_t launch_gemm_split_bm_bn(const SplitQ8A8GemmDesc& v, std::uint32_t per_group, std::uint32_t out_stride,
                                    std::uint32_t out_group_stride, const Q8A8MultiOut& mo, cudaStream_t stream) {
    constexpr unsigned kStages = 3U;
    constexpr unsigned kThreads = (BM == 128U && BN == 128U) ? 512U : 256U;
    constexpr std::size_t kSmemBytes = split_smem_bytes<BM, BN, kStages>();
    const std::uint32_t tiles_x = (v.count + BN - 1U) / BN;
    const std::uint32_t tiles_y = (v.rows + BM - 1U) / BM;
    const std::uint32_t group_sz = (tiles_x < 8U) ? tiles_x : 8U;
    const unsigned grid = tiles_x * tiles_y;
    const bool has_bias = (v.bias != nullptr);

    auto dispatch = [&]<auto Kernel>() -> cudaError_t {
        if (const cudaError_t err = ensure_dynamic_smem<Kernel, kSmemBytes>(); err != cudaSuccess) return err;
        Kernel<<<grid, kThreads, kSmemBytes, stream>>>(
            v.w_codes, v.w_scales, has_bias ? v.bias : nullptr, v.count, per_group, v.width,
            v.codes, v.deltas, v.rows, v.x_stride, v.out, v.out_bf16, out_stride, out_group_stride, mo, v.gate_a8,
            tiles_x, tiles_y, group_sz);
        return cudaGetLastError();
    };
    if (v.gate_a8.gate) {
        return dispatch.template operator()<q8_0_split_a8_gemm_kernel<BM, BN, kStages, true, false, false, true>>();
    }
    if (mo.n >= 2U) {
        if (v.round_bf16) return dispatch.template operator()<q8_0_split_a8_gemm_kernel<BM, BN, kStages, true, false, true>>();
        return dispatch.template operator()<q8_0_split_a8_gemm_kernel<BM, BN, kStages, false, false, true>>();
    }
    if (v.round_bf16 && has_bias) return dispatch.template operator()<q8_0_split_a8_gemm_kernel<BM, BN, kStages, true, true, false>>();
    if (v.round_bf16) return dispatch.template operator()<q8_0_split_a8_gemm_kernel<BM, BN, kStages, true, false, false>>();
    if (has_bias) return dispatch.template operator()<q8_0_split_a8_gemm_kernel<BM, BN, kStages, false, true, false>>();
    return dispatch.template operator()<q8_0_split_a8_gemm_kernel<BM, BN, kStages, false, false, false>>();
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

cudaError_t launch_q8_0_a8_gemm_prefill(const RawQ8A8GemmDesc& v, cudaStream_t stream) {
    const bool has_dst = (v.out_bf16 != nullptr) || (v.out != nullptr);
    if (!v.weight || !v.codes || !v.deltas || !has_dst || v.count == 0U || v.rows == 0U ||
        v.width == 0U || (v.width % 64U) != 0U || (v.weight_row_bytes % 4U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(v.weight) & 3U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(v.codes) & 15U) != 0U ||
        (v.x_stride % 32U) != 0U) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t per_group = (v.per_group != 0U) ? v.per_group : v.count;
    if (per_group != v.count && ((per_group % 64U) != 0U || (v.count % per_group) != 0U)) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t out_group_stride = (v.out_group_stride != 0U) ? v.out_group_stride : per_group;
    if (out_group_stride < per_group) return cudaErrorInvalidValue;
    const std::uint32_t num_groups = v.count / per_group;
    const std::uint32_t min_out_stride = num_groups * out_group_stride;
    const std::uint32_t out_stride = (v.out_stride != 0U) ? v.out_stride : min_out_stride;
    if (out_stride < min_out_stride) return cudaErrorInvalidValue;
    const bool use_bn128 = (v.count >= 128U) && (per_group == v.count || (per_group % 128U) == 0U);
    const std::size_t total_weight_bytes = static_cast<std::size_t>(v.count) * v.weight_row_bytes;
    const bool v2_aligned16 =
        q8_a8_prefill_v2_enabled() &&
        ((reinterpret_cast<std::uintptr_t>(v.weight) & 15U) == 0U) &&
        ((total_weight_bytes & 15U) == 0U) &&
        (total_weight_bytes >= 80ULL);
    if (v2_aligned16) {
        const bool use_bm128 = (v.rows >= 128U);
        if (use_bm128 && use_bn128) return launch_gemm_raw_v2<128U, 128U>(v, per_group, out_stride, out_group_stride, stream);
        if (use_bm128) return launch_gemm_raw_v2<128U, 64U>(v, per_group, out_stride, out_group_stride, stream);
        if (use_bn128) return launch_gemm_raw_v2<64U, 128U>(v, per_group, out_stride, out_group_stride, stream);
        return launch_gemm_raw_v2<64U, 64U>(v, per_group, out_stride, out_group_stride, stream);
    }
    if (use_bn128) {
        return launch_gemm_tiled_bn<128U>(v, per_group, out_stride, out_group_stride, stream);
    }
    return launch_gemm_tiled_bn<64U>(v, per_group, out_stride, out_group_stride, stream);
}

cudaError_t launch_q8_0_split_pack(const std::uint8_t* raw_weight, std::size_t raw_row_bytes,
                                   std::uint32_t rows, std::uint32_t width,
                                   std::int8_t* out_codes, std::uint16_t* out_scales,
                                   cudaStream_t stream) {
    if (!raw_weight || !out_codes || !out_scales || rows == 0U || width == 0U || (width % 32U) != 0U) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t groups = width / 32U;
    if (raw_row_bytes < static_cast<std::size_t>(groups) * 34ULL) return cudaErrorInvalidValue;
    const std::size_t total_warps = static_cast<std::size_t>(rows) * groups;
    const unsigned grid = static_cast<unsigned>((total_warps + 7ULL) / 8ULL);
    q8_0_split_pack_kernel<<<grid, 256U, 0, stream>>>(raw_weight, raw_row_bytes, rows, groups, out_codes, out_scales);
    return cudaGetLastError();
}

cudaError_t launch_q8_0_split_a8_gemm_prefill(const SplitQ8A8GemmDesc& v, cudaStream_t stream) {
    const bool use_multi = (v.multi_out.n != 0U);
    if (!v.w_codes || !v.w_scales || !v.codes || !v.deltas || v.count == 0U || v.rows == 0U ||
        v.width == 0U || (v.width % 64U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(v.w_codes) & 15U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(v.w_scales) & 3U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(v.codes) & 15U) != 0U ||
        (v.x_stride % 32U) != 0U) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t per_group = (v.per_group != 0U) ? v.per_group : v.count;
    if (per_group != v.count && ((per_group % 64U) != 0U || (v.count % per_group) != 0U)) {
        return cudaErrorInvalidValue;
    }
    Q8A8MultiOut mo{};
    if (v.gate_a8.gate) {
        if (!v.gate_a8.codes || !v.gate_a8.deltas || !v.round_bf16 || use_multi || v.bias || v.out_bf16 ||
            v.count % 32U != 0U || (v.out_stride && v.out_stride != v.count) ||
            (v.out_group_stride && v.out_group_stride != per_group)) return cudaErrorInvalidValue;
    } else if (use_multi) {
        if (v.multi_out.n < 2U || v.multi_out.n > Q8A8MultiOut::kMaxOuts ||
            per_group != v.count || v.out_bf16 != nullptr || v.bias != nullptr) {
            return cudaErrorInvalidValue;
        }
        mo = v.multi_out;
        std::uint32_t prev = 0U;
        for (std::uint32_t i = 0U; i < mo.n; ++i) {
            if (!mo.out[i] || mo.row_end[i] <= prev || mo.row_end[i] > v.count) {
                return cudaErrorInvalidValue;
            }
            const std::uint32_t seg_cols = mo.row_end[i] - prev;
            if (mo.out_stride[i] == 0U) mo.out_stride[i] = seg_cols;
            if (mo.out_stride[i] < seg_cols) return cudaErrorInvalidValue;
            prev = mo.row_end[i];
        }
        if (prev != v.count) return cudaErrorInvalidValue;
    } else if (!v.out && !v.out_bf16) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t out_group_stride = (v.out_group_stride != 0U) ? v.out_group_stride : per_group;
    if (out_group_stride < per_group) return cudaErrorInvalidValue;
    const std::uint32_t num_groups = v.count / per_group;
    const std::uint32_t min_out_stride = num_groups * out_group_stride;
    const std::uint32_t out_stride = use_multi ? v.count : ((v.out_stride != 0U) ? v.out_stride : min_out_stride);
    if (!use_multi && out_stride < min_out_stride) return cudaErrorInvalidValue;
    const bool use_bm128 = (v.rows >= 128U);
    const bool use_bn128 = (v.count >= 128U) && (per_group == v.count || (per_group % 128U) == 0U);
    if (use_bm128 && use_bn128) return launch_gemm_split_bm_bn<128U, 128U>(v, per_group, out_stride, out_group_stride, mo, stream);
    if (use_bm128) return launch_gemm_split_bm_bn<128U, 64U>(v, per_group, out_stride, out_group_stride, mo, stream);
    if (use_bn128) return launch_gemm_split_bm_bn<64U, 128U>(v, per_group, out_stride, out_group_stride, mo, stream);
    return launch_gemm_split_bm_bn<64U, 64U>(v, per_group, out_stride, out_group_stride, mo, stream);
}

}  // namespace strix::cuda::core::dense
