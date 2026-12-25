#pragma once
// 2-term BF16 ColsHiLo WMMA MoE router (identity: router-bf16-hilo-wmma-v1):
//   weights : resident [experts][in] BF16 (0 extra VRAM, 0 conversion error, full FP32 exponent range)
//   input   : [rows][in] FP32 split into hi = bf16_rne(x) and lo = bf16_rne(x - float(hi)), capturing
//             16-17 bits of significand (exact for BF16*BF16 norm products) with zero overflow.
//   product : y[r][e] = sum_k hi[r][k]*w[e][k] + sum_k lo[r][k]*w[e][k] on native v_wmma_f32_16x16x16_bf16_w32.
//
// Schedule (staged 128 rows x 128 experts x 32-k LDS, 30,720 B LDS, 8 waves, 2x4 wave tiles, column-fast):
//   - Every staged B fragment feeds 4 WMMAs (2 row tiles x {hi, lo}); every staged A_hi/A_lo feeds 4 WMMAs (4 col tiles).
//   - Activations x are read once per 128-expert column block (4x fewer x reads than narrow4) and converted once per CTA.
//   - Software-pipelined next-stage global loads hidden behind 32 WMMAs per stage; bit-identical to ascending K16 ColsHiLo.
#include "core/f16_dense_tall.hpp"
#include "strix/hip/legacy_launch.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::moe_core::router_bf16_hilo_wmma::hip {

inline constexpr char kIdentity[] = "router-bf16-hilo-wmma-v1";

[[nodiscard]] constexpr bool supported(std::uint32_t rows, std::uint32_t in, std::uint32_t experts) noexcept {
    return rows != 0U && in != 0U && experts != 0U && in % 64U == 0U && experts % 16U == 0U;
}

namespace detail {
namespace tall = ::strix::core::f16_dense_tall;
using U4 = tall::U4;
using Float4 = tall::Float4;
using Float8 = tall::Float8;
using Short16 = tall::Short16;
using GlobalF4 = const Float4 __attribute__((address_space(1), aligned(4)));
using GlobalU4 = const U4 __attribute__((address_space(1), aligned(2)));

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float v) {
    std::uint32_t u = __float_as_uint(v);
    const std::uint32_t nan_bits = (u >> 16U) | 0x0040U;
    const std::uint32_t rne_bits = (u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U;
    return static_cast<std::uint16_t>(((u & 0x7fffffffU) > 0x7f800000U) ? nan_bits : rne_bits);
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t b) {
    return __uint_as_float(static_cast<std::uint32_t>(b) << 16U);
}

struct alignas(16) StagedHiLoLds {
    std::uint32_t w[128][20];   // 128 cols x 32 BF16 (16 dwords + 4 pad = 20 dwords)
    std::uint32_t ah[128][20];  // 128 rows x 32 BF16 hi
    std::uint32_t al[128][20];  // 128 rows x 32 BF16 lo
};
static_assert(sizeof(StagedHiLoLds) == 30720U);

struct SplitFrag {
    U4 h0, h1;
    U4 l0, l1;
};

__device__ __forceinline__ SplitFrag split_bf16_16(const tall::detail::RowRaw& raw) {
    Short16 h, l;
#pragma unroll
    for (unsigned i = 0; i < 16U; ++i) {
        const float v = raw.f[i / 4U][i % 4U];
        const std::uint16_t hi = f32_to_bf16_rne(v);
        const float rem = __builtin_isfinite(v) ? (v - bf16_to_f32(hi)) : 0.0F;
        h[i] = static_cast<short>(hi);
        l[i] = static_cast<short>(f32_to_bf16_rne(rem));
    }
    struct Pair { U4 p0, p1; };
    const Pair ph = __builtin_bit_cast(Pair, h);
    const Pair pl = __builtin_bit_cast(Pair, l);
    return {ph.p0, ph.p1, pl.p0, pl.p1};
}

__device__ __forceinline__ tall::detail::RowRaw load_x16(const unsigned char* xb, std::size_t row, unsigned in, unsigned unit) {
    const unsigned char* p = xb + (row * in + static_cast<std::size_t>(unit) * 16U) * sizeof(float);
    tall::detail::RowRaw r;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) r.f[i] = *(GlobalF4*)(p + 16U * i);
    return r;
}

__global__ __launch_bounds__(256) void router_bf16_hilo_staged_kernel(const float* __restrict__ x,
                                                                      const std::uint16_t* __restrict__ w,
                                                                      float* __restrict__ y,
                                                                      unsigned rows, unsigned in, unsigned experts) {
    __shared__ StagedHiLoLds lds;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5U;
    const unsigned lane = tid & 31U;
    const unsigned c = lane & 15U;
    const unsigned cblock = blockIdx.x;
    const unsigned rblock = blockIdx.y;

    const unsigned row_wave = wave >> 1U;  // 0..3 -> 32 rows each
    const unsigned col_half = wave & 1U;   // 0..1 -> 64 cols each
    const unsigned row0 = tall::detail::uni(rblock * 128U + row_wave * 32U);
    const unsigned col0 = tall::detail::uni(cblock * 128U + col_half * 64U);
    const unsigned units = tall::detail::uni(in) / 16U;
    const bool idle = tall::detail::uni(row0 >= rows ? 1U : 0U) != 0U;

    const auto* xb = reinterpret_cast<const unsigned char*>(tall::detail::uniform(x));
    const auto* wb = reinterpret_cast<const unsigned char*>(tall::detail::uniform(w));

    const unsigned s_idx = tid & 127U;
    const unsigned s_u = tid >> 7U;  // 0 or 1 within each 2-unit (32-k) stage
    const unsigned ge = cblock * 128U + s_idx;
    const unsigned we = ge < experts ? ge : experts - 1U;
    const unsigned char* w_row = wb + static_cast<std::size_t>(we) * in * sizeof(std::uint16_t);
    const unsigned gr = rblock * 128U + s_idx;
    const std::size_t ar = gr < rows ? gr : 0U;

    Float8 acc_h[2][4] = {};
    Float8 acc_l[2][4] = {};

    // Prologue: load stage 0 weights & activations, split x into hi/lo BF16.
    U4 w0 = *(GlobalU4*)(w_row + static_cast<std::size_t>(s_u) * 32U);
    U4 w1 = *(GlobalU4*)(w_row + static_cast<std::size_t>(s_u) * 32U + 16U);
    SplitFrag sf = split_bf16_16(load_x16(xb, ar, in, s_u));

    const unsigned la_row0 = row_wave * 32U + c;
    const unsigned lw_col0 = col_half * 64U + c;

    for (unsigned u0 = 0U; u0 < units; u0 += 2U) {
        __syncthreads();
        {
            auto* dw = reinterpret_cast<U4*>(&lds.w[s_idx][8U * s_u]);
            dw[0] = w0;
            dw[1] = w1;
            auto* dah = reinterpret_cast<U4*>(&lds.ah[s_idx][8U * s_u]);
            dah[0] = sf.h0;
            dah[1] = sf.h1;
            auto* dal = reinterpret_cast<U4*>(&lds.al[s_idx][8U * s_u]);
            dal[0] = sf.l0;
            dal[1] = sf.l1;
        }
        __syncthreads();

        if (!idle) {
#pragma unroll
            for (unsigned kk = 0U; kk < 2U; ++kk) {
                const Short16 ah0 = __builtin_bit_cast(Short16, tall::detail::staged_fragment(&lds.ah[la_row0][kk * 8U]));
                const Short16 al0 = __builtin_bit_cast(Short16, tall::detail::staged_fragment(&lds.al[la_row0][kk * 8U]));
                const Short16 ah1 = __builtin_bit_cast(Short16, tall::detail::staged_fragment(&lds.ah[la_row0 + 16U][kk * 8U]));
                const Short16 al1 = __builtin_bit_cast(Short16, tall::detail::staged_fragment(&lds.al[la_row0 + 16U][kk * 8U]));
                tall::detail::sched_fence();
#pragma unroll
                for (unsigned t = 0U; t < 4U; ++t) {
                    const Short16 bf = __builtin_bit_cast(Short16, tall::detail::staged_fragment(&lds.w[lw_col0 + 16U * t][kk * 8U]));
                    acc_h[0][t] = STRIX_HIP_WMMA_BF16(ah0, bf, acc_h[0][t]);
                    acc_l[0][t] = STRIX_HIP_WMMA_BF16(al0, bf, acc_l[0][t]);
                    acc_h[1][t] = STRIX_HIP_WMMA_BF16(ah1, bf, acc_h[1][t]);
                    acc_l[1][t] = STRIX_HIP_WMMA_BF16(al1, bf, acc_l[1][t]);
                    tall::detail::sched_fence();
                }
            }
        }
        // Late loads (kStageLate style): keep next-stage raw words out of peak WMMA VGPR live set (<=192 VGPRs -> 4 CTAs/WGP).
        if (u0 + 2U < units) {
            const unsigned un = u0 + 2U;
            tall::detail::sched_fence();
            w0 = *(GlobalU4*)(w_row + static_cast<std::size_t>(un + s_u) * 32U);
            w1 = *(GlobalU4*)(w_row + static_cast<std::size_t>(un + s_u) * 32U + 16U);
            const tall::detail::RowRaw next_x = load_x16(xb, ar, in, un + s_u);
            sf = split_bf16_16(next_x);
        }
    }

    if (idle) return;
#pragma unroll
    for (unsigned t = 0U; t < 4U; ++t) {
        const unsigned col = col0 + 16U * t + c;
        if (col >= experts) continue;
#pragma unroll
        for (unsigned rt = 0U; rt < 2U; ++rt) {
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const unsigned r = row0 + 16U * rt + 2U * j + (lane >> 4U);
                if (r < rows) {
                    y[static_cast<std::size_t>(r) * experts + col] =
                        ::strix::core::f16_hilo::merge(acc_h[rt][t][j], acc_l[rt][t][j], 1.0F);
                }
            }
        }
    }
}

}  // namespace detail

inline void logits(const float* x, const std::uint16_t* w_bf16, float* y, std::uint32_t rows, std::uint32_t in,
                   std::uint32_t experts, hipStream_t s) {
    if (!supported(rows, in, experts) || x == nullptr || w_bf16 == nullptr || y == nullptr) {
        throw std::invalid_argument("router bf16 hilo wmma: unsupported shape or missing operand");
    }
    const dim3 grid((experts + 127U) / 128U, (rows + 127U) / 128U);
    STRIX_HIP_LAUNCH(Rdna3Layout, detail::router_bf16_hilo_staged_kernel<<<grid, 256, 0, s>>>(x, w_bf16, y, rows, in, experts));
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string("router bf16 hilo wmma: ") + hipGetErrorString(e));
}

}  // namespace strix::moe_core::router_bf16_hilo_wmma::hip
