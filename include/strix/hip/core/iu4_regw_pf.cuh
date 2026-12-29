#pragma once

#include <cstdint>

#if defined(__HIPCC__)
#include "core/f16_dense_iu4.hpp"
#include "strix/hip_arch_caps.hpp"
#define STRIX_REGW_HD __host__ __device__
#else
#define STRIX_REGW_HD
#endif

namespace strix::core::f16_dense_tall::iu4a16::regw {
inline constexpr unsigned BM = 128, BN = 256, BK = 64, stride = 72;

constexpr bool aligned_shape(unsigned m, unsigned n, unsigned k) {
    return m >= 16 && n >= 16 && k && !(m % 16 || n % 16 || k % 128);
}

// Scheduling hints only. Sweep a short panel of token blocks per weight tile.
constexpr unsigned panel_tiles(unsigned m, unsigned n, unsigned k) {
    constexpr std::uint64_t mib = 1U << 20;
    const unsigned mt = (m - 1) / BM + 1;
    if (4ULL * m * k <= 24 * mib) return mt;
    if (std::uint64_t(n) * (k / BK) * 34 <= 20 * mib) return 1;
    const auto fit = 12 * mib / (4ULL * BM * k);
    return fit ? static_cast<unsigned>(fit) : 1;
}

struct Tile { unsigned m, n; };
STRIX_REGW_HD constexpr Tile PanelTile(unsigned id, unsigned mt, unsigned nt, unsigned panel) {
    const unsigned first = (id / nt / panel) * panel;
    const unsigned height = mt - first < panel ? mt - first : panel;
    const unsigned local = id - first * nt;
    return {first + local % height, local / height};
}

STRIX_REGW_HD constexpr unsigned fragment_row(unsigned wave, unsigned i) {
    return (wave / 4 * 4 + i) * 16;
}
STRIX_REGW_HD constexpr unsigned fragment_col(unsigned wave, unsigned j) {
    return (wave % 4 * 4 + j) * 16;
}
#undef STRIX_REGW_HD

#if defined(__HIPCC__)
__device__ __forceinline__ Half16 SwapHalves(Half16 x) {
    using Words = unsigned __attribute__((ext_vector_type(8)));
    Words bits = __builtin_bit_cast(Words, x);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) bits[i] = __shfl_xor(bits[i], 16, 32);
    return __builtin_bit_cast(Half16, bits);
}

// X16 [group][M][64], codes [N][group][32 bytes], scales [N][group].
// Each of 2 x 4 waves owns 64 x 64 outputs. Only X passes through LDS.
template<class Matrix>
__global__ __launch_bounds__(256) void kernel(Matrix v, const _Float16* x, unsigned panel, float clamp) {
#if defined(__gfx1151__) && STRIX_HAS_WMMA_F16_W32
    struct LdsPair { U4 lo, hi; };
    __shared__ U4 stage[2][BM][stride / 8];
    const unsigned tid = threadIdx.x, wave = tid / 32, lane = tid % 16, half_id = tid / 16 % 2;
    const unsigned mt = (v.rows + BM - 1) / BM, nt = (v.count + BN - 1) / BN;
    const Tile tile = PanelTile(blockIdx.x, mt, nt, panel);
    const unsigned m = tile.m * BM, n = tile.n * BN;
    const unsigned groups = v.in / BK;
    const auto load = [&](unsigned g) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = tid / 8 + i * 32;
            const auto idx = (std::size_t(g) * v.rows + m + r) * 8 + tid % 8;
            stage[g % 2][r][tid % 8] = m + r < v.rows ? reinterpret_cast<const U4*>(x)[idx] : U4{};
        }
    };
    Float8 acc[4][4]{};
    load(0);
    for (unsigned g = 0; g < groups; ++g) {
        __syncthreads();
        if (g + 1 < groups) load(g + 1);
#pragma unroll
        for (unsigned pair = 0; pair < 2; ++pair) {
            Half16 a[4][2];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned r = fragment_row(wave, i) + lane;
#pragma unroll
                for (unsigned h = 0; h < 2; ++h) {
                    const auto* p = &stage[g % 2][r][pair * 4 + h * 2];
                    a[i][h] = __builtin_bit_cast(Half16, (LdsPair{p[0], p[1]}));
                }
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned col = n + fragment_col(wave, j) + lane;
                if (col >= v.count) continue;
                const auto idx = std::size_t(col) * groups + g;
                const unsigned s = v.scale[idx];
                const auto scale = __builtin_bit_cast(detail::Half2, s | (s << 16));
                const auto* words = reinterpret_cast<const unsigned*>(v.weight + idx * 32);
                Half16 own;
#pragma unroll
                for (unsigned w = 0; w < 2; ++w) {
                    const unsigned bits = words[pair * 4 + half_id * 2 + w] ^ 0x88888888U;
#pragma unroll
                    for (unsigned b = 0; b < 4; ++b) {
                        const auto d = __builtin_bit_cast(detail::Half2, detail::w16_pair(bits, b, scale));
                        own[w * 8 + b * 2] = d[0];
                        own[w * 8 + b * 2 + 1] = d[1];
                    }
                }
                // Restore ascending K order in both half-waves before all four uses.
                const Half16 peer = SwapHalves(own);
                const Half16 lo = half_id ? peer : own, hi = half_id ? own : peer;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    auto& c = acc[i][j];
                    c = STRIX_HIP_WMMA_F16(a[i][0], lo, c);
                    c = STRIX_HIP_WMMA_F16(a[i][1], hi, c);
                }
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
#pragma unroll
            for (unsigned z = 0; z < 8; ++z) {
                const unsigned r = m + fragment_row(wave, i) + 2 * z + half_id;
                const unsigned c = n + fragment_col(wave, j) + lane;
                if (r >= v.rows || c >= v.count) continue;
                float y = acc[i][j][z];
                if (clamp >= 0.0f) {
                    y = fmaxf(y, 0.0f);
                    if (clamp > 0.0f) y = clamp * tanhf(y / clamp);
                    y *= y;
                }
                v.out[std::size_t(r) * v.out_stride + c] = y;
            }
#else
    (void)v; (void)x; (void)panel; (void)clamp;
    __builtin_trap();
#endif
}

// A target image without the native instruction contains only the guarded
// stub (no static LDS). Check once during admission, outside graph capture.
template<class Matrix>
inline bool image_available() {
    hipFuncAttributes attr{};
    return hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(&kernel<Matrix>)) == hipSuccess &&
           attr.maxThreadsPerBlock >= 256 && attr.sharedSizeBytes >= 2 * BM * stride * sizeof(_Float16);
}

template<class Matrix>
inline bool try_enqueue(Matrix v, const _Float16* x, hipStream_t stream, float clamp) {
    if (!aligned_shape(v.rows, v.count, v.in) || v.accumulate || v.tile0 || v.count != v.n ||
        reinterpret_cast<std::uintptr_t>(x) % 16 || reinterpret_cast<std::uintptr_t>(v.weight) % 4)
        return false;
    const auto blocks = ((std::uint64_t(v.rows) + BM - 1) / BM) * ((std::uint64_t(v.count) + BN - 1) / BN);
    if (blocks > 0x7fffffffU) return false;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<Matrix>), dim3(static_cast<unsigned>(blocks)), dim3(256),
                         0, stream, v, x, panel_tiles(v.rows, v.count, v.in), clamp);
    return true;
}
#endif
} // namespace strix::core::f16_dense_tall::iu4a16::regw
