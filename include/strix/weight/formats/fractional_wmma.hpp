#pragma once
#include "strix/weight/formats/packed_four_tile.hpp"

namespace strix::weight {
// Pack 16-element input slices into FP16 fragments in nibble-extraction K-order
// (0,4,1,5,2,6,3,7, 8,12,9,13,10,14,11,15) and store each 256-element group's
// FP32 sum of the rounded activations in the upper half of packed.
__global__ void fractional_fragments(const float* x, float* packed, unsigned width) {
    const unsigned tid = threadIdx.x;
    const unsigned blk = blockIdx.x;
    const unsigned groups_per_row = width / 256;
    const unsigned rows = gridDim.x / groups_per_row;
    const unsigned row = blk / groups_per_row;
    const unsigned grp = blk % groups_per_row;
    const unsigned base_in = (blk * 16 + tid) * 16;
    constexpr unsigned perm[16] = {0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15};
    using Fragment = _Float16 __attribute__((ext_vector_type(16)));
    Fragment a;
    float local_sum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const _Float16 h = static_cast<_Float16>(x[base_in + perm[i]]);
        a[i] = h;
        local_sum += static_cast<float>(h);
    }
    const unsigned k_slice = grp * 16 + tid;
    __builtin_memcpy(packed + (k_slice * rows + row) * 8, &a, sizeof(a));
#pragma unroll
    for (int d = 8; d; d >>= 1)
        local_sum += __shfl_xor(local_sum, d, 16);
    if (tid == 0)
        packed[rows * (width / 2) + grp * rows + row] = local_sum;
}

// Algebraic group-scaled INT4 WMMA:
//   sum(x * ((q + offset) * scale))
//     = scale * (sum(x * (q + 16)) + (offset - 16) * sum(x))
// Each 4-bit code q in [0, 15] maps directly to exact FP16 (16 + q) via
// shift + mask + OR 0x4C004C00 with no LUT or byte-plane permutes.
// Grid maps blockIdx.x to row panels and blockIdx.y to column tiles so
// co-scheduled row blocks share weight lines in MALL/L2.
template<unsigned Panels=1, unsigned Waves=1, bool MultiPart=false, bool Tail=true>
__global__ void fractional_wmma(const unsigned* codes, const __half* scales,
                                const __half* offsets, const float* input, float* output,
                                unsigned width, unsigned rows, unsigned parts, bool round) {
#if defined(__gfx1151__)
    using Fragment = _Float16 __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    using Words = unsigned __attribute__((ext_vector_type(4)));
    if constexpr (!MultiPart) parts = 1;
    const unsigned lane = threadIdx.x % 32, half_id = lane / 16;
    const unsigned col = (blockIdx.y * Waves + threadIdx.x / 32) * 16 + lane % 16;
    const unsigned n = gridDim.y * Waves * 16, k = width / parts;
    const unsigned first = blockIdx.x * Panels * 16;
    const float* x_sums = input + rows * (width / 2);
    Acc total[Panels]{};
    for (unsigned p = 0; p < parts; ++p) {
        Acc sum[Panels]{};
        const unsigned base = (p * n + col) * k;
#pragma clang loop unroll(disable)
        for (unsigned chunk = 0; chunk < k; chunk += 256) {
            const unsigned group = (base + chunk) / 256;
            const float scale = __half2float(scales[group]);
            const float offset_eff = __half2float(offsets[group]) - 16.0F;
            const float* grp_xsum = x_sums + ((p * k + chunk) / 256) * rows;
            Acc grp_acc[Panels]{};
            Words words_next;
            __builtin_memcpy(&words_next, codes + (base + chunk) / 8 + half_id * 4, sizeof(words_next));
#pragma clang loop unroll(disable)
            for (unsigned tile = 0; tile < 256; tile += 64) {
                Words words = words_next;
                if (tile + 64 < 256) {
                    __builtin_memcpy(&words_next, codes + (base + chunk + tile + 64) / 8 + half_id * 4, sizeof(words_next));
                }
                Words peer;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    peer[i] = __builtin_amdgcn_permlanex16(0, words[i], 0x76543210U, 0xfedcba98U, false, false);
                Fragment primary[4];
                if constexpr (Panels == 1) {
                    const unsigned r0 = Tail ? ((first + lane % 16) < rows ? (first + lane % 16) : 0) : (first + lane % 16);
                    const float* x = input + ((p * k + chunk + tile) / 16 * rows + r0) * 8;
#pragma unroll
                    for (unsigned u = 0; u < 4; ++u)
                        __builtin_memcpy(&primary[u], x + u * rows * 8, sizeof(Fragment));
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (unsigned u = 0; u < 4; ++u) {
                    const unsigned c = chunk + tile + 16 * u;
                    const unsigned w0 = (u < 2)
                        ? (half_id ? peer[2 * u] : words[2 * u])
                        : (half_id ? words[2 * u - 4] : peer[2 * u - 4]);
                    const unsigned w1 = (u < 2)
                        ? (half_id ? peer[2 * u + 1] : words[2 * u + 1])
                        : (half_id ? words[2 * u - 3] : peer[2 * u - 3]);
                    unsigned bw[8] = {
                        ((w0 << 6) & 0x03C003C0U) | 0x4C004C00U,
                        ((w0 << 2) & 0x03C003C0U) | 0x4C004C00U,
                        ((w0 >> 2) & 0x03C003C0U) | 0x4C004C00U,
                        ((w0 >> 6) & 0x03C003C0U) | 0x4C004C00U,
                        ((w1 << 6) & 0x03C003C0U) | 0x4C004C00U,
                        ((w1 << 2) & 0x03C003C0U) | 0x4C004C00U,
                        ((w1 >> 2) & 0x03C003C0U) | 0x4C004C00U,
                        ((w1 >> 6) & 0x03C003C0U) | 0x4C004C00U,
                    };
                    Fragment b;
                    __builtin_memcpy(&b, bw, sizeof(b));
                    if constexpr (Panels == 1) {
                        grp_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(primary[u], b, grp_acc[0]);
                    } else {
                        const float* xbase = input + ((p * k + c) / 16 * rows) * 8;
                        auto load_a = [&](unsigned panel, Fragment& dst) {
                            if constexpr (!Tail) {
                                __builtin_memcpy(&dst, xbase + (first + lane % 16) * 8 + panel * 128, sizeof(Fragment));
                            } else {
                                const unsigned r = first + panel * 16 + lane % 16;
                                __builtin_memcpy(&dst, xbase + (r < rows ? r : 0) * 8, sizeof(Fragment));
                            }
                        };
                        Fragment abuf[2];
                        load_a(0, abuf[0]);
                        load_a(1, abuf[1]);
#pragma unroll
                        for (unsigned m = 0; m < Panels; ++m) {
                            if constexpr (Panels >= 8) __builtin_amdgcn_sched_barrier(0);
                            grp_acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(abuf[m & 1], b, grp_acc[m]);
                            if (m + 2 < Panels) load_a(m + 2, abuf[m & 1]);
                        }
                    }
                }
            }
            if constexpr (!Tail) {
                const float* pxs = grp_xsum + first + half_id;
#pragma unroll
                for (unsigned m = 0; m < Panels; ++m) {
                    float xs[8];
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i) xs[i] = pxs[16 * m + 2 * i];
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i) {
                        if constexpr (MultiPart)
                            sum[m][i] += scale * (grp_acc[m][i] + offset_eff * xs[i]);
                        else
                            total[m][i] += scale * (grp_acc[m][i] + offset_eff * xs[i]);
                    }
                }
            } else {
#pragma unroll
                for (unsigned m = 0; m < Panels; ++m) {
                    float xs[8];
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i) {
                        const unsigned r = first + 16 * m + 2 * i + half_id;
                        xs[i] = grp_xsum[r < rows ? r : 0];
                    }
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i) {
                        if constexpr (MultiPart)
                            sum[m][i] += scale * (grp_acc[m][i] + offset_eff * xs[i]);
                        else
                            total[m][i] += scale * (grp_acc[m][i] + offset_eff * xs[i]);
                    }
                }
            }
        }
        if constexpr (MultiPart) {
#pragma unroll
            for (unsigned m = 0; m < Panels; ++m) total[m] += sum[m];
        }
    }
#pragma unroll
    for (unsigned m = 0; m < Panels; ++m) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned r = first + 16 * m + 2 * i + half_id;
            const float result = total[m][i];
            if constexpr (!Tail)
                output[r * n + col] = round ? scalar_float::bf16_round(result) : result;
            else if (r < rows)
                output[r * n + col] = round ? scalar_float::bf16_round(result) : result;
        }
    }
#endif
}

inline void launch_fractional_wmma(const unsigned* codes, const __half* scales,
        const __half* offsets, const float* input, float* output, unsigned width,
        unsigned rows, unsigned parts, bool round, unsigned n, hipStream_t stream) {
    auto launch = [&]<unsigned M>() {
        const dim3 grid((rows + 16 * M - 1) / (16 * M), n / 64);
        const bool tail = (rows % (16 * M)) != 0;
        if (parts == 1) {
            if (!tail)
                fractional_wmma<M, 4, false, false><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
            else
                fractional_wmma<M, 4, false, true><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
        } else {
            if (!tail)
                fractional_wmma<M, 4, true, false><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
            else
                fractional_wmma<M, 4, true, true><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
        }
    };
    if (rows >= 128 && parts == 1 && (rows % 128) == 0) {
        fractional_wmma<8, 4, false, false><<<dim3(rows / 128, n / 64), 128, 0, stream>>>(
            codes, scales, offsets, input, output, width, rows, parts, round);
    } else if (rows >= 32) {
        launch.template operator()<4>();
    } else {
        launch.template operator()<1>();
    }
}
} // namespace strix::weight
