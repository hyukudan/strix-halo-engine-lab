#pragma once
#include <cstddef>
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

// Coalesced 16-row x 16-k_slice tiled fragment packer for prefill (rows % 16 == 0).
// Eliminates power-of-two L2/DRAM bank conflicts from 8KB-strided fragment writes.
__global__ void fractional_fragments_tiled(const float* x, float* packed, unsigned width, unsigned rows) {
    __shared__ uint4 lds[16][16][2];
    const unsigned tid = threadIdx.x;
    const unsigned r_in = tid / 16;
    const unsigned k_in = tid % 16;
    const unsigned row_base = blockIdx.x * 16;
    const unsigned grp = blockIdx.y;
    const unsigned row = row_base + r_in;
    const unsigned base_in = (row * (width / 256) + grp) * 256 + k_in * 16;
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
    uint4 v[2];
    __builtin_memcpy(v, &a, sizeof(a));
    lds[k_in][r_in][0] = v[0];
    lds[k_in][r_in][1] = v[1];
#pragma unroll
    for (int d = 8; d; d >>= 1)
        local_sum += __shfl_xor(local_sum, d, 16);
    if (k_in == 0)
        packed[rows * (width / 2) + grp * rows + row] = local_sum;
    __syncthreads();
    const unsigned k_out = tid / 16;
    const unsigned r_out = tid % 16;
    const unsigned k_slice = grp * 16 + k_out;
    uint4* dst = reinterpret_cast<uint4*>(packed + (k_slice * rows + row_base + r_out) * 8);
    dst[0] = lds[k_out][r_out][0];
    dst[1] = lds[k_out][r_out][1];
}

inline void launch_fractional_fragments(const float* x, float* packed, unsigned width, unsigned rows, hipStream_t stream) {
    if (rows >= 16 && (rows % 16) == 0) {
        fractional_fragments_tiled<<<dim3(rows / 16, width / 256), 256, 0, stream>>>(x, packed, width, rows);
    } else {
        fractional_fragments<<<rows * (width / 256), 16, 0, stream>>>(x, packed, width);
    }
}

__global__ void fractional_row_peaks(const float* x, float* peaks, unsigned width) {
    __shared__ float vals[256];
    const unsigned t = threadIdx.x;
    const unsigned base = blockIdx.x * width;
    float peak = 0.0F;
    unsigned j = t;
    for (; j + 3U * 256U < width; j += 4U * 256U) {
        const float v0 = x[base + j];
        const float v1 = x[base + j + 256U];
        const float v2 = x[base + j + 512U];
        const float v3 = x[base + j + 768U];
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    for (; j < width; j += 256U) peak = fmaxf(peak, fabsf(x[base + j]));
    vals[t] = peak;
    __syncthreads();
    for (unsigned d = 128U; d; d >>= 1) {
        if (t < d) vals[t] = fmaxf(vals[t], vals[t + d]);
        __syncthreads();
    }
    if (t == 0U) peaks[blockIdx.x] = vals[0];
}

// Fused per-row INT8 activation quantization + coalesced 16x16 K-major FP16
// fragment packing. Bitwise identical to op::quantize + fractional_fragments_tiled
// without writing/reading the full [rows, width] FP32 intermediate buffer.
template<bool Tail>
__global__ void fractional_fragments_quantized_tiled(const float* x, float* packed,
                                                     const float* local_peaks,
                                                     const float* remote_peaks,
                                                     unsigned width, unsigned rows) {
    __shared__ uint4 lds[16][16][2];
    const unsigned tid = threadIdx.x;
    const unsigned r_in = tid / 16;
    const unsigned k_in = tid % 16;
    const unsigned row_base = blockIdx.x * 16;
    const unsigned grp = blockIdx.y;
    // Keep all threads through the transpose barrier. Invalid input rows
    // borrow row zero, but never publish a sum or a transposed slice.
    const unsigned source = row_base + r_in;
    const unsigned row = Tail && source >= rows ? 0U : source;
    const float maximum = remote_peaks ? fmaxf(local_peaks[row], remote_peaks[row]) : local_peaks[row];
    const float scale = __half2float(__float2half(fmaxf(maximum / 127.0F, 0x1p-24F)));
    const unsigned base_in = (row * (width / 256) + grp) * 256 + k_in * 16;
    constexpr unsigned perm[16] = {0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15};
    using Fragment = _Float16 __attribute__((ext_vector_type(16)));
    Fragment a;
    float local_sum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const float v = x[base_in + perm[i]];
        const float qv = scale * fminf(127.0F, fmaxf(-127.0F, nearbyintf(v / scale)));
        const _Float16 h = static_cast<_Float16>(qv);
        a[i] = h;
        local_sum += static_cast<float>(h);
    }
    uint4 v[2];
    __builtin_memcpy(v, &a, sizeof(a));
    lds[k_in][r_in][0] = v[0];
    lds[k_in][r_in][1] = v[1];
#pragma unroll
    for (int d = 8; d; d >>= 1)
        local_sum += __shfl_xor(local_sum, d, 16);
    if (k_in == 0 && (!Tail || source < rows))
        packed[rows * (width / 2) + grp * rows + row] = local_sum;
    __syncthreads();
    const unsigned k_out = tid / 16;
    const unsigned r_out = tid % 16;
    const unsigned k_slice = grp * 16 + k_out;
    if constexpr (Tail) { if (row_base + r_out >= rows) return; }
    uint4* dst = reinterpret_cast<uint4*>(packed + (k_slice * rows + row_base + r_out) * 8);
    dst[0] = lds[k_out][r_out][0];
    dst[1] = lds[k_out][r_out][1];
}

inline void launch_quantized_fractional_fragments(const float* x, float* packed,
                                                  float* peaks_scratch,
                                                  const float* local_peaks,
                                                  const float* remote_peaks,
                                                  unsigned width, unsigned rows, hipStream_t stream) {
    const float* lpeaks = local_peaks;
    if (!lpeaks) {
        fractional_row_peaks<<<rows, 256, 0, stream>>>(x, peaks_scratch, width);
        lpeaks = peaks_scratch;
    }
    if (rows % 16 != 0) {
        fractional_fragments_quantized_tiled<true><<<dim3((rows + 15) / 16, width / 256), 256, 0, stream>>>(
            x, packed, lpeaks, remote_peaks, width, rows);
        return;
    }
    fractional_fragments_quantized_tiled<false><<<dim3(rows / 16, width / 256), 256, 0, stream>>>(
        x, packed, lpeaks, remote_peaks, width, rows);
}

enum class FractionalWmmaEpilogue : unsigned char {
    fp32 = 0,
    pack_bf16 = 1,
};

// Algebraic group-scaled INT4 WMMA:
//   sum(x * ((q + offset) * scale))
//     = scale * (sum(x * (q + 16)) + (offset - 16) * sum(x))
// Each 4-bit code q in [0, 15] maps directly to exact FP16 (16 + q) via
// shift + mask + OR 0x4C004C00 with no LUT or byte-plane permutes.
// Grid maps blockIdx.x to row panels and blockIdx.y to column tiles so
// co-scheduled row blocks share weight lines in MALL/L2.
// When Epilogue == pack_bf16, adjacent even/odd column lanes in each row are
// packed directly into little-endian BF16 pairs in `output` (half as many
// 32-bit words as FP32 output), eliminating a separate BF16 pack pass.
template<unsigned Panels=1, unsigned Waves=1, bool MultiPart=false, bool Tail=true, bool Accumulate=false,
         FractionalWmmaEpilogue Epilogue=FractionalWmmaEpilogue::fp32>
__global__ void fractional_wmma(const unsigned* codes, const __half* scales,
                                const __half* offsets, const float* input, float* output,
                                unsigned width, unsigned rows, unsigned parts, bool round,
                                unsigned part_idx=0) {
    static_assert(!(Epilogue == FractionalWmmaEpilogue::pack_bf16 && Accumulate),
                  "packed BF16 epilogue cannot accumulate into an FP32 output buffer");
#if defined(__gfx1151__)
    using Fragment = _Float16 __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    using Words = unsigned __attribute__((ext_vector_type(4)));
    const unsigned lane = threadIdx.x % 32, half_id = lane / 16;
    const unsigned col = (blockIdx.y * Waves + threadIdx.x / 32) * 16 + lane % 16;
    const unsigned n = gridDim.y * Waves * 16;
    const unsigned k = MultiPart ? (width / parts) : (parts > 1 ? (width / parts) : width);
    const unsigned first = blockIdx.x * Panels * 16;
    const float* x_sums = input + rows * (width / 2);
    Acc total[Panels]{};
    const unsigned p_begin = MultiPart ? 0U : part_idx;
    const unsigned p_end = MultiPart ? parts : (part_idx + 1U);
    for (unsigned p = p_begin; p < p_end; ++p) {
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
    if constexpr (Epilogue == FractionalWmmaEpilogue::pack_bf16) {
        (void)round;
        // Within a half-wave (16 lanes, fixed half_id), all lanes share the
        // same row r, and adjacent lanes (2k, 2k+1) hold columns (col, col+1).
        // __shfl_xor(..., 1, 16) pairs (2k, 2k+1) in both Wave32 and Wave64
        // before any Tail predicate so both partner lanes remain active.
        auto* const out_u32 = reinterpret_cast<unsigned*>(output);
        const std::size_t half_n = n >> 1;
        const unsigned col_pair = col >> 1;
#pragma unroll
        for (unsigned m = 0; m < Panels; ++m) {
            unsigned packed[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned lo = static_cast<unsigned>(scalar_float::bf16_encode(total[m][i]));
                const unsigned hi = static_cast<unsigned>(__shfl_xor(static_cast<int>(lo), 1, 16));
                packed[i] = lo | (hi << 16U);
            }
            if ((lane & 1U) == 0U) {
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    const unsigned r = first + 16 * m + 2 * i + half_id;
                    if constexpr (!Tail) {
                        out_u32[std::size_t{r} * half_n + col_pair] = packed[i];
                    } else if (r < rows) {
                        out_u32[std::size_t{r} * half_n + col_pair] = packed[i];
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (unsigned m = 0; m < Panels; ++m) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned r = first + 16 * m + 2 * i + half_id;
                if constexpr (!Tail) {
                    const float result = Accumulate ? (output[r * n + col] + total[m][i]) : total[m][i];
                    output[r * n + col] = round ? scalar_float::bf16_round(result) : result;
                } else if (r < rows) {
                    const float result = Accumulate ? (output[r * n + col] + total[m][i]) : total[m][i];
                    output[r * n + col] = round ? scalar_float::bf16_round(result) : result;
                }
            }
        }
    }
#endif
}

template<FractionalWmmaEpilogue Epilogue = FractionalWmmaEpilogue::fp32>
inline void launch_fractional_wmma(const unsigned* codes, const __half* scales,
        const __half* offsets, const float* input, float* output, unsigned width,
        unsigned rows, unsigned parts, bool round, unsigned n, hipStream_t stream) {
    auto launch = [&]<unsigned M>() {
        const dim3 grid((rows + 16 * M - 1) / (16 * M), n / 64);
        const bool tail = (rows % (16 * M)) != 0;
        if (parts == 1) {
            if (!tail)
                fractional_wmma<M, 4, false, false, false, Epilogue><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
            else
                fractional_wmma<M, 4, false, true, false, Epilogue><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
        } else {
            if (!tail)
                fractional_wmma<M, 4, true, false, false, Epilogue><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
            else
                fractional_wmma<M, 4, true, true, false, Epilogue><<<grid, 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, parts, round);
        }
    };
    if (rows >= 128 && parts == 1) {
        if (n <= 256) {
            if ((rows % 128) == 0 && rows >= 512) {
                fractional_wmma<4, 1, false, false, false, Epilogue><<<dim3(rows / 64, n / 16), 32, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, 1, round, 0);
            } else if ((rows % 32) == 0) {
                fractional_wmma<2, 1, false, false, false, Epilogue><<<dim3(rows / 32, n / 16), 32, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, 1, round, 0);
            } else {
                fractional_wmma<2, 1, false, true, false, Epilogue><<<dim3((rows + 31) / 32, n / 16), 32, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, 1, round, 0);
            }
        } else if ((rows % 128) == 0) {
            fractional_wmma<8, 4, false, false, false, Epilogue><<<dim3(rows / 128, n / 64), 128, 0, stream>>>(
                codes, scales, offsets, input, output, width, rows, 1, round, 0);
        } else {
            fractional_wmma<8, 4, false, true, false, Epilogue><<<dim3((rows + 127) / 128, n / 64), 128, 0, stream>>>(
                codes, scales, offsets, input, output, width, rows, 1, round, 0);
        }
    } else if (rows >= 128 && parts == 2) {
        if constexpr (Epilogue == FractionalWmmaEpilogue::fp32) {
            if ((rows % 128) == 0) {
                fractional_wmma<8, 4, false, false, false, Epilogue><<<dim3(rows / 128, n / 64), 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, 2, false, 0);
                fractional_wmma<8, 4, false, false, true, Epilogue><<<dim3(rows / 128, n / 64), 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, 2, round, 1);
            } else {
                fractional_wmma<8, 4, false, true, false, Epilogue><<<dim3((rows + 127) / 128, n / 64), 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, 2, false, 0);
                fractional_wmma<8, 4, false, true, true, Epilogue><<<dim3((rows + 127) / 128, n / 64), 128, 0, stream>>>(
                    codes, scales, offsets, input, output, width, rows, 2, round, 1);
            }
        } else {
            launch.template operator()<4>();
        }
    } else if (rows > 32) {
        launch.template operator()<4>();
    } else if (rows > 16) {
        // Exactly 32 rows fill two panels without a masked second pair.
        launch.template operator()<2>();
    } else {
        launch.template operator()<1>();
    }
}

template<class Stream>
inline void launch_fractional_wmma_packed_bf16(const unsigned* codes, const __half* scales,
        const __half* offsets, const float* input, float* output, unsigned width,
        unsigned rows, unsigned parts, unsigned n, Stream stream) {
    launch_fractional_wmma<FractionalWmmaEpilogue::pack_bf16>(
        codes, scales, offsets, input, output, width, rows, parts, false, n, stream);
}
} // namespace strix::weight
