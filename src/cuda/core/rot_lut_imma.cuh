#pragma once

// Included after the shared A8 walk. Each warp decodes four adjacent
// reduction buckets for one or two eight-column fragments. The buckets stay separate
// through the FP32 FMA chain, exactly as in the lane-wise integer walk.
namespace strix::cuda::core::rot_lut325 {

// Exchange one bit of the register index with the corresponding lane bit.
// After both exchanges lane k owns word k from each of the four buckets.
template<unsigned Bit>
__device__ __forceinline__ void transpose_levels(unsigned (&v)[16], unsigned k) {
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        if (j & Bit) continue;
        const unsigned peer = __shfl_xor_sync(0xffffffffU, (k & Bit) ? v[j] : v[j + Bit], Bit);
        if (k & Bit) v[j] = peer;
        else v[j + Bit] = peer;
    }
}

// Leave the single-warp projection one block of register allocation
// headroom. The tighter 16-block bound spills the 325 projection.
template<class Ops, class Epilogue, unsigned L, bool Wide = false>
__global__ void __launch_bounds__(L * 8, L == 4 ? 15 : 64 / L) imma_walk(::strix::core::rot_lut325::device::WalkA8 w) {
#if __CUDA_ARCH__ >= 800
    // Wait before any early return if this walk is dispatched with PDL.
    Ops::pdl_wait();
    namespace pair = ::strix::core::rot_lut325;
    using F = typename Ops::Format;
    constexpr unsigned M = Epilogue::kMatrices, W = L / 4;
    constexpr unsigned N = Wide ? 16 : 8, R = Wide ? 16 : 32;
    const unsigned group = blockIdx.y;
    if (group >= *w.pairs.count) return;
    const unsigned first = w.pairs.begins[group], count = w.pairs.begins[group + 1] - first;
    const unsigned expert = w.pairs.experts[group];
    if (count < Ops::kWidePairs || expert >= w.experts) return;

    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = lane / 4, k = lane % 4, col = blockIdx.x * N;
    // Transpose packed weight lanes to the K words of the B fragment.
    // The odd stride distributes simultaneous word accesses across banks.
    __shared__ unsigned levels[W][32][17];
    __shared__ __align__(16) unsigned stage[W][4][16][16];
    __shared__ float partial[W][M][8][32];
    for (unsigned base = blockIdx.z * R; base < count; base += gridDim.z * R) {
        unsigned input[R / 8];
        #pragma unroll
        for (unsigned i = 0; i < R / 8; ++i) {
            const unsigned p = first + base + (base + row + i * 8 < count ? row + i * 8 : 0);
            input[i] = w.pairs.rows ? w.pairs.rows[p] : (w.pairs.pair_inputs ? p : 0U);
        }
        // Finish each matrix before starting the next. Only one matrix's
        // four ordered FP32 chains need to be live in registers.
        #pragma unroll 1
        for (unsigned m = 0; m < M; ++m) {
            float sum[4][8]{};
            for (unsigned step = 0; step < w.ksteps; ++step) {
                const unsigned g = step * L + warp * 4;
                // Queue all four activation buckets before unpacking weights.
                // Both N fragments read the same tile.
                if constexpr (Wide) {
                    #pragma unroll
                    for (unsigned b = 0; b < 4; ++b) {
                        #pragma unroll
                        for (unsigned t = 0; t < 2; ++t) {
                            const auto a = std::size_t{input[t]} * w.groups + g + b;
                            const auto dst = __cvta_generic_to_shared(&stage[warp][b][row + t * 8][4 * k]);
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                         :: "r"(unsigned(dst)), "l"(w.codes + a * 64 + k * 16) : "memory");
                        }
                    }
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                #pragma unroll
                for (unsigned n = 0; n < N / 8; ++n) {
                    unsigned decoded[16];
                    const unsigned panel = (col + n * 8 + row) * L / 32;
                    const auto offset = ((std::size_t{expert} * w.panels + panel) * w.ksteps + step) * F::kTileBytes;
                    const auto words = F::load((m ? w.tiles[1] : w.tiles[0]) + offset, (row * L + warp * 4 + k) % 32);
                    F::template levels<Ops>(words, decoded);
                    const float scale = Ops::widen(pair::half_bits(words.f)) * pair::kUnit;
                    if constexpr (Wide) {
                        transpose_levels<1>(decoded, k);
                        transpose_levels<2>(decoded, k);
                    } else {
                        __syncwarp();
                        #pragma unroll
                        for (unsigned j = 0; j < 16; ++j) levels[warp][lane][j] = decoded[j];
                        __syncwarp();
                    }
                    if constexpr (Wide) {
                        if (n == 0) {
                            asm volatile("cp.async.wait_group 0;" ::: "memory");
                            __syncwarp();
                        }
                    }
                    #pragma unroll
                    for (unsigned b = 0; b < 4; ++b) {
                        #pragma unroll
                        for (unsigned r_tile = 0; r_tile < R / 16; ++r_tile) {
                            const unsigned i = r_tile * 2, t = n + r_tile;
                            const float s0 = __shfl_sync(0xffffffffU, scale, 8 * k + b);
                            const float s1 = __shfl_sync(0xffffffffU, scale, 8 * k + 4 + b);
                            const auto a = std::size_t{input[i]} * w.groups + g + b;
                            const auto c = std::size_t{input[i + 1]} * w.groups + g + b;
                            const auto* q = Wide ? stage[warp][b][row] + k : reinterpret_cast<const unsigned*>(w.codes + a * 64) + k;
                            const auto* r = Wide ? stage[warp][b][row + 8] + k : reinterpret_cast<const unsigned*>(w.codes + c * 64) + k;
                            const auto* weight = Wide ? decoded + b : levels[warp][row * 4 + b] + k;
                            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                            #pragma unroll
                            for (unsigned h = 0; h < 16; h += 8)
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                    : "r"(q[h]), "r"(r[h]), "r"(q[h+4]), "r"(r[h+4]),
                                      "r"(weight[h]), "r"(weight[h+4]));
                            auto* acc = sum[b] + 4 * t;
                            acc[0] = fmaf(float(d0), s0 * w.steps[a], acc[0]);
                            acc[1] = fmaf(float(d1), s1 * w.steps[a], acc[1]);
                            acc[2] = fmaf(float(d2), s0 * w.steps[c], acc[2]);
                            acc[3] = fmaf(float(d3), s1 * w.steps[c], acc[3]);
                        }
                    }
                }
                if constexpr (Wide) __syncwarp();
            }
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const float value = (sum[0][i] + sum[1][i]) + (sum[2][i] + sum[3][i]);
                if constexpr (W == 1) {
                    static_assert(Wide && M == 1);
                    const unsigned p = base + row + 8 * ((i / 2) % 2);
                    if (p < count)
                        w.out[std::size_t{first+p} * w.rows + col + 8 * (i / 4) + 2*k + i%2] = Epilogue::value(value, value);
                } else partial[warp][m][i][lane] = value;
            }
        }
        if constexpr (W == 1) continue;
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0; j < 8 / W; ++j) {
            const unsigned i = warp + j * W, p = base + row + 8 * ((i / 2) % (R / 8));
            if (p < count) {
                float v[M][W];
                #pragma unroll
                for (unsigned m = 0; m < M; ++m) {
                    #pragma unroll
                    for (unsigned u = 0; u < W; ++u) v[m][u] = partial[u][m][i][lane];
                    #pragma unroll
                    for (unsigned d = 1; d < W; d *= 2)
                        #pragma unroll
                        for (unsigned u = 0; u < W; u += 2*d) v[m][u] += v[m][u+d];
                }
                w.out[std::size_t{first+p} * w.rows + col + (Wide ? 8 * (i / 4) : 0) + 2*k + i%2] = Epilogue::value(v[0][0], v[M-1][0]);
            }
        }
        __syncthreads();
    }
#endif
}
}  // namespace strix::cuda::core::rot_lut325
