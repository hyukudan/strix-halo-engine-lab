#pragma once

// Included after the shared A8 walk. Each warp decodes four adjacent
// reduction buckets for eight output columns. The buckets stay separate
// through the FP32 FMA chain, exactly as in the lane-wise integer walk.
namespace strix::cuda::core::rot_lut325 {

template<class Ops, class Epilogue, unsigned L>
__global__ void imma_walk(::strix::core::rot_lut325::device::WalkA8 w) {
#if __CUDA_ARCH__ >= 800
    // Wait before any early return if this walk is dispatched with PDL.
    Ops::pdl_wait();
    namespace pair = ::strix::core::rot_lut325;
    using F = typename Ops::Format;
    constexpr unsigned M = Epilogue::kMatrices, W = L / 4;
    const unsigned group = blockIdx.y;
    if (group >= *w.pairs.count) return;
    const unsigned first = w.pairs.begins[group], count = w.pairs.begins[group + 1] - first;
    const unsigned expert = w.pairs.experts[group];
    if (count < Ops::kWidePairs || expert >= w.experts) return;

    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = lane / 4, k = lane % 4, col = blockIdx.x * 8;
    // Transpose packed weight lanes to the K words of the B fragment.
    // The odd stride distributes simultaneous word accesses across banks.
    __shared__ unsigned levels[W][32][17];
    __shared__ float scales[W][32];
    __shared__ float partial[W][M][8][32];
    for (unsigned base = blockIdx.z * 32; base < count; base += gridDim.z * 32) {
        unsigned input[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned p = first + base + (base + row + i * 8 < count ? row + i * 8 : 0);
            input[i] = w.pairs.rows ? w.pairs.rows[p] : (w.pairs.pair_inputs ? p : 0U);
        }
        float sum[M][4][8]{};
        for (unsigned step = 0; step < w.ksteps; ++step) {
            const unsigned g = step * L + warp * 4;
            const unsigned panel = (col + row) * L / 32;
            const auto offset = ((std::size_t{expert} * w.panels + panel) * w.ksteps + step) * F::kTileBytes;
            #pragma unroll
            for (unsigned m = 0; m < M; ++m) {
                const auto words = F::load(w.tiles[m] + offset, (row * L + warp * 4 + k) % 32);
                unsigned decoded[16];
                F::template levels<Ops>(words, decoded);
                __syncwarp();
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j) levels[warp][lane][j] = decoded[j];
                scales[warp][lane] = Ops::widen(pair::half_bits(words.f)) * pair::kUnit;
                __syncwarp();
                #pragma unroll
                for (unsigned b = 0; b < 4; ++b) {
                    const auto* weight = levels[warp][row * 4 + b];
                    const float s0 = scales[warp][8 * k + b], s1 = scales[warp][8 * k + 4 + b];
                    #pragma unroll
                    for (unsigned t = 0; t < 2; ++t) {
                        const auto a = std::size_t{input[t * 2]} * w.groups + g + b;
                        const auto c = std::size_t{input[t * 2 + 1]} * w.groups + g + b;
                        const auto* q = reinterpret_cast<const unsigned*>(w.codes + a * 64) + k;
                        const auto* r = reinterpret_cast<const unsigned*>(w.codes + c * 64) + k;
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        #pragma unroll
                        for (unsigned h = 0; h < 16; h += 8)
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                : "r"(q[h]), "r"(r[h]), "r"(q[h+4]), "r"(r[h+4]),
                                  "r"(weight[k+h]), "r"(weight[k+h+4]));
                        auto* acc = sum[m][b] + 4 * t;
                        acc[0] = fmaf(float(d0), s0 * w.steps[a], acc[0]);
                        acc[1] = fmaf(float(d1), s1 * w.steps[a], acc[1]);
                        acc[2] = fmaf(float(d2), s0 * w.steps[c], acc[2]);
                        acc[3] = fmaf(float(d3), s1 * w.steps[c], acc[3]);
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned m = 0; m < M; ++m)
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                partial[warp][m][i][lane] = (sum[m][0][i] + sum[m][1][i]) + (sum[m][2][i] + sum[m][3][i]);
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0; j < 8 / W; ++j) {
            const unsigned i = warp + j * W, p = base + row + 8 * (i / 2);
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
                w.out[std::size_t{first+p} * w.rows + col + 2*k + i%2] = Epilogue::value(v[0][0], v[M-1][0]);
            }
        }
        __syncthreads();
    }
#endif
}
}  // namespace strix::cuda::core::rot_lut325
