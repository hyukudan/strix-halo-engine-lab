#pragma once
// Host emulation of the CUDA shared trellis routed experts (trellis_experts.hpp numeric contract), bit for bit: the
// same FP32 operations in the same order. State extraction goes through the format's own reference reader
// (core/trellis_format.hpp), independent of the kernels' two-word lane window. Host code only (tests, tools).
#include "trellis_math.cuh"
#include "../../core/trellis_format.hpp"
#include "strix/moe/declared_exp.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::cuda::core::trellis_experts::reference {

struct Matrix {
    const std::uint8_t* tiles = nullptr;  // input-tile-major K-bit tiles
    unsigned bits = 2;
    const std::uint16_t* suh = nullptr;   // [in]
    const std::uint16_t* svh = nullptr;   // [out]
    unsigned in = 0, out = 0;
};

// FP32 values of the FP16 coefficients of tile (tile_k, tile_n): w[k][n], k and n in 0..15.
inline void decode_tile(const Matrix& m, unsigned tile_k, unsigned tile_n, float (&w)[16][16]) {
    using F = ::strix::core::trellis::Format;
    const std::uint8_t* ring = m.tiles + 4U * F::tile(tile_k, tile_n, m.out / 16U, static_cast<int>(m.bits));
    for (unsigned k = 0; k < 16U; ++k)
        for (unsigned n = 0; n < 16U; ++n)
            w[k][n] = trellis_ops::hf(trellis_ops::book(F::state_bytes(ring, static_cast<int>(m.bits), F::position(k, n))));
}

// 128-blocks of v through trellis_ops::hadamard (ascending strides, then the scale).
inline void hadamard_blocks(std::vector<float>& v) {
    for (std::size_t b = 0; b + 128U <= v.size(); b += 128U) trellis_ops::hadamard(v.data() + b);
}

// t = RN16(H128(RN16(RN32(x * suh)))), as FP16 bits.
inline std::vector<std::uint16_t> input(const float* x, const std::uint16_t* suh, unsigned n) {
    std::vector<float> v(n);
    for (unsigned k = 0; k < n; ++k) v[k] = trellis_ops::hf(trellis_ops::fh(x[k] * trellis_ops::hf(suh[k])));
    hadamard_blocks(v);
    std::vector<std::uint16_t> t(n);
    for (unsigned k = 0; k < n; ++k) t[k] = trellis_ops::fh(v[k]);
    return t;
}

// The finish's split sums acc[r][n] = (((0 + p_0) + p_1) + ...) of the lane-class partials, for every input row t[r]
// (each tile decoded once).
inline std::vector<std::vector<float>> split_sums(const Matrix& m, const std::vector<std::vector<std::uint16_t>>& t, unsigned splits) {
    const unsigned per = m.in / 16U / splits, rows = static_cast<unsigned>(t.size());
    std::vector<std::vector<float>> xs(rows, std::vector<float>(m.in)), acc(rows, std::vector<float>(m.out, 0.0F));
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < m.in; ++k) xs[r][k] = trellis_ops::hf(t[r][k]);
    std::vector<float> a(std::size_t{rows} * m.out * 4U);
    float w[16][16];
    for (unsigned s = 0; s < splits; ++s) {
        std::fill(a.begin(), a.end(), 0.0F);
        for (unsigned tk = s * per; tk < (s + 1U) * per; ++tk)
            for (unsigned tn = 0; tn < m.out / 16U; ++tn) {
                decode_tile(m, tk, tn, w);
                for (unsigned nn = 0; nn < 16U; ++nn)
                    for (unsigned c = 0; c < 4U; ++c)
                        for (const unsigned dk : {0U, 1U, 8U, 9U}) {
                            const unsigned kk = 2U * c + dk, k = tk * 16U + kk, n = tn * 16U + nn;
                            for (unsigned r = 0; r < rows; ++r) {
                                float& ac = a[(std::size_t{r} * m.out + n) * 4U + c];
                                const float p = w[kk][nn] * xs[r][k];  // exact: FP16 x FP16
                                ac = ac + p;
                            }
                        }
            }
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned n = 0; n < m.out; ++n) {
                const float* ac = &a[(std::size_t{r} * m.out + n) * 4U];
                const float lo = ac[0] + ac[1], hi = ac[2] + ac[3];
                acc[r][n] = acc[r][n] + (lo + hi);
            }
    }
    return acc;
}

// y = RN32(H128(acc) * svh).
inline std::vector<float> finish(std::vector<float> acc, const std::uint16_t* svh) {
    hadamard_blocks(acc);
    for (std::size_t n = 0; n < acc.size(); ++n) acc[n] = acc[n] * trellis_ops::hf(svh[n]);
    return acc;
}

// The raw (unweighted) down outputs of one expert (gate, up, down) for every row x[r] (hidden values each).
template<class Projection = decltype(&split_sums)>
inline std::vector<std::vector<float>> expert_rows(const Matrix& gate, const Matrix& up, const Matrix& down, const std::vector<const float*>& x,
                                                   float limit, unsigned gate_splits, unsigned down_splits,
                                                   Projection project = split_sums) {
    std::vector<std::vector<std::uint16_t>> tg, tu, td;
    for (const float* xr : x) {
        tg.push_back(input(xr, gate.suh, gate.in));
        tu.push_back(input(xr, up.suh, up.in));
    }
    const auto gs = project(gate, tg, gate_splits), us = project(up, tu, gate_splits);
    for (std::size_t r = 0; r < x.size(); ++r) {
        const auto g = finish(gs[r], gate.svh), u = finish(us[r], up.svh);
        std::vector<float> act(gate.out);
        for (unsigned n = 0; n < gate.out; ++n) act[n] = ::strix::moe::declared_math::swiglu_clamped(g[n], u[n], limit);
        td.push_back(input(act.data(), down.suh, down.in));
    }
    const auto ds = project(down, td, down_splits);
    std::vector<std::vector<float>> out;
    for (const auto& d : ds) out.push_back(finish(d, down.svh));
    return out;
}

}  // namespace strix::cuda::core::trellis_experts::reference
