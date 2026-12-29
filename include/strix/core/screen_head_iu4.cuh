#pragma once
#include "strix/numeric/f16_bits.hpp"
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SCREEN_HD __host__ __device__
#else
#define STRIX_SCREEN_HD
#endif

namespace strix::core::screen_head_iu4 {
inline constexpr unsigned width = 3072, prefix = 2048, tail = width - prefix, max_rows = 8;

// G64 SoA. Both planes are row-major. Nibbles are signed, low first.
template<unsigned Width>
struct MatrixFor {
    static_assert(Width == 3072 || Width == 5632);
    const std::uint8_t *codes;
    const std::uint16_t *scales;

    STRIX_SCREEN_HD double operator()(std::size_t i) const {
        const int q = (codes[i / 2] >> (4 * (i % 2))) & 15;
        return double(q < 8 ? q : q - 16) * numeric::f16_bits::f16_bits_to_f32(scales[i / 64]);
    }

    STRIX_SCREEN_HD double score(unsigned id, const float *x) const {
        double sum = 0;
        for (unsigned j = 0; j < Width; ++j)
            sum += (*this)(std::size_t(id) * Width + j) * x[j];
        return sum;
    }
};
using Matrix = MatrixFor<width>;

template<unsigned N>
struct Plane {
    std::uint32_t bits[N / 32];
};
struct Stats {
    double mean, norm, residual;
};

template<unsigned N>
struct Query {
    Plane<N> signs;
    Stats stats;
};

// H2 applied to both operands doubles the dot product. Divide by two
// after projection. Error follows from (w-w_hat).x + w_hat.(x-x_hat).
STRIX_SCREEN_HD inline double estimate(int correlation, Stats w, Stats x) {
    return 0.5 * correlation * w.mean * x.mean;
}

STRIX_SCREEN_HD inline double upper(int correlation, Stats w, Stats x) {
    // The mean-magnitude projection has norm <= ||w||. With finite float inputs and FP16
    // scales all nonzero products fit in normal binary64. 1e-9 covers
    // rotation, residual/norm and dot rounding (each sum <=5632 terms,
    // gamma_5632 < 7e-13). Requires IEEE arithmetic without fast math.
    const double product = w.norm * x.norm;
    const double projected = estimate(correlation, w, x) +
                             0.5 * (w.residual * x.norm + w.norm * x.residual);
    // The residual expansion can exceed even the unprojected Cauchy bound.
    return (projected < 0.5 * product ? projected : 0.5 * product) + 1e-9 * product;
}

template<unsigned N>
STRIX_SCREEN_HD inline void correlate(const Plane<N> &w, const Query<N> *queries,
                                      unsigned rows, int *out) {
    for (unsigned t = 0; t < rows; ++t) out[t] = int(N);
    for (unsigned j = 0; j < N / 32; ++j) {
        const auto word = w.bits[j];
        for (unsigned t = 0; t < rows; ++t) {
            const auto diff = word ^ queries[t].signs.bits[j];
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            out[t] -= 2 * __popc(diff);
#else
            auto v = diff;
            while (v) {
                v &= v - 1;
                out[t] -= 2;
            }
#endif
        }
    }
}

// One prefix call per vocabulary row, then one refinement per surviving
// (token, query) pair. Keep the prefix bound separately for refinement.
struct Entry {
    unsigned id;
    double rank, bound, prefix_bound;
};

template<unsigned Tail>
STRIX_SCREEN_HD inline void screen_prefix(unsigned id, const Plane<prefix> &plane,
                                         Stats weight, double tail_norm,
                                         const Query<prefix> *p, const Query<Tail> *q,
                                         unsigned rows, Entry *out) {
    int dots[max_rows];
    correlate(plane, p, rows, dots);
    for (unsigned t = 0; t < rows; ++t) {
        const double bound = upper(dots[t], weight, p[t].stats);
        out[t] = {id, estimate(dots[t], weight, p[t].stats),
                  bound + 0.500000001 * tail_norm * q[t].stats.norm, bound};
    }
}

template<unsigned Tail>
STRIX_SCREEN_HD inline void refine(Entry &e, const Plane<Tail> &plane,
                                   Stats weight, const Query<Tail> &q) {
    int dot;
    correlate(plane, &q, 1, &dot);
    e.rank += estimate(dot, weight, q.stats);
    e.bound = e.prefix_bound + upper(dot, weight, q.stats);
}

STRIX_SCREEN_HD inline bool needs_scan(bool greedy, double best, double second,
                                       double excluded, double margin) {
    return !greedy || best - (second > excluded ? second : excluded) <= margin;
}
} // namespace strix::core::screen_head_iu4
#undef STRIX_SCREEN_HD
