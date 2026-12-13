#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::cpu::detail {

// A transpose on load gives each vector lane one independent output. Reuse
// the same four input coefficients, preserving their ascending order.
template <class Ops, bool Ordered>
inline auto add_four(typename Ops::Vector sum, const float* w, std::size_t stride, const float* x) noexcept {
    const auto columns = Ops::columns(w, stride);
    const auto step = [](auto acc, auto weight, float input) {
        if constexpr (Ordered) return Ops::fma(weight, Ops::broadcast(input), acc);
        else return Ops::add(acc, Ops::mul(weight, Ops::broadcast(input)));
    };
    sum = step(sum, columns.a, x[0]);
    sum = step(sum, columns.b, x[1]);
    sum = step(sum, columns.c, x[2]);
    return step(sum, columns.d, x[3]);
}

template <class Ops>
inline auto last_column(const float* w, std::size_t stride) noexcept {
    float column[Ops::lanes];
    for (unsigned i = 0; i < Ops::lanes; ++i) column[i] = w[i * stride];
    return Ops::load(column);
}

// The 32 logical reduction lanes are independent of SIMD width. Each owns
// consecutive chunks of 16 at a spacing of 512, including a zero-padded tail.
template <class Ops>
void chunk16_tile(const float* weights, const float* input, std::uint32_t width, float* out) noexcept {
    typename Ops::Vector lanes[32]{};
    const auto count = static_cast<std::size_t>(width);
    for (std::size_t offset = 0; offset < count; offset += 16) {
        auto& lane = lanes[(offset / 16) % 32];
        const auto live = std::min<std::size_t>(16, count - offset);
        std::size_t j = 0;
        for (; j + 4 <= live; j += 4)
            lane = add_four<Ops, false>(lane, weights + offset + j, width, input + offset + j);
        for (; j < live; ++j) {
            const auto v = last_column<Ops>(weights + offset + j, width);
            lane = Ops::add(lane, Ops::mul(v, Ops::broadcast(input[offset + j])));
        }
        for (; j < 16; ++j) lane = Ops::add(lane, Ops::broadcast(0.0F));
    }
    for (unsigned d = 16; d; d >>= 1U)
        for (unsigned i = 0; i < d; ++i) lanes[i] = Ops::add(lanes[i], lanes[i + d]);
    Ops::store(out, lanes[0]);
}

template <class Ops>
void ordered_tile(const float* weights, const float* input, std::size_t width, float* out) noexcept {
    auto sum = Ops::broadcast(0.0F);
    std::size_t k = 0;
    for (; k + 4 <= width; k += 4)
        sum = add_four<Ops, true>(sum, weights + k, width, input + k);
    for (; k < width; ++k)
        sum = Ops::fma(last_column<Ops>(weights + k, width), Ops::broadcast(input[k]), sum);
    Ops::store(out, sum);
}

// Eight independent input positions, interleaved by K. Load each stripe
// once for the block of output rows. No horizontal reduction is involved.
template <class Ops, unsigned Outputs>
void ordered_batch(const float* weights, const float* inputs, std::size_t width, float* out) noexcept {
    static_assert(8 % Ops::lanes == 0);
    constexpr unsigned stripes = 8 / Ops::lanes;
    typename Ops::Vector sums[Outputs][stripes]{};
    for (std::size_t k = 0; k < width; ++k) {
        typename Ops::Vector x[stripes];
        for (unsigned j = 0; j < stripes; ++j) x[j] = Ops::load(inputs + k * 8 + j * Ops::lanes);
        for (unsigned o = 0; o < Outputs; ++o) {
            const auto w = Ops::broadcast(weights[o * width + k]);
            for (unsigned j = 0; j < stripes; ++j) sums[o][j] = Ops::fma(w, x[j], sums[o][j]);
        }
    }
    for (unsigned o = 0; o < Outputs; ++o)
        for (unsigned j = 0; j < stripes; ++j) Ops::store(out + o * 8 + j * Ops::lanes, sums[o][j]);
}

}  // namespace strix::cpu::detail
