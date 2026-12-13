#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>

namespace strix::cpu {

// One head of the serial gated delta rule, in the key-ascending order of
// tests/gdn_chunk/gdn_ref.hpp. Q and K are already normalized, Q is scaled,
// and state is key-major. Compile with contraction disabled for these bits.
inline void gdn_reference(std::span<const float> q, std::span<const float> k, std::span<const float> v,
                          float log_decay, float beta, std::span<float> state, std::span<float> output) {
    if (q.empty() || v.empty() || k.size() != q.size() || output.size() != v.size() ||
        state.size() % v.size() != 0 || state.size() / v.size() != k.size())
        throw std::invalid_argument("invalid CPU gated delta rule shape");

    const float decay = std::exp(log_decay);
    // Group independent value channels so both key scans read contiguous
    // state vectors. Every channel still has its original dependent chain.
    const auto block = [&]<std::size_t N>(std::size_t first) {
        std::array<float, N> prediction{}, delta{}, result{};
        for (std::size_t key = 0; key < k.size(); ++key) {
            float* values = state.data() + key * v.size() + first;
            for (std::size_t j = 0; j < N; ++j) {
                values[j] *= decay;
                prediction[j] += values[j] * k[key];
            }
        }
        for (std::size_t j = 0; j < N; ++j) delta[j] = (v[first + j] - prediction[j]) * beta;
        for (std::size_t key = 0; key < k.size(); ++key) {
            float* values = state.data() + key * v.size() + first;
            for (std::size_t j = 0; j < N; ++j) {
                values[j] += k[key] * delta[j];
                result[j] += values[j] * q[key];
            }
        }
        for (std::size_t j = 0; j < N; ++j) output[first + j] = result[j];
    };
    const auto overlaps = [](std::span<const float> a, std::span<const float> b) {
        const std::less<const float*> less;
        return less(a.data(), b.data() + b.size()) && less(b.data(), a.data() + a.size());
    };
    std::size_t first = 0;
    if (!overlaps(state, q) && !overlaps(state, k) && !overlaps(state, v) && !overlaps(state, output) &&
        !overlaps(output, q) && !overlaps(output, k) && (v.data() == output.data() || !overlaps(output, v))) {
        for (; first + 16 <= v.size(); first += 16) block.template operator()<16>(first);
        for (; first + 4 <= v.size(); first += 4) block.template operator()<4>(first);
    }
    for (; first < v.size(); ++first) block.template operator()<1>(first);
}

}  // namespace strix::cpu
