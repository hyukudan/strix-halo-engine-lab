#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::core {

// Host arithmetic contract for finite, already mixed rows under round-to-nearest-even.
// Disjoint buffers. All vocabulary tiles reuse Q[row, K] and scales[row, K/64].
// No normalized row scratch. The 256 float4 lanes follow the head reduction tree.
[[nodiscard]] inline bool norm_q8_1_pack(std::span<const float> input, std::span<const float> gain,
                                        float epsilon, std::span<std::int8_t> q, std::span<float> scales) {
    const auto width = gain.size();
    if (!width || width % 64 || input.empty() || input.size() % width ||
        q.size() != input.size() || scales.size() != input.size() / 64 ||
        !(epsilon > 0.0f) || !std::isfinite(epsilon))
        return false;

    for (std::size_t row = 0; row < input.size(); row += width) {
        std::array<float, 256> sums{};
        for (std::size_t i = 0; i < width; ++i) {
            float& sum = sums[(i / 4) % sums.size()];
            const float x = input[row + i];
            sum = std::fma(x, x, sum);
        }
        // Only lane zero survives each descending XOR shuffle.
        const auto reduce = [&](std::size_t base, std::size_t count) {
            for (auto step = count / 2; step; step /= 2)
                for (std::size_t i = 0; i < step; ++i)
                    sums[base + i] += sums[base + i + step];
            return sums[base];
        };
        for (std::size_t warp = 0; warp < 8; ++warp)
            sums[warp] = reduce(32 * warp, 32);
        const float inv = 1.0f / std::sqrt(reduce(0, 8) / static_cast<float>(width) + epsilon);

        for (std::size_t base = 0; base < width; base += 64) {
            std::array<float, 64> group;
            float peak = 0.0f;
            for (std::size_t j = 0; j < group.size(); ++j) {
                group[j] = input[row + base + j] * gain[base + j] * inv;
                if (!std::isfinite(group[j])) return false;
                peak = std::max(peak, std::abs(group[j]));
            }
            scales[(row + base) / 64] = peak * (1.0f / 127.0f);
            const float factor = peak > 0.0f ? 127.0f / peak : 0.0f;
            for (std::size_t j = 0; j < group.size(); ++j) {
                // A tiny nonzero peak can overflow the reciprocal even for finite ratios.
                const float v = std::isfinite(factor) ? group[j] * factor : (group[j] / peak) * 127.0f;
                q[row + base + j] = static_cast<std::int8_t>(std::nearbyint(std::clamp(v, -127.0f, 127.0f)));
            }
        }
    }
    return true;
}

} // namespace strix::core
