#include "moe_core/half_sum.hpp"

#include <array>
#include <bit>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix::moe_core;
constexpr unsigned k = 6, rows = 7, offset = 2, slots = (rows + offset) * k;
constexpr float guard = -12345.0F;

void check(unsigned hidden) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr std::array values{0.0F, -0.0F, inf, -inf, std::numeric_limits<float>::quiet_NaN()};
    std::array<std::uint32_t, slots> order{};
    std::array<std::uint32_t, rows + offset> counts{};
    std::array<float, slots> weights{};
    std::vector<float> raw(slots * hidden);
    for (unsigned r = 0; r < rows; ++r) {
        counts[offset + r] = r;
        for (unsigned i = 0; i < k; ++i) {
            const unsigned slot = (offset + r) * k + (5 * i + r + 2) % k;
            order[(offset + r) * k + i] = slot;
            weights[slot] = 0.1F * static_cast<float>(slot + 1);
            for (unsigned o = 0; o < hidden; ++o) {
                raw[slot * hidden + o] = o < values.size() ? values[o]
                    : static_cast<float>(static_cast<int>((slot * 37 + o) % 101) - 50) / 7.0F;
            }
        }
    }

    const unsigned start = offset * hidden;
    std::array outputs{std::vector<float>(start + rows * hidden + 256, guard),
                       std::vector<float>(start + rows * hidden + 256, guard)};
    const auto grid = half_sum_dual_grid(hidden, rows);
    static_assert(half_sum_dual_threads == 256);
    if (grid.x != (hidden + 255) / 256 || grid.y != rows || grid.z != 2)
        throw std::runtime_error("incorrect grid");
    for (unsigned z = 0; z < grid.z; ++z) {
        for (unsigned r = 0; r < grid.y; ++r) {
            for (unsigned x = 0; x < grid.x; ++x) {
                blockIdx = {x, r, z};
                for (threadIdx.x = 0; threadIdx.x < half_sum_dual_threads; ++threadIdx.x)
                    half_sum_dual_kernel<>(raw.data(), weights.data(), order.data() + offset * k,
                                           counts.data() + offset, k, hidden,
                                           outputs[0].data() + start, outputs[1].data() + start);
            }
        }
        if (z == 0) {
            for (float value : outputs[1])
                if (value != guard) throw std::runtime_error("low plane wrote high output");
        }
    }
    for (unsigned z = 0; z < grid.z; ++z) {
        for (unsigned at = 0; at < outputs[z].size(); ++at) {
            float expected = guard;
            if (at >= start && at < start + rows * hidden) {
                const unsigned row = at / hidden;
                expected = 0.0F;
                for (unsigned i = 0; i < k; ++i) {
                    if ((i < counts[row]) != (z == 0)) continue;
                    const auto slot = order[row * k + i];
                    const float product = weights[slot] * raw[slot * hidden + at % hidden];
                    expected += product;
                }
            }
            if (std::bit_cast<std::uint32_t>(outputs[z][at]) != std::bit_cast<std::uint32_t>(expected)) {
                std::cerr << "hidden=" << hidden << " half=" << z << " index=" << at << '\n';
                throw std::runtime_error("half sum mismatch");
            }
        }
    }
}
}  // namespace

int main() {
    for (unsigned hidden : {17U, 256U, 257U, 5120U}) check(hidden);
    std::cout << "Dual half sum CPU parity passed\n";
}
