#include <strix/moe/w2_lossless_col.hpp>
#include <strix/moe/w2_nz_list.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix::moe;

// Nano routed expert, between latent projections. M slots share one expert.
constexpr unsigned mid = 4096, width = 768, groups = mid / 32;

W2S2Storage weights() {
    const W2LosslessColLayout col(1, mid, width);
    std::vector<std::uint8_t> data(col.total_bytes);
    std::mt19937 rng(113);
    for (auto& b : data) b = static_cast<std::uint8_t>(rng());
    for (unsigned g = 0; g < groups; ++g)
        for (unsigned d = 0; d < width; ++d)
            data[col.scales_column(0, g) + d] =
                static_cast<std::uint8_t>(122 + (g + d) % (d % 8 ? 4 : 9));
    auto packed = pack_s2(col, data);
    if (packed.layout.exceptions != width / 8 || unpack_s2(col, packed) != data)
        throw std::runtime_error("mixed S2 fixture failed");
    return packed;
}

struct Result {
    std::vector<float> y;
    unsigned visits = 0, live = 0;
};

template<bool List>
Result scan(const W2S2Storage& w, const std::vector<float>& x, unsigned m, NzView nz) {
    Result result{std::vector<float>(m * width)};
    const auto* scales = w.bytes.data() + w.layout.base_offset;
    for (unsigned t = 0; t < m; ++t) {
        auto cursor = W2NzCursor::begin<List>(nz, t, mid);
        for (unsigned k = 0; k < mid; k += 32) {
            unsigned bits = List ? cursor.mask(k) : ~0U;
            while (bits) {
                const unsigned j = k + static_cast<unsigned>(std::countr_zero(bits));
                bits &= bits - 1;
                ++result.visits;
                const float a = x[t * mid + j];
                if (a == 0) continue;
                ++result.live;
                const auto* codes = w.bytes.data() + w.layout.col.codes_column(0, j);
                for (unsigned d = 0; d < width; ++d) {
                    const auto code = static_cast<std::uint8_t>((codes[d / 2] >> (4 * (d % 2))) & 15U);
                    const auto s = w2_scale<true>(scales, 1, groups, width, 0, k / 32, d);
                    const float weight = e2m1_nibble_to_fp32(code) * e8m0_to_fp32(s);
                    result.y[t * width + d] += weight * a;
                }
            }
        }
    }
    return result;
}

// Logical read payload per slot: builder ballots and map, cursor map and
// count, one uint16 per consumed index and one float per visited column.
// Excludes writes, cache effects, repeated probes and identical W2 reads.
constexpr unsigned overhead = groups * 4 + 4 + 4 + 2;
constexpr unsigned full_bytes = mid * 4;
constexpr unsigned dense_at = (full_bytes - overhead + 5) / 6;

void run(const W2S2Storage& w, unsigned m, unsigned pct) {
    std::mt19937 rng(3400 + m * 101 + pct);
    const unsigned n = (mid * pct + 50) / 100;
    std::vector<float> x(m * mid);
    std::vector<unsigned> order(mid), map(m, 0);
    std::iota(order.begin(), order.end(), 0U);
    std::vector<std::uint32_t> masks(m * groups);
    std::vector<bool> active(mid);
    for (unsigned t = 0; t < m; ++t) {
        std::shuffle(order.begin(), order.end(), rng);
        for (unsigned i = 0; i < n; ++i) {
            const unsigned j = order[i];
            const float a = static_cast<float>(1 + rng() % 4096) / 1024.0F;
            x[t * mid + j] = a * a;
            masks[t * groups + j / 32] |= 1U << (j % 32);
            active[j] = true;
        }
    }
    const auto u = static_cast<unsigned>(std::count(active.begin(), active.end(), true));
    std::vector<std::uint16_t> idx(mid);
    std::uint16_t count = 0;
    const auto nz = build_nz_union_list({masks.data(), map.data(), m, 1, mid, idx.data(), &count, mid});
    const auto full = scan<false>(w, x, m, {});
    const auto list = scan<true>(w, x, m, nz);
    if (count != u || full.visits != m * mid || list.visits != m * u ||
        full.live != m * n || list.live != full.live ||
        std::memcmp(full.y.data(), list.y.data(), full.y.size() * sizeof(float)) != 0) {
        std::cerr << "M=" << m << " W1%=" << pct << '\n';
        throw std::runtime_error("union, visit count or FP32 bits differ");
    }
    const unsigned bytes = m * overhead + list.visits * 4 + (u == mid ? 0 : m * u * 2);
    std::cout << m << ' ' << pct << ' ' << 100.0 * u / mid << ' ' << full.visits << ' '
              << list.visits << ' ' << list.live << ' ' << m * full_bytes << ' ' << bytes
              << (u == mid ? " fallback" : bytes < m * full_bytes ? " list" : " full") << '\n';
}
} // namespace

int main() {
    const auto w = weights();
    std::cout << "CPU synthetic S2, logical activation + metadata read bytes\n"
              << "M W1% union% full_visits nz_visits W2_live full_B nz_B choice\n";
    for (unsigned m : {1U, 4U, 8U, 16U, 32U})
        for (unsigned pct : {5U, 15U, 30U, 50U, 80U, 100U})
            run(w, m, pct);
    std::cout << "Bitwise PASS. First full-scan union count dense_at=" << dense_at
              << " (" << 100.0 * dense_at / mid << "%), logical reads only\n";
}
