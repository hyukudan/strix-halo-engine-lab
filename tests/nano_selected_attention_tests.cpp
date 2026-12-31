#include "strix/attn/selected_keys.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace {
constexpr unsigned n = 19, d = 256;
using Row = std::array<double, d>;
using Cache = std::array<Row, n>;

// Double precision reference for the gather and normalization contract.
Row attention(const Row &q, const Cache &k, const Cache &v, strix::attn::SelectedKeys keys) {
    Row out{};
    double sum = 0;
    for (unsigned j = 0; j < keys.size; ++j) {
        const unsigned i = keys.ids ? keys.ids[j] : j;
        const double p = std::exp(std::inner_product(q.begin(), q.end(), k.at(i).begin(), 0.0) / 16);
        sum += p;
        for (unsigned c = 0; c < d; ++c) out[c] += p * v.at(i)[c];
    }
    if (sum) for (double &x : out) x /= sum;
    return out;
}
} // namespace

int main() {
    Cache k{}, v{};
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned c = 0; c < d; ++c) {
            k[i][c] = double((i + c) % 7) / 8;
            v[i][c] = double((3 * i + c) % 23);
        }
    }
    std::array<unsigned, 4 * n> ids{};
    ids.fill(n); // poison padding
    std::iota(ids.begin(), ids.begin() + n, 0U);
    std::iota(ids.begin() + n, ids.begin() + n + 5, 0U);
    ids[3 * n] = 17;
    ids[3 * n + 1] = 2;
    const unsigned counts[] = {n, 5, 0, 2};
    for (unsigned h = 0; h < 16; ++h) {
        const Row &q = k[h];
        const auto selected = [&](unsigned t) {
            return attention(q, k, v, strix::attn::selected_keys(ids.data(), counts, t, n));
        };
        if (selected(0) != attention(q, k, v, {nullptr, n})) return 1;
        if (selected(1) != attention(q, k, v, {nullptr, 5})) return 2;
        if (selected(2) != Row{}) return 3;
        const unsigned sparse[] = {17, 2};
        if (selected(3) != attention(q, k, v, {sparse, 2})) return 4;
    }
    if (strix::attn::selected_keys(ids.data(), nullptr, 0, n).size != n) return 5;
    return 0;
}
