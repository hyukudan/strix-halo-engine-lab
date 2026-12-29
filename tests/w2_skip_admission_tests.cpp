#include <strix/moe/w2_skip_admission.hpp>

#include <array>
#include <cstdio>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failure at %d\n", __LINE__); return 1; } } while (false)

int main() {
    using namespace strix::moe;
    std::array<float, 64> x{};
    auto measure = [&](std::size_t t) {
        return relu2_sparsity_stats(x.data(), x.size(), 2, 32, t);
    };
    x[0] = -0.0f;
    CHECK(w2_skip_admission(measure(1), 1, 0.1).skip);
    for (unsigned i = 0; i < 16; ++i) {
        x[i] = 1;
        x[48 + i] = 1;
    }
    const auto single = measure(1);
    CHECK(single.element_sparsity() == 0.5 && single.union_density() == 1);
    CHECK(w2_skip_admission(single, 1, 0.7).skip);
    CHECK(!w2_skip_admission(measure(2), 2, 0.7, true).skip);
    CHECK(!w2_skip_admission(single, 2, 0.7).ok);
    const double ratio = 18.0 / 34;
    CHECK(!w2_skip_admission(single, 1, ratio * 1.01).skip);
    CHECK(w2_skip_admission(single, 1, ratio * 0.99, true).skip);
    CHECK(!w2_skip_admission(single, 1, ratio * 0.9, true).skip);
    CHECK(!w2_skip_admission(single, 1, ratio, false, 0).skip);
    for (double bad : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()})
        CHECK(!w2_skip_admission(single, 1, bad, true).ok);
    CHECK(!w2_skip_admission(single, 1, 1, true, 1).ok);
    CHECK(!measure(0).ok && !measure(17).ok);
    CHECK(!relu2_sparsity_stats(x.data(), 63, 2, 32).ok);
    CHECK(!relu2_sparsity_stats(x.data(), SIZE_MAX, SIZE_MAX, 2).ok);

    std::array<float, 99> tail{};
    tail[31] = std::numeric_limits<float>::denorm_min();
    tail[64] = std::numeric_limits<float>::quiet_NaN();
    tail[98] = std::numeric_limits<float>::infinity();
    const auto s = relu2_sparsity_stats(tail.data(), tail.size(), 3, 33, 2);
    CHECK(s.zero_elements == 96 && s.zero_row_blocks == 3);
    CHECK(s.union_blocks == 4 && s.nonzero_union_blocks == 2 && s.nonzero_union_columns == 2);
    CHECK(w2_skip_admission(s, 2, 1).read_fraction == 6.0 / 136);
    CHECK(estimate_relu2_w2_bytes(s, 17, 1).saved_bytes == 33);
    CHECK(!estimate_relu2_w2_bytes(s, SIZE_MAX).ok);
    CHECK(!estimate_relu2_w2_bytes(s, 17, SIZE_MAX).ok);
}
