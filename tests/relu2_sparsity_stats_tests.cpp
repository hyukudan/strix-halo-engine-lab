#include "strix/moe/relu2_sparsity_stats.hpp"

#include <cstdio>
#include <limits>

namespace {
using namespace strix::moe;

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (false)

constexpr int check_patterns() {
    float x[800]{};
    auto s = relu2_sparsity_stats(x, 800, 5, 160, 5);
    CHECK(s.ok && s.elements == 800 && s.zero_elements == 800);
    CHECK(s.row_blocks == 25 && s.zero_row_blocks == 25);
    CHECK(s.union_blocks == 5 && s.nonzero_union_blocks == 0);
    CHECK(s.element_sparsity() == 1 && s.row_block_sparsity() == 1 && s.union_sparsity() == 1);
    auto b = estimate_relu2_w2_bytes(s, 17);
    CHECK(b.ok && b.dense_bytes == 85 && b.sparse_bytes == 0 && b.saved_bytes == 85);

    for (auto& v : x) v = 1;
    s = relu2_sparsity_stats(x, 800, 5, 160, 5);
    CHECK(s.ok && s.element_sparsity() == 0 && s.row_block_sparsity() == 0);
    CHECK(s.union_sparsity() == 0 && s.union_density() == 1);
    b = estimate_relu2_w2_bytes(s, 17, 1);
    CHECK(b.ok && b.sparse_bytes == 86 && b.saved_bytes == 0);

    // All rows use the same fifth of K.
    for (int i = 0; i < 800; ++i) x[i] = i % 160 < 32 ? 1.f : 0.f;
    s = relu2_sparsity_stats(x, 800, 5, 160, 5);
    CHECK(s.zero_elements == 640 && s.element_sparsity() == 0.8);
    CHECK(s.row_block_sparsity() == 0.8 && s.union_sparsity() == 0.8);
    CHECK(s.union_density() == 0.2 && s.nonzero_union_blocks == 1);
    b = estimate_relu2_w2_bytes(s, 17, 3);
    CHECK(b.ok && b.sparse_bytes == 20 && b.saved_bytes == 65);

    // Rotate the live block across rows. The union now covers all of K.
    for (int i = 0; i < 800; ++i) x[i] = i % 160 / 32 == i / 160 ? 1.f : 0.f;
    const auto row = relu2_sparsity_stats(x, 800, 5, 160);
    CHECK(row.union_blocks == 25 && row.nonzero_union_blocks == 5);
    CHECK(estimate_relu2_w2_bytes(row, 17).saved_bytes == 340);
    s = relu2_sparsity_stats(x, 800, 5, 160, 5);
    CHECK(s.row_block_sparsity() == 0.8 && s.union_density() == 1);
    CHECK(estimate_relu2_w2_bytes(s, 17).saved_bytes == 0);

    for (int i = 0; i < 800; ++i) x[i] = i % 5 == 0 ? 1.f : 0.f;
    s = relu2_sparsity_stats(x, 800, 5, 160, 5);
    CHECK(s.element_sparsity() == 0.8 && s.zero_row_blocks == 0);
    return 0;
}
static_assert(check_patterns() == 0);

int check_edges() {
    using F = std::numeric_limits<float>;
    float x[17 * 33]{};
    x[0] = -0.f;
    x[32] = F::quiet_NaN();
    x[15 * 33] = F::infinity();
    x[16 * 33 + 32] = -F::infinity();
    auto s = relu2_sparsity_stats(x, 561, 17, 33, 16);
    CHECK(s.ok && s.zero_elements == 558 && s.row_blocks == 34 && s.zero_row_blocks == 31);
    CHECK(s.union_blocks == 4 && s.nonzero_union_blocks == 3);
    CHECK(!relu2_sparsity_stats<float>(nullptr, 1, 1, 1).ok);
    CHECK(!relu2_sparsity_stats(x, 560, 17, 33).ok);
    CHECK(!relu2_sparsity_stats(x, 561, 0, 33).ok);
    CHECK(!relu2_sparsity_stats(x, 561, 17, 0).ok);
    CHECK(!relu2_sparsity_stats(x, 561, 17, 33, 0).ok);
    CHECK(!relu2_sparsity_stats(x, 561, 17, 33, 17).ok);
    CHECK(!relu2_sparsity_stats(x, SIZE_MAX, SIZE_MAX, 2).ok);
    CHECK(!relu2_sparsity_stats(x, SIZE_MAX, 1, SIZE_MAX).ok);
    CHECK(!estimate_relu2_w2_bytes({}, 17).ok);
    CHECK(!estimate_relu2_w2_bytes(s, 0).ok);
    CHECK(!estimate_relu2_w2_bytes(s, SIZE_MAX / 4 + 1).ok);
    CHECK(estimate_relu2_w2_bytes(s, SIZE_MAX / 4).ok);
    CHECK(!estimate_relu2_w2_bytes(s, 1, SIZE_MAX - 2).ok);
    const auto b = estimate_relu2_w2_bytes(s, 1, SIZE_MAX - 3);
    CHECK(b.ok && b.sparse_bytes == SIZE_MAX && b.saved_bytes == 0);
    s.nonzero_union_blocks = 5;
    CHECK(!estimate_relu2_w2_bytes(s, 1).ok);
    return 0;
}
}  // namespace

int main() {
    int line = check_patterns();
    if (!line) line = check_edges();
    if (line) {
        std::printf("FAIL at line %d\n", line);
        return 1;
    }
    std::puts("relu2_sparsity_stats_tests PASS");
    return 0;
}
