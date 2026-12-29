#include "strix/moe/w2_reuse_budget.hpp"

#include <cstdio>

namespace {
using namespace strix::moe;
using U = std::uint64_t;

constexpr bool near(double a, double b) {
    return a >= b * (1 - 1e-12) && a <= b * (1 + 1e-12);
}

constexpr bool nano(U c, unsigned zeros, double rate) {
    // All tokens select the same ten experts. EP splits these evenly.
    const U handoff = c * 768 * 2; // One BF16 vector per token, illustrative link.
    const auto single = w2_reuse_budget({768, 4096, c * 10, 10, zeros, rate});
    const auto ep = w2_reuse_budget({768, 4096, c * 5, 5, zeros, rate, handoff, 4});
    const auto tp = w2_reuse_budget({768, 2048, c * 10, 10, zeros, rate, handoff * 2, 4});
    const auto expected = zeros ? W2Dispatch::sparse_union_gather :
        (c >= 16 ? W2Dispatch::dense_gemm : W2Dispatch::grouped_single_read);
    const U live = zeros == 95 ? 205 : zeros == 80 ? 820 : 4096;
    const U read = 10 * (live * 384 + 98304);
    const U tp_read = 10 * (((live + 1) / 2) * 384 + 49152);
    const double logical = static_cast<double>(16711680 * c);
    const double wire = static_cast<double>(handoff) / 4;
    return single.valid && ep.valid && tp.valid &&
        single.dispatch == expected && ep.dispatch == expected && tp.dispatch == expected &&
        single.logical_weight_bytes == 15728640 * c &&
        single.logical_scale_bytes == 983040 * c && single.logical_bytes == 16711680 * c &&
        single.read_weight_bytes == live * 3840 && single.read_scale_bytes == 983040 &&
        single.read_bytes == read && single.total_bytes == read &&
        near(single.transfer_ns, static_cast<double>(read) / rate) &&
        near(single.effective_reuse, logical / static_cast<double>(read)) &&
        ep.logical_bytes * 2 == single.logical_bytes && tp.logical_bytes == ep.logical_bytes &&
        ep.read_bytes == read / 2 && tp.read_bytes == tp_read &&
        ep.total_bytes == read / 2 + handoff && tp.total_bytes == tp_read + handoff * 2 &&
        near(ep.transfer_ns, static_cast<double>(read / 2) / rate + wire) &&
        near(tp.transfer_ns, static_cast<double>(tp_read) / rate + 2 * wire) &&
        near(ep.effective_reuse, logical / (2 * rate * ep.transfer_ns)) &&
        near(tp.effective_reuse, logical / (2 * rate * tp.transfer_ns)) &&
        tp.effective_reuse < ep.effective_reuse;
}

constexpr bool boundaries() {
    constexpr U n = UINT64_MAX / 34;
    const auto big = w2_reuse_budget({2, 32, n, n, 0, 256, UINT64_MAX - n * 34, 4});
    const auto empty = w2_reuse_budget({768, 4096, 10, 10, 100, 256});
    const auto tail = w2_reuse_budget({768, 4096, 10, 10, 99, 256});
    const auto skew = w2_reuse_budget({768, 4096, 31, 2, 80, 256, 0, 0, 81});
    return big.valid && big.total_bytes == UINT64_MAX &&
        !w2_reuse_budget({2, 32, n + 1, 1, 0, 256}).valid &&
        !w2_reuse_budget({UINT64_MAX - 1, 32, 1, 1, 0, 256}).valid &&
        !w2_reuse_budget({2, UINT64_MAX - 31, 1, 1, 95, 256}).valid &&
        !w2_reuse_budget({2, 32, 1, 1, 0, 256, UINT64_MAX, 4}).valid &&
        !w2_reuse_budget({0, 32, 1, 1, 0, 256}).valid &&
        !w2_reuse_budget({3, 32, 1, 1, 0, 256}).valid &&
        !w2_reuse_budget({2, 33, 1, 1, 0, 256}).valid &&
        !w2_reuse_budget({2, 0, 1, 1, 0, 256}).valid &&
        !w2_reuse_budget({2, 32, 1, 0, 0, 256}).valid &&
        !w2_reuse_budget({2, 32, 1, 2, 0, 256}).valid &&
        !w2_reuse_budget({2, 32, 1, 1, 101, 256}).valid &&
        !w2_reuse_budget({2, 32, 1, 1, 0, 0}).valid &&
        !w2_reuse_budget({2, 32, 1, 1, 0, 256, 1}).valid &&
        empty.valid && !empty.read_bytes && empty.effective_reuse == 0 &&
        tail.valid && tail.read_scale_bytes == 41 * 7680 &&
        skew.valid && skew.dispatch == W2Dispatch::grouped_single_read &&
        near(skew.effective_reuse, 15.5);
}
static_assert(boundaries());
static_assert(nano(64, 95, 256));
}

int main() {
    constexpr U cohorts[] = {1, 8, 16, 32, 64};
    constexpr unsigned sparsities[] = {0, 80, 95};
    constexpr double rates[] = {1790, 256};
    for (auto c : cohorts)
        for (auto zeros : sparsities)
            for (auto rate : rates)
                if (!nano(c, zeros, rate)) {
                    std::printf("FAIL C=%llu zeros=%u rate=%.0f\n", c, zeros, rate);
                    return 1;
                }
    std::puts("PASS: 90 rank budgets and compile-time boundary checks");
}
