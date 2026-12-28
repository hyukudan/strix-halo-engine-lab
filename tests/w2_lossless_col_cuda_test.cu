#include <strix/moe/w2_lossless_col_cuda.cuh>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
T* upload(const std::vector<T>& src) {
    T* p = nullptr;
    check(cudaMalloc(&p, src.size() * sizeof(T)));
    check(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

void run(std::size_t out, int sparsity, bool mapped) {
    using namespace strix::moe;
    constexpr std::size_t mid = 320;
    const W2LosslessColLayout layout(3, mid, out);
    std::mt19937 rng(12345);
    std::vector<std::uint8_t> src(layout.total_bytes);
    for (auto& b : src) b = static_cast<std::uint8_t>(rng());
    for (auto i = layout.codes_bytes; i < src.size(); ++i)
        src[i] = static_cast<std::uint8_t>(119 + rng() % 17);
    // Exercise subnormal scales across all blocks of the first row.
    std::fill_n(src.begin() + layout.codes_bytes, layout.soa.blocks_per_row, 0);
    const auto weights = transpose_w2_lossless_col(layout, src);
    const std::vector<int> ids = mapped ? std::vector<int>{2, 0, 2, -1, 3, 1}
                                        : std::vector<int>{0, 1, 2};
    std::vector<float> x(ids.size() * mid, -0.0F);
    std::vector<float> expected(ids.size() * out);
    for (std::size_t slot = 0; slot < ids.size(); ++slot) {
        auto row = std::span<float>(x).subspan(slot * mid, mid);
        const auto count = mid * static_cast<unsigned>(100 - sparsity) / 100;
        for (std::size_t i = 0; i < count; ++i) {
            const float a = 1.0F + static_cast<float>(rng() & 0x7fffffU) * 0x1p-23F;
            row[i] = rng() & 1U ? a : -a;
        }
        // Leave an empty interior scale block in the sparse case.
        std::shuffle(row.begin(), row.end() - (sparsity == 80 ? 32 : 0), rng);
        if (sparsity == 80) std::swap_ranges(row.begin() + 96, row.begin() + 128, row.end() - 32);
        if (ids[slot] < 0 || ids[slot] >= 3) continue;
        const auto ref = sparse_w2_lossless_col_dot(layout, weights, static_cast<std::size_t>(ids[slot]), row);
        std::copy(ref.begin(), ref.end(), expected.begin() + slot * out);
    }
    auto* w = upload(weights);
    auto* a = upload(x);
    auto* indices = mapped ? upload(ids) : nullptr;
    std::vector<float> actual(expected.size(), -1.0F);
    auto* y = upload(actual);
    check(launch_sparse_w2_lossless_col_dot(layout, w, a, y, ids.size(), indices));
    check(cudaMemcpy(actual.data(), y, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(y));
    if (indices) check(cudaFree(indices));
    check(cudaFree(a));
    check(cudaFree(w));
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto got = std::bit_cast<unsigned>(actual[i]);
        const auto want = std::bit_cast<unsigned>(expected[i]);
        if (got != want) {
            std::fprintf(stderr, "out=%zu sparse=%d%% mapped=%d slot=%zu r=%zu got=%08x want=%08x\n",
                         out, sparsity, mapped, i / out, i % out, got, want);
            std::exit(1);
        }
    }
    std::printf("PASS out=%zu sparse=%d%% mapped=%d\n", out, sparsity, mapped);
}
} // namespace

int main() {
    for (const auto out : {516U, 518U})
        for (const int sparsity : {0, 80, 100})
            for (const bool mapped : {false, true}) run(out, sparsity, mapped);
}
