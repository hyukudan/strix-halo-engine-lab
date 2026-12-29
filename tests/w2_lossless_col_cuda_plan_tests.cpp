#include <strix/moe/w2_lossless_col_cuda_plan.hpp>

#include <array>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main() {
    using namespace strix::moe;
    using R = W2CudaRoute;
    constexpr W2CudaRequest base{16, 96, 128, 1, 4, 8, 12, 16, true};
    auto q = base;
    for (unsigned t = 1; t <= 16; ++t) {
        q = base;
        q.slots = t;
        q.enable_vector = false;
        CHECK(plan_w2_lossless_col_cuda(q) == R::gather4);
        q.enable_vector = true;
        CHECK(plan_w2_lossless_col_cuda(q) ==
              (t > 8 ? R::gather4 : t == 1 ? R::vector : R::grouped_vector));
        q.ids = 0;
        CHECK(plan_w2_lossless_col_cuda(q) == (t > 8 ? R::gather4 : R::vector));
    }
    q.experts = 1;
    CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);
    q = base;
    q.weights = 6;
    CHECK(plan_w2_lossless_col_cuda(q) == R::gather2);
    q.weights = 5;
    CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);
    q = base;
    q.out = 68;
    CHECK(plan_w2_lossless_col_cuda(q) == R::gather4);
    q.out = 66;
    CHECK(plan_w2_lossless_col_cuda(q) == R::gather2);
    q.out = 65;
    CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);
    for (auto field : {&W2CudaRequest::experts, &W2CudaRequest::mid, &W2CudaRequest::out,
                       &W2CudaRequest::slots, &W2CudaRequest::weights, &W2CudaRequest::x,
                       &W2CudaRequest::y}) {
        q = base;
        q.*field = 0;
        CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);
    }
    for (auto field : {&W2CudaRequest::x, &W2CudaRequest::y, &W2CudaRequest::ids}) {
        q = base;
        ++(q.*field);
        CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);
    }
    q = base;
    q.mid = 33;
    CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);
    q = base;
    q.slots = 65536;
    CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);
    q = base;
    q.experts = SIZE_MAX;
    CHECK(plan_w2_lossless_col_cuda(q) == R::invalid);

    // Eight slots sharing an expert, one common column and eight private ones.
    std::array<std::uint32_t, 8> masks{};
    CHECK(w2_cuda_tile_reads(masks).saved() == 17 * 64);
    for (unsigned t = 0; t < masks.size(); ++t) {
        std::array<float, 32> x{};
        x[0] = -0.0F;
        x[t + 1] = std::numeric_limits<float>::denorm_min();
        x[31] = -1.25F;
        masks[t] = w2_activity(x);
        CHECK(masks[t] == (0x80000000U | (1U << (t + 1))));
    }
    const auto reads = w2_cuda_tile_reads(masks);
    CHECK(reads.skipped_path == 64 + 9 * 32);
    CHECK(reads.saved() == 23 * 32);
    masks.fill(UINT32_MAX);
    CHECK(w2_cuda_tile_reads(masks).saved() == 0);

    for (unsigned t = 1; t <= 16; ++t) {
        float dense = 0, sparse = 0;
        for (unsigned b = 0; b < 3; ++b) {
            std::array<float, 32> x{};
            for (unsigned j = 0; j < 32; ++j)
                x[j] = b == 1 || j % t ? -0.0F : static_cast<float>(j + b) / 7.0F;
            auto add = [&](float& sum, unsigned j) {
                const float weight = j % 3 ? -1.5F : 4.0F;
                const volatile float product = weight * x[j];
                sum += product;
            };
            for (unsigned j = 0; j < 32; ++j) add(dense, j);
            visit_w2_columns(w2_activity(x), [&](unsigned j) { add(sparse, j); });
            CHECK(std::bit_cast<std::uint32_t>(dense) == std::bit_cast<std::uint32_t>(sparse));
        }
    }
}
