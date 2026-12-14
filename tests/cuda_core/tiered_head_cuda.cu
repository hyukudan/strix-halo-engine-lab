#include "../core/tiered_head_device.hpp"
#include "cuda/core/head_screened.cuh"
#include "strix/cuda_core/dense.hpp"

namespace tiered_head_test {

// Compare with the production dense FP32 kernels, including device tanhf.
// The first query has a separated maximum, the last is a vocabulary-wide tie.
void dense_identity(rt::Stream stream, Format format, float cap) {
    namespace cc = strix::cuda_core;
    constexpr unsigned width = 512, lanes = 16;
    const unsigned rows = cap > 0.0F ? 152064U : 4112U;
    const th::Shape shape{rows, width, format, th::native_bytes(format, width),
                          format == Format::bf16 ? th::bf16_order : Order::q8_block, cap};
    std::mt19937 rng(375U);
    auto weights = random_weights(shape, rng);
    std::vector<float> x(lanes * width);
    std::normal_distribution<float> gaussian;
    for (auto& v : x) v = gaussian(rng);
    std::fill_n(x.data() + (lanes - 1U) * width, width, 0.0F);
    if (format == Format::bf16) {
        std::fill_n(x.data(), width, 0.0F);
        x[0] = 1.0F;
        // All other logits and their bounds remain below this token.
        set(weights, width, rows - 1U, 0U, 128.0F);
    }
    Case c(stream, shape, weights, {true, 512, 128});
    c.upload(x);
    rt::Buffer<float> y(rows * lanes);
    if (cap > 0) {
        rt::check(cc::dense_bf16_fp32_softcap_rows(reinterpret_cast<const std::uint16_t*>(c.native.data()),
                  c.input.data(), y.data(), width, rows, lanes, rows, cap, stream), "full softcap");
    } else {
        const cc::DenseWeight weight{c.native.data(), format, rows, width};
        rt::check(cc::dense_rows(weight, c.input.data(), y.data(), lanes, nullptr, stream, cc::DenseArith::fp32),
                  "full dense rows");
    }
    const auto full = readback(y.data(), lanes * rows, stream);
    auto a = c.resident->launch(c.input.data(), lanes, width);
    rt::check(th::backend::enqueue(a, stream), "rescore");
    const auto ws = a.workspace();
    const auto result = readback(ws.receipts, lanes, stream);
    const auto ids = readback(ws.ids, lanes * 128U, stream);
    const auto logits = readback(ws.logits, lanes * rows, stream);
    require(!result.back().certified(), "tie must replay");
    if (format == Format::bf16) require(result.front().certified(), "separated BF16 did not certify");
    for (unsigned r = 0; r < lanes; ++r) {
        same_pick(result[r].pick, strix::head_argmax::reference(std::span{full}.subspan(r * rows, rows)));
        for (unsigned i = 0; i < result[r].count; ++i) {
            const auto token = result[r].certified() ? ids[r * 128U + i] : i;
            require(token < rows && sf::f2u(logits[r * rows + i]) == sf::f2u(full[r * rows + token]),
                    "rescore differs from incumbent");
        }
    }
    if (cap > 0) {
        strix::cuda::core::head_screened::ResidentScreen screen(
            reinterpret_cast<const std::uint16_t*>(c.native.data()), rows, width, cap, stream, 8U, lanes);
        require(screen.usable() && (screen.tiered() != nullptr) == th::resolve().enabled, "screen selection");
        rt::Buffer<Pick> out(lanes);
        rt::check(screen.enqueue(c.input.data(), Emit{out.data()}, stream, lanes, width), "screen wrapper");
        const auto picks = readback(out.data(), lanes, stream);
        for (unsigned r = 0; r < lanes; ++r) same_pick(picks[r], result[r].pick);
        if (screen.tiered()) {
            const auto stats = screen.tiered()->stats(stream);
            require(stats.certified && stats.fallback && stats.certified + stats.fallback == lanes, "screen stats");
        }
    }
}

}  // namespace tiered_head_test

int main() {
    using namespace tiered_head_test;
    if (run_device_tests()) return 1;
    try {
        rt::StreamOwner stream;
        dense_identity(stream.get(), Format::bf16, 0.0F);
        dense_identity(stream.get(), Format::bf16, 30.0F);
        dense_identity(stream.get(), Format::q8_0, 0.0F);
        std::puts("native CUDA dense identity passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "native CUDA dense failure %s\n", e.what());
        return 1;
    }
}
