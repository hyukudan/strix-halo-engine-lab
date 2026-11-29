// Shared folded value head mix, tile form (src/attn_core/value_head_mix.hpp) against the per-element form
// (core/row_transforms.hpp FoldedHeadMix): every output bit for bit (64 heads; widths 512 and 256; rows 1, 37, 128), with
// signed zeros, subnormals and large magnitudes in the inputs; `bench`: both forms at 128 and 2048 rows.
// Rounded I/O (vm::Rounding): the tile with {input, columns} == a BF16-round pass over the input, the per-element form,
// then a BF16-round pass over the output columns d < columns of every head (widths 512 / 256: columns 448 / 192), bitwise.
#include "attn_core/value_head_mix.hpp"
#include "core/row_transforms.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace vm = strix::attn_core::value_head_mix;
constexpr unsigned kHeads = 64U;

void hok(hipError_t e, const char* w) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, hipGetErrorString(e));
        std::exit(2);
    }
}

bool run(unsigned rows, unsigned width, bool bench, vm::Rounding rounding = {}) {
    std::mt19937 g(5U + rows + width);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> in(std::size_t{rows} * kHeads * width), folded(std::size_t{kHeads} * kHeads);
    for (std::size_t i = 0; i < in.size(); ++i) {
        const unsigned c = static_cast<unsigned>(g() % 64U);
        in[i] = c == 0U ? -0.0F : c == 1U ? 1.0e-39F : c == 2U ? 3.0e30F * nd(g) : nd(g);
    }
    for (auto& x : folded) x = 0.25F * nd(g);
    float *din = nullptr, *df = nullptr, *d1 = nullptr, *d2 = nullptr;
    hok(hipMalloc(&din, in.size() * 4), "m");
    hok(hipMalloc(&df, folded.size() * 4), "m");
    hok(hipMalloc(&d1, in.size() * 4), "m");
    hok(hipMalloc(&d2, in.size() * 4), "m");
    hok(hipMemcpy(din, in.data(), in.size() * 4, hipMemcpyHostToDevice), "c");
    float* dref = din;  // the element form's input: the BF16-rounded copy when the tile rounds its input
    if (rounding.input) {
        std::vector<float> r(in);
        for (auto& x : r) x = strix::weight::scalar_float::bf16_round(x);
        hok(hipMalloc(&dref, r.size() * 4), "m");
        hok(hipMemcpy(dref, r.data(), r.size() * 4, hipMemcpyHostToDevice), "c");
    }
    hok(hipMemcpy(df, folded.data(), folded.size() * 4, hipMemcpyHostToDevice), "c");
    const auto element = [&] {
        hok(strix::core::row_transforms::elements(in.size(), strix::core::row_transforms::FoldedHeadMix{dref, df, d1, kHeads, width},
                                                  nullptr),
            "element form");
    };
    const auto tile = [&] { hok(vm::folded<kHeads>(din, df, d2, rows, width, nullptr, rounding), "tile form"); };
    bool pass = true;
    if (!bench) {
        element();
        tile();
        hok(hipDeviceSynchronize(), "sync");
        std::vector<float> a(in.size()), b(in.size());
        hok(hipMemcpy(a.data(), d1, a.size() * 4, hipMemcpyDeviceToHost), "c");
        hok(hipMemcpy(b.data(), d2, b.size() * 4, hipMemcpyDeviceToHost), "c");
        for (std::size_t i = 0; i < a.size(); ++i)  // the reference's rounding pass over the stored columns
            if (i % width < rounding.columns) a[i] = strix::weight::scalar_float::bf16_round(a[i]);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
        pass = diff == 0;
        std::printf("value head mix rows %u width %u: %zu of %zu outputs differ -> %s\n", rows, width, diff, a.size(),
                    pass ? "PASS (bitwise)" : "FAIL");
    } else {
        hipEvent_t e0, e1;
        hok(hipEventCreate(&e0), "e");
        hok(hipEventCreate(&e1), "e");
        float best[2] = {1e30F, 1e30F};
        for (unsigned form = 0; form < 2U; ++form)
            for (unsigned it = 0; it < 5U; ++it) {
                hok(hipEventRecord(e0, nullptr), "e");
                if (form == 0U) element();
                else tile();
                hok(hipEventRecord(e1, nullptr), "e");
                hok(hipEventSynchronize(e1), "e");
                float ms = 0.0F;
                hok(hipEventElapsedTime(&ms, e0, e1), "e");
                best[form] = std::min(best[form], ms);
            }
        std::printf("bench value head mix rows %u width %u: element %.3f ms, tile %.3f ms (x%.1f)\n", rows, width, best[0], best[1],
                    best[0] / best[1]);
    }
    if (dref != din) (void)hipFree(dref);
    (void)hipFree(din);
    (void)hipFree(df);
    (void)hipFree(d1);
    (void)hipFree(d2);
    return pass;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    bool ok = true;
    for (unsigned rows : {1U, 37U, 128U})
        for (unsigned width : {512U, 256U}) {
            ok &= run(rows, width, false);
            ok &= run(rows, width, false, vm::Rounding{true, width - 64U});  // the HCA / MLA rotated tail keeps FP32
            ok &= run(rows, width, false, vm::Rounding{false, width});
        }
    if (bench)
        for (unsigned rows : {128U, 2048U})
            for (unsigned width : {512U, 256U}) run(rows, width, true);
    std::printf("value head mix tests: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
