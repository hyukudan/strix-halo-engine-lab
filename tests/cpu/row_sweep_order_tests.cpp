// The declared row-sweep accumulation order (core/dense_linear.hpp + core/gemv_rows_direct.inc) as the host
// reference computes it (cpu::chunk16_kernel / cpu::parallel_row_sweep_matvec). The expected values come from an
// independent literal emulation of the device wave: 32 lane accumulators, lane l visits chunks l, l+32, ... of 16
// elements in ascending order as acc = acc + (w * x) with the product rounded first (no FMA), then the xor butterfly
// 16, 8, 4, 2, 1 over the lanes.
#include "core/host_lane.hpp"
#include "cpu/core/dense.hpp"
#include "cpu/core/ordered_linear_reference.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace strix;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }

float literal_wave(const float* w, const float* x, unsigned width) {
    float acc[32] = {};
    for (unsigned lane = 0; lane < 32; ++lane)
        for (unsigned c = lane; c * 16U < width; c += 32U)
            for (unsigned e = 0; e < 16U; ++e) {
                const unsigned k = c * 16U + e;
                volatile float product = k < width ? w[k] * x[k] : 0.0F;  // rounded before the add
                const float p = product;
                acc[lane] = acc[lane] + p;
            }
    for (unsigned m = 16; m > 0; m >>= 1U) {
        float next[32];
        for (unsigned lane = 0; lane < 32; ++lane) next[lane] = acc[lane] + acc[lane ^ m];
        for (unsigned lane = 0; lane < 32; ++lane) acc[lane] = next[lane];
    }
    return acc[0];
}

void hand_case() {
    // Elements 0 and 1 of lane 0: 1 * (1 + 2^-12) = exact, then (1 + 2^-13) * -(1 + 2^-13) whose exact product
    // -(1 + 2^-12 + 2^-26) rounds to -(1 + 2^-12): the chain ends at +0 without FMA (-2^-26 with FMA).
    std::vector<float> w(32, 0.0F), x(32, 0.0F);
    const float a = 1.0F + 0x1p-12F, b = 1.0F + 0x1p-13F;
    w[0] = 1.0F; x[0] = a;
    w[1] = b; x[1] = -b;
    for (const auto kernel : {cpu::chunk16_kernel(cpu::Isa::scalar), cpu::chunk16_kernel()})
        check(bits(kernel.run(w.data(), x.data(), 32)) == 0U, "hand case: product rounded before the add");
    check(bits(literal_wave(w.data(), x.data(), 32)) == 0U, "hand case: literal emulation");
    // Lane assignment: lane 1 owns chunks 1 and 33 (2^24 then +1 is lost, tie to even), lane 2 owns chunk 2
    // (-2^24); the butterfly cancels them to +0. A different lane for the +1 would give 1.
    std::vector<float> w2(1024, 0.0F), x2(1024, 1.0F);
    w2[16] = 0x1p24F;
    w2[528] = 1.0F;
    w2[32] = -0x1p24F;
    check(bits(cpu::chunk16_kernel().run(w2.data(), x2.data(), 1024)) == 0U, "hand case: lane and chunk assignment");
    check(bits(literal_wave(w2.data(), x2.data(), 1024)) == 0U, "hand case: literal lane assignment");
}

void random_cases() {
    std::mt19937 rng(20251127);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    const auto scalar = cpu::chunk16_kernel(cpu::Isa::scalar);
    const auto native = cpu::chunk16_kernel();
    for (const unsigned width : {16U, 32U, 512U, 528U, 1024U, 2560U, 3072U, 8192U}) {
        std::vector<float> w(width), x(width);
        for (int trial = 0; trial < 6; ++trial) {
            for (auto& v : w) v = dist(rng);
            for (auto& v : x) v = dist(rng);
            const auto want = bits(literal_wave(w.data(), x.data(), width));
            check(bits(scalar.run(w.data(), x.data(), width)) == want, "scalar kernel equals the literal wave");
            check(bits(native.run(w.data(), x.data(), width)) == want, "native kernel equals the literal wave");
        }
    }
}

void matvec_groups() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    const unsigned width = 97, group_rows = 23, groups = 3, outputs = group_rows * groups;
    std::vector<float> matrix(std::size_t{outputs} * width), in(std::size_t{groups} * width), out(outputs);
    for (auto& v : matrix) v = dist(rng);
    for (auto& v : in) v = dist(rng);
    core::HostLane lane;
    for (const unsigned threads : {1U, 3U}) {
        cpu::parallel_row_sweep_matvec(cpu::chunk16_kernel(), lane, threads, matrix, in, out, groups);
        for (unsigned o = 0; o < outputs; ++o)
            check(bits(out[o]) == bits(literal_wave(matrix.data() + std::size_t{o} * width,
                                                    in.data() + std::size_t{o / group_rows} * width, width)),
                  "grouped matvec equals the literal wave per output");
    }
}
void dense_tiles() {
    std::mt19937 rng(919);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    constexpr unsigned outputs = 37, rows = 3;
    const auto ordered = cpu::ordered_fma_kernel(true);
    const auto scalar = cpu::ordered_fma_kernel(false);
    for (const unsigned width : {1U, 2U, 3U, 4U, 7U, 15U, 16U, 17U, 31U, 64U, 511U, 512U, 513U, 1025U, 2560U}) {
        std::vector<float> matrix(outputs * width + 1), input(rows * width + 1);
        for (auto& v : matrix) v = dist(rng);
        for (auto& v : input) v = dist(rng);
        const auto* w = matrix.data() + 1;
        const auto* x = input.data() + 1;
        std::vector<float> ref(outputs + 2, -11.0F), got = ref;
        scalar.matvec(w, x, width, ref.data() + 1, outputs);
        ordered.matvec(w, x, width, got.data() + 1, outputs);
        check(!std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)), "ordered matvec tiles and guards");

        for (const auto dot : {cpu::chunk16_kernel(), cpu::chunk16_kernel(cpu::Isa::avx2),
                               cpu::chunk16_kernel(cpu::Isa::scalar)}) {
            std::vector<float> out(rows * outputs, -31.0F);
            cpu::chunk16_linear(dot, width, outputs, x, rows, out.data(), 1, outputs - 1,
                                [&](unsigned o, unsigned k) { return w[o * width + k]; });
            for (unsigned r = 0; r < rows; ++r) {
                for (unsigned o = 0; o < outputs; ++o) {
                    const auto want = o && o + 1 < outputs ? literal_wave(w + o * width, x + r * width, width) : -31.0F;
                    check(bits(out[r * outputs + o]) == bits(want), "decoded chunk16 outputs, partial tile and guards");
                }
            }
        }
    }
}

void streamed_batches() {
    std::mt19937 rng(215);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    constexpr std::size_t vocab = 83, hidden = 67;
    std::vector<float> weights(vocab * hidden);
    for (auto& x : weights) x = dist(rng);
    core::HostLane lane;
    for (const unsigned n : {1U, 7U, 8U, 9U, 16U, 23U}) {
        std::vector<std::vector<float>> input(n, std::vector<float>(hidden));
        for (auto& row : input) for (auto& v : row) v = dist(rng);
        const cpu::OrderedLinearBatch batch(input, cpu::ordered_fma_kernel(true));
        for (const bool bf16 : {false, true}) {
            const auto logits = core::streamed_head_projection(
                lane, 3, n, vocab, hidden, 53, bf16,
                [&](std::span<float> out, std::size_t offset) { std::copy_n(weights.data() + offset, out.size(), out.data()); },
                [&](std::span<const float> w, auto& out, std::size_t col) { batch.columns(w, out, col); },
                batch.block_size());
            const auto sweep = cpu::chunk16_kernel();
            const auto swept = core::streamed_head_projection(
                lane, 3, n, vocab, hidden, 53, bf16,
                [&](std::span<float> out, std::size_t offset) { std::copy_n(weights.data() + offset, out.size(), out.data()); },
                [&](std::span<const float> w, auto& out, std::size_t col) {
                    for (unsigned r = 0; r < n; ++r)
                        sweep.matvec(w.data(), input[r].data(), hidden, out[r].data() + col, w.size() / hidden);
                }, sweep.tile_rows);
            for (unsigned r = 0; r < n; ++r) {
                std::vector<float> expected(vocab);
                cpu::ordered_fma_kernel(false).matvec(weights.data(), input[r].data(), hidden, expected.data(), vocab);
                if (bf16) core::round_bf16_reference(expected);
                check(!std::memcmp(logits[r].data(), expected.data(), vocab * sizeof(float)),
                      "streamed 8x4 batch, slab boundaries and BF16 stores");
                for (std::size_t c = 0; c < vocab; ++c)
                    expected[c] = literal_wave(weights.data() + c * hidden, input[r].data(), hidden);
                if (bf16) core::round_bf16_reference(expected);
                check(!std::memcmp(swept[r].data(), expected.data(), vocab * sizeof(float)),
                      "streamed sweep, slab boundaries and BF16 stores");
            }
        }
    }
}
}  // namespace

int main() {
    hand_case();
    random_cases();
    matvec_groups();
    dense_tiles();
    streamed_batches();
    if (failures) return 1;
    std::puts("row-sweep order: PASS");
    return 0;
}
