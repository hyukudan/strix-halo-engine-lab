#include <strix/moe/expert_row_pack.hpp>
#include <array>
#include <bit>
#include <cstdio>
#include <random>
#include <vector>

using namespace strix::moe;
using Bytes = std::vector<std::uint8_t>;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("expert row pack mismatch");
}

static void exercise(std::size_t rows, std::size_t blocks) {
    const auto layout = ExpertRowPack::make(rows, blocks * 32);
    const auto n = rows * blocks;
    check(layout.bytes() == 17 * n);
    Bytes raw(17 * n), planar(raw.size()), image(raw.size()), other(raw.size()), restored(raw.size());
    std::mt19937 rng(731);
    for (auto& v : raw) v = static_cast<std::uint8_t>(rng());
    for (std::size_t i = 0; i < n; ++i) {
        planar[16 * n + i] = raw[17 * i];
        std::memcpy(&planar[16 * i], &raw[17 * i + 1], 16);
    }
    layout.pack<ExpertRowSource::b17>(raw, image);
    layout.pack<ExpertRowSource::planar>(planar, other);
    check(image == other);
    layout.unpack<ExpertRowSource::b17>(image, restored);
    check(raw == restored);
    layout.unpack<ExpertRowSource::planar>(image, restored);
    check(planar == restored);

    for (std::size_t r = 0; r < rows; ++r) {
        const auto reader = layout.row(image.data(), r);
        std::array<float, 32> lanes{};
        // Finite synthetic scales exercise rounding and cancellation while
        // the byte comparison above covers arbitrary E8M0 payloads.
        auto update = [](std::size_t b, float acc, ExpertRowPack::Block w) {
            int dot = 0;
            for (unsigned j = 0; j < 32; ++j) {
                const auto code = static_cast<std::uint8_t>(w.codes[j % 16] >> (4 * (j / 16)));
                const int x = static_cast<int>((b * 37 + j * 13) % 255) - 127;
                dot += x * static_cast<int>(2.0f * e2m1_nibble_to_fp32(code));
            }
            const auto scale = static_cast<std::uint8_t>(110 + w.scale % 35);
            return std::fma(0.5f * e8m0_to_fp32(scale) * 0.013f, static_cast<float>(dot), acc);
        };
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = raw.data() + 17 * (r * blocks + b);
            const auto w = reader.take(b);
            check(w.codes == image.data() + 16 * (b * rows + r));
            check(w.scale == *p && std::memcmp(w.codes, p + 1, 16) == 0);
            lanes[b % 32] = update(b, lanes[b % 32], {p + 1, *p});
        }
        for (unsigned mask = 16; mask; mask >>= 1) {
            const auto before = lanes;
            for (unsigned l = 0; l < 32; ++l) lanes[l] += before[l ^ mask];
        }
        const float got = layout.sum([&](std::size_t b, float acc) {
            return update(b, acc, reader.take(b));
        });
        check(std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(lanes[0]));
    }
}

template<class F>
static void rejects(F run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    check(false);
}

int main() {
    exercise(4096, 24);
    exercise(7168, 48);
    exercise(33, 24);
    exercise(1, 1);
    rejects([] { (void)ExpertRowPack::make(0, 768); });
    rejects([] { (void)ExpertRowPack::make(1, 31); });
    rejects([] { (void)ExpertRowPack::make(SIZE_MAX, 768); });
    const auto layout = ExpertRowPack::make(1, 32);
    Bytes buf(18), dst(17);
    rejects([&] { layout.pack<ExpertRowSource::b17>(buf, dst); });
    rejects([&] { layout.unpack<ExpertRowSource::planar>(std::span(buf).first(17),
                                                        std::span(buf).last(17)); });
    std::puts("expert row pack CPU tests passed");
}
