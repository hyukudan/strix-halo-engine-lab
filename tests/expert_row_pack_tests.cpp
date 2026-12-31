#include <strix/moe/expert_row_dot.hpp>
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

// Independent lane-zero reference for the two B17 dedup128 branches.
static float dedup128(const std::uint8_t* src, const float* x, bool shared) {
    std::array<float, 32> lanes{};
    for (unsigned b = 0; b < 24; ++b, src += 17, x += 32) {
        const float scale = e8m0_to_fp32(src[0]);
        float dot = 0.f;
        for (unsigned g = 0; g < 16; g += 4) {
            float w[8], v[8];
            for (unsigned j = 0; j < 8; ++j) {
                w[j] = e2m1_nibble_to_fp32(static_cast<std::uint8_t>(src[1 + g + j % 4] >> (j >= 4 ? 4 : 0)));
                v[j] = x[g + j % 4 + (j >= 4 ? 16 : 0)];
            }
            if (shared) {
                float group = std::fma(w[0], v[0], std::fma(w[1], v[1], std::fma(w[2], v[2], w[3] * v[3])));
                group = std::fma(w[4], v[4], std::fma(w[5], v[5], std::fma(w[6], v[6], std::fma(w[7], v[7], group))));
                lanes[b] = std::fma(group, scale, lanes[b]);
            } else {
                for (unsigned j = 0; j < 8; ++j) dot = std::fma(w[j], v[j], dot);
            }
        }
        if (!shared) lanes[b] += dot * scale;
    }
    for (unsigned d = 16; d; d >>= 1)
        for (unsigned i = 0; i < d; ++i) lanes[i] += lanes[i + d];
    return lanes[0];
}

static void launcher_parity() {
    constexpr unsigned rows = 65;
    const auto layout = ExpertRowPack::make(rows, 768);
    Bytes raw(layout.bytes()), image(raw.size()), expected(raw.size());
    std::mt19937 rng(173);
    for (auto& v : raw) v = static_cast<std::uint8_t>(rng());
    for (unsigned i = 0; i < rows * 24; ++i) {
        auto* p = raw.data() + 17 * i;
        *p = static_cast<std::uint8_t>(117 + rng() % 13);
        layout.store_block(image.data(), i / 24, i % 24, {p + 1, *p});
    }
    layout.pack<ExpertRowSource::b17>(raw, expected);
    check(image == expected);
    std::array<float, 768> z{};
    for (unsigned c = 0; c < 16; ++c)
        check(std::bit_cast<unsigned>(expert_row_e2m1(c)) ==
              std::bit_cast<unsigned>(strix::weight::scalar_float::e2m1(static_cast<std::uint8_t>(c))));
    std::array<std::array<float, 768>, 8> inputs{};
    for (auto& x : inputs)
        for (auto& v : x) v = (static_cast<float>(rng() % 2001) - 1000.f) * 0.00013f;
    for (unsigned n : {1U, 2U, 5U, 8U}) {
        for (unsigned r = 0; r < rows; ++r) {
            ExpertRowDot<true, 8> dot{layout.row(image.data(), r), {}, n};
            for (unsigned t = 0; t < n; ++t) dot.input[t] = inputs[t].data();
            const auto sums = layout.sum<ExpertRowSums<8>>(dot);
            for (unsigned t = 0; t < n; ++t) {
                const float ref = dedup128(raw.data() + 17 * 24 * r, inputs[t].data(), true);
                check(std::bit_cast<unsigned>(sums.value[t]) == std::bit_cast<unsigned>(ref));
            }
        }
    }
    for (unsigned t = 0; t < 8; ++t) {
        if (t) for (auto& v : z) v = (static_cast<float>(rng() % 2001) - 1000.f) * 0.00013f;
        for (unsigned r = 0; r < rows; ++r) {
            const auto row = layout.row(image.data(), r);
            for (bool shared : {false, true}) {
                const float sum = shared ? layout.sum(ExpertRowDot<true>{row, {z.data()}})
                                         : layout.sum(ExpertRowDot<false>{row, {z.data()}});
                const float ref = dedup128(raw.data() + 17 * 24 * r, z.data(), shared);
                for (float clamp : {-1.f, 0.f, 16.f}) {
                    float v = ref;
                    if (clamp >= 0.f) {
                        v = std::fmax(v, 0.f);
                        if (clamp > 0.f) v = clamp * std::tanh(v / clamp);
                        v *= v;
                    }
                    check(std::bit_cast<unsigned>(v) == std::bit_cast<unsigned>(expert_row_activation(sum, clamp)));
                }
            }
        }
    }
}

template<class F>
static void rejects(F run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    check(false);
}

int main() {
    launcher_parity();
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
