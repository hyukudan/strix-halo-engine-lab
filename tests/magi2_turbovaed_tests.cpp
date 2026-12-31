#include "strix/models/magi2/magi2_turbovaed.hpp"
#include <numeric>

using namespace strix::magi2::turbo_detail;

static void check(bool ok) {
    if (!ok)
        throw std::runtime_error("TurboVAEDCpu reference mismatch");
}

static void temporal_edges() {
    B x[] = {float_to_bf16(1), float_to_bf16(2), float_to_bf16(4)};
    B taps[] = {float_to_bf16(1), float_to_bf16(2), float_to_bf16(3)};
    B bias[] = {0};
    auto result = Cpu::run(3, Conv{{1, 3, 1, 1}, x, taps, bias, 3, 1, 1});
    check(bf16_to_float(result[0]) == 9 && bf16_to_float(result[1]) == 17 && bf16_to_float(result[2]) == 22);
    B pairs[] = {1, 2, 3, 4, 5, 6};
    auto shuffled = Cpu::run(5, TimeShuffle{{1, 5, 1, 1}, pairs, true});
    const B expected[] = {4, 2, 5, 3, 6};
    check(std::equal(std::begin(expected), std::end(expected), shuffled.get()));
    auto m = plan(7, 15);
    check(m.start == 6 && m.length == 9 && m.skip == 4 && m.keep == 28);
    std::vector<B> z(48 * 15);
    z[14] = float_to_bf16(1);
    auto tail = prepare(z, 15, 1, plan(14, 15));
    check(tail[0] == float_to_bf16(-.2289f));
    for (int j = 1; j < 8; ++j)
        check(tail[size_t(j)] == float_to_bf16(.2476f));
}

// Keep all 40 convolutions. Center taps propagate the sign of channel zero
// through both temporal splits, nearest expansion and normalized shortcuts.
// A one-channel final RMS gives +/-1, so RGB has a closed-form oracle.
static void parity() {
    constexpr std::array<int, 4> widths{8, 4, 2, 1};
    Schema s;
    Graph<Cpu>{&s, nullptr}.window({{48, 7, 1, 1}, {}}, true, widths);
    check(s.size() == 80 && layout().size() == 80);
    Weights weights;
    for (const auto &[key, dims] : s) {
        std::vector<B> v(std::accumulate(dims.begin(), dims.end(), size_t(1), std::multiplies<>{}));
        if (key.ends_with(".weight") && key.find(".conv1.") == key.npos && key.find(".conv2.") == key.npos) {
            size_t row = v.size() / dims[0];
            for (size_t c = 0; c < dims[0]; ++c)
                v[c * row + row / dims[1] / 2] =
                    float_to_bf16(key.starts_with("decoder.conv_out") ? float(c + 1) / 8.f : 1.f);
        }
        weights[key] = Cpu::upload(v);
    }
    for (int t : {1, 7, 8, 14, 15}) {
        std::vector<B> z(size_t(48 * t));
        for (int i = 0; i < t; ++i)
            z[size_t(i)] = float_to_bf16(i % 2 ? -4.f : 4.f);
        int next = 0;
        auto sink = [&](int start, int count, const std::vector<std::uint8_t> &pixels) {
            check(start == next && pixels.size() == size_t(count) * 16 * 16 * 3);
            for (size_t i = 0; i < pixels.size(); ++i) {
                int frame = start + int(i / 768);
                bool negative = ((frame + 3) / 4) % 2 != 0;
                float silu = negative ? -.26953125f : .73046875f;
                size_t patch = 4 * (i % 3) + 2 * ((i / 3) % 2) + (i / 48) % 2;
                float out = round_bf16(silu * float(patch + 1) / 8.f);
                check(pixels[i] == std::uint8_t(std::clamp(out + 1.f, 0.f, 2.f) * 127.5f));
            }
            next += count;
        };
        chunks<Cpu>(weights, z, t, 1, 1, sink, widths);
        check(next == 4 * t - 3);
    }
}
int main(int argc, char **argv) {
    temporal_edges();
    parity();
    if (argc == 2) {
        strix::magi2::TurboVAEDCpu decoder(argv[1]);
        bool rejected = false;
        try {
            decoder.decode({}, 1, 1, 1, [](int, int, const auto &) {});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected);
    }
}
