#pragma once
#include "strix/models/magi2/magi2_turbovaed_weights.hpp"
#include <limits>

namespace strix::magi2::turbo_detail {
// Wan 2.2 latent statistics as specified by SandAI's TurboVAED export.
inline constexpr float mean[48] = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f,  0.1838f,  0.1557f,  -0.1382f, 0.0542f,
    0.2813f,  0.0891f,  0.1570f,  -0.0098f, 0.0375f,  -0.1825f, -0.2246f, -0.1207f, -0.0698f, 0.5109f,
    0.2665f,  -0.2108f, -0.2158f, 0.2502f,  -0.2055f, -0.0322f, 0.1109f,  0.1567f,  -0.0729f, 0.0899f,
    -0.2799f, -0.1230f, -0.0313f, -0.1649f, 0.0117f,  0.0723f,  -0.2839f, -0.2083f, -0.0520f, 0.3748f,
    0.0152f,  0.1957f,  0.1433f,  -0.2944f, 0.3573f,  -0.0548f, -0.1681f, -0.0667f,
};
inline constexpr float deviation[48] = {
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f, 0.8158f, 1.0344f,
    0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f, 0.5759f, 0.3523f, 0.7135f, 0.6804f,
    0.5833f, 1.4146f, 0.8986f, 0.5659f, 0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f,
    0.6866f, 0.4093f, 0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f,
};

struct Window {
    int start, length, skip, keep;
};
inline Window plan(int offset, int total) {
    const bool left = offset != 0, right = total - offset > 7;
    return {offset - int(left), 7 + int(left) + int(right), left ? 4 : 0,
            4 * std::min(total - offset, 7) - (left ? 0 : 3)};
}
inline std::vector<B> prepare(std::span<const B> z, int t, size_t area, Window win) {
    std::vector<B> input(48 * area * win.length);
    for (size_t c = 0; c < 48; ++c)
        for (int j = 0; j < win.length; ++j) {
            const size_t frame = std::min(t - 1, win.start + j);
            for (size_t i = 0; i < area; ++i) {
                float v = bf16_to_float(z[(c * t + frame) * area + i]);
                input[(c * win.length + j) * area + i] = float_to_bf16(v / (1.f / deviation[c]) + mean[c]);
            }
        }
    return input;
}
// Patch channels are ordered [RGB, dx, dy] matching _turbo_unpatchify: "b (c r q) f h w -> b c f (h q) (w r)".
inline std::vector<std::uint8_t> rgb(std::span<const B> data, Shape x, Window win) {
    std::vector<std::uint8_t> pixels(size_t(win.keep) * x.h * x.w * 12);
    size_t i = 0;
    for (int t = win.skip; t < win.skip + win.keep; ++t)
        for (int y = 0; y < 2 * x.h; ++y)
            for (int u = 0; u < 2 * x.w; ++u)
                for (int c = 0; c < 3; ++c) {
                    size_t channel = size_t(4 * c + 2 * (u % 2) + (y % 2));
                    float v = bf16_to_float(data[((channel * x.t + t) * x.h + y / 2) * x.w + u / 2]);
                    pixels[i++] = std::uint8_t(fminf(1.f, fmaxf(0.f, v * .5f + .5f)) * 255.f);
                }
    return pixels;
}
template <class Backend, class Sink>
void chunks(const Weights &weights, std::span<const B> z, int t, int h, int w, Sink &sink,
            std::array<int, 4> widths) {
    constexpr int limit = std::numeric_limits<int>::max() / 16;
    require(t > 0 && t <= limit * 4 && h > 0 && h <= limit && w > 0 && w <= limit,
            "invalid video dimensions");
    const size_t area = size_t(h) * w;
    require(area <= SIZE_MAX / 48 / size_t(t) && area <= SIZE_MAX / (2 * 128 * 36 * 64) &&
                z.size() == 48 * area * t,
            "invalid video extent");
    int written = 0;
    for (int offset = 0; offset < t; offset += 7) {
        auto win = plan(offset, t);
        auto input = prepare(z, t, area, win);
        auto out = Graph<Backend>{nullptr, &weights}.window({{48, win.length, h, w}, Backend::upload(input)},
                                                            offset == 0, widths);
        auto host = Backend::download(out.data, out.shape.count());
        sink(written, win.keep, rgb(host, out.shape, win));
        written += win.keep;
    }
}
template <class Backend> class Decoder {
    Weights weights;

  public:
    explicit Decoder(const std::filesystem::path &path) {
        TurboVAEDWeights source(path);
        for (const auto &[key, tensor] : source.header().tensors) {
            const auto raw = source.read(key);
            std::vector<B> bits(raw.size());
            std::transform(raw.begin(), raw.end(), bits.begin(), float_to_bf16);
            weights.emplace(key, Backend::upload(bits));
        }
    }
    // Host BF16 bits [48,T,H,W]. Sink receives (first frame, frame count,
    // owned packed RGB8 [count,16H,16W,3]) once per retained window.
    template <class Sink> void decode(std::span<const B> z, int t, int h, int w, Sink sink) const {
        chunks<Backend>(weights, z, t, h, w, sink, {512, 256, 128, 64});
    }
};
} // namespace strix::magi2::turbo_detail
namespace strix::magi2 {
using TurboVAEDCpu = turbo_detail::Decoder<exec::volume::Cpu>;
}
