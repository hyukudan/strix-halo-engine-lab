#pragma once
#include "strix/exec/video_volume.hpp"
#include "strix/weight/safetensors_index.hpp"
#include <array>
#include <bit>

namespace strix::magi2::turbo_detail {
using namespace exec::volume;
using weight::st_index::require;
using weight::st_index::U;
using Schema = std::map<std::string, std::vector<U>>;
using Weights = std::map<std::string, Buffer>;

// Fixed TurboVAED export. Record shapes and execute from the same graph.
// Despite the causal class name, this export replicates BOTH temporal edges.
template <class Backend> struct Graph {
    Schema *schema;
    const Weights *weights;
    struct Value {
        Shape shape;
        Buffer data;
    };
    Value conv(Value x, const std::string &name, int channels, int kt = 3, int k = 3, int scale = 1) const {
        auto [c, t, h, w] = x.shape;
        Shape out{channels, t, h * scale, w * scale};
        if (schema) {
            std::vector<U> dims{U(channels), U(c)};
            if (scale == 1)
                dims.push_back(U(kt));
            dims.insert(dims.end(), {U(k), U(k)});
            schema->emplace(name + ".weight", dims);
            schema->emplace(name + ".bias", std::vector<U>{U(channels)});
            return {out, {}};
        }
        Conv op{
            x.shape, x.data.get(), weights->at(name + ".weight").get(), weights->at(name + ".bias").get(), kt,
            k,       scale};
        return {out, Backend::run(out.count(), op)};
    }
    Value norm(Value x, Activation act, float eps = 1e-8f) const {
        if (schema)
            return x;
        return {x.shape,
                Backend::run(x.shape.sites(), Norm{x.shape, x.data.get(), eps, act}, size_t(x.shape.c))};
    }
    Value block(Value x, const std::string &name, int channels, bool relu) const {
        auto y = conv(norm(x, relu ? Activation::relu : Activation::silu), name + ".conv1.conv", channels);
        y = conv(norm(y, Activation::silu), name + ".conv2.conv", channels);
        if (channels != x.shape.c)
            x = conv(norm(x, Activation::none, 1e-6f), name + ".conv_shortcut.conv", channels, 1, 1);
        if (!schema)
            y.data = Backend::run(y.shape.count(), Add{x.data.get(), y.data.get()});
        return y;
    }
    Value window(Value x, bool first, std::array<int, 4> widths = {512, 256, 128, 64}) const {
        x = conv(x, "decoder.conv_in.conv", widths[0]);
        for (int i = 0; i < 3; ++i)
            x = block(x, "decoder.mid_block.resnets." + std::to_string(i), widths[0], false);
        for (int i = 0; i < 4; ++i) {
            const auto base = "decoder.up_blocks." + std::to_string(i) + ".";
            const int c = widths[size_t(i)];
            if (i)
                x = block(x, base + "conv_in", c, false);
            if (i < 2) {
                x = conv(x, base + "upsamplers.0.time_conv.conv", 2 * c, 3, 1);
                Shape out{c, 2 * x.shape.t - int(first), x.shape.h, x.shape.w};
                if (!schema)
                    x.data = Backend::run(out.count(), TimeShuffle{out, x.data.get(), first});
                x.shape = out;
            }
            if (i < 3)
                x = conv(x, base + "upsamplers.0.resample.1", c, 1, 3, 2);
            for (int j = 0; j < (i == 0 ? 3 : 2); ++j)
                x = block(x, base + "resnets." + std::to_string(j), c, i < 3);
        }
        return conv(norm(x, Activation::silu), "decoder.conv_out.conv", 12);
    }
};
inline Schema layout() {
    Schema s;
    Graph<Cpu>{&s, nullptr}.window({{48, 7, 1, 1}, {}}, true);
    return s;
}
inline weight::st_index::Header admit(const std::filesystem::path &path) {
    auto h = weight::st_index::header(path);
    auto expected = layout();
    require(h.tensors.size() == expected.size(), "wrong TurboVAED tensor count");
    for (const auto &[key, dims] : expected) {
        auto it = h.tensors.find(key);
        require(it != h.tensors.end(), "missing TurboVAED " + key);
        require(it->second.dtype == "F32", "expected TurboVAED F32 for " + key);
        require(it->second.shape == dims, "wrong TurboVAED shape for " + key);
    }
    return h;
}

} // namespace strix::magi2::turbo_detail

namespace strix::magi2 {
// Validate the entire export before reading any payload. Offsets in header()
// are relative to header().base. Read one original F32 tensor at a time.
class TurboVAEDWeights {
    weight::st_index::Header map_;
    std::ifstream input_;

  public:
    explicit TurboVAEDWeights(const std::filesystem::path &path)
        : map_(turbo_detail::admit(path)), input_(path, std::ios::binary) {
        weight::st_index::require(bool(input_), "cannot open TurboVAED weights");
    }

    const weight::st_index::Header &header() const { return map_; }

    std::vector<float> read(const std::string &key) {
        static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
        const auto &tensor = map_.tensors.at(key);
        const auto bytes = tensor.end - tensor.begin;
        std::vector<float> raw(bytes / sizeof(float));
        input_.seekg(std::streamoff(map_.base + tensor.begin));
        weight::st_index::require(bool(input_.read(reinterpret_cast<char *>(raw.data()), std::streamsize(bytes))),
                                  "short TurboVAED read for " + key);
        return raw;
    }
};
} // namespace strix::magi2
