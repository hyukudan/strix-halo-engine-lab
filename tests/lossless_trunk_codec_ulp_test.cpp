#include "strix/weight/formats/bf16_exponent_band.hpp"
#include "strix/weight/formats/fp8_exponent_palette.hpp"
#include "strix/ds41_native_fp8.hpp"

#include <cstdio>
#include <numeric>

namespace w = strix::weight;

void band(const std::vector<std::uint16_t>& data, unsigned width) {
    auto im = w::bf16_band::pack_matrix(data, data.size() / width, width);
    if (im.bytes.empty()) throw std::runtime_error("band pack");
    for (std::size_t k = 0; k < data.size(); ++k)
        if (w::bf16_band::decode(im.bytes.data() + k / width * im.plan.pitch, k % width) != data[k])
            throw std::runtime_error("band mismatch");
    std::printf("BF16 %zu weights %.4f bpw\n", data.size(), 8.0 * im.bytes.size() / data.size());
}

void palette(std::span<const std::uint8_t> data, unsigned width) {
    auto im = w::fp8_palette::pack_matrix(data, unsigned(data.size() / width), width);
    const auto v = im.view();
    for (std::size_t k = 0; k < data.size(); ++k)
        if (v.decode(unsigned(k / width), unsigned(k % width)) != data[k])
            throw std::runtime_error("palette mismatch");
    std::printf("FP8 %zu weights %.4f bpw\n", data.size(), 8.0 * im.bytes() / data.size());
}

int main(int argc, char** argv) {
    std::vector<float> expanded(128, -0.0F);
    if (w::bf16_band::pack_expanded(expanded, 1, 128).bytes.empty()) return 1;
    expanded.back() = std::bit_cast<float>(0x3f800001U);
    if (!w::bf16_band::pack_expanded(expanded, 1, 128).bytes.empty()) return 2;
    std::vector<std::uint16_t> bf(65536);
    std::iota(bf.begin(), bf.end(), 0);
    band(bf, 256);
    for (unsigned i = 0; i < bf.size(); ++i) bf[i] = std::uint16_t(i * 7919U);
    band(bf, 256);
    std::vector<std::uint8_t> fp(65536);
    for (unsigned i = 0; i < fp.size(); ++i) fp[i] = std::uint8_t(i * 71U);
    palette(fp, 256);
    if (argc == 2) {
        strix::ds41::SafetensorsCheckpoint checkpoint(argv[1]);
        for (auto name : {"head.weight", "layers.0.ffn.gate.weight", "aligner.w2.weight"}) {
            const auto* t = checkpoint.find(name);
            if (!t || t->dtype != "BF16") throw std::runtime_error(name);
            bf.resize(t->bytes / 2);
            checkpoint.read(*t, reinterpret_cast<std::uint8_t*>(bf.data()));
            std::puts(name);
            band(bf, unsigned(t->shape.back()));
        }
        for (auto name : {"layers.0.attn.wq_a", "layers.0.attn.wq_b", "layers.0.attn.wkv",
                          "layers.0.attn.wo_a", "layers.0.attn.wo_b", "layers.0.ffn.shared_experts.w1",
                          "layers.0.ffn.shared_experts.w2", "layers.0.ffn.shared_experts.w3", "layers.1.engram.wkv"}) {
            const auto* t = checkpoint.find(std::string(name) + ".weight");
            if (!t) throw std::runtime_error(name);
            auto tensor = strix::ds41::read_fp8_tensor(checkpoint, name, t->shape[0], t->shape[1]);
            std::puts(name);
            palette({tensor.bytes.data(), tensor.rows * tensor.width}, unsigned(tensor.width));
        }
    }
}
