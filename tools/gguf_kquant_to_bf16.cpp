#include "strix/ggml_dequant.hpp"
#include "strix/gguf_writer.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>

namespace gg = strix::gguf;
namespace dq = strix::ggml_dequant;

static bool kquant(std::uint32_t type) {
    return type == 12 || type == 13 || type == 14;
}

int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little);
    if (argc != 3) throw std::invalid_argument("usage: gguf_kquant_to_bf16 INPUT.gguf OUTPUT.gguf");
    if (std::filesystem::exists(argv[2])) throw std::invalid_argument("output already exists");

    const auto source = gg::read_file(argv[1]);
    std::vector<gg::OutTensor> tensors;
    bool converted = false;
    for (const auto& t : source.tensors) {
        const bool expand = kquant(t.ggml_type);
        converted |= expand;
        auto bytes = t.byte_size;
        if (expand) {
            const auto blocks = bytes / dq::row_bytes(t.ggml_type, 256);
            if (blocks > UINT64_MAX / 512) throw std::overflow_error("expanded tensor too large");
            bytes = blocks * 512;
        }
        tensors.push_back({t.name, t.dimensions, expand ? 30U : t.ggml_type, bytes});
    }
    if (!converted) throw std::invalid_argument("no Q4_K/Q5_K/Q6_K tensors");
    constexpr std::uint32_t mostly_bf16 = 32;
    std::vector<gg::ExtraKv> extra;
    const bool replace = source.find_metadata("general.file_type") != nullptr;
    if (!replace) extra.push_back({"general.file_type", true, mostly_bf16, {}});
    // The Qwen loader requires an explicit zero for trunk-only checkpoints.
    const auto* arch = source.find_metadata("general.architecture");
    if (arch && arch->string_value == "qwen35" && !source.find_metadata("qwen35.nextn_predict_layers")) {
        for (const auto& t : source.tensors)
            if (t.name.find(".nextn.") != std::string::npos)
                throw std::invalid_argument("missing MTP layer count for nextn tensors");
        extra.push_back({"qwen35.nextn_predict_layers", true, 0, {}});
    }

    gg::PackWriter writer(argv[2], argv[1], source, std::move(tensors), extra,
                          replace ? std::optional{mostly_bf16} : std::nullopt);
    std::ifstream input(argv[1], std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    constexpr std::size_t chunk = 256 * 1024;
    std::vector<std::byte> raw(chunk);
    std::vector<float> decoded(chunk);
    std::vector<std::uint16_t> bf16(chunk);
    for (const auto& t : source.tensors) {
        input.seekg(static_cast<std::streamoff>(t.absolute_offset));
        const bool expand = kquant(t.ggml_type);
        const auto limit = expand ? dq::row_bytes(t.ggml_type, chunk) : chunk;
        for (auto left = t.byte_size; left;) {
            const auto n = std::min<std::uint64_t>(left, limit);
            input.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n));
            left -= n;
            if (!expand) {
                writer.append(raw.data(), n);
                continue;
            }
            const auto count = n / dq::row_bytes(t.ggml_type, 256) * 256;
            dq::dequantize_row(t.ggml_type, {raw.data(), n}, {decoded.data(), count});
            for (std::size_t i = 0; i < count; ++i) {
                if (!std::isfinite(decoded[i])) throw std::runtime_error("nonfinite value in " + t.name);
                bf16[i] = strix::numeric::bf16_bits::float_to_bf16(decoded[i]);
            }
            writer.append(bf16.data(), count * 2);
        }
        writer.finish_tensor();
    }
    std::cout << "bytes=" << writer.close() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
