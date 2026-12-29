#include "strix/models/magi2/magi2_dit_weights.hpp"

#include <cassert>
#include <chrono>
#include <sstream>

namespace {
namespace fs = std::filesystem;
using namespace strix::magi2;
using Shape = std::vector<Bytes>;

struct Fixture {
    fs::path dir = fs::temp_directory_path() /
        ("magi2-dit-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() {
        if (!fs::create_directory(dir))
            throw std::runtime_error("could not create fixture");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }

    Bytes write(bool bad_shape, bool bad_dtype) const {
        std::ostringstream json, index;
        json << '{';
        index << R"({"weight_map":{)";
        Bytes pos = 0;
        auto add = [&](const std::string& name, std::string dtype, Shape shape) {
            if (pos) {
                json << ',';
                index << ',';
            }
            if (bad_shape && name == "block.layers.39.attention.linear_g.weight")
                std::swap(shape[0], shape[1]);
            if (bad_dtype && name == "block.layers.37.mlp.moe_mlp.W_down.weight_scale")
                dtype = "U8";
            index << '"' << name << R"(":"dit.safetensors")";
            json << '"' << name << R"(":{"dtype":")" << dtype << R"(","shape":[)";
            Bytes size = dtype == "F32" ? 4 : 1;
            for (std::size_t i = 0; i < shape.size(); ++i) {
                json << (i ? "," : "") << shape[i];
                size *= shape[i];
            }
            json << "],\"data_offsets\":[" << pos << ',' << pos + size << "]}";
            pos += size;
        };
        // Put all F32 values first to preserve alignment after odd-sized records.
        std::map<std::string, Shape> packed;
        dit::detail::visit_weights([&](const std::string& name, Shape shape) {
            add(name, "F32", shape);
        }, [&](const std::string& name, Bytes rows, Bytes cols, Bytes n) {
            Shape dims;
            if (n > 1)
                dims.push_back(n);
            add(name + ".weight_scale_2", "F32", dims);
            dims.insert(dims.end(), {rows, cols / 2});
            packed[name] = dims;
        });
        for (auto [name, dims] : packed) {
            add(name + ".weight", "U8", dims);
            dims.back() /= 8;
            add(name + ".weight_scale", "F8_E4M3", dims);
            add(name + ".comfy_quant", "U8", {dims.size() == 3 ? 40u : 19u});
        }
        assert(pos == tensor_bytes);
        std::ofstream(dir / "model.safetensors.index.json")
            << index.str() << R"(},"metadata":{"total_size":)" << pos << "}}";
        auto text = json.str() + "}";
        while (text.size() % 8)
            text += ' ';
        std::ofstream file(dir / "dit.safetensors", std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        Bytes length = text.size();
        for (int i = 0; i < 8; ++i, length >>= 8)
            file.put(static_cast<char>(length & 255));
        file << text;
        // Sparse payload. Only the header and last byte are written.
        file.seekp(static_cast<std::streamoff>(pos - 1), std::ios::cur);
        file.put(0);
        return 8 + text.size();
    }
};

void check(const fs::path& dir, Bytes base = 0) {
    const auto map = dit::load_weights(dir);
    const auto& cp = map.checkpoint;
    assert(cp.payload == tensor_bytes && cp.tensors.size() == 1984);
    assert(cp.projections.size() == 376 && cp.f32 == 856);
    if (base)
        assert(cp.tensors.at("pre_adapter.audio_embedder.weight").offset == base);
    for (Bytes i = 0; i < 40; ++i) {
        const auto root = "block.layers." + std::to_string(i) + ".";
        const bool routed = i >= 2 && i <= 37;
        assert(cp.projections.at(root + "attention.linear_qkv.weight").rows() ==
               (routed ? 10240u : 30720u));
        const auto& bank = map.banks.at(i);
        assert(bank.has_value() == routed);
        if (bank) {
            assert(bank->gate_up.codes.shape == Shape({4096, 4096, 256}));
            assert(bank->down.scales.shape == Shape({4096, 512, 128}));
            assert(bank->down.secondary.size == 16384);
            assert(bank->down.codes.offset == cp.tensors.at(root + "mlp.moe_mlp.W_down.weight").offset);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        check(argv[1]);
        return 0;
    }
    Fixture fixture;
    check(fixture.dir, fixture.write(false, false));
    for (bool shape : {true, false}) {
        fixture.write(shape, !shape);
        try {
            check(fixture.dir);
            assert(false);
        } catch (const std::runtime_error& error) {
            assert(std::string_view(error.what()).find(shape ? "39.attention.linear_g.weight" :
                "37.mlp.moe_mlp.W_down.weight_scale") != std::string_view::npos);
        }
    }
}
