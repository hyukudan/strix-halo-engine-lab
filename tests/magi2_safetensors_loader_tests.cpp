#include "strix/models/magi2/magi2_safetensors_loader.hpp"

#include <cassert>
#include <chrono>
#include <iostream>

namespace {
namespace fs = std::filesystem;
using strix::magi2::safetensors::load;

struct Fixture {
    fs::path dir = fs::temp_directory_path() /
        ("magi2-loader-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() {
        if (!fs::create_directory(dir))
            throw std::runtime_error("fixture directory unavailable");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void shard(const fs::path& path, std::string json, std::size_t payload) {
    while (json.size() % 8)
        json += ' ';
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    std::uint64_t n = json.size();
    for (unsigned i = 0; i < 8; ++i, n >>= 8)
        out.put(static_cast<char>(n & 255));
    out << json << std::string(payload, 'x');
}

std::string change(std::string text, const std::string& from, const std::string& to) {
    return text.replace(text.find(from), from.size(), to);
}

template<class F> void rejects(F action) {
    try {
        action();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::logic_error("accepted corrupt input");
}

void synthetic() {
    Fixture fixture;
    const auto& dir = fixture.dir;
    const auto index = dir / "model.safetensors.index.json";
    const auto a = dir / "a.safetensors", b = dir / "b.safetensors";
    const std::string manifest = R"({"metadata":{"total_size":41},"weight_map":{
        "p.weight":"a.safetensors","p.comfy_quant":"a.safetensors",
        "p.weight_scale":"b.safetensors","p.weight_scale_2":"b.safetensors"}})";
    const std::string first = R"({
        "p.comfy_quant":{"dtype":"U8","shape":[19],"data_offsets":[0,19]},
        "p.weight":{"dtype":"U8","shape":[2,8],"data_offsets":[19,35]}})";
    const std::string second = R"({
        "p.weight_scale_2":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
        "p.weight_scale":{"dtype":"F8_E4M3","shape":[2,1],"data_offsets":[4,6]}})";
    std::ofstream(index) << manifest;
    shard(a, first, 35);
    shard(b, second, 6);
    const auto cp = load(dir);
    assert(cp.shards == 2 && cp.payload == 41 && cp.tensors.size() == 4);
    const auto& v = cp.projections.at("p.weight");
    assert(v.rows() == 2 && v.columns() == 16 && v.matrices() == 1);
    assert(v.codes.file == a && v.scales.file == b && v.secondary.size == 4);
    std::vector<std::byte> mapping(static_cast<std::size_t>(fs::file_size(a)));
    assert(v.codes.bytes(mapping).data() + 16 == mapping.data() + mapping.size());
    mapping.pop_back();
    rejects([&] { (void)v.codes.bytes(mapping); });
    auto scan = [&] { (void)load(dir); };
    for (const auto& bad : {change(manifest, "41", "40"),
                            change(manifest, "41", R"(41,"total_size":41)"),
                            change(manifest, "a.safetensors", "b.safetensors"),
                            change(manifest, "a.safetensors", "../a.safetensors")}) {
        std::ofstream(index) << bad;
        rejects(scan);
    }
    std::ofstream(index) << manifest;
    for (const auto& bad : {change(first, "2,8", "4,4"),
                            change(first, "2,8", "18446744073709551615,2"),
                            change(first, "19,35", "18,34"),
                            change(first, "19,35", "19,36"),
                            change(first, "[19]", R"([19],"shape":[19])"),
                            change(first, "U8", "I8")}) {
        shard(a, bad, 35);
        rejects(scan);
    }
    shard(a, first, 35);
    shard(b, change(second, "2,1", "1,2"), 6);
    rejects(scan);
    shard(b, change(change(second, "0,4", "2,6"), "4,6", "0,2"), 6);
    rejects(scan);
    shard(b, second, 5);
    rejects(scan);
    fs::resize_file(b, 12);
    rejects(scan);
    fs::resize_file(b, 3);
    rejects(scan);
}

void real_scan(const fs::path& dir) {
    const auto cp = load(dir);
    assert(cp.shards == 41 && cp.tensors.size() == 1984 && cp.payload == strix::magi2::tensor_bytes);
    assert(cp.f32 == 856 && cp.projections.size() == 376);
    std::uint64_t codes{}, scales{}, records{}, banks{};
    for (const auto& [key, v] : cp.projections) {
        codes += v.codes.size;
        scales += v.scales.size;
        records += v.comfy_quant.size;
        if (v.codes.shape.size() == 3) {
            assert(v.matrices() == strix::magi2::experts_per_layer);
            ++banks;
        }
    }
    assert(banks == 72 && codes == 240987930624ULL && scales == 30123491328ULL && records == 8656);
    std::cout << cp.shards << " shards, " << cp.tensors.size() << " tensors, "
              << cp.payload << " payload bytes (headers only)\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2)
        real_scan(argv[1]);
    else
        synthetic();
}
