#include "hy4/exl3_pack.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using strix::hy4::exl3::Pack;
namespace hy4_probe {
void run(const fs::path&, Pack, std::ostream&);
}

namespace {
const std::string qa = "model.layers.0.self_attn.q_a_proj";
const std::string gate = "model.layers.3.mlp.experts.17.gate_proj";
const std::string marker("\x2d\xd1\xdc\x83", 4);

struct Shard {
    std::string header, data, owners;
    void add(const std::string& key, std::string dtype, std::string shape, std::string bytes) {
        const auto start = data.size();
        data += bytes;
        if (start) header += ",";
        header += "\"" + key + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + shape +
                  "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size()) + "]}";
        owners += (start ? ",\"" : "\"") + key + "\":\"a.safetensors\"";
    }
    void write(const fs::path& path) const {
        std::string json = "{" + header + "}";
        json.resize((json.size() + 15) / 8 * 8, ' ');
        std::ofstream f(path, std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        for (unsigned i = 0; i < 8; ++i) f.put(static_cast<char>(std::uint64_t(json.size()) >> (8 * i)));
        f << json << data;
    }
};

void test(const fs::path& root, Pack pack, const std::string& fault) {
    const bool small = pack == Pack::bpw365;
    const int words = small != (fault == "swapped") ? 56 : 64;
    Shard a, b;
    a.add(qa + ".trellis", "I16", fault == "overflow" ? "9223372036854775807,3,96" : "2,1,96", std::string(384, 'q'));
    a.add(gate + ".trellis", "I16", "1,1," + std::to_string(words), std::string(2U * unsigned(words), 'g'));
    for (const auto& stem : {qa, gate}) {
        if (stem == qa && fault == "missing") continue;
        const bool wide = stem == qa && fault != "scale";
        b.add(stem + ".suh", "F16", wide ? "32" : "16", std::string(wide ? 64 : 32, 's'));
        b.add(stem + ".svh", "F16", "16", std::string(32, 'v'));
        b.add(stem + ".mul1", "I32", fault == "scalar" ? "1" : "", fault == "marker" ? "oops" : marker);
    }
    if (fault == "duplicate") b.add(qa + ".suh", "F16", "16", std::string(32, 's'));
    if (fault == "cross") b.add(qa + ".trellis", "I16", "1,1,96", std::string(192, 't'));
    a.write(root / "a.safetensors");
    b.write(root / "b.safetensors");
    Shard sidecar;
    sidecar.add("model.layers.1.engram_layer.trellis", "I16", "2,31", std::string(124, 'e'));
    sidecar.write(root / "engram.safetensors");
    if (fault == "short") fs::resize_file(root / "a.safetensors", fs::file_size(root / "a.safetensors") - 1);
    const auto index = root / "model.safetensors.index.json";
    if (fault == "conflict") a.owners.replace(1, 5, "wrong");
    if (small || fault == "conflict")
        std::ofstream(index) << "{\"metadata\":{\"total_size\":" << a.data.size() << "},\"weight_map\":{" << a.owners << "}}";
    else fs::remove(index);
    std::ostringstream out;
    try {
        hy4_probe::run(root, pack, out);
    } catch (const std::runtime_error&) {
        if (!fault.empty()) return;
        throw;
    }
    if (!fault.empty()) throw std::runtime_error("accepted " + fault);
    const auto base = fs::file_size(root / "a.safetensors") - a.data.size();
    if (out.str().find(qa + ".trellis shard=a.safetensors dtype=I16 shape=[2,1,96] range=[" +
                       std::to_string(base) + "," + std::to_string(base + 384) +
                       ") sampled=192 fnv1a64=ae3e33e0ac6d0a65") == std::string::npos ||
        out.str().find("sampled=62 ") == std::string::npos ||
        out.str().find("sampled=" + std::to_string(words * 2)) == std::string::npos)
        throw std::runtime_error("incorrect sample report");
}
} // namespace

int main() try {
    const fs::path root = "hy4-probe-fixture";
    if (!fs::create_directory(root)) throw std::runtime_error("fixture already exists");
    struct Cleanup { fs::path path; ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); } } cleanup{root};
    for (auto pack : {Pack::bpw365, Pack::bpw418})
        for (auto fault : {"", "short", "marker", "swapped", "missing", "duplicate", "cross", "conflict",
                           "overflow", "scale", "scalar"})
            test(root, pack, fault);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
