#include "strix/models/magi2/magi2_shard_verify.hpp"

#include <chrono>
#include <iostream>
#include <string_view>

namespace fs = std::filesystem;
using namespace strix::magi2;

namespace {
struct Fixture {
    fs::path dir = fs::temp_directory_path() /
        ("magi2-verify-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() {
        if (!fs::create_directory(dir))
            throw std::runtime_error("cannot create fixture");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void write(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << data;
    out.close();
}

std::string shard(std::string json, std::string payload) {
    while (json.size() % 8)
        json += ' ';
    std::string prefix;
    for (unsigned shift = 0; shift < 64; shift += 8)
        prefix += static_cast<char>((Bytes(json.size()) >> shift) & 255);
    return prefix + json + payload;
}

void rejects(auto action, std::string_view expected) {
    try {
        action();
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(expected) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("expected rejection for " + std::string(expected));
}
} // namespace

int main() try {
    Fixture fixture;
    const auto& dir = fixture.dir;
    const auto first = dir / "model-00001-of-00041.safetensors";
    const auto manifest = dir / "SHA256SUMS";
    std::string sums, original;
    std::string json = R"({"metadata":{"total_size":82},"weight_map":{)";
    for (unsigned i = 1; i <= 41; ++i) {
        const auto id = std::to_string(i);
        const auto name = "model-" + std::string(5 - id.size(), '0') + id + "-of-00041.safetensors";
        const auto data = shard("{\"w" + id + R"(":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})", "ab");
        write(dir / name, data);
        if (i == 1)
            original = data;
        else
            json += ',';
        json += "\"w" + id + "\":\"" + name + "\"";
        sums += strix::core::sha256_hex(data.data(), data.size()) + (i == 1 ? " *" : "  ./") + name + "\r\n";
    }
    const auto index_file = dir / "model.safetensors.index.json";
    write(index_file, json + "}}");
    ShardVerification options{"model", 82, false};
    auto verify = [&] { return verify_shards(dir, options); };
    if (verify().weight_map.size() != 41)
        throw std::runtime_error("wrong inventory");
    rejects([&] { verify_shards(dir); }, "aggregate");
    options.verify_sha256 = true;
    write(manifest, sums);
    if (verify().total_size != 82)
        throw std::runtime_error("wrong payload size");
    write(manifest, std::string(64, '0') + sums.substr(64));
    rejects(verify, "SHA-256 mismatch");
    write(manifest, sums + sums);
    rejects(verify, "duplicate SHA256SUMS");
    write(manifest, sums.substr(sums.find('\n') + 1));
    rejects(verify, "missing SHA-256");
    write(manifest, sums);
    write(first, original.substr(0, original.size() - 1) + "c");
    rejects(verify, "SHA-256 mismatch");
    write(first, original.substr(0, original.size() - 1));
    rejects(verify, "incomplete payload");
    write(first, original + "x");
    rejects(verify, "trailing bytes");
    write(first, shard(R"({"w1":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "ab"));
    rejects(verify, "gap or overlap");
    write(first, shard("{", "ab"));
    rejects(verify, "invalid JSON");
    write(first, original);
    write(index_file, R"({"weight_map":{"w1":"wrong"}})");
    rejects(verify, "weight map mismatch");
    fs::remove(first);
    rejects(verify, "missing shard");
    std::cout << "PASS MAGI-2 shard verification\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
