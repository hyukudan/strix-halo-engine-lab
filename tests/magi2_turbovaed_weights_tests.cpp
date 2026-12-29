#include "strix/models/magi2/magi2_turbovaed_weights.hpp"
#include "magi2_vae_fixtures.hpp"
#include <chrono>
#include <cstring>
#include <iostream>

namespace fs = std::filesystem;
using strix::magi2::TurboVAEDWeights;
using strix::weight::st_index::require;

static void reject(const fs::path &path, const std::string &reason) {
    try {
        TurboVAEDWeights source(path);
    } catch (const std::runtime_error &error) {
        require(std::string(error.what()).find(reason) != std::string::npos, error.what());
        return;
    }
    throw std::runtime_error("accepted invalid TurboVAED " + reason);
}

static void verify(const fs::path &path, bool synthetic) {
    TurboVAEDWeights source(path);
    const auto &h = source.header();
    require(h.tensors.size() == 80 && h.size - h.base == 428491568, "unexpected export extent");
    std::uint32_t marker = 0;
    for (const auto &[key, tensor] : h.tensors) {
        const auto raw = source.read(key);
        require(raw.size() * sizeof(float) == tensor.end - tensor.begin, key);
        if (synthetic) {
            std::vector<std::uint32_t> expected(raw.size());
            expected.front() = 0x80000000u | ++marker;
            expected.back() = 0x7fc00000u | marker;
            require(std::memcmp(raw.data(), expected.data(), raw.size() * sizeof(float)) == 0, key);
        }
    }
}

int main(int argc, char **argv) try {
    if (argc == 2) {
        verify(argv[1], false);
        return 0;
    }
    const auto dir = fs::temp_directory_path() /
                     ("turbo-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(dir), "cannot create fixture directory");
    const auto path = dir / "model.safetensors";
    try {
        magi2_fixtures::turbo(path);
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            std::uint64_t prefix{};
            file.read(reinterpret_cast<char *>(&prefix), sizeof(prefix));
            file.seekp(std::streamoff(8 + prefix));
            std::uint32_t marker = 0;
            for (const auto &[key, dims] : strix::magi2::turbo_detail::layout()) {
                std::uint64_t bytes = 4;
                for (auto dim : dims)
                    bytes *= dim;
                const auto first = 0x80000000u | ++marker;
                const auto last = 0x7fc00000u | marker;
                file.write(reinterpret_cast<const char *>(&first), 4);
                file.seekp(std::streamoff(bytes - 8), std::ios::cur);
                file.write(reinterpret_cast<const char *>(&last), 4);
            }
        }
        verify(path, true);
        // Keep byte counts valid so only the model contract rejects these.
        magi2_fixtures::turbo(path, "I32");
        reject(path, "F32");
        magi2_fixtures::turbo(path, "F32", true);
        reject(path, "shape for decoder.conv_in.conv.weight");
    } catch (...) {
        fs::remove(path);
        fs::remove(dir);
        throw;
    }
    fs::remove(path);
    fs::remove(dir);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
