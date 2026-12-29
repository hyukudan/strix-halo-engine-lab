#pragma once

#include "core/sha256.hpp"
#include "strix/models/magi2/magi2_geometry.hpp"
#include "strix/models/magi2/magi2_st_index.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::magi2 {
inline constexpr unsigned shard_count = 41;

inline std::map<std::string, std::string> read_sha256sums(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("cannot open " + path.string());
    std::map<std::string, std::string> sums;
    std::string line;
    while (std::getline(input, line)) {
        if (line.ends_with('\r'))
            line.pop_back();
        if (line.empty() || line.starts_with('#'))
            continue;
        auto name = line.find_first_not_of(" \t", 64);
        if (name == line.npos || name == 64 ||
            line.find_first_not_of("0123456789abcdefABCDEF") != 64)
            throw std::runtime_error("invalid SHA256SUMS line");
        if (line[name] == '*')
            ++name;
        if (line.compare(name, 2, "./") == 0)
            name += 2;
        auto digest = line.substr(0, 64);
        for (char& c : digest)
            if (c >= 'A' && c <= 'F')
                c = static_cast<char>(c - 'A' + 'a');
        if (name == line.size() || !sums.emplace(line.substr(name), digest).second)
            throw std::runtime_error("empty or duplicate SHA256SUMS filename");
    }
    if (!input.eof() || input.bad())
        throw std::runtime_error("error reading SHA256SUMS");
    return sums;
}

struct ShardVerification {
    std::string prefix = "model";
    Bytes expected_bytes = tensor_bytes;
    bool verify_sha256 = false;
};

// Build the index only from complete shards. If present, the checkpoint's
// weight map must agree with every tensor discovered on disk.
inline Index verify_shards(const std::filesystem::path& directory,
                           const ShardVerification& options = {}) {
    namespace fs = std::filesystem;
    using weight::st_index::require;
    const auto& prefix = options.prefix;
    require(!prefix.empty() && prefix.find_first_of("/\\:") == prefix.npos, "invalid shard prefix");
    std::vector<std::string> names;
    for (unsigned i = 1; i <= shard_count; ++i) {
        auto number = std::to_string(i);
        number.insert(0, 5 - number.size(), '0');
        names.push_back(prefix + "-" + number + "-of-00041.safetensors");
        require(fs::is_regular_file(directory / names.back()), "missing shard " + names.back());
    }
    for (const auto& entry : fs::directory_iterator(directory)) {
        const auto name = entry.path().filename().string();
        if (name.starts_with(prefix + "-") && name.ends_with(".safetensors"))
            require(std::find(names.begin(), names.end(), name) != names.end(), "unexpected shard " + name);
    }

    Index result;
    for (const auto& name : names) {
        std::string reason;
        auto h = try_header(directory / name, reason);
        require(h.has_value(), name + ": " + reason);
        require(!h->tensors.empty(), "empty shard " + name);
        const Bytes payload = h->size - h->base;
        require(payload <= options.expected_bytes - result.total_size, "excess payload in " + name);
        result.total_size += payload;
        for (const auto& [key, tensor] : h->tensors)
            require(result.weight_map.emplace(key, name).second, "duplicate tensor " + key);
    }
    require(result.total_size == options.expected_bytes, "wrong aggregate tensor size");
    const auto index_path = directory / (prefix + ".safetensors.index.json");
    if (fs::exists(index_path)) {
        const auto declared = index(index_path);
        require(declared.weight_map == result.weight_map, "index weight map mismatch");
        require(!declared.total_size || declared.total_size == result.total_size, "index size mismatch");
    }

    // Check coverage before starting any expensive whole-file reads.
    if (options.verify_sha256) {
        const auto sums = read_sha256sums(directory / "SHA256SUMS");
        for (const auto& name : names)
            require(sums.contains(name), "missing SHA-256 for " + name);
        for (const auto& name : names)
            require(core::sha256_file_hex((directory / name).string()) == sums.at(name),
                    "SHA-256 mismatch for " + name);
    }
    return result;
}
} // namespace strix::magi2
