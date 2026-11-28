#pragma once

#include "strix/serve/json.hpp"
#include "strix/weight/shard_name.hpp"

#include <istream>
#include <map>
#include <stdexcept>
#include <string>

namespace strix::weight {

// Model manifests may name external shards. Bindings choose how paths are
// resolved and which additional shards to enumerate.
inline std::map<std::string, std::string> read_safetensors_weight_map(
    std::istream& input, const std::string& path) {
    if (!input) throw std::runtime_error("cannot open " + path);
    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    if (size < 0 || static_cast<std::uint64_t>(size) > kSafetensorsManifestMaxBytes)
        throw std::runtime_error("safetensors index is not a readable file of at most 64 MiB: " + path);

    std::string text(static_cast<std::size_t>(size), '\0');
    input.seekg(0);
    if (!input.read(text.data(), static_cast<std::streamsize>(text.size())))
        throw std::runtime_error("cannot read " + path);

    const auto json = serve::parse_json_unique(text);
    const auto* weights = json.find("weight_map");
    if (!weights || !weights->is_object()) throw std::runtime_error("invalid weight_map: " + path);
    std::map<std::string, std::string> result;
    for (const auto& [name, value] : weights->as_object()) {
        if (!value.is_string() || value.as_string().empty())
            throw std::runtime_error("weight_map." + name + ": expected nonempty shard name in " + path);
        result.emplace(name, value.as_string());
    }
    return result;
}

}  // namespace strix::weight
