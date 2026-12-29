#pragma once

#include <optional>
#include "strix/weight/safetensors_index.hpp"

namespace strix::magi2 {
using weight::st_index::Header;
using weight::st_index::Index;
using weight::st_index::Tensor;
using weight::st_index::header;
using weight::st_index::index;

// Scan independent shards during download. Never publish a partial tensor map.
inline std::optional<Header> try_header(const std::filesystem::path& path, std::string& reason) {
    reason.clear();
    try {
        return header(path);
    } catch (const std::runtime_error& error) {
        reason = error.what();
        return std::nullopt;
    }
}
} // namespace strix::magi2
