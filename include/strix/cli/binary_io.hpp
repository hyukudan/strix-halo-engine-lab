#pragma once

#include "strix/fnv.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::cli {

[[nodiscard]] inline std::vector<std::byte> read_bytes(const std::string& path, std::uint64_t max_bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const auto size = static_cast<std::uint64_t>(in.tellg());
    if (size > max_bytes) throw std::invalid_argument(path + " is larger than " + std::to_string(max_bytes) + " bytes");
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("short read of " + path);
    return bytes;
}

template<class T>
void write_values(const std::string& path, const std::vector<T>& values) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + path);
}

// Historical CLI logits receipt. Fold the low byte first and keep the
// original seed, including its nonstandard offset basis.
[[nodiscard]] inline std::uint64_t logits_fnv(std::span<const float> values) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const float value : values) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (unsigned shift = 0; shift < 32U; shift += 8U)
            hash = host_fnv::byte(hash, static_cast<unsigned char>(bits >> shift));
    }
    return hash;
}

} // namespace strix::cli
