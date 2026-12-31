#pragma once
#include "strix/models/magi2/magi2_turbovaed.hpp"

#include <filesystem>
#include <fstream>
#include <string>

namespace magi2_fixtures {
namespace fs = std::filesystem;
// Sparse fixtures exercise the export sizes without writing model payloads.
inline void archive(const fs::path& path, const std::string& entry, std::uintmax_t bytes) {
    std::string h(30, 0);
    h.replace(0, 4, "PK\x03\x04");
    h[26] = static_cast<char>(entry.size());
    std::ofstream(path, std::ios::binary) << h << entry << "\x80\x02";
    fs::resize_file(path, bytes);
}

static void tensors(const fs::path& path, const std::string& json, std::uintmax_t bytes) {
    std::ofstream out(path, std::ios::binary);
    auto n = static_cast<std::uint64_t>(json.size());
    for (int i = 0; i < 8; ++i, n >>= 8) out.put(static_cast<char>(n & 255));
    out << json;
    out.close();
    fs::resize_file(path, 8 + json.size() + bytes);
}

inline void turbo(const fs::path& path, std::string dtype = "F32", bool swap_channels = false) {
    std::string json = "{";
    std::uint64_t start = 0;
    for (const auto& [key, dims] : strix::magi2::turbo_detail::layout()) {
        if (start) json += ",";
        json += "\"" + key + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        std::uint64_t bytes = 4;
        auto shape = dims;
        if (swap_channels && key == "decoder.conv_in.conv.weight")
            std::swap(shape[0], shape[1]);
        for (auto dim : shape) {
            bytes *= dim;
            json += std::to_string(dim) + ",";
        }
        json.pop_back();
        json += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(start + bytes) + "]}";
        start += bytes;
    }
    tensors(path, json + "}", start);
}

} // namespace magi2_fixtures
