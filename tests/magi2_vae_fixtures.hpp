#pragma once

#include <filesystem>
#include <fstream>
#include <string>

namespace magi2_fixtures {
namespace fs = std::filesystem;
// Sparse fixtures exercise the export sizes without writing model payloads.
static void archive(const fs::path& path, const std::string& entry, std::uintmax_t bytes) {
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

static void turbo(const fs::path& path) {
    std::string json = R"({"decoder.conv_in.conv.weight":{"dtype":"F32","shape":[512,48,3,3,3],"data_offsets":[0,2654208]})";
    int start = 2654208;
    for (int i = 1; i < 80; ++i) {
        const int end = i == 79 ? 428491568 : start + 4;
        json += ",\"decoder." + std::to_string(i) + "\":{\"dtype\":\"F32\",\"shape\":[" +
                std::to_string((end - start) / 4) + "],\"data_offsets\":[" +
                std::to_string(start) + "," + std::to_string(end) + "]}";
        start = end;
    }
    tensors(path, json + "}", 428491568);
}

} // namespace magi2_fixtures
