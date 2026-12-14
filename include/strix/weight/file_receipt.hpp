#pragma once

#include "strix/serve/json.hpp"
#include "strix/weight/source.hpp"

#include <fstream>
#include <stdexcept>

namespace strix::weight {

// Keep this file open through all downstream opens. Its key is the expected
// identity for readers which need their own (e.g. direct I/O) handles.
inline std::shared_ptr<const Source> admit_file(const std::string& path, const std::string& receipt,
                                                std::uint64_t bytes, std::string_view sha256) {
    std::ifstream in(receipt, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read model receipt");
    std::string text(65537, char{});
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!in.eof() || in.bad()) throw std::runtime_error("invalid or oversized model receipt");
    text.resize(static_cast<std::size_t>(in.gcount()));
    const auto json = serve::parse_json_unique(text, 65536, 1024);
    const auto field = [&](const char* name) -> const serve::Json& {
        const auto* value = json.find(name);
        if (!value) throw std::runtime_error(std::string("missing receipt field ") + name);
        return *value;
    };
    std::shared_ptr<const Source> file;
    if (auto status = open_source(path, file); !status) throw std::runtime_error(status.detail);
    if (!source_file_key(*file) || file->size() != bytes || !field("match").as_bool() ||
        field("bytes").number_source() != std::to_string(bytes) ||
        field("mtime_ns").number_source() != std::to_string(source_mtime_ns(*file)) ||
        field("sha256").as_string() != sha256 || field("admitted_sha256").as_string() != sha256)
        throw std::runtime_error("model receipt does not match the admitted file");
    const auto digest = file->identity();
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    for (const auto byte : digest.bytes) {
        actual += hex[byte >> 4];
        actual += hex[byte & 15];
    }
    if (actual != sha256) throw std::runtime_error("model content SHA-256 mismatch");
    return file;
}

// Explicit post-run verification must read the held file again. In
// particular, a FILE-only unit has no cached copy to compare to its source.
inline void verify_admitted_file(const std::shared_ptr<const Source>& file) {
    if (!file) throw std::invalid_argument("missing admitted source");
    const auto expected = file->identity();
    Digest256 actual{};
    if (auto status = digest_slice({file, {0, file->size()}}, actual); !status)
        throw std::runtime_error(status.detail);
    if (expected.bytes != actual.bytes) throw std::runtime_error("model content changed after admission");
    (void)source_mtime_ns(*file);
}

}  // namespace strix::weight
