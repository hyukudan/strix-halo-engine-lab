#pragma once

#include "strix/serve/json.hpp"
#include "strix/weight/source.hpp"

#include <fstream>
#include <stdexcept>

namespace strix::weight {

namespace detail {
inline bool is_lower_sha256_hex(std::string_view s) noexcept {
    if (s.size() != 64U) return false;
    for (const char c : s) {
        const bool digit = c >= '0' && c <= '9';
        const bool hex = c >= 'a' && c <= 'f';
        if (!digit && !hex) return false;
    }
    return true;
}

inline serve::Json parse_receipt_file(const std::string& receipt) {
    std::ifstream in(receipt, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read model receipt");
    std::string text(65537, char{});
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!in.eof() || in.bad()) throw std::runtime_error("invalid or oversized model receipt");
    text.resize(static_cast<std::size_t>(in.gcount()));
    return serve::parse_json_unique(text, 65536, 1024);
}

inline const serve::Json& receipt_field(const serve::Json& json, const char* name) {
    const auto* value = json.find(name);
    if (!value) throw std::runtime_error(std::string("missing receipt field ") + name);
    return *value;
}

inline std::string digest_hex(const Digest256& digest) {
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    actual.reserve(64U);
    for (const auto byte : digest.bytes) {
        actual += hex[byte >> 4];
        actual += hex[byte & 15];
    }
    return actual;
}
}  // namespace detail

// Reads and validates the admitted SHA-256 recorded in a model receipt (without hashing the model file yet).
inline std::string read_receipt_sha256(const std::string& receipt) {
    const auto json = detail::parse_receipt_file(receipt);
    const std::string sha = detail::receipt_field(json, "sha256").as_string();
    if (!detail::receipt_field(json, "match").as_bool() || !detail::is_lower_sha256_hex(sha) ||
        detail::receipt_field(json, "admitted_sha256").as_string() != sha)
        throw std::runtime_error("model receipt does not carry a valid admitted SHA-256");
    return sha;
}

// Keep this file open through all downstream opens. Its key is the expected
// identity for readers which need their own (e.g. direct I/O) handles.
inline std::shared_ptr<const Source> admit_file(const std::string& path, const std::string& receipt,
                                                std::uint64_t bytes, std::string_view sha256) {
    const auto json = detail::parse_receipt_file(receipt);
    std::shared_ptr<const Source> file;
    if (auto status = open_source(path, file); !status) throw std::runtime_error(status.detail);
    if (!source_file_key(*file) || file->size() != bytes || !detail::receipt_field(json, "match").as_bool() ||
        detail::receipt_field(json, "bytes").number_source() != std::to_string(bytes) ||
        detail::receipt_field(json, "mtime_ns").number_source() != std::to_string(source_mtime_ns(*file)) ||
        detail::receipt_field(json, "sha256").as_string() != sha256 ||
        detail::receipt_field(json, "admitted_sha256").as_string() != sha256)
        throw std::runtime_error("model receipt does not match the admitted file");
    if (detail::digest_hex(file->identity()) != sha256) throw std::runtime_error("model content SHA-256 mismatch");
    return file;
}

// Admits a file against its own receipt (bytes, mtime_ns, match=true, matching sha256/admitted_sha256) and verifies
// the open file's full SHA-256 against that receipt. Used for checkpoints without a single compiled-in release pin
// (e.g. DeepSeek-V4.1-Flash-1214). Explicit trust_metadata skips only the content read for trusted local files.
inline std::shared_ptr<const Source> admit_file_from_receipt(const std::string& path, const std::string& receipt,
                                                             std::string* sha256_out = nullptr, bool trust_metadata = false) {
    const auto json = detail::parse_receipt_file(receipt);
    const std::string sha = detail::receipt_field(json, "sha256").as_string();
    std::shared_ptr<const Source> file;
    if (auto status = open_source(path, file); !status) throw std::runtime_error(status.detail);
    const std::uint64_t bytes = file->size();
    if (!source_file_key(*file) || bytes == 0U || !detail::receipt_field(json, "match").as_bool() ||
        !detail::is_lower_sha256_hex(sha) || detail::receipt_field(json, "admitted_sha256").as_string() != sha ||
        detail::receipt_field(json, "bytes").number_source() != std::to_string(bytes) ||
        detail::receipt_field(json, "mtime_ns").number_source() != std::to_string(source_mtime_ns(*file)))
        throw std::runtime_error("model receipt does not match the admitted file");
    const std::string actual = trust_metadata ? sha : detail::digest_hex(file->identity());
    if (actual != sha) throw std::runtime_error("model content SHA-256 mismatch");
    if (sha256_out != nullptr) *sha256_out = actual;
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
