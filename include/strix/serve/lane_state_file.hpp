#pragma once
// One rank's share of a cohort lane state on disk (the shared KV home's disk tier, CohortLaneStore::save_turn):
// strix-state-image/v1 (session/state_image.hpp: magic, the backend's layout key, per-region and whole-file
// checksums) with one region "lane" holding the backend's encoded share; published atomically
// (session/checkpoint_io.hpp). read() refuses another layout key, a short or corrupt file (std::runtime_error).
#include "strix/session/checkpoint_io.hpp"
#include "strix/session/state_image.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace strix::serve::lane_state_file {

struct FileDigest {
    std::uint64_t bytes = 0;
    std::uint64_t fnv = 0;
};

// Format, layout, size, or checksum corruption of an on-disk lane state file
// (distinct from transient filesystem I/O, missing-file, or allocation failures).
struct CorruptError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The same framing in memory, for an owner that publishes the bytes itself (a saved turn's attachments).
[[nodiscard]] inline std::vector<std::byte> encode_digested(std::string_view layout,
                                                            std::span<const std::uint8_t> bytes,
                                                            std::uint64_t* out_whole_fnv = nullptr) {
    return session::state_image::encode_single_region(layout, "lane", std::as_bytes(bytes), out_whole_fnv);
}

[[nodiscard]] inline std::vector<std::byte> encode(const std::string& layout, std::span<const std::uint8_t> bytes) {
    return encode_digested(layout, bytes, nullptr);
}

[[nodiscard]] inline std::vector<std::uint8_t> decode_verified(std::span<const std::byte> raw,
                                                               std::string_view layout,
                                                               std::optional<std::uint64_t> expected_fnv = std::nullopt,
                                                               std::uint64_t* out_whole_fnv = nullptr) {
    std::uint64_t whole_fnv = 0;
    std::vector<std::uint8_t> out;
    try {
        out = session::state_image::decode_single_region_u8(raw, layout, "lane", &whole_fnv);
    } catch (const std::runtime_error& ex) {
        throw CorruptError(ex.what());
    }
    if (expected_fnv && whole_fnv != *expected_fnv)
        throw CorruptError("lane state file: whole-file digest mismatch");
    if (out_whole_fnv) *out_whole_fnv = whole_fnv;
    return out;
}

[[nodiscard]] inline std::vector<std::uint8_t> decode(std::span<const std::byte> raw, const std::string& layout) {
    return decode_verified(raw, layout, std::nullopt, nullptr);
}

[[nodiscard]] inline FileDigest write_digested(const std::string& file, std::string_view layout,
                                               std::span<const std::uint8_t> bytes) {
    std::uint64_t whole_fnv = 0;
    const auto encoded = encode_digested(layout, bytes, &whole_fnv);
    session::checkpoint_io::atomic_write(file, encoded);
    return {encoded.size(), whole_fnv};
}

inline void write(const std::string& file, const std::string& layout, std::span<const std::uint8_t> bytes) {
    (void)write_digested(file, layout, bytes);
}

[[nodiscard]] inline std::vector<std::uint8_t> read_verified(const std::string& file, std::string_view layout,
                                                             std::uint64_t expected_bytes,
                                                             std::uint64_t expected_fnv) {
    std::error_code ec;
    const auto disk_bytes = std::filesystem::file_size(std::filesystem::path(file), ec);
    if (!ec && disk_bytes != expected_bytes)
        throw CorruptError("lane state file: byte size differs from manifest");
    std::vector<std::uint8_t> raw;
    session::checkpoint_io::read(file, raw, session::checkpoint_io::DirectIo::buffered, false);
    if (raw.size() != expected_bytes)
        throw CorruptError("lane state file: byte size differs from manifest");
    return decode_verified(std::as_bytes(std::span(raw)), layout, expected_fnv);
}

[[nodiscard]] inline std::vector<std::uint8_t> read(const std::string& file, const std::string& layout) {
    std::vector<std::uint8_t> raw;
    session::checkpoint_io::read(file, raw, session::checkpoint_io::DirectIo::buffered, false);
    return decode(std::as_bytes(std::span(raw)), layout);
}

} // namespace strix::serve::lane_state_file
