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
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::serve::lane_state_file {

// The same framing in memory, for an owner that publishes the bytes itself (a saved turn's attachments).
[[nodiscard]] inline std::vector<std::byte> encode(const std::string& layout, std::span<const std::uint8_t> bytes) {
    session::state_image::Image image;
    image.layout = layout;
    session::state_image::Region region;
    region.name = "lane";
    region.bytes.resize(bytes.size());
    if (!bytes.empty()) std::memcpy(region.bytes.data(), bytes.data(), bytes.size());
    image.regions.push_back(std::move(region));
    return session::state_image::encode(image);
}

[[nodiscard]] inline std::vector<std::uint8_t> decode(std::span<const std::byte> raw, const std::string& layout) {
    const auto image = session::state_image::decode(raw, layout);
    if (image.regions.size() != 1U || image.regions.front().name != "lane")
        throw std::runtime_error("lane state file: not one lane region");
    const auto& region = image.regions.front().bytes;
    std::vector<std::uint8_t> out(region.size());
    if (!region.empty()) std::memcpy(out.data(), region.data(), region.size());
    return out;
}

inline void write(const std::string& file, const std::string& layout, std::span<const std::uint8_t> bytes) {
    session::checkpoint_io::atomic_write(file, encode(layout, bytes));
}

[[nodiscard]] inline std::vector<std::uint8_t> read(const std::string& file, const std::string& layout) {
    std::vector<std::uint8_t> raw;
    session::checkpoint_io::read(file, raw, session::checkpoint_io::DirectIo::buffered, false);
    return decode(std::as_bytes(std::span(raw)), layout);
}

} // namespace strix::serve::lane_state_file
