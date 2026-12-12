#pragma once
// Shared image / clip wire policy. The communicator owns host pipelines,
// integrity, route selection and GPU-direct lifetimes.
#include "strix/env_flags.hpp"

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::h3::dist {

struct PairOptions {
    bool coherent = false;
    bool defer_crc = true;

    void staging(std::string_view value) {
        if (value != "copy" && value != "coherent") throw std::invalid_argument("--pair-staging must be copy or coherent");
        coherent = value == "coherent";
    }
    void crc(std::string_view value) {
        if (value != "inline" && value != "deferred") throw std::invalid_argument("--pair-crc must be inline or deferred");
        defer_crc = value == "deferred";
    }
};

// A split message has at least 64 rows of K and V. Even the shortest
// admitted tail must exceed the chunk threshold to enter start_pipeline.
// Keep an explicit transport setting (including 0) as the rollback.
inline constexpr std::size_t kSplitChunk = 1U << 20U;
inline std::size_t host_chunk_bytes(bool split) {
    const char* raw = strix::envcfg::text("STRIX_DIST_HOST_CHUNK_BYTES");
    if (!raw || !*raw) return split ? kSplitChunk : 4U << 20U;
    std::size_t used = 0;
    const auto bytes = std::stoull(raw, &used);
    if (raw[used] || (bytes && (bytes < 65536U || bytes > (16U << 20U) || bytes % 64U)))
        throw std::invalid_argument("STRIX_DIST_HOST_CHUNK_BYTES must be 0 or a multiple of 64 in [65536,16777216]");
    return static_cast<std::size_t>(bytes);
}

// The shared constructor reads this existing switch at startup. Set the
// image runner's default before pairing or starting any model workers.
inline void prepare_split_chunks() {
    const char* raw = strix::envcfg::text("STRIX_DIST_HOST_CHUNK_BYTES");
    if (raw && *raw) return;
    const auto bytes = std::to_string(kSplitChunk);
#ifdef _WIN32
    if (_putenv_s("STRIX_DIST_HOST_CHUNK_BYTES", bytes.c_str()) != 0)
#else
    if (::setenv("STRIX_DIST_HOST_CHUNK_BYTES", bytes.c_str(), 1) != 0)
#endif
        throw std::runtime_error("h3: failed to set host chunk size");
}

}  // namespace strix::h3::dist
