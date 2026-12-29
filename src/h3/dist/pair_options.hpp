#pragma once
// Shared image / clip wire policy. The communicator owns host pipelines,
// integrity, route selection and GPU-direct lifetimes.
#include "strix/env_flags.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::h3::dist {

enum class KvFmt : std::uint32_t { bf16 = 0, i8 = 1, i4 = 2 };

// Full sparse visits exchange stats (including a trailer) through the same
// send slab after K/V production. Keep both BF16 and packed producers in
// private storage until that exchange finishes. Pruned frames stage separately.
inline constexpr bool stage_full_kv(bool coherent, bool sparse_visit) {
    return coherent && !sparse_visit;
}

struct PairOptions {
    bool coherent = true;
    bool defer_crc = true;
    KvFmt kv_fmt = KvFmt::bf16;

    void staging(std::string_view value) {
        if (value != "copy" && value != "coherent") throw std::invalid_argument("--pair-staging must be copy or coherent");
        coherent = value == "coherent";
    }
    void crc(std::string_view value) {
        if (value != "inline" && value != "deferred") throw std::invalid_argument("--pair-crc must be inline or deferred");
        defer_crc = value == "deferred";
    }
    void kv(std::string_view value) {
        if (value == "bf16") kv_fmt = KvFmt::bf16;
        else if (value == "i8") kv_fmt = KvFmt::i8;
        else if (value == "i4") kv_fmt = KvFmt::i4;
        else throw std::invalid_argument("--pair-kv-fmt must be bf16, i8, or i4");
    }
};

// Resolve default pair / fast-VAE-shard settings and validate them against world size.
inline void resolve_clip_pair_options(PairOptions& pair, int world, bool staging_explicit, bool prune_sparse_kv,
                                      bool fast_vae, bool& fast_shard, bool fast_shard_explicit) {
    static_cast<void>(fast_shard_explicit);
    if (!staging_explicit && world != 2) pair.coherent = false;
    if (pair.coherent && world != 2) throw std::invalid_argument("coherent K/V requires --world 2");
    if (pair.kv_fmt != KvFmt::bf16 && world != 2)
        throw std::invalid_argument("--pair-kv-fmt i8|i4 requires --world 2");
    if (prune_sparse_kv && pair.kv_fmt != KvFmt::bf16)
        throw std::invalid_argument("--sparse-kv pruned requires --pair-kv-fmt bf16");
    if (fast_shard && (!fast_vae || world != 2))
        throw std::invalid_argument("--fast-vae-shard temporal requires --fast-vae and --world 2");
}

inline std::size_t kv_wire_bytes(std::size_t bf16_bytes, KvFmt fmt) {
    const std::size_t elems = bf16_bytes / 2U;
    if (fmt == KvFmt::i8) {
        const std::size_t groups = (elems + 255U) / 256U;
        const std::size_t codes_bytes = (elems + 15U) & ~std::size_t{15U};
        const std::size_t scales_bytes = (groups * 2U + 15U) & ~std::size_t{15U};
        return codes_bytes + scales_bytes;
    }
    if (fmt == KvFmt::i4) {
        const std::size_t groups = (elems + 63U) / 64U;
        const std::size_t codes_bytes = ((elems + 1U) / 2U + 15U) & ~std::size_t{15U};
        const std::size_t scales_bytes = (groups * 2U + 15U) & ~std::size_t{15U};
        return codes_bytes + scales_bytes;
    }
    return bf16_bytes;
}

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
