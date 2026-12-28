#pragma once

// Engram Persistent Hot-Set Snapshot (STRXEHS1, v1).
// Pure STL header (no <windows.h> or <immintrin.h>) so it is safe to include from host C++, HIP, and CUDA TUs.
//
// Persists logical (table_id, row_id) -> cached_payload mappings sorted hottest-first so cold startup can
// zero-copy preload the Zipf hot head directly into RowReader::PayloadCache or ds41::cuda::EngramIoThread::RowCache
// with full hardware-CRC32C verification on every loaded byte.

#include "strix/engram/spec.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::engram {

inline constexpr std::array<std::uint8_t, 8> kSnapshotMagic = {'S', 'T', 'R', 'X', 'E', 'H', 'S', '1'};
inline constexpr std::uint32_t kSnapshotVersion = 1U;
inline constexpr std::uint32_t kSnapshotEndMagic = 0x31534845U;  // 'E','H','S','1' little-endian
inline constexpr std::uint32_t kSnapshotFlagHasModelDigest = 1U << 0U;
inline constexpr std::uint8_t kSnapshotCrcBlockShift = 14U;      // 16,384 rows per CRC32C block
inline constexpr std::uint32_t kSnapshotCrcBlockRows = std::uint32_t{1} << kSnapshotCrcBlockShift;
inline constexpr std::uint32_t kSnapshotMaxTables = 256U;
inline constexpr std::uint32_t kSnapshotMaxRowBytes = 4096U;
inline constexpr std::uint64_t kSnapshotMaxEntries = std::uint64_t{1} << 29U;
inline constexpr std::uint64_t kSnapshotDefaultMaxMiB = 512ULL;
inline constexpr std::uint64_t kSnapshotMaxAllowedMiB = 65536ULL;
inline constexpr std::uint32_t kSnapshotWildcardLayer = 0xFFFFFFFFU;

// Fixed 64-byte header (offset 0, 64-byte aligned, little-endian).
struct SnapshotHeader {
    std::uint8_t magic[8] = {'S', 'T', 'R', 'X', 'E', 'H', 'S', '1'};
    std::uint32_t version = kSnapshotVersion;
    std::uint32_t flags = 0U;
    std::uint32_t table_count = 0U;
    std::uint32_t disk_row_bytes = 0U;
    std::uint32_t payload_row_bytes = 0U;
    std::uint8_t row_scale = 0U;
    std::uint8_t crc_block_shift = kSnapshotCrcBlockShift;
    std::uint16_t header_bytes = 64U;
    std::uint64_t entry_count = 0U;
    std::uint32_t directory_crc32c = 0U;
    std::uint32_t reserved0 = 0U;
    std::uint8_t model_digest[16] = {};
};
static_assert(sizeof(SnapshotHeader) == 64U);

// Fixed 16-byte per-table geometry descriptor (offset 64 + t * 16).
struct SnapshotTableDesc {
    std::uint64_t rows = 0U;
    std::uint32_t layer_ordinal = kSnapshotWildcardLayer;
    std::uint32_t reserved = 0U;
};
static_assert(sizeof(SnapshotTableDesc) == 16U);

// Fixed 16-byte trailer (offset trailer_offset, 8-byte aligned).
struct SnapshotTrailer {
    std::uint64_t total_file_bytes = 0U;
    std::uint32_t file_crc32c = 0U;
    std::uint32_t end_magic = kSnapshotEndMagic;
};
static_assert(sizeof(SnapshotTrailer) == 16U);

// Packed 8-byte key entry in packed_keys[N]:
//   bits  0..47 (48b): row_id
//   bits 48..55  (8b): table_id
//   bits 56..63  (8b): saved_heat (1..255 quantized hotness)
[[nodiscard]] inline constexpr std::uint64_t pack_snapshot_key(std::uint8_t heat, std::uint8_t table,
                                                               std::uint64_t row) noexcept {
    return (static_cast<std::uint64_t>(heat) << 56U) |
           (static_cast<std::uint64_t>(table) << 48U) |
           (row & 0x0000FFFFFFFFFFFFULL);
}

[[nodiscard]] inline constexpr std::uint8_t unpack_snapshot_heat(std::uint64_t packed) noexcept {
    return static_cast<std::uint8_t>(packed >> 56U);
}

[[nodiscard]] inline constexpr std::uint8_t unpack_snapshot_table(std::uint64_t packed) noexcept {
    return static_cast<std::uint8_t>((packed >> 48U) & 0xFFU);
}

[[nodiscard]] inline constexpr std::uint64_t unpack_snapshot_row(std::uint64_t packed) noexcept {
    return packed & 0x0000FFFFFFFFFFFFULL;
}

struct SnapshotTableView {
    std::uint64_t rows = 0U;
    std::uint32_t layer_ordinal = kSnapshotWildcardLayer;
};

struct SnapshotGeometry {
    std::uint32_t disk_row_bytes = 0U;
    std::uint32_t payload_row_bytes = 0U;
    RowScale row_scale = RowScale::none;
    std::vector<SnapshotTableView> tables{};
    std::optional<std::array<std::uint8_t, 16>> model_digest = std::nullopt;
};

struct SnapshotOptions {
    std::filesystem::path load_path{};
    std::filesystem::path save_path{};
    std::uint64_t max_bytes = kSnapshotDefaultMaxMiB << 20U;
    std::optional<std::array<std::uint8_t, 16>> model_digest = std::nullopt;
};

struct SnapshotLayout {
    std::uint64_t tables_offset = 64ULL;
    std::uint64_t keys_offset = 0ULL;
    std::uint64_t block_crcs_offset = 0ULL;
    std::uint64_t block_count = 0ULL;
    std::uint64_t directory_end = 0ULL;
    std::uint64_t payload_offset = 0ULL;
    std::uint64_t payload_bytes = 0ULL;
    std::uint64_t payload_end = 0ULL;
    std::uint64_t trailer_offset = 0ULL;
    std::uint64_t total_file_bytes = 0ULL;
};

struct SnapshotWinner {
    std::uint64_t packed_key = 0U;
    std::uint32_t slot = 0U;
    std::uint16_t score = 0U;
};

struct SnapshotSaveResult {
    bool ok = false;
    std::uint64_t saved_entries = 0U;
    std::uint64_t bytes_written = 0U;
    std::string error;
};

struct SnapshotLoadResult {
    bool ok = false;
    bool missing = false;
    std::uint64_t file_entries = 0U;
    std::uint64_t loaded_entries = 0U;
    std::uint64_t bytes_read = 0U;
    std::string error;
};

// Deterministic section offsets derived solely from validated geometry parameters.
[[nodiscard]] SnapshotLayout compute_snapshot_layout(std::uint32_t table_count, std::uint64_t entry_count,
                                                     std::uint32_t payload_row_bytes,
                                                     std::uint8_t crc_block_shift = kSnapshotCrcBlockShift) noexcept;

// Exact maximum entry count whose serialized STRXEHS1 file fits within max_bytes.
[[nodiscard]] std::uint64_t snapshot_max_entries_for_budget(
    std::uint64_t max_bytes, std::uint32_t table_count, std::uint32_t payload_row_bytes,
    std::uint8_t crc_block_shift = kSnapshotCrcBlockShift) noexcept;

// Resolves STRIX_ENGRAM_SNAPSHOT, STRIX_ENGRAM_SNAPSHOT_LOAD, STRIX_ENGRAM_SNAPSHOT_SAVE, and
// STRIX_ENGRAM_SNAPSHOT_MAX_MIB via strix::envcfg::*. Throws std::invalid_argument on malformed MAX_MIB.
// When cache_budget_bytes != 0, effective max_bytes = min(max_bytes, cache_budget_bytes).
[[nodiscard]] SnapshotOptions resolve_snapshot_options(std::uint64_t cache_budget_bytes = 0U,
                                                       const SnapshotOptions* base = nullptr);

// Two-pass linear-time Top-K selector using a 256 KiB L2-resident histogram over 16-bit scores.
// Entries with score == 0 are excluded. Returns winners sorted by (score DESC, table ASC, row ASC).
//   score_of(std::size_t slot) -> std::uint16_t
//   key_of(std::size_t slot, std::uint64_t& packed_key_out) -> bool
template <class ScoreFn, class KeyFn>
[[nodiscard]] std::vector<SnapshotWinner> select_hot_snapshot_winners(std::size_t used_slots, std::size_t max_entries,
                                                                      ScoreFn&& score_of, KeyFn&& key_of) {
    std::vector<SnapshotWinner> winners;
    if (used_slots == 0U || max_entries == 0U) return winners;

    std::vector<std::uint32_t> hist(65536U, 0U);
    std::uint64_t total_hot = 0U;
    for (std::size_t slot = 0U; slot < used_slots; ++slot) {
        const std::uint16_t sc = score_of(slot);
        if (sc != 0U) {
            ++hist[sc];
            ++total_hot;
        }
    }
    if (total_hot == 0U) return winners;

    std::uint32_t cutoff_score = 1U;
    std::uint64_t above = 0U;
    std::uint64_t tie_quota = 0U;
    for (std::uint32_t s = 65535U; s >= 1U; --s) {
        const std::uint32_t count = hist[s];
        if (count == 0U) continue;
        if (above + count <= max_entries) {
            above += count;
            cutoff_score = s;
            tie_quota = count;
        } else {
            cutoff_score = s;
            tie_quota = static_cast<std::uint64_t>(max_entries) - above;
            break;
        }
        if (s == 1U) break;
    }

    const std::size_t reserve_n = static_cast<std::size_t>(std::min<std::uint64_t>(total_hot, max_entries));
    winners.reserve(reserve_n);
    std::uint64_t ties_taken = 0U;
    for (std::size_t slot = 0U; slot < used_slots; ++slot) {
        const std::uint16_t sc = score_of(slot);
        if (sc < cutoff_score) continue;
        if (sc == cutoff_score && ties_taken >= tie_quota) continue;
        std::uint64_t packed = 0U;
        if (!key_of(slot, packed)) continue;
        winners.push_back(SnapshotWinner{packed, static_cast<std::uint32_t>(slot), sc});
        if (sc == cutoff_score) ++ties_taken;
        if (winners.size() == max_entries) break;
    }

    std::sort(winners.begin(), winners.end(), [](const SnapshotWinner& a, const SnapshotWinner& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        const std::uint64_t ka = a.packed_key & 0x00FFFFFFFFFFFFFFULL;
        const std::uint64_t kb = b.packed_key & 0x00FFFFFFFFFFFFFFULL;
        return ka < kb;
    });
    return winners;
}

// Atomically writes a STRXEHS1 snapshot to `dst` using a sibling temporary file (<dst>.tmp.<pid>.<seq>),
// 4 MiB streaming buffer, hardware CRC32C (directory, 16K-row blocks, and trailer), fsync/FlushFileBuffers,
// and atomic rename/MoveFileExW. Never throws.
[[nodiscard]] SnapshotSaveResult write_hot_snapshot(const std::filesystem::path& dst,
                                                    const SnapshotGeometry& geometry,
                                                    std::span<const SnapshotWinner> sorted_winners,
                                                    const std::uint8_t* payload_slab,
                                                    std::size_t payload_slab_slots) noexcept;

// Callback invoked by read_hot_snapshot after header, trailer, geometry, directory_crc32c, and all M
// packed_keys[0..M) have been validated. Must return a non-null pointer to contiguous M * payload_row_bytes
// storage (e.g. cache->payload.get()) to accept the load, or nullptr to reject (e.g. duplicate cache_key).
using SnapshotPrepareFn = std::uint8_t* (*)(void* ctx, std::span<const std::uint64_t> packed_keys);

// Validates and zero-copy loads the hottest M <= min(file_entries, cache_capacity, max_entries_for_budget)
// rows of a STRXEHS1 snapshot directly into the slab returned by `prepare`. Every loaded byte is verified
// against block_crc32c[b] (and trailer.file_crc32c when M == file_entries). Never throws.
[[nodiscard]] SnapshotLoadResult read_hot_snapshot(const std::filesystem::path& src,
                                                   const SnapshotGeometry& geometry,
                                                   std::uint64_t cache_capacity,
                                                   std::uint64_t max_bytes,
                                                   SnapshotPrepareFn prepare,
                                                   void* prepare_ctx) noexcept;

}  // namespace strix::engram
