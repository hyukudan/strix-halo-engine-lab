#pragma once

// Device PLE lookup: the arithmetic the device hash + gather kernels share with the host.
//
// The lookup of one input row is (1) the n-gram hash of the token and its history into one table row per
// head, (2) a gather of those rows as BF16. On the device path both run in kernels over a table resident in
// GPU-visible memory (strix/ple_table.hpp: BF16, Q8_0, Q5_1, IQ4_NL), with the n-gram history in a device buffer,
// so the step needs no host scalar and no upload. This header holds what is not a kernel body:
//
//   - the hot row cache: a direct-mapped device cache of gathered BF16 rows keyed by table row id. A table
//     row is immutable, so a cached row is bitwise the row the gather would decode; a hit only replaces
//     where the bytes are read from. Its probe (gather kernel, read only) and its fill (a second kernel on
//     the same stream, after the gather) never run concurrently, and inside one fill each slot has at most
//     one writer (hot_cache_fill_stores), so the cache content does not depend on thread timing.
//   - the admission of the device mode for a captured graph whose owner also carries the host lookup as
//     its eager fallback.
//
// Backend-neutral: HIP and CUDA kernels bind the same functions.

#include "strix/ple_table.hpp"

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PLE_DEVICE_HD __host__ __device__
#else
#define STRIX_PLE_DEVICE_HD
#endif

namespace strix::ple_device {

inline constexpr std::uint32_t kMaximumHeads = 32U;  // PleHistoryHashContract::maximum_heads
inline constexpr std::uint32_t kMaximumNgram = 8U;   // PleHistoryHashContract::maximum_ngram

// The hash contract as a kernel argument (by value).
struct HistoryHash {
    std::uint32_t ngram, heads_per_ngram, heads, width, eos;
    std::uint64_t multipliers[kMaximumNgram], offsets[kMaximumHeads], vocabularies[kMaximumHeads];
};

template <class Contract>
[[nodiscard]] constexpr HistoryHash history_hash(const Contract& contract) noexcept {
    HistoryHash h{};
    h.ngram = contract.ngram_size;
    h.heads_per_ngram = contract.heads_per_ngram;
    h.heads = contract.head_count;
    h.width = contract.head_dim;
    h.eos = contract.eos_token_id;
    for (std::uint32_t i = 0; i < kMaximumNgram; ++i) h.multipliers[i] = contract.multipliers[i];
    for (std::uint32_t i = 0; i < kMaximumHeads; ++i) {
        h.offsets[i] = contract.head_offsets[i];
        h.vocabularies[i] = contract.head_vocab_sizes[i];
    }
    return h;
}

// Ceiling of the hot row cache when the launcher configuration states none (STRIX_PLE_DEVICE_CACHE_MB
// overrides it; zero disables the cache). This is a policy bound on what the cache may take, not a size
// measured on a machine: the cache an owner allocates is derived from its table (hot_cache_layout never gives
// more slots than the table has rows) and only clipped by this ceiling.
inline constexpr std::uint64_t kDefaultHotCacheBytes = 64ULL << 20U;

// A cached row is the gathered BF16 row. For a BF16 table that is the table row itself: a hit would read the
// same bytes from another address and the fill would be pure cost, so such a table runs without the cache.
[[nodiscard]] constexpr bool hot_cache_serves(std::uint32_t table_ggml_type) noexcept { return table_ggml_type != 30U; }

// Two device arrays: tags[slots] (table row id + 1; 0 = empty) and rows[slots * row_bytes] (BF16).
struct HotCacheLayout {
    std::uint64_t slots = 0;       // power of two; 0 = no cache
    std::uint32_t shift = 0;       // 64 - log2(slots)
    std::uint64_t row_bytes = 0;   // head_dim * 2
    std::uint64_t tag_bytes = 0;   // slots * 8
    std::uint64_t total_bytes = 0; // tags then rows
};

// The largest power-of-two slot count whose tags and rows fit `budget_bytes`, and no more slots than the
// smallest power of two that holds `table_rows` (0 = unknown, no such cap): a direct-mapped cache larger than
// its table only holds empty slots. slots == 0 when not even `minimum_slots` entries fit (the launcher then
// runs without a cache).
[[nodiscard]] constexpr HotCacheLayout hot_cache_layout(std::uint64_t budget_bytes, std::uint64_t row_bytes,
                                                        std::uint64_t minimum_slots = kMaximumHeads,
                                                        std::uint64_t table_rows = 0U) noexcept {
    HotCacheLayout layout;
    if (row_bytes == 0U || row_bytes % 2U != 0U || row_bytes > (1ULL << 20U)) return layout;
    const auto entry = row_bytes + 8U;
    std::uint64_t slots = 1;
    std::uint32_t log2 = 0;
    while (slots <= (budget_bytes / entry) / 2U && log2 < 40U && (table_rows == 0U || slots < table_rows)) {
        slots *= 2U;
        ++log2;
    }
    if (budget_bytes / entry < slots || slots < minimum_slots || log2 == 0U) return layout;
    layout.slots = slots;
    layout.shift = 64U - log2;
    layout.row_bytes = row_bytes;
    layout.tag_bytes = slots * 8U;
    layout.total_bytes = slots * entry;
    return layout;
}

// Slot of a table row (Fibonacci hashing; layout.slots >= 2).
[[nodiscard]] STRIX_PLE_DEVICE_HD constexpr std::uint64_t hot_cache_slot(std::uint64_t row, std::uint32_t shift) noexcept {
    return (row * 0x9e3779b97f4a7c15ULL) >> shift;
}

[[nodiscard]] STRIX_PLE_DEVICE_HD constexpr std::uint64_t hot_cache_tag(std::uint64_t row) noexcept { return row + 1U; }

// What the gather leaves per head for the fill: the table row id, with kHotCacheHitBit set when the probe hit
// (the slot already holds this row). Table row ids are far below 2^63.
inline constexpr std::uint64_t kHotCacheHitBit = 1ULL << 63U;
[[nodiscard]] STRIX_PLE_DEVICE_HD constexpr std::uint64_t hot_cache_fill_word(std::uint64_t row, bool hit) noexcept {
    return hit ? row | kHotCacheHitBit : row;
}
[[nodiscard]] STRIX_PLE_DEVICE_HD constexpr std::uint64_t hot_cache_fill_row(std::uint64_t word) noexcept {
    return word & ~kHotCacheHitBit;
}

// Fill rule of one gather: head `head` owns its slot unless a lower head of the same gather maps to the
// same slot. `words` are the fill words of the gather's heads. Every slot touched by the gather has exactly
// one owner, and that owner's row is the lowest head's.
[[nodiscard]] STRIX_PLE_DEVICE_HD constexpr bool hot_cache_fill_owner(const std::uint64_t* words, std::uint32_t head,
                                                                     std::uint32_t shift) noexcept {
    const auto slot = hot_cache_slot(hot_cache_fill_row(words[head]), shift);
    for (std::uint32_t lower = 0; lower < head; ++lower)
        if (hot_cache_slot(hot_cache_fill_row(words[lower]), shift) == slot) return false;
    return true;
}

// The owner stores its row only when its probe missed. An owner that hit would rewrite the bytes the slot
// already holds, so skipping it leaves the cache content exactly what storing every owner gives.
[[nodiscard]] STRIX_PLE_DEVICE_HD constexpr bool hot_cache_fill_stores(const std::uint64_t* words, std::uint32_t head,
                                                                      std::uint32_t shift) noexcept {
    return (words[head] & kHotCacheHitBit) == 0U && hot_cache_fill_owner(words, head, shift);
}

// What a captured graph may do about the host PLE members of its owner's resources.
enum class GraphMode : std::uint32_t {
    omitted,       // the owner carries no host lookup: the incumbent resident-graph admission
    device,        // the host lookup stays as the eager fallback; the captured step runs on the device
    refused,
    // The PLE step and every step ahead of it run eagerly with the host lookup at each token; the capture
    // holds the steps after it (strix/serial_graph_split.hpp). Only where the owner allowed it and the
    // device mode has no gather for this table.
    host_prefix,
};

struct GraphModeInput {
    bool host_lookup = false;         // resources.ple_embedding_lookup != nullptr
    bool host_contract = false;       // resources.ple_history_hash_contract != nullptr
    bool host_prefetch = false;       // resources.ple_prefetch != nullptr
    bool prefetch_active = false;     // a host lookup of the next token is in flight
    bool launcher_device_path = false;  // the bound PLE launcher captures the device gather
    bool table_resident = false;      // the n-gram table binding is resident or a stable repacked cache
    std::uint32_t table_type = 0;     // GGML type of the n-gram table
    std::uint64_t head_dim = 0;
    std::uint64_t host_contract_identity = 0;   // ple_history_hash_contract_identity of the owner's contract
    std::uint64_t model_contract_identity = 0;  // the same for the contract the launcher derives from the model
    bool host_prefix_allowed = false;  // the owner admits the eager host prefix where the device gather is absent
};

struct GraphModeDecision {
    GraphMode mode = GraphMode::refused;
    const char* reason = "";
};

// The device mode is active exactly when the captured PLE step reads nothing the host lookup owns: the
// launcher's device path is bound, the table is resident in a format the device gather decodes, the owner's
// hash contract (when it carries one) is the model's, and no host lookup is in flight.
[[nodiscard]] constexpr GraphModeDecision graph_mode(const GraphModeInput& in) noexcept {
    if (!in.host_lookup && !in.host_contract && !in.host_prefetch) return {GraphMode::omitted, "no host lookup"};
    if (!in.host_lookup) return {GraphMode::refused, "host PLE contract or prefetch without its lookup backend"};
    // No device gather for this owner: refused, or the eager host prefix when the owner allowed it and its
    // hash contract (when it carries one) is the model's. The prefix runs the incumbent eager PLE step, which
    // consumes a lookup in flight itself, so the prefetch state does not decide this mode.
    const bool contract_matches = !in.host_contract ||
        (in.host_contract_identity != 0U && in.host_contract_identity == in.model_contract_identity);
    const auto without_gather = [&](const char* reason) noexcept -> GraphModeDecision {
        if (in.host_prefix_allowed && contract_matches) return {GraphMode::host_prefix, "host PLE prefix"};
        return {GraphMode::refused, reason};
    };
    if (!in.launcher_device_path) return without_gather("PLE launcher has no device gather path");
    if (!in.table_resident) return without_gather("PLE table is not resident");
    if (ple_resident_row_bytes(in.table_type, in.head_dim) == 0U)
        return without_gather("PLE table format has no device gather");
    if (in.host_contract && (in.host_contract_identity == 0U || in.host_contract_identity != in.model_contract_identity))
        return {GraphMode::refused, "host PLE hash contract differs from the model's"};
    if (in.prefetch_active) return {GraphMode::refused, "a host PLE lookup is in flight"};
    return {GraphMode::device, "device PLE"};
}

}  // namespace strix::ple_device

#undef STRIX_PLE_DEVICE_HD
