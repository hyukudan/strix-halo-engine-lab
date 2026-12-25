#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_EXEC_PREFILL_HD __host__ __device__
#else
#define STRIX_EXEC_PREFILL_HD
#endif

namespace strix::exec {

// Stable ABI identifier for the contiguous tall-prefill chunk descriptor.
inline constexpr char kPrefillChunkLayoutId[] = "strix.exec.prefill_chunk.v1";

// Default per-chunk row ceiling when no tighter engine/workspace capacity is supplied.
inline constexpr std::uint32_t kPrefillChunkMaxRows = 65536U;

// Contiguous single-lane prefill chunk descriptor replacing the 32-row bitmask
// (StepReplayBlock / StepHeader::valid_mask) for non-graph tall prefill admission.
// Row i in [0, rows) occupies absolute sequence position (pos0 + i) in session lane `slot`.
// `window == 0` denotes full causal context; `window > 0` denotes sliding-window width.
struct PrefillChunkDesc {
    std::uint32_t pos0;    // First sequence position in this chunk (inclusive).
    std::uint32_t rows;    // Number of contiguous active token rows (> 0).
    std::uint32_t window;  // Attention window width (0 = full causal context).
    std::uint32_t slot;    // StateTable / KV session lane index.

    bool operator==(const PrefillChunkDesc&) const = default;
};

static_assert(std::is_standard_layout_v<PrefillChunkDesc> && std::is_trivial_v<PrefillChunkDesc> &&
              std::is_trivially_copyable_v<PrefillChunkDesc> &&
              sizeof(PrefillChunkDesc) == 16 && alignof(PrefillChunkDesc) == 4);
static_assert(offsetof(PrefillChunkDesc, pos0) == 0 && offsetof(PrefillChunkDesc, rows) == 4 &&
              offsetof(PrefillChunkDesc, window) == 8 && offsetof(PrefillChunkDesc, slot) == 12);

// Explicit capacity limits enforced before admitting a prefill chunk.
struct PrefillChunkLimits {
    std::uint32_t max_rows = kPrefillChunkMaxRows;  // Maximum admitted rows per chunk (> 0).
    std::uint32_t max_context = 0;                  // Exclusive sequence position ceiling (0 = unchecked).
    std::uint32_t max_slots = 0;                    // Exclusive session lane ceiling (0 = unchecked).
};

enum class PrefillChunkError : std::uint8_t {
    ok = 0,
    zero_rows,
    exceeds_capacity,
    position_overflow,
    exceeds_context,
    invalid_slot,
};

[[nodiscard]] STRIX_EXEC_PREFILL_HD constexpr PrefillChunkError check_prefill_chunk(
    const PrefillChunkDesc& chunk, const PrefillChunkLimits& limits = {}) noexcept {
    if (chunk.rows == 0U) return PrefillChunkError::zero_rows;
    if (limits.max_rows == 0U || chunk.rows > limits.max_rows) return PrefillChunkError::exceeds_capacity;
    if (chunk.pos0 > std::numeric_limits<std::uint32_t>::max() - chunk.rows)
        return PrefillChunkError::position_overflow;
    if (limits.max_context != 0U &&
        (chunk.pos0 >= limits.max_context || chunk.rows > limits.max_context - chunk.pos0))
        return PrefillChunkError::exceeds_context;
    if (limits.max_slots != 0U && chunk.slot >= limits.max_slots) return PrefillChunkError::invalid_slot;
    return PrefillChunkError::ok;
}

[[nodiscard]] STRIX_EXEC_PREFILL_HD constexpr bool prefill_chunk_valid(
    const PrefillChunkDesc& chunk, const PrefillChunkLimits& limits = {}) noexcept {
    return check_prefill_chunk(chunk, limits) == PrefillChunkError::ok;
}

[[nodiscard]] STRIX_EXEC_PREFILL_HD constexpr std::uint32_t prefill_chunk_row_pos(
    const PrefillChunkDesc& chunk, std::uint32_t row) noexcept {
    return chunk.pos0 + row;
}

[[nodiscard]] STRIX_EXEC_PREFILL_HD constexpr std::uint32_t prefill_chunk_end_pos(
    const PrefillChunkDesc& chunk) noexcept {
    return chunk.pos0 + chunk.rows;
}

// First visible absolute KV position for `row` inside `chunk` (0 for full causal context).
[[nodiscard]] STRIX_EXEC_PREFILL_HD constexpr std::uint32_t prefill_chunk_visible_start(
    const PrefillChunkDesc& chunk, std::uint32_t row) noexcept {
    const std::uint32_t pos = chunk.pos0 + row;
    if (chunk.window == 0U || pos < chunk.window) return 0U;
    return pos - chunk.window + 1U;
}

[[nodiscard]] constexpr const char* prefill_chunk_error_message(PrefillChunkError error) noexcept {
    switch (error) {
    case PrefillChunkError::ok: return "ok";
    case PrefillChunkError::zero_rows: return "prefill chunk requires nonzero rows";
    case PrefillChunkError::exceeds_capacity: return "prefill chunk rows exceed capacity";
    case PrefillChunkError::position_overflow: return "prefill chunk position range overflows uint32";
    case PrefillChunkError::exceeds_context: return "prefill chunk exceeds sequence context";
    case PrefillChunkError::invalid_slot: return "prefill chunk slot exceeds session slot limit";
    }
    return "invalid prefill chunk";
}

inline void validate_prefill_chunk(const PrefillChunkDesc& chunk, const PrefillChunkLimits& limits = {}) {
    const auto error = check_prefill_chunk(chunk, limits);
    if (error != PrefillChunkError::ok) throw std::invalid_argument(prefill_chunk_error_message(error));
}

}  // namespace strix::exec

#undef STRIX_EXEC_PREFILL_HD
