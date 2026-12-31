#pragma once
#include <array>
#include <cstdint>

// Decode R1 GDN input projections (qkv, z, beta, alpha): when the four matrices run as one rows launch instead of
// four per-tensor launches. Backend-neutral admission; the HIP body is the shared q8_rows family
// (src/hip_q8_rows_gemv.hpp) through launch_gdn_r1_inputs (src/hip_gdn_launcher.hip).
//
// Exactness: a one-row q8_rows output visits the same 256-feature chunks, the same eight ascending leaves per lane,
// the same fused FMA per leaf, the same lane tree and the same BF16-rounded FP32 store as the per-tensor Q8_0
// prefetch8 wave8 (or planes4) row form, so every output keeps its bits and only the launch count changes (4 -> 1).
// The admission therefore holds only where every per-tensor launch would have been that row form.
namespace strix::gdn {

struct R1InputRowsQuery {
    bool enabled = true;              // STRIX_GDN_R1_INPUT_ROWS: unset = on, "0" = per-tensor launches
    bool island_ledger = false;       // island emitters record the per-tensor kernels
    bool dense_trellis = false;       // trellis replacements keep their per-tensor admission
    bool row_form = false;            // the per-tensor projections take the Q8_0 prefetch8 wave8 / planes4 row form
    bool lossy_registration = false;  // Q6P32 / IU4 copies or an IU4 tap are registered (lossy per-tensor admission)
    std::uint32_t hidden = 0;         // input width of all four matrices
    std::array<bool, 4> q8_0{};       // qkv, z, beta, alpha stored as Q8_0
    bool allow_qkv_z = false;         // "qkvz": fold Q8_0 QKV and Z even with mixed gate projection formats
};

// q8_rows chunk: 32 lanes x 8 leaves.
inline constexpr std::uint32_t kR1InputRowsWidthQuantum = 256U;

[[nodiscard]] constexpr bool r1_input_rows(const R1InputRowsQuery& query) noexcept {
    if (!query.enabled || query.island_ledger || query.dense_trellis || !query.row_form || query.lossy_registration)
        return false;
    if (query.hidden == 0U || query.hidden % kR1InputRowsWidthQuantum != 0U) return false;
    return query.q8_0[0] && query.q8_0[1] &&
        (query.allow_qkv_z || (query.q8_0[2] && query.q8_0[3]));
}

// The staged kernel copies whole 16-byte vectors into one block-local BF16 row.
[[nodiscard]] constexpr bool r1_stage_input(std::uint32_t hidden, std::uintptr_t input,
    std::uint32_t capacity_bytes, bool graph_capture) noexcept {
    return !graph_capture && input && input % 16U == 0U && hidden && hidden % kR1InputRowsWidthQuantum == 0U &&
        hidden <= capacity_bytes / sizeof(std::uint16_t);
}

}  // namespace strix::gdn
