#pragma once
// Storage element type of a recurrent (linear-attention) state matrix, model- and backend-agnostic.
// Arithmetic is FP32 for every type: a kernel loads an element, widens it to float, updates in FP32 and narrows
// once on store (round to nearest even). f32 is the incumbent (bit-exact) contract; f16 / bf16 are FAST
// storage contracts: they change the bits of every state that is stored, so outputs differ from the f32 run
// even though every speculative / cohort / serial route of the SAME type stays bitwise-equal to each other.
#include <cstddef>
#include <cstdint>

namespace strix {

enum class RecurrentStateType : std::uint8_t { f32 = 0, f16 = 1, bf16 = 2 };

[[nodiscard]] constexpr std::size_t recurrent_state_element_bytes(RecurrentStateType type) noexcept {
    return type == RecurrentStateType::f32 ? 4U : 2U;
}

[[nodiscard]] constexpr const char* recurrent_state_type_name(RecurrentStateType type) noexcept {
    return type == RecurrentStateType::f16 ? "f16" : type == RecurrentStateType::bf16 ? "bf16" : "f32";
}

// Contract tag stored with any persisted / snapshotted state (session cache, checkpoints, exported files):
// a state written under one tag is never restored under another (the reader refuses, no silent conversion).
[[nodiscard]] constexpr const char* recurrent_state_contract(RecurrentStateType type) noexcept {
    return type == RecurrentStateType::f16 ? "recurrent-state-f16-rne-v1" :
        type == RecurrentStateType::bf16 ? "recurrent-state-bf16-rne-v1" : "recurrent-state-f32";
}

// Rounding cadence of a 16-bit state across a known window (verify window, cohort window, deferred commit).
//   row    (incumbent, "...-rne-v1"): the register state is narrowed and widened after every row, exactly as a serial
//          row-by-row run stores and reloads it; every route of the same type is bitwise the serial run.
//   window ("...-window-rne-v1", TURBO, opt-in): the stored elements are widened once at window entry, every row of
//          the window (and every pending row of a deferred commit) accumulates in FP32 registers, and the state is
//          narrowed (RNE) once when it is stored. The stored bits then depend on where the commits fall (the accepted
//          prefix lengths), so this is its own numerical identity: window, cohort and commit routes of one cadence
//          agree with each other for the same commit boundaries, not with the row cadence.
// f32 has no narrowing: both cadences are the same bits and the resolver reports row.
enum class RecurrentStateCadence : std::uint8_t { row = 0, window = 1 };

[[nodiscard]] constexpr const char* recurrent_state_cadence_name(RecurrentStateCadence cadence) noexcept {
    return cadence == RecurrentStateCadence::window ? "window" : "row";
}

// Contract tag of a (type, cadence) pair; the row cadence keeps the incumbent tags byte for byte.
[[nodiscard]] constexpr const char* recurrent_state_contract(RecurrentStateType type,
    RecurrentStateCadence cadence) noexcept {
    if (cadence == RecurrentStateCadence::row || type == RecurrentStateType::f32) return recurrent_state_contract(type);
    return type == RecurrentStateType::f16 ? "recurrent-state-f16-window-rne-v1" : "recurrent-state-bf16-window-rne-v1";
}

// Serial kernel IDs predate reduced-precision state, so FP32 has no marker.
[[nodiscard]] constexpr const char* recurrent_state_kernel_marker(RecurrentStateType type,
    RecurrentStateCadence cadence) noexcept {
    if (type == RecurrentStateType::f32) return "";
    const bool window = cadence == RecurrentStateCadence::window;
    return type == RecurrentStateType::bf16
        ? (window ? ".state-bf16-window-rne-v1" : ".state-bf16-rne-v1")
        : (window ? ".state-f16-window-rne-v1" : ".state-f16-rne-v1");
}

// Bytes of `elements` state elements of `type` (sizing of buffers, snapshots and cache records).
[[nodiscard]] constexpr std::uint64_t recurrent_state_bytes(std::uint64_t elements, RecurrentStateType type) noexcept {
    return elements * recurrent_state_element_bytes(type);
}

}  // namespace strix
