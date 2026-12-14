#pragma once

#include "strix/weight/decoder_format.hpp"
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

// Shared grouped-prefill storage policy. Engines opt into XOR64 explicitly;
// the default leaves their padded/linear storage contract unchanged.
#if defined(__HIPCC__)
#define STRIX_MOE_GROUPED_HD __attribute__((host,device))
#else
#define STRIX_MOE_GROUPED_HD
#endif

namespace strix::moe_core {

// STRIX_PF_P1 bit 0 selects the packed decode form. An empty mask uses
// the qualified packed schedule.
inline bool packed_decode_enabled(const char* value) {
    if (!value || !*value) return true;
    char* end = nullptr;
    errno = 0;
    const unsigned long mask = std::strtoul(value, &end, 0);
    if (value[0] < '0' || value[0] > '9' || end == value || *end != '\0' || errno == ERANGE)
        throw std::invalid_argument("STRIX_PF_P1 must be an unsigned bitmask");
    return (mask & 1UL) != 0;
}

template <class Types> struct GroupedF16Fragments;

// PipeTail: partial row blocks of the pipelined MT8 item run on item_pipe with a row guard on the store instead of
// the scalar core (same fragments, K-ascending chains, split ranges and stores: bitwise). The decode form stays the
// engine's Traits::Decode<Bits>::kPacked. Needs inputs padded to the item's MT x 16 rows (unguarded A loads).
// LdsInput: the MT8 PIPE core (item_pipe_run, Tiles 2) stages each K step's A rows once per CTA in LDS
// (pipe_input_stage.hpp) instead of every wave loading them from global memory; the caller passes the
// PipeInputStage<8>::kBytes stage. Same fragments, K chains and stores: bitwise. Off by default.
template <bool Xor64 = false, bool PipeTail = false, bool LdsInput = false>
struct GroupedPrefillPolicy {
    static constexpr bool xor64 = Xor64;
    static constexpr bool kPipeTail = PipeTail;
    static constexpr bool kLdsInput = LdsInput;
};

// Per-matrix numeric order contract (chunk invariance). It fixes the K chain of every output: S partitions with K16
// boundaries floor(k16*s/S), each from +0 in ascending K16, partials added in ascending s before the epilogue. It takes
// NO rows, occupancy or group count: geometry (MT, column items, persistent CTAs, groups) is free to change around it
// and never changes bits. splits == 0 means "unbound": the engine keeps its legacy adaptive (rows-dependent) choice.
struct GroupedMatrixOrder {
    unsigned splits = 0;
    STRIX_MOE_GROUPED_HD constexpr bool bound() const { return splits != 0; }
    // The split one call uses: the bound value, or the engine's adaptive value when unbound.
    STRIX_MOE_GROUPED_HD constexpr unsigned resolve(unsigned adaptive) const { return splits ? splits : adaptive; }
};
struct GroupedSplitContract {
    GroupedMatrixOrder gate, up, down;
    unsigned version = 0;  // 0 = adaptive legacy; >0 = named invariant contract (part of the numeric identity)
    STRIX_MOE_GROUPED_HD constexpr bool invariant() const { return gate.bound() && up.bound() && down.bound(); }
};
// Unbound: every matrix keeps its engine's adaptive split (today's DS41, GLM, Qwen and MiniMax adaptive identities).
inline constexpr GroupedSplitContract kGroupedAdaptiveContract{};
// S = 1 everywhere: the order the adaptive policies already use for experts with >= 97 rows (gate/up) / >= 17 (down).
inline constexpr GroupedSplitContract kGroupedSingleChainContract{{1U}, {1U}, {1U}, 1U};

// Host policy parsing is shared; engines own the environment key and startup receipt.
inline const GroupedSplitContract& resolve_grouped_order(const char* requested) {
    const std::string_view mode = requested != nullptr ? requested : "";
    if (mode.empty() || mode == "adaptive") return kGroupedAdaptiveContract;
    if (mode == "invariant") return kGroupedSingleChainContract;
    throw std::invalid_argument("prefill MoE order must be adaptive or invariant");
}

template <class Policy = GroupedPrefillPolicy<>, unsigned PaddedPitch = 72U>
struct GroupedLdsRing {
    static constexpr unsigned pitch = Policy::xor64 ? 64U : PaddedPitch;
    STRIX_MOE_GROUPED_HD static constexpr unsigned offset(unsigned row, unsigned half) {
        if constexpr (Policy::xor64)
            return row*64U+((half/8U)^(row%8U))*8U+half%8U;
        else return row*PaddedPitch+half;
    }
};

// Format identity remains separate from the engine's decoder implementation.
// A declared case does not admit a new format or provide a missing decoder.
using GroupedWeightFormat = ::strix::weight::DecoderFormat;

template <GroupedWeightFormat Format, class Operations>
struct GroupedWeightDecode : Operations {
    static constexpr GroupedWeightFormat format = Format;
};

template <class Decode, class Policy = GroupedPrefillPolicy<>>
struct GroupedPrefillCore : Policy {
    using WeightDecode = Decode;
    template <class Types> using Fragments = GroupedF16Fragments<Types>;
    template <unsigned PaddedPitch = 72U>
    using Ring = GroupedLdsRing<Policy, PaddedPitch>;
};

} // namespace strix::moe_core

#undef STRIX_MOE_GROUPED_HD
