#pragma once
// Solo-prefill parity: the prefill geometry of one served prompt, chosen once per prompt by the regime it is read in.
// Engine neutral, header-only, dependency-free (a decoder and its host test include it alone).
//
// A server interleaves a new prompt with the decode rounds of the requests already decoding: one chunk of
// `interleave_rows` rows per round, so a decoding lane waits about one chunk. With NO other lane decoding there is
// nothing to protect, and the CLI geometry (the whole prompt per call; the engine cuts it into its own max-rows calls
// exactly as the rank CLI does) is the served geometry too. The engine's FAST admission (a ladder keyed on prompt,
// lanes and call rows) then sees the CLI regime for the same prompt and admits the same levers.
//
// The regime is decided at the prompt's first call (or the first call after a prefix restore) from what the
// scheduler handed over: a call holding every remaining row is `solo` (the scheduler only does that while no other
// lane decodes, CohortConfig::prompt_slice_decoding), a shorter one is `interleaved` and the prompt keeps the
// incumbent chunk geometry to its end, also when the decoders finish meanwhile. Scheduling only: an engine whose
// EXACT bits depend on the call rows must keep such prompts out of the solo regime (whole_when_solo = false).
//
// Off switch (both ranks of a pair must agree; fold it into the pair hello): STRIX_SERVE_SOLO_WHOLE_PROMPT=0 restores
// the incumbent schedule, every prompt in `interleave_rows` chunks whether or not another lane decodes.
#include "strix/serve/prompt_piece.hpp"

#include <algorithm>
#include <cstdint>

namespace strix::serve {

enum class PrefillRegime : std::uint8_t { solo, interleaved };

[[nodiscard]] constexpr const char* prefill_regime_name(PrefillRegime r) noexcept {
    return r == PrefillRegime::solo ? "solo" : "interleaved";
}

struct SoloPrefill {
    std::uint32_t interleave_rows = 0;  // rows per call of a prompt read beside decoding lanes (0 = whole prompts)
    std::uint64_t capacity = 0;         // positions of one slot (the longest prompt + 1)
    bool whole_when_solo = true;        // STRIX_SERVE_SOLO_WHOLE_PROMPT (default on)

    // The solo regime changes the schedule: a whole-prompt slice while nothing decodes, interleave pieces beside
    // decoding lanes. Otherwise every call is at most interleave_rows rows (or whole when that already holds a prompt).
    [[nodiscard]] constexpr bool binds() const noexcept {
        return whole_when_solo && interleave_rows >= 2U && interleave_rows < capacity;
    }
    // Regime of a prompt from the call that opens it: `piece` rows handed over, `left` rows of the prompt unread.
    [[nodiscard]] constexpr PrefillRegime regime(std::uint64_t piece, std::uint64_t left) const noexcept {
        if (interleave_rows == 0U || interleave_rows >= capacity) return PrefillRegime::solo;  // whole calls anyway
        if (!binds()) return PrefillRegime::interleaved;
        return piece >= left ? PrefillRegime::solo : PrefillRegime::interleaved;
    }
    // Rows of the next engine call at prompt position `pos` with `left` rows of the handed piece unread: the whole
    // piece in the solo regime (the engine chunks it as the CLI), else up to the next multiple of interleave_rows.
    [[nodiscard]] constexpr std::uint64_t call_rows(PrefillRegime r, std::uint64_t pos, std::uint64_t left) const noexcept {
        if (r == PrefillRegime::solo || interleave_rows == 0U) return left;
        return std::min<std::uint64_t>(left, interleave_rows - pos % interleave_rows);
    }
    // Call rows the engine's prefill admission (its ladder regime) is keyed on: 0 = the CLI's whole-prompt geometry
    // (the engine's own max-rows calls), else the interleave chunk.
    [[nodiscard]] constexpr std::uint32_t admission_rows(PrefillRegime r) const noexcept {
        return r == PrefillRegime::solo ? 0U : interleave_rows;
    }
    // The scheduler's unbounded slice: the whole slot while the solo regime binds, else the interleave chunk.
    [[nodiscard]] constexpr std::uint64_t prompt_slice() const noexcept {
        return binds() || interleave_rows == 0U ? capacity : interleave_rows;
    }
    // The rows one engine call runs as ONE chunk for a call of `rows` rows (CohortBackend::prompt_call_chunk): the
    // whole call while the solo regime binds (bounded pieces cut it), else the interleave chunk.
    [[nodiscard]] constexpr std::uint64_t call_chunk(std::uint64_t rows) const noexcept {
        return binds() || interleave_rows == 0U ? rows : std::min<std::uint64_t>(rows, interleave_rows);
    }
    // Where the scheduler may cut a prompt beside decoding lanes. Solo: pieces of interleave_rows (its half as the
    // alignment, so the validated decoding slice is twice the alignment and plain pieces land on chunk multiples);
    // incumbent: multiples of the chunk.
    [[nodiscard]] constexpr PromptPieceRule piece_rule() const noexcept {
        if (!binds()) return PromptPieceRule{interleave_rows, 0U};
        return PromptPieceRule{interleave_rows % 2U == 0U ? interleave_rows / 2U : 1U, 0U};
    }
};

}  // namespace strix::serve
