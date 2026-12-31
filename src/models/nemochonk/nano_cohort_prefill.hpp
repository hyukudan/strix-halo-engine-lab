#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/prompt_piece.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::nemochonk::nano_serve {

// Each segment is an independent attention sequence. Bind KV and GDP state by
// physical lane, never by segment index. Reset only on first, read top only on final.
struct NanoPrefillSegment {
    std::uint32_t lane;
    std::uint32_t start;
    std::size_t offset;
    std::uint32_t rows;
    bool first;
    bool final;
};

struct NanoPrefillPack {
    std::vector<std::uint32_t> tokens;
    std::vector<NanoPrefillSegment> segments;
    std::uint32_t width = 0;
    std::uint32_t height = 0;

    // Cost of expanding to Nano's fixed slot order. Neither holes (possibly
    // live decode lanes) nor ragged tails have entries in the compact buffer.
    [[nodiscard]] std::uint64_t padding_rows() const {
        return std::uint64_t{width} * height - tokens.size();
    }
};

// Plan one grant before dispatch. Inputs are the remaining pieces in scheduler
// order. Advance only returned segments after successful execution, resubmit
// suffixes with first=false and rebuild after any release. A non-cuttable
// head that cannot fit needs the solo route. No Nano cut is certified here.
[[nodiscard]] inline NanoPrefillPack pack_nano_prefill(
    std::span<const serve::CohortPrompt> prompts, std::span<const std::uint32_t> positions,
    std::uint32_t max_positions, std::uint32_t prompt_slice, bool decoding,
    std::uint32_t prompt_slice_decoding = 0, serve::PromptPieceRule rule = {}) {
    if (positions.empty() || positions.size() > 64U || !prompt_slice || !max_positions)
        throw std::invalid_argument("invalid Nano prefill geometry");

    NanoPrefillPack pack;
    const auto budget = decoding && prompt_slice_decoding ? std::min(prompt_slice, prompt_slice_decoding) : prompt_slice;
    auto left = budget;
    std::uint64_t seen = 0;
    bool blocked = false;
    for (const auto& p : prompts) {
        if (p.lane >= positions.size() || p.tokens.empty() || p.reads_scores)
            throw std::invalid_argument("invalid Nano greedy prompt");
        const auto bit = std::uint64_t{1} << p.lane;
        if (seen & bit) throw std::invalid_argument("duplicate Nano prefill lane");
        seen |= bit;
        const auto start = positions[p.lane];
        if (p.first != (start == 0) || start >= max_positions || p.tokens.size() > max_positions - start)
            throw std::invalid_argument("invalid Nano lane position or prompt length");
        const auto end = start + p.tokens.size();
        if (p.prompt_rows && (p.prompt_rows > max_positions || end > p.prompt_rows || p.final != (end == p.prompt_rows)))
            throw std::invalid_argument("inconsistent Nano prompt boundary");

        if (!left || blocked) continue;
        const auto piece = serve::prompt_piece_within(p.tokens.size(), left, rule);
        if (piece.over) {
            blocked = true;
            continue;
        }
        const auto rows = static_cast<std::uint32_t>(piece.rows);
        pack.segments.push_back({p.lane, start, budget - left, rows, p.first, p.final && rows == p.tokens.size()});
        pack.width = std::max(pack.width, p.lane + 1U);
        pack.height = std::max(pack.height, rows);
        left -= rows;
        blocked = rows < p.tokens.size();
    }
    pack.tokens.reserve(budget - left);
    for (std::size_t i = 0; i < pack.segments.size(); ++i) {
        const auto ids = prompts[i].tokens.first(pack.segments[i].rows);
        pack.tokens.insert(pack.tokens.end(), ids.begin(), ids.end());
    }
    return pack;
}

// Group only complete cold prompts that each use one incumbent forward.
// A scheduler grant is indivisible here. Never advance just a packed prefix.
[[nodiscard]] inline NanoPrefillPack plan_nano_group(
    std::span<const serve::CohortPrompt> members, std::span<const std::uint32_t> positions,
    std::uint32_t max_positions, std::uint32_t chunk) {
    if (members.size() < 2 || members.size() > positions.size()) return {};
    std::uint64_t rows = 0;
    for (const auto& m : members) {
        if (!m.first || !m.final || m.reads_scores || m.tokens.empty() || m.tokens.size() > chunk ||
            m.lane >= positions.size() || positions[m.lane] || (m.prompt_rows && m.prompt_rows != m.tokens.size()))
            return {};
        rows += m.tokens.size();
        if (rows > max_positions) return {};
    }
    return pack_nano_prefill(members, positions, max_positions, static_cast<std::uint32_t>(rows), false);
}

} // namespace strix::nemochonk::nano_serve
