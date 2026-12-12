#pragma once
// Prompt-state marks: the positions where one prompt pass keeps a restorable state (a prefix-cache checkpoint) on its
// way through, so a later request that repeats the prompt up to a mark resumes there instead of at row 0.
//
// Backend-neutral and model-neutral: rows, blocks and token counts only. A family binds it by feeding the plan to its
// own capture mechanism (chunk ends or in-run snapshot points); the plan never changes the rows a pass computes, only
// where a state is exported.
//
// Marks of one pass, ascending, unique, every one a multiple of `block`, above `restored` and at most the end mark:
// - grid: absolute multiples of `stride`, or a bounded ladder of power-of-two multiples;
// - root: the deepest block boundary strictly inside the prefix other conversations repeat (system prompt + tools,
//   GenerationJob::stable_prefix). Strictly inside, so the token at the mark (which a checkpoint with a draft head
//   records and matches on restore) is part of the repeated prefix;
// - end: the deepest block boundary a restore of this same prompt may use (tokens - tail);
// - requested joiner cuts and previously verified message cuts at aligned frontiers;
// - optionally, intermediate marks covering only the stable part before a mutable suffix or verified message seam.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::session {

struct MarkPlanRequest {
    std::uint64_t tokens = 0;    // prompt length
    std::uint64_t restored = 0;  // rows already present before the pass (a restore); no mark at or below it
    std::uint32_t block = 0;     // checkpoint granularity in rows, > 0
    std::uint64_t stride = 0;    // grid spacing in rows, a multiple of block; 0: no grid
    std::uint64_t root = 0;      // tokens of the repeated prefix (system + tools); 0: no root mark
    std::uint64_t tail = 2;      // rows a restoring request still prefills after a mark, >= 1
    std::optional<std::uint64_t> max_intermediate = {}; // unset: full grid; set: bounded publication
    std::span<const std::uint64_t> joiners = {};       // already certified by the producer
    std::span<const std::uint32_t> message_starts = {}; // verified token offsets at message seams
    // Bounded publication only. The final replay_tail tokens may change on the next request.
    // A narrower capture schedule can supply its existing grid.
    std::uint64_t replay_tail = 0;
    std::uint64_t replay_grid = 0; // 0: any block boundary, otherwise a multiple of block
    bool replay_lookahead = true; // a checkpoint at p matches [0, p] instead of [0, p)
};

// Deepest row a restore of a prompt of `tokens` may resume at (0 when the prompt is not longer than `tail`).
[[nodiscard]] constexpr std::uint64_t mark_limit(std::uint64_t tokens, std::uint64_t tail) noexcept {
    return tokens > tail ? tokens - tail : 0;
}

// Root mark of a prompt: the deepest block boundary p with p < root and p <= mark_limit(tokens, tail); 0: none.
[[nodiscard]] constexpr std::uint64_t root_mark(std::uint64_t root, std::uint64_t tokens, std::uint32_t block,
                                                std::uint64_t tail) noexcept {
    if (!block || !root) return 0;
    const auto limit = mark_limit(tokens, tail);
    const auto inside = root - 1;
    return (inside < limit ? inside : limit) / block * block;
}

[[nodiscard]] inline std::vector<std::uint64_t> plan_marks(const MarkPlanRequest& r) {
    if (!r.block) throw std::invalid_argument("mark plan: block must be positive");
    if (r.stride % r.block) throw std::invalid_argument("mark plan: stride must be 0 or a multiple of block");
    if (r.replay_grid % r.block) throw std::invalid_argument("mark plan: replay grid must be a multiple of block");
    if (!r.tail) throw std::invalid_argument("mark plan: tail must be at least 1");
    const auto last = mark_limit(r.tokens, r.tail) / r.block * r.block;
    std::vector<std::uint64_t> marks;
    if (last <= r.restored) return marks;
    const auto eligible = [&](std::uint64_t p) { return p > r.restored && p < last && p % r.block == 0; };
    const auto root = root_mark(r.root, r.tokens, r.block, r.tail);
    if (eligible(root)) marks.push_back(root);
    for (const auto p : r.joiners)
        if (eligible(p)) marks.push_back(p);
    marks.push_back(last);
    std::sort(marks.begin(), marks.end());
    marks.erase(std::unique(marks.begin(), marks.end()), marks.end());

    if (!r.max_intermediate) {
        if (r.stride) {
            // Bound the quotient before multiplying, including at UINT64_MAX.
            const auto limit = (last - 1) / r.stride;
            for (auto k = r.restored / r.stride; k < limit;) marks.push_back(++k * r.stride);
        }
    } else if (*r.max_intermediate) {
        std::vector<std::uint64_t> extra;
        const auto prefer = [&](std::uint64_t p) {
            if (eligible(p) && !std::binary_search(marks.begin(), marks.end(), p)) extra.push_back(p);
        };
        if (r.replay_tail) {
            const auto grid = r.replay_grid ? r.replay_grid : r.block;
            const auto stable = mark_limit(r.tokens, r.replay_tail);
            // A seam can fall inside a block. No token matched by a checkpoint may enter the mutable suffix.
            const auto inside = [&](std::uint64_t seam) {
                if (!seam || seam > stable) return;
                const auto safe = std::min(last, seam - (r.replay_lookahead ? 1U : 0U));
                prefer(safe / grid * grid);
            };
            inside(stable);
            for (const auto seam : r.message_starts) inside(seam);
        } else {
            for (const auto p : r.message_starts) prefer(p);
        }
        std::sort(extra.begin(), extra.end(), std::greater<>{});
        extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
        if (extra.size() > *r.max_intermediate) extra.resize(static_cast<std::size_t>(*r.max_intermediate));
        // Deepest requested rewinds first, then the deepest distinct ladder
        // rungs that fit within the same intermediate limit.
        if (r.stride) {
            for (auto k = std::bit_floor((last - 1) / r.stride); k && extra.size() < *r.max_intermediate; k >>= 1) {
                const auto p = k * r.stride;
                if (eligible(p) && !std::binary_search(marks.begin(), marks.end(), p) &&
                    std::find(extra.begin(), extra.end(), p) == extra.end()) extra.push_back(p);
            }
        }
        marks.insert(marks.end(), extra.begin(), extra.end());
    }
    std::sort(marks.begin(), marks.end());
    marks.erase(std::unique(marks.begin(), marks.end()), marks.end());
    return marks;
}

}  // namespace strix::session
