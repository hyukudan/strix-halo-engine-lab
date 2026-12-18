#pragma once

// SCL decode controller (strix/quality/scl.hpp): one emitted token per step over ANY engine that offers
//   - its plain one-row decode step with host scores (the probe: the same call, state and bits as serial decode),
//   - optionally the declared tap row's head scores of the last decoded row (the contrast level),
//   - optionally its chain drafter and a verify target with scored windows + whole-window discard (the lookahead).
// Step: decode(input) commits `input` and returns the plain pick and the next row's scores. margin >= tau -> the plain
// pick (no other work). Contrast -> contrast_pick over the tap scores. Lookahead -> the top `branches` candidates each
// get `depth - 1` drafts at the next position; each branch window [candidate, drafts...] is verified with scores and
// discarded (keep 0), so the committed state is always the plain decoder's after `input`; the branch with the best mean
// verified log-probability gives the emitted token, which enters the target as the next step's input.
// Off (Params::on false): the controller is never built. Greedy only (the levels replace the greedy pick).
// Home: shared (host quality layer): no engine, model or device types.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strix/quality/scl.hpp"
#include "strix/spec/block/block_drafter.hpp"

namespace strix::quality::scl {

struct Stats {
    std::uint64_t tokens = 0;
    std::uint64_t contrast = 0, contrast_changed = 0;    // contrast levels run / emitted a non-plain token
    std::uint64_t lookahead = 0, lookahead_changed = 0;  // lookahead levels run / emitted a non-plain token
    std::uint64_t lookahead_rows = 0;                    // scored window rows verified (all branches)
    std::uint64_t declined = 0;  // a level wanted but not runnable here (no tap / no drafts / no scored windows)
    double contrast_ms = 0.0, lookahead_ms = 0.0;
    [[nodiscard]] std::string line() const {
        std::ostringstream s;
        s << "strix-scl/v1 tokens " << tokens << " contrast " << contrast << " changed " << contrast_changed
          << " lookahead " << lookahead << " changed " << lookahead_changed << " rows " << lookahead_rows << " declined "
          << declined << " contrast_ms " << contrast_ms << " lookahead_ms " << lookahead_ms;
        return s.str();
    }
};

struct Hooks {
    // The engine's plain one-row decode step: commits `input`, writes the next row's host scores, returns its pick.
    std::function<std::uint32_t(std::uint32_t input, std::span<float> scores)> decode;
    // Optional: head scores of the declared tap row of the last decoded row; false when no tap row is available.
    std::function<bool(std::span<float> scores)> tap_scores;
    // Optional: up to `k` drafts following `anchor` placed at stream position `position` (fewer or none: no drafter).
    std::function<void(std::uint32_t anchor, std::uint64_t position, std::uint32_t k, std::vector<std::uint32_t>& out)>
        draft;
    spec::VerifyTarget* target = nullptr;  // scored windows + discard; nullptr or unsupported: no lookahead
};

// Indices of the `k` largest scores, descending; ties keep the lower index (as the greedy pick does).
[[nodiscard]] inline std::vector<std::uint32_t> top_k(std::span<const float> scores, std::uint32_t k) {
    std::vector<std::uint32_t> best;
    best.reserve(k);
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        auto at = best.end();
        while (at != best.begin() && scores[*(at - 1)] < scores[i]) --at;
        if (static_cast<std::size_t>(at - best.begin()) >= k) continue;
        best.insert(at, id);
        if (best.size() > k) best.pop_back();
    }
    return best;
}

class Decoder {
public:
    // vocab: the scores row width; capacity: the context positions; eos: the end token (no drafts follow it).
    Decoder(const Params& params, std::uint32_t vocab, std::uint64_t capacity, std::uint32_t eos, Hooks hooks)
        : p_(params), vocab_(vocab), capacity_(capacity), eos_(eos), hooks_(std::move(hooks)), scores_(vocab) {
        validate(p_);
        if (!p_.on || vocab_ == 0U || !hooks_.decode) throw std::invalid_argument("scl decoder: needs on, a vocabulary and a decode step");
        lookahead_ready_ = hooks_.draft && hooks_.target && hooks_.target->supports_scored_windows() && p_.depth > 1U;
    }
    [[nodiscard]] bool lookahead_ready() const noexcept { return lookahead_ready_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

    // `input` is placed at stream position `position` (not yet in the target). Returns the emitted token.
    std::uint32_t step(std::uint32_t input, std::uint64_t position) {
        const auto plain = hooks_.decode(input, std::span<float>(scores_));
        return choose(scores_, plain, position + 1U, Mode::natural).token;
    }

    // How a level is chosen for one row (the Q-gate arms, strix/serve/scl_quality_lever.hpp):
    //   natural    - the margin rule (decide); the SCL decode itself.
    //   forced     - a level runs whatever the margin (the margin's level, else contrast, else lookahead).
    //   never      - no level runs (the plain pick).
    //   structural - the margin's level runs with no effect (contrast alpha 0, one lookahead branch: the plain pick).
    enum class Mode : std::uint8_t { natural, forced, never, structural };
    struct Choice {
        std::uint32_t token = 0;
        bool acted = false;  // a level ran and its result was emitted (structural: always false)
    };

    // One row's choice over `scores` (the row the plain step returned with its pick `plain`); the candidate token
    // sits at stream position `candidate_position`. The committed state is unchanged (lookahead windows discarded).
    Choice choose(std::span<const float> scores, std::uint32_t plain, std::uint64_t candidate_position, Mode mode,
                  std::uint64_t request_capacity = UINT64_MAX) {
        if (scores.size() != vocab_) throw std::invalid_argument("scl decoder: scores row width");
        ++stats_.tokens;
        if (mode == Mode::never) return {plain, false};
        auto level = decide(top2(scores), p_);
        if (mode == Mode::forced && level == Level::keep)
            level = p_.tap_layer != 0U && hooks_.tap_scores ? Level::contrast : Level::lookahead;
        if (level == Level::keep) return {plain, false};
        if (level == Level::lookahead && !lookahead_ready_) {
            ++stats_.declined;
            level = p_.tap_layer != 0U ? Level::contrast : Level::keep;
            if (level == Level::keep) return {plain, false};
        }
        const bool structural = mode == Mode::structural;
        const auto made = level == Level::contrast ? contrast(scores, plain, structural)
                                                   : lookahead(scores, plain, candidate_position, structural,
                                                               std::min(capacity_, request_capacity));
        if (!made.acted || structural) return {plain, false};
        return made;
    }

private:
    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    Choice contrast(std::span<const float> scores, std::uint32_t plain, bool structural) {
        const auto start = Clock::now();
        tap_.resize(vocab_);
        if (!hooks_.tap_scores || !hooks_.tap_scores(std::span<float>(tap_))) {
            ++stats_.declined;
            return {plain, false};
        }
        ++stats_.contrast;
        Params p = p_;
        if (structural) p.alpha = 0.0f;
        const auto pick = contrast_pick(scores, tap_, p);
        if (pick != plain) ++stats_.contrast_changed;
        stats_.contrast_ms += ms_since(start);
        return {pick, true};
    }

    Choice lookahead(std::span<const float> scores, std::uint32_t plain, std::uint64_t next_position, bool structural,
                     std::uint64_t capacity) {
        // Structural: one branch (the plain pick), drafted, verified and discarded as a real branch is.
        const std::uint32_t want = structural ? 1U : p_.branches;
        const auto start = Clock::now();
        auto candidates = top_k(scores, want);
        // The device pick heads the candidates (it equals the host argmax up to ties).
        if (auto it = std::find(candidates.begin(), candidates.end(), plain); it != candidates.end()) {
            std::rotate(candidates.begin(), it, it + 1);
        } else {
            candidates.insert(candidates.begin(), plain);
            candidates.pop_back();
        }
        const auto branches = static_cast<std::uint32_t>(candidates.size());
        if (branches != want) {  // a vocabulary narrower than the branches
            ++stats_.declined;
            return {plain, false};
        }
        const std::uint32_t tail = p_.depth - 1U;
        // Window rows fit the context after the candidate's own position.
        const auto room = next_position + 1U < capacity ? capacity - next_position - 1U : 0U;
        const auto k = static_cast<std::uint32_t>(std::min<std::uint64_t>(tail, room));
        const double lse = log_sum_exp(scores);
        std::vector<double> root(p_.branches, -std::numeric_limits<double>::infinity());
        std::vector<double> rows(static_cast<std::size_t>(p_.branches) * tail, -std::numeric_limits<double>::infinity());
        std::vector<std::uint32_t> drafts, window, greedy;
        bool scored = false;
        for (std::uint32_t b = 0; b < branches; ++b) {
            const auto c = candidates[b];
            root[b] = static_cast<double>(scores[c]) - lse;
            drafts.clear();
            if (k != 0U && c != eos_) hooks_.draft(c, next_position, k, drafts);
            if (drafts.size() > k) drafts.resize(k);
            if (drafts.empty()) continue;
            window.assign(1U, c);
            window.insert(window.end(), drafts.begin(), drafts.end() - 1);
            hooks_.target->verify_scored(window, greedy);
            stats_.lookahead_rows += window.size();
            scored = true;
            // Row r scores the branch's token r + 1 (drafts[r]); the rows after the first verifier mismatch stay -inf.
            for (std::size_t r = 0; r < window.size(); ++r) {
                rows[b * tail + r] = hooks_.target->row_logprob(static_cast<std::uint32_t>(r), drafts[r]);
                if (greedy[r] != drafts[r]) break;
            }
            hooks_.target->discard();
        }
        if (!scored) {
            ++stats_.declined;
            stats_.lookahead_ms += ms_since(start);
            return {plain, false};
        }
        ++stats_.lookahead;
        if (structural) {
            stats_.lookahead_ms += ms_since(start);
            return {plain, true};
        }
        const auto pick = candidates[choose_branch(root, rows, p_).branch];
        if (pick != plain) ++stats_.lookahead_changed;
        stats_.lookahead_ms += ms_since(start);
        return {pick, true};
    }

    Params p_;
    std::uint32_t vocab_;
    std::uint64_t capacity_;
    std::uint32_t eos_;
    Hooks hooks_;
    std::vector<float> scores_, tap_;
    bool lookahead_ready_ = false;
    Stats stats_;
};

}  // namespace strix::quality::scl
