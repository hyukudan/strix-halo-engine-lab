#include "strix/spec/lookup/context_proposer.hpp"

#include "strix/env_flags.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace strix::spec {

SamMode resolve_sam_mode(SamMode requested) {
    if (requested == SamMode::off || session::speculation_environment_requested_off()) return SamMode::off;
    if (requested != SamMode::inherit) return requested;
    switch (envcfg::choice("STRIX_SPEC_DUAL_SAM", {"off", "standalone", "hybrid", "0", "1"}, 0)) {
        case 1:
        case 4: return SamMode::standalone;
        case 2: return SamMode::hybrid;
        default: return SamMode::off;
    }
}

std::uint32_t Proposal::bucket() const {
    // Resumed copy runs: two classes only (run < 16, >= 16), so a growing run keeps its evidence.
    if (resumed) return match_length < 16 ? 4U : 5U;
    return match_length < 4 ? 0 : match_length < 8 ? 1 : match_length < 16 ? 2 : 3;
}

ContextProposer::ContextProposer(const ProposerConfig& config) : config_(config) {
    auto& sam = config_.dual_sam;
    sam.mode = resolve_sam_mode(sam.mode);
    if (sam.enabled()) {
        policy_.emplace(sam);
        return;
    }
    if (!config.defer_index) materialize_index();
    if (config_.min_match == 0) throw std::invalid_argument("lookup min_match must be >= 1");
    constexpr std::uint32_t max_edit_scan = 4096;
    if (config_.edit_copy_scan > max_edit_scan) throw std::invalid_argument("lookup edit_copy_scan exceeds 4096");
    config_.edit_copy_scan = envcfg::number<std::uint32_t>("STRIX_SPEC_EDIT_COPY_SCAN", config_.edit_copy_scan,
                                                         0U, max_edit_scan);
}

void ContextProposer::materialize_index() {
    index_ = strix::lookup::make_ngram_index(config_.index);
    for (auto id : deferred_) index_->append(id);
    std::vector<std::uint32_t>().swap(deferred_);
}

void ContextProposer::observe_sam(std::uint32_t proposed, std::uint32_t accepted) noexcept {
    if (policy_ && choice_.route == SamRoute::copy) {
        policy_->observe(proposed, accepted);
        pending_.count = 0;
    }
}

void ContextProposer::reset_confidence() noexcept {
    if (policy_) policy_->reset();
    pending_.count = 0;
    choice_ = {};
}

void ContextProposer::commit(std::span<const std::uint32_t> tokens, const SamPromptPtr& shared_prompt) {
    if (policy_) {
        if (!sam_) {
            // First commit is the prompt. A retained prefix can be followed
            // by another turn, indexed only in this request's dynamic SAM.
            auto& sam = config_.dual_sam;
            if (!sam.prefix) sam.prefix = shared_prompt;
            auto reused = sam_prefix_size(sam.prefix, tokens, sam.limits.prompt_states);
            if (!reused) {
                sam.prefix = make_sam_prompt(tokens, sam.limits.prompt_states);
                reused = tokens.size();
            }
            sam_.emplace(sam.prefix, sam.limits.generation_states);
            tokens = tokens.subspan(reused);
        }
        if (pending_.count && !tokens.empty()) {
            // Shadow feedback on a one-row pass, or a context-only caller
            // with no explicit verify receipt. Never score unobserved ids.
            const auto tried = std::min(pending_.ids().size(), tokens.size());
            const auto kept = greedy_matching_prefix(pending_.ids().first(tried), tokens);
            policy_->observe(static_cast<std::uint32_t>(tried), static_cast<std::uint32_t>(kept));
            pending_.count = 0;
        }
        sam_->commit(tokens);
        return;
    }
    if (!index_) {
        if (tokens.size() <= config_.index.capacity - deferred_.size()) {
            deferred_.insert(deferred_.end(), tokens.begin(), tokens.end());
            return;
        }
        materialize_index();
    }
    for (const auto token : tokens) {
        if (cursor_valid_) {
            const auto next = cursor_ + 1;
            // The successor must be an older committed token (not the one being appended) still in the ring.
            if (next < index_->tokens() && next >= index_->oldest() && index_->at(next) == token) {
                cursor_ = next;
                ++run_;
            } else {
                cursor_valid_ = false;
                run_ = 0;
            }
        }
        index_->append(token);
    }
}

Proposal ContextProposer::propose(std::span<const std::uint32_t> extra, std::uint32_t max_len) {
    Proposal p;
    propose(p, extra, max_len);
    return p;
}

// A record starts with two literal tokens and one varying field. Two older records with distinct field values must
// agree on the continuation. At a differing position each must repeat its own field, which the proposal replaces
// with the current field. All examples are disjoint, and the proposal stops at the first unexplained difference.
void ContextProposer::propose_edit(Proposal& out, std::size_t max_len) const {
    constexpr std::uint32_t literal_anchors = 2;
    if (config_.edit_copy_scan == 0U || config_.min_match > literal_anchors || max_len < 2U) return;
    const auto end = index_->tokens();
    const auto first = end - std::min<std::uint64_t>(config_.edit_copy_scan, end - index_->oldest());
    constexpr std::uint64_t header = 3;
    constexpr std::uint64_t min_record = header + 2;
    if (end - first < 2U * min_record + header) return;
    const auto current = end - header;
    const auto head0 = index_->at(current);
    const auto head1 = index_->at(current + 1U);
    const auto field = index_->at(current + 2U);

    std::uint64_t recent = current;
    std::uint32_t recent_field = field;
    for (auto pos = current - min_record + 1U; pos > first;) {
        --pos;
        if (index_->at(pos) != head0 || index_->at(pos + 1U) != head1) continue;
        const auto older_field = index_->at(pos + 2U);
        if (recent == current) {
            recent = pos;
            recent_field = older_field;
            continue;
        }
        if (recent - pos < min_record || older_field == recent_field) continue;
        const auto room = std::min({std::uint64_t{max_len}, current - recent - header, recent - pos - header});
        std::array<std::uint32_t, max_proposal> continuation{};
        std::size_t n = 0;
        bool substituted = false;
        for (; n < room; ++n) {
            const auto a = index_->at(pos + header + n);
            const auto b = index_->at(recent + header + n);
            if (a == b) continuation[n] = a;
            else if (a == older_field && b == recent_field) {
                continuation[n] = field;
                substituted = true;
            } else break;
        }
        if (n >= 2U && substituted) {
            out.tokens.assign(continuation.begin(), continuation.begin() + static_cast<std::ptrdiff_t>(n));
            out.match_length = literal_anchors;
            out.distance = current - recent;
            return;
        }
    }
}

// Constant-step numeric/periodic counter continuation on an ordinary lookup miss:
// detects either 3 full records of period P (1..16) with exactly one constant-step slot and P-1 matching literals,
// or 2*P+1 trailing tokens where the counter sits at the end (e.g. `10, 11, 12` or `1, ',', 2, ',', 3`).
// Bounded O(P^2) ring reads, zero heap allocations on miss, never modifies the literal copy cursor.
void ContextProposer::propose_counter(Proposal& out, std::span<const std::uint32_t> extra,
                                      std::span<std::uint32_t> scratch) const {
    if (!config_.counter_continuation || scratch.empty()) return;
    constexpr std::uint32_t kMaxPeriod = 16;
    constexpr std::int64_t kMaxStep = 64;
    const std::uint64_t committed = index_->tokens();
    const std::uint64_t low = index_->oldest();
    const std::uint64_t total = committed + extra.size();
    if (total < low + 3U) return;
    const std::uint64_t avail = total - low;
    const auto tok = [&](std::uint64_t pos) -> std::uint32_t {
        return pos < committed ? index_->at(pos) : extra[static_cast<std::size_t>(pos - committed)];
    };
    const auto valid_step = [](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::int64_t& step_out) -> bool {
        const std::int64_t v0 = static_cast<std::int64_t>(a);
        const std::int64_t v1 = static_cast<std::int64_t>(b);
        const std::int64_t v2 = static_cast<std::int64_t>(c);
        const std::int64_t step = v1 - v0;
        if (step == 0 || v2 - v1 != step || step < -kMaxStep || step > kMaxStep) return false;
        step_out = step;
        return true;
    };

    for (std::uint32_t period = 1U; period <= kMaxPeriod; ++period) {
        // Case 1: 3 full aligned records of length `period` at the tail (any counter phase c in [0, period)).
        if (avail >= 3ULL * period) {
            const std::uint64_t base = total - 3ULL * period;
            std::uint32_t counter_slot = period;
            std::int64_t step = 0;
            bool ok = true;
            for (std::uint32_t j = 0; j < period; ++j) {
                const auto a = tok(base + j);
                const auto b = tok(base + period + j);
                const auto c = tok(base + 2ULL * period + j);
                if (a == b && b == c) continue;
                std::int64_t s = 0;
                if (counter_slot != period || !valid_step(a, b, c, s)) {
                    ok = false;
                    break;
                }
                counter_slot = j;
                step = s;
            }
            if (ok && counter_slot < period) {
                std::uint32_t matched = 3U * period;
                if (period == 1U) {
                    // Extend bare progression backward to report true run length.
                    std::uint64_t back = base;
                    while (matched < max_proposal && back > low) {
                        const std::int64_t prev = static_cast<std::int64_t>(tok(back - 1U));
                        const std::int64_t curr = static_cast<std::int64_t>(tok(back));
                        if (curr - prev != step) break;
                        --back;
                        ++matched;
                    }
                }
                if (matched >= config_.min_match) {
                    const std::int64_t last_val = static_cast<std::int64_t>(tok(base + 2ULL * period + counter_slot));
                    std::size_t n = 0;
                    for (; n < scratch.size(); ++n) {
                        const std::uint32_t slot = static_cast<std::uint32_t>(n % period);
                        if (slot == counter_slot) {
                            const std::int64_t rec = static_cast<std::int64_t>(1U + n / period);
                            const std::int64_t next = last_val + rec * step;
                            if (next < 0 || next > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
                                break;
                            scratch[n] = static_cast<std::uint32_t>(next);
                        } else {
                            scratch[n] = tok(base + 2ULL * period + slot);
                        }
                    }
                    if (n > 0U) {
                        out.tokens.assign(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n));
                        out.match_length = std::min(matched, max_proposal);
                        out.distance = period;
                        return;
                    }
                }
            }
        }

        // Case 2: 2*period + 1 trailing tokens where the counter sits at the end (no leading literals before record 0).
        if (period >= 2U && avail >= 2ULL * period + 1U) {
            const std::uint64_t end = total - 1U;
            std::int64_t step = 0;
            if (valid_step(tok(end - 2ULL * period), tok(end - period), tok(end), step)) {
                bool ok = true;
                for (std::uint32_t j = 1U; j < period; ++j) {
                    if (tok(end - 2ULL * period + j) != tok(end - period + j)) {
                        ok = false;
                        break;
                    }
                }
                const std::uint32_t matched = 2U * period + 1U;
                if (ok && matched >= config_.min_match) {
                    const std::int64_t last_val = static_cast<std::int64_t>(tok(end));
                    std::size_t n = 0;
                    for (; n < scratch.size(); ++n) {
                        const std::uint32_t offset = static_cast<std::uint32_t>((n + 1U) % period);
                        if (offset == 0U) {
                            const std::int64_t rec = static_cast<std::int64_t>(1U + n / period);
                            const std::int64_t next = last_val + rec * step;
                            if (next < 0 || next > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
                                break;
                            scratch[n] = static_cast<std::uint32_t>(next);
                        } else {
                            scratch[n] = tok(end - period + offset);
                        }
                    }
                    if (n > 0U) {
                        out.tokens.assign(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n));
                        out.match_length = std::min(matched, max_proposal);
                        out.distance = period;
                        return;
                    }
                }
            }
        }
    }
}

void ContextProposer::propose(Proposal& p, std::span<const std::uint32_t> extra, std::uint32_t max_len) {
    p.tokens.clear();
    p.match_length = 0; p.distance = 0; p.resumed = false; p.run = 0;
    p.sam_source = SamSource::none;
    p.hit_count = 0;
    if (policy_) {
        const auto room = 1U + std::min(max_len, kSamMaxDraft - 1U);
        const bool eligible = sam_ && (!extra.empty() || sam_->match_length() >= config_.dual_sam.min_match);
        const auto match = eligible ? sam_->propose(std::max(1U, room - 1U), extra) : SamProposal{};
        choice_ = policy_->choose(match, room);
        if (extra.empty()) {
            pending_ = match;
            pending_.count = match.match_len < config_.dual_sam.min_match ? 0U :
                choice_.route == SamRoute::copy ? choice_.rows - 1U : std::min(1U, match.count);
        }
        if (choice_.route == SamRoute::copy) {
            const auto ids = match.ids().first(choice_.rows - 1U);
            p.tokens.assign(ids.begin(), ids.end());
            p.match_length = match.match_len;
            p.distance = tokens() + extra.size() - 1U - match.source_end;
            p.sam_source = match.source;
            p.hit_count = match.hit_count;
        }
        return;
    }
    max_len = std::min(max_len, max_proposal);
    if (max_len == 0 || tokens() < 2) return;
    if (!index_) materialize_index();
    std::array<std::uint32_t, max_proposal> buffer{};
    const std::span<std::uint32_t> out(buffer.data(), max_len);
    if (cursor_valid_) {
        // The cursor predicts stream positions after the last committed token; extra must follow the same source.
        bool follows = true;
        for (std::size_t i = 0; i < extra.size() && follows; ++i) {
            const auto source = cursor_ + 1 + i;
            follows = source < index_->tokens() && index_->at(source) == extra[i];
        }
        if (follows) {
            const auto n = index_->continuation(cursor_ + extra.size(), extra, out);
            if (n > 0) {
                p.tokens.assign(buffer.begin(), buffer.begin() + std::ptrdiff_t(n));
                p.match_length = run_ + std::uint32_t(extra.size());
                p.distance = index_->tokens() - 1 - cursor_;
                p.resumed = true;
                p.run = run_id_;
                return;
            }
        }
    }
    const auto m = index_->longest(extra, config_.min_match, strix::lookup::max_draft);
    if (m.length == 0) {
        if (extra.empty()) propose_edit(p, max_len);
        if (p.tokens.empty()) propose_counter(p, extra, out);
        return;
    }
    const auto n = index_->continuation(m.source_end, extra, out);
    if (n == 0) return;
    p.tokens.assign(buffer.begin(), buffer.begin() + std::ptrdiff_t(n));
    p.match_length = m.length;
    p.distance = m.distance;
    if (extra.empty()) {  // a fresh source for the committed stream: follow it from now on
        cursor_valid_ = true;
        cursor_ = m.source_end;
        run_ = m.length;
        p.run = ++run_id_;
    }
}

}  // namespace strix::spec
