#include "strix/spec/lookup/context_proposer.hpp"

#include "strix/env_flags.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <array>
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
    index_ = strix::lookup::make_ngram_index(config.index);
    if (config_.min_match == 0) throw std::invalid_argument("lookup min_match must be >= 1");
    constexpr std::uint32_t max_edit_scan = 4096;
    if (config_.edit_copy_scan > max_edit_scan) throw std::invalid_argument("lookup edit_copy_scan exceeds 4096");
    config_.edit_copy_scan = envcfg::number<std::uint32_t>("STRIX_SPEC_EDIT_COPY_SCAN", config_.edit_copy_scan,
                                                         0U, max_edit_scan);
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
    if (max_len == 0 || index_->tokens() < 2) return;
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
