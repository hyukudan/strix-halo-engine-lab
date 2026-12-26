#include "thinking_loop_guard.hpp"
#include "strix/serve/reasoning_effort.hpp"

namespace strix::serve {
unsigned ThinkingLoopGuard::budget(unsigned limit, unsigned effort, unsigned requested) noexcept {
    return effort_budget(limit, effort, requested);
}

std::unique_ptr<SamplingHistory> ThinkingLoopGuard::preview() const {
    if (!live()) return {};
    auto copy = std::make_unique<ThinkingLoopGuard>(*this);
    copy->metrics_.reset();
    return copy;
}

float ThinkingLoopGuard::uniq4() const noexcept {
    return count_ < 4 ? 1.F : static_cast<float>(distinct_) / static_cast<float>(std::min(125U, count_ - 3));
}

namespace {
constexpr std::string_view markers[] = {
    "wait", "actually", "let me double", "double-check", "hold on", "let's verify",
    "let me verify", "let me check", "re-check"
};
constexpr bool upper(char c) { return c >= 'A' && c <= 'Z'; }
constexpr bool digit(char c) { return c >= '0' && c <= '9'; }
constexpr bool word_char(char c) { return digit(c) || upper(c) || (c >= 'a' && c <= 'z') || c == '_'; }
}

void ThinkingLoopGuard::Rechecks::finish_word() noexcept {
    if (!word_size) return;
    // Ignore prose synonyms. Count numbers, variables, snake_case and mixed-case identifiers.
    const std::string_view value(word.data(), word_size);
    word_size = 0;
    const bool atom = (value.size() == 1 && value != "a" && value != "A" && value != "I" && value != "i") ||
        std::any_of(value.begin(), value.end(), [](char c) { return digit(c) || c == '_'; }) ||
        std::any_of(value.begin() + 1, value.end(), upper);
    if (!atom) return;
    std::uint64_t hash = 14695981039346656037ULL;
    for (char c : value) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    if (std::find(atoms.begin(), atoms.end(), hash) != atoms.end()) return;
    atoms[next_atom++ % atoms.size()] = hash;
    progress();
}

void ThinkingLoopGuard::Rechecks::push(std::string_view bytes, bool fence_only) noexcept {
    for (char c : bytes) {
        sentence = false;
        if (c == '`' || c == '~') {
            if (++ticks == 3) {
                fenced = !fenced;
                progress();
                ticks = 0;
            }
        } else ticks = 0;
        if (fence_only) continue;
        if (fenced) { line_start = false; word_size = 0; continue; }

        if (line_start && !(prefix_size == 0 && (c == ' ' || c == '\t'))) {
            const std::string_view prefix_text(prefix.data(), prefix_size);
            if (!word_char(c) && std::ranges::find(markers, prefix_text) != std::end(markers)) {
                word_size = 0;  // marker spelling is not an identifier
                episode = true;
                line_start = false;
            } else if (prefix_size < prefix.size()) {
                prefix[prefix_size++] = upper(c) ? static_cast<char>(c - 'A' + 'a') : c;
                const std::string_view candidate(prefix.data(), prefix_size);
                line_start = std::ranges::any_of(markers, [&](auto marker) { return marker.starts_with(candidate); });
            } else line_start = false;
        }
        if (word_char(c)) {
            if (word_size < word.size()) word[word_size++] = c;
            else progress();
        } else if (line_start) word_size = 0;
        else finish_word();

        if (c == '\n') { line_start = true; prefix_size = 0; }
        if (c == '.' || c == '?' || c == '!' || c == '\n') {
            // At most one vote per episode, even across ellipses and blank lines.
            if (episode) { ++streak; episode = false; }
            sentence = true;
        }
    }
}

unsigned ThinkingLoopGuard::plateau() const noexcept {
    if (threshold_ < 2 || !checks_.sentence || checks_.fenced || checks_.streak < threshold_) return 0;
    return checks_.streak - threshold_ + 1;
}

void ThinkingLoopGuard::feed_dry(unsigned token) noexcept {
    const bool was_fenced = checks_.fenced;
    if (bytes_ && (threshold_ || policy_.span_dry || policy_.answer_tail)) {
        try { checks_.push(bytes_(token), closed_ || !threshold_); }
        catch (...) { threshold_ = 0; checks_ = {}; }
    }
    const bool breaker = std::find(breakers_.begin(), breakers_.end(), token) != breakers_.end();
    if (policy_.span_dry || policy_.answer_tail) {
        if (was_fenced || checks_.fenced) dry_.push(token, true);
        else if (breaker) dry_.push_soft(token);
        else dry_.push(token);
    } else dry_.push(token, checks_.fenced || breaker);
}

void ThinkingLoopGuard::commit(std::uint32_t token) noexcept {
    if (std::find(stops_.begin(), stops_.end(), token) != stops_.end()) return;
    if (closed_) {
        if (metrics_) ++metrics_->answer;
        if (tail_) {
            feed_dry(token);
            --tail_;
            LogitPatch predictions;
            dry_.append(predictions, 2, true);
            if (predictions.size) tail_ = 1024;
        }
        return;
    }
    if (metrics_ && (cycle_ || plateau() || (limit_ && count_ > limit_ * 0.75))) ++metrics_->interventions;
    if (token == close_) {
        reason_ = force_reason();
        if (!reason_) reason_ = "natural";
        closed_ = true;
        checks_.fenced = false;
        checks_.ticks = 0;
        if (policy_.answer_tail) tail_ = 1024;
        return;
    }
    feed_dry(token);
    boundary_ = std::find(boundaries_.begin(), boundaries_.end(), token) != boundaries_.end();
    if (policy_.paragraph_loop) {
        echoes_ <<= 1;
        echoes_[0] = dry_.echo() >= 4;
    }
    bool repeating = false;
    for (unsigned p = 1; p <= std::min(128U, count_); ++p) {
        auto& run = matches_[p - 1];
        run = ring_[(count_ - p) % 128] == token ? run + 1 : 0;
        repeating |= run >= std::max(24U, 2 * p);
    }
    ring_[count_++ % 128] = token;
    if (count_ >= 4) {
        Gram next{};
        for (unsigned j = 0; j < 4; ++j) next[j] = ring_[(count_ - 4 + j) % 128];
        // Exactly 125 four-grams span the last 128 tokens. Compare the full keys,
        // excluding the evicted slot, so hash collisions cannot cause a closure.
        const auto slot = (count_ - 4) % 125;
        bool old_present = false, new_present = false;
        for (unsigned j = 0; j < std::min(125U, count_ - 4); ++j) {
            if (j == slot) continue;
            old_present |= grams_[j] == grams_[slot];
            new_present |= grams_[j] == next;
        }
        if (count_ > 128 && !old_present) --distinct_;
        if (!new_present) ++distinct_;
        grams_[slot] = next;
    }
    collapsed_ = count_ >= 128 && uniq4() < 0.42F ? collapsed_ + 1 : 0;
    repeating_ = repeating;
    cycle_ = repeating || collapsed_ >= 96 || (policy_.paragraph_loop && echoes_.count() >= 77) ? cycle_ + 1 : 0;
    if (metrics_) {
        ++metrics_->thinking;
        metrics_->uniq4.store(uniq4(), std::memory_order_relaxed);
    }
}

const char* ThinkingLoopGuard::force_reason() const noexcept {
    if (limit_ && count_ >= limit_) return "budget";
    if (plateau() >= 3) return "recheck_plateau";
    if (cycle_ > 16) return repeating_ ? "exact_loop" : collapsed_ >= 96 ? "ngram_loop" : "paragraph_loop";
    return nullptr;
}

LogitPatch ThinkingLoopGuard::patch() const noexcept {
    LogitPatch out;
    if (closed_) {
        if (tail_) dry_.append(out, 2, true);
        return out;
    }
    if (force_reason()) {
        out.force = close_;
        return out;
    }
    if (!checks_.fenced) dry_.append(out, policy_.span_dry ? 1U : 0U);
    const float ramp = limit_ ? std::max(0.F, 4.F * static_cast<float>(count_) / static_cast<float>(limit_) - 3.F) : 0.F;
    const float cycle = static_cast<float>(cycle_) / 16.F;
    const float usual = std::max(10.F * ramp * ramp, 18.F * cycle * cycle) * (boundary_ ? 1.6F : 1.F);
    const float boost = std::max(usual, 4.F * static_cast<float>(plateau()));
    // DRY has at most 16 continuations. All closure signals share the remaining slot.
    if (boost > 0) out.entries[out.size++] = {close_, boost};
    return out;
}
} // namespace strix::serve
