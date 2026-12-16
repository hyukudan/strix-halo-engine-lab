#include "thinking_loop_guard.hpp"
#include "strix/serve/reasoning_effort.hpp"

namespace strix::serve {
unsigned ThinkingLoopGuard::budget(unsigned limit, unsigned effort, unsigned requested) noexcept {
    return effort_budget(limit, effort, requested);
}

std::unique_ptr<SamplingHistory> ThinkingLoopGuard::preview() const {
    if (closed_) return {};
    auto copy = std::make_unique<ThinkingLoopGuard>(*this);
    copy->metrics_.reset();
    return copy;
}

float ThinkingLoopGuard::uniq4() const noexcept {
    return count_ < 4 ? 1.F : static_cast<float>(distinct_) / static_cast<float>(std::min(125U, count_ - 3));
}

void ThinkingLoopGuard::commit(std::uint32_t token) noexcept {
    if (std::find(stops_.begin(), stops_.end(), token) != stops_.end()) return;
    if (closed_) {
        if (metrics_) ++metrics_->answer;
        return;
    }
    if (metrics_ && (cycle_ || (limit_ && count_ > limit_ * 0.75))) ++metrics_->interventions;
    if (token == close_) {
        reason_ = force_reason();
        if (!reason_) reason_ = "natural";
        closed_ = true;
        return;
    }
    boundary_ = std::find(boundaries_.begin(), boundaries_.end(), token) != boundaries_.end();
    dry_.push(token, std::find(breakers_.begin(), breakers_.end(), token) != breakers_.end());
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
    cycle_ = repeating || collapsed_ >= 96 ? cycle_ + 1 : 0;
    if (metrics_) {
        ++metrics_->thinking;
        metrics_->uniq4.store(uniq4(), std::memory_order_relaxed);
    }
}

const char* ThinkingLoopGuard::force_reason() const noexcept {
    if (limit_ && count_ >= limit_) return "budget";
    if (cycle_ > 16) return repeating_ ? "exact_loop" : "ngram_loop";
    return nullptr;
}

LogitPatch ThinkingLoopGuard::patch() const noexcept {
    LogitPatch out;
    if (closed_) return out;
    if (force_reason()) {
        out.force = close_;
        return out;
    }
    dry_.append(out);
    const float ramp = limit_ ? std::max(0.F, 4.F * static_cast<float>(count_) / static_cast<float>(limit_) - 3.F) : 0.F;
    const float cycle = static_cast<float>(cycle_) / 16.F;
    const float boost = std::max(10.F * ramp * ramp, 18.F * cycle * cycle);
    if (boost > 0) out.entries[out.size++] = {close_, boost * (boundary_ ? 1.6F : 1.F)};
    return out;
}
} // namespace strix::serve
