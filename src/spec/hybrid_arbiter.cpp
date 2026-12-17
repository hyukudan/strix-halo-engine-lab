#include "strix/spec/hybrid_proposer.hpp"

#include <algorithm>

namespace strix::spec {
namespace {
// Hash newest first so all three indices share the same prefix.
unsigned mix(unsigned hash, unsigned token) {
    hash = (hash ^ token) * 16777619U;
    return hash ^ (hash >> 16);
}
} // namespace

void HybridArbiter::commit(Tokens tokens) {
    for (auto value : tokens) {
        // Index only occurrences with a known continuation. Position zero
        // is the chain sentinel. Absolute positions invalidate overwritten links.
        auto& slot = ring_[end_ % capacity];
        unsigned h = 0;
        for (unsigned j = 1; j <= 4 && j <= end_; ++j) {
            h = mix(h, token(end_ - j));
            if (j < 2) continue;
            auto& head = heads_[j - 2][h % buckets];
            slot.prev[j - 2] = head;
            head = end_;
        }
        slot.token = value;
        ++end_;
    }
}

void HybridArbiter::copy_history(std::vector<Token>& out) const {
    out.clear();
    for (auto p = end_ > capacity ? end_ - capacity : 0; p < end_; ++p) out.push_back(token(p));
}

HybridArbiter::Match HybridArbiter::find(unsigned width) const {
    const auto first = end_ > capacity ? end_ - capacity : 0;
    const auto available = end_ - first + size_;
    if (available < width) return {};
    const auto tail = [&](unsigned j) {
        return j <= size_ ? output_[size_ - j] : token(end_ - (j - size_));
    };
    unsigned h = 0;
    for (unsigned j = 1; j <= width; ++j) h = mix(h, tail(j));
    Match best{};
    // Frequency rescue over the most recent bounded sample, newest wins ties.
    std::array<Token, 32> values{};
    std::array<unsigned, 32> counts{};
    unsigned used = 0, peak = 0;
    auto p = heads_[width - 2][h % buckets];
    for (unsigned probe = 0; probe < 32 && p >= first + width;
         ++probe, p = ring_[p % capacity].prev[width - 2]) {
        unsigned n = 0;
        while (n < 8 && n < available && p > first + n && token(p - n - 1) == tail(n + 1)) ++n;
        if (n < width) continue;
        if (width == 2) {
            unsigned i = 0;
            while (i < used && values[i] != token(p)) ++i;
            if (i == used) values[used++] = token(p);
            if (++counts[i] > peak) {
                peak = counts[i];
                best = {p, n};
            }
        } else if (n > best.length || (n == best.length && end_ - best.at < limit_ - size_)) {
            best = {p, n};
            if (n == 8 && end_ - p >= limit_ - size_) break;
        }
    }
    return best;
}

void HybridArbiter::append(Match m, unsigned count) {
    if (!m.length) return;
    for (unsigned j = 0; j < count && size_ < limit_ && m.at < end_; ++j) output_[size_++] = token(m.at++);
}

void HybridArbiter::rescue() {
    append(find(3), 2);
    if (!size_) append(find(2), 1);
}

bool HybridArbiter::begin(unsigned limit) {
    limit_ = std::min(limit, 7U);
    neural_ = size_ = 0;
    launch_ = false;
    if (!limit_) return false;
    if (cooldown_) {
        --cooldown_;
        rescue();
    } else {
        const auto m = find(4);
        append(m, m.length >= 8 ? 7U : survival_ >= .75 ? 5U : 4U);
        launch_ = !size_;
    }
    return launch_;
}

HybridArbiter::Tokens HybridArbiter::finish(Tokens neural) {
    if (launch_) {
        neural_ = size_ = std::min(limit_, static_cast<unsigned>(neural.size()));
        std::copy_n(neural.begin(), neural_, output_.begin());
        if (!size_) {
            cooldown_ = 2;
            rescue();
        } else if (size_ < limit_) {
            append(find(4), 2);
        }
    }
    return Tokens(output_).first(size_);
}

void HybridArbiter::observe(unsigned accepted) {
    if (!size_) return;
    if (!neural_) survival_ = .75 * survival_ + .25 * std::min(accepted, size_) / size_;
    if (accepted) rejects_ = 0;
    else if (++rejects_ >= 2) {
        cooldown_ = 2;
        rejects_ = 0;
    }
}
} // namespace strix::spec
