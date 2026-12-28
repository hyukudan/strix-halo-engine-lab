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
        } else if (n == best.length && n < 6 && token(p) != token(best.at)) {
            best.ambiguous = true;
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
    priced_ = false;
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

void HybridArbiter::prepare(unsigned limit) {
    priced_ = true;
    limit_ = std::min(limit, 7U);
    size_ = neural_ = available_ = 0;
    if (!limit_) return;
    if (pause_) {
        --pause_;
        // A short remaining suffix can be verified in one pass. Retry a
        // fresh match after the correction instead of forcing serial steps.
        if (limit_ >= 4) return;
    }
    const auto m = find(4);
    if (!m.length) return;
    ambiguous_ = m.ambiguous;
    bucket_ = m.length - 4;
    append(m, limit_);
    candidate_ = output_;
    available_ = size_;
    size_ = 0;
}

double HybridArbiter::probability(unsigned j) const noexcept {
    constexpr double prior[] = {.82, .85, .88, .91, .94};
    const auto& e = evidence_[bucket_][j];
    return (e.hits + 4 * prior[bucket_]) / (e.seen + 4);
}

bool HybridArbiter::skip_neural_draft() const noexcept {
    return priced_ && !ambiguous_ && limit_ && available_ >= std::min(limit_, 4U) &&
           (bucket_ >= 2 || probability(0) >= .78);
}

HybridArbiter::Tokens HybridArbiter::select(Tokens neural, const Prices& prices) {
    neural_ = size_ = std::min(limit_, static_cast<unsigned>(neural.size()));
    std::copy_n(neural.begin(), neural_, output_.begin());
    if (!available_ || (ambiguous_ && size_) || !(prices.seconds[size_] > 0) || !(prices.seconds[0] > 0))
        return Tokens(output_).first(size_);
    // A streamed verifier amortizes the anchor over a confident continuation.
    // Per-row cold estimates assume independent routes and overprice repeated text.
    if (!size_ && prices.prefer_full_copy && skip_neural_draft() && prices.seconds[available_] > 0) {
        output_ = candidate_;
        size_ = available_;
        return Tokens(output_).first(size_);
    }
    double best = 1. / prices.seconds[0];
    if (size_) best = std::max(best, prices.neural_tokens / (prices.seconds[size_] + prices.neural_draft_seconds));
    double tokens = 1., survival = 1.;
    unsigned winner = 0;
    for (unsigned j = 0; j < available_; ++j) {
        survival *= probability(j);
        tokens += survival;
        const double cost = prices.seconds[j + 1];
        if (cost > 0 && tokens / cost > best) {
            best = tokens / cost;
            winner = j + 1;
        }
    }
    if (winner) {
        output_ = candidate_;
        size_ = winner;
        neural_ = 0;
    }
    return Tokens(output_).first(size_);
}

void HybridArbiter::observe(unsigned accepted, Tokens verified) {
    if (priced_) {
        // Only the accepted prefix and its greedy correction are on the target path.
        for (unsigned j = 0; j < available_ && j <= accepted; ++j) {
            const bool known = j < verified.size();
            if (!known && (j >= size_ || (j == accepted && output_[j] != candidate_[j]))) break;
            auto& e = evidence_[bucket_][j];
            const bool hit = known ? verified[j] == candidate_[j] : j < accepted && output_[j] == candidate_[j];
            e.seen = .9 * e.seen + 1;
            e.hits = .9 * e.hits + (hit ? 1 : 0);
            if (!hit) break;
        }
        if (!neural_ && accepted * 5 < size_ * 2)
            pause_ = 2 + 2 * (size_ - accepted);
        return;
    }
    if (!size_) return;
    if (!neural_) survival_ = .75 * survival_ + .25 * std::min(accepted, size_) / size_;
    if (accepted) rejects_ = 0;
    else if (++rejects_ >= 2) {
        cooldown_ = 2;
        rejects_ = 0;
    }
}
} // namespace strix::spec
