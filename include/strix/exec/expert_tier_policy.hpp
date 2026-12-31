#pragma once

#include <algorithm>
#include <cmath>
#include <compare>
#include <cstddef>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::exec {

// Synchronous placement simulator. No allocation of payloads or changes to
// ExpertTierCache leases. Each expert occupies at most one resident slot.
class ExpertTierPolicy {
public:
    using Key = std::size_t;
    enum class Mode { lru, decay, pinned, temporal, entropy };
    enum class Source { device, ram, ssd };

    // History is oldest first. Zero-count ties use a caller-supplied shuffled
    // order so expert numbering cannot leak popularity into preload.
    ExpertTierPolicy(Mode mode, Key layers, Key width, Key device, Key ram,
                     std::span<const Key> history, std::vector<Key> order)
        : mode_(mode), width_(width), ram_limit_(ram) {
        if (!layers || !width || order.size() / width != layers || order.size() % width ||
            device > order.size() || ram > order.size() - device)
            throw std::invalid_argument("invalid tier geometry");
        entries_.resize(order.size());
        for (Key k : order) {
            auto& e = entries_.at(k);
            if (e.last) throw std::invalid_argument("duplicate preload key");
            e.last = ++clock_;
        }
        for (Key k : history) {
            auto& e = entries_.at(k);
            ++e.frequency;
            e.last = ++clock_;
        }
        limits_ = mode == Mode::entropy ? budgets(layers, device) : std::vector<Key>{device};
        gpu_.resize(limits_.size());
        std::sort(order.begin(), order.end(), [&](Key a, Key b) {
            if (mode == Mode::pinned && entries_[a].frequency != entries_[b].frequency)
                return entries_[a].frequency > entries_[b].frequency;
            return rank(a) > rank(b);
        });
        for (Key k : order) {
            const Key i = pool(k);
            if (gpu_[i].size() < limits_[i]) place(k, Source::device);
            else if (ram_.size() < ram_limit_) place(k, Source::ram);
        }
    }

    Source source(Key k) const { return entries_.at(k).source; }
    Key device_budget(Key layer) const { return limits_.at(layer); }

    Source access(Key k) {
        auto& e = entries_.at(k);
        const auto before = e.source;
        if (mode_ == Mode::pinned && before == Source::device) return before;
        remove(k);
        e.last = ++clock_;
        ++e.frequency;
        if (mode_ == Mode::temporal && !e.touched) {
            touched_.push_back(k);
            e.touched = true;
        }
        const Key i = pool(k);
        auto& g = gpu_[i];
        if (mode_ != Mode::pinned && limits_[i] &&
            (g.size() < limits_[i] || rank(k) > *g.begin())) {
            place(k, Source::device);
            if (g.size() <= limits_[i]) return before;
            k = g.begin()->key;
            remove(k);
        }
        place(k, Source::ram);
        if (ram_.size() > ram_limit_) remove(ram_.begin()->key);
        return before;
    }

    // Call once after each complete step. A previous-step key outranks
    // frequency for exactly one step. Keep counts even for bypassed misses.
    void finish_step() {
        if (mode_ == Mode::temporal) {
            for (Key k : previous_) boost(k, false);
            for (Key k : touched_) {
                entries_[k].touched = false;
                boost(k, true);
            }
            // Promote newly boosted RAM residents before the next step.
            auto& g = gpu_.front();
            while (!g.empty() && !ram_.empty() && *ram_.rbegin() > *g.begin()) {
                const Key hot = ram_.rbegin()->key, cold = g.begin()->key;
                remove(hot);
                remove(cold);
                place(hot, Source::device);
                place(cold, Source::ram);
            }
            previous_.clear();
            previous_.swap(touched_);
        }
        if (frequency_mode() && ++steps_ % 8 == 0) {
            for (Key k = 0; k < entries_.size(); ++k) {
                auto& e = entries_[k];
                if (!e.frequency) continue;
                const auto tier = e.source;
                remove(k);
                e.frequency /= 2;
                place(k, tier);
            }
        }
    }

private:
    struct Entry {
        Key frequency{}, last{};
        Source source = Source::ssd;
        bool boosted{}, touched{};
    };
    struct Rank {
        bool boosted;
        Key frequency, last, key;
        auto operator<=>(const Rank&) const = default;
    };
    using Pool = std::set<Rank>;
    bool frequency_mode() const { return mode_ == Mode::decay || mode_ == Mode::temporal; }
    Key pool(Key k) const { return mode_ == Mode::entropy ? k / width_ : 0; }
    Rank rank(Key k) const {
        const auto& e = entries_[k];
        return {e.boosted, frequency_mode() ? e.frequency : 0, e.last, k};
    }
    void remove(Key k) {
        auto& s = entries_[k].source;
        if (s == Source::device) gpu_[pool(k)].erase(rank(k));
        if (s == Source::ram) ram_.erase(rank(k));
        s = Source::ssd;
    }
    void place(Key k, Source s) {
        entries_[k].source = s;
        if (s == Source::device) gpu_[pool(k)].insert(rank(k));
        if (s == Source::ram) ram_.insert(rank(k));
    }
    void boost(Key k, bool on) {
        const auto tier = source(k);
        remove(k);
        entries_[k].boosted = on;
        place(k, tier);
    }

    // D'Hondt allocation with a one-bit floor for unseen/deterministic layers.
    std::vector<Key> budgets(Key layers, Key slots) const {
        std::vector<double> weight(layers, 1.0);
        std::vector<Key> result(layers);
        for (Key i = 0; i < layers; ++i) {
            double total = 0;
            for (Key j = 0; j < width_; ++j)
                total += static_cast<double>(entries_[i * width_ + j].frequency);
            if (!total) continue;
            for (Key j = 0; j < width_; ++j) {
                const double p = static_cast<double>(entries_[i * width_ + j].frequency) / total;
                if (p) weight[i] -= p * std::log2(p);
            }
        }
        for (Key n = 0; n < slots; ++n) {
            Key best = 0;
            double score = -1;
            for (Key i = 0; i < layers; ++i) {
                const double value = weight[i] / static_cast<double>(result[i] + 1);
                if (result[i] < width_ && value > score) {
                    score = value;
                    best = i;
                }
            }
            ++result[best];
        }
        return result;
    }

    Mode mode_;
    Key width_, ram_limit_, clock_{}, steps_{};
    std::vector<Entry> entries_;
    std::vector<Key> limits_, previous_, touched_;
    std::vector<Pool> gpu_;
    Pool ram_;
};
} // namespace strix::exec
