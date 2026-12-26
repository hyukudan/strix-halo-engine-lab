#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Statistics of the entire draft distribution, computed before drawing at this position.
struct DraftFeatures {
    double confidence;  // max q
    double entropy;     // normalized to [0,1]
};

class AcceptanceCalibration {
    static constexpr std::size_t bins = 16;
    static constexpr std::size_t entropy_bins = 4;
    struct Counts {
        double hits;
        double total;
        double mean() const { return hits / total; }
    };

    // Each confidence bin starts with two pseudo-observations centered at its midpoint.
    // Keep raw evidence separate from the fitted curve so later data can split pools.
    struct Curve {
        std::array<Counts, bins> evidence{};
        std::array<double, bins> fitted{};

        double observations = 0;

        Curve() {
            for (std::size_t i = 0; i < bins; ++i) {
                fitted[i] = (static_cast<double>(i) + 0.5) / bins;
                evidence[i] = {2 * fitted[i], 2};
            }
        }

        void observe(std::size_t bin, bool hit) {
            evidence[bin].hits += hit ? 1 : 0;
            ++evidence[bin].total;
            ++observations;
            // Weighted pool-adjacent-violators, in increasing confidence order.
            struct Pool {
                Counts counts;
                std::size_t end;
            };
            std::array<Pool, bins> pools;
            std::size_t size = 0;
            for (std::size_t i = 0; i < bins; ++i) {
                Pool next{evidence[i], i + 1};
                while (size && pools[size - 1].counts.mean() > next.counts.mean()) {
                    const auto prev = pools[--size].counts;
                    next.counts.hits += prev.hits;
                    next.counts.total += prev.total;
                }
                pools[size++] = next;
            }
            std::size_t j = 0;
            for (std::size_t i = 0; i < size; ++i)
                while (j < pools[i].end) fitted[j++] = pools[i].counts.mean();
        }
    };

    static std::size_t band(double t) {
        if (!(t >= 0 && std::isfinite(t))) throw std::invalid_argument("invalid temperature");
        return t == 0 ? 0 : t < 0.5 ? 1 : t < 0.9 ? 2 : 3;
    }

    static std::size_t bucket(double x, std::size_t count) {
        if (!(x >= 0 && x <= 1)) throw std::invalid_argument("invalid draft probability or entropy");
        return x == 1 ? count - 1 : static_cast<std::size_t>(x * static_cast<double>(count));
    }

    using Positions = std::vector<Curve>;
    std::array<std::array<Positions, entropy_bins>, 4> curves_;
    // A greedy match is a comparison of two modes. The draft probability
    // of its mode can be small even when the target picks the same token.
    // Share verified outcomes across positions to inform sparse bins.
    Counts greedy_{1, 2};
    bool frozen_ = false;

public:
    // Take a private snapshot at request start for deterministic seeded planning.
    [[nodiscard]] AcceptanceCalibration fixed() const {
        auto copy = *this;
        copy.frozen_ = true;
        return copy;
    }

    [[nodiscard]] double predict(double temperature, std::size_t position, DraftFeatures q) const {
        const auto& positions = curves_[band(temperature)][bucket(q.entropy, entropy_bins)];
        const auto bin = bucket(q.confidence, bins);
        const double local = position < positions.size() ? positions[position].fitted[bin]
                                                         : (static_cast<double>(bin) + 0.5) / bins;
        if (temperature != 0) return local;
        // Treat pooled accuracy as two extra observations while a position
        // is sparse. Use one weight per curve to retain monotonicity.
        const double seen = position < positions.size() ? positions[position].observations : 0;
        return local + 2 / (4 + seen) * (greedy_.mean() - local);
    }

    // Pass exactly the verified window after the round. The suffix beyond the
    // first miss carries no evidence, even when its logits were computed.
    void observe(double temperature, std::span<const DraftFeatures> verified, std::size_t accepted) {
        if (accepted > verified.size()) throw std::invalid_argument("invalid accepted prefix");
        if (frozen_) return;
        auto& by_entropy = curves_[band(temperature)];
        const auto seen = accepted + (accepted < verified.size());
        for (const auto q : verified.first(seen)) {
            bucket(q.entropy, entropy_bins);
            bucket(q.confidence, bins);
        }
        if (temperature == 0) {
            greedy_.hits += static_cast<double>(accepted);
            greedy_.total += static_cast<double>(seen);
        }
        for (std::size_t j = 0; j < seen; ++j) {
            const auto q = verified[j];
            auto& positions = by_entropy[bucket(q.entropy, entropy_bins)];
            if (positions.size() <= j) positions.resize(j + 1);
            positions[j].observe(bucket(q.confidence, bins), j < accepted);
        }
    }
};

}  // namespace strix::spec
