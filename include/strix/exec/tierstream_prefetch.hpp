#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace strix::exec::ts_policy {

// Single dispatcher, one step. Workers return tickets to the dispatcher only
// after draining writes. The consumer releases after its last read (including DMA).
template<std::size_t Layers, std::size_t K, std::size_t Experts, std::size_t SlotBytes>
class LayerPrefetch {
    static_assert(Layers && K && K <= Experts && SlotBytes && SlotBytes <= SIZE_MAX / 2 / K);
public:
    using Route = std::array<std::size_t, K>;
    using Hits = std::array<bool, K>;
    struct Read {
        std::size_t layer, expert, offset, serial;
        bool operator==(const Read&) const = default;
    };
    static constexpr std::size_t staging_bytes = 2 * K * SlotBytes;

    LayerPrefetch() = default;
    LayerPrefetch(const LayerPrefetch&) = delete;
    LayerPrefetch& operator=(const LayerPrefetch&) = delete;

    // Predictions are ranked. Only speculate while the preceding layer owns
    // the opposite bank. Demand replaces all unissued predictions.
    bool predict(std::size_t layer, const Route& route, const Hits& hits) {
        if (!active_ || predicted_ || layer != current_ + 1 || !valid(layer, route))
            return false;
        predicted_ = true;
        pending_ = cursor_ = 0;
        for (std::size_t i = 0; i < K && pending_ < budget_; ++i)
            if (!hits[i]) queue_[pending_++] = route[i];
        return true;
    }

    // Drain any outstanding prediction first. Preserve completed matches even
    // when routing order changed. Cached experts need no staging slot.
    bool demand(std::size_t layer, const Route& route, const Hits& hits) {
        if (active_ || demanded_ || flight_ || layer != current_ || !valid(layer, route))
            return false;
        std::size_t useful = 0;
        for (auto& entry : bank_) {
            if (!entry) continue;
            bool keep = false;
            for (std::size_t i = 0; i < K; ++i)
                keep |= !hits[i] && route[i] == *entry;
            if (keep) ++useful;
            else entry.reset();
        }
        // Halve on wasted reads, recover one position per fully useful batch.
        if (issued_) budget_ = useful < issued_ ? (budget_ + 1) / 2 : (std::min)(K, budget_ + 1);
        issued_ = pending_ = cursor_ = 0;
        demanded_ = true;
        for (std::size_t i = 0; i < K; ++i)
            if (!hits[i] && std::find(bank_.begin(), bank_.end(), route[i]) == bank_.end())
                queue_[pending_++] = route[i];
        return true;
    }

    std::optional<Read> issue() {
        if (flight_ || cursor_ == pending_ || (!active_ && !demanded_)) return {};
        const auto layer = current_ + (active_ ? 1u : 0u);
        for (std::size_t i = 0; i < K; ++i) {
            if (bank_[i]) continue;
            flight_ = Read{layer, queue_[cursor_], base(layer) + i * SlotBytes, ++serial_};
            return flight_;
        }
        throw std::logic_error("TierStream staging overflow");
    }

    // A failed read remains queued for retry and never publishes bytes.
    bool complete(Read ticket, bool success) {
        if (!flight_ || *flight_ != ticket) return false;
        flight_.reset();
        if (success) {
            bank_[(ticket.offset / SlotBytes) % K] = ticket.expert;
            ++cursor_;
            if (!demanded_) ++issued_;
        }
        return true;
    }

    bool acquire(std::size_t layer) {
        if (!demanded_ || layer != current_ || flight_ || cursor_ != pending_) return false;
        consuming_ = bank_;
        bank_ = {};
        active_ = true;
        demanded_ = predicted_ = false;
        return true;
    }

    std::optional<std::size_t> offset(std::size_t layer, std::size_t expert) const {
        if (active_ && layer == current_)
            for (std::size_t i = 0; i < K; ++i)
                if (consuming_[i] == expert) return base(layer) + i * SlotBytes;
        return {};
    }

    bool release(std::size_t layer) {
        if (!active_ || layer != current_) return false;
        active_ = false;
        ++current_;
        return true;
    }

private:
    static constexpr std::size_t base(std::size_t layer) { return layer % 2 * K * SlotBytes; }
    static bool valid(std::size_t layer, const Route& route) {
        if (layer >= Layers) return false;
        for (std::size_t i = 0; i < K; ++i) {
            if (route[i] >= Experts) return false;
            for (std::size_t j = 0; j < i; ++j)
                if (route[j] == route[i]) return false;
        }
        return true;
    }

    std::array<std::optional<std::size_t>, K> bank_{}, consuming_{};
    Route queue_{};
    std::optional<Read> flight_;
    std::size_t current_{}, pending_{}, cursor_{}, serial_{}, issued_{}, budget_{K};
    bool active_{}, demanded_{}, predicted_{};
};

struct StepCalibration {
    double random_gbps, sequential_gbps, cold_ms, warm_ms, warm_hit, compute_ms;

    // Fit serial step time to the two observed points. Treat the residual
    // beyond random I/O and compute as non-overlappable. Only count overlap
    // for bytes actually issued during the preceding layer's compute.
    double predict_ms(std::size_t requests, std::size_t misses, std::size_t slot_bytes,
                      std::size_t speculative_extra, double overlap_ms,
                      bool sequential = false) const {
        if (!requests || misses > requests || !slot_bytes ||
            !(random_gbps > 0 && sequential_gbps > 0 && warm_hit > 0 && warm_hit <= 1 &&
              cold_ms >= warm_ms && warm_ms >= compute_ms && compute_ms >= overlap_ms &&
              overlap_ms >= 0) || !std::isfinite(random_gbps + sequential_gbps + cold_ms))
            throw std::invalid_argument("invalid TierStream calibration or trace");
        const double hit = 1 - double(misses) / double(requests);
        const double serial = std::lerp(cold_ms, warm_ms, hit / warm_hit);
        const double unit = double(slot_bytes) / 1e6;
        const double residual = (std::max)(0.0, serial - compute_ms - double(misses) * unit / random_gbps);
        const double io = (double(misses) + double(speculative_extra)) * unit /
                          (sequential ? sequential_gbps : random_gbps);
        if (overlap_ms > io) throw std::invalid_argument("overlap exceeds I/O");
        return residual + compute_ms + io - overlap_ms;
    }
};
} // namespace strix::exec::ts_policy
