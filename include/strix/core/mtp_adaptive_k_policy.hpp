#pragma once

#include <cfloat>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_MTP_K_HD __host__ __device__
#else
#define STRIX_MTP_K_HD
#endif

namespace strix::core {

// One owner per independent workload. Batch sizes round up to 1, 2, 4, 8,
// or 16 (also covers larger batches). Updates and selections are serialized.
class MtpAdaptiveKPolicy {
public:
    static constexpr int max_k = 5;

    // Sample alpha[position] conditional on reaching this zero-based position.
    // Skip untested positions after a rejection. The first sample seeds the EMA.
    STRIX_MTP_K_HD constexpr bool observe(int batch, int position, float acceptance,
                                          float weight = 0.125f) noexcept {
        if (batch <= 0 || position < 0 || position >= max_k ||
            !(acceptance >= 0 && acceptance <= 1 && weight > 0 && weight <= 1))
            return false;
        auto& b = buckets_[index(batch)];
        auto& a = b.alpha[position];
        if (!b.seen[position] || weight == 1) a = acceptance;
        else a += static_cast<double>(weight) * (acceptance - a);
        b.seen[position] = true;
        return true;
    }

    // Invalid and unseen positions contribute zero.
    [[nodiscard]] STRIX_MTP_K_HD constexpr double alpha(int batch, int position) const noexcept {
        if (batch <= 0 || position < 0 || position >= max_k) return 0;
        return buckets_[index(batch)].alpha[position];
    }

    // First informed choice maximizes throughput. Later switches require a
    // relative gain over the incumbent, except that a losing or tied draft
    // always yields to target-only. Invalid calls leave history untouched.
    [[nodiscard]] STRIX_MTP_K_HD constexpr int select(
        int batch, float target_verify_ms, float draft_step_ms,
        float hysteresis = 0.03f) noexcept {
        if (batch <= 0 || !(target_verify_ms > 0 && target_verify_ms <= FLT_MAX &&
                            draft_step_ms >= 0 && draft_step_ms <= FLT_MAX &&
                            hysteresis >= 0 && hysteresis <= 1))
            return 0;
        auto& b = buckets_[index(batch)];
        if (!b.seen[0]) return 0;

        // Compare rates by cross multiplication. Double covers the full
        // range of finite float costs, including five draft steps.
        const double target = target_verify_ms;
        const double step = draft_step_ms;
        double prefix = 1;
        double tokens = 1;
        double best_tokens = 1;
        double current_tokens = 1;
        int best = 0;
        for (int k = 1; k <= max_k; ++k) {
            prefix *= b.alpha[k - 1];
            tokens += prefix;
            if (k == b.current) current_tokens = tokens;
            if (tokens * (target + best * step) > best_tokens * (target + k * step)) {
                best = k;
                best_tokens = tokens;
            }
        }
        if (b.current >= 0 && best != b.current && best != 0 &&
            (b.current == 0 || current_tokens * target > target + b.current * step) &&
            best_tokens * (target + b.current * step) <=
                current_tokens * (target + best * step) * (1.0 + hysteresis))
            return b.current;
        b.current = best;
        return best;
    }

private:
    struct Bucket {
        double alpha[max_k]{};
        bool seen[max_k]{};
        int current = -1;
    };
    Bucket buckets_[5]{};

    STRIX_MTP_K_HD static constexpr int index(int batch) noexcept {
        return batch == 1 ? 0 : batch == 2 ? 1 : batch <= 4 ? 2 : batch <= 8 ? 3 : 4;
    }
};

} // namespace strix::core

#undef STRIX_MTP_K_HD
