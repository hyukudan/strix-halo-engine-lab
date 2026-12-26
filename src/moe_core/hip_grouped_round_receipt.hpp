#pragma once

#include "strix/env_flags.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/cycle_receipt.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string_view>

namespace strix::moe_core {

inline bool hip_moe_round_trace_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_ROUND_TRACE", false, EnvFlagMatch::exact);
    return enabled;
}

// Observe the actual MoE dispatch once per target phase, width and path.
// Capture sees the same dispatch as eager execution. A replay uses that program.
class HipGroupedWidthReceipt {
public:
    void observe(lowprec::ExpertBatchDecodeCapability capability, unsigned rows, bool decode, bool prefill,
                 bool packed, bool grouped, bool fp16 = false) {
        if (!enabled_) return;
        if (fp16) {
            const unsigned phase = prefill ? 2U : decode ? 0U : 1U;
            const auto width = std::min(rows, exec::kCohortTableMaxRows + 1U);
            if (fp16_widths_[phase].test(width)) return;
            fp16_widths_[phase].set(width);
            std::fprintf(stderr, "strix-wide-moe-width/v1 phase=%s rows=%u arithmetic=%s grouped_min_rows=1\n",
                         prefill ? "prefill" : decode ? "decode" : "verify", rows,
                         lowprec::kHipGroupedFp16DecodeIdentity.data());
            return;
        }
        if (prefill || rows > exec::kCohortTableMaxRows) return;
        const auto path = grouped ? 2U : packed ? 1U : 0U;
        auto& seen = widths_[decode ? 0U : 1U][path];
        if (seen.test(rows)) return;
        seen.set(rows);

        const std::string_view identity = grouped ? capability.identity() : packed ? "packed-r1" : "grouped-bf16-auto";
        std::fprintf(stderr, "strix-wide-moe-width/v1 phase=%s rows=%u arithmetic=%s grouped_min_rows=%u\n",
                     decode ? "decode" : "verify", rows, identity.data(), capability.min_rows);
    }

private:
    bool enabled_ = hip_moe_round_trace_enabled();
    std::array<std::bitset<exec::kCohortTableMaxRows + 2U>, 3> fp16_widths_{};
    std::array<std::array<std::bitset<exec::kCohortTableMaxRows + 1U>, 3>, 2> widths_{};
};

// Bound from the resident weight formats once. Replaying a captured forward
// does not run the host-side MoE dispatcher again.
class HipGroupedRoundReceipt {
public:
    HipGroupedRoundReceipt(lowprec::ExpertBatchDecodeCapability capability, bool packed)
        : capability_(capability), incumbent_(packed ? "packed-r1" : "grouped-bf16-auto") {}

    void bind_format(weight::microscaled::MatrixFormat format) {
        const bool admitted = capability_.admits(capability_.min_rows, format);
        supported_ |= admitted;
        unsupported_ |= !admitted;
    }

    void operator()(std::uint64_t round, const serve::CohortVerifyWork& work,
                    std::size_t solo_passes, unsigned solo_rows) const {
        const auto choice = schedule(work, solo_passes, solo_rows);
        const auto passes = work.passes + solo_passes;
        const double mean_rows = passes == 0U ? 0.0
            : (static_cast<double>(work.physical_rows) + solo_rows) / static_cast<double>(passes);
        std::fprintf(stderr,
                     "strix-wide-moe/v1 round=%llu passes=%zu rows_per_pass_mean=%.3f "
                     "cohort_passes=%u cohort_rows=%u cohort_rows_per_pass_max=%u "
                     "solo_passes=%zu solo_rows=%u schedule=%s decline_reason=%s\n",
                     static_cast<unsigned long long>(round), passes, mean_rows, work.passes,
                     work.physical_rows, work.max_pass_rows, solo_passes, solo_rows, choice.name, choice.decline);
        if (choice.refused)
            profile::record_decline({capability_.identity().data(), "grouped-bf16", choice.name,
                                     profile::DeclineOrigin::backend, {}, choice.decline}, std::cerr);
    }

private:
    struct Schedule {
        const char* name;
        const char* decline;
        bool refused = false;
    };

    Schedule schedule(const serve::CohortVerifyWork& work, std::size_t solo_passes, unsigned solo_rows) const {
        if (capability_.min_rows == 0U)
            return {incumbent_, "disabled"};
        if (work.passes == 0U && solo_passes == 0U) return {"unreported", "target-pass-unreported"};
        const bool register_wmma = capability_.register_wmma;
        if (!supported_) return {incumbent_, "weight-format", register_wmma};
        if (work.max_pass_rows > capability_.max_rows ||
            (solo_passes == 1U && solo_rows > capability_.max_rows))
            return {"mixed-or-incumbent", "row-limit", register_wmma};
        if (unsupported_) return {"mixed-format-expert-batch-decode", "weight-format", register_wmma};
        // Register scheduling uses the device-side expert histogram. Pass
        // geometry alone identifies the arithmetic, but cannot resolve that schedule.
        return {capability_.identity().data(), "none"};
    }

    lowprec::ExpertBatchDecodeCapability capability_;
    const char* incumbent_;
    bool supported_ = false, unsupported_ = false;
};

}  // namespace strix::moe_core
