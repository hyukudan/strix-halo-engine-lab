#pragma once

#include "strix/env_flags.hpp"
#include "strix/lowprec/grouped_decode.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/cycle_receipt.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>

namespace strix::moe_core {

inline bool hip_moe_round_trace_enabled() {
    return envcfg::flag("STRIX_HIP_MOE_ROUND_TRACE", false, EnvFlagMatch::exact);
}

// Bound from the resident weight formats once. Replaying a captured forward
// does not run the host-side MoE dispatcher again.
class HipGroupedRoundReceipt {
public:
    HipGroupedRoundReceipt(lowprec::GroupedDecodeCapability capability, bool packed)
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
            profile::record_decline({lowprec::kHipRegisterDecodeIdentity.data(), "wmma", choice.name,
                                     profile::DeclineOrigin::backend, {}, choice.decline}, std::cerr);
    }

private:
    struct Schedule {
        const char* name;
        const char* decline;
        bool refused = false;
    };

    Schedule schedule(const serve::CohortVerifyWork& work, std::size_t solo_passes, unsigned solo_rows) const {
        if (capability_.min_rows == 0U) return {incumbent_, "disabled"};
        if (work.passes == 0U && solo_passes == 0U) return {"unreported", "target-pass-unreported"};
        if (!capability_.register_wmma) return {"legacy-grouped-policy", "register-decode-disabled"};
        if (!supported_) return {incumbent_, "weight-format", true};
        if (work.max_pass_rows > capability_.max_rows ||
            (solo_passes == 1U && solo_rows > capability_.max_rows))
            return {"mixed-or-incumbent", "row-limit", true};
        if (unsupported_) return {"mixed-register-decode", "weight-format", true};
        return {lowprec::kHipRegisterDecodeIdentity.data(), "none"};
    }

    lowprec::GroupedDecodeCapability capability_;
    const char* incumbent_;
    bool supported_ = false, unsupported_ = false;
};

}  // namespace strix::moe_core
