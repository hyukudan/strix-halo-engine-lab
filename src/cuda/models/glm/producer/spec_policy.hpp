#pragma once
// Host-only CUDA GLM-5.3-Flash speculation policy helpers shared by runtime.cu and decode_host tests:
// - ArmSelector binding gating mtp_arm on have_draft (never wasting Probe Pass 0 on a 1-token seed step)
// - Adaptive MTP chain depth K in [1, max_k] (1..3) so high-acceptance spans verify up to 3 MTP drafts
//   while rejected steps immediately drop back to the already-paid K = 1 seed.
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/drafting.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::glm::rtxpf::producer {

inline constexpr unsigned cuda_spec_max_drafts =
    static_cast<unsigned>(::strix::model_data::glm_5_3_flash::drafter::policy::rtx::max_lookup_drafts);
static_assert(cuda_spec_max_drafts >= 1U && cuda_spec_max_drafts <= 3U);

enum CudaSpecArm : std::size_t {
    cuda_mtp_arm = 0,
    cuda_plain_arm = 1,
    cuda_lookup_arm = 2,
};

inline void bind_cuda_spec_selector(strix::spec::ArmSelector& selector, const bool& have_draft,
                                    const strix::spec::Proposal& lookup_proposal) {
    // Gate mtp_arm availability on have_draft so ArmSelector never wastes Pass 0 or a re-probe
    // pass on a 1-token seed step when no draft is ready.
    selector.add("mtp", 0.0, [&have_draft](std::uint64_t, std::uint32_t rows) {
        return rows >= 2U && have_draft;
    });
    selector.add("plain");
    selector.add("lookup", 0.0, [&lookup_proposal](std::uint64_t, std::uint32_t rows) {
        return rows >= 2U && !lookup_proposal.tokens.empty();
    });
}

inline CudaSpecArm select_cuda_spec_arm(strix::spec::ArmSelector& selector, bool spec_always, bool have_draft,
                                        const strix::spec::Proposal& lookup_proposal, std::uint64_t pos,
                                        std::uint32_t rows) {
    if (rows < 2U) return static_cast<CudaSpecArm>(selector.active());
    if (spec_always) {
        if (!lookup_proposal.tokens.empty()) return cuda_lookup_arm;
        return have_draft ? cuda_mtp_arm : cuda_plain_arm;
    }
    return static_cast<CudaSpecArm>(selector.begin_pass(pos, rows));
}

// Layer 45 always executes in decode_step to maintain exact MTP qualification state; always keep
// enqueue_draft active under mtp_spec so plain steps never wipe have_draft into a lockout spiral.
inline constexpr bool cuda_plain_step_seeds_draft(bool mtp_spec) noexcept {
    return mtp_spec;
}

class MtpChainDepth {
public:
    explicit MtpChainDepth(unsigned max_k = cuda_spec_max_drafts) { reset(max_k); }

    void reset(unsigned max_k = cuda_spec_max_drafts) noexcept {
        max_k_ = std::clamp(max_k, 1U, cuda_spec_max_drafts);
        current_k_ = std::min(2U, max_k_);
    }

    [[nodiscard]] unsigned max_k() const noexcept { return max_k_; }
    [[nodiscard]] unsigned current_k() const noexcept { return current_k_; }

    [[nodiscard]] unsigned target_k(unsigned max_drafts_available) const noexcept {
        if (max_drafts_available == 0U) return 0U;
        return std::min(current_k_, max_drafts_available);
    }

    void observe(unsigned drafted, unsigned accepted) noexcept {
        if (drafted == 0U) return;
        if (accepted >= drafted) {
            if (drafted >= current_k_ && current_k_ < max_k_) ++current_k_;
        } else if (accepted == 0U) {
            current_k_ = 1U;
        } else {
            current_k_ = std::clamp(accepted + 1U, 1U, max_k_);
        }
    }

private:
    unsigned max_k_ = cuda_spec_max_drafts;
    unsigned current_k_ = 2U;
};

}  // namespace strix::glm::rtxpf::producer
