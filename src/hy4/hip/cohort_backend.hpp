#pragma once

// Hy4 HIP binding of the shared multi-request decoder: declared data only, the shared packed slot cohort
// (strix/serve/packed_slot_cohort.hpp) with the shared per-lane MTP drafts (strix/serve/slot_mtp_drafts.hpp) does the rest.
// Forward::forward_slots computes every row bitwise as the slot alone (hy4_hip_forward.hpp, "slots"); the engine contract
// is rows::SlotEngine (hy4_hip_rows.hpp). Declared: the verify forward's rows (rows::kMaxVerifyRows, every lane's rows of a
// round together), the prompt geometry, the widest MTP pass and the drafter arms of models/hy4-flash.toml.
// Home: specific (declared data only).

#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "hy4/hy4_speculation.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <cstdint>
#include <span>
#include <string_view>

namespace strix::hy4::hipbind {

// The model's declared drafter arms (models/hy4-flash.toml [speculation]): the MTP chain per lane, then lookup.
inline constexpr std::string_view kCohortArms[] = {"mtp", "lookup"};
[[nodiscard]] constexpr std::span<const std::string_view> cohort_arms() noexcept {
    return std::span<const std::string_view>(kCohortArms).subspan(draft_data::mtp ? 0U : 1U,
                                                                 (draft_data::mtp ? 1U : 0U) + (draft_data::lookup ? 1U : 0U));
}

using SlotDrafts = ::strix::serve::SlotMtpDrafts<rows::SlotEngine<Forward>, ::strix::spec::EngineChainDev>;
using SlotCohort = ::strix::serve::PackedSlotCohort<rows::SlotEngine<Forward>, SlotDrafts>;

// The engine glue and the shared cohort over it (the shared cohort is final: held, not derived); cohort() is the
// CohortBackend the shared decoder / session drive.
class HipCohortBackend {
public:
    // prompt_rows: the widest prompt piece of one lane (the serve passes whole prompts: the lone serve's prefill, so a
    // lane's ids equal the lone run's; Forward::prefill windows inside the piece).
    HipCohortBackend(Forward& forward, std::uint32_t lanes, std::uint32_t prompt_rows, bool group_prompts = false)
        : engine_(forward, prompt_rows),
          cohort_(engine_, lanes, rows::kMaxVerifyRows, forward.max_positions(),
                  SlotDrafts::Declared{Forward::kNextnRows, cohort_arms()}) {
        const bool shared = group_prompts && forward.slot_prefill_uses_verify_rows();
        auto passes = ::strix::serve::packed_short_prompt_passes(prompt_rows, rows::kMaxVerifyRows, 0U,
                                                                shared, shared);
        if (!forward.slot_prefill_uses_verify_rows()) passes.group_reason = "hy4-solo-tiled-prefill";
        cohort_.set_prompt_passes(passes);
    }
    HipCohortBackend(const HipCohortBackend&) = delete;
    HipCohortBackend& operator=(const HipCohortBackend&) = delete;

    [[nodiscard]] SlotCohort& cohort() { return cohort_; }
    [[nodiscard]] std::uint32_t lanes() const { return cohort_.lanes(); }
    void set_drafting(bool on) { cohort_.drafts().set_drafting(on); }
    void set_round_drafts(bool on) { cohort_.drafts().set_round_drafts(on); }
    [[nodiscard]] std::uint32_t prompt_rows() const { return engine_.prefill_cap(); }
    // lanes' own speculator steps or the round, chosen per live count from measured cost (CohortConfig::lane_speculation)
    [[nodiscard]] bool select_by_live() const { return lanes() > 1U; }

private:
    rows::SlotEngine<Forward> engine_;  // constructed before the shared cohort that holds a reference to it
    SlotCohort cohort_;
};

}  // namespace strix::hy4::hipbind
