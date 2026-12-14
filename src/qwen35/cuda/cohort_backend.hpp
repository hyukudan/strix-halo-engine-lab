#pragma once

#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/cuda_spec.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <array>
#include <span>
#include <stdexcept>

namespace strix::qwen35 {

[[nodiscard]] inline std::uint32_t cuda_cohort_slot_limit() {
    return serve::wide_cohort_rows_enabled() ? serve::kWideCohortServingSlots : exec::kStepMaskRows;
}

// Bind the CUDA slot API to the shared packed engine contract. The slot forward
// keeps each row's arithmetic and lets the shared cohort commit decode windows.
class CudaCohortSlots {
public:
    explicit CudaCohortSlots(CudaEngine& engine) : engine_(engine) {}
    [[nodiscard]] CudaEngine& engine() const { return engine_; }
    operator CudaEngine&() const { return engine_; }  // SlotMtpDrafts shares the engine's MTP execution.
    [[nodiscard]] std::uint32_t vocab() const { return engine_.config().vocab; }
    [[nodiscard]] bool aborts_slot_windows() const { return true; }
    void configure_slots(std::uint32_t slots) { engine_.configure_slots(slots, engine_.has_mtp()); }
    void reset_slot(std::uint32_t slot) { engine_.reset_slot(slot); }
    void release_slot(std::uint32_t) {}  // reset by the next request's first prefill
    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> top, bool want_head,
                       std::uint32_t score_row0 = 0U) {
        std::array<SlotRows, exec::kCohortTableMaxRows> slots{};
        for (std::size_t i = 0; i < groups.size(); ++i) slots[i] = {groups[i].slot, groups[i].rows};
        const auto members = static_cast<std::uint32_t>(groups.size());
        const bool all_eager = eager == members;
        const auto total_rows = static_cast<std::uint32_t>(top.size());
        const auto score_rows = want_head && score_row0 < total_rows ? total_rows - score_row0 : 0U;
        const auto want = score_rows != 0U ? LogitRows::all : LogitRows::none;
        rows_ = engine_.forward_slots(slots.data(), members, ids.data(), want, all_eager,
                                      all_eager ? 0U : eager, want == LogitRows::none ? 0U : score_row0);
        if (want == LogitRows::none) return;
        // Single stream sync for both the eager prompt commit queued inside forward_slots and top readback.
        try {
            engine_.read_top(rows_, score_rows, top.data() + score_row0, score_row0);
        } catch (...) {
            if (!all_eager) {
                const std::array<std::uint32_t, exec::kCohortTableMaxRows> discard{};
                engine_.commit_slots(discard.data());
            }
            throw;
        }
    }
    [[nodiscard]] RowsOut slot_rows() const { return rows_; }
    void read_slot_logits(std::uint32_t row, std::span<float> logits) const {
        engine_.read_logits(rows_, row, logits.data());
    }
    void commit_slots(std::span<const std::uint32_t> keep) { engine_.commit_slots(keep.data()); }

private:
    CudaEngine& engine_;
    RowsOut rows_{};
};

using CudaCohortDrafts = serve::SlotMtpDrafts<CudaEngine, CudaChainDev>;
using CudaCohortBackend = serve::PackedSlotCohort<CudaCohortSlots, CudaCohortDrafts>;

inline CudaCohortBackend cuda_cohort_backend(CudaCohortSlots& slots, std::uint32_t lanes) {
    if (lanes == 0U || lanes > cuda_cohort_slot_limit())
        throw std::invalid_argument("Qwen CUDA cohort: slots exceed the target capacity");
    const auto limits = serve::cohort_startup_step_limits();
    lanes = limits.slots(lanes);
    constexpr auto short_rows = exec::kStepMaskRows;
    const auto native_rows = serve::wide_cohort_rows_enabled() ? exec::kCohortTableMaxRows : short_rows;
    const auto window = serve::CohortConfig{}.max_draft + 1U;
    const auto width = serve::cohort_target_rows(limits, native_rows, short_rows, lanes, window);
    CudaCohortBackend backend(slots, lanes, width, slots.engine().options().max_positions,
                              CudaCohortDrafts::Declared{short_rows, model_data::qwen3_8_27b::drafter::arms});
    backend.set_prompt_passes({.group_rows = width, .emits_first = false});
    return backend;
}

}  // namespace strix::qwen35
