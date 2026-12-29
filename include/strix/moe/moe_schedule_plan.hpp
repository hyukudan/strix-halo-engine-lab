#pragma once

#include "strix/moe/dhondt_splitk.hpp"
#include "strix/moe/expert_tile_lookup.hpp"
#include "strix/moe/w2_independent_tiling.hpp"

namespace strix::moe {

enum class ScheduleStatus {
    ok, invalid_problem, invalid_tile, overflow, invalid_budget, too_many_splits, insufficient_scratch
};

struct SplitRange {
    std::uint64_t begin, end; // K elements, half-open
};

// One projection at a time. Scratch is packed by expert, row, output
// (including gate/up streams), then ascending split. Unsplit rows write directly.
template <std::uint32_t MaxExperts>
class MoeSchedulePlan {
    using Count = std::uint64_t;
    using Index = std::uint32_t;
    Index offsets_[MaxExperts + 1]{};
    Count bases_[MaxExperts]{};
    DhondtSplitK<MaxExperts> allocation_{};
    Index experts_{};
    Count k_{}, outputs_{}, bytes_{};
    independent_tiling::Tile tile_{};
    ScheduleStatus status_ = ScheduleStatus::invalid_problem;

    constexpr explicit MoeSchedulePlan(ScheduleStatus status) noexcept : status_(status) {}

public:
    // Score unsplit geometry independently for W1 and W2. D'Hondt alone
    // determines the actual split counts, weighted by live rows.
    static constexpr MoeSchedulePlan build(const independent_tiling::Problem& p,
        const independent_tiling::Tile* candidates, Count count, TileProjection projection,
        Index budget, Count scratch_bytes) noexcept {
        using namespace independent_tiling;
        using S = ScheduleStatus;
        const bool up = projection == TileProjection::w1_gate_up;
        if ((!up && projection != TileProjection::w2_down) || !p.rows || !p.experts ||
            p.experts > MaxExperts || p.partial_bytes != sizeof(float))
            return MoeSchedulePlan(S::invalid_problem);
        if (!candidates || !count) return MoeSchedulePlan(S::invalid_tile);
        for (Count i = 0; i < count; ++i)
            if (!expert_tile_lookup(candidates[i].bm).valid || candidates[i].split_k != 1)
                return MoeSchedulePlan(S::invalid_tile);

        MoeSchedulePlan plan(S::ok);
        plan.experts_ = static_cast<Index>(p.experts);
        Index work[MaxExperts]{};
        for (Index i = 0; i < plan.experts_; ++i) {
            if (p.rows[i] > UINT32_MAX - plan.offsets_[i]) return MoeSchedulePlan(S::overflow);
            work[i] = static_cast<Index>(p.rows[i]);
            plan.offsets_[i + 1] = plan.offsets_[i] + work[i];
        }
        const auto geometry = w2_independent_tiling(p, candidates, count);
        if (geometry.status == Status::overflow) return MoeSchedulePlan(S::overflow);
        if (geometry.status == Status::invalid_tile) return MoeSchedulePlan(S::invalid_tile);
        if (geometry.status != Status::ok) return MoeSchedulePlan(S::invalid_problem);
        plan.tile_ = (up ? geometry.w1 : geometry.w2).tile;
        if (plan.grid().reason() != TileReason::ok) return MoeSchedulePlan(S::overflow);
        plan.k_ = up ? p.hidden : p.intermediate;
        plan.outputs_ = up ? p.intermediate : p.hidden;
        if (up && !independent_tiling::detail::multiply(plan.outputs_, p.w1_reads))
            return MoeSchedulePlan(S::overflow);
        plan.allocation_ = plan_dhondt_splitk<MaxExperts>(work, plan.experts_, budget);
        if (!plan.allocation_.valid) return MoeSchedulePlan(S::invalid_budget);
        const Count blocks = independent_tiling::detail::ceil_div(plan.k_, plan.tile_.bk);
        for (Index i = 0; i < plan.experts_; ++i) {
            const Index n = plan.splits(i);
            if (n > blocks) return MoeSchedulePlan(S::too_many_splits);
            if (n < 2) continue;
            plan.bases_[i] = plan.bytes_ / sizeof(float);
            Count bytes = Count{work[i]} * n;
            if (!independent_tiling::detail::multiply(bytes, plan.outputs_) ||
                !independent_tiling::detail::multiply(bytes, sizeof(float)) ||
                !independent_tiling::detail::add(plan.bytes_, bytes))
                return MoeSchedulePlan(S::overflow);
        }
        if (plan.bytes_ > scratch_bytes) return MoeSchedulePlan(S::insufficient_scratch);
        return plan;
    }

    constexpr ScheduleStatus status() const noexcept { return status_; }
    constexpr Count scratch_bytes() const noexcept { return bytes_; }
    constexpr independent_tiling::Tile geometry() const noexcept { return tile_; }
    constexpr Index splits(Index expert) const noexcept {
        return expert < experts_ ? allocation_.splits[expert] : 0;
    }
    // Borrowed view. Construct once and skip padding entries during dispatch.
    constexpr ExpertTileGrid grid() const & noexcept {
        return ExpertTileGrid(tile_.bm, offsets_, Count{experts_} + 1);
    }
    ExpertTileGrid grid() const && = delete;

    constexpr SplitRange range(Index expert, Index split) const noexcept {
        const Index n = splits(expert);
        if (split >= n) return {};
        const Count blocks = independent_tiling::detail::ceil_div(k_, tile_.bk);
        const Count extra = blocks % n;
        const Count first = (blocks / n) * split + (split < extra ? split : extra);
        const Count last = first + blocks / n + (split < extra);
        return {first * tile_.bk, last == blocks ? k_ : last * tile_.bk};
    }

    // Global packed row. Returns a float index, or UINT64_MAX for no slot.
    constexpr Count slot(Index expert, Index row, Count output, Index split) const noexcept {
        const Index n = splits(expert);
        if (n < 2 || split >= n || output >= outputs_ ||
            row < offsets_[expert] || row >= offsets_[expert + 1]) return UINT64_MAX;
        return bases_[expert] + ((row - offsets_[expert]) * outputs_ + output) * n + split;
    }

    // Serial FP32 left fold after all producers complete. Force each rounding
    // point so reassociation cannot change the order with worker completion.
    bool reduce(const float* scratch, Count available_bytes, Index expert, Index row,
                Count output, float& result) const noexcept {
        const Count first = slot(expert, row, output, 0);
        if (!scratch || available_bytes < bytes_ || first == UINT64_MAX) return false;
        volatile float sum = scratch[first];
        for (Index i = 1; i < splits(expert); ++i) sum = sum + scratch[first + i];
        result = sum;
        return true;
    }
};

} // namespace strix::moe
