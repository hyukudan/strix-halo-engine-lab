#pragma once

#include "strix/core/rot_lut325_launch.hpp"
#include "strix/hip_ds41_formats.hpp"

namespace strix::ds41 {

// BatchForward already builds one group per local expert for the ordered combine.
// Borrow its arrays on the same stream through scatter. The second count word
// (largest group) stays with the producer. BM64 borrows the payload and rebuilds only
// descriptor cuts and the short list in the consumer workspace.
inline bool bind_rot_lut_routes(core::rot_lut325::CompactPairsLaunch& plan, const BuildRoutesView& built) {
    if ((plan.tile_rows && (plan.tile_rows != 64U || !plan.short_groups)) || plan.inverse || !plan.valid() || built.ids != plan.ids ||
        built.top_k != plan.top_k || std::uint64_t{built.rows} * built.top_k != plan.assignments ||
        built.first != plan.first || built.end != plan.end || built.base != plan.first ||
        !built.counts || !built.experts || !built.begins || !built.rows_out || !built.slots)
        return false;
    if (!plan.tile_rows) {
        plan.count = built.counts;
        plan.experts = built.experts;
        plan.begins = built.begins;
    }
    plan.rows = built.rows_out;
    plan.slots = built.slots;
    return true;
}

}  // namespace strix::ds41
