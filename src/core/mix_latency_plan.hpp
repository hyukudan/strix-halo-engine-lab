#pragma once

#include "core/residual_mix_plan.hpp"

namespace strix::core::residual_mix {

// Backend-neutral (plain C++, no device types; the CPU host test includes it). Only CUDA launches a tiled readout
// from it today: HIP launch_mix keeps its bank schedule (rows <= 2 parallel banks), because no HIP tiled readout
// kernel exists; a HIP port would reuse this plan unchanged once a measured HIP readout cost asks for one.
// rows: the readout rows on the third grid axis. Every (tile, query, row) block recomputes the bank scores of its own
// row, so a row's bits are those of the one-row readout of that row (rows are independent in the incumbent too).
struct LatencyGrid {
    unsigned tiles;
    unsigned queries;
    unsigned banks;
    unsigned rows = 1U;
};

[[nodiscard]] inline LatencyGrid latency_grid(const MixArgs& args, unsigned tile_width, unsigned max_width,
                                              unsigned max_rows = 1U) {
    if (tile_width == 0U || args.rows == 0U || args.rows > max_rows || args.width > max_width || !fits(args))
        return {};
    return {(args.width - 1U) / tile_width + 1U, args.query_count, args.bank_count, args.rows};
}

} // namespace strix::core::residual_mix
