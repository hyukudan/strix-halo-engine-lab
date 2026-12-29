#pragma once

#include "strix/exec/tierstream_prefetch.hpp"
#include "strix/models/magi2/magi2_geometry.hpp"

namespace strix::magi2 {
// One ticket maps to one buffered WinAsyncReader::start (four simultaneous
// OVERLAPPED spans). Submit the next ticket only after wait() drains all four.
using PrefetchSchedule = exec::ts_policy::LayerPrefetch<moe_layers, 8, experts_per_layer, slot_bytes>;
using PrefetchCalibration = exec::ts_policy::StepCalibration;
inline constexpr auto prefetch_queue_depth = span_bytes.size();
static_assert(prefetch_queue_depth == 4);
static_assert(PrefetchSchedule::staging_bytes == 27 * 1024 * 1024);
} // namespace strix::magi2
