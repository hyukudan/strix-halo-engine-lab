#pragma once
#include "strix/exec/hip_graph_cache.hpp"
#include "strix/hip/arch.hpp"
#include "strix/hip_ds41_formats.hpp"

namespace strix::moe_core {
inline constexpr unsigned short_b17_rows = 8;

inline bool admits_short_b17(const hipDeviceProp_t& props) {
    using namespace strix::hip::arch;
    return target_from_name(props.gcnArchName) == Target::Gfx1151 &&
           props.warpSize == 32;
}

// A site owns a single device and arena. Capture only the projections, which
// have no position-dependent parameters. The slot table is read on every
// launch under the current lease. Replacing the table itself forces capture.
struct B17ProjectionKey {
    ds41::GateUpView gate;
    ds41::RoutesProductView down;
    bool operator==(const B17ProjectionKey&) const = default;
};
template<unsigned Layers>
using B17HitGraphs = exec::GraphCache<B17ProjectionKey, Layers * short_b17_rows>;
} // namespace strix::moe_core
