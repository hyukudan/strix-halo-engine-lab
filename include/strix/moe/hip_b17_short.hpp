#pragma once
#include "strix/exec/hip_graph_cache.hpp"
#include "strix/hip/arch.hpp"
#include "strix/moe/hip_routed_views.hpp"

namespace strix::moe_core {
inline constexpr unsigned short_b17_rows = 16;

inline bool admits_short_b17(const hipDeviceProp_t& props) {
    using namespace strix::hip::arch;
    return target_from_name(props.gcnArchName) == Target::Gfx1151 &&
           props.warpSize == 32;
}

// BuildRoutesView writes the local union size and its largest bucket together.
// Only trim eager grids. Captured grids must cover future routes as well.
inline void trim_b17_grid(ds41::GateUpView& gate, ds41::RoutesProductView& down,
                          unsigned count, unsigned largest) {
    gate.routes.expert_count = down.routes.expert_count = count;
    gate.routes.max_rows = down.routes.max_rows = largest;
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
