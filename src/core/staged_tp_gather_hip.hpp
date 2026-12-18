#pragma once

#include "xport/tp_gather_hip.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace strix::core {

// HIP launch binding for a staged-only pair. The existing Communicator owns
// copies, validation and the transport. Control may borrow it between gathers.
class StagedTpGatherHip {
public:
    using Link = pair::GatherLink<xport::tp_gather::HipOps, dist::Communicator, pair::NoExchange>;

    StagedTpGatherHip(std::uint32_t rank, std::unique_ptr<dist::Transport> transport, std::size_t capacity)
        : capacity_(capacity), communicator_(dist::Group{rank}, std::move(transport), capacity),
          link_(rank, pair::GatherRoute::staged, &communicator_, nullptr) {}

    [[nodiscard]] Link& link() noexcept { return link_; }
    [[nodiscard]] dist::Transport& transport() noexcept { return communicator_.transport(); }
    // The start-up link measurement over the staged gather form on the engine `stream`, agreed by both ranks (the same
    // probe and agreement as xport::tp_gather::HipPairGather::measure_link). Both ranks call it at the same point,
    // before any decode gather. Restarts the counters.
    [[nodiscard]] dist::LinkCost measure_link(hipStream_t stream) {
        const auto mine = xport::tp_gather::probe_gather_link(link_, stream, capacity_);
        link_.reset_counters();
        return dist::agree(communicator_.transport(), mine);
    }

private:
    std::size_t capacity_;
    dist::Communicator communicator_;
    Link link_;
};

} // namespace strix::core
