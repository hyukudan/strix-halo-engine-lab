#pragma once

#include "strix/dist/transport_lease.hpp"

namespace strix::deepseek41::prefill_lease {

using dist::transport_lease::Binding;
using dist::transport_lease::Counters;
using dist::transport_lease::Decision;
using dist::transport_lease::Ledger;
using dist::transport_lease::Offer;
using dist::transport_lease::Pairing;
using dist::transport_lease::Scope;
using dist::transport_lease::pair;

struct Request {
    bool requested = false;    // STRIX_DS41_PREFILL_LEASE=1 (and not the baseline)
    bool persist = false;      // STRIX_DS41_PREFILL_LEASE_PERSIST=1
    bool distributed = false;  // the run exchanges with the other rank
    bool task = false;         // a PrefillTask owns the run: it parks at unit boundaries with other communicator users between
};

// persist without requested is nothing: the lease is the switch, persistence its form.
[[nodiscard]] constexpr Decision resolve(const Request& r) noexcept {
    if (!r.requested) return {false, false, false, "off"};
    if (r.task) return {true, false, false, "task-transport-ownership"};
    if (!r.distributed) return {true, false, false, "not-distributed"};
    return {true, true, r.persist, r.persist ? "persistent-channel" : "draft-channel"};
}

}  // namespace strix::deepseek41::prefill_lease
