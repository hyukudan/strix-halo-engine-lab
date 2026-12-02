#pragma once

#include "strix/device_allocation_error.hpp"
#include "strix/session/kv_precision.hpp"

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <utility>

namespace strix::serve {

struct ResidentKvMode {
    session::kv_precision::Resolution precision;
    bool paged = false;
};

// Each load uses the same slot/chunk admission and owns its allocations. Destroy
// the incumbent before loading a candidate so both see the full device budget.
// The probe may report zero slots. A final load preserves normal load errors.
template <class Load>
auto load_resident_kv_regime(ResidentKvMode& selected, const std::optional<ResidentKvMode>& compact,
                            std::uint32_t requested, std::uint32_t context, Load load) {
    if (!compact) return load(selected, false);

    std::uint32_t native_slots = 0;
    std::exception_ptr native_allocation;
    const auto request = " requested_slots=" + std::to_string(requested) + " context=" + std::to_string(context);
    try {
        auto native = load(selected, true);
        native_slots = native.slots;
        if (native_slots >= requested) {
            selected.precision.note = "native KV meets slot target," + request;
            return native;
        }
    } catch (const DeviceAllocationError&) {
        native_allocation = std::current_exception();
    }

    try {
        auto candidate = load(*compact, true);
        if (candidate.slots > native_slots) {
            selected = *compact;
            selected.precision.note = (native_allocation ? "native resident load exhausted device memory"
                                                         : "native KV memory limits slots") +
                std::string(", native_slots=") + std::to_string(native_slots) +
                " effective_slots=" + std::to_string(candidate.slots) + request;
            return candidate;
        }
    } catch (const DeviceAllocationError&) {
        // The compact load may itself exhaust device memory.
    }
    if (native_allocation) std::rethrow_exception(native_allocation);
    auto native = load(selected, false);
    selected.precision.note = "compact KV admits no additional slots, native_slots=" +
                              std::to_string(native.slots) + request;
    return native;
}

}  // namespace strix::serve
