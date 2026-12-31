#pragma once

#include "strix/hip/arch.hpp"

#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace strix::hip {

enum class StreamPhase { prefill, decode };

struct WgpStreamMask {
    unsigned reserved_wgps = 0;
    unsigned side_wgps = 0;
    // Logical WGP indices, low bit first. Empty means create an unrestricted
    // stream. A binding using physical CU bits must expand each WGP to a pair.
    std::vector<std::uint32_t> words;
};

// Candidate placement for the side queue only. Keep the main queue unrestricted.
// Round the one-fifth headroom up so even small devices retain a whole WGP.
// Unknown targets and devices too small to partition keep ordinary streams.
inline WgpStreamMask plan_wgp_stream_mask(std::string_view name, unsigned reported, StreamPhase phase) {
    if (phase != StreamPhase::decode || arch::target_from_name(name) != arch::Target::Gfx1151 ||
        reported < 2U || reported > (std::numeric_limits<unsigned>::max)() / 2U)
        return {};

    const unsigned total = arch::processor_units_from(name, reported).workgroup_processors;
    const unsigned reserve = (total + 4U) / 5U;
    WgpStreamMask mask{reserve, total - reserve, {}};
    mask.words.resize((total + 31U) / 32U);
    for (unsigned i = reserve; i < total; ++i)
        mask.words[i / 32U] |= std::uint32_t{1} << (i % 32U);
    return mask;
}

} // namespace strix::hip
