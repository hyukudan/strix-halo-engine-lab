#pragma once

#include "strix/core/ep2_join_phase.hpp"

#include <optional>

namespace strix::nemochonk::gguf_nano {

enum class NanoJoinSite : unsigned { Gdp = 1, Attention = 2, Dense = 3, Moe = 4 };

struct NanoTargetPhase {
    core::Ep2JoinPhase phase;
    unsigned active_c;
    unsigned rows;
    unsigned hidden;
    unsigned latent;
    bool tp2_shexp;
    core::Ep2Join::Wire effective_wire;
    bool direct;
};

struct NanoTargetJoins {
    // When present, agree and exchange this reduction before the routed one.
    std::optional<core::Ep2Join> shared_expert;
    core::Ep2Join primary;
};

[[nodiscard]] constexpr std::optional<NanoTargetJoins>
bind_nano_target_join(const NanoTargetPhase& p, unsigned layer, NanoJoinSite site) noexcept {
    using Phase = core::Ep2JoinPhase;
    constexpr auto limit = std::numeric_limits<unsigned>::max();
    if ((p.phase != Phase::Decode && p.phase != Phase::Prefill) ||
        p.active_c > 32 || layer > (limit >> 4U)) return std::nullopt;

    const auto make_join = [&](unsigned op, unsigned width) {
        return core::Ep2Join{p.phase, p.active_c, p.rows, (layer << 4U) | op,
                             width, p.effective_wire, p.direct};
    };
    unsigned width = p.hidden;
    std::optional<core::Ep2Join> shared;
    switch (site) {
    case NanoJoinSite::Gdp:
    case NanoJoinSite::Attention:
    case NanoJoinSite::Dense: break;
    case NanoJoinSite::Moe:
        width = p.latent;
        if (p.tp2_shexp) {
            if (!width || !p.hidden) return std::nullopt;
            if (p.phase == Phase::Prefill) {
                shared = make_join(5, p.hidden);
                if (!shared->payload_bytes()) return std::nullopt;
            } else {
                if (width > limit - p.hidden) return std::nullopt;
                width += p.hidden;
            }
        }
        break;
    default: return std::nullopt;
    }
    const auto primary = make_join(static_cast<unsigned>(site), width);
    if (!primary.payload_bytes()) return std::nullopt;
    return NanoTargetJoins{shared, primary};
}

} // namespace strix::nemochonk::gguf_nano
