#pragma once
// One engine drafter offered as an arm of the shared per-regime selector (strix/spec/arm_selector.hpp). The command
// line (serve::SerialGenerationDecoder::chain_arms) and the served lane (serve::CohortBackend::lane_chain_arms) declare
// the same data: the drafter (owned by the engine), its receipt name, its probe gates (ArmSelector::add
// probe_min_tokens: probe it only while the active arm emits at least this many tokens per pass; probe_max_tokens:
// only while it emits at most this many) and its tie declaration (wins_ties: it takes inconclusive probes, stated
// from device receipts). Arm 0 is the fallback (always available). Two or more arms run under one ArmSelector; fewer
// run as one drafter. Never changes ids.

#include "strix/spec/block_setup.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>

namespace strix::spec {

class ChainDrafter;  // strix/spec/block_drafter.hpp

struct ChainArm {
    ChainDrafter* chain = nullptr;
    std::string name;
    double probe_min_tokens = 0.0;
    bool wins_ties = false;
    double probe_max_tokens = std::numeric_limits<double>::infinity();
    // Optional frontier/width requirement for a challenger; sampled and greedy use the same predicate.
    std::function<bool(std::uint64_t, std::uint32_t)> available{};
    bool copy = true;  // let this arm use the shared copy source if enabled by the backend
    // Arm-specific tuning and seeds; when supplied they replace the request's common ones.
    std::function<void(BlockConfig&)> tune{};
    std::function<void(BlockDrafter&)> seed{};
};

// The block setup of one arm: its chain, its own tuning / seed when supplied, and copy off when the arm declines it.
inline void bind_chain_arm(BlockSetup& setup, const ChainArm& offer, ChainDrafter* chain) {
    setup.chain = [chain](BlockConfig&) { return chain; };
    if (offer.tune) setup.tune = offer.tune;
    if (offer.seed) setup.seed = offer.seed;
    if (!offer.copy)
        setup.tune = [tune = std::move(setup.tune)](BlockConfig& c) {
            if (tune) tune(c);
            c.copy = false;
        };
}

}  // namespace strix::spec
