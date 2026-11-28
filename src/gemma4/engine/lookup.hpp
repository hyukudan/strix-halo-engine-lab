#pragma once

// Prompt-lookup (n-gram) drafting for the gemma4 engine: the index is the engines' shared one (strix/lookup/index.hpp).
#include "strix/lookup/index.hpp"
#include "strix/spec/drafting.hpp"
#include "strix/model_data/nemotron_3_5_bolt_e4b.hpp"

namespace strix::gemma4::engine::lookup {
using strix::lookup::Index;
using strix::lookup::IndexConfig;
using strix::lookup::make_ngram_index;
using strix::lookup::Match;
using strix::lookup::max_draft;
} // namespace strix::gemma4::engine::lookup

// ------------------------------------------------------------------------------------------------ hybrid session
#include "gemma4/engine/coordinator.hpp"

namespace strix::gemma4::engine::lookup {

// STRIX_G4_LOOKUP: auto (default; also 1/on) = offer a copy arm beside any loaded model drafter | 0/off.
struct LookupConfig {
    bool enabled = model_data::nemotron_3_5_bolt_e4b::speculation::lookup;
    std::uint32_t min_length = 2;    // STRIX_G4_LOOKUP_MIN (1..16): shortest match proposed
    double margin = 1.0;             // STRIX_G4_LOOKUP_MARGIN (1..2): lookup must beat the alternative by this factor
    std::uint32_t evidence = 4;      // shadow-scored candidates a match bucket needs before it may be used
    IndexConfig index;               // STRIX_G4_LOOKUP_TOKENS (capacity)
    [[nodiscard]] static LookupConfig from_environment();
    [[nodiscard]] strix::serve::Json json() const;
};

// Gemma's staged-row adapter feeds the shared proposer and reports committed windows to the shared selector.
struct DraftArm {
    std::string name;
    DraftFactory factory;
};
[[nodiscard]] DraftFactory arm_factory(std::vector<DraftArm> models, LookupConfig config);
[[nodiscard]] DraftFactory hybrid_factory(DraftFactory inner, LookupConfig config, std::string model_arm = "model");
[[nodiscard]] inline bool wraps(const LookupConfig& config, bool drafting_off) {
    return config.enabled && !drafting_off;
}

} // namespace strix::gemma4::engine::lookup
