#pragma once
// DeepSeek V4.1 DSpark shortlist head: the model's binding of the shared draft domain (strix/spec/dspark/shortlist_domain.hpp).
// Policy values are model data ([drafter.policy.block_shortlist] of models/deepseek-v4.1-flash.toml); the switches:
//   STRIX_DS41_DSPARK_SHORTLIST        unset / 1 (default): on; 0: off, the incumbent domain (anything else is refused).
//                                      Two ranks: only an explicit 1 opts in (unset keeps the full split head).
//   STRIX_DS41_DSPARK_SHORTLIST_ROWS   static rows (ids [0, N) read in place), 1 .. control_begin - 1
//   STRIX_DS41_DSPARK_SHORTLIST_SLOTS  dynamic slots (gathered prompt / committed ids), 1 .. 65536
// Admission (DeviceDrafter::set_vocabulary): the requested vocabulary is the full one (an explicit restricted
// vocabulary keeps its own domain), at least one drafting context (each context owns its own shortlist domain and
// dynamic extra-row table) and a single rank, or two ranks when the switch is set to 1 explicitly and the caller
// certifies replicated histories (DeviceDrafterOptions::replicated_history: both ranks feed every context the same ids
// in the same order, as the EP2 cohort pair does). The split head then halves the shortlist domain by position, like
// the full one, and the ranks compare a digest of every draft's domain and decision before scoring (a mismatch throws).
// Draft identity "shortlist": the drafts can differ from the full head's, the target verifies every drafted row, so
// served ids are unchanged.
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/spec/dspark/markov_cand_gate.hpp"
#include "strix/spec/dspark/markov_cand_plan.hpp"
#include "strix/spec/dspark/shortlist_domain.hpp"

#include <cstdint>
#include <stdexcept>

namespace strix::ds41::dspark::shortlist {

namespace policy = ::strix::model_data::deepseek_v4_1_flash::drafter::policy::block_shortlist;
inline constexpr auto kVocab = static_cast<std::uint32_t>(::strix::model_data::deepseek_v4_1_flash::dims::vocab);
inline constexpr std::uint32_t kMaxSlots = 65536U;

struct Settings {
    bool requested = false;
    bool explicit_on = false;  // the switch is set to 1 (not the unset default): required with two ranks
    ::strix::spec::dspark::shortlist_domain::Config config{};
};

// The switches' raw values (nullptr / "" = unset) -> settings. Invalid values are refused (std::invalid_argument).
[[nodiscard]] inline Settings settings(const char* on, const char* rows, const char* slots) {
    namespace plan = ::strix::spec::dspark::markov_cand_plan;
    Settings s;
    s.requested = ::strix::spec::dspark::markov_gate::parse_switch(on, "STRIX_DS41_DSPARK_SHORTLIST", policy::default_on);
    s.explicit_on = s.requested && on != nullptr && on[0] != '\0';
    auto& g = s.config.geometry;
    g.vocab = kVocab;
    const auto control_begin = static_cast<std::uint32_t>(policy::control_begin);
    g.static_rows = plan::parse_count(rows, "STRIX_DS41_DSPARK_SHORTLIST_ROWS", static_cast<std::uint32_t>(policy::static_rows),
                                      control_begin - 1U);
    g.dynamic_rows = plan::parse_count(slots, "STRIX_DS41_DSPARK_SHORTLIST_SLOTS", static_cast<std::uint32_t>(policy::dynamic_rows),
                                       kMaxSlots);
    g.control[0] = {control_begin, static_cast<std::uint32_t>(policy::control_end)};
    g.control_ranges = 1U;
    s.config.pressure.window = static_cast<unsigned>(policy::miss_window);
    s.config.pressure.window_miss_trigger = static_cast<unsigned>(policy::miss_trigger);
    if (!g.valid()) throw std::invalid_argument("STRIX_DS41_DSPARK_SHORTLIST: invalid shortlist geometry");
    return s;
}

struct Admission {
    bool on = false;
    const char* reason = "off";
};
// Whether two ranks keep a dynamic shortlist domain: the explicit opt-in and histories both ranks replicate.
[[nodiscard]] constexpr bool split_admitted(const Settings& s, bool replicated_history) noexcept {
    return s.requested && s.explicit_on && replicated_history;
}
// Whether a vocabulary install takes the shortlist domain. split: split_admitted (only read with two ranks).
[[nodiscard]] constexpr Admission admit(bool requested, bool full_vocabulary, std::uint32_t sequences,
                                        std::uint32_t world, bool split = false) noexcept {
    if (!requested) return {false, "off"};
    if (!full_vocabulary) return {false, "explicit-vocabulary"};
    if (sequences == 0U) return {false, "sequences"};
    if (world == 0U || world > 2U) return {false, "world"};
    if (world == 2U) return split ? Admission{true, "shortlist-split"} : Admission{false, "split-head"};
    return {true, "shortlist"};
}

}  // namespace strix::ds41::dspark::shortlist
