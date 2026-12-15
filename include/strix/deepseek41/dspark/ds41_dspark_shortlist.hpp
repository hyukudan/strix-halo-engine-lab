#pragma once
// DeepSeek V4.1 DSpark shortlist head: the model's binding of the shared draft domain (strix/spec/dspark/shortlist_domain.hpp).
// Policy values are model data ([drafter.policy.block_shortlist] of models/deepseek-v4.1-flash.toml); the switches:
//   STRIX_DS41_DSPARK_SHORTLIST        unset / 1 (default): on; 0: off, the incumbent domain (anything else is refused)
//   STRIX_DS41_DSPARK_SHORTLIST_ROWS   static rows (ids [0, N) read in place), 1 .. control_begin - 1
//   STRIX_DS41_DSPARK_SHORTLIST_SLOTS  dynamic slots (gathered prompt / committed ids), 1 .. 65536
// Admission (DeviceDrafter::set_vocabulary): the requested vocabulary is the full one (an explicit restricted
// vocabulary keeps its own domain), at least one drafting context (each context owns its own shortlist domain and
// dynamic extra-row table, P1-5) and one or two ranks (world 1 or 2: on a 2-rank pair both ranks hold replicated
// head weights and feed identical token streams in lockstep, splitting the shortlist domain symmetrically across ranks).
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
    ::strix::spec::dspark::shortlist_domain::Config config{};
};

// The switches' raw values (nullptr / "" = unset) -> settings. Invalid values are refused (std::invalid_argument).
[[nodiscard]] inline Settings settings(const char* on, const char* rows, const char* slots) {
    namespace plan = ::strix::spec::dspark::markov_cand_plan;
    Settings s;
    s.requested = ::strix::spec::dspark::markov_gate::parse_switch(on, "STRIX_DS41_DSPARK_SHORTLIST", policy::default_on);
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
// Whether a vocabulary install takes the shortlist domain.
[[nodiscard]] constexpr Admission admit(bool requested, bool full_vocabulary, std::uint32_t sequences,
                                        std::uint32_t world) noexcept {
    if (!requested) return {false, "off"};
    if (!full_vocabulary) return {false, "explicit-vocabulary"};
    if (sequences == 0U) return {false, "sequences"};
    if (world == 0U || world > 2U) return {false, "world"};
    return {true, "shortlist"};
}

}  // namespace strix::ds41::dspark::shortlist
