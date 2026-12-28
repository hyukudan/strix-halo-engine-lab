#pragma once
// DeepSeek V4.1 DSpark shortlist head: the model's binding of the shared draft domain (strix/spec/dspark/shortlist_domain.hpp).
// Policy values are model data ([drafter.policy.block_shortlist] of models/deepseek-v4.1-flash.toml); the switches:
//   STRIX_DS41_DSPARK_SHORTLIST        unset / 0 (default): off, the full 129,280 vocab (unblocks head & chain graphs);
//                                      1: opt-in shortlist (anything else is refused). Two ranks also require replicated histories.
//   STRIX_DS41_DSPARK_SHORTLIST_ROWS   static rows (ids [0, N) read in place), 1 .. control_begin - 1
//   STRIX_DS41_DSPARK_SHORTLIST_SLOTS  dynamic slots (gathered prompt / committed ids), 1 .. 65536
// Admission (DeviceDrafter::set_vocabulary): the requested vocabulary is the full one (an explicit restricted
// vocabulary keeps its own domain), at least one drafting context (each context owns its own shortlist domain and
// dynamic extra-row table) and a single rank, or two ranks when the switch is set to 1 explicitly and the caller
// certifies replicated histories (DeviceDrafterOptions::replicated_history: both ranks feed every context the same ids
// in the same order, as the EP2 cohort pair does). The split head then halves the shortlist domain by position, like
// the full one. The ranks agree the admission once at set_rank (split_admission_word, exchanged before any draft; a rank
// that opted in alone, or with other rows / slots, throws on both ranks) and compare a digest of every draft's domain,
// decision and depth before scoring (a mismatch throws on both ranks).
// Draft identity "shortlist": the drafts can differ from the full head's, the target verifies every drafted row, so
// served ids are unchanged.
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/spec/dspark/markov_cand_gate.hpp"
#include "strix/spec/dspark/markov_cand_plan.hpp"
#include "strix/spec/dspark/shortlist_domain.hpp"

#include <array>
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
// The words two ranks with replicated histories exchange once at set_rank (world 2), before any draft and any domain
// install: a tag, whether this rank keeps the dynamic domain on the split head (split_admitted) and, if so, its geometry
// (static rows, dynamic slots; zero when not admitted). Both ranks see both words, so unequal words (one rank opted in
// alone, or different rows / slots) throw on both ranks before either drafts: no rank makes a per-draft digest exchange
// its peer would not make.
inline constexpr std::uint32_t kSplitWordTag = 0x44534C32U;  // "DSL2"
using SplitWord = std::array<std::uint32_t, 4>;
[[nodiscard]] constexpr SplitWord split_admission_word(const Settings& s, bool replicated_history) noexcept {
    if (!split_admitted(s, replicated_history)) return {kSplitWordTag, 0U, 0U, 0U};
    return {kSplitWordTag, 1U, s.config.geometry.static_rows, s.config.geometry.dynamic_rows};
}
// Both ranks' words -> whether the pair keeps the split shortlist (true), keeps the full split head (false) or refuses
// (std::runtime_error, raised on both ranks since each holds both words).
[[nodiscard]] inline bool split_agreed(const SplitWord& local, const SplitWord& peer) {
    if (local != peer)
        throw std::runtime_error(
            local[0] != peer[0] ? "ds41 dspark shortlist-split: the peer rank sent no shortlist admission word"
            : local[1] != peer[1]
                ? "ds41 dspark shortlist-split: only one rank set STRIX_DS41_DSPARK_SHORTLIST=1 (set it on both ranks, or on neither)"
                : "ds41 dspark shortlist-split: the ranks' STRIX_DS41_DSPARK_SHORTLIST_ROWS / _SLOTS differ");
    return local[1] == 1U;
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
