// Exercise the shared drafter profile through the entry point's lookup. Cover default-off schedules,
// per-value identities and refusals for incompatible tiers, backends or sibling levers.
#include "strix/profile/drafter.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace pd = strix::profile::drafter;
using strix::profile::Lookup;
using strix::profile::Name;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

Lookup with(std::string_view key, const char* value) {
    return [key, value](const char* name) -> const char* { return std::string_view(name) == key ? value : nullptr; };
}

// "0", "1" or "refused: <message>".
template <class Fn>
std::string outcome(Fn&& fn) {
    try {
        return fn() ? "1" : "0";
    } catch (const std::invalid_argument& e) {
        return std::string("refused: ") + e.what();
    }
}

constexpr Name kTiers[] = {Name::standard, Name::fast, Name::quality, Name::turbo};

void table_rows() {
    unsigned found = 0U;
    for (const auto& lever : pd::kLevers) {
        expect(strix::profile::identity_defect(lever).empty(),
               std::string(lever.name) + ": every runnable value declares an identity");
        expect(lever.builtin == "0" && lever.off == "0", std::string(lever.name) + ": default off with an off switch");
        for (const auto& value : lever.value) expect(value.empty(), std::string(lever.name) + ": no tier turns it on");
        if (lever.name == pd::kSplitHalf) {
            ++found;
            expect(lever.env == pd::kSplitHalfEnv && lever.kind == strix::profile::Kind::bit_changing &&
                   !lever.runnable[0] && !lever.runnable[1] && !lever.runnable[2] && lever.runnable[3],
                   "split-half: bit-changing, runnable under TURBO only");
        } else if (lever.name == pd::kShortlistHead) {
            ++found;
            expect(lever.env == pd::kShortlistHeadEnv && lever.kind == strix::profile::Kind::bit_changing &&
                   !lever.runnable[0] && lever.runnable[1] && !lever.runnable[2] && lever.runnable[3],
                   "shortlist head: bit-changing, runnable under FAST and TURBO");
            expect(strix::profile::declared_identity(lever.identity, "1") !=
                       strix::profile::declared_identity(lever.identity, "0"),
                   "shortlist head: its own identity");
        } else if (lever.name == pd::kRaggedHead) {
            ++found;
            expect(lever.env == pd::kRaggedHeadEnv && lever.kind == strix::profile::Kind::exact && lever.runnable[0] &&
                   lever.runnable[1] && lever.runnable[2] && lever.runnable[3],
                   "ragged head: EXACT schedule on every tier");
            expect(strix::profile::declared_identity(lever.identity, "1") ==
                       strix::profile::declared_identity(lever.identity, "0"),
                   "ragged head: the incumbent identity");
        } else if (lever.name == pd::kMtpFeedback) {
            ++found;
            expect(lever.env == pd::kMtpFeedbackEnv && lever.kind == strix::profile::Kind::exact &&
                   !lever.runnable[0] && lever.runnable[1] && !lever.runnable[2] && lever.runnable[3] &&
                   strix::profile::declared_identity(lever.identity, "1") == "mtp-burst-survival-feedback@1",
                   "native feedback stays within the burst tiers");
        } else if (lever.name == pd::kTapRing || lever.name == pd::kTapBatch || lever.name == pd::kTapTail ||
                   lever.name == pd::kSurvivalFeedback) {
            ++found;
            const auto key = lever.name == pd::kTapRing ? pd::kTapRingEnv :
                             lever.name == pd::kTapBatch ? pd::kTapBatchEnv :
                             lever.name == pd::kTapTail ? pd::kTapTailEnv : pd::kSurvivalFeedbackEnv;
            expect(lever.env == key && lever.kind == strix::profile::Kind::exact &&
                   strix::profile::declared_identity(lever.identity, "1").ends_with("@1"),
                   std::string(key) + ": a versioned schedule of the target");
        }
    }
    expect(found == 8U, "the schedules and head levers are rows of the shared table");
}

void mtp_feedback() {
    for (const Name tier : kTiers) {
        const auto block = with(pd::kSurvivalFeedbackEnv, "1");
        expect(!pd::mtp_feedback(tier, false, true, block).requested, "block feedback enabled the MTP chain");
        for (const char* off : {static_cast<const char*>(nullptr), "", "0", "11", "1x", "true"}) {
            const auto v = pd::mtp_feedback(tier, false, true, with(pd::kMtpFeedbackEnv, off));
            expect(!v.requested && !v.eligible, "native feedback needs a whole 1");
        }
        for (const bool baseline : {true, false})
            for (const bool burst : {true, false}) {
                const auto on = with(pd::kMtpFeedbackEnv, "1");
                const auto v = pd::mtp_feedback(tier, baseline, burst, on);
                expect(v.requested && v.eligible == (!baseline && burst && (tier == Name::fast || tier == Name::turbo)),
                       "native feedback cannot enable burst, override baseline or widen the tier");
                expect(!pd::post_mix_schedule(tier, baseline, on).use_feedback(), "native feedback enabled the block arm");
            }
    }
}

void post_mix() {
    for (const Name tier : kTiers) {
        for (const char* off : {static_cast<const char*>(nullptr), "", "0", "11", "1x", "true"}) {
            const auto s = pd::post_mix_schedule(tier, false, [off](const char*) { return off; });
            expect(!s.use_ring() && !s.use_batch() && !s.use_tail() && !s.use_feedback(), "only a whole 1 enables a schedule");
        }
        for (unsigned mask = 0U; mask != 16U; ++mask) {
            const Lookup env = [mask](const char* name) {
                const std::string_view key(name);
                const unsigned bit = key == pd::kTapRingEnv ? 1U : key == pd::kTapBatchEnv ? 2U :
                                     key == pd::kSurvivalFeedbackEnv ? 4U : key == pd::kTapTailEnv ? 8U : 0U;
                if (!bit) throw std::logic_error("other drafter controls leaked into post-mix lookup");
                return (mask & bit) ? "1" : "0";
            };
            for (const bool baseline : {true, false}) {
                const auto s = pd::post_mix_schedule(tier, baseline, env);
                expect(s.ring_requested == bool(mask & 1U) && s.batch_requested == bool(mask & 2U) &&
                       s.feedback_requested == bool(mask & 4U) && s.tail_requested == bool(mask & 8U),
                       "independent schedule requests");
                expect(s.use_ring() == (!baseline && s.ring_requested) &&
                       s.use_batch() == (!baseline && s.batch_requested) &&
                       s.use_tail() == (!baseline && s.tail_requested) &&
                       s.use_feedback() == (!baseline && s.feedback_requested), "baseline suppresses all schedules");
            }
        }
    }
}

void split_half() {
    for (const Name tier : kTiers)
        for (const bool hip : {true, false})
            for (const bool window : {true, false}) {
                const std::string where = std::string(strix::profile::name(tier)) + (hip ? ", hip" : ", other") +
                                          (window ? ", window" : ", no window");
                for (const char* off : {static_cast<const char*>(nullptr), "0", ""})
                    expect(outcome([&] { return pd::split_half(tier, hip, window, with(pd::kSplitHalfEnv, off)); }) ==
                               "0", "split-half stays off unless asked (" + where + ")");
                const std::string want = tier != Name::turbo
                    ? "refused: STRIX_DFLASH_SPLIT_HALF=1 requires the TURBO profile"
                    : !hip ? "refused: " + std::string(pd::kSplitHalfBackendRefusal)
                    : !window ? "refused: STRIX_DFLASH_SPLIT_HALF=1 requires STRIX_DRAFT_SPLITKV_WINDOW=1" : "1";
                expect(outcome([&] { return pd::split_half(tier, hip, window, with(pd::kSplitHalfEnv, "1")); }) ==
                           want, "split-half explicit 1 resolves to " + want + " (" + where + ")");
            }
    // Another switch's 1 never turns this lever on.
    expect(!pd::split_half(Name::turbo, true, true, with(pd::kSplitKvWindowEnv, "1")),
           "the split-KV window switch alone leaves split-half off");
}

void shortlist_head() {
    for (const Name tier : kTiers)
        for (const bool hip : {true, false}) {
            const std::string where = std::string(strix::profile::name(tier)) + (hip ? ", hip" : ", other");
            for (const char* off : {static_cast<const char*>(nullptr), "0", ""})
                expect(outcome([&] { return pd::shortlist_head(tier, hip, with(pd::kShortlistHeadEnv, off)); }) == "0",
                       "the shortlist head stays off unless asked (" + where + ")");
            const bool tiered = tier == Name::fast || tier == Name::turbo;
            const std::string want = !tiered
                ? "refused: STRIX_DFLASH_SHORTLIST_HEAD=1 requires the FAST or TURBO profile"
                : !hip ? "refused: " + std::string(pd::kShortlistHeadBackendRefusal) : "1";
            expect(outcome([&] { return pd::shortlist_head(tier, hip, with(pd::kShortlistHeadEnv, "1")); }) == want,
                   "shortlist head explicit 1 resolves to " + want + " (" + where + ")");
        }
}

// A model that declares the shortlist head on by default: on under FAST / TURBO when the binding has its rows, an
// explicit value is the user's, the other tiers and an unavailable binding keep the base lookup.
void shortlist_default() {
    const Lookup unset = with(pd::kShortlistHeadEnv, nullptr);
    for (const Name tier : kTiers) {
        const std::string where = std::string(strix::profile::name(tier));
        const bool tiered = tier == Name::fast || tier == Name::turbo;
        expect(pd::shortlist_head(tier, true, pd::with_shortlist_default(unset, tier, true)) == tiered,
               "the declared default is on under FAST / TURBO only (" + where + ")");
        expect(!pd::shortlist_head(tier, true, pd::with_shortlist_default(with(pd::kShortlistHeadEnv, ""), tier, false)) &&
                   !pd::shortlist_head(tier, true, pd::with_shortlist_default(unset, tier, false)),
               "an unavailable binding keeps the lever off (" + where + ")");
        expect(!pd::shortlist_head(tier, true, pd::with_shortlist_default(with(pd::kShortlistHeadEnv, "0"), tier, true)),
               "an explicit 0 turns the declared default off (" + where + ")");
        expect(pd::shortlist_head(tier, true, pd::with_shortlist_default(with(pd::kShortlistHeadEnv, ""), tier, true)) == tiered,
               "an empty value is unset (" + where + ")");
        const std::string want = tiered ? "1" : "refused: STRIX_DFLASH_SHORTLIST_HEAD=1 requires the FAST or TURBO profile";
        expect(outcome([&] {
                   return pd::shortlist_head(tier, true, pd::with_shortlist_default(with(pd::kShortlistHeadEnv, "1"), tier, true));
               }) == want, "an explicit 1 resolves as without the default (" + where + ")");
        // the default answers its own key only
        const auto defaulted = pd::with_shortlist_default(with(pd::kRaggedHeadEnv, "1"), tier, true);
        expect(pd::ragged_head(tier, defaulted) && !pd::split_kv_window(tier, true, defaulted),
               "the declared default never answers another lever's switch (" + where + ")");
    }
}

void ragged_head() {
    for (const Name tier : kTiers) {
        const std::string where = std::string(strix::profile::name(tier));
        for (const char* off : {static_cast<const char*>(nullptr), "0", ""})
            expect(!pd::ragged_head(tier, with(pd::kRaggedHeadEnv, off)),
                   "the ragged head stays off unless asked (" + where + ")");
        expect(pd::ragged_head(tier, with(pd::kRaggedHeadEnv, "1")), "the ragged head is an EXACT opt-in (" + where + ")");
    }
}

// The incumbent row is untouched by its new neighbours.
void split_kv_window_unchanged() {
    for (const Name tier : kTiers)
        for (const bool hip : {true, false}) {
            expect(!pd::split_kv_window(tier, hip, with(pd::kSplitKvWindowEnv, nullptr)), "split-KV window default off");
            const std::string want = tier != Name::turbo
                ? "refused: STRIX_DRAFT_SPLITKV_WINDOW=1 requires the TURBO profile"
                : hip ? "1" : "refused: " + std::string(pd::kSplitKvWindowBackendRefusal);
            expect(outcome([&] { return pd::split_kv_window(tier, hip, with(pd::kSplitKvWindowEnv, "1")); }) == want,
                   "split-KV window explicit 1 resolves as before");
        }
    for (const std::string_view other : {pd::kSplitHalfEnv, pd::kShortlistHeadEnv, pd::kRaggedHeadEnv})
        expect(!pd::split_kv_window(Name::turbo, true, with(other, "1")),
               "a new lever's switch never turns the split-KV window on");
}

}  // namespace

int main() {
    table_rows();
    mtp_feedback();
    post_mix();
    split_half();
    shortlist_head();
    shortlist_default();
    ragged_head();
    split_kv_window_unchanged();
    if (failures == 0) {
        std::puts("dflash drafter levers: PASS");
        return 0;
    }
    std::fprintf(stderr, "dflash drafter levers: %d failure(s)\n", failures);
    return 1;
}
