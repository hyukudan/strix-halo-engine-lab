// Host suite of the shared draft multipliers and of their model-family bindings:
//   shared    strix/spec/draft/draft_multipliers.hpp: the burst switch and its admission, the gear, the chain
//             decorators, the paged lookup stream, the owner (declines, arm decoration), and a speculative decode that
//             emits the same ids with the multipliers on and off
//   paged KV  strix/paged_levers.hpp require_family_kv: off by default, the tier / baseline / route refusals by name
//   Inkling2  src/inkling2/inkling2_mini_multipliers.hpp: request, paged KV route, default-off arms
//   Gemma4    src/gemma4/engine/multipliers.hpp: the DraftSession decorator around a DFlash-shaped session
// Prints one PASS / FAIL line; exit 0 only on PASS.
#include "gemma4/engine/multipliers.hpp"

#include "inkling2/inkling2_mini_multipliers.hpp"
#include "strix/paged_levers.hpp"
#include "strix/spec/draft/draft_multipliers.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace mul = strix::spec::multipliers;
namespace pkv = strix::session::paged_kv;
namespace levers = strix::paged_levers;
namespace lk = strix::lookup::paged_engine;
using strix::lookup::PagedLookupMode;
using strix::profile::Name;
using strix::spec::BurstGear;

int g_failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}
template <class Call> bool throws_invalid(Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
template <class Call> std::string refusal_of(Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}
bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }
std::size_t declines() { return strix::profile::process_declines().snapshot().size(); }

// A target whose greedy continuation is a fixed stream: token at position p is stream[p].
struct Stream {
    std::vector<std::uint32_t> tokens;
    [[nodiscard]] std::uint32_t at(std::uint64_t position) const { return tokens[position % tokens.size()]; }
};

// A chain drafter that drafts the right token `hits` times out of `period`, then a wrong one.
class FakeChain final : public strix::spec::ChainDrafter {
public:
    FakeChain(const Stream& stream, std::uint32_t good) : stream_(stream), good_(good) {}
    void start(std::uint64_t position) { position_ = position; }
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        ++drafts;
        requested.push_back(k);
        out.clear();
        const auto first = position_ + 1U + prefix.size();
        for (std::uint32_t i = 0; i < k; ++i)
            out.push_back(i < good_ ? stream_.at(first + i) : 0xfffffff0U);
    }
    bool draft_prelaunch(std::span<const std::uint32_t>, std::uint32_t, std::vector<std::uint32_t>&,
                         const strix::spec::PrelaunchFn&) override {
        ++prelaunch_asked;
        return prelaunch;
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        ++accepts;
        position_ += emitted.size();
    }
    void set_good(std::uint32_t good) { good_ = good; }

    std::uint64_t drafts = 0, accepts = 0, prelaunch_asked = 0;
    bool prelaunch = false;
    std::vector<std::uint32_t> requested;

private:
    const Stream& stream_;
    std::uint32_t good_;
    std::uint64_t position_ = 0;
};

// One greedy speculative decode over `chain`: the target verifies [anchor, drafts] and emits the accepted drafts plus
// its own next token. Returns the emitted ids.
std::vector<std::uint32_t> decode(const Stream& stream, strix::spec::ChainDrafter& chain, std::uint64_t start,
    std::uint32_t tokens, std::uint32_t depth, std::uint64_t* rounds = nullptr) {
    std::vector<std::uint32_t> out, drafts;
    std::uint64_t position = start;  // the anchor's position
    while (out.size() < tokens) {
        chain.draft({}, depth, drafts);
        std::uint32_t accepted = 0;
        while (accepted < drafts.size() && drafts[accepted] == stream.at(position + 1U + accepted)) ++accepted;
        std::vector<std::uint32_t> emitted(drafts.begin(), drafts.begin() + accepted);
        emitted.push_back(stream.at(position + 1U + accepted));
        chain.accept(emitted);
        out.insert(out.end(), emitted.begin(), emitted.end());
        position += emitted.size();
        if (rounds) ++*rounds;
    }
    out.resize(tokens);
    return out;
}

Stream periodic(std::uint32_t period, std::uint32_t repeats) {
    Stream s;
    for (std::uint32_t r = 0; r < repeats; ++r)
        for (std::uint32_t i = 0; i < period; ++i) s.tokens.push_back(1000U + i * 7U);
    return s;
}

// ---- the burst switch and the gear ------------------------------------------------------------------------------------
void test_burst() {
    check(mul::burst_mode() == mul::BurstMode::off, "STRIX_BLOCK_DRAFT_BURST is off by default");
    check(mul::burst_mode_from(nullptr) == mul::BurstMode::off && mul::burst_mode_from("") == mul::BurstMode::off &&
              mul::burst_mode_from("0") == mul::BurstMode::off && mul::burst_mode_from("1") == mul::BurstMode::on,
        "burst switch values");
    check(throws_invalid([] { static_cast<void>(mul::burst_mode_from("on")); }) &&
              contains(refusal_of([] { static_cast<void>(mul::burst_mode_from("2")); }), "STRIX_BLOCK_DRAFT_BURST=2"),
        "an unknown burst value is rejected with the variable's name");

    // Admission: FAST and TURBO only; never a baseline run, a sampled selection or a one-depth drafter.
    check(mul::tier_admitted(Name::fast, false) && mul::tier_admitted(Name::turbo, false) &&
              !mul::tier_admitted(Name::standard, false) && !mul::tier_admitted(Name::quality, false) &&
              !mul::tier_admitted(Name::fast, true),
        "tier rule of the draft multipliers");
    check(mul::resolve_burst(mul::BurstMode::off, true, true, 16U) == mul::BurstAdmission::off &&
              mul::resolve_burst(mul::BurstMode::on, false, true, 16U) == mul::BurstAdmission::tier &&
              mul::resolve_burst(mul::BurstMode::on, true, false, 16U) == mul::BurstAdmission::selection &&
              mul::resolve_burst(mul::BurstMode::on, true, true, 4U) == mul::BurstAdmission::block &&
              mul::resolve_burst(mul::BurstMode::on, true, true, 0U) == mul::BurstAdmission::block &&
              mul::resolve_burst(mul::BurstMode::on, true, true, 8U) == mul::BurstAdmission::on,
        "burst admission");

    // The structural policy is a valid hysteresis (hold <= promote, recover <= hold).
    const auto policy = mul::structural_burst_policy();
    check(policy.b16_hold_min <= policy.b8_to_b16_promote && policy.b4_recover_min <= policy.b16_hold_min &&
              policy.initial_ema >= policy.b4_enter_ema,
        "structural burst policy is ordered");

    // A block-16 drafter: B8 <-> B16 on full windows, B4 on a collapse, back by a full B4 window.
    mul::BurstGearbox wide(16U);
    check(wide.gear() == BurstGear::b8 && wide.depth() == 7U, "the gear starts in B8");
    check(wide.draft(15U) == 7U, "B8 bounds a 15-draft request to 7");
    wide.settle(8U);
    check(wide.gear() == BurstGear::b16 && wide.depth() == 15U && wide.stats().to_b16 == 1U, "a full B8 window promotes to B16");
    check(wide.draft(15U) == 15U, "B16 drafts 15");
    wide.settle(16U);
    check(wide.gear() == BurstGear::b16, "a long round holds B16");
    static_cast<void>(wide.draft(15U));
    wide.settle(5U);
    check(wide.gear() == BurstGear::b8 && wide.stats().to_b8 == 1U, "a round under the hold drops to B8");
    for (int i = 0; i < 6 && wide.gear() != BurstGear::b4; ++i) {
        static_cast<void>(wide.draft(7U));
        wide.settle(1U);
    }
    check(wide.gear() == BurstGear::b4 && wide.depth() == 3U && wide.draft(7U) == 3U, "rejected rounds enter B4 (3 drafts)");
    wide.settle(4U);
    check(wide.gear() == BurstGear::b8, "a full B4 window recovers B8");

    // A steady round count settles on one gear (no oscillation).
    mul::BurstGearbox steady(16U);
    BurstGear last = steady.gear();
    unsigned changes = 0;
    for (int i = 0; i < 32; ++i) {
        static_cast<void>(steady.draft(15U));
        steady.settle(8U);
        if (steady.gear() != last) ++changes;
        last = steady.gear();
    }
    check(changes == 1U && steady.gear() == BurstGear::b16, "a steady emission settles on one gear");

    // A block-8 drafter never drafts past its block; a round the stream did not draft leaves the gear alone.
    mul::BurstGearbox narrow(8U);
    static_cast<void>(narrow.draft(7U));
    narrow.settle(8U);
    check(narrow.gear() == BurstGear::b16 && narrow.block() == 8U && narrow.depth() == 7U && narrow.draft(7U) == 7U,
        "B16 is bounded by a block of 8");
    narrow.cancel();
    const auto before = narrow.gear();
    narrow.settle(1U);
    narrow.settle(1U);
    check(narrow.gear() == before, "a round without a draft does not move the gear");
    narrow.reset();
    check(narrow.gear() == BurstGear::b8, "a new sequence starts in B8");
    check(throws_invalid([] { mul::BurstGearbox bad(1U); }), "a one-row drafter has no gear");
}

void test_burst_chain() {
    const Stream stream = periodic(64U, 4U);
    FakeChain inner(stream, 15U);
    mul::BurstGearbox gear(16U);
    mul::BurstChain chain(inner, gear);
    std::vector<std::uint32_t> out;
    chain.draft({}, 15U, out);
    check(inner.requested.back() == 7U && out.size() == 7U, "the chain drafts at the gear's depth");
    // A lowered pass is not pre-launched (the verify would be sized by the requested depth).
    inner.prelaunch = true;
    check(!chain.draft_prelaunch({}, 15U, out, {}) && inner.prelaunch_asked == 0U, "a lowered pass declines the pre-launch");
    check(chain.draft_prelaunch({}, 7U, out, {}) && inner.prelaunch_asked == 1U, "a pass at the gear's depth pre-launches");
    const std::array<std::uint32_t, 8> emitted{};
    chain.accept(emitted);
    check(inner.accepts == 1U && gear.gear() == BurstGear::b16, "accept settles the gear and reaches the inner drafter");
    chain.draft({}, 15U, out);
    check(inner.requested.back() == 15U, "B16 passes the full depth through");
}

// ---- the paged lookup stream ------------------------------------------------------------------------------------------
void test_lookup_stream() {
    const Stream stream = periodic(24U, 3U);
    mul::PagedLookupStream lookup(4096U);
    check(!lookup.has_pending() && lookup.propose(7U).empty(), "an empty stream proposes nothing");
    lookup.feed(std::span<const std::uint32_t>(stream.tokens).first(49U), 0U);  // two periods and one token
    check(lookup.has_pending() && lookup.pending() == stream.at(48U) && lookup.position() == 48U && lookup.consumed() == 48U,
        "the last token fed is the pending one");
    const auto copy = lookup.propose(stream.at(48U), 48U, 7U);
    bool right = copy.size() == 7U;
    for (std::size_t i = 0; right && i < copy.size(); ++i) right = copy[i] == stream.at(49U + i);
    check(right, "the lookup proposes the continuation of a repeated span");
    check(lookup.propose(stream.at(48U) + 1U, 48U, 7U).empty() && lookup.propose(stream.at(48U), 47U, 7U).empty(),
        "another anchor or position proposes nothing");
    check(lookup.propose(3U).size() == 3U, "the proposal is bounded by the room");
    const std::array<std::uint32_t, 2> stops{stream.at(50U), 9U};
    check(lookup.propose(7U, stops).size() == 2U, "a stop id cuts the copy after the row that proposes it");

    // A lane checkpoint: the clone proposes what the original does.
    const auto clone = lookup.clone();
    const auto again = clone->propose(stream.at(48U), 48U, 7U);
    const auto first = lookup.propose(7U);
    check(again.size() == first.size() && std::equal(again.begin(), again.end(), first.begin()) &&
              clone->consumed() == lookup.consumed(),
        "a cloned stream has the same history");

    // A feed that does not continue the stream starts a new history.
    const std::array<std::uint32_t, 3> other{5U, 6U, 7U};
    lookup.feed(other, 400U);
    check(lookup.consumed() == 2U && lookup.pending() == 7U && lookup.position() == 402U, "a discontinuous feed restarts the history");
    lookup.reset();
    check(!lookup.has_pending() && lookup.consumed() == 0U, "reset drops the history");
}

// ---- end to end: equal ids with the multipliers on and off ------------------------------------------------------------
void test_equal_ids() {
    const Stream stream = periodic(40U, 8U);
    const std::uint64_t start = 79U;  // two periods are the prompt
    const std::uint32_t tokens = 160U;
    for (const std::uint32_t good : {0U, 2U, 7U, 15U}) {
        FakeChain plain(stream, good);
        plain.start(start);
        std::uint64_t plain_rounds = 0;
        const auto reference = decode(stream, plain, start, tokens, 15U, &plain_rounds);

        // Burst only.
        FakeChain inner_b(stream, good);
        inner_b.start(start);
        mul::BurstGearbox gear(16U);
        mul::BurstChain burst(inner_b, gear);
        check(decode(stream, burst, start, tokens, 15U) == reference, "burst gear: emitted ids equal the plain drafter");

        // Lookup first, then the burst chain.
        FakeChain inner_l(stream, good);
        inner_l.start(start);
        mul::BurstGearbox gear_l(16U);
        mul::BurstChain burst_l(inner_l, gear_l);
        mul::PagedLookupStream history(4096U);
        history.feed(std::span<const std::uint32_t>(stream.tokens).first(start + 1U), 0U);
        mul::PagedLookupFirstChain first(burst_l, history);
        std::uint64_t rounds = 0;
        check(decode(stream, first, start, tokens, 15U, &rounds) == reference, "lookup first: emitted ids equal the plain drafter");
        check(first.served_rounds() != 0U && inner_l.drafts < rounds, "the lookup retires rounds from the neural drafter");
        check(inner_l.accepts == rounds, "the inner drafter follows every round");
        check(history.stats().accepted != 0U && history.stats().accepted <= history.stats().proposed, "lookup acceptance is counted");
        if (good == 0U) check(rounds < plain_rounds, "with a drafter that never hits, the lookup shortens the decode");
    }
}

// ---- the owner ----------------------------------------------------------------------------------------------------------
void test_owner() {
    const Stream stream = periodic(32U, 4U);
    FakeChain block(stream, 7U), sidecar(stream, 3U);
    const auto arms_of = [&] {
        std::vector<strix::spec::ChainArm> arms;
        arms.push_back({&sidecar, "dspark"});
        arms.push_back({&block, "dflash2"});
        arms.push_back({nullptr, "lookup"});
        return arms;
    };

    // Off: nothing is built and the arms are the engine's own pointers.
    {
        std::ostringstream log;
        const auto before = declines();
        mul::Request request{"test-family", "cli", Name::fast, false, true, 16U, 4096U};
        mul::DraftMultipliers owner(request, log);
        auto arms = arms_of();
        owner.begin(1U, 0U);
        owner.apply(arms, &block);
        const auto* wrapped = owner.wrap(&block, true);
        check(!owner.active() && arms[0].chain == &sidecar && arms[1].chain == &block && arms[2].chain == nullptr &&
                  wrapped == &block && log.str().empty() && declines() == before,
            "switches off: the arms are untouched and nothing is recorded");
        check(contains(owner.describe(), "burst=off") && contains(owner.describe(), "paged_lookup=off"), "off receipt");
        mul::DraftMultipliers idle;
        check(!idle.active(), "a default owner is off");
    }
    // Asked for under EXACT: both decline by name, the arms are untouched.
    {
        std::ostringstream log;
        const auto before = declines();
        mul::Request request{"test-family", "cli", Name::standard, false, true, 16U, 4096U};
        request.burst = mul::BurstMode::on;
        request.lookup = PagedLookupMode::on;
        mul::DraftMultipliers owner(request, log);
        auto arms = arms_of();
        owner.apply(arms, &block);
        check(!owner.active() && arms[1].chain == &block && owner.burst_admission() == mul::BurstAdmission::tier &&
                  owner.lookup_admission() == lk::Admission::tier,
            "EXACT declines both multipliers");
        check(declines() == before + 2U && contains(log.str(), "strix-decline/v1 lever=STRIX_BLOCK_DRAFT_BURST") &&
                  contains(log.str(), "lever=STRIX_PAGED_TRIGRAM_LOOKUP") && contains(log.str(), "family=test-family"),
            "each decline is recorded in the strix-decline/v1 form");
    }
    // A baseline FAST run and a sampled selection decline too.
    {
        std::ostringstream log;
        mul::Request request{"test-family", "serve-lane", Name::fast, true, true, 16U, 4096U};
        request.burst = mul::BurstMode::on;
        request.lookup = PagedLookupMode::on;
        check(!mul::DraftMultipliers(request, log).active(), "a baseline run declines both multipliers");
        request.baseline = false;
        request.greedy = false;
        mul::DraftMultipliers sampled(request, log);
        check(!sampled.active() && sampled.burst_admission() == mul::BurstAdmission::selection &&
                  sampled.lookup_admission() == lk::Admission::selection,
            "a sampled selection declines both multipliers");
        request.greedy = true;
        request.context_tokens = 0U;
        request.drafter_block = 4U;
        mul::DraftMultipliers bare(request, log);
        check(bare.burst_admission() == mul::BurstAdmission::block && bare.lookup_admission() == lk::Admission::route,
            "a one-depth drafter and a route without a context bound decline");
    }
    // FAST: the block arm is decorated, the other arms are not; the decorated decode emits the same ids.
    {
        std::ostringstream log;
        mul::Request request{"test-family", "cli", Name::fast, false, true, 16U, 4096U};
        request.burst = mul::BurstMode::on;
        request.lookup = PagedLookupMode::on;
        mul::DraftMultipliers owner(request, log);
        check(owner.active() && owner.wants_prompt() && log.str().empty(), "FAST admits both multipliers");
        check(contains(owner.describe(), "burst=on") && contains(owner.describe(), "paged_lookup=on") &&
                  contains(owner.describe(), "identity=paged-trigram-lookup-v1") && contains(owner.describe(), "drafter_block=16"),
            "the receipt names the admitted forms");
        const std::uint64_t start = 63U;
        auto arms = arms_of();
        owner.begin(stream.at(start), start, std::span<const std::uint32_t>(stream.tokens).first(start));
        owner.apply(arms, &block);
        check(arms[0].chain == &sidecar && arms[1].chain != &block && arms[1].chain != nullptr && arms[2].chain == nullptr,
            "only the block arm is decorated");
        FakeChain plain(stream, 7U);
        plain.start(start);
        block.start(start);
        check(decode(stream, *arms[1].chain, start, 64U, 15U) == decode(stream, plain, start, 64U, 15U),
            "the decorated block arm emits the plain drafter's ids");
        check(contains(owner.stats_line(), "burst_rounds=") && contains(owner.stats_line(), "lookup_hits="), "stats receipt");

        // A route that drafts without these arms: recorded once.
        const auto before = declines();
        owner.decline_route("resident-block", "the resident device round owns the draft", log);
        owner.decline_route("resident-block", "the resident device round owns the draft", log);
        check(declines() == before + 2U && contains(log.str(), "origin=backend") && contains(log.str(), "route=resident-block"),
            "a route without the arms declines the admitted multipliers once");
    }
    // Without a block arm the lookup takes the first drafter; the gear has no subject.
    {
        std::ostringstream log;
        mul::Request request{"test-family", "cli", Name::turbo, false, true, 0U, 4096U};
        request.burst = mul::BurstMode::on;
        request.lookup = PagedLookupMode::on;
        mul::DraftMultipliers owner(request, log);
        std::vector<strix::spec::ChainArm> arms;
        arms.push_back({&sidecar, "dspark"});
        owner.begin(1U, 0U);
        owner.apply(arms, nullptr);
        check(owner.active() && owner.gear() == nullptr && owner.stream() != nullptr && arms[0].chain != &sidecar,
            "a sidecar-only request binds the lookup and declines the gear");
        check(owner.wrap(nullptr, true) == nullptr, "no drafter, nothing to decorate");
    }
}

// ---- the paged KV switch of a family route ------------------------------------------------------------------------------
void test_family_kv() {
    const levers::FamilyRoute contiguous{"test-family decode", false}, paged{"test-family paged decode", true};
    check(levers::require_family_kv(Name::standard, false, contiguous).mode == pkv::Mode::off,
        "STRIX_PAGED_KV_MODE unset: every family route keeps its incumbent KV");
    const auto exact = levers::kv_policy_from("exact_bf16", nullptr, nullptr);
    const auto f16v = levers::kv_policy_from("fast_f16v", nullptr, nullptr);
    const auto turbo = levers::kv_policy_from("turbo_int8", nullptr, nullptr);
    check(levers::require_family_kv(exact, Name::standard, false, paged).mode == pkv::Mode::exact_bf16 &&
              levers::require_family_kv(f16v, Name::fast, false, paged).mode == pkv::Mode::fast_f16v &&
              levers::require_family_kv(turbo, Name::turbo, false, paged).mode == pkv::Mode::turbo_int8,
        "a route with a paged reader binds the form its tier admits");
    const auto route = refusal_of([&] { static_cast<void>(levers::require_family_kv(exact, Name::standard, false, contiguous)); });
    check(contains(route, "STRIX_PAGED_KV_MODE=exact_bf16 refused") && contains(route, "test-family decode") &&
              contains(route, "contiguous KV"),
        "a route without a paged reader refuses a bound mode by name");
    const auto tier = refusal_of([&] { static_cast<void>(levers::require_family_kv(f16v, Name::standard, false, paged)); });
    check(contains(tier, "FAST or TURBO") && contains(tier, "kv-f16v-block64-v1"), "a mode below its tier is refused with its identity");
    check(contains(refusal_of([&] { static_cast<void>(levers::require_family_kv(turbo, Name::fast, false, paged)); }), "TURBO"),
        "turbo_int8 needs TURBO");
    check(contains(refusal_of([&] { static_cast<void>(levers::require_family_kv(exact, Name::fast, true, paged)); }), "baseline"),
        "a baseline run refuses every bound mode");
    check(levers::kv_family_refusal(levers::KvPolicy{}.form, Name::standard, true, contiguous).empty(),
        "off is never refused");
}

// ---- Inkling2 -------------------------------------------------------------------------------------------------------------
void test_inkling2() {
    namespace ink = strix::inkling2;
    check(ink::mini_require_paged_kv(Name::fast).mode == pkv::Mode::off, "Inkling2: paged KV off by default");
    const auto refusal = refusal_of([] {
        static_cast<void>(ink::mini_require_paged_kv(Name::fast, levers::kv_policy_from("exact_bf16", nullptr, nullptr)));
    });
    check(contains(refusal, "inkling2-mini resident decode") && contains(refusal, "refused"),
        "Inkling2: a bound paged KV mode is refused by route name");
    const auto request = ink::mini_multiplier_request(Name::fast, "cli", 16U, 131072U, 16U);
    check(request.family == ink::kMiniMultiplierFamily && request.burst == mul::BurstMode::off &&
              request.lookup == PagedLookupMode::off && request.drafter_block == 16U && request.context_tokens == 131072U,
        "Inkling2: the request carries the model's facts and the process switches (off)");
    std::ostringstream log;
    mul::DraftMultipliers owner(request, log);
    check(!owner.active() && log.str().empty(), "Inkling2: default off, nothing recorded");
    // The same request with the switches on, in each tier.
    auto asked = request;
    asked.burst = mul::BurstMode::on;
    asked.lookup = PagedLookupMode::on;
    check(mul::DraftMultipliers(asked, log).active(), "Inkling2: FAST admits the multipliers");
    asked.tier = Name::standard;
    check(!mul::DraftMultipliers(asked, log).active() && contains(log.str(), "family=inkling2-mini"),
        "Inkling2: EXACT declines them by name");
}

// ---- Gemma4 / Nemotron ----------------------------------------------------------------------------------------------------
namespace g4 = strix::gemma4::engine;

// A DFlash-shaped session: a block of 8, the right token for the first `good` rows.
class FakeSession final : public g4::DraftSession {
public:
    FakeSession(const Stream& stream, std::uint32_t good, std::uint64_t* proposals)
        : stream_(stream), good_(good), proposals_(proposals) {}
    std::array<std::uint32_t, 7> propose(std::uint32_t, std::uint64_t position) override {
        if (proposals_) ++*proposals_;
        std::array<std::uint32_t, 7> out{};
        for (std::uint32_t i = 0; i < 7U; ++i) out[i] = i < good_ ? stream_.at(position + 1U + i) : 0xfffffff0U;
        return out;
    }
    Confident propose_admitted(std::uint32_t anchor, std::uint64_t position, std::uint32_t k, bool) override {
        windows.push_back(k);
        return {propose(anchor, position), k, k, false};
    }
    void append(std::span<const float>, std::span<const std::uint64_t>) override {}
    std::unique_ptr<g4::DraftSession> clone(g4::StreamState&) const override {
        return std::make_unique<FakeSession>(stream_, good_, nullptr);
    }
    // Round offers (the cohort decoder's queued proposals): accepted only when `queues` is set.
    bool enqueue_proposal(const strix::serve::CohortProposal& lane) override {
        if (!queues) return false;
        queued_ = lane;
        rooms.push_back(lane.room);
        return true;
    }
    RoundProposal finish_proposal() override {
        const auto lane = queued_.value();
        queued_.reset();
        return {{propose(lane.pending, lane.position), lane.room, lane.room, false}, 0.0};
    }
    void discard() noexcept override { queued_.reset(); }
    std::vector<std::uint32_t> windows, rooms;
    bool queues = false;

private:
    const Stream& stream_;
    std::uint32_t good_;
    std::uint64_t* proposals_;
    std::optional<strix::serve::CohortProposal> queued_;
};

// The cohort decoder's round over a session: the offer is queued (enqueue_proposal, or the model-only form), read
// back (finish_proposal), verified, staged and published. A declined offer falls back to the scalar proposal.
std::vector<std::uint32_t> g4_round_decode(const Stream& stream, g4::DraftSession& session, std::uint64_t start,
    std::uint32_t tokens, bool model_only, std::uint64_t* rounds = nullptr) {
    std::vector<std::uint32_t> out;
    std::uint64_t position = start;
    while (out.size() < tokens) {
        strix::serve::CohortProposal lane;
        lane.room = 7U;
        lane.position = position;
        lane.pending = stream.at(position);
        const bool queued = model_only ? session.enqueue_model_proposal(lane) : session.enqueue_proposal(lane);
        const auto draft = queued ? session.finish_proposal().draft
                                  : session.propose_admitted(lane.pending, position, lane.room, true);
        std::uint32_t accepted = 0;
        while (accepted < draft.window && draft.tokens[accepted] == stream.at(position + 1U + accepted)) ++accepted;
        std::vector<std::uint32_t> emitted;
        std::vector<std::uint64_t> positions;
        for (std::uint32_t i = 0; i <= accepted; ++i) {
            emitted.push_back(stream.at(position + 1U + i));
            positions.push_back(position + i);
        }
        session.stage_rows({}, {}, emitted, positions);
        session.publish();
        out.insert(out.end(), emitted.begin(), emitted.end());
        position += emitted.size();
        if (rounds) ++*rounds;
    }
    out.resize(tokens);
    return out;
}

// The coordinator's decode cycle over a session: propose, verify the greedy prefix, stage and publish the committed rows.
std::vector<std::uint32_t> g4_decode(const Stream& stream, g4::DraftSession& session, std::uint64_t start, std::uint32_t tokens,
    std::uint64_t* rounds = nullptr) {
    std::vector<std::uint32_t> out;
    std::uint64_t position = start;
    while (out.size() < tokens) {
        const auto draft = session.propose_admitted(stream.at(position), position, 7U, false);
        std::uint32_t accepted = 0;
        while (accepted < draft.window && draft.tokens[accepted] == stream.at(position + 1U + accepted)) ++accepted;
        std::vector<std::uint32_t> emitted;
        std::vector<std::uint64_t> positions;
        for (std::uint32_t i = 0; i <= accepted; ++i) {
            emitted.push_back(stream.at(position + 1U + i));
            positions.push_back(position + i);
        }
        session.stage_rows({}, {}, emitted, positions);
        session.publish();
        out.insert(out.end(), emitted.begin(), emitted.end());
        position += emitted.size();
        if (rounds) ++*rounds;
    }
    out.resize(tokens);
    return out;
}

void test_gemma4() {
    namespace gm = g4::multipliers;
    check(gm::require_paged_kv(Name::turbo).mode == pkv::Mode::off, "Gemma4: paged KV off by default");
    check(contains(refusal_of([] {
              static_cast<void>(gm::require_paged_kv(Name::turbo, levers::kv_policy_from("turbo_int8", nullptr, nullptr)));
          }), "gemma4 decode attention"),
        "Gemma4: a bound paged KV mode is refused by route name");

    const Stream stream = periodic(36U, 8U);
    const std::uint64_t start = 71U;
    const std::span<const std::uint32_t> prompt = std::span<const std::uint32_t>(stream.tokens).first(start + 1U);

    // Default off: the factory is the inner factory and its sessions are the model's.
    std::ostringstream log;
    const auto request = gm::request(Name::fast, "serve");
    const auto off = gm::resolve(request, log);
    check(!off.active() && log.str().empty() && request.drafter_block == 8U && request.family == gm::kFamily,
        "Gemma4: default off, nothing recorded");
    std::uint64_t made = 0;
    const g4::DraftFactory inner = [&]() -> std::unique_ptr<g4::DraftSession> {
        ++made;
        return std::make_unique<FakeSession>(stream, 7U, nullptr);
    };
    {
        const auto same = gm::multiplier_factory(inner, off);
        const auto session = same();
        check(made == 1U && dynamic_cast<FakeSession*>(session.get()) != nullptr, "Gemma4: off returns the model's own session");
    }
    // EXACT: declined by name.
    auto asked = request;
    asked.burst = mul::BurstMode::on;
    asked.lookup = PagedLookupMode::on;
    asked.tier = Name::standard;
    check(!gm::resolve(asked, log).active() && contains(log.str(), "family=nemotron-3.5-bolt-e4b"),
        "Gemma4: EXACT declines the multipliers by name");
    asked.tier = Name::fast;
    const auto on = gm::resolve(asked, log);
    check(on.burst && on.lookup && on.block == 8U, "Gemma4: FAST admits the multipliers");

    for (const std::uint32_t good : {0U, 3U, 7U}) {
        std::uint64_t plain_proposals = 0, plain_rounds = 0;
        FakeSession plain(stream, good, &plain_proposals);
        const auto reference = g4_decode(stream, plain, start, 144U, &plain_rounds);

        std::uint64_t proposals = 0, rounds = 0;
        const g4::DraftFactory model = [&]() -> std::unique_ptr<g4::DraftSession> {
            return std::make_unique<FakeSession>(stream, good, &proposals);
        };
        const auto session = gm::multiplier_factory(model, on)();
        auto* decorated = dynamic_cast<gm::MultiplierSession*>(session.get());
        check(decorated != nullptr, "Gemma4: an admitted plan decorates the DFlash session");
        if (!decorated) return;
        check(session->seed(prompt, {}) == false, "Gemma4: a session that cannot seed is reported as such");
        // The prompt reaches the session as staged rows (the prefill protocol).
        std::vector<std::uint64_t> positions;
        for (std::uint64_t p = 0; p < start; ++p) positions.push_back(p);
        session->stage_rows({}, {}, prompt.subspan(1U), positions);
        session->publish();
        check(g4_decode(stream, *session, start, 144U, &rounds) == reference, "Gemma4: emitted ids equal the model drafter alone");
        check(proposals < rounds && decorated->stream()->stats().lane_hits != 0U,
            "Gemma4: the lookup retires rounds from DFlash");
        check(decorated->gear()->block() <= 8U && decorated->gear()->stats().rounds == rounds, "Gemma4: the gear sees every round");
        if (good == 0U) check(rounds < plain_rounds, "Gemma4: with a drafter that never hits, the lookup shortens the decode");
        strix::serve::Json receipt{strix::serve::Json::Object{}};
        session->report(receipt);
        check(receipt.find("draft_multipliers") != nullptr, "Gemma4: the receipt carries the multiplier counters");
    }

    // Burst only: a collapsed drafter is asked for B4 windows.
    {
        gm::Plan plan;
        plan.burst = true;
        FakeSession* raw = nullptr;
        const g4::DraftFactory model = [&]() -> std::unique_ptr<g4::DraftSession> {
            auto made_session = std::make_unique<FakeSession>(stream, 0U, nullptr);
            raw = made_session.get();
            return made_session;
        };
        const auto session = gm::multiplier_factory(model, plan)();
        FakeSession plain(stream, 0U, nullptr);
        check(g4_decode(stream, *session, start, 48U) == g4_decode(stream, plain, start, 48U), "Gemma4 burst: equal ids");
        check(raw != nullptr && raw->windows.front() == 7U && raw->windows.back() == 3U, "Gemma4 burst: rejected rounds lower the window to B4");
        // A cancelled step leaves the gear where it was.
        const auto draft = session->propose_admitted(stream.at(start), start, 7U, false);
        session->discard();
        check(draft.window == 3U, "Gemma4 burst: the window a pass is asked for is the gear's");
    }

    // The cohort round (queued offers): the same gear and lookup, the same ids.
    for (const bool model_only : {false, true}) {
        FakeSession plain(stream, 3U, nullptr);
        const auto reference = g4_decode(stream, plain, start, 144U);
        std::uint64_t proposals = 0, rounds = 0;
        FakeSession* raw = nullptr;
        const g4::DraftFactory model = [&]() -> std::unique_ptr<g4::DraftSession> {
            auto made_session = std::make_unique<FakeSession>(stream, 3U, &proposals);
            made_session->queues = true;
            raw = made_session.get();
            return made_session;
        };
        const auto session = gm::multiplier_factory(model, on)();
        auto* decorated = dynamic_cast<gm::MultiplierSession*>(session.get());
        if (!decorated || !raw) { check(false, "Gemma4 round: an admitted plan decorates the session"); return; }
        std::vector<std::uint64_t> positions;
        for (std::uint64_t p = 0; p < start; ++p) positions.push_back(p);
        session->stage_rows({}, {}, prompt.subspan(1U), positions);
        session->publish();
        check(g4_round_decode(stream, *session, start, 144U, model_only, &rounds) == reference,
            "Gemma4 round: queued offers emit the model drafter's ids");
        check(decorated->gear()->stats().rounds == rounds, "Gemma4 round: the gear sees every queued round");
        if (model_only)
            check(proposals == rounds && decorated->stream()->stats().lane_hits == 0U,
                "Gemma4 round: a model-only offer always reaches the model");
        else
            check(proposals < rounds && decorated->stream()->stats().lane_hits != 0U,
                "Gemma4 round: the lookup answers queued offers without a drafter pass");
    }
    {   // Burst only, queued: a collapsed drafter is offered B4 rooms; a declined queue falls back and stays exact.
        gm::Plan plan;
        plan.burst = true;
        FakeSession* raw = nullptr;
        bool queues = true;
        const g4::DraftFactory model = [&]() -> std::unique_ptr<g4::DraftSession> {
            auto made_session = std::make_unique<FakeSession>(stream, 0U, nullptr);
            made_session->queues = queues;
            raw = made_session.get();
            return made_session;
        };
        FakeSession plain(stream, 0U, nullptr);
        const auto reference = g4_decode(stream, plain, start, 48U);
        auto session = gm::multiplier_factory(model, plan)();
        check(g4_round_decode(stream, *session, start, 48U, false) == reference, "Gemma4 round burst: equal ids");
        check(raw != nullptr && raw->rooms.front() == 7U && raw->rooms.back() == 3U,
            "Gemma4 round burst: rejected rounds lower the queued room to B4");
        queues = false;
        session = gm::multiplier_factory(model, plan)();
        check(g4_round_decode(stream, *session, start, 48U, false) == reference && raw->rooms.empty() &&
                  raw->windows.back() == 3U,
            "Gemma4 round burst: a declined queue keeps the scalar offer and its gear");
    }
}

}  // namespace

int main() {
    test_burst();
    test_burst_chain();
    test_lookup_stream();
    test_equal_ids();
    test_owner();
    test_family_kv();
    test_inkling2();
    test_gemma4();
    std::printf("%s family_multipliers_tests failures=%d\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
