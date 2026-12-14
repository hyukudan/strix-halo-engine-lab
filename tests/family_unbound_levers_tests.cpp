// Host suite of the shared rule for a model family that has no binding of an engine multiplier
// (strix/family_unbound_levers.hpp), and of the families that state their route with it:
//   shared    nothing set -> empty; a bound STRIX_PAGED_KV_MODE and a set STRIX_ROT_LUT_PACK are refused by name;
//             STRIX_BLOCK_DRAFT_BURST and STRIX_PAGED_TRIGRAM_LOOKUP are strix-decline/v1 records; malformed values
//             are rejected by the owners' parsers; a multiplier the family binds itself is left to its owner
//   Hy4       src/hy4/hy4_rot_lut.hpp            (the rot-lut pack is its own binding)
//   ERNIE     strix/ernie/rot_lut.hpp            (the rot-lut pack is its own binding)
//   Gemma4    src/gemma4/engine/multipliers.hpp  (paged KV and the draft multipliers are its own bindings)
// Prints one PASS / FAIL line; exit 0 only on PASS.
#include "gemma4/engine/multipliers.hpp"
#include "hy4/hy4_rot_lut.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/family_unbound_levers.hpp"

#include <cstdio>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace fu = strix::family_unbound;
using strix::profile::Name;
using Env = std::map<std::string, std::string>;

int g_failures = 0;
void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}
fu::Lookup lookup(const Env& env) {
    return [&env](const char* name) -> const char* {
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}
template <class F>
std::string refusal_of(F&& call) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}
bool contains(std::string_view text, std::string_view piece) { return text.find(piece) != std::string_view::npos; }

constexpr fu::Route kNone{"family-x", "route-y", false, false, false, false, nullptr};
constexpr fu::Route kOverlay{"family-x", "route-y", false, false, false, false, "STRIX_HYBRID_ROT_LUT_PACK"};

void test_shared() {
    const Env none;
    for (const Name tier : {Name::standard, Name::fast, Name::turbo, Name::quality})
        for (const bool baseline : {false, true})
            check(fu::resolve(kNone, lookup(none), tier, baseline).empty(), "nothing set: nothing refused or recorded");
    check(fu::describe(fu::resolve(kNone, lookup(none), Name::fast, false)).empty(), "nothing set: no effective-config text");
    const Env zeros{{"STRIX_PAGED_KV_MODE", "off"}, {"STRIX_BLOCK_DRAFT_BURST", "0"}, {"STRIX_PAGED_TRIGRAM_LOOKUP", "0"},
                    {"STRIX_ROT_LUT_PACK", ""}};
    check(fu::resolve(kNone, lookup(zeros), Name::fast, false).empty(), "explicit off values: nothing refused or recorded");

    // Paged KV: every bound mode is refused; the tier refusal comes first, the route is named when the tier admits it.
    for (const char* mode : {"exact_bf16", "fast_f16v", "fast_hybrid_int8", "turbo_int8"}) {
        const Env env{{"STRIX_PAGED_KV_MODE", mode}};
        for (const Name tier : {Name::standard, Name::fast, Name::turbo})
            check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(env), tier, false)); }),
                      std::string("STRIX_PAGED_KV_MODE=") + mode),
                "a bound paged KV mode is refused with its value");
    }
    const Env exact{{"STRIX_PAGED_KV_MODE", "exact_bf16"}};
    check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(exact), Name::fast, false)); }),
              "route route-y reads the contiguous KV only"),
        "the paged KV refusal names the route");
    check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(exact), Name::fast, true)); }), "baseline"),
        "a baseline run refuses a bound paged KV mode as the owner does");
    const Env unknown{{"STRIX_PAGED_KV_MODE", "int8"}};
    check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(unknown), Name::turbo, false)); }),
              "STRIX_PAGED_KV_MODE"),
        "an unknown paged KV mode is rejected by name");
    const Env stray{{"STRIX_PAGED_KV_SINK_PAGES", "4"}};
    check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(stray), Name::turbo, false)); }),
              "STRIX_PAGED_KV_SINK_PAGES"),
        "a page parameter without the hybrid mode is rejected by name");

    // Rot-lut pack: refused by name, with the family's own overlay switch when it has one.
    const Env pack{{"STRIX_ROT_LUT_PACK", "/packs/x.pack"}};
    const auto plain = refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(pack), Name::turbo, false)); });
    check(contains(plain, "STRIX_ROT_LUT_PACK=/packs/x.pack refused") && contains(plain, "family-x") &&
              contains(plain, "route-y") && !contains(plain, "come from"),
        "a rot-lut pack on a family without the binding is refused by name");
    check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kOverlay, lookup(pack), Name::turbo, false)); }),
              "its rot-lut matrices come from STRIX_HYBRID_ROT_LUT_PACK"),
        "the refusal names the family's overlay switch");
    // The opt-out spellings are the incumbent path (nothing refused, nothing recorded) on every tier.
    for (const char* off : {"0", "off", "OFF", "Off", "false", "no", "none", "None"}) {
        const Env opt_out{{"STRIX_ROT_LUT_PACK", off}};
        for (const fu::Route& route : {kNone, kOverlay})
            for (const Name tier : {Name::standard, Name::fast, Name::turbo, Name::quality})
                for (const bool baseline : {false, true})
                    check(fu::resolve(route, lookup(opt_out), tier, baseline).empty(), "a rot-lut opt-out is not refused");
    }
    // `auto` never refuses a start: one record where discovery would have looked, nothing elsewhere.
    const Env discover{{"STRIX_ROT_LUT_PACK", "auto"}};
    for (const Name tier : {Name::fast, Name::turbo}) {
        const auto looked = fu::resolve(kNone, lookup(discover), tier, false);
        check(looked.declines.size() == 1U && looked.declines[0].lever == "STRIX_ROT_LUT_PACK" &&
                  looked.declines[0].requested == "auto" && looked.declines[0].effective == "incumbent" &&
                  contains(looked.declines[0].regime, "family-x") && contains(fu::describe(looked), "STRIX_ROT_LUT_PACK"),
            "rot-lut auto on a family without the binding is one recorded decline");
        check(fu::resolve(kNone, lookup(discover), tier, true).empty(), "rot-lut auto in a baseline run: nothing");
    }
    for (const Name tier : {Name::standard, Name::quality})
        check(fu::resolve(kNone, lookup(discover), tier, false).empty(), "rot-lut auto on a tier discovery does not look at: nothing");
    // A word that only resembles a spelling is a pack path and is refused as one.
    for (const char* path : {"offf", "auto.pack", "AUTO", "/m/off"}) {
        const Env named{{"STRIX_ROT_LUT_PACK", path}};
        check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(named), Name::turbo, false)); }), "refused"),
            "a pack path that resembles a spelling is still refused by name");
    }

    // Draft multipliers: recorded, never thrown; one record per set switch.
    const Env drafts{{"STRIX_BLOCK_DRAFT_BURST", "1"}, {"STRIX_PAGED_TRIGRAM_LOOKUP", "1"}};
    for (const Name tier : {Name::standard, Name::fast}) {
        const auto both = fu::resolve(kNone, lookup(drafts), tier, false);
        check(both.declines.size() == 2U && both.declines[0].lever == "STRIX_BLOCK_DRAFT_BURST" &&
                  both.declines[1].lever == "STRIX_PAGED_TRIGRAM_LOOKUP",
            "both draft switches are declined");
        for (const auto& decline : both.declines)
            check(decline.requested == "1" && decline.effective == "0" &&
                      decline.origin == strix::profile::DeclineOrigin::backend &&
                      decline.regime == "family=family-x route=route-y" && !decline.reason.empty(),
                "a draft decline states the request, the incumbent, the route and a reason");
        const auto text = fu::describe(both);
        check(contains(text, "strix-decline/v1 lever=STRIX_BLOCK_DRAFT_BURST requested=1 effective=0 origin=backend") &&
                  contains(text, "strix-decline/v1 lever=STRIX_PAGED_TRIGRAM_LOOKUP requested=1 effective=0 origin=backend"),
            "the effective-config text is the decline lines");
    }
    const Env one{{"STRIX_PAGED_TRIGRAM_LOOKUP", "1"}};
    check(fu::resolve(kNone, lookup(one), Name::fast, false).declines.size() == 1U, "one set switch: one record");
    const Env bad_burst{{"STRIX_BLOCK_DRAFT_BURST", "on"}};
    check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(bad_burst), Name::fast, false)); }),
              "STRIX_BLOCK_DRAFT_BURST"),
        "a malformed burst value is rejected by name");
    const Env bad_lookup{{"STRIX_PAGED_TRIGRAM_LOOKUP", "yes"}};
    check(contains(refusal_of([&] { static_cast<void>(fu::resolve(kNone, lookup(bad_lookup), Name::fast, false)); }),
              "STRIX_PAGED_TRIGRAM_LOOKUP"),
        "a malformed lookup value is rejected by name");

    // A multiplier the family binds itself is its owner's.
    Env all = drafts;
    all["STRIX_PAGED_KV_MODE"] = "exact_bf16";
    all["STRIX_ROT_LUT_PACK"] = "/packs/x.pack";
    constexpr fu::Route bound{"family-x", "route-y", true, true, true, true, nullptr};
    check(fu::resolve(bound, lookup(all), Name::standard, true).empty(), "bound multipliers are left to their owners");
    // Each draft multiplier is bound on its own (an engine may bind the lookup stream and not the gear).
    constexpr fu::Route lookup_only{"family-x", "route-y", true, true, false, true, nullptr};
    const auto gear = fu::resolve(lookup_only, lookup(all), Name::fast, false);
    check(gear.declines.size() == 1U && gear.declines[0].lever == "STRIX_BLOCK_DRAFT_BURST",
        "a route that binds the lookup alone declines the gear alone");
    constexpr fu::Route gear_only{"family-x", "route-y", true, true, true, false, nullptr};
    const auto stream = fu::resolve(gear_only, lookup(all), Name::fast, false);
    check(stream.declines.size() == 1U && stream.declines[0].lever == "STRIX_PAGED_TRIGRAM_LOOKUP",
        "a route that binds the gear alone declines the lookup alone");

    // record(): the lines reach the log and the process record once.
    strix::profile::process_declines().clear();
    std::ostringstream log;
    fu::require(kNone, lookup(drafts), Name::fast, false, log);
    fu::require(kNone, lookup(drafts), Name::fast, false, log);
    check(strix::profile::process_declines().snapshot().size() == 2U, "a launch records each decline once");
    check(contains(log.str(), "lever=STRIX_BLOCK_DRAFT_BURST") && contains(log.str(), "lever=STRIX_PAGED_TRIGRAM_LOOKUP"),
        "the decline lines are written to the launch log");
    strix::profile::process_declines().clear();
}

void test_families() {
    const Env none;
    const Env kv{{"STRIX_PAGED_KV_MODE", "exact_bf16"}};
    const Env pack{{"STRIX_ROT_LUT_PACK", "/packs/x.pack"}};
    const Env drafts{{"STRIX_BLOCK_DRAFT_BURST", "1"}, {"STRIX_PAGED_TRIGRAM_LOOKUP", "1"}};
    std::ostringstream log;

    // Hy4 and ERNIE: the pack is their own binding; paged KV is refused, the draft switches are recorded.
    strix::hy4::require_unbound_levers(Name::fast, log, lookup(none));
    strix::hy4::require_unbound_levers(Name::turbo, log, lookup(pack));
    strix::ernie::require_unbound_levers(Name::fast, log, lookup(none));
    strix::ernie::require_unbound_levers(Name::turbo, log, lookup(pack));
    check(log.str().empty(), "Hy4 / ERNIE: unset and the family's own pack switch write nothing");
    check(contains(refusal_of([&] { strix::hy4::require_unbound_levers(Name::fast, log, lookup(kv)); }), "route rank forward"),
        "Hy4: a bound paged KV mode is refused by route name");
    check(contains(refusal_of([&] { strix::ernie::require_unbound_levers(Name::fast, log, lookup(kv)); }), "route rank forward"),
        "ERNIE: a bound paged KV mode is refused by route name");
    strix::profile::process_declines().clear();
    strix::hy4::require_unbound_levers(Name::fast, log, lookup(drafts));
    check(contains(log.str(), "regime=\"family=hy4-flash route=rank forward\"") &&
              strix::profile::process_declines().snapshot().size() == 2U,
        "Hy4: the draft switches are declined by record");
    strix::ernie::require_unbound_levers(Name::fast, log, lookup(drafts));
    check(contains(log.str(), "regime=\"family=ernie route=rank forward\"") &&
              strix::profile::process_declines().snapshot().size() == 4U,
        "ERNIE: the draft switches are declined by record");
    strix::profile::process_declines().clear();

    // The unbound route refuses a pack. A route that ran pack admission already owns the decision.
    namespace gm = strix::gemma4::engine::multipliers;
    std::ostringstream g4log;
    gm::require_unbound_levers(Name::fast, g4log, lookup(none));
    gm::require_unbound_levers(Name::fast, g4log, lookup(drafts));
    gm::require_unbound_levers(Name::fast, g4log, lookup(kv));
    check(g4log.str().empty() && strix::profile::process_declines().snapshot().empty(),
        "Gemma4: paged KV and the draft multipliers are left to its own bindings");
    const auto refusal = refusal_of([&] { gm::require_unbound_levers(Name::turbo, g4log, lookup(pack)); });
    check(contains(refusal, "STRIX_ROT_LUT_PACK=/packs/x.pack refused") && contains(refusal, "nemotron-3.5-bolt-e4b"),
        "Gemma4: a rot-lut pack is refused by name");
    gm::require_unbound_levers(Name::turbo,g4log,lookup(pack),true);
    gm::require_unbound_levers(Name::fast,g4log,lookup(Env{{"STRIX_ROT_LUT_PACK","auto"}}),true);
    check(g4log.str().empty() && strix::profile::process_declines().snapshot().empty(),
          "Gemma4: neither refuse a bound pack nor contradict discovery");
}

}  // namespace

int main() {
    test_shared();
    test_families();
    std::printf("family unbound levers: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
