// Host suite of the paged KV + paged lookup engine binding:
//   levers      STRIX_PAGED_KV_MODE / _SINK_PAGES / _RECENT_PAGES / STRIX_PAGED_TRIGRAM_LOOKUP: defaults off, parse,
//               refusals, tier gates, identities, registry rows
//   KV adapter  strix/attn_core/paged_kv_engine_adapter.hpp: provisioning, lifecycle, commit order, oversubscription,
//               session hooks
//   lookup      strix/spec/lookup/paged_lookup_engine_adapter.hpp: sizing, room, lane masks, stop ids, slot bound, rewind
//   end to end  tests/attn_core/paged_engine_binding_scenario.hpp for every bound mode at 1, 4 and 8 lanes, lookup on
//               and off: append -> demote -> seal -> lookup -> lane retirement -> rollback -> rewind -> gather
// Prints one PASS / FAIL line; exit 0 only on PASS.
#include "attn_core/paged_engine_binding_scenario.hpp"
#include "strix/levers.hpp"
#include "strix/paged_levers.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace pkv = strix::session::paged_kv;
namespace eng = strix::attn_core::paged_kv_engine;
namespace lk = strix::lookup::paged_engine;
namespace paged = strix::lookup::paged;
namespace levers = strix::paged_levers;
using strix::profile::Name;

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
template <class Error, class Call> bool throws(Call&& call) {
    try {
        call();
    } catch (const Error&) {
        return true;
    }
    return false;
}

// ---- levers -----------------------------------------------------------------------------------------------------------
void test_levers() {
    // Unset: everything is off and the incumbent path is what runs.
    check(levers::kv_policy().form.mode == pkv::Mode::off && std::string_view(levers::kv_policy().origin) == "default",
        "STRIX_PAGED_KV_MODE is off by default");
    check(levers::lookup_mode() == strix::lookup::PagedLookupMode::off, "STRIX_PAGED_TRIGRAM_LOOKUP is off by default");
    check(pkv::kModeDefault == pkv::Mode::off && strix::lookup::paged_lookup_default == strix::lookup::PagedLookupMode::off,
        "the compiled defaults are off");
    check(pkv::identity(levers::kv_policy().form).empty(), "off has no paged identity");
    std::size_t recorded = 0;
    for (const auto& entry : strix::envcfg::registered())
        for (const char* name : {levers::kModeEnv, levers::kSinkEnv, levers::kRecentEnv, levers::kLookupEnv})
            if (entry.name == name) {
                ++recorded;
                check(!entry.set, "an unset switch is recorded as a default");
            }
    check(recorded == 4U, "the four switches are recorded for the effective config");

    // Parse and identity.
    const auto form = [](const char* mode, const char* sink = nullptr, const char* recent = nullptr) {
        return levers::kv_policy_from(mode, sink, recent).form;
    };
    check(form(nullptr).mode == pkv::Mode::off && form("").mode == pkv::Mode::off && form("off").mode == pkv::Mode::off, "unset, empty and off");
    check(pkv::identity(form("exact_bf16")) == "kv-bf16-block64-v1", "exact_bf16 identity");
    check(pkv::identity(form("fast_f16v")) == "kv-f16v-block64-v1", "fast_f16v identity");
    check(pkv::identity(form("turbo_int8")) == "kv-int8-block64-v1", "turbo_int8 identity");
    check(pkv::identity(form("fast_hybrid_int8")) == "kv-int8-hybrid-s4-r4-v1", "hybrid default identity carries 4 and 4");
    check(pkv::identity(form("fast_hybrid_int8", "0", "1")) == "kv-int8-hybrid-s0-r1-v1", "hybrid identity carries the counts");
    check(pkv::identity(form("fast_hybrid_int8", "12", nullptr)) == "kv-int8-hybrid-s12-r4-v1", "sink alone");
    check(pkv::identity(form("fast_hybrid_int8", nullptr, "16384")) == "kv-int8-hybrid-s4-r16384-v1", "recent at its bound");
    check(form("fast_hybrid_int8", "3", "5") == form("fast_hybrid_int8", "3", "5") &&
          !(form("fast_hybrid_int8", "3", "5") == form("fast_hybrid_int8", "3", "6")), "two policies are two forms");
    check(std::string_view(levers::kv_policy_from("exact_bf16", nullptr, nullptr).origin) == "explicit", "an explicit mode says so");
    for (const char* bad : {"Exact_bf16", "bf16", "1", "on", "exact_bf16 ", "fast", "turbo"})
        check(throws_invalid([&] { static_cast<void>(form(bad)); }), "an unknown mode is rejected");
    check(throws_invalid([&] { static_cast<void>(form("exact_bf16", "4")); }), "sink pages without the hybrid mode are refused");
    check(throws_invalid([&] { static_cast<void>(form(nullptr, nullptr, "4")); }), "recent pages without the hybrid mode are refused");
    check(throws_invalid([&] { static_cast<void>(form("turbo_int8", nullptr, "2")); }), "recent pages with turbo_int8 are refused");
    for (const char* bad : {"-1", "+4", "4 ", " 4", "4k", "16385", "99999999999", "0x4", "four"})
        check(throws_invalid([&] { static_cast<void>(form("fast_hybrid_int8", bad)); }), "a malformed sink count is rejected");
    check(throws_invalid([&] { static_cast<void>(form("fast_hybrid_int8", nullptr, "0")); }), "the recent window needs one page");
    try {
        static_cast<void>(form("int8"));
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("STRIX_PAGED_KV_MODE=int8") != std::string_view::npos, "a refusal names the variable and the value");
    }

    // Tier gate: each mode at its tier and above, never below; baseline keeps the incumbent KV.
    const struct { const char* mode; bool exact, fast, turbo; } kGate[] = {
        {"off", true, true, true}, {"exact_bf16", true, true, true}, {"fast_f16v", false, true, true},
        {"fast_hybrid_int8", false, true, true}, {"turbo_int8", false, false, true}};
    for (const auto& row : kGate) {
        const auto f = form(row.mode);
        check(levers::kv_tier_refusal(f, Name::standard, false).empty() == row.exact, "EXACT admits only bit-exact modes");
        check(levers::kv_tier_refusal(f, Name::quality, false).empty() == row.exact, "quality admits what EXACT admits");
        check(levers::kv_tier_refusal(f, Name::fast, false).empty() == row.fast, "FAST gate");
        check(levers::kv_tier_refusal(f, Name::turbo, false).empty() == row.turbo, "TURBO gate (nested)");
        check(levers::kv_tier_refusal(f, Name::turbo, true).empty() == !pkv::bound(f.mode), "baseline refuses every bound mode");
        check(pkv::bit_exact(f.mode) == row.exact, "bit_exact is the EXACT column");
    }
    check(throws_invalid([&] { levers::require_kv_tier(form("turbo_int8"), Name::fast, false); }), "turbo_int8 under FAST throws");
    check(levers::kv_tier_refusal(form("fast_hybrid_int8", "2", "3"), Name::standard, false) ==
          "STRIX_PAGED_KV_MODE=fast_hybrid_int8 (kv-int8-hybrid-s2-r3-v1) requires a FAST or TURBO profile", "the refusal names the identity");
    check(levers::kv_tier_refusal(form("turbo_int8"), Name::fast, false) ==
          "STRIX_PAGED_KV_MODE=turbo_int8 (kv-int8-block64-v1) requires a TURBO profile", "the TURBO refusal");
    check(levers::kv_route_refusal(form("exact_bf16"), true, "x").empty() && levers::kv_route_refusal(form("off"), false, "x").empty() &&
          !levers::kv_route_refusal(form("exact_bf16"), false, "indexed-attention").empty(), "an unpaged route refuses a bound mode");

    // Lookup switch and admission.
    using strix::lookup::PagedLookupMode;
    check(levers::lookup_mode_from(nullptr) == PagedLookupMode::off && levers::lookup_mode_from("") == PagedLookupMode::off &&
          levers::lookup_mode_from("0") == PagedLookupMode::off && levers::lookup_mode_from("1") == PagedLookupMode::on, "lookup 0 | 1");
    for (const char* bad : {"on", "true", "2", "01", "1 "})
        check(throws_invalid([&] { static_cast<void>(levers::lookup_mode_from(bad)); }), "a lookup value other than 0 or 1 is rejected");
    check(!levers::lookup_tier_admitted(Name::standard, false) && !levers::lookup_tier_admitted(Name::quality, false) &&
          levers::lookup_tier_admitted(Name::fast, false) && levers::lookup_tier_admitted(Name::turbo, false) &&
          !levers::lookup_tier_admitted(Name::fast, true), "FAST and TURBO admit the lookup drafter");
    check(lk::resolve(PagedLookupMode::off, true, true, 16U) == lk::Admission::off &&
          lk::resolve(PagedLookupMode::on, false, true, 16U) == lk::Admission::tier &&
          lk::resolve(PagedLookupMode::on, true, false, 16U) == lk::Admission::route &&
          lk::resolve(PagedLookupMode::on, true, true, 16U, false) == lk::Admission::selection &&
          lk::resolve(PagedLookupMode::on, true, true, 16U, true, false) == lk::Admission::controller &&
          lk::resolve(PagedLookupMode::on, true, true, 1U) == lk::Admission::window &&
          lk::resolve(PagedLookupMode::on, true, true, 8U) == lk::Admission::on, "lookup admission order");
    check(levers::describe(form("off"), lk::Admission::off) == "paged_kv mode=off paged_lookup=off", "describe: off");
    check(levers::describe(form("fast_hybrid_int8", "2", "3"), lk::Admission::on) ==
          "paged_kv mode=fast_hybrid_int8 identity=kv-int8-hybrid-s2-r3-v1 sink_pages=2 recent_pages=3 paged_lookup=on identity=paged-trigram-lookup-v1",
        "describe: hybrid + lookup");

    // Registry rows (generated: tools/levers_registry_gen.py).
    const struct { const char* name; std::string_view type, default_value, tier; } kRows[] = {
        {levers::kModeEnv, "choice", "site", "exact"}, {levers::kSinkEnv, "number", "site", "fast"},
        {levers::kRecentEnv, "number", "site", "fast"}, {levers::kLookupEnv, "flag", "off", "fast"}};
    for (const auto& row : kRows) {
        const auto* desc = strix::levers::find(row.name);
        check(desc != nullptr, "the switch has a registry row");
        if (desc == nullptr) continue;
        check(desc->type == row.type && desc->default_value == row.default_value && desc->tier == row.tier, "registry type, default and tier");
        check(!desc->doc.empty(), "the switch is documented");
    }
}

// ---- KV adapter ---------------------------------------------------------------------------------------------------------
eng::Config small_config(pkv::Mode mode, std::uint32_t slots = 2U) {
    eng::Config config;
    config.geometry = {2U, 2U, 16U, 8U};
    config.policy.mode = mode;
    config.policy.hybrid = {1U, 2U};
    config.slots = slots;
    config.max_slot_tokens = 12U * pkv::kPageTokens;
    config.step_tokens = 80U;
    return config;
}

void test_kv_adapter() {
    check(throws_invalid([] { eng::PagedKvEngineAdapter adapter(small_config(pkv::Mode::off)); }), "off binds no adapter");
    // Provisioning: the pool's own arithmetic, per arena.
    for (const auto mode : {pkv::Mode::exact_bf16, pkv::Mode::fast_f16v, pkv::Mode::turbo_int8}) {
        const auto config = small_config(mode);
        const auto plan = eng::provision(config);
        const auto layout = pkv::make_layout(pkv::uniform_kind(mode), config.geometry);
        check(plan.primary_pages == 24U && plan.middle_pages == 0U && plan.primary_bytes == 24U * layout.page_bytes &&
              plan.bytes() == plan.primary_bytes, "uniform provisioning: slots x pages of the context");
        eng::PagedKvEngineAdapter adapter(config);
        check(adapter.primary_arena_bytes() == plan.primary_bytes && adapter.middle_arena_bytes() == 0U && !adapter.is_hybrid() &&
              adapter.identity() == pkv::identity(layout.kind) && adapter.bit_exact() == (mode == pkv::Mode::exact_bf16), "uniform adapter");
    }
    {
        const auto config = small_config(pkv::Mode::fast_hybrid_int8);
        const auto plan = eng::provision(config);
        const auto slot = pkv::provision_pages(config.policy.hybrid, config.max_slot_tokens, config.step_tokens);
        const auto layout = pkv::make_hybrid_layout(config.policy.hybrid, config.geometry);
        check(slot.bf16 == 5U && slot.int8 == 9U, "hybrid slot: sink 1 + recent 2 + 2 step pages BF16, 12 - 3 int8");
        check(plan.primary_pages == 2U * slot.bf16 && plan.middle_pages == 2U * slot.int8 &&
              plan.bytes() == 2U * pkv::bytes_of(layout, slot) && plan.exact_bytes == 24U * layout.bf16.page_bytes &&
              plan.bytes() < plan.exact_bytes, "hybrid provisioning: both arenas at their own worst case");
        eng::PagedKvEngineAdapter adapter(config);
        check(adapter.is_hybrid() && adapter.identity() == "kv-int8-hybrid-s1-r2-v1" && !adapter.bit_exact() &&
              adapter.middle_arena_bytes() == plan.middle_bytes, "hybrid adapter");
        check(!adapter.reserve(0U, 64U), "a hybrid slot offers no pre-reservation");
    }

    // Lifecycle of a uniform slot: prompt chunk, verify window, rollback, rewind, close.
    {
        eng::PagedKvEngineAdapter adapter(small_config(pkv::Mode::exact_bf16));
        check(throws<std::logic_error>([&] { static_cast<void>(adapter.length(0U)); }), "a closed slot has no state");
        adapter.open(0U);
        check(adapter.reserve(0U, 300U) && adapter.contiguous(0U) && adapter.view(0U).page_table.size() == 5U, "a solo slot reserves one run");
        auto rows = adapter.append(0U, 70U);
        check(rows && rows->first == 0U && rows->count == 70U && rows->end() == 70U && adapter.tentative(0U) == 70U, "a prompt chunk is tentative until its commit");
        auto commit = adapter.commit(0U, 70U);
        check(commit.rejected == 0U && commit.seal.first == 0U && commit.seal.end == 17U && commit.demotions.empty() &&
              adapter.committed(0U) == 70U && adapter.unsealed_tokens(0U) == 2U, "the commit seals the 17 complete blocks");
        const auto epoch = adapter.view(0U).table_epoch;
        rows = adapter.append(0U, 16U);
        check(rows && rows->first == 70U && adapter.length(0U) == 86U && adapter.view(0U).sealed_blocks == 17U, "a verify window appends past the frontier and seals nothing");
        commit = adapter.commit(0U, 73U);  // anchor + 2 drafts kept, 13 rejected
        check(commit.rejected == 13U && commit.seal.first == 17U && commit.seal.end == 18U && adapter.length(0U) == 73U &&
              adapter.view(0U).table_epoch == epoch, "a commit drops the rejected rows and moves no page");
        rows = adapter.append(0U, 16U);
        adapter.rollback(0U);
        check(adapter.length(0U) == 73U && adapter.committed(0U) == 73U && adapter.view(0U).sealed_blocks == 18U, "a rollback restores the committed frontier");
        check(throws<std::out_of_range>([&] { static_cast<void>(adapter.commit(0U, 72U)); }), "a commit never moves below the committed length");
        check(throws<std::out_of_range>([&] { static_cast<void>(adapter.commit(0U, 74U)); }), "a commit never passes the length");
        check(throws<std::out_of_range>([&] { static_cast<void>(adapter.rewind(0U, 74U)); }), "a rewind is at or below the committed length");
        const auto rewound = adapter.rewind(0U, 30U);
        check(rewound.below_committed && rewound.dropped == 43U && rewound.released == 4U && !rewound.promotion &&
              adapter.committed(0U) == 30U && adapter.view(0U).sealed_blocks == 7U && adapter.view(0U).page_table.size() == 1U,
            "a rewind returns the pages past the new end");
        adapter.close(0U);
        check(!adapter.is_open(0U) && adapter.used_bytes() == 0U, "close returns every page");
    }

    // Hybrid: the page work of a commit, rollback, promotion.
    {
        eng::PagedKvEngineAdapter adapter(small_config(pkv::Mode::fast_hybrid_int8));
        adapter.open(1U);
        check(adapter.append(1U, 80U).has_value(), "hybrid prompt chunk");
        auto commit = adapter.commit(1U, 80U);
        check(commit.demotions.empty() && commit.seal.end == 20U, "two pages: inside sink + recent");
        check(adapter.append(1U, 80U).has_value(), "second chunk");
        commit = adapter.commit(1U, 160U);  // pages 0 .. 2; recent = {1, 2}: nothing between sink and window yet
        check(commit.demotions.empty() && adapter.view(1U).demoted_end == 1U, "three pages: still nothing to demote");
        check(adapter.append(1U, 80U).has_value(), "third chunk");
        commit = adapter.commit(1U, 240U);  // pages 0 .. 3; recent = {2, 3}: page 1 leaves the window
        check(commit.seal.first == 40U && commit.seal.end == 60U && commit.demotions.size() == 1U &&
              commit.demotions[0].logical_page == 1U && commit.demotions[0].live_tokens == 64U && commit.deferred == 0U &&
              adapter.view(1U).demoted_end == 2U, "the commit demotes page 1 and seals the third chunk's blocks");
        check(adapter.kind_of(1U, 64U) == pkv::LayoutKind::turbo_int8 && adapter.kind_of(1U, 0U) == pkv::LayoutKind::exact_bf16 &&
              adapter.kind_of(1U, 239U) == pkv::LayoutKind::exact_bf16, "sink and recent stay BF16, the middle is int8");
        // One long chunk on the other slot: pages 1 and 2 complete and leave the recent window in the same commit, so
        // their keys are sealed through the table that already names their int8 pages.
        adapter.open(0U);
        check(adapter.append(0U, 320U).has_value(), "one long prompt chunk");
        commit = adapter.commit(0U, 320U);
        check(commit.demotions.size() == 2U && commit.seal.first == 0U && commit.seal.end == 80U && adapter.view(0U).demoted_end == 3U &&
              adapter.view(0U).page_table[1] == commit.demotions[0].to_page && adapter.view(0U).page_table[2] == commit.demotions[1].to_page &&
              adapter.kind_of(0U, 100U) == pkv::LayoutKind::turbo_int8, "a commit returns the table its seal is addressed with");
        adapter.close(0U);
        // A window across a page boundary, wholly rejected but the anchor: no page changes kind.
        const auto before = adapter.view(1U);
        const std::uint64_t epoch = before.table_epoch;
        check(adapter.append(1U, 16U).has_value(), "verify window");
        check(adapter.view(1U).demoted_end == 2U && adapter.kind_of(1U, 255U) == pkv::LayoutKind::exact_bf16, "draft rows extend the BF16 tail");
        commit = adapter.commit(1U, 241U);
        check(commit.rejected == 15U && commit.demotions.empty() && adapter.view(1U).demoted_end == 2U && adapter.view(1U).table_epoch == epoch,
            "a rejected window demotes nothing and leaves the table epoch");
        // Rewind into the middle page: it is promoted.
        check(!adapter.rewind_blocked(1U, 100U), "provisioned: never blocked");
        const auto rewound = adapter.rewind(1U, 100U);
        check(rewound.promotion && rewound.promotion->logical_page == 1U && rewound.promotion->live_tokens == 36U && rewound.released == 2U &&
              adapter.view(1U).demoted_end == 1U && adapter.kind_of(1U, 99U) == pkv::LayoutKind::exact_bf16, "a partial int8 tail page is promoted");
        adapter.close(1U);
        check(adapter.used_bytes() == 0U, "close returns both arenas");
    }

    // Oversubscription: a refused append changes nothing, a demotion without an int8 page is deferred, a blocked
    // rewind throws before it writes.
    {
        auto config = small_config(pkv::Mode::fast_hybrid_int8);
        config.primary_capacity_pages = 6U;
        config.middle_capacity_pages = 1U;
        eng::PagedKvEngineAdapter adapter(config);
        adapter.open(0U);
        adapter.open(1U);
        check(adapter.append(0U, 256U).has_value(), "slot 0 takes four BF16 pages");
        auto commit = adapter.commit(0U, 256U);
        check(commit.demotions.size() == 1U && commit.deferred == 0U, "page 1 takes the only int8 page");
        check(adapter.append(0U, 64U).has_value(), "a fifth page");
        commit = adapter.commit(0U, 320U);
        check(commit.demotions.empty() && commit.deferred == 1U && adapter.kind_of(0U, 128U) == pkv::LayoutKind::exact_bf16,
            "no int8 page: the demotion is deferred and the page stays BF16");
        check(adapter.append(1U, 128U).has_value(), "slot 1 takes the last two BF16 pages");
        const auto before = adapter.view(0U);
        check(!adapter.append(0U, 64U).has_value() && adapter.view(0U).length == before.length && adapter.view(0U).table_epoch == before.table_epoch,
            "a refused append changes nothing");
        static_cast<void>(adapter.commit(1U, 128U));
        // Slot 0: rewind to the page boundary inside the middle, then ask for a partial int8 tail with the arena full.
        static_cast<void>(adapter.rewind(0U, 128U));  // releases pages 2 .. 4 (BF16): three BF16 pages free again
        check(adapter.append(1U, 192U).has_value(), "slot 1 takes them");
        check(adapter.rewind_blocked(0U, 100U), "a partial int8 tail with no BF16 page left is blocked");
        const auto state = adapter.view(0U);
        check(throws<std::runtime_error>([&] { static_cast<void>(adapter.rewind(0U, 100U)); }), "a blocked rewind throws");
        check(adapter.view(0U).length == state.length && adapter.view(0U).committed == state.committed &&
              adapter.view(0U).table_epoch == state.table_epoch && adapter.view(0U).demoted_end == state.demoted_end, "and changes nothing");
        static_cast<void>(adapter.rewind(0U, 64U));  // the page boundary below is always available
        check(adapter.committed(0U) == 64U, "the rewind to the page boundary runs");
    }

    // Session hooks: the lifecycle chained onto an engine's own hooks.
    {
        eng::PagedKvEngineAdapter adapter(small_config(pkv::Mode::fast_hybrid_int8));
        std::vector<std::string> order;
        std::vector<eng::Rewind> rewinds;
        strix::session::Hooks hooks;
        hooks.initialize = [&](strix::session::KvHandle) { order.emplace_back("engine-initialize"); };
        hooks.release = [&](strix::session::KvHandle handle) { order.emplace_back(adapter.is_open(handle.slot) ? "engine-release-open" : "engine-release-closed"); };
        hooks.truncate = [&](strix::session::KvHandle handle, std::uint32_t, std::uint64_t) {
            order.emplace_back(adapter.length(handle.slot) == 0U ? "?" : "engine-truncate-first");
        };
        eng::install_session_hooks(hooks, adapter, 0U, [&](std::uint32_t slot, const eng::Rewind& rewind) {
            check(slot == 1U, "the sink receives the slot");
            rewinds.push_back(rewind);
        });
        const strix::session::KvHandle handle{1U, 7U, 3U};
        hooks.release(handle);  // safe before any initialize
        hooks.initialize(handle);
        check(adapter.is_open(1U) && order.size() == 2U && order[0] == "engine-release-closed" && order[1] == "engine-initialize", "initialize opens the slot after the engine's hook");
        check(adapter.append(1U, 240U).has_value(), "rows");
        static_cast<void>(adapter.commit(1U, 240U));
        check(adapter.append(1U, 12U).has_value(), "draft rows");
        hooks.truncate(handle, 1U, 240U);  // another rank: the engine's hook only
        check(adapter.length(1U) == 252U && rewinds.empty(), "a truncate of another rank is not this adapter's");
        hooks.truncate(handle, 0U, 245U);  // at or past the committed length: a rollback
        check(adapter.length(1U) == 245U && adapter.committed(1U) == 240U && rewinds.size() == 1U && !rewinds[0].below_committed &&
              rewinds[0].dropped == 7U && !rewinds[0].promotion, "a truncate past the committed length is a rollback");
        hooks.truncate(handle, 0U, 100U);  // below it: a rewind with a promotion for the backend
        check(adapter.length(1U) == 100U && rewinds.size() == 2U && rewinds[1].below_committed && rewinds[1].promotion.has_value(), "a truncate below it is a rewind");
        check(throws<std::out_of_range>([&] { hooks.truncate(handle, 0U, std::uint64_t{1} << 32U); }), "a 64-bit length is refused before any work");
        hooks.reset(handle);
        check(adapter.is_open(1U) && adapter.length(1U) == 0U && adapter.used_bytes() == 0U, "reset is an empty open slot");
        hooks.release(handle);
        check(!adapter.is_open(1U) && order.back() == "engine-release-closed", "release closes the slot before the engine's hook");
    }

    // Prefix KV copy-on-write on PagedKvEngineAdapter: disabled without CopyPage, enabled with CopyPage.
    {
        // Without CopyPage: exact existing behavior preserved.
        eng::PagedKvEngineAdapter no_cow(small_config(pkv::Mode::exact_bf16, 3U));
        check(!no_cow.copy_on_write_supported(), "uniform adapter without CopyPage disables CoW");
        no_cow.open(0U);
        check(no_cow.append(0U, 67U).has_value(), "append without CopyPage");
        static_cast<void>(no_cow.commit(0U, 67U));
        check(!no_cow.fork_prefix(0U, 1U), "fork_prefix refused without CopyPage");
        strix::session::Hooks no_cow_hooks;
        eng::install_session_hooks(no_cow_hooks, no_cow, 0U);
        check(!no_cow_hooks.copy_on_write_supported && !no_cow_hooks.fork_rank, "install_session_hooks leaves CoW off without CopyPage");

        // Hybrid mode never enables CoW even if a CopyPage callback is supplied.
        eng::PagedKvEngineAdapter hybrid_cow(small_config(pkv::Mode::fast_hybrid_int8, 2U),
            [](std::uint32_t, std::uint32_t) { return true; });
        check(!hybrid_cow.copy_on_write_supported(), "hybrid adapter does not advertise CoW");
        strix::session::Hooks hybrid_hooks;
        eng::install_session_hooks(hybrid_hooks, hybrid_cow, 0U);
        check(!hybrid_hooks.copy_on_write_supported, "hybrid install_session_hooks leaves CoW off");

        // Uniform mode with CopyPage: shared prefix refcount > 1, write to forked slot triggers CopyPage
        // without mutating sibling slot, and clean release returns all pages.
        auto config = small_config(pkv::Mode::exact_bf16, 3U);
        config.primary_capacity_pages = 8U;
        const auto page_bytes = pkv::make_layout(pkv::LayoutKind::exact_bf16, config.geometry).page_bytes;
        std::vector<std::vector<std::uint8_t>> arena(config.primary_capacity_pages,
            std::vector<std::uint8_t>(static_cast<std::size_t>(page_bytes), std::uint8_t{0U}));
        std::uint32_t copies = 0U;
        eng::CopyPage copy_page = [&](std::uint32_t old_page, std::uint32_t fresh_page) {
            ++copies;
            arena[fresh_page] = arena[old_page];
            return true;
        };
        eng::PagedKvEngineAdapter cow(config, copy_page);
        check(cow.copy_on_write_supported(), "uniform adapter with CopyPage enables CoW");
        cow.open(0U);
        check(cow.append(0U, 67U).has_value(), "append prefix to slot 0");
        check(!cow.fork_prefix(0U, 1U), "cannot fork uncommitted tentative rows");
        static_cast<void>(cow.commit(0U, 67U));
        const auto p0 = cow.view(0U).page_table[0];
        const auto p1 = cow.view(0U).page_table[1];
        arena[p0].assign(arena[p0].size(), std::uint8_t{0x11U});
        arena[p1].assign(arena[p1].size(), std::uint8_t{0x22U});

        check(cow.fork_prefix(0U, 1U), "fork_prefix shares committed prefix pages");
        check(copies == 0U, "fork_prefix performs zero eager page copies");
        check(cow.uniform_pool()->refcount(p0) == 2U && cow.uniform_pool()->refcount(p1) == 2U,
            "shared prefix pages have refcount > 1");
        check(cow.view(1U).page_table[0] == p0 && cow.view(1U).page_table[1] == p1 &&
              cow.committed(1U) == 67U && cow.view(1U).sealed_blocks == 16U, "forked slot shares page table and frontier");

        // Appending to forked slot 1 detaches only the partial tail page via CopyPage.
        const auto appended = cow.append(1U, 1U);
        check(appended && appended->first == 67U && appended->count == 1U, "append to forked slot succeeds");
        check(copies == 1U, "write to forked partial tail triggers CopyPage once");
        const auto forked_p0 = cow.view(1U).page_table[0];
        const auto forked_p1 = cow.view(1U).page_table[1];
        check(forked_p0 == p0 && forked_p1 != p1, "full prefix page stays shared, tail page detached");
        check(cow.uniform_pool()->refcount(p0) == 2U && cow.uniform_pool()->refcount(p1) == 1U &&
              cow.uniform_pool()->refcount(forked_p1) == 1U, "refcounts updated after CoW detach");
        check(arena[forked_p1][0] == 0x22U, "copied tail page preserves prefix bytes");
        arena[forked_p1][0] = 0x99U;
        check(arena[p1][0] == 0x22U, "mutating forked slot tail does not mutate sibling slot");

        cow.close(1U);
        check(cow.uniform_pool()->refcount(p0) == 1U && cow.uniform_pool()->used_pages() == 2U,
            "closing forked slot drops shared refcount cleanly");
        cow.close(0U);
        check(cow.uniform_pool()->used_pages() == 0U && cow.used_bytes() == 0U,
            "closing all slots releases every page");
    }
}

// ---- lookup adapter -----------------------------------------------------------------------------------------------------
void test_lookup_adapter() {
    // Sizing: one way per indexed position of a full slot.
    const struct { std::uint32_t capacity, sets_log2, pages; std::uint64_t index_bytes; } kSizes[] = {
        {4096U, 10U, 4U, 16U << 10U}, {4097U, 11U, 5U, 32U << 10U}, {65536U, 14U, 64U, 256U << 10U},
        {262144U, 16U, 256U, 1U << 20U}, {1048576U, 18U, 1024U, 4U << 20U}};
    for (const auto& row : kSizes) {
        const auto s = lk::size({8U, row.capacity, 8U});
        check(s.sets_log2 == row.sets_log2 && s.slot_pages == row.pages && s.arena_pages == 8U * row.pages && s.table_stride == row.pages &&
              s.index_bytes == 8U * row.index_bytes && s.token_bytes == 8ULL * row.pages * 4096U &&
              s.total_bytes == 8U * s.slot_bytes && s.slot_bytes == row.pages * 4096ULL + (row.pages + 2U) * 4ULL + row.index_bytes,
            "slot arena sizing");
    }
    check(throws_invalid([] { static_cast<void>(lk::size({0U, 4096U, 8U})); }) && throws_invalid([] { static_cast<void>(lk::size({1U, 0U, 8U})); }) &&
          throws_invalid([] { static_cast<void>(lk::size({1U, (1U << 20U) + 1U, 8U})); }) && throws_invalid([] { static_cast<void>(lk::size({8192U, 1U << 20U, 8U})); }),
        "sizing refuses an empty cohort, an empty or oversized slot and an arena past 2^32 tokens");
    // Room: the window, the context and the budget.
    check(lk::lane_room(16U, 1000U, 1000U) == 15U && lk::lane_room(8U, 1000U, 1000U) == 7U && lk::lane_room(16U, 5U, 1000U) == 4U &&
          lk::lane_room(16U, 1000U, 3U) == 2U && lk::lane_room(16U, 1U, 1000U) == 0U && lk::lane_room(16U, 0U, 1000U) == 0U &&
          lk::lane_room(1U, 1000U, 1000U) == 0U && lk::lane_room(0U, 1000U, 1000U) == 0U && lk::lane_room(16U, 1000U, 0U) == 0U, "lane room");

    lk::PagedLookupEngineAdapter adapter({4U, 600U, 16U});
    check(adapter.identity() == "paged-trigram-lookup-v1", "lookup identity");
    for (std::uint32_t slot = 0; slot < 4U; ++slot) adapter.open(slot);
    check(throws<std::logic_error>([&] { adapter.open(0U); }), "a slot opens once");
    // Slots 0 and 2 hold a repeated phrase; 1 and 3 hold distinct tokens.
    std::vector<std::uint32_t> phrase(40U), distinct(200U);
    for (std::uint32_t i = 0; i < phrase.size(); ++i) phrase[i] = 100U + i;
    for (std::uint32_t i = 0; i < distinct.size(); ++i) distinct[i] = 9000U + i;
    for (const std::uint32_t slot : {0U, 2U}) {
        check(adapter.commit(slot, phrase) == phrase.size() && adapter.commit(slot, distinct) == distinct.size(), "history commit");
        check(adapter.commit(slot, std::span<const std::uint32_t>(phrase).first(20U)) == 20U, "the phrase starts again");
    }
    for (const std::uint32_t slot : {1U, 3U}) check(adapter.commit(slot, distinct) == distinct.size(), "distinct history");
    check(adapter.room(0U, 1000U) == 15U && adapter.room(0U, 4U) == 3U && adapter.room(1U, 1000U) == 15U, "room at the binding's verify window");
    const std::vector<std::uint32_t> stops{125U};
    std::vector<lk::Lane> lanes{{2U, phrase[20], 15U, {}}, {1U, 9199U, 15U, {}}, {0U, phrase[20], 15U, stops}, {3U, 77U, 15U, {}}};
    auto round = adapter.propose(lanes);
    check(round.lanes == 4U && round.cap == 15U && round.retirement.matched == 0b0101U && round.neural_mask() == 0b1010U &&
          round.neural().size() == 2U && round.neural()[0] == 1U && round.neural()[1] == 3U && round.matched_count() == 2U, "lane masks: matched lanes retire, the others stay neural");
    check(round.draft(0U).size() == 15U && round.draft(0U)[0] == phrase[21] && round.draft(0U)[14] == phrase[35], "a matched lane copies the continuation");
    check(round.draft(2U).size() == 5U && round.draft(2U)[4] == 125U, "a stop id cuts the copy after the row that proposes it");
    check(round.draft(1U).empty() && round.draft(3U).empty(), "an unmatched lane carries no draft");
    const auto compacted = round.compact<lk::Lane>(lanes);
    check(compacted.size() == 2U && compacted[0].slot == 1U && compacted[1].slot == 3U, "the neural batch keeps lane order");
    // Room 0 is not a match: the lane stays with the neural drafter.
    lanes[0].room = 0U;
    round = adapter.propose(lanes);
    check(!round.matched(0U) && round.neural().size() == 3U && round.neural()[0] == 0U, "a lane without room is not retired");
    lanes[0].room = 15U;
    // Eight lanes: the cap is 7.
    {
        lk::PagedLookupEngineAdapter wide({8U, 600U, 8U});
        std::vector<lk::Lane> eight;
        for (std::uint32_t slot = 0; slot < 8U; ++slot) {
            wide.open(slot);
            static_cast<void>(wide.commit(slot, phrase));
            static_cast<void>(wide.commit(slot, distinct));
            static_cast<void>(wide.commit(slot, std::span<const std::uint32_t>(phrase).first(20U)));
            eight.push_back({slot, phrase[20], 15U, {}});
        }
        const auto wide_round = wide.propose(eight);
        check(wide_round.cap == 7U && wide_round.retirement.matched == 0xffU && wide_round.neural().empty() && wide_round.draft(5U).size() == 7U, "eight lanes copy 7");
    }
    // Refusals.
    check(throws_invalid([&] { std::vector<lk::Lane> twice{{0U, 1U, 1U, {}}, {0U, 1U, 1U, {}}}; static_cast<void>(adapter.propose(twice)); }), "two lanes on one slot are refused");
    check(throws_invalid([&] { std::vector<lk::Lane> many(65U); static_cast<void>(adapter.propose(many)); }), "more than 64 lanes are refused");
    check(throws_invalid([&] { std::vector<paged::Proposal> one(1U); static_cast<void>(adapter.adopt(lanes, one)); }), "a device round has one proposal per lane");
    // A decode round: the anchor and every output but the last are consumed.
    const std::uint32_t consumed = adapter.consumed(0U);
    const std::vector<std::uint32_t> emitted{phrase[21], phrase[22], phrase[23]};
    check(adapter.finish(0U, phrase[20], emitted) == 3U && adapter.consumed(0U) == consumed + 3U, "finish commits the anchor and all outputs but the last");
    check(adapter.finish(0U, phrase[23], {}) == 0U && adapter.consumed(0U) == consumed + 3U, "a cancelled round commits nothing");
    adapter.rollback(0U);
    check(adapter.consumed(0U) == consumed + 3U, "a rollback of draft rows changes no history");
    // Slot bound: tokens past the capacity are dropped and the slot stops proposing until a rewind.
    std::vector<std::uint32_t> filler(400U, 5U);
    check(adapter.commit(0U, filler) == 600U - (consumed + 3U) && !adapter.proposing(0U) && adapter.stats().dropped != 0U, "tokens past the slot bound are dropped");
    check(adapter.room(0U, 1000U) == 0U, "a full slot has no room");
    lanes = {{0U, phrase[20], 15U, {}}};
    check(adapter.propose(lanes).retirement.matched == 0U, "a slot with a hole in its history proposes nothing");
    adapter.rewind(0U, consumed);
    check(adapter.proposing(0U) && adapter.consumed(0U) == consumed && adapter.propose(lanes).retirement.matched == 1U, "a rewind restores the prefix and its proposals");
    const auto used = adapter.arena().used_pages();
    adapter.close(0U);
    check(!adapter.is_open(0U) && adapter.arena().used_pages() == used - 1U, "close returns the slot's token pages");
    check(throws<std::logic_error>([&] { static_cast<void>(adapter.propose(lanes)); }), "a closed slot is not a lane");
}

// ---- end to end -----------------------------------------------------------------------------------------------------------
void test_end_to_end() {
    const struct { pkv::Mode mode; const char* identity; } kModes[] = {
        {pkv::Mode::exact_bf16, "kv-bf16-block64-v1"}, {pkv::Mode::fast_f16v, "kv-f16v-block64-v1"},
        {pkv::Mode::fast_hybrid_int8, "kv-int8-hybrid-s2-r3-v1"}, {pkv::Mode::turbo_int8, "kv-int8-block64-v1"}};
    for (const auto& mode : kModes)
        for (const std::uint32_t lanes : {1U, 4U, 8U}) {
            paged_binding::Params params;
            params.geometry = {2U, 2U, 16U, 8U};
            params.policy.mode = mode.mode;
            params.policy.hybrid = {2U, 3U};
            params.lanes = lanes;
            params.context = 1536U;
            params.prefill = 400U;
            params.chunk = lanes == 1U ? 400U : 96U;
            params.cancel_every = 9U;
            params.full_check_every = 64U;
            params.seed = 3U + lanes;
            // Rewinds: into a middle page (promotion), to a page boundary of the middle, inside the BF16 recent window.
            params.rewinds = {{900U, 520U}, {1300U, 704U}, {1450U, 1400U}};
            paged_binding::Result results[2];
            for (const bool lookup : {false, true}) {
                params.lookup = lookup;
                paged_binding::Scenario scenario(params);
                check(scenario.kv().identity() == mode.identity, "the scenario runs under the mode's identity");
                results[lookup ? 1 : 0] = scenario.run();
            }
            const auto& off = results[0];
            const auto& on = results[1];
            check(off.failures == 0 && on.failures == 0, "the scenario's own checks");
            g_failures += off.failures + on.failures;
            check(on.emitted == off.emitted, "emitted ids with the lookup on equal lookup off");
            check(on.digest == off.digest, "KV reader values and sealed keys with the lookup on equal lookup off");
            check(off.lookup_lane_rounds == 0U && on.lookup_lane_rounds != 0U && on.lookup_accepted != 0U, "the lookup retired lanes and its drafts were accepted");
            check(on.neural_lane_rounds < off.neural_lane_rounds && on.rounds < off.rounds, "retired lanes left the neural drafter and the run took fewer rounds");
            check(on.rejected_rows != 0U && off.rejected_rows != 0U && on.cancelled != 0U && on.rewinds == 3U * lanes, "the run rejected, cancelled and rewound");
            check(on.status == 0U && off.status == 0U, "finite rows raise no status");
            const bool hybrid = mode.mode == pkv::Mode::fast_hybrid_int8;
            check(hybrid ? (on.demotions >= 20U * lanes && on.promotions == lanes && off.promotions == lanes) : (on.demotions == 0U && on.promotions == 0U),
                "demotion and promotion belong to the hybrid mode");
            for (std::uint32_t lane = 0; lane < lanes; ++lane)
                check(on.emitted[lane].size() == params.context - params.prefill, "every lane emitted the rest of its context");
            std::printf("paged_engine_binding_tests: %-16s %u lanes: rounds %llu -> %llu, neural lane-rounds %llu -> %llu, lookup lane-rounds %llu "
                        "(%llu draft tokens accepted), %llu demotions, %llu promotions, %llu rejected rows\n",
                std::string(pkv::mode_name(mode.mode)).c_str(), lanes, static_cast<unsigned long long>(off.rounds),
                static_cast<unsigned long long>(on.rounds), static_cast<unsigned long long>(off.neural_lane_rounds),
                static_cast<unsigned long long>(on.neural_lane_rounds), static_cast<unsigned long long>(on.lookup_lane_rounds),
                static_cast<unsigned long long>(on.lookup_accepted), static_cast<unsigned long long>(on.demotions),
                static_cast<unsigned long long>(on.promotions), static_cast<unsigned long long>(on.rejected_rows));
        }
    // The default hybrid policy (sink 4, recent 4) at a second shape, without rewinds or cancels.
    {
        paged_binding::Params params;
        params.geometry = {3U, 1U, 32U, 4U};
        params.policy.mode = pkv::Mode::fast_hybrid_int8;
        params.lanes = 2U;
        params.context = 1100U;
        params.prefill = 700U;
        params.chunk = 128U;
        params.layer_step = 2U;
        paged_binding::Scenario scenario(params);
        check(scenario.kv().identity() == "kv-int8-hybrid-s4-r4-v1", "the default policy");
        const auto result = scenario.run();
        check(result.failures == 0 && result.demotions == 2U * (pkv::pages_for(1100U) - 8U) && result.promotions == 0U, "default policy: every page outside sink + recent is int8");
        g_failures += result.failures;
    }
}

}  // namespace

int main() {
    test_levers();
    test_kv_adapter();
    test_lookup_adapter();
    test_end_to_end();
    if (g_failures != 0) {
        std::printf("paged_engine_binding_tests: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("paged_engine_binding_tests: PASS\n");
    return 0;
}
