#include "strix/glm_pair_profile_table.hpp"
#include "strix/engine_profile.hpp"

#include <sstream>
#include "strix/deepseek41_pair_profile_table.hpp"
#include "strix/fast_profile.hpp"
#include "strix/profiles/hy4.hpp"

#include <iostream>
#include <map>

// A new host hash namespace must not collide with existing local digest helpers.
namespace strix {
namespace {
constexpr std::uint64_t fnv(std::string_view) { return 7; }
}
static_assert(fnv("legacy digest") == 7);
}

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
}

int main() try {
    using namespace strix::profile;
    static_assert(strix::host_fnv::text("") == 0xcbf29ce484222325ULL);
    static_assert(strix::host_fnv::text("hello") == 0xa430d84680aabd0bULL);
    const DefaultItem row{"item", "SWITCH", "1", "0", "receipt"};
    std::map<std::string, std::string> vars;
    const Lookup env = [&vars](const char* key) -> const char* {
        const auto it = vars.find(key);
        return it == vars.end() ? nullptr : it->second.c_str();
    };
    require(resolve_default(row, false, env).value == "1", "default");
    require(resolve_default(row, true, env).value == "0", "baseline");
    vars["SWITCH"] = "";
    require(resolve_default(row, true, env).value.empty(), "explicit empty");
    require(resolve_default(row, true, env, "cli").value == "cli", "CLI precedence");
    auto exempt = row;
    exempt.in_baseline = false;
    vars.clear();
    require(resolve_default(exempt, true, env).value == "1", "baseline exemption");
    {
        const std::array members{strix::fast_profile::Member{"MEMBER", "2", "member-v1", "1 2"}};
        const strix::fast_profile::Bundle bundle{"BUNDLE", "bundle-v1", members};
        vars = {{"BUNDLE", "1"}, {"MEMBER", "0"}};
        unsigned admissions = 0;
        const auto admit = [&](const auto&) { ++admissions; return true; };
        require(strix::fast_profile::expand(bundle, env, admit).at("MEMBER") == "0" && admissions == 0,
                "explicit OFF wins without consulting bundle admission");
        vars["MEMBER"] = "malformed";
        require(strix::fast_profile::expand(bundle, env, admit).at("MEMBER") == "0" && admissions == 0,
                "canonicalizing a malformed override does not fall back to the bundle");
        vars["MEMBER"].clear();
        require(strix::fast_profile::expand(bundle, env, admit).at("MEMBER") == "2" && admissions == 1,
                "empty FAST member selects the admitted bundle value");
        require(!strix::fast_profile::expand(bundle, env, [](const auto&) { return false; }).contains("MEMBER"),
                "bundle cannot select a member whose admission failed");
        const auto selected = resolve_member_override("", EmptyOverride::present, [&] {
            ++admissions;
            return "2";
        });
        require(selected.explicit_value && std::string_view(selected.value).empty() && admissions == 1,
                "bundle bindings can preserve an empty explicit setting");
        vars.clear();
    }
    for (unsigned bits = 0; bits < 16; ++bits) {
        const bool ready = (bits & 1U) != 0, runnable = (bits & 2U) != 0;
        const bool allow = (bits & 4U) != 0, provisional = (bits & 8U) != 0;
        const auto expected = !ready && !((provisional || allow) && runnable) ? Status::pending :
            provisional ? Status::provisional : ready ? Status::set : Status::unqualified;
        require(admit_column(ready, runnable, allow, provisional) == expected, "column admission matrix");
    }

    const Lever pending{"item", "SWITCH", "--item", {"0", "1", ""}, "0",
        Kind::bit_changing, {}, {false, true, false}, "candidate", "0", "pending", false, {}, false, {}, {{{"0", "v1"}, {"1", "v1"}}}};
    const std::array table{pending};
    constexpr Regime measured{Phase::prefill, 8, 1, "fixture", "fixture-exec"};
    const LadderRow timing{"item", "1", Name::fast, Phase::prefill, "fixture", 8, 8, 1, 1, 1.1, 0.01, "test",
                           false, {}, {}, "ladder-arm/v4;fixture-exec;item=0{v1};candidate=item=1{v1};tier=fast"};
    const Engine engine{"test", "ALLOW", table, false, {}, {}, {}, std::span(&timing, 1)};
    Inputs inputs;
    inputs.env = env;
    inputs.regime = measured;
    inputs.profile = Name::fast;
    const auto refused = resolve(engine, inputs);
    require(refused.entries[0].status == Status::pending, "FAST pending refusal");
    require(profile_args(refused).empty(), "pending args");
    inputs.allow_pending = true;
    require(resolve(engine, inputs).entries[0].status == Status::unqualified, "FAST admission stamp");
    vars["SWITCH"] = "0";
    require(resolve(engine, inputs).entries[0].status == Status::off, "OFF wins");
    inputs.cli.emplace_back("item", "2");
    require(resolve(engine, inputs).entries[0].value == "2", "CLI beats env");
    vars.clear();
    inputs.cli.clear();
    inputs.profile = Name::standard;
    require(resolve(engine, inputs).entries[0].value == "0", "DEFAULT unchanged");

    // An alternate pack or route cannot borrow a recorded band denominator.
    {
        Inputs receipt_inputs = inputs;
        Lever ready = pending;
        ready.ready[1] = true;
        const std::array rows{ready};
        auto band = timing;
        band.identity = "v1";
        band.band_bound = true;
        band.band_evidence.timed = {8};
        const Engine scoped{"scoped-band", "", rows, false, {}, {}, {}, std::span(&band, 1)};
        receipt_inputs.profile = Name::fast;
        receipt_inputs.allow_pending = false;
        require(resolve(scoped, receipt_inputs).find("item")->value == "1", "the band keeps its measured denominator");
        const auto original = receipt_inputs.regime;
        receipt_inputs.regime.execution = "alternate-pack-and-route";
        require(resolve(scoped, receipt_inputs).find("item")->value == "0", "the band cannot overwrite its recorded key");
        vars[kStrictReceiptsEnv] = "1";
        require(resolve(scoped, receipt_inputs).find("item")->value == "0", "strict resolution refuses a different denominator");
        receipt_inputs.regime = original;
        require(resolve(scoped, receipt_inputs).find("item")->value == "1", "strict resolution accepts a matching measured key");
        band.over = {};
        require(resolve(scoped, receipt_inputs).find("item")->value == "0", "a live key cannot establish a measured denominator");
        vars[kStrictReceiptsEnv] = "10";
        require(resolve(scoped, receipt_inputs).find("item")->value == "1", "only the exact opt-in enables strict receipts");
        vars.erase(kStrictReceiptsEnv);
    }

    // Historical grants preserve compatibility. Strict mode requires a winning timing and an admitted column.
    {
        Inputs receipt_inputs = inputs;
        std::array rows{pending};
        rows[0].ready[1] = true;
        const auto grant = incumbent_cell("item", "1", Name::fast, kProvisionalBeforeLadder, "v1");
        std::array evidence{grant, timing};
        const Engine incumbent{"incumbent", "", rows, false, {}, {}, {}, evidence};
        const auto value = [&] { return resolve(incumbent, receipt_inputs).find("item")->value; };
        receipt_inputs.profile = Name::fast;
        receipt_inputs.allow_pending = false;
        receipt_inputs.regime = {};
        require(value() == "1", "legacy grant survives without timing");
        vars[kStrictReceiptsEnv] = "1";
        require(value() == "0", "strict receipts cannot borrow a historical grant");
        receipt_inputs.regime = measured;
        require(value() == "1", "strict receipts admit the winning scoped timing");
        for (const auto& outside : {Regime{Phase::decode, 8, 1, "fixture", "fixture-exec"},
                                    Regime{Phase::prefill, 9, 1, "fixture", "fixture-exec"},
                                    Regime{Phase::prefill, 8, 2, "fixture", "fixture-exec"},
                                    Regime{Phase::prefill, 8, 1, "other-device", "fixture-exec"},
                                    Regime{Phase::prefill, 8, 1, "fixture", "other-exec"}}) {
            receipt_inputs.regime = outside;
            require(value() == "0", "strict receipts enforce phase, band, lanes, device and complete reference");
        }
        receipt_inputs.regime = measured;
        for (const auto ratio : {0.95, 1.00}) {
            evidence[1].speedup = ratio;
            require(value() == "0", "a grant cannot overturn a slow or noisy timing");
        }
        evidence[1] = timing;
        rows[0].ready[1] = false;
        rows[0].provisional[1] = true;
        require(value() == "0", "strict receipts do not automatically promote provisional cells with timing alone");
        receipt_inputs.allow_pending = true;
        require(value() == "1", "explicit provisional benchmark remains possible");
        receipt_inputs.allow_pending = false;
        vars.erase(kStrictReceiptsEnv);
    }

    // The ordinary shared consumer keeps the original preset behavior even with historical grants.
    {
        Lever qualified = pending;
        qualified.ready[1] = true;
        Lever provisional = pending;
        provisional.name = "experiment";
        provisional.env = "EXPERIMENT";
        provisional.option = "--experiment";
        provisional.provisional[1] = true;
        const std::array rows{qualified, provisional};
        const std::array grants{incumbent_cell("item", "1", Name::fast, "gate pass", "v1"),
            incumbent_cell("experiment", "1", Name::fast, kProvisionalBeforeLadder, "v1")};
        const Engine consumer{"consumer", "ALLOW", rows, false, "v1", {}, {}, grants};
        Inputs in;
        in.env = env;
        const char* marker = environment({}, kPresetEnv);
        const auto previous = marker ? std::optional<std::string>(marker) : std::nullopt;
        for (const auto tier : {Name::standard, Name::fast, Name::quality, Name::turbo}) {
            in.profile = tier;
            require(export_environment(kPresetEnv, ""), "clear preset marker");
            const auto native = resolve(consumer, in);
            require(export_environment(kPresetEnv, "1"), "set preset marker");
            const auto preset = resolve(consumer, in);
            if (tier == Name::quality) {
                require(native.base_profile() == Name::standard && native.quality_fallback() &&
                        native.json().find("\"arithmetic_base\":\"exact\"") != std::string::npos &&
                        native.json().find("\"effective\":false") != std::string::npos, "quality fallback receipt");
                require(native.describe().find(native.contract().receipt_line()) != std::string::npos &&
                        native.receipt_lines().at(1) == native.contract().receipt_line(), "line receipt matches inspection");
                require(export_environment(kPresetEnv, "quality"), "project quality onto a base");
                auto projected = in;
                projected.profile = Name::fast;
                const auto resolved = resolve(consumer, projected);
                require(resolved.contract().requested == Name::quality && resolved.base_profile() == Name::fast &&
                        resolved.json().find("native-depth") != std::string::npos, "projected FAST quality receipt");
                require(export_environment(kPresetEnv, "1"), "restore preset marker");
                require(resolved.fingerprint() == resolve(consumer, projected).fingerprint(), "receipt leaves base bits alone");
            }
            const bool lossy_tier = tier == Name::fast || tier == Name::turbo;
            require(preset.find("item")->value == native.find("item")->value, "preset preserves the qualified cell");
            require(preset.find("experiment")->value == "0", "preset filters historical provisional grant");
            if (!lossy_tier)
                require(preset.fingerprint() == native.fingerprint(), "preset preserves exact/quality identity");
            in.allow_pending = true;
            require(resolve(consumer, in).fingerprint() == native.fingerprint(), "explicit opt-in preserves native identity");
            in.allow_pending = false;
        }
        require(export_environment(kPresetEnv, previous ? previous->c_str() : ""), "restore preset marker");
    }

    // Explicit settings of a bit-changing lever: qualified only at the builtin, the off value or a ready, not provisional
    // column value (table data); a provisional or pending column value set by hand stamps the run unqualified.
    {
        const Lever ready_fast{.name = "rows", .env = "", .option = "--rows", .value = {"", "64", "", ""}, .builtin = "0",
            .kind = Kind::bit_changing, .ready = {false, true, false, false}, .runnable = {true, true, false, false},
            .target = "", .off = "0", .source = "gate receipt", .identity = {{{"0", "v1"}, {"64", "v1"}}}};
        const Lever provisional_fast{.name = "window", .env = "", .option = "--window", .value = {"", "2048", "", ""},
            .builtin = "0", .kind = Kind::bit_changing, .ready = {}, .runnable = {true, true, false, false}, .target = "",
            .off = "0", .source = "gate failed", .provisional = {false, true, false, false}, .identity = {{{"0", "v1"}, {"2048", "v1"}}}};
        const Lever exact{.name = "order", .env = "", .option = "--order", .value = {"", "1", "", ""}, .builtin = "0",
            .kind = Kind::exact, .ready = {true, true, false, false}, .runnable = {true, true, false, false}, .target = "",
            .off = "0", .source = "bitwise", .identity = {{{"0", "v1"}, {"1", "v1"}}}};
        const std::array rows{ready_fast, provisional_fast, exact};
        const Engine e{"explicit", "ALLOW", rows};
        const Lookup none = [](const char*) -> const char* { return nullptr; };
        const auto stamp = [&](Pairs cli) {
            Inputs in;
            in.env = none;
            in.cli = std::move(cli);
            return resolve(e, in).qualification();
        };
        require(stamp({}) == "qualified", "builtin run qualified");
        require(stamp({{"rows", "64"}}) == "qualified", "explicit ready column value qualified");
        require(stamp({{"rows", "0"}, {"window", "0"}}) == "qualified", "explicit builtin / off qualified");
        require(stamp({{"order", "7"}}) == "qualified", "explicit exact lever qualified");
        require(stamp({{"rows", "32"}}) == "unqualified: rows", "explicit unlisted value unqualified");
        require(stamp({{"window", "2048"}}) == "unqualified: window", "explicit provisional column value unqualified");
        require(stamp({{"rows", "32"}, {"window", "1024"}}) == "unqualified: rows,window", "explicit rows listed in order");
    }

    // same_bits: values measured to compute the bits of each other (a scheduling-only choice) share the qualification
    // of a ready, not provisional column whose value is in the class; outside the class, or with no ready member, the
    // explicit value stays unqualified.
    {
        const Lever width{.name = "rows", .env = "", .option = "--rows", .value = {"", "4096", "", ""}, .builtin = "0",
            .kind = Kind::bit_changing, .ready = {false, true, false, false}, .runnable = {true, true, false, false},
            .target = "", .off = "0", .source = "gate receipt; 1024 / 2048 / 4096 bitwise", .same_bits = "1024,2048,4096", .identity = {{{"0", "v1"}, {"4096", "v1"}}}};
        const Lever unready{.name = "window", .env = "", .option = "--window", .value = {"", "4096", "", ""}, .builtin = "0",
            .kind = Kind::bit_changing, .ready = {}, .runnable = {true, true, false, false}, .target = "", .off = "0",
            .source = "pending", .same_bits = "2048,4096", .identity = {{{"0", "v1"}, {"4096", "v1"}}}};
        const std::array rows{width, unready};
        const Engine e{"same_bits", "ALLOW", rows};
        const Lookup none = [](const char*) -> const char* { return nullptr; };
        const auto stamp = [&](Pairs cli) {
            Inputs in;
            in.env = none;
            in.cli = std::move(cli);
            return resolve(e, in).qualification();
        };
        require(stamp({{"rows", "4096"}}) == "qualified", "same_bits: the ready column value");
        require(stamp({{"rows", "1024"}}) == "qualified" && stamp({{"rows", "2048"}}) == "qualified", "same_bits: class members");
        require(stamp({{"rows", "512"}}) == "unqualified: rows", "same_bits: a value outside the class");
        require(stamp({{"rows", "10240"}}) == "unqualified: rows" && stamp({{"rows", "02048"}}) == "unqualified: rows",
                "same_bits: whole list items only");
        require(stamp({{"window", "2048"}}) == "unqualified: window", "same_bits: no ready member, no qualification");
    }

    // Historical fingerprint must keep its nonstandard seed and FF separators.
    const auto legacy = resolve(engine, inputs);
    std::uint64_t hash = 1469598103934665603ULL;
    for (const std::string_view field : {"default", "qualified", "item", "0"}) {
        for (const char c : field) { hash ^= static_cast<unsigned char>(c); hash *= 1099511628211ULL; }
        hash ^= 255U; hash *= 1099511628211ULL;
    }
    require(legacy.fingerprint() == hash, "legacy fingerprint bytes");
    const Engine shipped{"deepseek41-pair", "ALLOW", strix::deepseek41::pair_defaults::profile_table};
    inputs.profile = Name::fast;
    inputs.allow_pending = false;
    const auto shipped_fast = resolve(shipped, inputs);
    require(shipped_fast.find("moe_relaxed")->status == Status::builtin &&
            shipped_fast.find("moe_relaxed")->value == "0", "unscoped shipped candidate declines");
    check_peer(legacy, [](auto out, auto in) { std::memcpy(in.data(), out.data(), out.size()); });
    bool mismatch = false;
    try {
        check_peer(legacy, [](auto out, auto in) {
            std::memcpy(in.data(), out.data(), out.size());
            in[8] ^= std::byte{1};
        });
    } catch (const std::runtime_error&) { mismatch = true; }
    require(mismatch, "rank mismatch rejected");

    ExecutionReceipt receipt;
    receipt.engine = "test\n\"";
    receipt.identity.arithmetic_contract = "contract";
    const auto numerical = receipt.identity.id();
    receipt.build = "different build";
    receipt.kernel = "different kernel";
    require(receipt.identity.id() == numerical, "execution independent of numerical identity");
    const auto original = receipt.identity;
    for (auto member : {&NumericalIdentity::arithmetic_contract, &NumericalIdentity::model_sha256,
                        &NumericalIdentity::pack_hash, &NumericalIdentity::table_hash,
                        &NumericalIdentity::state_format, &NumericalIdentity::prefill_lineage,
                        &NumericalIdentity::reduction_plan}) {
        receipt.identity = original;
        receipt.identity.*member += "changed";
        require(receipt.identity.id() != numerical, "every numerical field participates");
    }
    NumericalIdentity a, b;
    a.arithmetic_contract = "a"; a.model_sha256 = "bc";
    b.arithmetic_contract = "ab"; b.model_sha256 = "c";
    require(a.id() != b.id(), "field boundaries");
    receipt.identity = original;
    receipt.digests.emplace_back("state-sha256", "unknown");
    const auto witness = receipt.witness();
    require(witness.starts_with("strix-engine-witness {\"schema\":\"strix-engine-receipt/v1\""), "witness schema");
    require(witness.find('\n') == witness.size() - 1, "one line, escaped controls");
    receipt.digests.emplace_back("state-sha256", "duplicate");
    bool duplicate = false;
    try { (void)receipt.json(); } catch (const std::invalid_argument&) { duplicate = true; }
    require(duplicate, "duplicate digest rejected");

    // Shared receipt summary and the loud empty-tier line (one form for every engine).
    {
        const Lookup none = [](const char*) -> const char* { return nullptr; };
        static constexpr std::array<Lever, 0> empty_rows{};
        static constexpr Engine empty{.tag = "empty-engine", .allow_env = "", .table = empty_rows,
                                      .quality_rows = false, .turbo_version = "empty-turbo-v1"};
        Inputs in;
        in.env = none;
        require(resolve(empty, in).summary() == "profile exact levers none", "exact summary");
        require(resolve(empty, in).tier_notice().empty(), "exact has no tier notice");
        in.profile = Name::fast;
        const auto fast = resolve(empty, in);
        require(fast.summary() == "profile fast levers none", "fast summary");
        require(fast.tier_notice() ==
            "empty-engine profile fast: FAST requested, 0 levers qualified on this device; runs the exact column",
            "loud empty FAST");
        require(fast.receipt_lines().size() == 2U && fast.notices().empty(), "notice kept out of notices()");

        static constexpr std::array<Lever, 2> rows{
            Lever{.name = "applied", .env = "STRIX_TEST_APPLIED", .option = "", .value = {"0", "1", "", ""},
                  .builtin = "0", .kind = Kind::bit_changing, .ready = {true, true, true, true}, .target = "",
                  .off = "", .source = "test receipt", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
            Lever{.name = "waiting", .env = "STRIX_TEST_WAITING", .option = "", .value = {"0", "1", "", ""},
                  .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false}, .target = "x",
                  .off = "", .source = "gate pending", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
        };
        static constexpr LadderRow applied_timing{"applied", "1", Name::fast, Phase::prefill, "fixture", 8, 8, 1, 1, 1.1, 0.01, "test",
                                                  false, {}, {}, "ladder-arm/v4;fixture-exec;applied=0{v1},waiting=0{v1};candidate=applied=1{v1};tier=fast"};
        in.regime = measured;
        static constexpr Engine two{.tag = "two-engine", .allow_env = "STRIX_TEST_ALLOW", .table = rows,
                                    .quality_rows = false, .turbo_version = "two-turbo-v1", .ladder = std::span(&applied_timing, 1)};
        const auto applied = resolve(two, in);
        require(applied.summary() == "profile fast levers applied=1", "applied lever listed, pending one not");
        // No tier notice once applied; the pending column is the one recorded decline (no silent decline).
        require(applied.tier_notice().empty() && applied.receipt_lines().size() == 2U &&
                    applied.receipt_lines()[1].rfind("strix-decline/v1 lever=waiting requested=x effective=0 "
                                                     "origin=resolver regime=\"phase=prefill context=8 ", 0) == 0U,
                "no loud line once applied; the pending column is a recorded decline");
        require(applied.json().find("\"declined\":" + applied.declined_levers_json()) != std::string::npos,
                "profile and startup share the decline records");
        {
            auto admitted = applied;
            const auto regime = decline_regime("prefill", 8, 1, {}, 0U, 0U);
            const Decline memory{"applied", "1", "0", DeclineOrigin::memory, regime, "reservation failed"};
            admitted.add_decline(memory);
            admitted.add_decline(memory);
            const auto decline_records = admitted.declines();
            require(decline_records.size() == 2U && decline_records.back() == memory &&
                        regime.find("rank=0 available_bytes=0") != std::string::npos,
                    "zero rank and memory are known fields; duplicate declines collapse");
            std::ostringstream output;
            process_declines().clear();
            admitted.publish_declines(output);
            const auto first = output.str();
            admitted.publish_declines(output);
            require(output.str() == first && process_declines().snapshot() == decline_records,
                    "startup and capabilities share one log");
            process_declines().clear();
        }
        static constexpr std::array<Lever, 1> pending_rows{rows[1]};
        static constexpr Engine waiting{.tag = "pending-engine", .allow_env = "STRIX_TEST_ALLOW", .table = pending_rows,
                                        .quality_rows = false, .turbo_version = "p-turbo-v1"};
        require(resolve(waiting, in).tier_notice() ==
            "pending-engine profile fast: FAST requested, 0 levers qualified on this device; runs the exact column (1 pending)",
            "pending count");
        // An explicit setting of a bit-changing lever is an override, not the exact column: the line says so.
        {
            Inputs explicit_in = in;
            explicit_in.env = [](const char* key) -> const char* {
                return std::string_view(key) == "STRIX_TEST_WAITING" ? "1" : nullptr;
            };
            const auto explicit_run = resolve(waiting, explicit_in);
            require(explicit_run.entries.front().status == Status::explicit_env, "explicit env recorded");
            require(explicit_run.tier_notice() ==
                "pending-engine profile fast: FAST requested, 0 levers qualified on this device; "
                "runs with unqualified or explicit overrides (waiting=1), not the exact column",
                "explicit override is not reported as the exact column");
            require(explicit_run.tier_notice().find("runs the exact column") == std::string::npos, "no exact claim");
        }
        // The GLM standalone MLA switch is an explicit table override.
        {
            const auto& glm_engine = strix::glm::rank_defaults::product_profile_engine;
            auto glm = in;
            glm.env = [](const char* k) -> const char* {
                return std::string_view(k) == "STRIX_GLM_PF_MLA_WMMA" ? "1" : nullptr;
            };
            require(resolve(glm_engine, glm).tier_notice().find("mla_wmma=1), not the exact column") != std::string::npos,
                    "standalone MLA override named, no exact claim");
            glm.env = [](const char* k) -> const char* {
                return std::string_view(k) == "STRIX_GLM_PF_MLA_WMMA" ? "0" : nullptr;
            };
            require(resolve(glm_engine, glm).tier_notice().find("runs the exact column") != std::string::npos,
                    "an explicit opt-out keeps the exact column");
        }
        // An unqualified row run under --allow-pending is not a qualified lever: the zero-qualified line stays.
        {
            static constexpr std::array<Lever, 1> runnable_rows{
                Lever{.name = "runnable", .env = "STRIX_TEST_RUNNABLE", .option = "", .value = {"0", "1", "", ""},
                      .builtin = "0", .kind = Kind::bit_changing, .ready = {true, false, true, false},
                      .runnable = {true, true, true, true}, .target = "x", .off = "", .source = "gate pending", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
            };
            static constexpr LadderRow candidate_timing{"runnable", "1", Name::fast, Phase::prefill, "fixture", 8, 8, 1, 1, 1.1, 0.01, "test",
                                                          false, {}, {}, "ladder-arm/v4;fixture-exec;runnable=0{v1};candidate=runnable=1{v1};tier=fast"};
            static constexpr Engine unqualified{.tag = "unq-engine", .allow_env = "STRIX_TEST_ALLOW",
                                                .table = runnable_rows, .quality_rows = false, .turbo_version = "u-turbo-v1", .ladder = std::span(&candidate_timing, 1)};
            Inputs pending_in = in;
            pending_in.allow_pending = true;
            const auto unq = resolve(unqualified, pending_in);
            require(unq.entries.front().status == Status::unqualified, "unqualified row applied under allow-pending");
            require(unq.profile_applied(), "the column was applied");
            require(unq.tier_notice() ==
                "unq-engine profile fast: FAST requested, 0 levers qualified on this device; "
                "runs with unqualified or explicit overrides (runnable=1), not the exact column",
                "unqualified row does not suppress the zero-qualified line");
        }
        in.profile = Name::turbo;
        require(resolve(empty, in).tier_notice().find(": TURBO requested, 0 levers") != std::string::npos, "loud TURBO");
        // A qualified TURBO on-the-fly weight pack changes arithmetic even if no speed lever was selected.
        // The receipt must not claim that it runs the native-weight EXACT column.
        auto weighted_engine = empty;
        weighted_engine.weight_caps.source[1] = true; // onfly
        weighted_engine.weight_caps.bits[4] = true;
        in.weights.source = "onfly";
        in.weights.bits = "4";
        const auto weighted = resolve(weighted_engine, in);
        require(weighted.weights.effective == turbo::Source::onfly, "onfly weights admitted");
        require(weighted.tier_notice().find("uses onfly-int4-rtn-g32 weights (not the exact column)") != std::string::npos,
                "no false EXACT equivalence when TURBO changes weights");
    }
    {
        namespace hy = strix::hy4::profile;
        Inputs in;
        vars.clear();
        in.env = env;
        for (const auto regime : {hy::Regime{}, hy::Regime{hy::Device::gfx1151, hy::Topology::one_node, 8192},
                                  hy::Regime{hy::Device::gfx1151, hy::Topology::pair, 8192}}) {
            in.profile = Name::fast;
            const auto fast = hy::resolve(regime, in);
            in.profile = Name::turbo;
            const auto turbo = hy::resolve(regime, in);
            for (const auto& entry : fast->resolution.entries) {
                const auto* selected = turbo->find(entry.lever->name);
                if (entry.lever->name == "decode_q6") {
                    const bool qualified_q6 = regime.device == hy::Device::gfx1151;
                    require(selected != nullptr &&
                                (qualified_q6 ? (selected->value == hy::kTurboDecodeQ6Set && selected->status == Status::set)
                                              : (selected->value == "off" && selected->status == Status::pending)),
                            "Hy4 TURBO decode_q6 promotes only on qualified gfx1151 regimes");
                } else {
                    require(selected != nullptr && selected->value == entry.value, "Hy4 TURBO nests FAST");
                }
            }
            in.allow_pending = true;
            const auto allow_pending = hy::resolve(regime, in);
            const auto* iu4 = allow_pending->find("decode_iu4");
            require(iu4 != nullptr && iu4->status == Status::pending && iu4->value == "off",
                    "Hy4 TURBO IU4 stays off and pending even with --allow-pending");
            in.allow_pending = false;
        }
        {
            hy::Regime tp{hy::Device::gfx1151, hy::Topology::one_node, 8192};
            tp.tensor_split = true;
            in.profile = Name::turbo;
            const auto tp_res = hy::resolve(tp, in);
            const auto* q6 = tp_res->find("decode_q6");
            require(q6 != nullptr && q6->value == hy::kTurboDecodeQ6Set && q6->status == Status::set,
                    "Hy4 TURBO promotes decode_q6 on tensor-parallel ranks");
            const auto* iu4 = tp_res->find("decode_iu4");
            require(iu4 != nullptr && iu4->value == "off" && iu4->status == Status::pending,
                    "Hy4 TURBO still declines decode_iu4 on tensor-parallel ranks");
        }
        require(hy::decode_iu4_pack("/models/hy4.1-flash-int4/") == "/models/hy4.1-flash-int4.decode-iu4.lowbit-pack" &&
                    hy::decode_iu4_pack("/models/hy4.1-flash-int4") == "/models/hy4.1-flash-int4.decode-iu4.lowbit-pack" &&
                    hy::decode_q6_moments("/models/hy4.1-flash-int4/", 3U) ==
                        "/models/hy4.1-flash-int4.decode-q6-calib/fit.L3.moments",
                "Hy4 sidecar path discovery strips trailing directory separators");
        require(hy::decode_iu4_class("blk.12.attn_gate.weight") == "attn_gate" &&
                    hy::decode_iu4_class("blk.3.indexer.attn_q_b.weight") == "indexer.attn_q_b" &&
                    hy::decode_iu4_class("output.weight").empty() && hy::decode_iu4_class("blk.x.attn_gate.weight").empty() &&
                    hy::decode_iu4_class("blk.1.weight").empty(),
                "Hy4 decode_iu4 tensor classes");
        require(hy::set_admits("attn_gate+attn_q_b+indexer.attn_q_b", "attn_q_b") &&
                    hy::set_admits("attn_gate+attn_q_b+indexer.attn_q_b", "indexer.attn_q_b") &&
                    !hy::set_admits("attn_gate+attn_q_b", "attn_q") && !hy::set_admits("", "attn_gate") &&
                    !hy::set_admits("attn_gate", ""),
                "Hy4 decode_iu4 class sets");

        // r89 (#1310): no timing row prices a width inside the window class, so every execution keeps the incumbent 4096
        // (an execution key alone, the 8K band, an explicit head override: the same cell); BASE keeps the serial reference.
        const hy::Regime legacy_key{hy::Device::gfx1151, hy::Topology::one_node, 8192, hy::single_greedy_8k};
        for (const auto tier : {Name::fast, Name::turbo}) {
            in.profile = tier;
            const auto chosen = hy::resolve(legacy_key, in);
            require(chosen->find("prompt_rows")->value == "4096" && chosen->find("head_q8")->value == "1" &&
                        chosen->find("pf_mha")->value == "1",
                    "Hy4 8K greedy rank keeps the incumbent 4096 schedule (no matched timing row)");
            auto other = legacy_key;
            other.execution = {};
            require(hy::resolve(other, in)->find("prompt_rows")->value == "4096", "unpriced Hy4 execution keeps its schedule");
            in.cli = {{"prompt_rows", "2048"}};
            require(hy::resolve(legacy_key, in)->find("prompt_rows")->value == "2048", "Hy4 explicit window width wins");
            in.cli.clear();
        }
        in.profile = Name::standard;
        require(hy::resolve(legacy_key, in)->find("prompt_rows")->value == "0", "Hy4 BASE keeps the serial reference");
        in.profile = Name::turbo;

        constexpr std::pair<const char*, const char*> switches[] = {
            {"pf_a8_producer", "STRIX_HY4_PF_A8_PRODUCER"},
            {"q8_store_epilogue", "STRIX_HY4_Q8_STORE_EPILOGUE"},
            {"pf_store_epilogue", "STRIX_HY4_PF_STORE_EPILOGUE"},
        };
        struct FlagCase {
            const char* raw;
            std::string_view effective;
            Status status;
        };
        constexpr FlagCase cases[] = {
            {nullptr, "1", Status::builtin}, {"", "1", Status::explicit_env},
            {"0", "0", Status::off}, {"1", "1", Status::explicit_env},
            {"off", "1", Status::explicit_env}, {"0legacy", "0", Status::off},
            {"1legacy", "1", Status::explicit_env},
        };
        bool receipts_match = true;
        for (const auto& [lever, key] : switches) {
            for (const auto& test : cases) {
                if (test.raw != nullptr) vars[key] = test.raw;
                const auto resolved = hy::resolve({}, in);
                const auto* entry = resolved->find(lever);
                if (entry == nullptr || entry->value != test.effective || entry->status != test.status ||
                    entry->requested != (test.raw != nullptr ? test.raw : "")) {
                    std::cerr << key << " raw=" << (test.raw != nullptr ? json_string(test.raw) : "<unset>")
                              << " expected " << test.effective << ' ' << status_name(test.status);
                    if (entry != nullptr) std::cerr << ", got " << json_string(entry->value) << ' ' << status_name(entry->status);
                    std::cerr << '\n';
                    receipts_match = false;
                }
                vars.erase(key);
            }
        }
        require(receipts_match, "Hy4 exact switch receipts match the runtime readers");
    }
    std::cout << "common profile/receipt tests passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
