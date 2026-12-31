#include "../apps/qwen_effective_config.hpp"
#include "strix/levers.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/model_description.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <type_traits>

namespace pr = strix::qwen::profile;
namespace dc = strix::decode_cli;
namespace {
static_assert(!std::is_pointer_v<decltype(pr::Resolution{}.find("moe_route_prune"))>,
              "a temporary profile must not lend a pointer to an entry");

unsigned checks = 0, fixtures = 0;
bool emit = false;
using Env = std::map<std::string, std::string>;
void check(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}
pr::Lookup lookup(const Env& env) {
    return [&env](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}
void fixture(std::string_view label, const std::string& value) {
    ++fixtures;
    if (emit) std::cout << fixtures << ' ' << label << ' ' << value << '\n';
}
std::string pairs(const Env& env) {
    auto json = strix::serve::Json::object();
    for (const auto& [key, value] : env) json.set(key, strix::serve::Json(value));
    return json.dump();
}
void profile_fixture(pr::Name profile, const pr::Inputs& input, std::span<const pr::Lever> rows) {
    try {
        const auto resolved = pr::resolve(profile, input, rows);
        auto json = strix::serve::Json::object();
        json.set("resolution", strix::serve::parse_json(resolved.json()));
        auto notices = strix::serve::Json::array();
        for (const auto& notice : resolved.notices()) notices.push(strix::serve::Json(notice));
        json.set("notices", std::move(notices));
        Env exported;
        pr::apply(resolved, [&](const char* key, const char* value) { exported[key] = value; return true; });
        json.set("exports", strix::serve::parse_json(pairs(exported)));
        fixture("profile", json.dump());
        Env inherited;
        for (const auto& row : rows) if (!row.env.empty()) {
            if (const auto* value = pr::environment(input.env, std::string(row.env))) inherited[std::string(row.env)] = value;
            if (const auto* value = pr::environment(input.env, pr::marker_key(row))) inherited[pr::marker_key(row)] = value;
        }
        for (const auto& [key, value] : exported) inherited[key] = value;
        auto restarted_input = input;
        restarted_input.env = lookup(inherited);
        fixture("inherited", pr::resolve(profile, restarted_input, rows).json());
    } catch (const std::exception& error) { fixture("refusal", error.what()); }
}
void product_matrix() {
    for (auto profile : {pr::Name::standard, pr::Name::fast, pr::Name::quality}) for (bool allow : {false, true}) {
        Env env;
        pr::Inputs input{{}, lookup(env), allow};
        profile_fixture(profile, input, pr::levers());
        for (const auto& row : pr::levers()) {
            for (auto value : {row.off, row.builtin, std::string_view{}, row.value[1]}) {
                env.clear(); input.cli.clear();
                if (!row.env.empty()) {
                    env[std::string(row.env)] = value;
                    profile_fixture(profile, input, pr::levers());
                }
                input.cli = {{std::string(row.name), std::string(value)}};
                profile_fixture(profile, input, pr::levers());
            }
        }
        env.clear(); input.cli.clear(); env["STRIX_QWEN_PROFILE_ALLOW_PENDING"] = "1";
        profile_fixture(profile, input, pr::levers());
    }
}
void admission_matrix() {
    // Exercise the shared decision through Qwen, including its skipped empty
    // columns, builtin classification, native exports and inherited markers.
    for (bool ready : {false,true}) for (bool runnable : {false,true})
    for (bool provisional : {false,true}) for (bool allow : {false,true})
    for (bool native : {false,true}) for (auto wanted : {"", "0", "1"}) {
        pr::Lever row{.name="candidate", .env="STRIX_TEST_CANDIDATE", .option="--candidate",
            .value={wanted,wanted,wanted}, .builtin="0", .kind=pr::Kind::bit_changing,
            .ready={ready,ready,ready}, .runnable={runnable,runnable,runnable},
            .target="declared target", .off="0", .source="host fixture", .native_option=native,
            .provisional={provisional,provisional,provisional}};
        const auto rows = std::span<const pr::Lever>(&row, 1);
        for (auto profile : {pr::Name::standard,pr::Name::fast,pr::Name::quality}) {
            Env env;
            pr::Inputs input{{},lookup(env),allow};
            const auto r = pr::resolve(profile,input,rows);
            if (!*wanted) check(r.entries.empty(), "empty columns are skipped");
            else {
                const auto status = !ready && !((provisional || allow) && runnable) ? pr::Status::pending :
                    provisional ? pr::Status::provisional : !ready ? pr::Status::unqualified :
                    std::string_view(wanted)=="0" ? pr::Status::builtin : pr::Status::set;
                check(r.entries.size()==1 && r.entries[0].status==status, "Qwen column admission unchanged");
                check(r.entries[0].value==(status==pr::Status::pending ? "0" : wanted), "pending retains builtin");
            }
            profile_fixture(profile,input,rows);
            env[std::string(row.env)]="0";
            check(pr::resolve(profile,input,rows).entries[0].status==pr::Status::off, "each OFF beats profile");
            profile_fixture(profile,input,rows);
            env[std::string(row.env)]="1";
            input.cli={{"candidate","0"}};
            const auto cli=pr::resolve(profile,input,rows);
            check(cli.entries[0].status==pr::Status::off && cli.entries[0].cli_override, "CLI OFF beats environment");
            profile_fixture(profile,input,rows);
            input.cli.clear(); env.clear();
            env[std::string(row.env)]=wanted;
            for (auto status : {pr::Status::set,pr::Status::unqualified,pr::Status::provisional}) {
                env[pr::marker_key(row)]=pr::marker(profile,status,wanted);
                profile_fixture(profile,input,rows);
            }
            // Route admission may decline a proposal after resolution. Withdrawal
            // must remove only a matching owned export, with unchanged reason JSON.
            auto declined=r;
            if (!declined.entries.empty()) {
                auto& entry=declined.entries[0]; entry.status=pr::Status::pending;
                entry.value="0"; entry.target="declared target"; entry.reason="route fixture refusal";
                env[std::string(row.env)]="1";
                env[pr::marker_key(row)]=pr::marker(profile,pr::Status::provisional,"1");
                pr::withdraw_declined(declined,lookup(env),[&](const char* key) { env.erase(key); return true; });
                check(env.empty(), "declined owned proposal withdrawn");
                fixture("declined",declined.json()+" "+pairs(env));
            }
        }
    }
}
dc::Options options(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    return dc::parse_options(static_cast<int>(argv.size()),argv.data(),true);
}
void q8_layout_startup() {
    using strix::q8_decode::Layout;
    const auto native = options({"decode", "weights.gguf", "1", "--profile", "exact", "--no-mtp"});
    const auto packed = options({"decode", "weights.gguf", "1", "--profile", "exact", "--no-mtp",
        "--residency", "copy", "--q8-decode-layout=planes4"});
    check(pr::q8_layout(native.product_profile) == Layout::native &&
        pr::q8_layout(packed.product_profile) == Layout::planes4, "Q8 layout defaults to native and is selectable from the CLI");
    auto http_inputs = packed.product_profile_inputs;
    http_inputs.regime = strix::profile::startup_prefill_regime("gfx1151");
    const auto http = pr::resolve_requested(packed.product_profile_requested, http_inputs);
    check(pr::q8_layout(http) == Layout::planes4, "Q8 layout resolves the same way at HTTP startup");
    const auto replay = dc::effective_prefill_argv(packed);
    check(std::find(replay.begin(), replay.end(), "--q8-decode-layout") != replay.end(), "effective command replays Q8 residency policy");
}
void defaults_matrix() {
    const auto saved=strix::qpf2k::baseline;
    for (bool base : {false,true}) for (auto allowed : {~0U,strix::qpf2k::startup_items}) {
        strix::qpf2k::baseline=base;
        const auto capture=[&](Env env) {
            const auto original=env;
            const auto injected=strix::qpf2k::initialize(lookup(env),[&](const char* key,const char* value) {
                env[key]=value; return true;
            },allowed);
            if (base || original.contains("STRIX_BASELINE") || original.contains("STRIX_QPF2K_DEFAULTS"))
                check(injected==0 && env==original,"baseline/master exports nothing");
            for (const auto& row : strix::qpf2k::defaults) if (original.contains(row.name))
                check(env.at(row.name)==original.at(row.name) && !(injected & strix::qpf2k::bit(row.item)),
                    "explicit OFF/empty/default retains value and provenance");
            fixture("defaults",std::to_string(injected)+" "+pairs(env));
        };
        capture({}); capture({{"STRIX_BASELINE","1"}}); capture({{"STRIX_QPF2K_DEFAULTS","0"}});
        for (const auto& row : strix::qpf2k::defaults) for (auto value : {"0",""}) capture({{row.name,value}});
    }
    strix::qpf2k::baseline=saved;
}
// Registered native controls (decode numerical recipe, GSQ pack, MoE prefill schedules, dense packs) and the TURBO
// candidates without a speed row change no resolved value: every tier, with or without --allow-pending, runs the
// builtin until a ladder row shows the TURBO cell faster than FAST in the regime.
void registered_controls_resolve_builtin() {
    const char* registered[] = {"decode_numerical_profile", "gsq_expert_pack", "moe_small", "moe_tile64",
        "moe_direct_b", "moe_tiers", "moe_down_lds_epi", "moe_route_ctrl", "gsq_prefill_f16", "dense_q6p_pack",
        "dense_trellis_pack"};
    for (const char* key : registered) {
        const pr::Lever* row = nullptr;
        for (const auto& lever : pr::levers()) if (lever.name == key) row = &lever;
        check(row != nullptr, "registered control has a profile row");
        check(row->value[0].empty() && row->value[1].empty(), "registered control sets no exact or fast cell");
    }
    for (const bool allow : {false, true}) {
        Env env;
        if (allow) env["STRIX_QWEN_PROFILE_ALLOW_PENDING"] = "1";
        for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::turbo}) {
            pr::Inputs input{{}, lookup(env), false};
            input.regime = {strix::profile::Phase::prefill, 8192, 1, "gfx1151"};
            const auto r = pr::resolve(tier, input);
            for (const char* key : registered) {
                const auto* entry = r.find(key);
                check(!entry || !strix::profile::applied(entry->status) || entry->value == entry->lever->builtin,
                    "a registered control without a speed row keeps its builtin");
            }
            check(tier == pr::Name::turbo || !r.find("moe_route_prune"), "exact and fast have no automatic prune entry");
        }
        pr::Inputs input{{}, lookup(env), false};
        const auto pending = [](const pr::Resolution& resolution) {
            const auto* prune = resolution.find("moe_route_prune");
            check(prune != nullptr, "TURBO must report the cap9 candidate");
            check(prune->status == pr::Status::pending && prune->value == "off",
                  "TURBO cap9 stays pending without a receipt for its composition");
        };
        for (const std::uint64_t context : {0U, 2048U, 4096U, 8192U, 8193U, 32767U, 32768U, 65536U}) {
            input.regime = {strix::profile::Phase::prefill, context, 1, "gfx1151"};
            const auto resolution = pr::resolve(pr::Name::turbo, input);
            pending(resolution);
        }
        input.regime = {strix::profile::Phase::prefill, 8192, 1, "sm_120"};
        const auto outside_device = pr::resolve(pr::Name::turbo, input);
        pending(outside_device);
    }
    const pr::Lever* recipe = nullptr;
    for (const auto& lever : pr::levers()) if (lever.name == "decode_numerical_profile") recipe = &lever;
    check(recipe && recipe->value[3].empty() && strix::parse_decode_numerical_profile(recipe->builtin).has_value(),
          "the decode recipe row is explicit-only and its builtin names a parsed recipe");
    // An explicit recipe resolves as set on the command line (the option parser records it in the resolution).
    constexpr const char* a8 = "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup-v1";
    check(strix::parse_decode_numerical_profile(a8).has_value(), "the explicit recipe parses");
    pr::Inputs explicit_input{{{"decode_numerical_profile", a8}}, {}, false};
    const auto r = pr::resolve(pr::Name::fast, explicit_input);
    check(r.find("decode_numerical_profile")->status == pr::Status::explicit_cli, "an explicit recipe stays explicit");
    bool exact_refused = false;
    try { (void)pr::resolve(pr::Name::standard, explicit_input); } catch (const std::invalid_argument&) { exact_refused = true; }
    check(exact_refused, "EXACT refuses the bit-changing explicit recipe");
}
void pending_weights_inspection() {
    const auto o = options({"decoder", "model.gguf", "1", "--profile", "turbo", "--turbo-weights", "converted",
                            "--print-effective-config"});
    const auto c = dc::resolve_effective_config({o, {}}, strix::ModelContract::qwen38_flash_next(), {}, {}, "", {}, {});
    const auto text = dc::effective_config_json(c);
    // The HIP build loads converted packs; a request without its pack is refused and serialized as such.
    check(text.find("converted") != std::string::npos && text.find("--turbo-weights-pack") != std::string::npos,
          "inspection must serialize the refused weight request");
    bool refused = false;
    bool exported = false;
    try { pr::apply(c.options.product_profile, [&](const char*, const char*) { exported = true; return true; }); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused && !exported, "execution must refuse pending weights before exporting");
}
void route_prune_startup_binding() {
    constexpr auto key = "STRIX_QPF2K_MOE_ROUTE_PRUNE";
    const char* before = std::getenv(key);
    const auto saved = before ? std::optional<std::string>(before) : std::nullopt;
    check(pr::erase_environment(key), "clear prune before memory planning");
    (void)strix::moe_core::route_prune_active_tag(true);
    const auto exact_identity = strix::prefill_identity_hash(0U, 0U, 0U);
    const strix::NumericalProfilePair exact_pair{};
    const auto exact_arithmetic = strix::numerical_profile_pair_identity(exact_pair);
    check(strix::prefill_arithmetic_identity(exact_pair, 0U, false, 0U, 0U) == exact_arithmetic,
          "unpruned exact arithmetic preserves its identity");
    check(strix::moe_core::route_prune_active_tag().empty(), "early planning sees pruning off");
    check(pr::export_environment(key, "cap9"), "export admitted pruning after planning");
    check(strix::moe_core::route_prune_active_tag(true) == "cap9" &&
        strix::moe_core::route_prune_active().active(), "execution sees the admitted cap9");
    check(strix::prefill_identity_hash(0U, 0U, 0U) != exact_identity, "pruning is in the arithmetic identity");
    check(strix::prefill_arithmetic_identity(exact_pair, 0U, false, 0U, 0U) != exact_arithmetic,
          "pruning also enters the identity of a non-fast profile");
    check(pr::erase_environment(key), "withdraw incompatible inherited pruning");
    check(strix::moe_core::route_prune_active_tag(true).empty() &&
        !strix::moe_core::route_prune_active().active(), "execution sees the withdrawn cap9");
    check(strix::prefill_identity_hash(0U, 0U, 0U) == exact_identity, "withdrawal restores the unpruned identity");
    if (saved) check(pr::export_environment(key, saved->c_str()), "restore prune environment");
    (void)strix::moe_core::route_prune_active_tag(true);
}

void prefill_startup_binding() {
    const auto options = strix::resolve_prefill_options([](const char* key) -> const char* {
        if (std::string_view(key) == "STRIX_PREFILL_EXACT_FP16") return "10";
        if (std::string_view(key) == "STRIX_PREFILL_HC_OUTPUT_WMMA") return "01";
        return nullptr;
    });
    check(options == strix::kPrefillOptionsReady, "flag matching requires a whole 0 or 1");
    const auto original_budget = strix::qsa_prefill_budget_active();
    strix::set_prefill_identity_override(false, 0U, 1536U);
    check(strix::qsa_prefill_budget_active() == 1536U &&
              strix::prefill_identity_name(0U).find("+qsab1536") != std::string::npos,
          "startup binding replaces an early budget read with the final resolved value");
    strix::set_prefill_identity_override(false, 0U, original_budget);
}

void config_matrix() {
    for (auto profile : {"default","fast","quality"}) for (bool allow : {false,true}) for (bool base : {false,true}) {
        std::vector<std::string> args{"decoder","model.gguf","1","--profile",profile};
        if (allow) args.push_back("--allow-pending");
        if (base) args.push_back("--baseline");
        const auto o=options(args);
        const auto capture=[&](const Env& env) {
            const auto c=dc::resolve_effective_config({o,env},strix::ModelContract::qwen38_flash_next(),{},{},"",{},{});
            fixture("config",dc::effective_config_json(c));
            fixture("effective-argv",[&] {
                auto a=strix::serve::Json::array();
                for (const auto& value : dc::effective_prefill_argv(c.options)) a.push(strix::serve::Json(value));
                return a.dump();
            }());
        };
        capture({});
        capture({{"STRIX_BASELINE","1"}});
        capture({{"STRIX_QPF2K_DEFAULTS","0"}});
        // The actual defaults initializer has parent-mask and baseline admission;
        // compare its exports/provenance independently for every OFF row.
        for (const auto& row : strix::qpf2k::defaults) {
            Env env{{row.name,"0"}};
            capture(env);
            const auto injected=strix::qpf2k::initialize(lookup(env),[&](const char* key,const char* value) {
                env[key]=value; return true;
            });
            fixture("qpf2k",std::to_string(injected)+" "+pairs(env));
        }
    }
    for (const auto& args : std::vector<std::vector<std::string>>{
            {"--profile"},{"--profile","turbbo"},{"--profile","fast","--profile=default"},
            {"--output-head-profile","fp16-output-head"}}) {
        auto argv=std::vector<std::string>{"decoder","model.gguf","1"}; argv.insert(argv.end(),args.begin(),args.end());
        try { (void)options(argv); check(false,"invalid CLI must refuse"); }
        catch (const std::invalid_argument& e) { fixture("parser-refusal",e.what()); }
    }
}
std::uint64_t legacy_hash(std::string_view s) {
    std::uint64_t h=14695981039346656037ULL;
    for (char c : s) { h^=static_cast<unsigned char>(c); h*=1099511628211ULL; }
    return h;
}
void identities() {
    for (unsigned i=0;i<=static_cast<unsigned>(strix::DecodeNumericalProfile::dense_trellis_g1_fp32_v1);++i) {
        const auto p=static_cast<strix::DecodeNumericalProfile>(i);
        check(strix::numerical_profile_identity(p)==legacy_hash(strix::numerical_profile_name(p)),"historical profile name hash");
        for (unsigned j=0;j<=static_cast<unsigned>(strix::DecodeNumericalProfile::dense_trellis_g1_fp32_v1);++j)
        for (unsigned components=0;components<=strix::kFastPrefillKnown;++components) {
            const strix::NumericalProfilePair pair{p,static_cast<strix::DecodeNumericalProfile>(j),components};
            fixture("pair-hash",std::to_string(strix::numerical_profile_pair_identity(pair)));
        }
    }
    for (unsigned mask=0;mask<strix::kPrefillGdnChunkRev3;++mask) {
        check(strix::prefill_identity_hash(mask)==legacy_hash(strix::prefill_identity_name(mask)),"historical prefill name hash");
        for (std::uint64_t seed : {UINT64_C(0),UINT64_C(1),UINT64_C(0xcbf29ce484222325),UINT64_C(0xffffffffffffffff)})
            fixture("bind-hash",std::to_string(strix::bind_prefill_option_identity(seed,mask)));
    }
}
#ifndef STRIX_STEP1_ORIGINAL
void common_adapters() {
    static_assert(std::is_same_v<pr::Name,strix::profile::Name> && std::is_same_v<pr::Lever,strix::profile::Lever> &&
        std::is_same_v<pr::Entry,strix::profile::Entry> && std::is_base_of_v<strix::profile::DefaultItem,strix::qpf2k::Default>);
    for (const auto& row : strix::qpf2k::defaults) for (bool base : {false,true}) {
        Env env; const auto get=lookup(env);
        const auto on=strix::profile::resolve_default(row,base,get);
        check(on.value==(base ? row.off : row.on),"common default/baseline for every row");
        env[row.env]="";
        check(strix::profile::resolve_default(row,base,get).source==strix::profile::DefaultSource::env &&
            strix::profile::resolve_default(row,base,get).value.empty(),"explicit empty environment retained");
        check(strix::profile::resolve_default(row,base,get,"cli").value=="cli","common CLI beats empty env");
    }
    const auto o=options({"decoder","model.gguf","1","--profile","fast"});
    const auto c=dc::initialize_prefill_config({o,{}});
    const auto r=dc::host_receipt(c);
    check(r.engine=="qwen" && r.identity.arithmetic_contract.find("decode=exact-v5")!=std::string::npos,
        "host receipt records resolved numerical contract");
    check(r.identity.model_sha256.empty() && r.identity.pack_hash.empty() && r.identity.table_hash.empty() &&
        r.identity.state_format.empty() && r.identity.prefill_lineage.empty() && r.identity.reduction_plan.empty() &&
        r.implementation.empty() && r.build.empty() && r.kernel.empty() && r.device.empty() && r.topology.empty() && r.digests.empty(),
        "unknown execution and asset identities remain empty");
    const auto lineage=dc::host_receipt(c,"observed-lineage");
    check(lineage.identity.prefill_lineage=="observed-lineage" && lineage.identity.arithmetic_contract==r.identity.arithmetic_contract &&
        lineage.identity.id()!=r.identity.id(),"lineage is independent of arithmetic contract");
    check(r.witness()=="strix-engine-witness "+r.json()+"\n","canonical witness prefix");
    check(c.options.product_profile.json().find("\"engine\"")==std::string::npos,"legacy JSON has no engine tag");
}
#endif
// EXACT is bitwise the reference: no bit-changing prefill lever resolves to a non-off value in the default (exact) or
// quality column, whatever the regime, while FAST and TURBO keep the FP16 WMMA prefill route and the HC output WMMA
// (their cells leave the incumbent route on). The off value is the reference identity (dense-a8 prefill, serial HC out).
void exact_resolves_no_bit_changing_prefill_lever() {
    const Env env;
    for (const std::uint64_t context : {0U, 2048U, 8192U, 32768U, 262144U}) {
        for (const bool allow : {false, true}) {
            pr::Inputs input{{}, lookup(env), allow};
            input.regime = {strix::profile::Phase::prefill, context, 1, "gfx1151"};
            for (const auto tier : {pr::Name::standard, pr::Name::quality}) {
                const auto r = pr::resolve(tier, input);
                for (const char* key : {"prefill_f16wmma", "hc_output_wmma"}) {
                    const auto* entry = r.find(key);
                    check(entry && entry->status == pr::Status::set && entry->value == entry->lever->off,
                          "EXACT resolves the reference value of the FP16 WMMA prefill rows");
                }
                for (const auto& entry : r.entries)
                    check(entry.lever->kind != strix::profile::Kind::bit_changing || !strix::profile::applied(entry.status) ||
                              entry.value == entry.lever->off,
                          "no bit-changing lever is applied in EXACT");
            }
            for (const auto tier : {pr::Name::fast, pr::Name::turbo}) {
                const auto r = pr::resolve(tier, input);
                for (const char* key : {"prefill_f16wmma", "hc_output_wmma"}) {
                    const auto* entry = r.find(key);
                    check(!entry || entry->value != entry->lever->off, "FAST and TURBO keep the FP16 WMMA prefill rows");
                }
            }
        }
    }
    // The shared route reader sees the same resolution: only the exact tier turns the automatic FP16 arithmetic off.
    for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::turbo}) {
        dc::Options options;
        const Env empty;
        pr::Inputs input{{}, lookup(empty), false};
        input.regime = {strix::profile::Phase::prefill, 8192, 1, "gfx1151"};
        options.product_profile = pr::resolve(tier, input);
        check(dc::product_profile_prefill_f16_off(options) == (tier == pr::Name::standard),
              "the route reads the prefill_f16wmma row: off in EXACT only");
    }
}
// No --profile = the model preset: the tier presets.default of the model data names, admitted as `strix run` admits it
// (the launcher passes --profile <tier> with the preset marker), at every context and with or without --allow-pending.
std::string cells(const pr::Resolution& r) {
    std::string out;
    for (const auto& entry : r.entries)
        out += std::string(entry.lever->name) + "=" + entry.value + ":" + std::string(pr::status_name(entry.status)) + ";";
    return out;
}
void prefill_storage_and_append_switches() {
    for (const auto* key : {"qsa_compact_inputs", "qsa_norm_append", "gdn_prefill_bf16_workspace"}) {
        Env env;
        dc::Options cli;
        cli.product_profile_inputs.env = lookup(env);
        cli.product_profile_inputs.allow_pending = true;
        auto server = cli;
        server.http_serve = true;
        for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::turbo, pr::Name::quality}) {
            cli.product_profile_requested = server.product_profile_requested = tier;
            const auto baseline = dc::resolve_request_product_profile(cli, 8192);
            const auto* row = baseline.find(key);
            const bool engine_default = std::string_view(key) != "gdn_prefill_bf16_workspace";
            if (engine_default)
                check(row == nullptr, "bit-identical QSA prefill switches keep the engine default (on) without a profile row");
            else
                check(row && row->value == "0" && row->status == pr::Status::builtin,
                      "unverified prefill switches keep the incumbent in every tier");
            for (const auto* value : {"0", "1"}) {
                env[std::string_view(key) == "qsa_compact_inputs" ? "STRIX_QPF2K_COMPACT_INPUTS" :
                    std::string_view(key) == "qsa_norm_append" ? "STRIX_QSA_NORM_APPEND" : "STRIX_GDN_PREFILL_BF16_WORKSPACE"] = value;
                const auto resolved_cli = dc::resolve_request_product_profile(cli, 8192);
                const auto resolved_server = dc::resolve_request_product_profile(server, 8192);
                const auto* a = resolved_cli.find(key);
                const auto* b = resolved_server.find(key);
                const auto status = *value == '0' ? pr::Status::off : pr::Status::explicit_env;
                check(a && b && a->value == value && b->value == value && a->status == status && b->status == status,
                      "CLI and HTTP keep the same explicit prefill switch");
            }
            env.clear();
        }
    }
}

void qsa_prefill_candidates() {
    const Env env{{"STRIX_PREFILL_INDEX_SCORE_WMMA", "2"}, {"STRIX_PREFILL_QSA_ATTEND_TR8", "1"},
        {"STRIX_QSA_POOL_PACKED", "1"}, {"STRIX_QWEN_PROFILE_ALLOW_PENDING", "1"}};
    const auto score = strix::prefill_option_bit(strix::PrefillOption::index_score_wmma);
    const auto tr8 = strix::prefill_option_bit(strix::PrefillOption::qsa_attend_tr8);
    const auto candidate = score | strix::kPrefillIndexScoreTall | tr8;
    for (const auto* tier : {"fast", "turbo"}) {
        auto cli = options({"decoder", "model.gguf", "1", "--profile", tier, "--no-mtp"});
        auto server = cli;
        server.http_serve = true;
        {
            // TR=8 is a candidate with its gates pending: outside the shared pending admission it is refused.
            auto unpended = env;
            unpended.erase("STRIX_QWEN_PROFILE_ALLOW_PENDING");
            bool tr8_refused = false;
            try { (void)dc::initialize_prefill_config({cli, unpended}); }
            catch (const std::invalid_argument&) { tr8_refused = true; }
            check(tr8_refused, "TR=8 attend runs only under the shared pending admission");
        }
        const auto a = dc::initialize_prefill_config({cli, env});
        const auto b = dc::initialize_prefill_config({server, env});
        check((a.prefill_option_mask & candidate) == candidate && a.prefill_option_mask == b.prefill_option_mask,
            "CLI and HTTP bind the same explicit tall score and TR=8 values");
        check(strix::prefill_identity_hash(a.prefill_option_mask, 0U, 0U) ==
            strix::prefill_identity_hash(b.prefill_option_mask, 0U, 0U), "CLI and HTTP share the candidate identity");
        check(!(dc::initialize_prefill_config({cli, {}}).prefill_option_mask & (strix::kPrefillIndexScoreTall | tr8)),
            "incumbent tier keeps the new QSA variants off");
        cli.prefill_disabled = strix::parse_prefill_option_list("index_score_wmma,qsa_attend_tr8");
        check(!(dc::initialize_prefill_config({cli, env}).prefill_option_mask & candidate),
            "individual disables clear the options and tall discriminator");
    }
    const auto exact = options({"decoder", "model.gguf", "1", "--profile", "exact", "--no-mtp"});
    bool refused = false;
    try { (void)dc::initialize_prefill_config({exact, env}); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused, "EXACT refuses both new QSA candidates");
}

void implicit_preset_is_the_model_preset() {
    const Env env;
    for (const auto& model : strix::qwen::kGeometries) {
        const auto expected = model.name == strix::qwen::kQwen4_35b.name ? pr::Name::standard : pr::Name::turbo;
        for (const auto blocks : {model.layers, model.layers + 1U}) {
            const auto tier = pr::implicit_tier(model.architecture, model.hidden, blocks);
            check(tier == expected, "native HIP implicit tier follows the target with or without a draft block");
            pr::Inputs target;
            target.env = lookup(env);
            target.preset = true;
            const auto native = pr::resolve_requested(tier, target);
            check(native.fingerprint() == pr::resolve(expected, target).fingerprint() &&
                  native.json().find(expected == pr::Name::standard ? "\"arithmetic_base\":\"exact\""
                                                                   : "\"arithmetic_base\":\"turbo\"") != std::string::npos,
                  "native fingerprint and receipt agree with the launcher base");
        }
    }
    check(pr::implicit_tier("", 0, 0) == pr::kImplicit, "unidentified target retains its native fallback");
    const auto description = strix::model_description::load(std::string(STRIX_SOURCE_DIR) + "/models/qwen3.8-flash-next.toml");
    const auto* declared = description.find("presets.default");
    const auto* word = declared ? std::get_if<std::string>(&declared->data) : nullptr;
    check(word && *word == pr::name(pr::kImplicit), "kImplicit is the tier models/qwen3.8-flash-next.toml presets.default names");
    for (const std::uint64_t context : {0U, 2048U, 8192U, 8193U, 32768U, 262144U}) {
        for (const bool allow : {false, true}) {
            pr::Inputs input{{}, lookup(env), allow};
            input.regime = {strix::profile::Phase::prefill, context, 1, "gfx1151"};
            input.max_prompt_tokens = context;
            input.regimes = pr::fast_regimes;
            const auto implicit = pr::resolve_requested(std::nullopt, input);
            std::string previous;
            if (const char* prior = strix::profile::environment({}, strix::profile::kPresetEnv)) previous = prior;
            check(strix::profile::export_environment(strix::profile::kPresetEnv, "1"), "set the preset marker");
            const auto launcher = pr::resolve(pr::kImplicit, input);
            check(strix::profile::export_environment(strix::profile::kPresetEnv, previous.c_str()), "restore the preset marker");
            check(implicit.profile == pr::Name::turbo && cells(implicit) == cells(launcher),
                  "no --profile resolves the cells of `strix run` without --profile (TURBO, preset admission)");
            check(cells(pr::resolve_requested(pr::Name::fast, input)) == cells(pr::resolve(pr::Name::fast, input)) &&
                      cells(pr::resolve_requested(pr::Name::standard, input)) == cells(pr::resolve(pr::Name::standard, input)),
                  "a named --profile resolves as named");
            // The previous default arithmetic of the FP16 WMMA prefill rows (their builtin value) stays the default.
            for (const char* key : {"prefill_f16wmma", "hc_output_wmma"}) {
                const auto* entry = implicit.find(key);
                check(entry && entry->value == entry->lever->builtin,
                      "no --profile keeps the FP16 WMMA prefill rows at their builtin value");
            }
            // Provisional cells (outside the FAST bundle's qualified prompts) wait for --allow-pending, as under the preset.
            for (const auto& entry : implicit.entries)
                check(entry.status != pr::Status::provisional || allow, "no --profile applies no provisional cell by itself");
        }
    }
    dc::Options options;
    pr::Inputs input{{}, lookup(env), false};
    input.regime = {strix::profile::Phase::prefill, 32768, 1, "gfx1151"};
    options.product_profile = pr::resolve_requested(std::nullopt, input);
    check(!dc::product_profile_prefill_f16_off(options), "no --profile runs the FP16 WMMA prefill route");
}
// Every explicit value of every row x every tier (iterated from the table): a bit-changing value other than the tier's
// reference is refused under EXACT and quality with or without pending admission; under FAST / TURBO a value outside
// the builtin, `off` and the admitted tier cell runs only under pending admission. Both explicit spellings (CLI pair
// and environment) reach the same verdict.
bool refuses(pr::Name tier, const pr::Inputs& input) {
    try { (void)pr::resolve(tier, input); } catch (const std::invalid_argument&) { return true; }
    return false;
}
void explicit_admission_matrix() {
    unsigned exact_refused = 0, pending_refused = 0, admitted = 0;
    for (const auto& row : pr::levers()) {
        if (row.env.empty() && row.option.empty()) continue;  // no explicit entry point
        std::vector<std::string_view> values{row.builtin, row.off};
        for (const auto cell : row.value) values.push_back(cell);
        for (const auto& id : row.identity) values.push_back(id.value);
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        const bool any_runnable = std::any_of(row.runnable.begin(), row.runnable.end(), [](bool r) { return r; });
        for (const auto value : values) {
            if (value.empty()) continue;
            const bool off = value == row.off;
            for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::quality, pr::Name::turbo}) {
                const auto column = strix::profile::value_column(row, tier);
                const auto cell = row.value[column];
                const bool unbuilt = !off && value != row.builtin && !any_runnable;
                const bool bits = row.kind == pr::Kind::bit_changing && !off;
                const bool exact_ref = value == (cell.empty() ? row.builtin : cell) ||
                    strix::profile::bit_class_member(row.exact_reference, value);
                const bool changes_exact = bits && strix::profile::exact_class(tier) && !exact_ref;
                const bool candidate = bits && !strix::profile::exact_class(tier) && !row.native_option &&
                    value != row.builtin && !(value == cell && (row.ready[column] || row.provisional[column]));
                for (const bool allow : {false, true}) {
                    const bool expect_refusal = unbuilt || changes_exact || (candidate && !allow);
                    Env env;
                    pr::Inputs input{{}, lookup(env), allow};
                    input.cli = {{std::string(row.name), std::string(value)}};
                    const bool cli = refuses(tier, input);
                    input.cli.clear();
                    bool from_env = cli;
                    if (!row.env.empty()) {
                        env[std::string(row.env)] = std::string(value);
                        from_env = refuses(tier, input);
                    }
                    if (cli != expect_refusal || from_env != expect_refusal)
                        throw std::runtime_error("explicit admission: " + std::string(row.name) + "=" + std::string(value) +
                            " under " + pr::name(tier) + (allow ? " with" : " without") + " pending admission");
                    ++checks;
                    if (unbuilt) continue;
                    exact_refused += changes_exact ? 1U : 0U;
                    pending_refused += candidate && !allow ? 1U : 0U;
                    admitted += expect_refusal ? 0U : 1U;
                }
            }
        }
    }
    check(exact_refused > 0 && pending_refused > 0 && admitted > 0, "the matrix exercises every verdict");
    // The named review cases: a lossy recipe under EXACT, FAST index projections and the tall pooled score.
    const auto row_named = [](std::string_view wanted) -> const pr::Lever& {
        for (const auto& row : pr::levers()) if (row.name == wanted) return row;
        throw std::runtime_error("missing row");
    };
    using strix::profile::ExplicitAdmission;
    check(strix::profile::explicit_admission(row_named("decode_numerical_profile"), pr::Name::standard, "q51-a8-down-v1",
              true) == ExplicitAdmission::exact_refused, "EXACT refuses q51-a8-down-v1");
    check(strix::profile::explicit_admission(row_named("index_proj_wmma"), pr::Name::fast, "1", false) ==
              ExplicitAdmission::needs_pending, "FAST index projections need pending admission");
    check(strix::profile::explicit_admission(row_named("index_score_wmma"), pr::Name::turbo, "2", true) ==
              ExplicitAdmission::needs_pending, "the tall pooled score needs pending admission");
    check(strix::profile::explicit_admission(row_named("hc_output_wmma"), pr::Name::standard, "1", true) ==
              ExplicitAdmission::admitted, "the route-gated READY hc_output_wmma keeps its behaviour");
}
// Class sweep of the explicit lossy switches no profile column selects (the alternate integer LM head in all three
// modes, the H32 prompt MoE images and the W4A4 / fused expert body), through the one shared admission
// (explicit_admission): every tier x every value x pending admission. EXACT / quality refuse each lossy value with or
// without pending admission; FAST / TURBO run it only under pending admission; the reference spellings run everywhere.
// A completeness check ties every lossy environment switch of the resolver (the prefill candidate registry, the union
// cap, the decode and indexer drafts) to a bit-changing profile row, so none of them can bypass the admission.
void lossy_switch_class_sweep() {
    const auto refused_by = [](auto&& admit) {
        try { admit(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    unsigned exact_refusals = 0, pending_refusals = 0;
    for (const auto* tier : {"exact", "quality", "fast", "turbo"}) {
        const bool exact = std::string_view(tier) == "exact" || std::string_view(tier) == "quality";
        for (const bool allow : {false, true}) {
            // Integer LM head: none, a8-iu8, a4-iu8, a4-iu4 (CLI and server options share the validator).
            for (const auto mode : {strix::DecodeIntegerHead::none, strix::DecodeIntegerHead::a8_iu8,
                                    strix::DecodeIntegerHead::a4_iu8, strix::DecodeIntegerHead::a4_iu4}) {
                auto cli = options({"decoder", "model.gguf", "1", "--profile", tier, "--no-mtp"});
                cli.product_profile_inputs.allow_pending = allow;
                cli.execution.integer_head = mode;
                auto server = cli;
                server.http_serve = true;
                for (const auto* entry : {&cli, &server}) {
                    const bool refused = refused_by([&] { dc::require_numerical_recipe_tier(*entry, true); });
                    const bool lossy = mode != strix::DecodeIntegerHead::none;
                    if (refused != (lossy && (exact || !allow)))
                        throw std::runtime_error(std::string("integer LM head ") + dc::integer_head_word(mode) + " under " + tier +
                                                 (allow ? " with" : " without") + " pending admission");
                    ++checks;
                    exact_refusals += refused && exact ? 1U : 0U;
                    pending_refusals += refused && !exact ? 1U : 0U;
                }
            }
            // H32 images and the expert body, as the process or the server request carries them.
            struct Case { const char* h32; const char* gemm; bool lossy; };
            for (const auto& c : {Case{nullptr, nullptr, false}, Case{"0", "table", false}, Case{nullptr, "incumbent", false},
                                  Case{"1", nullptr, true}, Case{nullptr, "w4a4", true}, Case{nullptr, "fused", true},
                                  Case{"1", "w4a4", true}}) {
                auto cli = options({"decoder", "model.gguf", "1", "--profile", tier, "--no-mtp"});
                auto server = cli;
                server.http_serve = true;
                for (const auto* entry : {&cli, &server}) {
                    const bool refused = refused_by([&] { dc::require_prompt_moe_switch_tier(*entry, c.h32, c.gemm, allow); });
                    if (refused != (c.lossy && (exact || !allow)))
                        throw std::runtime_error(std::string("prompt MoE switch ") + (c.h32 ? "H32=1 " : "") + (c.gemm ? c.gemm : "") +
                                                 " under " + tier + (allow ? " with" : " without") + " pending admission");
                    ++checks;
                    exact_refusals += refused && exact ? 1U : 0U;
                    pending_refusals += refused && !exact ? 1U : 0U;
                }
            }
        }
    }
    check(exact_refusals > 0 && pending_refusals > 0, "the sweep exercises both refusals");
    // The startup entry (server request environment) judges the same switches before any route resolves them.
    for (const auto* tier : {"exact", "fast", "turbo"})
        for (const char* key : {"STRIX_MOE_H32_IMAGE", "STRIX_MOE_EXPERT_GEMM"}) {
            auto server = options({"decoder", "model.gguf", "1", "--profile", tier, "--no-mtp"});
            server.http_serve = true;
            const std::string value = std::string_view(key) == "STRIX_MOE_H32_IMAGE" ? "1" : "w4a4";
            const bool exact = std::string_view(tier) == "exact";
            const auto env_find = [&](const Env& e, const char* k) { auto it = e.find(k); return it == e.end() ? nullptr : it->second.c_str(); };
            const Env env{{key, value}};
            check(refused_by([&] { dc::require_prompt_moe_switch_tier(server, env_find(env, "STRIX_MOE_H32_IMAGE"),
                                                                      env_find(env, "STRIX_MOE_EXPERT_GEMM"), false); }),
                  "H32 / W4A4 from the request environment need pending admission");
            check(refused_by([&] { dc::require_prompt_moe_switch_tier(server, env_find(env, "STRIX_MOE_H32_IMAGE"),
                                                                      env_find(env, "STRIX_MOE_EXPERT_GEMM"), true); }) == exact,
                  "pending admission runs H32 / W4A4 under FAST / TURBO only");
        }
    // Completeness: every lossy switch of the resolver has a bit-changing row; a value off its reference is refused
    // under EXACT by the shared admission (resolve, environment spelling) and is an unqualified candidate under FAST.
    std::vector<std::string> lossy{"STRIX_MOE_H32_IMAGE", "STRIX_MOE_EXPERT_GEMM", "STRIX_QPF2K_QSA_UNION_CAP",
        "STRIX_MOE_DECODE_DOT2", "STRIX_QSA_DECODE_SPLIT_K", "STRIX_QWEN_PROMPT_MOE_WMMA_BF16",
        "STRIX_PREFILL_MOE_BF16_CODE", "STRIX_PREFILL_Q8_BF16", "STRIX_PREFILL_HC_DOWN_I8",
        "STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION"};
    for (unsigned i = 0; i < strix::kPrefillOptions.size(); ++i)
        if (strix::prefill_option_bit(i) & strix::kPrefillOptionsCandidates) lossy.emplace_back(strix::kPrefillOptions[i].env);
    for (const auto& key : lossy) {
        const pr::Lever* row = nullptr;
        for (const auto& lever : pr::levers()) if (lever.env == key) row = &lever;
        check(row && row->kind == pr::Kind::bit_changing, ("a bit-changing profile row owns " + key).c_str());
        for (const auto& id : row->identity) {
            if (id.value.empty() || id.value == row->off || id.value == row->builtin ||
                strix::profile::bit_class_member(row->exact_reference, id.value)) continue;
            Env env{{key, std::string(id.value)}};
            pr::Inputs input{{}, lookup(env), false};
            check(refuses(pr::Name::standard, input) && refuses(pr::Name::quality, input),
                  ("EXACT refuses " + key + "=" + std::string(id.value)).c_str());
            input.allow_pending = true;
            check(refuses(pr::Name::standard, input), "EXACT refuses it under pending admission too");
        }
    }
}
// Class sweep, the other direction: the same-bits schedule switches stay admitted under EXACT. Every flag the generated
// lever registry classifies `exact` (including the folded C1 rows STRIX_Q8_C1_*), plus the folded C1 schedule switches
// read through the qpf2k defaults (routed-expert loads-ahead, the serial R1 glue, the GDN step `wave` trait), resolves
// under every tier with either spelling, and no bit-changing profile row owns any of them.
void exact_admits_same_bits_levers() {
    std::vector<std::string> same_bits{"STRIX_MOE_WAVE_AHEAD", "STRIX_MOE_R1_GLUE_FUSE", "STRIX_GDN_STEP_WAVE"};
    for (const auto& d : strix::levers::registry())
        if (d.tier == "exact" && d.type == "flag") same_bits.emplace_back(d.name);
    for (const auto* key : {"STRIX_Q8_C1_SHARED_DOWN", "STRIX_Q8_C1_HC", "STRIX_Q8_C1_HC_ORDERED", "STRIX_Q8_C1_HC_UP",
                            "STRIX_Q8_C1_HEAD", "STRIX_Q8_ROWS_SHORT_K", "STRIX_COHORT_QSA2_VERIFY",
                            "STRIX_COHORT_EXACT_WEIGHT_REUSE", "STRIX_MTP_SERIAL_SCRATCH_POOL"}) {
        const auto* d = strix::levers::find(key);
        check(d != nullptr && d->tier == "exact", (std::string("the registry classifies ") + key + " exact").c_str());
    }
    for (const auto& key : same_bits) {
        for (const auto& lever : pr::levers())
            check(lever.env != key || lever.kind != pr::Kind::bit_changing,
                  ("no bit-changing profile row owns the same-bits switch " + key).c_str());
        for (const auto* value : {"0", "1"})
            for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::quality, pr::Name::turbo})
                for (const bool allow : {false, true}) {
                    Env env{{key, value}};
                    pr::Inputs input{{}, lookup(env), allow};
                    check(!refuses(tier, input), ("the same-bits switch " + key + "=" + value + " is admitted under " +
                                                  pr::name(tier)).c_str());
                }
    }
}
// Spellings that switch on a pending bit-changing row without naming it (BF16 code schedules, Q8 BF16 epoch, HC next
// inject, compact BF16 slot dots in both spellings) are judged at option parsing, the one entry of the CLI and the
// HTTP server: EXACT and quality refuse them, FAST/TURBO run them only under the pending admission.
void set_test_env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1); else unsetenv(key);
#endif
}
void implied_spelling_pending_admission() {
    const char* spellings[] = {"STRIX_PREFILL_MOE_BF16_CODE_TILE_128", "STRIX_PREFILL_MOE_BF16_CODE_ACTIVATION",
        "STRIX_PREFILL_MOE_BF16_CODE_PERSISTENT", "STRIX_PREFILL_Q8_BF16_EPOCH", "STRIX_PREFILL_HC_NEXT_INJECT",
        "STRIX_QWEN_PROMPT_MOE_WMMA_BF16", "STRIX_PREFILL_MOE_KQUANT_BF16"};
    unsigned refusals = 0;
    for (const char* key : spellings)
        for (const auto* tier : {"exact", "quality", "fast", "turbo"})
            for (const bool allow : {false, true})
                {   // one parser serves the CLI and the HTTP server startup (parse_options)
                    set_test_env(key, "1");
                    std::vector<std::string> args{"decoder", "model.gguf", "1", "--profile", tier, "--no-mtp"};
                    if (allow) args.emplace_back("--allow-pending");
                    bool refused = false;
                    try { (void)options(args); } catch (const std::invalid_argument&) { refused = true; }
                    set_test_env(key, nullptr);
                    const bool exact = std::string_view(tier) == "exact" || std::string_view(tier) == "quality";
                    if (refused != (exact || !allow))
                        throw std::runtime_error(std::string(key) + "=1 under " + tier + (allow ? " with" : " without") +
                                                 " pending admission");
                    refusals += refused ? 1U : 0U;
                    ++checks;
                }
    check(refusals > 0, "the implied spellings are refused somewhere");
}
// Every candidate bit of the prefill identity registry (outside kPrefillOptionsReady), with every value its profile
// row declares, on both startup entry points (CLI and HTTP server options through the one prefill initializer): a
// value the tier column does not admit is refused without pending admission and binds its bit with it.
void prefill_candidate_pending_admission() {
    for (unsigned i = 0; i < strix::kPrefillOptions.size(); ++i) {
        const auto bit = strix::prefill_option_bit(i);
        if (!(bit & strix::kPrefillOptionsCandidates)) continue;
        const auto& info = strix::kPrefillOptions[i];
        const pr::Lever* row = nullptr;
        for (const auto& lever : pr::levers()) if (lever.name == info.name) row = &lever;
        check(row && row->env == info.env && row->kind == pr::Kind::bit_changing,
              "every candidate prefill bit has a bit-changing profile row on the same switch");
        for (const auto* tier : {"fast", "turbo"}) {
            auto cli = options({"decoder", "model.gguf", "1", "--profile", tier, "--no-mtp"});
            auto server = cli;
            server.http_serve = true;
            const auto name = pr::parse(tier);
            for (const auto& id : row->identity) {
                if (id.value.empty() || id.value == row->off || id.value == row->builtin) continue;
                if (info.name == "gdn_fp16_chunk" && id.value == "4" && name != pr::Name::turbo) continue;  // TURBO-only
                if (info.name == "qsa_threshold" && name != pr::Name::turbo) continue;  // TURBO-only
                const bool pending = strix::profile::explicit_admission(*row, name, id.value,
                    pr::cell_admitted(*row, name, cli.product_profile_inputs)) == strix::profile::ExplicitAdmission::needs_pending;
                Env env{{std::string(info.env), std::string(id.value)}};
                if (info.name == "gdn_gates_f16") env["STRIX_QPF2K_GDN_FP16_CHUNK"] = "1";  // the gates need the chunk
                if (info.name == "qsa_threshold") env["STRIX_PREFILL_INDEX_SCORE_WMMA"] = "1";  // needs the panel scorer
                for (const auto* entry : {&cli, &server}) {
                    bool refused = false;
                    try { (void)dc::initialize_prefill_config({*entry, env}); }
                    catch (const std::invalid_argument&) { refused = true; }
                    if (refused != pending)
                        throw std::runtime_error("prefill candidate " + std::string(info.name) + "=" +
                                                 std::string(id.value) + " under " + tier);
                    ++checks;
                    auto allowed = env;
                    allowed["STRIX_QWEN_PROFILE_ALLOW_PENDING"] = "1";
                    check((dc::initialize_prefill_config({*entry, allowed}).prefill_option_mask & bit) != 0U,
                          "pending admission binds the candidate bit");
                }
            }
        }
    }
}
// The startup entry points build the initializer's environment with requested_prefill_environment(): every switch the
// explicit admission reads from it (the pending admission, the union cap, every prefill option) must be captured, or
// the CLI / HTTP startup would judge a different environment than the one the process runs with.
void startup_environment_carries_admission_inputs() {
    const auto captured = dc::requested_prefill_environment([](const char* name) -> const char* {
        const std::string_view n(name);
        return n == "STRIX_QPF2K_QSA_UNION_CAP" ? "64" : n == "STRIX_PROMPT_TILE_MAX" ? "8192" : "1";  // every switch set: capture is judged per key
    });
    std::vector<std::string> keys{"STRIX_QWEN_PROFILE_ALLOW_PENDING", "STRIX_QPF2K_QSA_UNION_CAP"};
    for (const auto& info : strix::kPrefillOptions) keys.emplace_back(info.env);
    for (const auto& key : keys)
        check(captured.contains(key), ("the startup environment captures the admission input " + key).c_str());
    const auto from_process = [](std::initializer_list<std::pair<const char*, const char*>> set) {
        return dc::requested_prefill_environment([set](const char* name) -> const char* {
            for (const auto& [key, value] : set) if (std::string_view(name) == key) return value;
            return nullptr;
        });
    };
    const auto bit = strix::prefill_option_bit(strix::PrefillOption::index_proj_wmma);
    for (const bool server : {false, true}) {
        auto fast = options({"decoder", "model.gguf", "1", "--profile", "fast", "--no-mtp"});
        fast.http_serve = server;
        const auto pending = from_process({{"STRIX_PREFILL_INDEX_PROJ_WMMA", "1"}, {"STRIX_QWEN_PROFILE_ALLOW_PENDING", "1"}});
        check((dc::initialize_prefill_config({fast, pending}).prefill_option_mask & bit) != 0U,
              "the process pending admission reaches the startup prefill admission");
        bool refused = false;
        try { (void)dc::initialize_prefill_config({fast, from_process({{"STRIX_PREFILL_INDEX_PROJ_WMMA", "1"}})}); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a candidate from the process environment without pending admission is refused at startup");
        auto exact = options({"decoder", "model.gguf", "1", "--profile", "exact", "--no-mtp"});
        exact.http_serve = server;
        refused = false;
        try { (void)dc::initialize_prefill_config({exact, from_process({{"STRIX_QPF2K_QSA_UNION_CAP", "64"}})}); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a union cap from the process environment is refused under EXACT at startup");
    }
}
// The QSA union cap draft through the same admission on both startup entry points: refused under EXACT / quality,
// pending-only under FAST / TURBO; its default 0 runs everywhere.
void qsa_union_cap_admission() {
    const auto refused = [](const dc::Options& o, const Env& env) {
        try { (void)dc::initialize_prefill_config({o, env}); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    for (const auto* tier : {"exact", "quality", "fast", "turbo"}) {
        auto cli = options({"decoder", "model.gguf", "1", "--profile", tier, "--no-mtp"});
        auto server = cli;
        server.http_serve = true;
        const bool exact = std::string_view(tier) == "exact" || std::string_view(tier) == "quality";
        for (const auto* entry : {&cli, &server}) {
            check(!refused(*entry, {{"STRIX_QPF2K_QSA_UNION_CAP", "0"}}), "the default union cap 0 runs in every tier");
            check(refused(*entry, {{"STRIX_QPF2K_QSA_UNION_CAP", "64"}}), "a nonzero union cap needs pending admission");
            check(refused(*entry, {{"STRIX_QPF2K_QSA_UNION_CAP", "64"}, {"STRIX_QWEN_PROFILE_ALLOW_PENDING", "1"}}) == exact,
                  "EXACT refuses the union cap even under pending admission; FAST / TURBO run it");
        }
    }
}
// The dense-A8 recipe is the EXACT reference only on the routes that run it as such (automatic tiled prompt route,
// MTP windows, known-prefix full-row windows); on plain serial C1 decode EXACT refuses it. exact-v5 runs everywhere.
void dense_a8_reference_routes() {
    struct Route { const char* name; void (*set)(dc::Options&); bool reference; };
    const Route routes[] = {
        {"plain serial C1", [](dc::Options&) {}, false},
        {"automatic tiled prompt", [](dc::Options& o) { o.automatic_prefill = true; }, true},
        {"MTP windows", [](dc::Options& o) { o.mtp.enabled = true; }, true},
        {"known-prefix full rows", [](dc::Options& o) { o.known_prefix_window = o.known_prefix_full_rows = true; }, true},
    };
    for (const auto& route : routes)
        for (const auto tier : {pr::Name::standard, pr::Name::quality, pr::Name::fast, pr::Name::turbo})
            for (const auto recipe : {strix::DecodeNumericalProfile::exact_v5, dc::dense_a8_profile}) {
                dc::Options o;
                route.set(o);
                o.product_profile_requested = tier;
                o.numerical_profile = recipe;
                bool refused = false;
                try { dc::require_numerical_recipe_tier(o, true); } catch (const std::invalid_argument&) { refused = true; }
                const bool expect = recipe == dc::dense_a8_profile && strix::profile::exact_class(tier) && !route.reference;
                if (refused != expect)
                    throw std::runtime_error(std::string("dense-A8 reference route: ") + route.name + " under " + pr::name(tier));
                ++checks;
            }
}
// The explicit recipe override through the startup option parser (the same parse_options the CLI and the HTTP server
// call): EXACT and quality refuse every recipe except the reference of a supported route, before any device work.
void numerical_profile_tier_override() {
    const auto message = [](std::vector<std::string> args) -> std::string {
        try { (void)options(std::move(args)); } catch (const std::invalid_argument& error) { return error.what(); }
        return {};
    };
    const auto refused_exact = [](const std::string& what) { return what.find("EXACT reference") != std::string::npos; };
    const auto q51 = message({"decode", "weights.gguf", "1", "--numerical-profile", "q51-a8-down-v1", "--profile", "exact",
                              "--no-mtp"});
    check(refused_exact(q51) && q51.find("q51-a8-down-v1") != std::string::npos,
          "--numerical-profile q51-a8-down-v1 --profile exact is refused at startup, naming the recipe");
    check(refused_exact(message({"decode", "weights.gguf", "1", "--profile", "quality",
                                 "--numerical-profile=q51-a8-down-v1", "--no-mtp"})),
          "quality on the EXACT base refuses the same override (HTTP: qwen_effective_config_tests)");
    check(!refused_exact(message({"decode", "weights.gguf", "1", "--numerical-profile", "q51-a8-down-v1", "--profile",
                                  "fast", "--no-mtp"})), "FAST keeps the explicit recipe (its native admission)");
    const auto last = static_cast<int>(strix::DecodeNumericalProfile::dense_trellis_g1_fp32_v1);
    for (int v = 0; v <= last; ++v) {
        const auto recipe = std::string(strix::numerical_profile_name(static_cast<strix::DecodeNumericalProfile>(v)));
        const bool reference = recipe == "exact-v5" ||
            recipe == "hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1";
        for (const char* tier : {"exact", "quality"}) {
            check(refused_exact(message({"decode", "weights.gguf", "1", "--profile", tier, "--no-mtp",
                                         "--numerical-profile", recipe})) != reference,
                  "EXACT admits exactly the reference decode recipes");
            if (!reference) check(refused_exact(message({"decode", "weights.gguf", "1", "--profile", tier, "--no-mtp",
                                                        "--prefill-numerical-profile", recipe})),
                                  "EXACT refuses every bit-changing prompt recipe");
        }
    }
}
// The served speculation floor is model data bound in FAST/TURBO only: EXACT, the baseline route and a model that
// does not declare it keep the incumbent schedule.
void served_speculation_floor_binding() {
    using strix::profile::Name;
    constexpr bool declared = strix::model_data::qwen4_35b_a3b::drafter::policy::served_speculation_floor;
    static_assert(declared, "qwen4 declares [drafter.policy] served_speculation_floor");
    check(pr::served_speculation_floor(declared, false, Name::fast), "FAST binds the served floor");
    check(pr::served_speculation_floor(declared, false, Name::turbo), "TURBO binds the served floor");
    check(!pr::served_speculation_floor(declared, false, Name::standard), "EXACT keeps its schedule");
    check(!pr::served_speculation_floor(declared, false, Name::quality), "quality keeps its schedule");
    check(!pr::served_speculation_floor(declared, true, Name::fast), "the baseline route keeps its schedule");
    check(!pr::served_speculation_floor(false, false, Name::turbo), "an undeclared model keeps its price");
}
// The fixed depth band is model data bound in FAST/TURBO only, like the floor.
void served_fixed_depth_binding() {
    using strix::profile::Name;
    constexpr auto rows = strix::model_data::qwen4_35b_a3b::drafter::policy::fixed_depth_rows::hip;
    static_assert(rows >= 16, "qwen4 declares a HIP fixed depth band of at least one two-lane fixed round");
    check(pr::served_fixed_depth_rows(rows, false, Name::fast) == rows, "FAST binds the fixed depth band");
    check(pr::served_fixed_depth_rows(rows, false, Name::turbo) == rows, "TURBO binds the fixed depth band");
    check(pr::served_fixed_depth_rows(rows, false, Name::standard) == 0U, "EXACT keeps the priced schedule");
    check(pr::served_fixed_depth_rows(rows, false, Name::quality) == 0U, "quality keeps the priced schedule");
    check(pr::served_fixed_depth_rows(rows, true, Name::fast) == 0U, "the baseline route keeps the priced schedule");
    check(pr::served_fixed_depth_rows(0, false, Name::turbo) == 0U, "an undeclared model keeps its price");
}
}
int main(int argc,char** argv) try {
    emit=argc==2 && std::string_view(argv[1])=="--fixtures";
    served_speculation_floor_binding();
    served_fixed_depth_binding();
    pending_weights_inspection();
    route_prune_startup_binding();
    prefill_startup_binding();
    registered_controls_resolve_builtin();
    exact_resolves_no_bit_changing_prefill_lever();
    implicit_preset_is_the_model_preset();
    prefill_storage_and_append_switches();
    qsa_prefill_candidates();
    explicit_admission_matrix();
    prefill_candidate_pending_admission();
    qsa_union_cap_admission();
    lossy_switch_class_sweep();
    exact_admits_same_bits_levers();
    implied_spelling_pending_admission();
    startup_environment_carries_admission_inputs();
    dense_a8_reference_routes();
    numerical_profile_tier_override();
    q8_layout_startup();
    product_matrix(); admission_matrix(); defaults_matrix(); config_matrix(); identities();
#ifndef STRIX_STEP1_ORIGINAL
    common_adapters();
#endif
    if (!emit) std::cout << checks << " checks passed; " << fixtures << " deterministic fixtures\n";
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
