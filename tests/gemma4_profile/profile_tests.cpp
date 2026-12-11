#include "strix/profiles/gemma4.hpp"
#include "../../tools/bench/gemma4/prefill/check_profile.hpp"
#include "gemma4/prefill/low_bit.hpp"
#include "core/packed_f16_prefill.hpp"
#include "strix/levers.hpp"

#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace pr = strix::gemma4::profile;
namespace pf = strix::gemma4::prefill;
namespace {
int failures = 0;
void check(bool condition, const std::string& what) {
    if (!condition) { std::cerr << "FAIL: " << what << '\n'; ++failures; }
}
template <class F> void refuses(F&& f, const std::string& needle, const std::string& what) {
    try { f(); }
    catch (const std::invalid_argument& e) {
        check(std::string(e.what()).find(needle) != std::string::npos, what + " (message: " + e.what() + ")");
        return;
    }
    check(false, what + " did not refuse");
}
pr::Lookup lookup(const std::map<std::string, std::string>& env) {
    return [env](const char* name) -> const char* {
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}
const pr::Lookup empty = lookup({});
pr::Inputs in(pr::Pairs cli = {}, pr::Pairs assets = {}, const pr::Lookup& env = empty) { return {std::move(cli), std::move(assets), env}; }
pr::Status status(const pr::Resolution& r, const char* lever) {
    const auto* e = r.find(lever);
    if (!e) throw std::runtime_error(std::string("lever not resolved: ") + lever);
    return e->status;
}
std::string value(const pr::Resolution& r, const char* lever) { return r.find(lever)->value; }

constexpr unsigned all = 1 | 2 | 4;
// Synthetic table: a ready env lever, a pending exact lever, a pending lever FAST requires,
// a CLI asset lever QUALITY requires, and a discovered asset lever with an off switch.
constexpr pr::Lever synthetic[] = {
    {.name = "route", .env = "TEST_ROUTE", .value = {"a", "b", "a"}, .builtin = "a", .required = {false, false, false},
     .ready = {true, true, true}, .kind = pr::Kind::bit_changing, .apps = all, .source = "ready", .identity = {{{"a", "v1"}, {"b", "v1"}}}},
    {.name = "speed", .env = "TEST_SPEED", .value = {"1", "1", "1"}, .builtin = "0", .required = {false, false, false},
     .ready = {false, false, false}, .kind = pr::Kind::exact, .apps = all, .source = "owner-branch", .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "named", .env = "TEST_NAMED", .value = {"", "x8", ""}, .builtin = "x0", .required = {false, true, false},
     .ready = {true, false, true}, .kind = pr::Kind::bit_changing, .apps = 1, .source = "named-branch", .identity = {{{"x0", "v1"}, {"x8", "v1"}}}},
    {.name = "pack", .option = "--pack", .value = {"", "", "pack"}, .builtin = "off", .required = {false, false, true},
     .ready = {true, true, true}, .kind = pr::Kind::pack, .apps = all, .asset = true, .source = "pack-commit", .identity = {{{"off", "v1"}, {"pack", "v1"}}}},
    {.name = "draft", .env = "TEST_DRAFT", .option = "--draft-mtp", .value = {"on", "on", "on"}, .builtin = "off",
     .required = {false, false, false}, .ready = {true, false, true}, .kind = pr::Kind::exact, .apps = 1, .asset = true,
     .off = "0", .source = "drafter", .identity = {{{"off", "v1"}, {"on", "v1"}, {"0", "v1"}}}},
};

void packed_ple_prefill() {
    const auto on = lookup({{pr::packed_ple_switch, "1"}});
    const auto off = lookup({{pr::packed_ple_switch, "0"}});
    for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::turbo}) {
        const auto plain = pr::resolve(tier, pr::App::engine, in());
        const auto disabled = pr::resolve(tier, pr::App::engine, in({}, {}, off));
        check(!plain.active(pr::packed_ple_lever) && plain.json() == disabled.json(),
              "packed PLE off keeps the incumbent receipt");
    }
    for (const auto tier : {pr::Name::fast, pr::Name::turbo}) {
        const auto enabled = pr::resolve(tier, pr::App::engine, in({}, {}, on));
        check(enabled.active(pr::packed_ple_lever) &&
              enabled.qualification().find(pr::packed_ple_lever) != std::string::npos,
              "packed PLE opt-in has an unqualified receipt");
        const auto disabled = pr::resolve(tier, pr::App::engine, in({{pr::packed_ple_lever, "0"}}, {}, on));
        check(!disabled.active(pr::packed_ple_lever), "explicit off wins over environment");
    }
    refuses([&] { (void)pr::resolve(pr::Name::standard, pr::App::engine, in({}, {}, on)); },
            pr::packed_ple_switch, "EXACT refuses the packed PLE arm");

    namespace packed = strix::core::packed_f16_prefill;
    const strix::gemma4::ModelConfig cfg;
    for (const auto& [inputs, outputs] : {std::pair{cfg.hidden, cfg.layers * cfg.ple_dim},
                                         std::pair{cfg.hidden, cfg.ple_dim}, std::pair{cfg.ple_dim, cfg.hidden}}) {
        const auto blocks = inputs / 256U;
        check(packed::supported(packed::Kind::q4_k, inputs, outputs, blocks * 144U) &&
              packed::supported(packed::Kind::q6_k, inputs, outputs, blocks * 210U + 16U),
              "descriptor PLE dimensions admit tight and pitched packed weights");
        check(!packed::supported(packed::Kind::q6_k, inputs, outputs, blocks * 210U - 1U) &&
              !packed::supported(packed::Kind::q4_k, inputs - 1U, outputs, blocks * 144U) &&
              !packed::supported(packed::Kind::q4_k, inputs, outputs - 1U, blocks * 144U) &&
              !packed::supported(packed::Kind::unsupported, inputs, outputs, blocks * 210U),
              "packed PLE rejects partial superblocks, output tiles, short pitch and other formats");
    }
}

void low_bit_prefill() {
    using pf::LowBit;
    using strix::gemma4::LinearView;
    using strix::gemma4::WeightFormat;
    namespace lp = strix::lowprec;
    const auto exact = pr::resolve(pr::Name::standard, pr::App::engine, in());
    for (const auto* opt : {"q8_a8", "iu4a4"}) {
        const auto env = lookup({{pf::low_bit_switch, opt}});
        const auto on_in_exact = pr::resolve(pr::Name::standard, pr::App::engine, in({}, {}, env));
        check(on_in_exact.json() == exact.json() && !on_in_exact.find(pf::low_bit_lever),
              "EXACT ignores the experimental switch and keeps its receipt byte-identical");

        for (const auto tier : {pr::Name::fast, pr::Name::turbo}) {
            check(!pr::resolve(tier, pr::App::engine, in()).find(pf::low_bit_lever),
                  "FAST and TURBO require explicit opt-in");
            const auto chosen = pr::resolve(tier, pr::App::engine, in({}, {}, env));
            check(chosen.active(pf::low_bit_lever) && chosen.qualification().find(pf::low_bit_lever) != std::string::npos,
                  "explicit arm is reported as unqualified");
            const auto selected = pf::parse_low_bit(value(chosen, pf::low_bit_lever));
            const std::uint8_t storage = 0;
            const LinearView q{&storage, 2048, 2560, (2560U / 32U) * 34U, WeightFormat::q8_0};
            check(pf::low_bit_linear(selected, q, 16) == pf::parse_low_bit(opt),
                  "profile opt-in dispatches to its shared GPU projection");
            check(pf::low_bit_linear(selected, q, 15) == LowBit::off, "small prompt tail keeps its incumbent linear");
            check(pf::low_bit_device(selected, lp::capabilities(lp::Device::gfx1151), true),
                  "gfx1151 admits each native projection");
            check(!pf::low_bit_device(selected, lp::capabilities(lp::Device::gfx1151), false) &&
                  !pf::low_bit_device(selected, lp::capabilities(lp::Device::sm_120), true),
                  "the HIP binding requires the supported WMMA layout");
        }
    }
    for (const auto* off : {"off", "0"}) {
        const auto resolved = pr::resolve(pr::Name::fast, pr::App::engine, in({}, {}, lookup({{pf::low_bit_switch, off}})));
        check(status(resolved, pf::low_bit_lever) == pr::Status::off, "explicit OFF restores incumbent FAST");
    }
    refuses([] { (void)pr::resolve(pr::Name::fast, pr::App::engine, in({}, {}, lookup({{pf::low_bit_switch, "invalid"}}))); },
            pf::low_bit_switch, "unknown low-bit arm is refused");

    // Bolt and Gemma 4 E4B use the same attention, FFN and PLE projection sizes.
    const std::uint8_t storage = 0;
    const strix::gemma4::ModelConfig cfg;
    struct Shape { unsigned k, n; };
    const Shape shapes[] = {
        {cfg.hidden, cfg.heads * 256U}, {cfg.hidden, cfg.heads * 512U},
        {cfg.hidden, cfg.kv_heads * 256U}, {cfg.hidden, cfg.kv_heads * 512U},
        {cfg.heads * 256U, cfg.hidden}, {cfg.heads * 512U, cfg.hidden},
        {cfg.hidden, cfg.inter}, {cfg.inter, cfg.hidden},
        {cfg.hidden, cfg.ple_dim}, {cfg.ple_dim, cfg.hidden},
        {cfg.hidden, cfg.layers * cfg.ple_dim},
    };
    for (const auto [k, n] : shapes) {
        const LinearView q8{&storage, n, k, (k / 32U) * 34U, WeightFormat::q8_0};
        const LinearView bf16{&storage, n, k, k * sizeof(std::uint16_t), WeightFormat::bf16};
        check(pf::low_bit_linear(LowBit::q8_a8, q8, 512) == LowBit::q8_a8,
              "Q8_0 geometry uses shared A8 with caller-owned scratch, including the FFN down projection");
        check(pf::low_bit_linear(LowBit::iu4a4, bf16, 512) == LowBit::iu4a4,
              "rotated A4 covers every E4B attention, FFN and PLE matrix including the FFN down projection");
        check(pf::low_bit_linear(LowBit::off, bf16, 512) == LowBit::off, "EXACT takes the incumbent BF16 linear");
    }
    const LinearView padded{&storage, 4096, 2560, (2560U / 32U) * 34U + 4U, WeightFormat::q8_0};
    const LinearView odd_q8{&storage, 4096, 2592, (2592U / 32U) * 34U, WeightFormat::q8_0};
    const LinearView narrow{&storage, 15, 2560, 2560U * 2U, WeightFormat::bf16};
    const LinearView exl3{&storage, 4096, 2560, 0, WeightFormat::exl3_mul1};
    check(pf::low_bit_linear(LowBit::q8_a8, padded, 16) == LowBit::off, "the Q8_0 body refuses a padded weight row");
    check(pf::low_bit_linear(LowBit::q8_a8, odd_q8, 16) == LowBit::off, "the shared A8 body requires pairs of Q8_0 blocks");
    check(!strix::q8_rows::dense_a8_width(cfg.inter) && strix::q8_rows::dense_a8_prefill_width(cfg.inter),
          "wide explicit scratch leaves the legacy pool bound unchanged");
    check(pf::low_bit_linear(LowBit::iu4a4, narrow, 16) == LowBit::off, "the IU4 body refuses a partial output tile");
    check(pf::low_bit_linear(LowBit::iu4a4, exl3, 16) == LowBit::off, "EXL3 keeps its transform-aware route");
}

void synthetic_table() {
    // DEFAULT: ready lever equal to builtin stays builtin, pending lever recorded with the builtin value.
    auto r = pr::resolve(pr::Name::standard, pr::App::engine, in(), synthetic);
    check(status(r, "route") == pr::Status::builtin, "default route builtin");
    check(status(r, "speed") == pr::Status::pending && value(r, "speed") == "0", "pending exact lever keeps builtin");
    check(!r.find("named") && !r.find("pack"), "levers without a default value are not listed");
    check(r.json().find("\"pending\":[{\"lever\":\"speed\",\"target\":\"1\",\"runs\":\"0\"}]") != std::string::npos,
          "pending list in receipt with the declared target");
    check(!r.active("route") && !r.active("speed"), "nothing active in default");

    // FAST: a pending row (even a required one) never refuses: it is not applied, the builtin runs, receipt + stderr say so.
    r = pr::resolve(pr::Name::fast, pr::App::engine, in(), synthetic);
    check(status(r, "named") == pr::Status::pending && value(r, "named") == "x0" && r.find("named")->target == "x8",
          "pending required row runs the builtin");
    {
        unsigned named = 0, pending = 0, ladder = 0;
        for (const auto& line : r.notices()) named += line == "profile fast: named pending x8 (x0 runs)";
        for (const auto& e : r.entries) {
            pending += e.status == pr::Status::pending;
            ladder += !e.ladder.empty();
        }
        check(named == 1 && r.notices().size() == pending + ladder, "pending notices and ladder diagnostics");
    }
    check(status(r, "route") == pr::Status::pending && value(r, "route") == "a",
          "ready route declines outside a measured regime");
    strix::profile::LadderRow route_timing{"route", "b", pr::Name::fast, strix::profile::Phase::prefill,
                                          "fixture", 4096, 4096, 1, 1, 1.10, 0.02, "fixture/route"};
    auto measured = in();
    measured.regime = {strix::profile::Phase::prefill, 4096, 1, "fixture", "fixture-exec"};
    // The row is measured over the reference the adapter runs under the cell (LadderArms::over).
    const std::string route_reference =  // owned: LadderRow::over is a view
        pr::resolve(pr::Name::fast, pr::App::prefill_bench, measured, synthetic).find("route")->ladder_reference;
    route_timing.over = route_reference;
    check(route_timing.over.starts_with("ladder-arm/v4;"), "Gemma reports the reference of the route cell");
    measured.ladder = std::span(&route_timing, 1);
    r = pr::resolve(pr::Name::fast, pr::App::prefill_bench, measured, synthetic);
    check(status(r, "route") == pr::Status::set && value(r, "route") == "b" && r.active("route"), "fast sets ready lever");
    // Review r75 P2: the arm spells the drafter discovery actually resolved. A receipt measured with the drafter absent
    // decides only that case: with a discovered drafter the key is not the same (it spells no key: the asset has no
    // declared identity), so the fixed receipt has no effect there.
    {
        auto absent = measured;
        absent.ladder = {};
        const std::string absent_reference =
            pr::resolve(pr::Name::fast, pr::App::engine, absent, synthetic).find("route")->ladder_reference;
        auto present = absent;
        present.assets = {{"draft", "/models/e4b/drafter-mtp"}};
        const std::string present_reference =
            pr::resolve(pr::Name::fast, pr::App::engine, present, synthetic).find("route")->ladder_reference;
        check(present_reference.empty() && absent_reference.find(",draft=0{v1};") != std::string::npos,
              "drafter present and absent spell different keys (present: none): absent '" + absent_reference +
                  "' present '" + present_reference + "'");
        strix::profile::LadderRow drafter_timing = route_timing;
        drafter_timing.over = absent_reference;
        absent.ladder = std::span(&drafter_timing, 1);
        present.ladder = std::span(&drafter_timing, 1);
        check(value(pr::resolve(pr::Name::fast, pr::App::engine, absent, synthetic), "route") == "b",
              "the receipt decides the drafter-absent run it was measured on");
        check(value(pr::resolve(pr::Name::fast, pr::App::engine, present, synthetic), "route") == "a",
              "the same receipt has no effect with a discovered drafter");
    }
    // An explicit request for a value whose code is not in the build is refused (it would otherwise be ignored).
    refuses([] { (void)pr::resolve(pr::Name::fast, pr::App::engine, in({}, {}, lookup({{"TEST_NAMED", "x8"}})), synthetic); },
            "TEST_NAMED=x8 is not in this build", "explicit request for missing code refused");

    // QUALITY: CLI asset required.
    refuses([] { (void)pr::resolve(pr::Name::quality, pr::App::engine, in(), synthetic); }, "--pack",
            "quality refuses without the pack option");
    refuses([] { (void)pr::resolve(pr::Name::quality, pr::App::decode_bench, in(), synthetic); }, "not available in this app",
            "quality refuses in an app without the pack option");
    r = pr::resolve(pr::Name::quality, pr::App::engine, in({{"pack", "/m4"}}), synthetic);
    check(status(r, "pack") == pr::Status::explicit_cli && value(r, "pack") == "/m4", "explicit CLI asset");

    // Explicit env always wins over the profile value; explicit options outside a profile are recorded.
    r = pr::resolve(pr::Name::fast, pr::App::prefill_bench, in({}, {}, lookup({{"TEST_ROUTE", "a"}})), synthetic);
    check(status(r, "route") == pr::Status::explicit_env && value(r, "route") == "a" && !r.active("route"),
          "explicit env beats profile");
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({{"pack", "/m4"}}), synthetic);
    check(status(r, "pack") == pr::Status::explicit_cli, "explicit option recorded under default");
}

void drafter_convention() {
    const pr::Pairs found{{"draft", "/models/e4b/drafter-mtp"}};
    // Discovered directory: on in every profile whose route is ready.
    for (const auto p : {pr::Name::standard, pr::Name::quality}) {
        const auto r = pr::resolve(p, pr::App::engine, in({}, found), std::span(synthetic).subspan(4));
        check(status(r, "draft") == pr::Status::set && value(r, "draft") == "/models/e4b/drafter-mtp", "discovered drafter on");
        check(r.drafter() == "on (/models/e4b/drafter-mtp)", "receipt drafter on");
    }
    const auto table = std::span(synthetic).subspan(4);
    // Absent directory: exact decode without it, never an error.
    auto r = pr::resolve(pr::Name::standard, pr::App::engine, in(), table);
    check(status(r, "draft") == pr::Status::absent && r.drafter() == "absent", "missing drafter is absent");
    check(r.json().find("\"drafter\":\"absent\"") != std::string::npos, "receipt says drafter: absent");
    // Route not ready (FAST column): pending, not loaded, unless given explicitly.
    r = pr::resolve(pr::Name::fast, pr::App::engine, in({}, found), table);
    check(status(r, "draft") == pr::Status::pending, "drafter pending on an unready route");
    r = pr::resolve(pr::Name::fast, pr::App::engine, in({{"draft", "/d"}}, found), table);
    check(status(r, "draft") == pr::Status::explicit_cli && value(r, "draft") == "/d", "--draft-mtp overrides");
    // --draft-mtp DIR overrides discovery.
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({{"draft", "/mine"}}, found), table);
    check(value(r, "draft") == "/mine", "explicit drafter dir wins over discovery");
    // --draft off and the env off switch win over the profile and discovery (also over a path given before it).
    for (const auto& cli : {pr::Pairs{{"draft", "off"}}, pr::Pairs{{"draft", "/mine"}, {"draft", "off"}}}) {
        r = pr::resolve(pr::Name::standard, pr::App::engine, in(cli, found), table);
        check(status(r, "draft") == pr::Status::off && r.drafter() == "off (switch)", "--draft off wins");
        check(r.json().find("\"drafter\":\"off (switch)\"") != std::string::npos, "receipt says drafter: off (switch)");
    }
    r = pr::resolve(pr::Name::quality, pr::App::engine, in({}, found, lookup({{"TEST_DRAFT", "0"}})), table);
    check(status(r, "draft") == pr::Status::off && r.drafter() == "off (switch)", "env off switch wins");
    // A non-off env asks for the drafter; still never an error without the directory.
    r = pr::resolve(pr::Name::fast, pr::App::engine, in({}, {}, lookup({{"TEST_DRAFT", "1"}})), table);
    check(status(r, "draft") == pr::Status::absent, "env on without weights is absent");
}

void product_table() {
    // Rule: exact levers in all three profiles, bit-changing values only in FAST, pack values only in QUALITY.
    for (const auto& lever : pr::levers()) {
        check(!lever.name.empty() && !lever.source.empty(), "lever has name and source");
        check(!lever.env.empty() || !lever.option.empty(), std::string(lever.name) + " has a switch");
        if (lever.kind == pr::Kind::bit_changing)
            for (const unsigned p : {0U, 2U})
                check(lever.value[p].empty() || (lever.value[0] == lever.value[1] && lever.value[1] == lever.value[2]) ||
                      (lever.value[p] != lever.value[1] &&
                      (lever.value[0].empty() || lever.value[2].empty() || lever.value[0] == lever.value[2])),
                      std::string(lever.name) + " bit-changing value outside FAST");
        if (lever.kind == pr::Kind::pack)
            for (const unsigned p : {0U, 1U})
                check(lever.value[p].empty() || lever.value[p] == lever.builtin, std::string(lever.name) + " pack value outside QUALITY");
        if (lever.kind == pr::Kind::exact)
            check(!lever.value[0].empty() && lever.value[0] == lever.value[1] && lever.value[1] == lever.value[2],
                  std::string(lever.name) + " exact lever in all three profiles");
    }
    for (const auto app : {pr::App::engine, pr::App::decode_bench}) {
        const auto r = pr::resolve(pr::Name::standard, app, in());
        check(r.json().find("\"profile\":\"default\"") != std::string::npos, "default receipt names the profile");
    }
    auto r = pr::resolve(pr::Name::standard, pr::App::engine, in());
    check(status(r, "decode_identity") == pr::Status::builtin && value(r, "decode_identity") == "g4-v1", "default g4-v1");
    check(status(r, "draft") == pr::Status::absent && r.drafter() == "absent", "default drafter absent without weights");
    check(status(r, "draft_mode") == pr::Status::builtin, "drafter auto admission");
    check(status(r, "prefill_route") == pr::Status::builtin && value(r, "prefill_route") == "exact", "default exact prefill");
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({}, {{"draft", "/m/drafter-mtp"}}));
    check(status(r, "draft") == pr::Status::set && r.drafter() == "on (/m/drafter-mtp)", "default discovers the drafter");
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({}, {{"draft", "/m/drafter-mtp"}}, lookup({{"STRIX_G4_DRAFT", "0"}})));
    check(r.drafter() == "off (switch)", "STRIX_G4_DRAFT=0 wins over discovery");
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({{"draft", "off"}}, {{"draft", "/m/drafter-mtp"}}));
    check(r.drafter() == "off (switch)", "--draft off wins over discovery");
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({{"draft_mode", "off"}}));
    check(status(r, "draft_mode") == pr::Status::off, "--dflash off");
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_DFLASH", "0"}})));
    check(status(r, "draft_mode") == pr::Status::off, "STRIX_G4_DFLASH=0");
    // C1 MTP confidence window: exact, auto (per drafter) in all three profiles; STRIX_G4_MTP_CONF=0 is the switch.
    for (const auto p : {pr::Name::standard, pr::Name::fast, pr::Name::quality}) {
        r = pr::resolve(p, pr::App::engine, in({{"exl3_route", "/m4"}}));
        check(status(r, "draft_window") == pr::Status::builtin && value(r, "draft_window") == "auto", "confidence window auto");
    }
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_MTP_CONF", "0"}})));
    check(status(r, "draft_window") == pr::Status::off, "STRIX_G4_MTP_CONF=0");
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_MTP_CONF", "0.45"}})));
    check(status(r, "draft_window") == pr::Status::explicit_env && value(r, "draft_window") == "0.45", "STRIX_G4_MTP_CONF=0.45");
    // Cost-aware long-context window: exact, auto in all three profiles; STRIX_G4_MTP_CONF_LONG=0 is its switch.
    for (const auto p : {pr::Name::standard, pr::Name::fast, pr::Name::quality}) {
        r = pr::resolve(p, pr::App::engine, in({{"exl3_route", "/m4"}}));
        check(status(r, "draft_window_long") == pr::Status::builtin && value(r, "draft_window_long") == "auto", "long window auto");
    }
    r = pr::resolve(pr::Name::standard, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_MTP_CONF_LONG", "0"}})));
    check(status(r, "draft_window_long") == pr::Status::off, "STRIX_G4_MTP_CONF_LONG=0");
    // The prefill bench only has WMMA linears: DEFAULT and QUALITY refuse there instead of running them.
    refuses([] { (void)pr::resolve(pr::Name::standard, pr::App::prefill_bench, in()); }, "prefill-exact",
            "default refuses the WMMA-only prefill bench");
    refuses([] { (void)pr::resolve(pr::Name::quality, pr::App::prefill_bench, in({{"exl3_route", "/m4"}})); },
            "prefill_linears", "quality refuses the WMMA-only prefill bench");
    refuses([] { pr::Inputs a = in(); a.allow_pending = true; (void)pr::resolve(pr::Name::standard, pr::App::prefill_bench, a); },
            "strix-gemma4-decode", "allow-pending cannot turn the WMMA fallback into DEFAULT's exact route");

    // FAST never refuses for a pending row: g4-a8-v1 (ready) runs, the WMMA prefill row is pending g4-wmma-pf-v2,
    // so exact prefill runs; the receipt lists the declared target and one stderr line per pending row says so.
    check(std::string(pr::levers()[0].name) == "decode_identity", "table starts with the decode identity");
    for (const auto app : {pr::App::engine, pr::App::decode_bench}) {
        r = pr::resolve(pr::Name::fast, app, in({}, {{"draft", "/m/drafter-mtp"}}));
        check(value(r, "decode_identity") == "g4-a8-v1" && status(r, "decode_identity") == pr::Status::set, "fast runs g4-a8-v1");
        check(r.qualification() == "qualified", "fast without --allow-pending is qualified");
    }
    r = pr::resolve(pr::Name::fast, pr::App::engine, in());
    // The fast prompt prefill follows its receipt (profile.cpp): named -> the "fast" route (g4-wmma-pf-v1 on Q4_K_M packs,
    // a8 elsewhere); empty -> pending, prefill-exact runs and the receipt names the target. Qualified either way.
    const bool fast_prefill_ready = [] {
        for (const auto& lever : pr::levers()) if (lever.name == "prefill_route") return lever.ready[1];
        return false;
    }();
    if (fast_prefill_ready)
        check(status(r, "prefill_route") == pr::Status::set && value(r, "prefill_route") == "fast" && r.active("prefill_route") &&
              r.qualification() == "qualified", "fast runs the qualified fast prefill route");
    else
        check(status(r, "prefill_route") == pr::Status::pending && value(r, "prefill_route") == "exact" && !r.active("prefill_route") &&
              r.qualification() == "qualified", "fast prefill pending: prefill-exact runs");
    // The fast value runs v1 only on the Q4_K_M pack its receipt covers; other non-EXL3 packs run the a8 route.
    check(pr::prefill_route("fast", 15, false) == "v1", "fast prefill: a MOSTLY_Q4_K_M GGUF runs v1");
    check(pr::prefill_route("fast", 14, false) == "a8", "fast prefill: a Q4_K_S GGUF runs a8");
    check(pr::prefill_route("fast", 7, false) == "a8" && pr::prefill_route("fast", 1, false) == "a8",
          "fast prefill: Q8_0 / F16 GGUF run a8");
    check(pr::prefill_route("fast", -1, false) == "a8", "fast prefill: a BF16 checkpoint runs a8");
    {
        // Composed with the decode identity: a8 fallback needs g4-a8-v1 decode, v1 runs with either decode.
        check(pr::prefill_route_for_decode(pr::prefill_route("fast", 15, false), "g4-a8-v1").route == "v1",
              "fast on Q4_K_M with g4-a8-v1 decode runs v1");
        check(pr::prefill_route_for_decode(pr::prefill_route("fast", 14, false), "g4-a8-v1").route == "a8",
              "fast on Q4_K_S with g4-a8-v1 decode runs a8");
        const auto choice = pr::prefill_route_for_decode(pr::prefill_route("fast", 14, false), "g4-v1");
        check(choice.route == "exact" && !choice.notice.empty(), "fast on Q4_K_S with g4-v1 decode falls back to exact");
    }
    // OFF / previous route: explicit exact or a8 under fast win over the profile value.
    for (const auto* v : {"exact", "a8", "v1"}) {
        const auto e = pr::resolve(pr::Name::fast, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_PREFILL_IDENTITY", v}})));
        check(status(e, "prefill_route") == pr::Status::explicit_env && value(e, "prefill_route") == v,
              "explicit prefill route under fast");
    }
    // Prompt attention of the WMMA prefill routes: fast runs g4-flash-attn-v1 once its receipt lands (pending: canonical
    // runs, still qualified); default keeps the canonical builtin; =canonical is the OFF switch under fast.
    {
        const bool attention_ready = [] {
            for (const auto& lever : pr::levers()) if (lever.name == "prefill_route_attention") return lever.ready[1];
            return false;
        }();
        const auto f = pr::resolve(pr::Name::fast, pr::App::engine, in());
        if (attention_ready)
            check(status(f, "prefill_route_attention") == pr::Status::set && value(f, "prefill_route_attention") == "flash" &&
                  f.active("prefill_route_attention") && f.qualification() == "qualified", "fast runs flash prompt attention");
        else
            check(status(f, "prefill_route_attention") == pr::Status::pending && value(f, "prefill_route_attention") == "canonical" &&
                  !f.active("prefill_route_attention") && f.qualification() == "qualified", "fast WMMA attention pending");
        const auto d = pr::resolve(pr::Name::standard, pr::App::engine, in());
        check(status(d, "prefill_route_attention") == pr::Status::builtin && !d.active("prefill_route_attention"),
              "default keeps canonical prompt attention");
        const auto off = pr::resolve(pr::Name::fast, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_PREFILL_ATTN", "canonical"}})));
        check(status(off, "prefill_route_attention") == pr::Status::explicit_env && value(off, "prefill_route_attention") == "canonical",
              "STRIX_G4_PREFILL_ATTN=canonical under fast");
    }
    // DEFAULT keeps prefill-exact (quality's column is exact too; its resolution needs an EXL3 pack).
    check(value(pr::resolve(pr::Name::standard, pr::App::engine, in()), "prefill_route") == "exact",
          "default keeps exact prefill");
    for (const auto& lever : pr::levers())
        if (lever.name == "prefill_route") check(lever.value[0] == "exact" && lever.value[2] == "exact", "quality keeps exact prefill");
    check(pr::prefill_route("fast", 15, true) == "exact" && pr::prefill_route("v1", -1, true) == "exact",
          "EXL3 packs keep their own prefill route");
    check(pr::prefill_route("v1", -1, false) == "v1" && pr::prefill_route("v2", 14, false) == "v2",
          "explicit v1/v2 select the route on any non-EXL3 pack");
    check(pr::prefill_route("", 15, false) == "exact" && pr::prefill_route("exact", 15, false) == "exact", "exact prefill");
    refuses([] { (void)pr::prefill_route("wmma", 15, false); }, "STRIX_G4_PREFILL_IDENTITY", "unknown prefill route refused");
    for (const auto type : {15, 14, -1})
        check(pr::prefill_route("a8", type, false) == "a8", "explicit a8 on any non-EXL3 pack");
    check(pr::prefill_route("a8", 15, true) == "exact", "a8 leaves EXL3 prefill unchanged");
    {
        auto choice = pr::prefill_route_for_decode("a8", "g4-a8-v1");
        check(choice.route == "a8" && choice.notice.empty(), "a8 prefill matches a8 decode");
        choice = pr::prefill_route_for_decode("a8", "");
        check(choice.route == "exact" && choice.notice ==
              "gemma4 prefill: STRIX_G4_PREFILL_IDENTITY=a8 needs decode identity g4-a8-v1 (decode is g4-v1); prefill-exact runs",
              "a8 with unset decode falls back with a notice");
        choice = pr::prefill_route_for_decode("a8", "g4-v1");
        check(choice.route == "exact" && choice.notice.find("decode is g4-v1") != std::string::npos,
              "a8 with g4-v1 decode falls back");
        choice = pr::prefill_route_for_decode("a8", "other");
        check(choice.route == "exact" && choice.notice.find("decode is other") != std::string::npos,
              "a8 fallback names the decode identity");
        choice = pr::prefill_route_for_decode("v1", "g4-v1");
        check(choice.route == "v1" && choice.notice.empty(), "v1 prefill unchanged");
        for (const auto decode : {"", "g4-v1", "g4-a8-v1"}) {
            choice = pr::prefill_route_for_decode("exact", decode);
            check(choice.route == "exact" && choice.notice.empty(), "exact prefill unchanged");
        }
    }
    {
        const auto lines = r.notices();
        unsigned pending = 0, ladder = 0;
        for (const auto& e : r.entries) {
            pending += e.status == pr::Status::pending;
            ladder += !e.ladder.empty();
        }
        check(lines.size() == pending + ladder, "one stderr line per pending row and ladder diagnostic");
    }
    // MTP assistant matrices: Q8_0 in every profile (drafts only; the target verifies every emitted token);
    // STRIX_G4_MTP_Q8=0 / off keeps the checkpoint's BF16 matrices.
    for (const auto tier : {pr::Name::standard, pr::Name::fast, pr::Name::turbo}) {
        r = pr::resolve(tier, pr::App::engine, in());
        check(value(r, "mtp_q8") == "1" && status(r, "mtp_q8") != pr::Status::off && status(r, "mtp_q8") != pr::Status::pending,
              "Q8_0 assistant matrices are on in every profile");
        for (const auto off : {"0", "off"}) {
            r = pr::resolve(tier, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_MTP_Q8", off}})));
            check(status(r, "mtp_q8") == pr::Status::off && !r.active("mtp_q8"), "STRIX_G4_MTP_Q8=0 keeps the BF16 assistant");
        }
        r = pr::resolve(tier, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_MTP_Q8", "1"}})));
        check(value(r, "mtp_q8") == "1" && r.qualification().find("mtp_q8") == std::string::npos,
              "an explicit STRIX_G4_MTP_Q8=1 is the qualified default");
    }
    // Decode attention at depth: gate v2 failed FAST and passed TURBO, so FAST (and --allow-pending) runs the exact
    // attention and TURBO runs g4-dattn-f2 exactly in the bands of its band receipts (bound to the run's own FAST
    // reference by the shared binder); outside a band, or with no known regime, TURBO keeps the FAST cell.
    // STRIX_G4_DECODE_ATTN=exact switches it off.
    for (const auto app : {pr::App::engine, pr::App::decode_bench}) {
        for (const auto form : {"g4-dattn-f1", "g4-dattn-f2"}) {
            bool refused = false;
            try {
                (void)pr::resolve(pr::Name::standard, app, in({}, {}, lookup({{"STRIX_G4_DECODE_ATTN", form}})));
            } catch (const std::invalid_argument& error) {
                const std::string_view message(error.what());
                refused = message.starts_with("gemma4: STRIX_G4_DECODE_ATTN ") &&
                    message.find("exact requires native KV; strix-kv: ") != std::string_view::npos &&
                    message.find("\"tier\":\"exact\"") != std::string_view::npos &&
                    message.find("\"precision\":\"fp32\"") != std::string_view::npos;
            }
            check(refused, "EXACT refuses a decode KV mirror with its effective receipt");
        }
        r = pr::resolve(pr::Name::fast, app, in());
        check(value(r, "decode_attention") == "exact" && !r.active("decode_attention"), "fast runs the exact decode attention");
        pr::Inputs pending_ok = in(); pending_ok.allow_pending = true;
        r = pr::resolve(pr::Name::fast, app, pending_ok);
        check(value(r, "decode_attention") == "exact", "allow-pending keeps fast on the exact decode attention");
        namespace shared = strix::profile;
        r = pr::resolve(pr::Name::turbo, app, in());
        check(value(r, "decode_attention") == "exact" && !r.active("decode_attention"),
              "turbo without a known regime keeps the fast cell");
        for (const std::uint64_t context : {8192ULL, 32768ULL, 40000ULL, 65280ULL, 65536ULL}) {
            pr::Inputs banded = in();
            banded.regime = {shared::Phase::decode, context, 1, "gfx1151", "fixture-exec"};
            r = pr::resolve(pr::Name::turbo, app, banded);
            check(value(r, "decode_attention") == "g4-dattn-f2" && status(r, "decode_attention") == pr::Status::set &&
                  r.find("decode_attention")->ladder.find("applies") != std::string::npos,
                  "turbo runs g4-dattn-f2 inside its band receipts");
            r = pr::resolve(pr::Name::fast, app, banded);
            check(value(r, "decode_attention") == "exact", "fast stays exact in every band");
            banded.env = lookup({{"STRIX_G4_DECODE_ATTN", "exact"}});
            r = pr::resolve(pr::Name::turbo, app, banded);
            check(status(r, "decode_attention") == pr::Status::off && !r.active("decode_attention"), "STRIX_G4_DECODE_ATTN=exact is OFF in turbo");
            banded.env = lookup({{"STRIX_G4_DECODE_ATTN", "g4-dattn-f1"}});
            r = pr::resolve(pr::Name::turbo, app, banded);
            check(value(r, "decode_attention") == "g4-dattn-f1" && status(r, "decode_attention") == pr::Status::explicit_env,
                  "an explicit STRIX_G4_DECODE_ATTN value wins over the band row");
        }
        for (const auto& [context, device] : {std::pair<std::uint64_t, std::string_view>{1024, "gfx1151"}, {2048, "gfx1151"}, {4096, "gfx1151"}, {8191, "gfx1151"}, {8192, "sm_120"}}) {
            pr::Inputs outside = in();
            outside.regime = {shared::Phase::decode, context, 1, device, "fixture-exec"};
            r = pr::resolve(pr::Name::turbo, app, outside);
            check(value(r, "decode_attention") == "exact", "turbo keeps the fast cell outside its measured bands and device");
        }
        // Out of band the cell is a decided builtin (not pending); a multi-stream CLI run is out of band too (timed at C1).
        {
            pr::Inputs outside = in();
            outside.regime = {shared::Phase::decode, 4096, 1, "gfx1151", "fixture-exec"};
            r = pr::resolve(pr::Name::turbo, app, outside);
            check(status(r, "decode_attention") == pr::Status::builtin, "out of band decode_attention is builtin, not pending");
            r = pr::resolve(pr::Name::fast, app, outside);
            check(status(r, "decode_attention") == pr::Status::builtin, "fast reports the same builtin state");
            pr::Inputs lanes = in();
            lanes.regime = {shared::Phase::decode, 32768, 4, "gfx1151", "fixture-exec"};
            r = pr::resolve(pr::Name::turbo, app, lanes);
            check(value(r, "decode_attention") == "exact" && status(r, "decode_attention") == pr::Status::builtin,
                  "the C1-timed bands do not apply at 4 streams");
        }
        // Server: prepare_serve resolves at start with no decode regime (the builtin, exact); each request then re-resolves
        // with ITS regime (runtime.cpp server_decode_bands: same resolve() call and regime as the one-prompt CLI), so a
        // served request of a given prompt length and lane count gets the CLI's band row: 8K-64K at one lane g4-dattn-f2,
        // below 8K, past 64K and with several live requests exact. The startup resolution (no regime) is exact and not
        // explicit, which is what installs the per-request resolver.
        {
            r = pr::resolve(pr::Name::turbo, app, in());
            check(value(r, "decode_attention") == "exact" && status(r, "decode_attention") != pr::Status::explicit_env &&
                  status(r, "decode_attention") != pr::Status::off, "server startup (no regime): builtin exact, not explicit");
            for (const auto& [context, lanes, expected] : {std::tuple<std::uint64_t, unsigned, std::string_view>{8192, 1, "g4-dattn-f2"},
                     {32768, 1, "g4-dattn-f2"}, {65536, 1, "g4-dattn-f2"}, {8191, 1, "exact"}, {4096, 1, "exact"},
                     {32768, 2, "exact"}, {65537, 1, "exact"}}) {
                pr::Inputs request = in();
                request.regime = {shared::Phase::decode, context, lanes, "gfx1151", "fixture-exec"};
                const auto served = pr::resolve(pr::Name::turbo, app, request);
                check(value(served, "decode_attention") == expected, "the served request resolves the CLI band row");
            }
            check(pr::dattn_form_value == "g4-dattn-f2", "the per-request form is the g4-dattn-f2 value");
            // An explicit user setting is never overridden per request.
            pr::Inputs off = in({}, {}, lookup({{"STRIX_G4_DECODE_ATTN", "exact"}}));
            off.regime = {shared::Phase::decode, 32768, 1, "gfx1151", "fixture-exec"};
            check(status(pr::resolve(pr::Name::turbo, app, off), "decode_attention") == pr::Status::off,
                  "explicit exact stays off for every request");
        }
        // Several live requests (C2..C8): the automatic TURBO rows stay inside their C1 timing receipts, and the explicit
        // form is admitted at every lane count in FAST and TURBO (each stream owns its int8 KV mirror). EXACT refuses it
        // at any width; =exact stays the OFF switch.
        for (const unsigned lanes : {2U, 4U, 8U}) {
            pr::Inputs wide = in();
            wide.regime = {shared::Phase::decode, 32768, lanes, "gfx1151", "fixture-exec"};
            r = pr::resolve(pr::Name::turbo, app, wide);
            check(value(r, "decode_attention") == "exact" && status(r, "decode_attention") == pr::Status::builtin,
                  "automatic g4-dattn-f2 needs a timing receipt of its lane count");
            wide.env = lookup({{"STRIX_G4_DECODE_ATTN", "g4-dattn-f2"}});
            for (const auto tier : {pr::Name::fast, pr::Name::turbo}) {
                r = pr::resolve(tier, app, wide);
                check(value(r, "decode_attention") == "g4-dattn-f2" && status(r, "decode_attention") == pr::Status::explicit_env &&
                      r.active("decode_attention"), "explicit g4-dattn-f2 runs at C2..C8 in FAST and TURBO");
            }
            bool refused = false;
            try {
                (void)pr::resolve(pr::Name::standard, app, wide);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            check(refused, "EXACT refuses g4-dattn-f2 at every lane count");
            wide.env = lookup({{"STRIX_G4_DECODE_ATTN", "exact"}});
            check(status(pr::resolve(pr::Name::turbo, app, wide), "decode_attention") == pr::Status::off,
                  "=exact is the OFF switch at every lane count");
        }
        r = pr::resolve(pr::Name::fast, app, in({}, {}, lookup({{"STRIX_G4_DECODE_ATTN", "exact"}})));
        check(status(r, "decode_attention") == pr::Status::off && !r.active("decode_attention"), "STRIX_G4_DECODE_ATTN=exact is OFF");
        r = pr::resolve(pr::Name::fast, app, in({}, {}, lookup({{"STRIX_G4_DECODE_ATTN", "g4-dattn-f1"}})));
        check(status(r, "decode_attention") == pr::Status::explicit_env &&
              r.qualification() == "unqualified: decode_attention" &&
              r.json().find("\"unqualified\":[\"decode_attention\"]") != std::string::npos,
              "explicit unqualified decode attention is stamped in both receipt fields");
        r = pr::resolve(pr::Name::standard, app, in());
        check(status(r, "decode_attention") == pr::Status::builtin && value(r, "decode_attention") == "exact",
              "default keeps the exact decode attention");
    }
    // The A8 FFN/PLE fusion is exact: ON in every profile (the kernel applies it only under g4-a8-v1), =0 off.
    // The value is the builtin, so apply() exports nothing: the kernel default carries the ON value.
    for (const auto app : {pr::App::engine, pr::App::decode_bench}) {
        for (const auto p : {pr::Name::standard, pr::Name::fast, pr::Name::quality}) {
            r = pr::resolve(p, app, p == pr::Name::quality ? in({{"exl3_route", "/m4"}}) : in());
            check(status(r, "a8_ffn_ple_fuse") == pr::Status::builtin && value(r, "a8_ffn_ple_fuse") == "1",
                  "A8 fuse on by default");
        }
        r = pr::resolve(pr::Name::fast, app, in({}, {}, lookup({{"STRIX_G4_A8_FFN_PLE_FUSE", "0"}})));
        check(status(r, "a8_ffn_ple_fuse") == pr::Status::off && !r.active("a8_ffn_ple_fuse"), "A8 fuse =0 off");
        check(r.json().find("\"a8_ffn_ple_fuse\":{\"value\":\"off\",\"status\":\"off\"") != std::string::npos,
              "A8 fuse off recorded in result JSON");
    }
    // The prefill bench cannot run exact prefill: it refuses every profile without --allow-pending.
    refuses([] { (void)pr::resolve(pr::Name::fast, pr::App::prefill_bench, in()); }, "--allow-pending",
            "fast prefill bench refuses and names --allow-pending");
    // --allow-pending (benchmarks): the prefill bench runs WMMA v1 and stamps the receipt.
    pr::Inputs allow = in(); allow.allow_pending = true;
    r = pr::resolve(pr::Name::fast, pr::App::prefill_bench, allow);
    check(status(r, "prefill_attention") == pr::Status::unqualified && value(r, "prefill_attention") == "wmma" &&
          status(r, "prefill_linears") == pr::Status::unqualified && value(r, "prefill_linears") == "wmma",
          "allow-pending runs WMMA prefill");
    check(r.qualification() == "unqualified: prefill_linears,prefill_attention", "qualification stamp");
    check(r.json().find("\"qualification\":\"unqualified: prefill_linears,prefill_attention\"") != std::string::npos,
          "receipt stamped unqualified");
    // --allow-pending changes nothing for a qualified row.
    r = pr::resolve(pr::Name::fast, pr::App::engine, allow);
    check(value(r, "prefill_route") == "fast" && status(r, "prefill_route") ==
          (fast_prefill_ready ? pr::Status::set : pr::Status::unqualified), "allow-pending runs the fast prefill route");
    // OFF: STRIX_G4_PREFILL_IDENTITY=exact keeps prefill-exact under fast.
    r = pr::resolve(pr::Name::fast, pr::App::engine, in({}, {}, lookup({{"STRIX_G4_PREFILL_IDENTITY", "exact"}})));
    check(status(r, "prefill_route") == pr::Status::explicit_env && value(r, "prefill_route") == "exact", "explicit exact prefill");
    refuses([] { (void)pr::resolve(pr::Name::fast, pr::App::prefill_bench, in({}, {}, lookup({{"STRIX_G4_PREFILL", "exact"}}))); },
            "not in this build", "explicit exact route in the WMMA-only bench refused");
    // DEFAULT engine: prefill-exact, qualified, nothing pending for prefill.
    r = pr::resolve(pr::Name::standard, pr::App::engine, in());
    check(!r.active("prefill_route") && value(r, "prefill_route") == "exact" && r.qualification() == "qualified" &&
          status(r, "prefill_route") == pr::Status::builtin, "default engine prefill-exact, qualified");

    // QUALITY: needs the EXL3 arm (never discovered); EXL3 identity auto-selected.
    refuses([] { (void)pr::resolve(pr::Name::quality, pr::App::engine, in()); }, "--exl3-arm", "quality needs arm");
    refuses([] { (void)pr::resolve(pr::Name::quality, pr::App::decode_bench, in()); }, "--exl3-arm", "quality refused in bench");
    r = pr::resolve(pr::Name::quality, pr::App::engine, in({{"exl3_route", "/m4"}}));
    check(status(r, "exl3_route") == pr::Status::explicit_cli && r.find("exl3_identity"), "quality arm + EXL3 identity");
    check(!r.find("decode_identity"), "quality leaves the Q4 decode identity alone");
    check(r.json().find("\"intervention\":\"native-pack\"") != std::string::npos,
          "the native quality pack is distinct from a depth intervention");
    r = pr::resolve(pr::Name::quality, pr::App::engine, in({{"exl3_route", "/m4"}}, {}, lookup({{"STRIX_G4_EXL3_IDENTITY", "v1"}})));
    check(status(r, "exl3_identity") == pr::Status::explicit_env && value(r, "exl3_identity") == "v1", "EXL3 v1 explicit");
    r = pr::resolve(pr::Name::quality, pr::App::engine, in({{"exl3_route", "/m4"}}));
    check(status(r, "exl3_identity") == pr::Status::builtin && value(r, "exl3_identity") == "auto" &&
          r.qualification() == "qualified", "QUALITY auto-selects the EXL3 identity per pack and session");
    // The EXL3 panel prefill is pending in QUALITY: exact runs, the receipt names the target identity.
    check(status(r, "exl3_prefill") == pr::Status::pending && value(r, "exl3_prefill") == "exact" &&
          r.find("exl3_prefill")->target == "g4-exl3-wmma-pf-v1" && !r.active("exl3_prefill"), "QUALITY EXL3 prefill pending");
    check(!pr::resolve(pr::Name::standard, pr::App::engine, in()).find("exl3_prefill"), "DEFAULT leaves the EXL3 prefill alone");
    r = pr::resolve(pr::Name::quality, pr::App::engine, in({{"exl3_route", "/m4"}}, {}, lookup({{"STRIX_G4_EXL3_PREFILL", "wmma"}})));
    check(status(r, "exl3_prefill") == pr::Status::explicit_env && value(r, "exl3_prefill") == "wmma", "EXL3 panel prefill explicit");
}

// Invariant: without --allow-pending no pending or unqualified implementation ever executes. Every profile x app
// either refuses or resolves to rows whose effective value is qualified (ready), or a pending row whose fallback is
// a qualified builtin.
void no_pending_executes() {
    const pr::Name profiles[] = {pr::Name::standard, pr::Name::fast, pr::Name::quality};
    const pr::App apps[] = {pr::App::engine, pr::App::decode_bench, pr::App::prefill_bench};
    unsigned resolved = 0;
    for (const auto p : profiles)
        for (const auto app : apps)
            for (const bool assets : {false, true}) {
                auto inputs = in(assets ? pr::Pairs{{"exl3_route", "/m4"}} : pr::Pairs{},
                                 assets ? pr::Pairs{{"draft", "/m/drafter-mtp"}} : pr::Pairs{});
                pr::Resolution r;
                try { r = pr::resolve(p, app, inputs); } catch (const std::invalid_argument&) { continue; }
                ++resolved;
                const auto column = unsigned(p);
                check(r.qualification() == "qualified", "qualified without --allow-pending");
                for (const auto& e : r.entries) {
                    const auto where = std::string(pr::name(p)) + "/" + pr::app_name(app) + "/" + std::string(e.lever->name);
                    check(e.status != pr::Status::unqualified, where + " unqualified without --allow-pending");
                    if (e.status == pr::Status::set || e.status == pr::Status::builtin)
                        check(e.lever->ready[column], where + " runs a column that is not ready");
                    if (e.status == pr::Status::pending)
                        check(!e.lever->builtin_unqualified, where + " falls back to an unqualified builtin");
                }
            }
    check(resolved > 0, "some profile resolves");
    // Synthetic: a non-required pending row whose builtin is unqualified refuses instead of falling back.
    constexpr pr::Lever fallback[] = {
        {.name = "bench_route", .env = "TEST_BENCH_ROUTE", .value = {"exact", "fast", "exact"}, .builtin = "fast",
         .required = {false, false, false}, .ready = {false, false, false}, .runnable = {false, true, false},
         .apps = 1, .builtin_unqualified = true, .source = "pending: exact route", .identity = {{{"fast", "v1"}, {"exact", "v1"}}}},
    };
    refuses([&] { (void)pr::resolve(pr::Name::standard, pr::App::engine, in(), fallback); }, "pending: exact route",
            "unqualified builtin is never a silent fallback");
}

void prefill_check_policy() {
    const auto test = [](const char* label, const std::string& cli, const char* env,
                         const char* other_identity, const char* backend_spec, const char* expected_spec,
                         const char* identity, pr::Status source) {
        std::map<std::string, std::string> vars;
        if (env) vars.emplace("STRIX_G4_PREFILL_LINEAR_POLICY", env);
        auto product = pf::resolve_check_profile(pr::Name::turbo, cli, true, lookup(vars));
        const auto receipt = pf::check_linear_receipt(product, backend_spec, other_identity);
        const std::string prefix(label);
        check(receipt.policy == expected_spec, prefix + ": run receipt reports the effective backend policy");
        check(std::string_view(receipt.identity) == identity, prefix + ": run identity matches the backend policy");
        const auto* entry = product.find("prefill_linear_policy");
        if (*expected_spec) {
            check(entry && entry->status == source && entry->value == expected_spec,
                  prefix + ": profile reports the effective backend policy and its source");
            check(product.json().find(std::string("\"prefill_linear_policy\":{\"value\":\"") + expected_spec +
                                      "\",\"status\":\"" + pr::status_name(source) + "\"") != std::string::npos,
                  prefix + ": profile JSON reports the effective backend policy and its source");
        } else {
            check(!entry, prefix + ": profile omits an inactive policy");
        }
    };
    using enum pr::Status;
    test("CLI only", ".*=exact", nullptr, nullptr, ".*=exact", ".*=exact", "g4-wmma-pf-policy", explicit_cli);
    test("environment only", "", pf::v2_policy, nullptr, pf::v2_policy, pf::v2_policy, pf::v2_identity, explicit_env);
    test("CLI over environment", ".*=exact", ".*=fp16", nullptr, ".*=exact", ".*=exact", "g4-wmma-pf-policy", explicit_cli);
    test("canonical v2", "ple_model=fp16;.*;", nullptr, nullptr, pf::v2_policy, pf::v2_policy, pf::v2_identity, explicit_cli);
    test("unset", "", nullptr, nullptr, "", "", pf::identity, builtin);
    test("empty CLI keeps environment", "", ".*=fp16", nullptr, ".*=fp16", ".*=fp16", "g4-wmma-pf-policy", explicit_env);
    test("exact ignores environment policy", "", ".*=fp16", "prefill-exact", "", "", "prefill-exact", builtin);
    test("a8 ignores CLI policy", ".*=fp16", nullptr, "prefill-a8", ".*=fp16", "", "prefill-a8", builtin);
}

void parsing_and_apply() {
    check(pr::parse("default") == pr::Name::standard && pr::parse("fast") == pr::Name::fast &&
          pr::parse("quality") == pr::Name::quality, "parse names");
    check(pr::parse("turbo") == pr::Name::turbo, "parse turbo");
    check(pr::parse("exact") == pr::Name::standard, "exact is the default column (shared tier word)");
    auto inputs = in();
    inputs.allow_pending = true;
    for (const auto app : {pr::App::engine, pr::App::decode_bench, pr::App::prefill_bench}) {
        const auto fast = pr::resolve(pr::Name::fast, app, inputs);
        const auto turbo = pr::resolve(pr::Name::turbo, app, inputs);
        for (const auto& entry : fast.entries) {
            const auto* inherited = turbo.find(entry.lever->name);
            // --allow-pending admits the TURBO column of decode_attention without a regime (explicit benchmarking).
            if (entry.lever->name == "decode_attention") continue;
            check(inherited && inherited->value == entry.value && inherited->status == entry.status,
                  "TURBO inherits FAST without a measured higher rung");
        }
    }
    {
        namespace p = strix::profile;
        const pr::Lever candidate{.name = "fixture", .value = {"", "a8", "", "a4"}, .builtin = "off",
                                  .ready = {true, true, true, true}, .runnable = {true, true, true, true},
                                  .kind = p::Kind::bit_changing, .apps = unsigned(pr::App::engine),
                                  .identity = {{{"off", "off-v1"}, {"a8", "a8-v1"}, {"a4", "a4-v1"}}}};
        std::array timing{p::incumbent_cell("fixture", "a8", p::Name::fast, "fast fixture", "a8-v1"),
                          p::LadderRow{"fixture", "a4", p::Name::turbo, p::Phase::prefill,
                                       "fixture", 4096, 4096, 1, 1, 1.1, 0.01, "turbo fixture"}};
        inputs.regime = {p::Phase::prefill, 4096, 1, "fixture", "fixture-exec"};
        inputs.ladder = std::span(timing).first(1);
        const auto fallback = pr::resolve(pr::Name::turbo, pr::App::engine, inputs, std::span(&candidate, 1));
        const auto* cell = fallback.find("fixture");
        check(cell && cell->value == "a8" && cell->status == pr::Status::set,
              "an unmeasured Gemma TURBO cell exports the resolved FAST value");
        const auto arms = p::ladder_arms(std::span(&candidate, 1), inputs.ladder, inputs.regime,
            [](const pr::Lever&, unsigned) { return p::Status::set; });
        const auto reference = arms.over(p::Name::turbo, "fixture", "a4");
        timing[1].over = reference;
        inputs.ladder = timing;
        const auto measured = pr::resolve(pr::Name::turbo, pr::App::engine, inputs, std::span(&candidate, 1));
        cell = measured.find("fixture");
        check(cell && cell->value == "a4" && cell->status == pr::Status::set,
              "Gemma TURBO exports a higher value with a matching receipt");
    }
    char a0[] = "app", a1[] = "--profile", a2[] = "fast", a3[] = "--steps";
    char* with_value[] = {a0, a1, a2};
    char* bare[] = {a0, a1, a3};
    std::optional<pr::Name> out;
    int i = 1;
    check(pr::take_option(3, with_value, i, out) && out == pr::Name::fast && i == 2, "--profile NAME consumed");
    i = 1; out.reset();
    check(!pr::take_option(3, bare, i, out) && !out && i == 1, "bare --profile left to the app");
    i = 1;
    check(!pr::take_option(2, with_value, i, out), "--profile at the end is bare");
    char a4[] = "exact";
    char* with_exact[] = {a0, a1, a4};
    i = 1; out.reset();
    check(pr::take_option(3, with_exact, i, out) && out == pr::Name::standard && i == 2, "--profile exact consumed");

    // apply exports only profile-set plain switches, never over an existing value, never asset/off levers.
    constexpr pr::Lever exported[] = {
        {.name = "one", .env = "STRIX_G4_PROFILE_TEST_ONE", .value = {"x", "x", "x"}, .builtin = "y", .ready = {true, true, true}, .apps = 1, .source = "t", .identity = {{{"y", "v1"}, {"x", "v1"}}}},
        {.name = "two", .env = "STRIX_G4_PROFILE_TEST_TWO", .value = {"x", "x", "x"}, .builtin = "y", .ready = {true, true, true}, .apps = 1, .source = "t", .identity = {{{"y", "v1"}, {"x", "v1"}}}},
        {.name = "three", .env = "STRIX_G4_PROFILE_TEST_THREE", .value = {"x", "x", "x"}, .builtin = "y", .ready = {true, true, true},
         .apps = 1, .asset = true, .off = "0", .source = "t", .identity = {{{"y", "v1"}, {"x", "v1"}, {"0", "v1"}}}},
        {.name = "four", .env = "STRIX_G4_PROFILE_TEST_FOUR", .value = {"x", "x", "x"}, .builtin = "y", .required = {true, true, true},
         .ready = {false, false, false}, .runnable = {true, true, true}, .apps = 1, .source = "pending: gate", .identity = {{{"y", "v1"}, {"x", "v1"}}}},
    };
#ifdef _WIN32
    _putenv_s("STRIX_G4_PROFILE_TEST_TWO", "mine");
#else
    setenv("STRIX_G4_PROFILE_TEST_TWO", "mine", 1);
#endif
    {
        const auto plain = pr::resolve(pr::Name::standard, pr::App::engine, {{}, {{"three", "/p"}}, {}}, exported);
        check(plain.find("four")->status == pr::Status::pending && plain.find("four")->value == "y",
              "required pending runnable row is not applied without --allow-pending");
    }
    const auto r = pr::resolve(pr::Name::standard, pr::App::engine, {{}, {{"three", "/p"}}, {}, true}, exported);
    pr::apply(r);
    const auto* one = ::strix::levers::raw("STRIX_G4_PROFILE_TEST_ONE");
    const auto* two = ::strix::levers::raw("STRIX_G4_PROFILE_TEST_TWO");
    check(one && std::string(one) == "x", "apply exports the profile value");
    check(two && std::string(two) == "mine" && r.find("two")->status == pr::Status::explicit_env, "apply keeps explicit env");
    check(!::strix::levers::raw("STRIX_G4_PROFILE_TEST_THREE") && r.find("three")->status == pr::Status::set, "asset levers are not exported");
    check(r.json().find("\"status\":\"explicit-env\"") != std::string::npos, "receipt marks explicit env");
    const auto* four = ::strix::levers::raw("STRIX_G4_PROFILE_TEST_FOUR");
    check(four && std::string(four) == "x" && r.qualification() == "unqualified: four", "unqualified row exported and stamped");
    check(r.json().find("\"unqualified\":[\"four\"]") != std::string::npos, "receipt lists unqualified rows");
    // The env switch enables it as well.
    const auto e = pr::resolve(pr::Name::standard, pr::App::engine,
                               {{}, {{"three", "/p"}}, lookup({{"STRIX_G4_PROFILE_ALLOW_PENDING", "1"}})}, exported);
    check(e.allow_pending && e.find("four")->status == pr::Status::unqualified, "STRIX_G4_PROFILE_ALLOW_PENDING=1");
}
} // namespace

int main(int argc, char** argv) {
    const bool policy_only = argc == 2 && std::string_view(argv[1]) == "--prefill-check-policy";
    try {
        prefill_check_policy();
        if (!policy_only) {
            synthetic_table();
            drafter_convention();
            product_table();
            low_bit_prefill();
            packed_ple_prefill();
            no_pending_executes();
            parsing_and_apply();
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    if (failures) { std::cerr << failures << " profile check(s) failed\n"; return 1; }
    std::cout << (policy_only ? "gemma4 prefill policy receipt PASS\n" : "gemma4 profile resolver PASS\n");
    return 0;
}
