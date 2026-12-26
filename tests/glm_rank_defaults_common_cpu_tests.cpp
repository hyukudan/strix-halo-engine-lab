// Host-only defaults and product-profile checks. The bare --profile retains kernel timing.
#include "glm_rank_receipt.hpp"
#include "glm_rank_startup.hpp"
#include "glm_prefill_turbo.hpp"
#include "glm/prefill/glm_pf_attn_wmma.hpp"
#include "glm/engine/glm_kvshard_exchange.hpp"
#include "glm/engine/glm_mem.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace rd = strix::glm::rank_defaults;
namespace profile = strix::profile;

namespace {
int checks = 0, failures = 0;
#define CHECK(c) do { ++checks; if (!(c)) { ++failures; \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

using Env = std::map<std::string, std::string>;
profile::Lookup lookup(const Env& env) {
    return [&env](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}

void test_common_default_rows() {
    static_assert(std::is_same_v<rd::EnvItem, profile::DefaultItem>);
    const Env absent;
    const auto empty = lookup(absent);
    CHECK(rd::env_items().size() == 49);  // one item per environment selector (+ STRIX_SPEC_ARBITER)
    const auto normal = rd::resolve(rd::scan({}), empty);
    const auto baseline_config = rd::resolve(rd::scan({"--baseline"}), empty);
    {
        // Bitwise index row split: default ON in every tier, built in (not app-set), restored by the baseline.
        const auto row = std::find_if(rd::env_items().begin(), rd::env_items().end(),
                                      [](const rd::EnvItem& it) { return std::string_view(it.env) == "STRIX_GLM_PF_IDX_SPLIT"; });
        CHECK(row != rd::env_items().end());
        CHECK(std::string_view(row->on) == "1" && std::string_view(row->off) == "0" && !row->app_sets && row->in_baseline);
        CHECK(normal.env.at("STRIX_GLM_PF_IDX_SPLIT").value == "1");
        CHECK(baseline_config.env.at("STRIX_GLM_PF_IDX_SPLIT").value == "0");
    }
    CHECK(rd::print(normal).find("effective pf-seqpar=on") != std::string::npos);
    CHECK(rd::print(baseline_config).find("effective pf-seqpar=off") != std::string::npos);
    CHECK(rd::print(baseline_config).find("capacity-layout=replicated/full/qwin=0") != std::string::npos);
    for (const auto& args : {std::vector<std::string>{"--prefill", "wmma"},
                             std::vector<std::string>{"--max-rows", "1"}, std::vector<std::string>{"--world", "1"}})
        CHECK(rd::print(rd::resolve(rd::scan(args), empty)).find("effective pf-seqpar=declined") != std::string::npos);
    const Env routed{{"STRIX_GLM_PF_SCRATCH", "routed"}, {"STRIX_GLM_PF_ATTN_QWIN", "2048"}};
    const auto config = rd::print(rd::resolve(rd::scan({}), lookup(routed)));
    CHECK(config.find("capacity-layout=replicated/routed/qwin=2048") != std::string::npos);
    CHECK(config.find("capacity_layout_reason=first-admitted-query-window") != std::string::npos);
    CHECK(config.find("admission and rank vote pending") != std::string::npos);
    for (const auto& row : rd::env_items()) {
        using Source = profile::DefaultSource;
        auto value = profile::resolve_default(row, false, empty);
        CHECK(value.value == row.on && value.source == Source::on);
        value = profile::resolve_default(row, true, empty);
        CHECK(value.value == (row.in_baseline ? row.off : row.on));
        CHECK(value.source == (row.in_baseline ? Source::baseline : Source::on));
        for (bool baseline : {false, true}) {
            for (const std::string& setting : {std::string(row.off), std::string(row.on), std::string{}}) {
                const Env env{{row.env, setting}};
                value = profile::resolve_default(row, baseline, lookup(env));
                CHECK(value.value == setting && value.source == Source::env);
                value = profile::resolve_default(row, baseline, lookup(env), "cli-value");
                CHECK(value.value == "cli-value" && value.source == Source::cli);
                value = profile::resolve_default(row, baseline, lookup(env), "");
                CHECK(value.value.empty() && value.source == Source::cli);
            }
        }
    }
}

void test_glm_exports_and_precedence() {
    const auto request = rd::scan({"--decode", "64"});
    const Env absent;
    const auto plain = rd::resolve(request, lookup(absent));
    for (const auto& row : rd::env_items()) for (bool baseline : {false, true}) {
        auto r = request;
        r.baseline_flag = baseline;
        for (const std::string& setting : {std::string(row.off), std::string{}}) {
            const Env env{{row.env, setting}};
            if (setting.empty() && (std::string(row.env) == "STRIX_GLM_PF_SEQPAR" ||
                                    std::string(row.env) == "STRIX_GLM_PF_SCRATCH" ||
                                    std::string(row.env) == "STRIX_GLM_PF_ATTN_QWIN" ||
                                    std::string(row.env) == "STRIX_SPEC_ARBITER")) {
                bool refused = false;
                try { (void)rd::resolve(r, lookup(env)); }
                catch (const std::invalid_argument&) { refused = true; }
                CHECK(refused);
                continue;
            }
            const auto e = rd::resolve(r, lookup(env));
            CHECK(e.env.at(row.env).value == setting && e.env.at(row.env).source == "explicit");
            Env exported;
            rd::apply_env(e, [&](const char* key, const char* value) { exported[key] = value; });
            CHECK(exported.count(row.env) == 0);
            for (const auto& other : rd::env_items()) {
                if (std::string(row.env) == other.env) continue;
                const bool off = baseline && other.in_baseline;
                CHECK(e.env.at(other.env).value == (off ? other.off : other.on));
                CHECK(e.env.at(other.env).source == (off ? "baseline" : "default"));
                CHECK(exported.count(other.env) == (off || other.app_sets ? 1U : 0U));
                if (exported.count(other.env)) CHECK(exported.at(other.env) == (off ? other.off : other.on));
            }
        }
    }
    const auto baseline = rd::resolve(rd::scan({"--baseline"}), lookup(absent));
    CHECK(baseline.env.at("STRIX_GLM_MOE").value == "fast");
    CHECK(baseline.env.at("STRIX_GLM_MOE").source == "default");
    const Env overrides{{"STRIX_GLM_IDENTITY", "r1"}, {"STRIX_GLM_DECODE_XCH", "comm"},
                        {"STRIX_GLM_PREFILL", "ref"}, {"STRIX_GLM_MTP_SPEC", "0"}};
    rd::ModelFacts facts;
    facts.mtp_complete = true;
    const auto e = rd::resolve(rd::scan({"--decode", "64", "--identity", "r1b", "--decode-xch", "xfer",
                                       "--prefill", "gemv", "--mtp-spec", "1"}), lookup(overrides), facts);
    CHECK(e.identity.value == "r1");              // legacy env > CLI
    CHECK(e.decode_xch.value == "comm");         // legacy env > CLI
    CHECK(e.prefill_requested.value == "gemv"); // CLI > env
    CHECK(e.mtp_spec.value == "1");             // CLI > env
    CHECK(rd::is_value_free("--profile"));
    const auto timing = rd::scan({"--profile", "--decode", "64"});
    CHECK(timing.decode && !timing.baseline_flag);
    CHECK(rd::print(rd::resolve(timing, lookup(absent))) == rd::print(plain));
}

Env exports(const rd::Effective& e) {
    Env result;
    rd::apply_env(e, [&](const char* key, const char* value) { result[key] = value; });
    return result;
}

void test_glm_product_profiles() {
    const Env absent;
    const auto empty = lookup(absent);
    rd::ModelFacts head{true, true, "complete layer-45 inventory", {"model/mtp.safetensors"}};
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        const std::vector<std::string> args{"--profile", tier};
        const auto cli = rd::resolve(rd::scan({"--profile", tier, "--decode", "64"}), empty, head);
        const auto server = rd::resolve_serve(args, true, empty, head);
        CHECK(rd::print(cli).find("effective mtp-decode=verified model/mtp.safetensors\n") != std::string::npos);
        CHECK(rd::print(cli, false).find("model/mtp.safetensors") == std::string::npos);
        CHECK(rd::mtp_decode_line(cli) == rd::mtp_decode_line(server));
        CHECK(rd::print(rd::resolve_serve(args, true, empty, {})).find(
                  "effective mtp-decode=plain (missing mtp.safetensors)\n") != std::string::npos);
        CHECK(rd::mtp_decode_line(rd::resolve_serve(args, false, empty, head)) == "effective mtp-decode=plain\n");
    }
    const auto plain = rd::resolve(rd::scan({"--decode", "64"}), empty);
    CHECK(!plain.product);
    const auto normal_exports = exports(plain);
    for (const auto* name : {"default", "quality"}) {
        const auto e = rd::resolve(rd::scan({"--profile", name, "--decode", "64"}), empty);
        CHECK(e.product && e.product->find("pf_wmma")->value == "0");
        CHECK(exports(e) == normal_exports);
        // Exact defaults and inspection lines are unchanged; only the requested profile receipt is appended.
        CHECK(rd::print(e) == rd::print(plain) + e.product->describe());
        CHECK(e.product->quality_fallback() == (std::string(name) == "quality"));
    }
    // pf_wmma is qualified for fast (gate v2 8K route replay) but runs only where its band row covers a known pair
    // execution: with no device or prompt known (startup) the cell is lowered to the exact cores and exports nothing.
    auto fast = rd::resolve(rd::scan({"--profile", "fast", "--decode", "64"}), empty);
    CHECK(fast.product && fast.product->find("pf_wmma")->status == profile::Status::pending);
    CHECK(fast.product->find("pf_wmma")->ladder_lowered);
    CHECK(fast.product->find("pf_wmma")->value == "0");
    // The per-prompt scope opens the bundle; the only switch FAST exports at startup is its BF16 prefill wire.
    auto fast_exports = normal_exports;
    fast_exports["STRIX_GLM_PF_WIRE_BF16"] = "1";
    CHECK(fast.wire_bf16_profile && exports(fast) == fast_exports);
    CHECK(fast.product->qualification() == "qualified");
    CHECK(rd::print(fast).find("profile lever pf_wmma 1") == std::string::npos);
    {
        // Besides the profile receipt, the inspection lines differ from the plain run only in the wire line.
        const std::string off_line = "effective prefill-wire=fp32 (default)\n";
        const std::string on_line =
            "effective prefill-wire=glm-pf-wire-bf16-v1 (layer AG/RS BF16, final hidden FP32; qualification fast-gate-v2-pass) (profile)\n";
        auto expected = rd::print(plain);
        const auto at = expected.find(off_line);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) expected.replace(at, off_line.size(), on_line);
        CHECK(rd::print(fast) == expected + fast.product->describe());
    }
    // Switched off, FAST at startup is the plain run again: nothing exported, the same inspection lines.
    {
        const auto fast_off = rd::resolve(rd::scan({"--profile", "fast", "--decode", "64"}),
                                          lookup(Env{{"STRIX_GLM_PF_WIRE_BF16", "0"}}));
        auto off_exports = exports(fast_off);
        off_exports.erase("STRIX_GLM_PF_WIRE_BF16");
        CHECK(!fast_off.wire_bf16_on && off_exports == normal_exports);
        CHECK(rd::print(fast_off).find("effective prefill-wire=fp32 (explicit)\n") != std::string::npos);
    }
    const auto turbo = rd::resolve(rd::scan({"--profile", "turbo", "--allow-pending", "--decode", "64"}), empty);
    // The independent TURBO candidates stay at their builtin without a timing row.
    CHECK(turbo.product && turbo.product->find("pf_wmma")->value == "0");
    const auto* stored = turbo.product->find("stored_i4");
    CHECK(stored && stored->value == "exl3" && stored->lever->runnable[3]);
    for (const char* lever : {"idxproj_wmma", "router_wmma"})
        CHECK(turbo.product->find(lever) && turbo.product->find(lever)->value == "0");
    CHECK(turbo.product->find("idx_scores") && turbo.product->find("idx_scores")->value == "exact");
    CHECK(exports(turbo).count("STRIX_GLM_MODEL_FORMAT") == 0);
    CHECK(exports(turbo).count("STRIX_IDX_WMMA") == 0);
    const Env explicit_i4{{"STRIX_GLM_MODEL_FORMAT", "fast_i4"}, {"STRIX_GLM_PF_WMMA", "1"}};
    const auto i4 = rd::resolve(rd::scan({"--profile", "turbo"}), lookup(explicit_i4));
    CHECK(i4.product->find("stored_i4") && i4.product->find("stored_i4")->value == "fast_i4");
    CHECK(i4.product->find("pf_wmma")->value == "1");
    for (const char* value : {"0", "1", "", "1tail"}) {
        const Env env{{"STRIX_GLM_PF_WMMA", value}};
        const auto e = rd::resolve(rd::scan({"--profile=fast", "--decode", "64"}), lookup(env));
        CHECK(e.product->find("pf_wmma")->value == value);
        CHECK(e.product->find("pf_wmma")->status == (std::string(value) == "0" ? profile::Status::off : profile::Status::explicit_env));
        CHECK(exports(e).count("STRIX_GLM_PF_WMMA") == 0); // explicit env is never rewritten
    }
    for (const auto& args : {std::vector<std::string>{"--profile", "fast", "--baseline"},
                             std::vector<std::string>{"--baseline", "--profile=fast"}}) {
        const auto e = rd::resolve(rd::scan(args), empty);
        CHECK(e.product->find("pf_wmma")->value == "0");
        CHECK(exports(e) == exports(rd::resolve(rd::scan({"--baseline"}), empty)));
        const Env explicit_on{{"STRIX_GLM_PF_WMMA", "1"}};
        CHECK(rd::resolve(rd::scan(args), lookup(explicit_on)).product->find("pf_wmma")->value == "1");
    }
    const Env baseline_env{{"STRIX_GLM_BASELINE", "1"}};
    CHECK(rd::resolve(rd::scan({"--profile", "fast"}), lookup(baseline_env)).product->find("pf_wmma")->value == "0");
    std::vector<std::string> args{"--profile", "--profile=fast", "--decode", "64"};
    profile::Inputs input;
    profile::take_options(rd::product_profile_engine, args, input);
    CHECK(input.profile == profile::Name::fast);
    CHECK((args == std::vector<std::string>{"--profile", "--decode", "64"}));
    CHECK(rd::scan({"--profile", "--profile", "fast", "--decode", "64"}).decode);
    for (const auto& invalid : {std::vector<std::string>{"--profile", "fastt"},
                                std::vector<std::string>{"--profile", "fast", "--profile", "default"}}) {
        bool refused = false;
        try { (void)rd::scan(invalid); } catch (const std::invalid_argument&) { refused = true; }
        CHECK(refused);
    }
    // The apps' argument boundary: a launch with no tier word resolves the model preset (FAST), as an explicit
    // '--profile fast' does. scan() itself keeps the default column (plain above).
    using Args = std::vector<std::string>;
    CHECK(rd::kImplicitProfile == "fast");
    CHECK((rd::with_model_preset({"--decode", "64"}, empty) == Args{"--decode", "64", "--profile", "fast"}));
    CHECK(rd::print(rd::resolve(rd::scan(rd::with_model_preset({"--decode", "64"}, empty)), empty)) == rd::print(fast));
    // The bare kernel-timing switch is not a tier word.
    CHECK(rd::scan(rd::with_model_preset({"--profile", "--decode", "64"}, empty)).product.profile == profile::Name::fast);
    for (const auto& kept : {Args{"--profile", "exact", "--decode", "64"}, Args{"--profile", "default"},
                             Args{"--profile=quality"}, Args{"--profile", "fast"}, Args{"--decode", "64", "--profile=turbo"},
                             Args{"--decode", "64", "--baseline"}, Args{"--g4", "8"}, Args{"--idcheck", "2"},
                             Args{"--g3", "tokens.u32"}})
        CHECK(rd::with_model_preset(kept, empty) == kept);
    CHECK((rd::with_model_preset({"--decode", "64"}, lookup(baseline_env)) == Args{"--decode", "64"}));
}

// The MTP default goes through the shared speculation resolver with GLM's precedence kept: --no-mtp / STRIX_MTP=0
// win over everything, an explicit request beats --baseline, and the model's policy row is the default.
void test_glm_speculation_default_table() {
    rd::ModelFacts facts;
    facts.mtp_complete = true;
    const auto resolved = [&facts](std::vector<std::string> args, const Env& env) {
        args.insert(args.begin(), {"--decode", "64"});
        return rd::resolve(rd::scan(args), lookup(env), facts);
    };
    const Env absent, mtp_off{{"STRIX_MTP", "0"}}, mtp_word_off{{"STRIX_MTP", "off"}},
        spec_on{{"STRIX_GLM_MTP_SPEC", "1"}}, spec_off{{"STRIX_GLM_MTP_SPEC", "0"}};
    const auto plain = resolved({}, absent);
    CHECK(plain.mtp_spec_candidate && plain.mtp_spec.value == "1" && plain.mtp_spec.source == "default");
    CHECK(!resolved({"--no-mtp"}, absent).mtp_spec_candidate);
    CHECK(resolved({"--no-mtp"}, absent).mtp_spec.source == "explicit");
    CHECK(!resolved({}, mtp_off).mtp_spec_candidate);
    CHECK(!resolved({}, mtp_word_off).mtp_spec_candidate);
    CHECK(!resolved({"--mtp-spec", "1", "--no-mtp"}, absent).mtp_spec_candidate);
    CHECK(!resolved({"--mtp-spec", "1"}, mtp_off).mtp_spec_candidate);
    CHECK(!resolved({"--baseline"}, absent).mtp_spec_candidate);
    CHECK(resolved({"--baseline", "--mtp-spec", "1"}, absent).mtp_spec_candidate);
    CHECK(resolved({"--baseline"}, spec_on).mtp_spec_candidate);
    CHECK(!resolved({"--mtp-spec", "0"}, absent).mtp_spec_candidate);
    CHECK(!resolved({}, spec_off).mtp_spec_candidate);
    CHECK(resolved({"--mtp-spec", "0"}, absent).mtp_spec.source == "explicit");
    // The layer-45 asset check still gates an explicit request.
    facts.mtp_complete = false;
    const auto missing = resolved({"--mtp-spec", "1"}, absent);
    CHECK(missing.mtp_spec_candidate && missing.mtp_spec.value == "0" && missing.mtp.value == "0");
}

void test_glm_idcheck_turbo_fallback() {
    const auto request = rd::scan({"--world", "2", "--profile", "turbo", "--idcheck", "8"});
    const Env absent;
    const auto effective = rd::resolve(request, lookup(absent));
    CHECK(effective.prefill == "ref");
    CHECK(!rd::has_config_agreement(request.world, request.xch, request.decode, request.reference_gate, false));
    for (const auto* lever : {"pf_wmma", "mla_wmma", "kda_wmma", "attn_wmma"})
        CHECK(effective.product->find(lever)->value == "0");
    CHECK(!exports(effective).contains("STRIX_GLM_PF_WMMA"));

    const Env forced{{"STRIX_GLM_PF_WMMA", "1"}};
    const auto explicit_run = rd::resolve(request, lookup(forced));
    CHECK(explicit_run.product->find("pf_wmma")->value == "1");
    CHECK(explicit_run.product->find("pf_wmma")->status == profile::Status::explicit_env);
}

void test_glm_turbo_pair_and_scope() {
    strix::device::Visible device;
    device.integrated = true;
    device.name = "AMD Radeon 8060S Graphics";
    device.arch = "gfx1151";
    struct Stream { std::string xdomain; double link_gbps; };
    std::array<Stream, 4> link{};
    for (unsigned i = 0; i < 4; ++i) {
        link[i].xdomain = std::to_string(i % 2U);
        link[i].link_gbps = 40.0;
    }
    CHECK(rd::measured_prefill_pair(device, link, false));
    CHECK(!rd::measured_prefill_pair(device, link, true));  // 2x2x40+direct has no timing receipt
    link[3].link_gbps = 20.0;
    CHECK(!rd::measured_prefill_pair(device, link, false));
    link[3].link_gbps = 40.0;
    device.name = "Radeon 8060S Graphics";  // the nodes' default runtime omits the vendor prefix (turn glm_bind-cli)
    CHECK(rd::measured_prefill_pair(device, link, false));
    device.name = "AMD Radeon 8060S Graphicsx";
    CHECK(!rd::measured_prefill_pair(device, link, false));
    device.name = "unmeasured gfx1151";
    CHECK(!rd::measured_prefill_pair(device, link, false));
    device.name = "Radeon 8060S Graphics";
    // The layout is part of the execution key; the literal-row layout spells the historical settings constants.
    CHECK(rd::prefill_settings(rd::kMeasuredPrefillLayouts[0], true) == rd::kTurboPrefillSettings);
    CHECK(rd::prefill_settings(rd::kMeasuredPrefillLayouts[0], false) == rd::kFullScratchPrefillSettings);
    CHECK(rd::prefill_link(link, false) == "usb4-host-2x2x40");
    // USB4 layout 2bq: one host stream per cable (data1 is gpu_direct). Both host and +direct (--transport usb4gpu)
    // layouts are measured with distinct execution keys (no literal row timed on layout 1 matches them).
    std::array<Stream, 2> link2bq{{{"0", 40.0}, {"1", 40.0}}};
    CHECK(rd::measured_prefill_pair(device, link2bq, false));
    CHECK(rd::measured_prefill_pair(device, link2bq, true));
    CHECK(rd::prefill_link(link2bq, false) == "usb4-host-2x1x40");
    CHECK(rd::prefill_link(link2bq, true) == "usb4-host-2x1x40+direct");
    CHECK(rd::prefill_settings(rd::prefill_link(link2bq, false), true) != rd::kTurboPrefillSettings);
    CHECK(rd::prefill_settings(rd::prefill_link(link2bq, true), true) !=
          rd::prefill_settings(rd::prefill_link(link2bq, false), true));
    CHECK(rd::single_lane_prefill(true, 8192, 8448, 8192, 64, true, rd::prefill_link(link2bq, false)).link == "usb4-host-2x1x40");
    CHECK(rd::single_lane_prefill(true, 8192, 8448, 8192, 64, true, rd::prefill_link(link2bq, true)).link == "usb4-host-2x1x40+direct");
    // The same host route with both cables negotiated at 20 Gb/s: a measured layout with its own key; +direct is not.
    std::array<Stream, 2> link2bq20{{{"0", 20.0}, {"1", 20.0}}};
    CHECK(rd::measured_prefill_pair(device, link2bq20, false));
    CHECK(!rd::measured_prefill_pair(device, link2bq20, true));  // 2x1x20+direct has no timing receipt
    CHECK(rd::prefill_link(link2bq20, false) == "usb4-host-2x1x20");
    CHECK(rd::prefill_settings(rd::prefill_link(link2bq20, false), true) != rd::prefill_settings("usb4-host-2x1x40", true));
    // Single-cable, uneven, mixed-rate, and unknown layouts decline for both host and +direct.
    std::array<Stream, 1> one_cable{{{"0", 40.0}}};
    CHECK(!rd::measured_prefill_pair(device, one_cable, false));
    CHECK(!rd::measured_prefill_pair(device, one_cable, true));
    std::array<Stream, 3> uneven{{{"0", 40.0}, {"0", 40.0}, {"1", 40.0}}};
    CHECK(!rd::measured_prefill_pair(device, uneven, false));
    CHECK(!rd::measured_prefill_pair(device, uneven, true));
    std::array<Stream, 2> mixed_rate{{{"0", 40.0}, {"1", 20.0}}};
    CHECK(!rd::measured_prefill_pair(device, mixed_rate, false));
    CHECK(!rd::measured_prefill_pair(device, mixed_rate, true));
    std::array<Stream, 2> unknown_xdomain{{{"", 40.0}, {"1", 40.0}}};
    CHECK(!rd::measured_prefill_pair(device, unknown_xdomain, false));
    CHECK(!rd::measured_prefill_pair(device, unknown_xdomain, true));
    std::array<Stream, 0> empty_streams{};
    CHECK(!rd::measured_prefill_pair(device, empty_streams, false));
    CHECK(!rd::measured_prefill_pair(device, empty_streams, true));
    // RoCE v2 25 Gb/s RDMA with GPU-direct is a measured layout with its own execution key; host-only and other
    // unmeasured RDMA rates decline.
    const auto rdma25_direct = strix::dist::classify_rdma_link(25U, true);
    CHECK(rd::measured_prefill_pair(device, rdma25_direct));
    CHECK(rd::prefill_link(rdma25_direct) == "rdma-host-25+direct");
    CHECK(rd::prefill_settings(rd::prefill_link(rdma25_direct), true) != rd::kTurboPrefillSettings);
    CHECK(rd::single_lane_prefill(true, 8192, 8448, 8192, 64, true, rd::prefill_link(rdma25_direct)).link ==
          "rdma-host-25+direct");
    CHECK(!rd::measured_prefill_pair(device, strix::dist::classify_rdma_link(25U, false)));
    CHECK(!rd::measured_prefill_pair(device, strix::dist::classify_rdma_link(100U, true)));
    CHECK(!rd::measured_prefill_pair(device, strix::dist::classify_rdma_link(0U, true)));

    for (const bool peer_admitted : {false, true}) {
        bool admitted = true;
        const auto result = rd::startup_agreement({1, 0, 8192, 64, 36864, 0, 1, 9}, false, true,
            [&](auto*, unsigned n, auto& ctl) {
                if (n == 8) {
                    CHECK(ctl.replay_flag == 1U);
                    if (peer_admitted) ctl.replay_flag |= 2U;
                }
            }, &admitted, 0);
        CHECK(result.eligible && result.rows == 8192);
        CHECK(admitted == peer_admitted);
    }

    namespace pf = strix::glm::pf;
    const bool base = pf::wmma_x::enabled();
    const bool mla = pf::mla_wmma::enabled();
    const bool kda = pf::kda_wmma::enabled();
    const bool attn = pf::attn_wmma::enabled();
    {
        const pf::wmma_x::ProfileScope scope(true);
        CHECK(pf::wmma_x::enabled() && pf::mla_wmma::enabled() &&
              pf::kda_wmma::enabled() && pf::attn_wmma::enabled());
    }
    CHECK(pf::wmma_x::enabled() == base && pf::mla_wmma::enabled() == mla &&
          pf::kda_wmma::enabled() == kda && pf::attn_wmma::enabled() == attn);
}

void test_glm_inherited_wmma() {
    using profile::Status;
    const auto turbo = rd::scan({"--profile", "turbo", "--allow-pending"});
    auto baseline = turbo;
    baseline.baseline_flag = true;
    struct Case {
        const rd::Request& request;
        const char* umbrella;
        bool on;
    };
    for (const Case& arm : {Case{turbo, nullptr, false}, Case{baseline, nullptr, false},
                            Case{turbo, "0", false}, Case{turbo, "1", true}, Case{baseline, "1", true},
                            Case{turbo, "", false}, Case{turbo, "1tail", false}}) {
        for (const char* value : {static_cast<const char*>(nullptr), "", "0", "1"}) {
            Env env;
            if (arm.umbrella) env["STRIX_GLM_PF_WMMA"] = arm.umbrella;
            if (value) {
                for (const char* key : {"STRIX_GLM_PF_MLA_WMMA", "STRIX_GLM_PF_KDA_WMMA", "STRIX_GLM_PF_ATTN_WMMA"})
                    env[key] = value;
            }
            const bool inherited = value == nullptr || *value == '\0';
            const std::string expected = (inherited ? arm.on : *value == '1') ? "1" : "0";
            const auto effective = rd::resolve(arm.request, lookup(env));
            const auto exported = exports(effective);
            const auto printed = rd::print(effective);
            if (arm.request.baseline_flag) CHECK(printed.find("strix-ladder/v1 pf_wmma ") == std::string::npos);
            for (const char* key : {"mla_wmma", "kda_wmma", "attn_wmma"}) {
                const auto* entry = effective.product->find(key);
                CHECK(entry && entry->value == expected);
                CHECK(printed.find(std::string("profile lever ") + key + " " + expected + " (") != std::string::npos);
                if (entry) {
                    CHECK(!exported.contains(std::string(entry->lever->env)));
                    if (!inherited) CHECK(entry->status == (expected == "1" ? Status::explicit_env : Status::off));
                    if (inherited && arm.on) {
                        CHECK(entry->ladder.empty() && !entry->ladder_lowered);
                        CHECK(entry->reason == "inherits pf_wmma");
                    }
                }
            }
        }
        Env legacy{{"STRIX_GLM_PF_MLA_WMMA", "off"}};
        if (arm.umbrella) legacy["STRIX_GLM_PF_WMMA"] = arm.umbrella;
        const auto effective = rd::resolve(arm.request, lookup(legacy));
        const auto* mla = effective.product->find("mla_wmma");
        CHECK(mla && mla->value == (arm.on ? "1" : "0"));
        CHECK(mla && mla->status == (arm.on ? Status::explicit_env : Status::off));
    }
}

void test_glm_exact_index_score_routes() {
    const auto fast = rd::scan({"--profile", "fast"});
    for (const char* setting : {static_cast<const char*>(nullptr), "", "exact", "0", "f16"}) {
        // The BF16 prefill wire, a FAST default of this route, is switched off: these rows isolate the index scores.
        Env env{{"STRIX_GLM_PF_WIRE_BF16", "0"}};
        if (setting) env["STRIX_IDX_WMMA"] = setting;
        const std::string expected = (setting && *setting) ? setting : "exact";
        const auto effective = rd::resolve(fast, lookup(env));
        const auto* entry = effective.product->find("idx_scores");
        CHECK(entry && entry->value == expected);
        CHECK(rd::print(effective).find("profile lever idx_scores " + expected + " (") != std::string::npos);
        const bool exact = expected != "f16";
        CHECK((effective.product->tier_notice().find("runs the exact column") != std::string::npos) == exact);
        CHECK((effective.product->qualification() == "qualified") == exact);
        CHECK(!exports(effective).contains("STRIX_IDX_WMMA"));
    }
}

void test_common_profile_admission() {
    // Synthetic levers, never applied to the GLM process environment or rank CLI.
    const auto levers = [] {
        std::vector<profile::Lever> rows;
        for (const char* key : {"qualified", "pending", "unavailable", "provisional", "provisional-unavailable"}) {
            profile::Lever row;
            row.name = key;
            row.env = key;
            row.option = "--lever";
            row.builtin = "0";
            row.off = "0";
            row.value = {"0", "1", ""};
            row.kind = profile::Kind::bit_changing;
            row.target = "candidate";
            row.identity = {{{"0", "v1"}, {"1", "v1"}}};
            rows.push_back(row);
        }
        rows[0].ready[1] = true;
        rows[1].runnable[1] = true;
        rows[3].runnable[1] = true;
        rows[3].provisional[1] = true;
        rows[4].provisional[1] = true;
        return rows;
    }();
    // Each row names its reference (every lever in table order: earlier cells at FAST, later ones at their incumbent
    // FAST value). Both timed cells are timed over the default FAST execution and over the --allow-pending one, where
    // the benchmark cells pending and provisional run.
    constexpr std::array timing{
        profile::LadderRow{"qualified", "1", profile::Name::fast, profile::Phase::prefill, "fixture",
                           1, 4096, 1, 1, 1.10, 0.02, "fixture/qualified", false, {}, {},
                           "ladder-arm/v4;fixture-exec;qualified=0{v1},pending=0{v1},unavailable=0{v1},provisional=0{v1},provisional-unavailable=0{v1};candidate=qualified=1{v1};tier=fast"},
        profile::LadderRow{"provisional", "1", profile::Name::fast, profile::Phase::prefill, "fixture",
                           1, 4096, 1, 1, 1.10, 0.02, "fixture/provisional", false, {}, {},
                           "ladder-arm/v4;fixture-exec;qualified=1{v1},pending=0{v1},unavailable=0{v1},provisional=0{v1},provisional-unavailable=0{v1};candidate=provisional=1{v1};tier=fast"},
        profile::LadderRow{"provisional", "1", profile::Name::fast, profile::Phase::prefill, "fixture",
                           1, 4096, 1, 1, 1.10, 0.02, "fixture/provisional-with-pending", false, {}, {},
                           "ladder-arm/v4;fixture-exec;qualified=1{v1},pending=1{v1},unavailable=0{v1},provisional=0{v1},provisional-unavailable=0{v1};candidate=provisional=1{v1};tier=fast"},
        // Under --allow-pending the later benchmark cells (pending, provisional) run, so the earlier cell extends that
        // execution and needs its own row there.
        profile::LadderRow{"qualified", "1", profile::Name::fast, profile::Phase::prefill, "fixture",
                           1, 4096, 1, 1, 1.10, 0.02, "fixture/qualified-with-pending", false, {}, {},
                           "ladder-arm/v4;fixture-exec;qualified=0{v1},pending=1{v1},unavailable=0{v1},provisional=1{v1},provisional-unavailable=0{v1};candidate=qualified=1{v1};tier=fast"}};
    const profile::Engine engine{"glm-host-test", "ALLOW_PENDING", levers, false, {}, {}, {}, timing};
    const Env absent;
    profile::Inputs input;
    input.env = lookup(absent);
    input.regime = {profile::Phase::prefill, 8, 1, "fixture"};
    const auto standard = profile::resolve(engine, input);
    CHECK(standard.profile == profile::Name::standard);
    CHECK(standard.qualification() == "qualified");
    CHECK(standard.notices().empty());
    unsigned exports = 0;
    profile::apply(standard, [&](const char*, const char*) { ++exports; return true; });
    CHECK(exports == 0);
    for (const auto& entry : standard.entries) {
        CHECK(entry.value == "0" && entry.status == profile::Status::builtin);
    }
    input.profile = profile::Name::fast;
    const auto unmeasured = profile::resolve(engine, input);
    CHECK(unmeasured.find("qualified")->status == profile::Status::pending);
    CHECK(unmeasured.find("provisional")->status == profile::Status::pending);
    input.regime = {profile::Phase::prefill, 4096, 1, "fixture", "fixture-exec"};
    auto fast = profile::resolve(engine, input);
    CHECK(fast.find("qualified")->status == profile::Status::set);
    CHECK(fast.find("pending")->status == profile::Status::pending);
    CHECK(fast.find("pending")->value == "0" && fast.find("pending")->target == "candidate");
    CHECK(fast.find("unavailable")->status == profile::Status::pending);
    CHECK(fast.find("provisional")->status == profile::Status::provisional);
    CHECK(fast.find("provisional-unavailable")->status == profile::Status::pending);
    CHECK(fast.qualification() == "qualification in progress: provisional");
    Env applied;
    profile::apply(fast, [&](const char* key, const char* value) { applied[key] = value; return true; });
    CHECK((applied == Env{{"qualified", "1"}, {"provisional", "1"}}));
    for (bool env_allow : {false, true}) {
        const Env env = env_allow ? Env{{"ALLOW_PENDING", "1"}} : Env{};
        input.env = lookup(env);
        input.allow_pending = !env_allow;
        const auto allowed = profile::resolve(engine, input);
        CHECK(allowed.allow_pending);
        CHECK(allowed.find("pending")->value == "1");
        CHECK(allowed.find("pending")->status == profile::Status::unqualified);
        CHECK(allowed.find("pending")->ladder.find("unqualified benchmark opt-in") != std::string::npos);
        CHECK(allowed.find("unavailable")->status == profile::Status::pending);
        CHECK(allowed.find("provisional")->status == profile::Status::provisional);
        CHECK(allowed.find("provisional-unavailable")->status == profile::Status::pending);
        CHECK(allowed.qualification() == "qualification in progress: provisional; unqualified: pending");
    }
    const Env explicit_env{{"qualified", "env-value"}, {"pending", ""}, {"unavailable", "0"}};
    input.env = lookup(explicit_env);
    input.allow_pending = false;
    fast = profile::resolve(engine, input);
    CHECK(fast.find("qualified")->value == "env-value");
    CHECK(fast.find("qualified")->status == profile::Status::explicit_env);
    CHECK(fast.find("pending")->value.empty() && fast.find("pending")->status == profile::Status::explicit_env);
    CHECK(fast.find("unavailable")->status == profile::Status::off);
    input.cli = {{"qualified", "cli-value"}};
    fast = profile::resolve(engine, input);
    CHECK(fast.find("qualified")->value == "cli-value");
    CHECK(fast.find("qualified")->status == profile::Status::explicit_cli);
    input.cli = {{"qualified", "0"}};
    CHECK(profile::resolve(engine, input).find("qualified")->status == profile::Status::off);
    input.cli.clear();
    input.env = lookup(absent);
    input.profile = profile::Name::quality;
    const auto quality = profile::resolve(engine, input);
    CHECK(quality.quality_fallback() && quality.notices().size() == 1);
    for (const auto& entry : quality.entries) CHECK(entry.value == "0");
    bool refused = false;
    try { (void)profile::parse("unsupported"); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
}

void test_partial_receipt() {
    const Env absent;
    const auto e = rd::resolve(rd::scan({"--decode", "64"}), lookup(absent));
    const auto receipt = rd::host_receipt(e);
    CHECK(receipt.engine == "glm" && receipt.implementation == "strix-glm5-rank");
    CHECK(receipt.identity.arithmetic_contract.find("glm_math.hpp") != std::string::npos);
    CHECK(receipt.identity.arithmetic_contract.find("ascending fmaf chain") != std::string::npos);
    CHECK(receipt.identity.reduction_plan == "r1b" && receipt.identity.prefill_lineage == "gemv");
    CHECK(receipt.identity.model_sha256.empty() && receipt.identity.pack_hash.empty());
    CHECK(receipt.identity.table_hash.empty() && receipt.identity.state_format.empty());
    CHECK(receipt.build.empty() && receipt.kernel.empty() && receipt.device.empty() && receipt.topology.empty());
    CHECK(receipt.digests.empty());
    CHECK(receipt.witness() == "strix-engine-witness " + receipt.json() + "\n");
    CHECK(receipt.json().find("\"model_sha256\":\"\"") != std::string::npos);
    CHECK(receipt.json().find("\"device\":\"\"") != std::string::npos);
    const auto r1 = rd::host_receipt(rd::resolve(rd::scan({"--identity", "r1"}), lookup(absent)));
    const auto all = rd::host_receipt(rd::resolve(rd::scan({"--identity", "r1b-all"}), lookup(absent)));
    CHECK(r1.identity.arithmetic_contract == receipt.identity.arithmetic_contract);
    CHECK(r1.identity.reduction_plan == "r1");
    CHECK(all.identity.reduction_plan == "r1b-all" && all.identity.prefill_lineage == "ref");
    CHECK(r1.identity.id() != receipt.identity.id() && all.identity.id() != receipt.identity.id());
    const Env explicit_identity{{"STRIX_GLM_IDENTITY", "r1"}};
    const auto explicit_r1 = rd::host_receipt(rd::resolve(rd::scan({"--identity", "r1b"}), lookup(explicit_identity)));
    CHECK(explicit_r1.identity.id() == r1.identity.id());
    const auto ref = rd::host_receipt(rd::resolve(rd::scan({"--prefill", "ref"}), lookup(absent)));
    CHECK(ref.identity.id() != receipt.identity.id());
    CHECK(rd::print(e).find("strix-engine-witness") == std::string::npos);
}
}  // namespace

void test_kv_shard_draft() {
    rd::Request request{};
    request.decode = true;
    request.mtp = false;
    request.mtp_spec = false;
    request.prefill = "gemv";
    request.product.profile = profile::Name::fast;  // the sharded layout is a FAST identity (test_kv_shard_tier_matrix)
    const Env absent, off{{"STRIX_GLM_KV_SHARD", "0"}}, on{{"STRIX_GLM_KV_SHARD", "1"}};
    const auto original = rd::resolve(request, lookup(absent));
    const auto disabled = rd::resolve(request, lookup(off));
    const auto sharded = rd::resolve(request, lookup(on));
    CHECK(rd::print(original) == rd::print(disabled));
    CHECK(rd::host_receipt(original).json() == rd::host_receipt(disabled).json());
    CHECK(!original.kv_shard && sharded.kv_shard);
    CHECK(sharded.decode_xch.value == "xfer" && sharded.decode_xch.source == "kv-shard-draft");
    CHECK(rd::print(sharded).find(strix::glm::kvshard::numerical_identity) != std::string::npos);
    const auto shard_receipt = rd::host_receipt(sharded);
    CHECK(shard_receipt.identity.reduction_plan ==
          sharded.identity.value + ";" + strix::glm::kvshard::numerical_identity);
    CHECK(shard_receipt.identity.state_format.find("layout=474c4d4b56533033") != std::string::npos);
    CHECK(shard_receipt.identity.prefill_lineage.find("layout 474c4d4b56533033") != std::string::npos);
    auto legacy_identity = shard_receipt.identity;
    legacy_identity.reduction_plan = sharded.identity.value + ";glm-dsa-kvshard-rank01-fp32-v2-declaredexp-FAST";
    CHECK(legacy_identity.id() != shard_receipt.identity.id());
    for (const std::string route : {"comm", "xfer"}) {
        auto explicit_request = request;
        explicit_request.decode_xch = route;
        const auto explicit_route = rd::resolve(explicit_request, lookup(on));
        CHECK(explicit_route.decode_xch.value == route && explicit_route.decode_xch.source == "explicit");
    }
    const Env explicit_xfer{{"STRIX_GLM_KV_SHARD", "1"}, {"STRIX_GLM_DECODE_XCH", "xfer"}};
    CHECK(rd::resolve(request, lookup(explicit_xfer)).decode_xch.value == "xfer");
    CHECK(rd::host_receipt(sharded).identity.id() != rd::host_receipt(original).identity.id());
    CHECK(!rd::host_receipt(sharded).identity.state_format.empty());
    request.mtp = true;
    bool rejected = false;
    try { (void)rd::resolve(request, lookup(on)); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

// G06: STRIX_GLM_KV_SHARD x tier. The sharded layout is a FAST identity, so only FAST and TURBO (baseline off) admit
// it: an explicit 1 is refused under EXACT and QUALITY, and auto there keeps the replicated layouts only. 0 is the
// unchanged replicated run at every tier.
void test_kv_shard_tier_matrix() {
    struct Tier {
        const char* word;
        bool fast;
    };
    for (const Tier tier : {Tier{nullptr, false}, Tier{"exact", false}, Tier{"quality", false}, Tier{"fast", true},
                            Tier{"turbo", true}}) {
        for (const bool baseline : {false, true}) {
            std::vector<std::string> args{"--decode", "1", "--mtp", "0", "--mtp-spec", "0", "--prefill", "gemv"};
            if (tier.word != nullptr) args.insert(args.end(), {"--profile", tier.word});
            if (baseline) args.emplace_back("--baseline");
            const bool admits = tier.fast && !baseline;
            for (const char* value : {"0", "1", "auto"}) {
                const Env env{{"STRIX_GLM_KV_SHARD", value}};
                const std::string_view v = value;
                bool refused = false;
                rd::Effective e;
                try { e = rd::resolve(rd::scan(args), lookup(env)); }
                catch (const std::invalid_argument& error) {
                    refused = true;
                    CHECK(std::string(error.what()).find(strix::glm::kvshard::numerical_identity) != std::string::npos);
                }
                CHECK(refused == (v == "1" && !admits));
                if (refused) continue;
                CHECK(e.kv_shard_fast == admits);
                CHECK(e.kv_shard == (v == "1"));
                CHECK(e.kv_shard_auto == (v == "auto"));
                const auto text = rd::print(e);
                if (v == "auto") {
                    CHECK((text.find("replicated layouts only") != std::string::npos) == !admits);
                    CHECK((text.find("pending calibrated load") != std::string::npos) == admits);
                }
                if (v == "0") CHECK(text.find("effective kv-shard") == std::string::npos);
                CHECK((text.find(std::string("effective kv-shard=") + strix::glm::kvshard::numerical_identity) !=
                       std::string::npos) == (v == "1"));
            }
        }
    }
}

void test_kv_shard_speed_contract() {
    namespace k = strix::glm::kvshard;
    namespace mem = strix::glm::engine::mem;
    static_assert(k::prepare_bytes(0) == 65592);
    static_assert(k::prepare_bytes(8192 / 4) == 69688);  // wire v2: ceil(2048 / 2) owned key words (v1 73784)
    CHECK(k::decode_capacity(65536) == 98360); // wire v2 owned keys (v1 131128)
    static_assert(k::partial_bytes == 65848);
    CHECK(k::decode_capacity(0) >= k::partial_bytes);
    const auto header = k::decode_header(9, 4, 65535, false, 16384);
    CHECK(header.epoch == 9 && header.position == 65535 && header.pools == 16384 && header.phase == 2);

    // A synthetic memory-plan boundary, not a device capacity claim: the
    // replicated cache crosses RAM headroom; its owned-pool plan still fits.
    mem::Snapshot s;
    s.meminfo_ok = s.cma_free_ok = s.zoneinfo_ok = true;
    s.mem_available = 10 * mem::kGiB;
    const mem::Margins margins{mem::kGiB, mem::kGiB};
    auto fits = [&](std::uint64_t context, bool shard) {
        const auto tokens = shard ? k::storage_tokens(context) : context;
        return mem::fits({{"resident weights and work", 8 * mem::kGiB, 0},
                          {"DSA history", tokens * 4096, 0}}, s, margins);
    };
    CHECK(!k::auto_shard(fits(8192, false), fits(8192, false)));
    CHECK(!k::auto_shard(fits(65536, false), fits(65536, false)));
    CHECK(fits(262144, false)); // exactly at the budget is admitted
    CHECK(k::auto_shard(fits(262152, false), fits(262152, false)));
    CHECK(fits(262152, true));
    CHECK(k::auto_shard(true, false) && k::auto_shard(false, true));
    s.meminfo_ok = false;
    CHECK(!fits(8192, false)); // unavailable telemetry cannot establish a fit

    rd::Request r;
    r.decode = true; r.mtp = false; r.mtp_spec = false; r.prefill = "gemv";
    r.product.profile = profile::Name::fast;
    const Env automatic{{"STRIX_GLM_KV_SHARD", "auto"}};
    const auto e = rd::resolve(r, lookup(automatic));
    CHECK(e.kv_shard_auto && !e.kv_shard);
    CHECK(rd::print(e).find("pending calibrated load + unified prefill admission") != std::string::npos);
    const Env invalid{{"STRIX_GLM_KV_SHARD", "typo"}};
    bool rejected = false;
    try { (void)rd::resolve(r, lookup(invalid)); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

void test_weight_only_requests() {
    const Env absent;
    CHECK(!rd::resolve(rd::scan({}), lookup(absent)).product);
    const auto verify = [&](const std::vector<std::string>& args, const Env& env) {
        const auto effective = rd::resolve(rd::scan(args), lookup(env));
        CHECK(effective.product.has_value());
        if (effective.product) CHECK(!effective.product->weights.honoured());
        bool refused = false;
        try { rd::apply_env(effective, [](const char*, const char*) {}); }
        catch (const std::invalid_argument&) { refused = true; }
        CHECK(refused);
    };
    verify({"--turbo-weights", "onfly"}, absent);
    verify({}, {{"STRIX_TURBO_WEIGHTS", "onfly"}});
    verify({"--turbo-weight-bits=4"}, absent);
    verify({}, {{"STRIX_TURBO_WEIGHT_BITS", "4"}});
    verify({"--turbo-weights-pack", "pack.bin"}, absent);
    verify({}, {{"STRIX_TURBO_WEIGHTS_PACK", "pack.bin"}});
    const Env inherited{{"STRIX_TURBO_WEIGHTS", "onfly"}};
    const auto native = rd::resolve(rd::scan({"--turbo-weights", "native"}), lookup(inherited));
    CHECK(native.product && native.product->weights.honoured());
    const Env empty{{"STRIX_TURBO_WEIGHTS", ""}};
    CHECK(!rd::resolve(rd::scan({}), lookup(empty)).product);
}

// G10: the BF16 wire rides on the sequence-parallel exchange only, so the resolver, the pf-seqpar receipt and the engine
// share one eligibility rule (prefill_seqpar_decline). KV_SHARD=auto, max_rows 1 and an external exchange never install
// that exchange: an explicit 1 is refused before load and the tier default declines with the actual route reason,
// instead of advertising BF16 in the receipt while SeqparExchange never runs.
void test_prefill_wire_seqpar_route() {
    struct Case {
        std::vector<std::string> args;
        Env env;
        const char* reason;
    };
    const std::vector<Case> cases{
        {{"--decode", "1", "--mtp", "0", "--mtp-spec", "0", "--prefill", "gemv"}, {{"STRIX_GLM_KV_SHARD", "auto"}}, "kv-shard policy"},
        {{"--prefill", "gemv", "--max-rows", "1"}, {}, "max_rows < 2"},
        {{"--prefill", "gemv", "--xch", "xfer"}, {}, "external exchange"},
    };
    for (const char* tier : {"fast", "turbo"}) {
        for (const auto& c : cases) {
            auto args = c.args;
            args.insert(args.end(), {"--profile", tier});
            // Tier default: declined to FP32, with the route's reason recorded.
            const auto declined = rd::resolve(rd::scan(args), lookup(c.env));
            CHECK(!declined.wire_bf16_on && !declined.wire_bf16_profile && declined.wire_bf16_qualification == "none");
            CHECK(declined.product && declined.product->find("pf_wire_bf16")->value == "0");
            const auto text = rd::print(declined);
            CHECK(text.find("effective prefill-wire=fp32 (route-declined)") != std::string::npos);
            CHECK(text.find(std::string("effective pf-seqpar=declined (requested auto; ") + c.reason + ")") != std::string::npos);
            bool recorded = false;
            for (const auto& row : declined.product->declines())
                recorded |= row.lever == "pf_wire_bf16" && row.reason.find(c.reason) != std::string::npos;
            CHECK(recorded);
            std::map<std::string, std::string> exported;
            rd::apply_env(declined, [&](const char* key, const char* value) { exported[key] = value; });
            CHECK(!exported.contains("STRIX_GLM_PF_WIRE_BF16"));
            // Explicit 1: refused before load, naming the reason.
            auto env = c.env;
            env["STRIX_GLM_PF_WIRE_BF16"] = "1";
            bool refused = false;
            try { (void)rd::resolve(rd::scan(args), lookup(env)); }
            catch (const std::invalid_argument& error) {
                refused = std::string(error.what()).find(c.reason) != std::string::npos;
            }
            CHECK(refused);
        }
    }
    // The eligible route: the predicate and the receipt agree, and the qualification is derived from the pair table.
    CHECK(rd::prefill_seqpar_decline(2, "comm", false, "gemv", 8192, "auto") == nullptr);
    CHECK(std::string_view(rd::prefill_seqpar_decline(2, "comm", false, "gemv", 8192, "0")).starts_with("disabled"));
    CHECK(std::string_view(rd::prefill_seqpar_decline(1, "comm", false, "gemv", 8192, "auto")) == "requires TP2");
    CHECK(std::string_view(rd::prefill_seqpar_decline(2, "comm", false, "gemv", 8192, "auto", true)) == "direct DeviceExchange");
    CHECK(rd::prefill_seqpar_decline(2, "comm", false, "gemv", 8192, "1", true) == nullptr);
    // Direct DeviceExchange x {fast, turbo}: profile-selected pf_wire_bf16 and turbo decode wire decline cleanly to
    // FP32, while explicit STRIX_GLM_PF_WIRE_BF16=1 is refused unless STRIX_GLM_PF_SEQPAR=1 forces seqpar, and
    // explicit --decode-xch xfer keeps Xfer decode routing.
    for (const char* tier : {"fast", "turbo"}) {
        auto req = rd::scan({"--profile", tier, "--prefill", "gemv"});
        req.direct_available = true;
        const auto declined = rd::resolve(req, lookup(Env{}));
        CHECK(!declined.wire_bf16_on && !declined.wire_bf16_profile && declined.wire_bf16_source == "route-declined");
        CHECK(declined.product && declined.product->find("pf_wire_bf16")->value == "0");
        CHECK(declined.decode_xch.value == "comm" && declined.decode_xch.source == "direct");
        CHECK(!declined.decode_wire.packed());
        bool recorded = false;
        for (const auto& row : declined.product->declines())
            recorded |= row.lever == "pf_wire_bf16" && row.reason.find("direct DeviceExchange") != std::string::npos;
        CHECK(recorded);
        const auto text = rd::print(declined);
        CHECK(text.find("effective prefill-wire=fp32 (route-declined)") != std::string::npos);
        CHECK(text.find("effective pf-seqpar=declined (requested auto; direct DeviceExchange)") != std::string::npos);
        // Explicit STRIX_GLM_PF_WIRE_BF16=1 is still refused under direct unless seqpar is forced.
        bool refused = false;
        try { (void)rd::resolve(req, lookup(Env{{"STRIX_GLM_PF_WIRE_BF16", "1"}})); }
        catch (const std::invalid_argument& e) {
            refused = std::string(e.what()).find("direct DeviceExchange") != std::string::npos;
        }
        CHECK(refused);
        // Explicit STRIX_GLM_PF_SEQPAR=1 restores pf_wire_bf16 under direct.
        const auto forced_seqpar = rd::resolve(req, lookup(Env{{"STRIX_GLM_PF_SEQPAR", "1"}}));
        CHECK(forced_seqpar.wire_bf16_on && forced_seqpar.wire_bf16_profile);
        // Explicit --decode-xch xfer is honored under direct (and keeps turbo i8b64 decode wire).
        auto xfer_req = rd::scan({"--profile", tier, "--prefill", "gemv", "--decode-xch", "xfer"});
        xfer_req.direct_available = true;
        const auto xfer_eff = rd::resolve(xfer_req, lookup(Env{}));
        CHECK(xfer_eff.decode_xch.value == "xfer" && xfer_eff.decode_xch.source == "explicit");
        CHECK(xfer_eff.decode_wire.packed() == (std::string_view(tier) == "turbo"));

        // Post-transport reconciliation (apply_direct_route): declines profile-selected wires after open_pair(),
        // exporting STRIX_GLM_PF_WIRE_BF16=0, while leaving explicit switches armed.
        auto live = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}), lookup(Env{}));
        CHECK(live.wire_bf16_on && live.wire_bf16_profile);
        std::map<std::string, std::string> overwritten;
        rd::apply_direct_route(live, true, [&](const char* k, const char* v) { overwritten[k] = v; }, lookup(Env{}));
        CHECK(!live.wire_bf16_on && !live.wire_bf16_profile && live.wire_bf16_source == "route-declined");
        CHECK(overwritten["STRIX_GLM_PF_WIRE_BF16"] == "0");
        CHECK(live.decode_xch.value == "comm" && !live.decode_wire.packed());
        auto live_explicit = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}),
                                         lookup(Env{{"STRIX_GLM_PF_WIRE_BF16", "1"},
                                                    {"STRIX_GLM_XPORT_FMT", "bf16"},
                                                    {"STRIX_GLM_PAIR_RUN_AHEAD", "1"}}));
        CHECK(live_explicit.pair_run_ahead.on);
        overwritten.clear();
        rd::apply_direct_route(live_explicit, true, [&](const char* k, const char* v) { overwritten[k] = v; },
                               lookup(Env{{"STRIX_GLM_PF_WIRE_BF16", "1"},
                                          {"STRIX_GLM_XPORT_FMT", "bf16"},
                                          {"STRIX_GLM_PAIR_RUN_AHEAD", "1"}}));
        CHECK(live_explicit.wire_bf16_on && !overwritten.contains("STRIX_GLM_PF_WIRE_BF16"));
        CHECK(live_explicit.decode_wire.packed());
        CHECK(!live_explicit.pair_run_ahead.on &&
              live_explicit.pair_run_ahead.reason.rfind("declined: ", 0) == 0);
        // Explicit --decode-xch xfer keeps both decode_xch and pair_run_ahead armed on direct routes.
        auto live_xfer = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv", "--decode-xch", "xfer"}),
                                     lookup(Env{{"STRIX_GLM_PAIR_RUN_AHEAD", "1"}}));
        rd::apply_direct_route(live_xfer, true, [&](const char* k, const char* v) { overwritten[k] = v; },
                               lookup(Env{{"STRIX_GLM_PAIR_RUN_AHEAD", "1"}}));
        CHECK(live_xfer.decode_xch.value == "xfer" && live_xfer.pair_run_ahead.on);
    }
    const auto on = rd::resolve(rd::scan({"--profile", "fast", "--prefill", "gemv"}), lookup(Env{}));
    CHECK(on.wire_bf16_on && on.wire_bf16_qualification == "fast-gate-v2-pass");
    const auto exact = rd::resolve(rd::scan({"--profile", "exact", "--prefill", "gemv"}), lookup(Env{}));
    CHECK(!exact.wire_bf16_on && exact.wire_bf16_qualification == "none");
}

void test_prefill_wire_admission() {
    const Env wire{{"STRIX_GLM_PF_WIRE_BF16", "1"}};
    for (const auto& args : {std::vector<std::string>{"--profile", "exact"},
                             std::vector<std::string>{"--profile", "quality"},
                             std::vector<std::string>{"--profile", "fast", "--world", "1"},
                             std::vector<std::string>{"--profile", "fast", "--baseline"}}) {
        bool refused = false;
        try { (void)rd::resolve(rd::scan(args), lookup(wire)); }
        catch (const std::invalid_argument&) { refused = true; }
        CHECK(refused);
    }
    const Env bad{{"STRIX_GLM_PF_WIRE_BF16", "2"}};
    bool refused = false;
    try { (void)rd::resolve(rd::scan({"--profile", "fast", "--prefill", "gemv"}), lookup(bad)); }
    catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    // FAST and TURBO default: the startup rows select the wire on the TP2 sequence-parallel gemv prefill.
    const Env off{{"STRIX_GLM_PF_WIRE_BF16", "0"}};
    using strix::profile::Status;
    for (const char* tier : {"fast", "turbo"}) {
        const auto on = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}), lookup(Env{}));
        CHECK(on.wire_bf16_on && on.wire_bf16_profile && !on.wire_int8_on && on.product);
        CHECK(rd::print(on).find("effective prefill-wire=glm-pf-wire-bf16-v1 (layer AG/RS BF16, final hidden FP32; qualification fast-gate-v2-pass) (profile)") !=
              std::string::npos);
        CHECK(on.product->find("pf_wire_bf16")->value == "1" && on.product->find("pf_wire_bf16")->status == Status::set);
        // The tier's switch is what apply_env exports for the exchange.
        std::map<std::string, std::string> exported;
        rd::apply_env(on, [&](const char* key, const char* value) { exported[key] = value; });
        CHECK(exported.contains("STRIX_GLM_PF_WIRE_BF16") && exported["STRIX_GLM_PF_WIRE_BF16"] == "1");
        // An explicit 1 runs the same cell (same fingerprint); an explicit 0 restores the FP32 messages.
        const auto forced = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}), lookup(wire));
        CHECK(forced.wire_bf16_on && !forced.wire_bf16_profile && forced.product->find("pf_wire_bf16")->value == "1");
        CHECK(rd::print(forced).find("effective prefill-wire=glm-pf-wire-bf16-v1 (layer AG/RS BF16, final hidden FP32; qualification fast-gate-v2-pass) (explicit)") !=
              std::string::npos);
        CHECK(forced.product->fingerprint() == on.product->fingerprint());
        const auto incumbent = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}), lookup(off));
        CHECK(!incumbent.wire_bf16_on && !incumbent.wire_bf16_profile && incumbent.product);
        CHECK(incumbent.product->find("pf_wire_bf16")->value == "0");
        CHECK(rd::print(incumbent).find("effective prefill-wire=fp32 (explicit)") != std::string::npos);
        CHECK(incumbent.product->fingerprint() != on.product->fingerprint());
        exported.clear();
        rd::apply_env(incumbent, [&](const char* key, const char* value) { exported[key] = value; });
        CHECK(!exported.contains("STRIX_GLM_PF_WIRE_BF16"));
        // --baseline (and STRIX_GLM_BASELINE=1) veto the tier default without a refusal.
        const auto baseline = rd::resolve(rd::scan({"--profile", tier, "--baseline"}), lookup(Env{}));
        const auto baseline_env = rd::resolve(rd::scan({"--profile", tier}), lookup(Env{{"STRIX_GLM_BASELINE", "1"}}));
        CHECK(!baseline.wire_bf16_on && !baseline_env.wire_bf16_on);
        CHECK(baseline.product->find("pf_wire_bf16")->value == "0" && baseline_env.product->find("pf_wire_bf16")->value == "0");
        CHECK(rd::print(baseline).find("effective prefill-wire=fp32 (baseline)") != std::string::npos);
        // Outside the measured route the tier default declines to FP32: one rank (no startup row), the reference
        // prefill and the legacy collectives.
        const auto single = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv", "--world", "1"}), lookup(Env{}));
        const auto reference = rd::resolve(rd::scan({"--profile", tier, "--prefill", "ref"}), lookup(Env{}));
        const auto legacy = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}),
                                        lookup(Env{{"STRIX_GLM_PF_SEQPAR", "0"}}));
        for (const auto* declined : {&single, &reference, &legacy}) {
            CHECK(!declined->wire_bf16_on && !declined->wire_bf16_profile);
            CHECK(declined->product->find("pf_wire_bf16")->value == "0");
            CHECK(declined->product->find("pf_wire_bf16")->status == Status::builtin);
            CHECK(rd::print(*declined).find("effective prefill-wire=fp32 (route-declined)") != std::string::npos);
            // The tier asked for the wire and this route does not run it: a recorded decline with the route as reason.
            bool recorded = false;
            for (const auto& row : declined->product->declines())
                recorded |= row.lever == "pf_wire_bf16" && row.requested == "1" && row.effective == "0" &&
                    row.reason.find("sequence-parallel gemv prefill") != std::string::npos;
            CHECK(recorded);
            exported.clear();
            rd::apply_env(*declined, [&](const char* key, const char* value) { exported[key] = value; });
            CHECK(!exported.contains("STRIX_GLM_PF_WIRE_BF16"));
        }
        // The app names the architecture it bound. The measured one selects the wire; another device has no startup
        // receipt, so the resolver leaves the cell unmeasured (FP32) and reports it. An explicit 1 stays possible.
        auto bound = rd::scan({"--profile", tier, "--prefill", "gemv"});
        bound.startup_device = "gfx1151";
        CHECK(rd::resolve(bound, lookup(Env{})).wire_bf16_profile);
        bound.startup_device = "gfx1150";
        const auto other = rd::resolve(bound, lookup(Env{}));
        CHECK(!other.wire_bf16_on && !other.wire_bf16_profile && !other.wire_int8_on &&
              other.product->find("pf_wire_bf16")->value == "0");
        CHECK(other.product->find("pf_wire_bf16")->status == Status::pending);
        CHECK(rd::print(other).find("effective prefill-wire=fp32 (default)") != std::string::npos);
        exported.clear();
        rd::apply_env(other, [&](const char* key, const char* value) { exported[key] = value; });
        CHECK(!exported.contains("STRIX_GLM_PF_WIRE_BF16"));
        const auto other_forced = rd::resolve(bound, lookup(wire));
        CHECK(other_forced.wire_bf16_on && other_forced.wire_bf16_qualification == "unmeasured-device");
        CHECK(rd::print(other_forced).find("qualification unmeasured-device") != std::string::npos);
        // Declined or switched off, the additive row leaves the pair fingerprint of the FP32 route.
        CHECK(reference.product->fingerprint() !=
              rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}), lookup(Env{})).product->fingerprint());
        CHECK(legacy.product->fingerprint() == incumbent.product->fingerprint());
    }
    // EXACT (and quality, an EXACT base) never selects it: the FP32 messages and the EXACT fingerprint are unchanged.
    for (const char* tier : {"exact", "quality"}) {
        const auto exact = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}), lookup(Env{}));
        const auto exact_off = rd::resolve(rd::scan({"--profile", tier, "--prefill", "gemv"}), lookup(off));
        CHECK(!exact.wire_bf16_on && exact.product && exact.product->find("pf_wire_bf16")->value == "0");
        CHECK(exact.product->find("pf_wire_bf16")->status == Status::builtin);
        CHECK(exact.product->fingerprint() == exact_off.product->fingerprint());
        CHECK(rd::print(exact).find("effective prefill-wire=fp32 (default)") != std::string::npos);
    }
    const auto plain = rd::resolve(rd::scan({"--prefill", "gemv"}), lookup(Env{}));
    CHECK(!plain.wire_bf16_on && !plain.product);
}

void test_pf_wmma_route_receipt() {
    namespace rr = strix::route;
    const auto find_lever = [](std::string_view name) -> std::optional<rr::Lever> {
        for (const auto& l : rr::levers())
            if (l.name == name) return l;
        return std::nullopt;
    };
    const auto count_lever = [](std::string_view name) {
        std::size_t n = 0;
        for (const auto& l : rr::levers())
            if (l.name == name) ++n;
        return n;
    };
    rd::ModelFacts facts;
    facts.mtp_complete = true;
    const auto req = rd::scan({"--profile", "fast", "--world", "2", "--xch", "comm", "--decode", "16",
                               "--prefill", "gemv", "--decode-xch", "xfer", "--identity", "r1b", "--mtp-spec", "1"});
    const auto eff = rd::resolve(req, lookup(Env{}), facts);
    const auto admitted_work = rd::single_lane_prefill(true, 8192, 16384, 8192, 64, true);

    // 1. Startup record with STRIX_GLM_PF_WMMA unset records exact/disabled (apps/glm_route_levers.hpp).
    rr::reset();
    rr::lever("glm.pf_wmma", "default", "exact", rr::Reason::disabled);
    const auto startup_fp = rr::fingerprint();
    const auto initial = find_lever("glm.pf_wmma");
    CHECK(initial.has_value());
    CHECK(initial && initial->requested == "default" && initial->effective == "exact" &&
          initial->reason == rr::Reason::disabled);

    // 2. Pair vote selects glm-pf-wmma-x: glm.pf_wmma_prompt records f16_wmma/selected (numeric=false);
    //    startup glm.pf_wmma and numerical fingerprint stay unchanged.
    const bool selected = rd::select_prefill_wmma(req, eff, lookup(Env{}), admitted_work);
    CHECK(selected);
    rd::report_prefill_wmma(0, req, eff, lookup(Env{}), admitted_work, selected);
    CHECK(rr::fingerprint() == startup_fp);
    CHECK(count_lever("glm.pf_wmma_prompt") == 1U);
    const auto after_select = find_lever("glm.pf_wmma_prompt");
    CHECK(after_select.has_value());
    CHECK(after_select && !after_select->numeric && after_select->requested == "default" &&
          after_select->effective == "f16_wmma" && after_select->reason == rr::Reason::selected &&
          after_select->detail.find("matched 8060S TP2 ladder row") != std::string::npos);
    const auto startup_after_select = find_lever("glm.pf_wmma");
    CHECK(startup_after_select && startup_after_select->effective == "exact" &&
          startup_after_select->reason == rr::Reason::disabled);

    // 3. Pair vote declines (pair_ready=false): glm.pf_wmma_prompt records exact/wrong_route; fingerprint unchanged.
    const auto declined_work = rd::single_lane_prefill(false, 8192, 16384, 8192, 128);
    const bool declined = rd::select_prefill_wmma(req, eff, lookup(Env{}), declined_work);
    CHECK(!declined);
    rd::report_prefill_wmma(0, req, eff, lookup(Env{}), declined_work, declined);
    CHECK(rr::fingerprint() == startup_fp);
    CHECK(count_lever("glm.pf_wmma_prompt") == 1U);
    const auto after_decline = find_lever("glm.pf_wmma_prompt");
    CHECK(after_decline.has_value());
    CHECK(after_decline && !after_decline->numeric && after_decline->requested == "default" &&
          after_decline->effective == "exact" && after_decline->reason == rr::Reason::wrong_route);

    // 4. Explicit STRIX_GLM_PF_WMMA=0: reason and detail agree, fingerprint unchanged.
    Env env_off;
    env_off["STRIX_GLM_PF_WMMA"] = "0";
    rd::report_prefill_wmma(0, req, eff, lookup(env_off), admitted_work, false);
    CHECK(rr::fingerprint() == startup_fp);
    CHECK(count_lever("glm.pf_wmma_prompt") == 1U);
    const auto after_off = find_lever("glm.pf_wmma_prompt");
    CHECK(after_off.has_value());
    CHECK(after_off && !after_off->numeric && after_off->requested == "0" &&
          after_off->effective == "exact" && after_off->reason == rr::Reason::disabled &&
          after_off->detail.find("disabled (STRIX_GLM_PF_WMMA=0)") != std::string::npos);
}

int main() {
    test_prefill_wire_admission();
    test_weight_only_requests();
    test_kv_shard_draft();
    test_kv_shard_tier_matrix();
    test_prefill_wire_seqpar_route();
    test_kv_shard_speed_contract();
    test_common_default_rows();
    test_glm_exports_and_precedence();
    test_common_profile_admission();
    test_glm_product_profiles();
    test_glm_inherited_wmma();
    test_glm_idcheck_turbo_fallback();
    test_glm_speculation_default_table();
    test_glm_turbo_pair_and_scope();
    test_glm_exact_index_score_routes();
    test_partial_receipt();
    test_pf_wmma_route_receipt();
    std::printf("glm defaults common cpu tests: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
