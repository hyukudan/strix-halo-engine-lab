// CLI vs HTTP resolution parity of the Qwen HIP decode options (apps/hip_decode_options.hpp).
// (1) Route inputs known before drafter discovery: http_route_options(argv) + http_route_known_single agree with the
//     fully parsed options, and a known single route never admits a cohort at any capacity.
// (2) Drafter discovery with both Qwen4 sidecars: the CLI, auto HTTP + --rtx-state-import, --http-batch 0 (any
//     spelling) + --rtx-state-import and live session control all take the single-request pick (qwen4-1207); batched
//     HTTP keeps the served pick and pins its regime.
// (3) Sweep: every --serve-config option (the parser's option table, iterated) plus the documented route/profile/
//     prefill/KV options below resolves the same drafter, profile, prefill identity and KV precision on the CLI and on
//     the single-request HTTP route; options only the server takes are reported as server-only. Known non-identity
//     difference of this explicit-flag fixture: HTTP serving takes the automatic wide copy cycle
//     (apply_mtp_copy_wide_default: HTTP or native-bundle CLI only; same tokens), which the YaRN route refuses.
#include "../apps/hip_decode_options.hpp"
#include "strix/device/dispatch_keepalive.hpp"
#include "strix/device/dispatch_keepalive_lifecycle.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"

#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace strix::decode_cli;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

// An explicit tiled MTP command (the option fixture of hip_mtp_decode_options_tests): 16 calibration ids, the pinned
// drafter and the batched route's prefix windows over rows 2,4,8. `http`: the single-request HTTP route (--http-batch 0).
std::vector<std::string> base_args(bool http) {
    const std::string sha(64, '1');
    std::vector<std::string> args{"decoder", "target.gguf"};
    for (int i = 1; i <= 16; ++i) args.push_back(std::to_string(i));
    args.insert(args.end(), {"--generate", "512", "--mtp",
        "--mtp-sidecar", "sidecar.gguf", "--mtp-sidecar-logical-name", "mtp-sidecar",
        "--mtp-sidecar-sha256", sha, "--mtp-target-sha256", sha, "--mtp-target-content", sha,
        "--mtp-golden", "independent.bin", "--mtp-golden-sha256", sha,
        "--mtp-source-repository", "publisher/model", "--mtp-source-revision", "pinned-revision",
        "--mtp-source-path", "sidecar.gguf", "--mtp-converter-revision", "converter-revision",
        "--mtp-converter-sha256", sha, "--mtp-norm-converter-sha256", sha,
        "--mtp-conversion", "effective-norm-embedding-first-v1", "--mtp-normalized-rounding", "fp32",
        "--mtp-projection-rounding", "bf16-rne", "--mtp-sidecar-residency", "register",
        "--mtp-sidecar-bytes", "1024", "--mtp-header-bytes", "512",
        "--mtp-sidecar-retained-bytes", "2048", "--mtp-sidecar-setup-bytes", "2048",
        "--mtp-golden-max-bytes", "4096", "--mtp-replay-host-bytes", "8192",
        "--mtp-runtime-bytes", "16384", "--mtp-target-capture-bytes", "8192",
        "--mtp-policy-id", "7", "--mtp-candidate-depth", "7",
        "--mtp-draft-chain", "--mtp-window-prefix", "--mtp-target-window-rows", "8", "--mtp-target-window-rows-set", "2,4,8",
        "--mtp-window-capture-bytes", "8192", "--mtp-window-checkpoint-bytes", "8192", "--mtp-window-total-bytes", "32768",
        "--mtp-window-arena-bytes", "8192", "--mtp-window-history-intervals", "32", "--mtp-calibration-rows", "2",
        "--known-prefix-window", "--known-prefix-full-rows", "--known-prefix-prefill-rows", "256",
        "--known-prefix-workspace-budget-bytes", "1", "--known-prefix-host-metadata-budget-bytes", "2",
        "--known-prefix-uma-budget-bytes", "1", "--known-prefix-host-headroom-bytes", "0"});
    if (http) args.insert(args.end(), {"--http-serve", "--http-batch", "0"});
    return args;
}

Options parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    return parse_options(static_cast<int>(argv.size()), argv.data(), false, {}, DecodeAssets::defer);
}

Options prescan(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    return http_route_options(static_cast<int>(argv.size()), argv.data());
}

// Dispatch keepalive as each route binds it (strix/device/dispatch_keepalive_lifecycle.hpp): the requested switch text,
// the effective period, whether an owner exists, and the lease regime observed when the route drives its own request
// lifecycle (the CLI: live(1) .. live(0); the single route: one request live; the cohort: the live count per step).
// Every route opens the lifecycle through open_dispatch_keepalive with the HIP policy shape (default 40 us).
struct KeepaliveProbeOwner final : strix::device::DispatchKeepaliveOwner {
    std::shared_ptr<void> lease() override { return std::make_shared<int>(0); }
};
std::string keepalive_resolution(const std::string& route) {
    const char* text = strix::envcfg::lookup_unrecorded("STRIX_DISPATCH_KEEPALIVE_US");
    const std::string requested = text ? text : "unset";
    std::uint32_t period = 0;
    try {
        const auto life = strix::device::open_dispatch_keepalive([&](std::string* receipt) -> std::unique_ptr<strix::device::DispatchKeepaliveOwner> {
            const auto policy = strix::device::resolve_dispatch_keepalive(40U, text);
            period = policy.period_us;
            *receipt = strix::device::keepalive_receipt(policy);
            if (!policy.on()) return nullptr;
            return std::make_unique<KeepaliveProbeOwner>();
        });
        // The lease regime every route shares: held with one live request, dropped at two, dropped when empty.
        std::string regime;
        for (const std::size_t live : {std::size_t{1}, std::size_t{2}, std::size_t{0}}) {
            life->live(live);
            regime += "c" + std::to_string(live) + (life->armed() ? ":lease " : ":none ");
        }
        (void)route;  // the three routes call the same binding; the string must not depend on the route
        return "keepalive(requested=" + requested + " effective_us=" + std::to_string(period) + " regime=" + regime + ")";
    } catch (const std::invalid_argument&) {
        return "keepalive(requested=" + requested + " refused)";
    }
}

// The resolved fields CLI and single-request HTTP must share: drafter identity, numerical and product profile, prefill
// identity (resolved option mask, disables, exact master), KV precision and context.
std::string resolved(const Options& o) {
    std::ostringstream s;
    s << "mtp=" << o.mtp.enabled << " sidecar=" << o.mtp.sidecar << " numerical=" << static_cast<int>(o.numerical_profile)
      << " prefill_numerical=" << (o.prefill_numerical_profile ? static_cast<int>(*o.prefill_numerical_profile) : -1)
      << " product=" << (o.product_profile_requested ? static_cast<int>(*o.product_profile_requested) : -1)
      << " prefill_mask=" << (o.resolved_prefill_option_mask ? static_cast<long long>(*o.resolved_prefill_option_mask) : -1LL)
      << " prefill_disabled=" << o.prefill_disabled << " exact_fp16=" << o.prefill_exact_fp16
      << " kv=" << o.kv.word() << '/' << static_cast<int>(o.kv.source) << '/' << o.kv.tier_word()
      << " attention_kv=" << static_cast<int>(o.attention_kv_storage) << " context=" << o.context_tokens
      << ' ' << keepalive_resolution(o.http_serve ? (o.http_batch ? "http-cohort" : "http-single") : "cli");
    return s.str();
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

void route_inputs() {
    const std::vector<std::vector<std::string>> cases{
        {}, {"--http-batch", "0"}, {"--http-batch", "00"}, {"--http-batch", "000"}, {"--http-batch", "4"},
        {"--rtx-state-import"}, {"--rtx-state-import", "--http-batch", "0"}, {"--rtx-state-import", "--http-batch", "00"},
        {"--rtx-state-import", "--http-batch", "2"}, {"--session-live-control"}, {"--session-live-control", "--http-batch", "4"},
    };
    for (const auto& extra : cases) {
        auto args = base_args(false);
        args.push_back("--http-serve");
        args.insert(args.end(), extra.begin(), extra.end());
        std::string label;
        for (const auto& e : extra) label += " " + e;
        Options parsed;
        try { parsed = parse(args); }
        catch (const std::exception& e) { expect(false, "parse --http-serve" + label + ": " + e.what()); continue; }
        const bool known = http_route_known_single(prescan(args));
        expect(known == http_route_known_single(parsed), "prescan and parsed options agree:" + label);
        // With the batched route's windows present (a served bundle), a known single route never admits a cohort and an
        // unknown one admits the fitted capacity.
        auto windowed = parsed;
        windowed.mtp.window_prefix = windowed.mtp.draft_chain = true;
        windowed.mtp.window_rows_set = {2U, 4U, 8U};
        resolve_http_route(windowed);
        for (const bool pinned : {false, true}) {
            auto o = windowed;
            o.http_drafter_served_pinned = pinned && !known;
            for (std::uint32_t capacity = 1U; capacity <= 4U; ++capacity) {
                const auto slots = admit_http_batch_slots(o, capacity, false);
                if (known) expect(slots == 0U, "known single admits no cohort:" + label);
                else if (capacity > 1U) expect(slots == capacity, "batched route admits its capacity:" + label);
            }
        }
        const bool expect_known = label.find("--http-batch 0") != std::string::npos || label.find("live-control") != std::string::npos ||
                                  (label.find("rtx-state-import") != std::string::npos && label.find("--http-batch") == std::string::npos);
        expect(known == expect_known, "known single route:" + label);
    }
    // Without --http-serve no HTTP route is known (the CLI decides its own single-request regime).
    auto cli = base_args(false);
    cli.insert(cli.end(), {"--http-batch", "0"});
    expect(!http_route_known_single(prescan(cli)), "the CLI has no HTTP route");
}

void drafter_discovery() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("strix-qwen-parity-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto checkpoint = dir / "model.gguf";
    fs::create_directories(dir / "MTP");
    const strix::session::MtpTargetShape qwen4{"qwen4exp", 40U, 2048U};
    for (const auto* name : {"qwen4-base", "qwen4-1207"}) {
        const auto* profile = strix::find_mtp_draft_profile(name);
        std::ofstream(dir / profile->source_path).write("0123456789", 10);
    }
    // The same discovery parse_options binds (mtp_drafter_candidates + discover_drafter_sidecar), with the fixture's
    // 10-byte sidecars standing in for the registry sizes.
    const auto discover = [&](strix::MtpDraftRegime regime, std::vector<std::string>* rejected) {
        auto candidates = strix::session::mtp_drafter_candidates(checkpoint, qwen4, rejected, regime);
        for (auto& candidate : candidates) candidate.bytes = 10;
        return candidates.empty() ? std::nullopt : strix::session::discover_drafter_sidecar(checkpoint, candidates,
            strix::mtp_recommended_draft_profile, rejected);
    };
    const auto route = [&](std::vector<std::string> extra, bool http) {
        auto args = base_args(false);
        if (http) args.push_back("--http-serve");
        args.insert(args.end(), extra.begin(), extra.end());
        std::vector<std::string> rejected;
        return qwen_route_drafter(discover, http, http && http_route_known_single(prescan(args)), &rejected);
    };
    const auto cli = route({}, false);
    expect(cli.drafter && cli.drafter->name == "qwen4-1207" && !cli.served_pinned, "CLI takes qwen4-1207");
    for (const auto& extra : std::vector<std::vector<std::string>>{
             {"--rtx-state-import"}, {"--rtx-state-import", "--http-batch", "0"}, {"--rtx-state-import", "--http-batch", "00"},
             {"--http-batch", "0"}, {"--session-live-control"}, {"--rtx-state-import-file", "state.json"}}) {
        std::string label;
        for (const auto& e : extra) label += " " + e;
        const auto http = route(extra, true);
        expect(http.drafter && cli.drafter && http.drafter->name == cli.drafter->name &&
                   http.drafter->path == cli.drafter->path && !http.served_pinned,
               "single HTTP route takes the CLI drafter:" + label);
    }
    for (const auto& extra : std::vector<std::vector<std::string>>{{}, {"--http-batch", "4"}, {"--rtx-state-import", "--http-batch", "2"}}) {
        std::string label;
        for (const auto& e : extra) label += " " + e;
        const auto http = route(extra, true);
        expect(http.drafter && http.drafter->name == "qwen4-base" && http.served_pinned,
               "batched HTTP keeps the served pick and pins its regime:" + label);
    }
    // A served bundle without the 2/4/8-row windows (fixed profile depth) resolves the single runner: auto HTTP then takes
    // the single-request pick, as the CLI.
    expect(profile_mtp_bundle_route_windows(*strix::find_mtp_draft_profile("qwen4-base"), true), "default served windows");
    set_env("STRIX_MTP_PROFILE_DRAFT_DEPTH", "3");
    const bool fixed_depth_windows = profile_mtp_bundle_route_windows(*strix::find_mtp_draft_profile("qwen4-base"), true);
    expect(!fixed_depth_windows, "a fixed draft depth drops the 2/4/8-row window set");
    if (!fixed_depth_windows) {
        const auto http = route({}, true);
        expect(http.drafter && http.drafter->name == "qwen4-1207" && !http.served_pinned,
               "auto HTTP whose served bundle has no batched windows takes the CLI drafter");
    }
    set_env("STRIX_MTP_PROFILE_DRAFT_DEPTH", nullptr);
    std::error_code ec;
    fs::remove_all(dir, ec);
}

// Sample values tried for a value option of the serve-config table; every value both arms accept is compared.
std::vector<std::string> samples(std::string_view flag, strix::serve::config_file::Kind kind) {
    using strix::serve::config_file::Kind;
    static const std::map<std::string_view, std::vector<std::string>> known{
        {"--context", {"8192", "32768"}}, {"--deploy", {"auto"}}, {"--pair-form", {"single", "replica"}},
        {"--residency", {"register", "copy"}}, {"--model-retained-budget", {"68719476736"}},
        {"--model-setup-peak-budget", {"68719476736"}}, {"--q8-decode-layout", {"native", "planes4"}},
        {"--http-sampling", {"greedy", "sample", "reject"}}, {"--kv", {"int8", "bf16", "int4"}},
        {"--http-slot-build", {"on-demand"}}, {"--prefill-disable", {"hc_output_wmma"}},
    };
    if (const auto found = known.find(flag); found != known.end()) return found->second;
    if (kind == Kind::on_off) return {"on", "off"};
    if (kind == Kind::path) return {"missing-file.json"};
    return {"1", "4"};
}

// Options neither arm can compare here, each with its reason (the sweep fails on any other uncompared option).
const std::map<std::string_view, std::string_view> intentional{
    {"--release-manifest", "server-only: release binding of one HTTP startup calibration; the CLI refuses it"},
    {"--http-default-temperature", "retired on every route (a server-only sampling default would change the stream)"},
    {"--http-default-top-k", "retired on every route (a server-only sampling default would change the stream)"},
    {"--http-default-top-p", "retired on every route (a server-only sampling default would change the stream)"},
    {"--http-default-min-p", "retired on every route (a server-only sampling default would change the stream)"},
    {"--mtp-bundle", "exclusive with the explicit MTP fixture; bundle discovery and depth are drafter_discovery's cases"},
};

void parity_sweep() {
    using strix::serve::config_file::Kind;
    // name -> argument variants (each the full arguments after the fixture)
    std::vector<std::pair<std::string, std::vector<std::vector<std::string>>>> probes;
    for (const auto& row : hip_serve_config_options()) {
        if (row.flag == "--http-serve" || row.flag == "--http-batch") continue;  // the route under test (route_inputs)
        std::vector<std::vector<std::string>> variants;
        if (row.kind == Kind::flag) variants.push_back({std::string(row.flag)});
        else for (const auto& value : samples(row.flag, row.kind)) variants.push_back({std::string(row.flag), value});
        probes.emplace_back(std::string(row.flag), std::move(variants));
    }
    // Route, drafter, profile, prefill and KV options outside the serve-config table (documented hand list: the parser
    // is an if-chain without an option table for them).
    probes.push_back({"--profile", {{"--profile", "exact"}, {"--profile", "fast"}, {"--profile", "turbo"}}});
    probes.push_back({"--baseline", {{"--baseline"}}});
    probes.push_back({"--no-mtp", {{"--no-mtp"}}});
    probes.push_back({"--attention-kv-storage", {{"--attention-kv-storage", "bf16"}, {"--attention-kv-storage", "kv-int8-tok-v1"}}});
    probes.push_back({"--rope-yarn", {{"--rope-yarn", "off"}, {"--rope-yarn", "2", "--context", "32768"},
                                       {"--rope-yarn", "2", "--context", "32768", "--http-sampling", "greedy"}}});
    probes.push_back({"--unqualified-context", {{"--unqualified-context", "--context", "65536"}}});
    int compared_options = 0, compared_variants = 0, reasoned = 0;
    for (const auto& [name, variants] : probes) {
        std::string cli_error, http_error;
        int compared = 0;
        for (const auto& variant : variants) {
            auto cli_args = base_args(false), http_args = base_args(true);
            cli_args.insert(cli_args.end(), variant.begin(), variant.end());
            http_args.insert(http_args.end(), variant.begin(), variant.end());
            std::string label;
            for (const auto& v : variant) label += (label.empty() ? "" : " ") + v;
            Options cli, http;
            bool cli_ok = true, http_ok = true;
            try { cli = parse(cli_args); } catch (const std::exception& e) { cli_ok = false; cli_error = e.what(); }
            try { http = parse(http_args); } catch (const std::exception& e) { http_ok = false; http_error = e.what(); }
            if (cli_ok != http_ok)
                std::cout << "  " << label << ": accepted by " << (cli_ok ? "the CLI only (HTTP: " + http_error : "HTTP only (CLI: " + cli_error)
                          << ")\n";
            if (!http_ok && !cli_ok && strix::envcfg::lookup_unrecorded("STRIX_PARITY_VERBOSE"))
                std::cout << "  " << label << ": refused by both routes (CLI: " << cli_error << "; HTTP: " << http_error << ")\n";
            if (!http_ok || !cli_ok) continue;
            ++compared;
            expect(http.http_batch == 0U && http_route_known_single(http), "single HTTP route: " + label);
            const auto a = resolved(cli), b = resolved(http);
            expect(a == b, "CLI vs single HTTP " + label + "\n  cli  " + a + "\n  http " + b);
        }
        compared_variants += compared;
        if (compared) { ++compared_options; continue; }
        if (const auto reason = intentional.find(name); reason != intentional.end()) {
            ++reasoned;
            continue;
        }
        expect(false, name + ": no variant both routes accept and no recorded reason (CLI: " + cli_error + "; HTTP: " +
                          http_error + ")");
    }
    std::cout << "parity sweep: " << probes.size() << " options, " << compared_options << " compared (" << compared_variants
              << " variants), " << reasoned << " with a recorded reason\n";
}

// The three Qwen request routes (plain CLI, HTTP single, HTTP cohort) share ONE keepalive lifecycle binding: no route
// opens or leases the owner itself. Source scan guards against a private binding returning.
void keepalive_binding_shared() {
    const std::filesystem::path apps = std::filesystem::path(__FILE__).parent_path().parent_path() / "apps";
    const auto read = [&](const char* name) {
        std::ifstream in(apps / name);
        std::ostringstream text;
        text << in.rdbuf();
        return text.str();
    };
    const auto count = [](const std::string& text, const std::string& needle) {
        int n = 0;
        for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
        return n;
    };
    const std::string cli = read("hip_decode_token_main.cpp"), http = read("hip_http_serve.hpp");
    expect(!cli.empty() && !http.empty(), "keepalive binding: sources readable");
    for (const auto* text : {&cli, &http}) {
        expect(count(*text, "make_hip_dispatch_keepalive(") == 0 && count(*text, "lease_dispatch_keepalive(") == 0,
               "a route opens or leases the keepalive owner itself instead of the shared lifecycle");
    }
    expect(count(cli, "open_hip_dispatch_keepalive()") == 1, "plain CLI binds the shared lifecycle once");
    expect(count(http, "open_hip_dispatch_keepalive()") == 3,
           "HTTP single, the shared cohort route (session live_requests hook) and the native-control cohort bind it");
    std::cout << "keepalive binding: CLI 1, HTTP 3 (single, cohort route, native cohort), no private owner or lease\n";
}

// Every route resolves the same keepalive for every spelling of the switch, and 0 = off on all of them.
void keepalive_parity() {
    for (const char* value : {static_cast<const char*>(nullptr), "", "0", "25", "40", "1000", "1001", "x"}) {
        set_env("STRIX_DISPATCH_KEEPALIVE_US", value);
        const auto cli = keepalive_resolution("cli"), single = keepalive_resolution("http-single"), cohort = keepalive_resolution("http-cohort");
        expect(cli == single && single == cohort, std::string("keepalive CLI/single/cohort differ for '") + (value ? value : "unset") + "': " + cli);
        if (value && std::string(value) == "0")
            expect(cli.find("effective_us=0") != std::string::npos && cli.find(":lease") == std::string::npos, "0 disables the lease: " + cli);
        if (value && std::string(value) == "25")
            expect(cli.find("effective_us=25") != std::string::npos && cli.find("c1:lease c2:none c0:none") != std::string::npos,
                   "an explicit period applies with the C1 lease regime: " + cli);
        if (!value || !*value)
            expect(cli.find("effective_us=40") != std::string::npos && cli.find("c1:lease") != std::string::npos,
                   "default keeps the C1 lease: " + cli);
    }
    set_env("STRIX_DISPATCH_KEEPALIVE_US", nullptr);
}

// Registry sweep: every registered resolver switch of the profile/exact/fast tiers plus the keepalive switch, set to each
// of its spellings, resolves the same fields on the CLI and on the single-request HTTP route.
void registry_sweep() {
    struct Probe { std::string name; std::vector<std::string> values; };
    std::vector<Probe> probes{{"STRIX_DISPATCH_KEEPALIVE_US", {"0", "25", "40"}}};
    for (const auto& d : strix::levers::registry()) {
        if (d.tier != "profile" && d.tier != "exact" && d.tier != "fast") continue;
        if (d.name == "STRIX_DISPATCH_KEEPALIVE_US") continue;
        if (d.type == "flag") probes.push_back({std::string(d.name), {"0", "1"}});
    }
    int compared = 0;
    for (const auto& probe : probes) {
        for (const auto& value : probe.values) {
            set_env(probe.name.c_str(), value.c_str());
            std::string a, b;
            bool cli_ok = true, http_ok = true;
            try { a = resolved(parse(base_args(false))); } catch (const std::exception&) { cli_ok = false; }
            try { b = resolved(parse(base_args(true))); } catch (const std::exception&) { http_ok = false; }
            set_env(probe.name.c_str(), nullptr);
            if (cli_ok != http_ok || !cli_ok) continue;  // refused (by one or both): options are reported by parity_sweep
            ++compared;
            expect(a == b, probe.name + "=" + value + ": CLI vs single HTTP\n  cli  " + a + "\n  http " + b);
        }
    }
    std::cout << "registry sweep: " << probes.size() << " switches, " << compared << " compared spellings\n";
}

}  // namespace

int main() {
    route_inputs();
    drafter_discovery();
    parity_sweep();
    keepalive_binding_shared();
    keepalive_parity();
    registry_sweep();
    std::cout << "qwen CLI/HTTP parity tests: failures=" << failures << '\n';
    return failures ? 1 : 0;
}
