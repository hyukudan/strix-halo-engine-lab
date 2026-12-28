// strix-router command line (strix/serve/router_cli.hpp, strix/serve/router_options.hpp): the policy preset, the
// precedence of explicit switches over it, the optimal default and the incumbent opt-out, and the one option table
// the launchers forward.

#include "strix/serve/router_cli.hpp"
#include "strix/serve/router_options.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace strix::serve;

int failures = 0;
void require(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

RouterCommandLine parse(std::vector<std::string_view> args) {
    std::vector<std::string_view> all{"--replica", "http://127.0.0.1:18080", "--replica", "http://127.0.0.1:18081"};
    all.insert(all.end(), args.begin(), args.end());
    return parse_router_command_line(all);
}

template <class F>
void refuses(F&& fn, std::string_view needle, const std::string& what) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        require(std::string_view(e.what()).find(needle) != std::string_view::npos, what + ": " + e.what());
        return;
    }
    require(false, what + ": accepted");
}

void optimal_default() {
    // No switch: the optimal preset (promoted by the two-node device receipt), identical to stating it.
    const auto c = parse({});
    require(c.preset == router_options::Preset::optimal && c.proxy.policy_preset == "optimal", "default preset");
    require(c.proxy.work == WorkPolicy::priced && c.proxy.idle_peer_guard && c.proxy.slot_cap &&
            c.proxy.kv_from_workers && c.proxy.kv_require_every_worker && c.proxy.kv_bytes_per_token == 0U &&
            !c.proxy.allow_heterogeneous,
            "no switch: the optimal placement");
    require(c.server.port == 8090 && c.server.max_connections == 256U && c.poll_ms == 250, "listener defaults");
    require(c.proxy.idle_timeout_ms == 60000 && c.proxy.queue_timeout_ms == 180000, "bounded silence and generation-sized queue wait");
    const auto json = router_policy_json(c);
    require(json.find("work_policy")->as_string() == "priced" &&
            json.find("kv_reservation")->as_string() == "worker-if-every-worker-publishes" &&
            json.find("policy_preset")->as_string() == "optimal" &&
            !json.find("allow_heterogeneous")->as_bool(), "effective policy reports the default");
    require(parse({"--preset", "default"}).preset == router_options::Preset::optimal, "--preset default names it");
    require(json.find("idle_timeout_ms")->as_int() == 60000 && json.find("queue_timeout_ms")->as_int() == 180000,
            "effective policy reports both timeouts");
    for (const auto& args : {std::vector<std::string_view>{"--idle-timeout-s", "0", "--preset", "optimal"},
                             std::vector<std::string_view>{"--preset", "optimal", "--idle-timeout-s", "0"}})
        require(parse(args).proxy.idle_timeout_ms == 0, "explicit zero disables the idle deadline in either order");
    require(parse({"--idle-timeout-s", "12"}).proxy.idle_timeout_ms == 12000, "explicit idle deadline wins");
    // Each policy keeps its own off switch over the default preset.
    const auto off = parse({"--no-work-aware", "--no-idle-peer-guard", "--no-slot-cap", "--kv-bytes-per-token", "0"});
    require(off.preset == router_options::Preset::optimal && off.proxy.work == WorkPolicy::count &&
            !off.proxy.idle_peer_guard && !off.proxy.slot_cap && !off.proxy.kv_from_workers,
            "the off switches restore the counting placement without naming a preset");
}

void explicit_incumbent() {
    // --preset incumbent: the earlier placement, byte for byte the earlier defaults.
    for (const auto& spelling : {std::vector<std::string_view>{"--preset", "incumbent"},
                                 std::vector<std::string_view>{"--preset=incumbent"}}) {
        const auto c = parse(spelling);
        require(c.preset == router_options::Preset::incumbent && c.proxy.policy_preset == "incumbent",
                "incumbent preset");
        require(c.proxy.idle_timeout_ms == 0, "incumbent retains the unlimited idle deadline");
        require(c.proxy.work == WorkPolicy::count && !c.proxy.idle_peer_guard && !c.proxy.slot_cap &&
                !c.proxy.kv_from_workers && !c.proxy.kv_require_every_worker && c.proxy.kv_bytes_per_token == 0U,
                "--preset incumbent: count requests, no guard, no cap, no KV reservation");
        const auto json = router_policy_json(c);
        require(json.find("work_policy")->as_string() == "count" && json.find("kv_reservation")->as_string() == "off" &&
                json.find("policy_preset")->as_string() == "incumbent", "effective policy reports incumbent");
    }
    const auto priced = parse({"--preset", "incumbent", "--work-aware=priced"});
    require(priced.proxy.work == WorkPolicy::priced && !priced.proxy.slot_cap, "an explicit switch wins over incumbent");
}

void optimal_preset() {
    for (const auto& spelling : {std::vector<std::string_view>{"--preset", "optimal"},
                                 std::vector<std::string_view>{"--preset=optimal"}}) {
        const auto c = parse(spelling);
        require(c.preset == router_options::Preset::optimal && c.proxy.policy_preset == "optimal", "optimal preset");
        require(c.proxy.work == WorkPolicy::priced && c.proxy.idle_peer_guard && c.proxy.slot_cap,
                "optimal = --work-aware=priced --idle-peer-guard --slot-cap");
        require(c.proxy.kv_from_workers && c.proxy.kv_require_every_worker && c.proxy.kv_bytes_per_token == 0U,
                "optimal adopts the published KV credit only while every healthy worker publishes it");
        const auto json = router_policy_json(c);
        require(json.find("kv_reservation")->as_string() == "worker-if-every-worker-publishes" &&
                json.find("work_policy")->as_string() == "priced" && json.find("slot_cap")->as_bool() &&
                json.find("idle_peer_guard")->as_bool(), "effective policy reports the preset");
    }
    // An explicit switch wins over the preset whatever its position.
    for (const auto& order : {std::vector<std::string_view>{"--preset", "optimal", "--no-slot-cap"},
                              std::vector<std::string_view>{"--no-slot-cap", "--preset", "optimal"}}) {
        const auto c = parse(order);
        require(!c.proxy.slot_cap && c.proxy.idle_peer_guard && c.proxy.work == WorkPolicy::priced,
                "--no-slot-cap keeps the rest of the preset");
    }
    auto c = parse({"--work-aware=tokens", "--preset", "optimal", "--no-idle-peer-guard"});
    require(c.proxy.work == WorkPolicy::tokens && !c.proxy.idle_peer_guard && c.proxy.slot_cap,
            "explicit work policy and guard win over the preset");
    c = parse({"--preset", "optimal", "--kv-bytes-per-token", "0"});
    require(!c.proxy.kv_from_workers && c.proxy.kv_bytes_per_token == 0U, "--kv-bytes-per-token 0 turns the credit off");
    c = parse({"--kv-bytes-per-token", "worker", "--preset", "optimal"});
    require(c.proxy.kv_from_workers && !c.proxy.kv_require_every_worker, "explicit worker keeps its own meaning");
    c = parse({"--preset", "optimal", "--kv-bytes-per-token", "4096"});
    require(c.proxy.kv_bytes_per_token == 4096U && router_policy_json(c).find("kv_reservation")->as_string() == "config",
            "an explicit byte count wins");
    refuses([] { (void)parse({"--preset", "fastest"}); }, "--preset: expected optimal or incumbent", "unknown preset");
    refuses([] { (void)parse({"--preset", "optimal", "--preset", "optimal"}); }, "duplicate --preset", "duplicate preset");
}

void values_and_errors() {
    const auto c = parse({"--listen", "0.0.0.0:9000", "--poll-ms=40", "--max-queued", "8", "--queue-timeout-ms=500",
                          "--cohort-dilation", "0.03", "--guard-cost-ratio", "0.9", "--block-bytes", "64",
                          "--description", "m.toml", "--placement", "replica", "--profile", "fast", "--pair",
                          "--print-effective-config"});
    require(c.server.bind_address == "0.0.0.0" && c.server.port == 9000 && c.poll_ms == 40 && c.proxy.max_queued == 8U &&
            c.proxy.queue_timeout_ms == 500 && c.proxy.cohort_dilation == 0.03 && c.proxy.guard_cost_ratio == 0.9 &&
            c.proxy.block_bytes == 64U && c.description_path == "m.toml" && c.explicit_replica && c.tier == "fast" &&
            c.proxy.pair && c.print, "every value reaches its field, --name=value included");
    refuses([] { (void)parse({"--work-aware=fast"}); }, "--work-aware: expected tokens or priced", "bad work policy");
    refuses([] { (void)parse({"--cohort-dilation", "-1"}); }, "--cohort-dilation: expected a number", "bad dilation");
    refuses([] { (void)parse({"--poll-ms"}); }, "--poll-ms: missing value", "missing value");
    refuses([] { (void)parse({"--frobnicate"}); }, "unknown option --frobnicate", "unknown option");
    refuses([] { (void)parse({"--placement", "layers"}); }, "--placement requires replica", "placement form");
    refuses([] { (void)parse({"--pair", "--pair"}); }, "duplicate --pair", "duplicate pair");
    require(parse_router_command_line(std::vector<std::string_view>{"--help"}).help, "--help");
    const auto hetero = parse({"--allow-heterogeneous"});
    require(hetero.proxy.allow_heterogeneous && router_policy_json(hetero).find("allow_heterogeneous")->as_bool(),
            "--allow-heterogeneous opts in");
}

// Every forwarded option of the table is accepted by the router's parser (one table, no drift), and the launcher
// helper keeps the arguments unchanged while refusing what it owns.
void one_table() {
    const std::string prices = "router-calibration-" + worker_instance_id() + ".json";
    struct Cleanup {
        const std::string& path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{prices};
    std::ofstream(prices) << R"({"version":1,"execution_identity":"fixture","profile":"exact",
        "memory_fit_single_node":true,"local_ms":[10,12],"lockstep_ms":[7,11],"arrival_gather_ms":4,
        "prefill_ms_per_ktok":100,"long_prefill_tokens":4096,"prefix_credit":0.8,"min_gain":0.03,"pair_setup_ms":2})";
    const std::string adaptive = "--adaptive-cluster=" + prices;
    const auto resolved = parse({adaptive});
    require(resolved.proxy.cluster && resolved.proxy.cluster->arrival_gather_ms == 4 &&
            router_policy_json(resolved).find("adaptive_cluster"), "adaptive calibration");
    refuses([&] { (void)parse({adaptive, adaptive}); }, "duplicate", "two calibrations");
    const auto hetero_cluster = parse({adaptive, "--allow-heterogeneous", "--replica", "http://127.0.0.1:18082"});
    require(hetero_cluster.proxy.allow_heterogeneous && hetero_cluster.proxy.cluster &&
            hetero_cluster.proxy.replicas.size() == 3U,
            "heterogeneous adaptive cluster with 3 replicas admitted");
    for (const auto* option : {"--no-slot-cap", "--no-work-aware", "--queue-aging-tokens-per-ms=0",
                               "--max-queued=1", "--queue-timeout-ms=7"})
        refuses([&] { (void)parse({adaptive, option}); }, "--adaptive-cluster", "unbounded admission");
    refuses([&] { (void)parse_router_command_line(std::array<std::string_view, 1>{adaptive}); },
            "whole workers", "missing workers");
    for (const auto& option : router_options::kOptions) {
        if (!option.forwarded) continue;
        std::vector<std::string_view> args{option.name};
        const std::string_view sample = option.name == "--preset" ? "optimal"
            : option.name == "--placement" ? "replica"
            : option.name == "--kv-bytes-per-token" ? "worker"
            : option.name == "--status-target" ? "/api/status"
            : option.name == "--guard-cost-ratio" ? "0.85"
            : option.name == "--poll-ms" ? "250" : "16";
        if (option.takes_value) args.push_back(option.name == "--adaptive-cluster" ? std::string_view(prices) : sample);
        try {
            (void)parse(args);
        } catch (const std::exception& e) {
            require(false, std::string("router parser accepts the table option ") + std::string(option.name) + ": " + e.what());
        }
    }
    const std::vector<std::string> forwarded{"--preset", "optimal", "--no-slot-cap", "--max-queued=8", "--poll-ms", "40", adaptive};
    require(router_options::launcher_arguments(forwarded) == forwarded, "launcher forwards router options unchanged");
    refuses([] { (void)router_options::launcher_arguments(std::vector<std::string>{"--listen", "0.0.0.0:1"}); },
            "--listen is set by the launcher itself", "launcher owns --listen");
    refuses([] { (void)router_options::launcher_arguments(std::vector<std::string>{"--context", "8192"}); },
            "is not a strix-router option", "engine option refused on a pair launch");
    refuses([] { (void)router_options::launcher_arguments(std::vector<std::string>{"--max-queued"}); },
            "--max-queued: missing value", "missing forwarded value");
    std::ofstream(prices) << R"({"version":1,"version":2})";
    refuses([&] { (void)parse({adaptive}); }, "--adaptive-cluster", "duplicate calibration field");
}

} // namespace

int main() {
    try {
        optimal_default();
        explicit_incumbent();
        optimal_preset();
        values_and_errors();
        one_table();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "router cli: optimal default, incumbent preset and explicit-switch precedence, one option table\n";
    return 0;
}
