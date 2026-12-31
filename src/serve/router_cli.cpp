#include "strix/serve/router_cli.hpp"

#include "strix/model_description.hpp"
#include "strix/profile/model_preset.hpp"

#include <charconv>
#include <chrono>
#include <csignal>
#include <fstream>
#include <limits>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <thread>

namespace strix::serve {
namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

ClusterPolicy read_cluster_policy(std::string_view path) {
    std::ifstream input(std::string(path), std::ios::binary);
    if (!input) throw std::invalid_argument("--adaptive-cluster: cannot open calibration");
    constexpr std::size_t limit = 1U << 20;
    std::string bytes(limit + 1U, '\0');
    input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (input.bad() || !input.eof()) throw std::invalid_argument("--adaptive-cluster: unreadable or oversized calibration");
    bytes.resize(static_cast<std::size_t>(input.gcount()));
    try {
        return parse_cluster_policy(parse_json_unique(bytes, limit, 65536U));
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("--adaptive-cluster: ") + e.what());
    }
}

long long number(std::string_view name, std::string_view text, long long low, long long high) {
    long long value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < low || value > high)
        throw std::invalid_argument(std::string(name) + ": expected a number in [" + std::to_string(low) + ", "
            + std::to_string(high) + "]");
    return value;
}

double real(std::string_view name, std::string_view text, double low, double high) {
    double value = 0.0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !(value >= low && value <= high))
        throw std::invalid_argument(std::string(name) + ": expected a number in [" + std::to_string(low) + ", "
            + std::to_string(high) + "]");
    return value;
}

} // namespace

RouterCommandLine parse_router_command_line(std::span<const std::string_view> args) {
    RouterCommandLine c;
    c.server.port = 8090;
    c.server.max_connections = 256;
    auto& proxy = c.proxy;
    // Explicit policy switches, applied over the preset after the whole line is read.
    std::optional<WorkPolicy> work;
    std::optional<bool> guard, cap, escape;
    bool kv_given = false, preset_given = false, idle_given = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (arg == "--help" || arg == "-h") { c.help = true; return c; }
        if (arg == "--pair") {
            if (proxy.pair) throw std::invalid_argument("duplicate --pair");
            proxy.pair = true;
            continue;
        }
        if (arg == "--print-effective-config") { c.print = true; continue; }
        if (arg == "--allow-heterogeneous") { proxy.allow_heterogeneous = true; continue; }
        if (arg == "--work-aware" || arg == "--work-aware=tokens") { work = WorkPolicy::tokens; continue; }
        if (arg == "--work-aware=priced") { work = WorkPolicy::priced; continue; }
        if (arg == "--no-work-aware") { work = WorkPolicy::count; continue; }
        if (arg.starts_with("--work-aware=")) throw std::invalid_argument("--work-aware: expected tokens or priced");
        if (arg == "--idle-peer-guard") { guard = true; continue; }
        if (arg == "--no-idle-peer-guard") { guard = false; continue; }
        if (arg == "--slot-cap") { cap = true; continue; }
        if (arg == "--no-slot-cap") { cap = false; continue; }
        if (arg == "--session-escape-when-full") { escape = true; continue; }
        if (arg == "--no-session-escape-when-full") { escape = false; continue; }
        std::optional<std::string_view> inline_value;
        const auto* option = router_options::find(arg, &inline_value);
        if (!option || !option->takes_value) throw std::invalid_argument("unknown option " + std::string(arg));
        const std::string_view name = option->name;
        if (!inline_value && i + 1 >= args.size()) throw std::invalid_argument(std::string(name) + ": missing value");
        const std::string_view value = inline_value ? *inline_value : args[++i];
        if (name == "--replica") {
            auto endpoint = parse_replica_endpoint(value);
            if (!endpoint) throw std::invalid_argument("--replica: expected http://HOST:PORT");
            proxy.replicas.push_back(std::move(*endpoint));
        } else if (name == "--listen") {
            auto endpoint = parse_replica_endpoint(value);
            if (!endpoint) throw std::invalid_argument("--listen: expected HOST:PORT");
            c.server.bind_address = endpoint->host;
            c.server.port = endpoint->port;
        } else if (name == "--adaptive-cluster") {
            if (proxy.cluster) throw std::invalid_argument("duplicate --adaptive-cluster");
            proxy.cluster = read_cluster_policy(value);
        } else if (name == "--preset") {
            if (preset_given) throw std::invalid_argument("duplicate --preset");
            preset_given = true;
            c.preset = router_options::parse_preset(value);
        } else if (name == "--poll-ms") c.poll_ms = static_cast<int>(number(name, value, 10, 60000));
        else if (name == "--connect-timeout-ms") proxy.connect_timeout_ms = static_cast<int>(number(name, value, 1, 600000));
        else if (name == "--idle-timeout-s") {
            idle_given = true;
            proxy.idle_timeout_ms = static_cast<int>(number(name, value, 0, 86400) * 1000);
        }
        else if (name == "--block-bytes") proxy.block_bytes = static_cast<std::size_t>(number(name, value, 16, 1 << 20));
        else if (name == "--kv-bytes-per-token") {
            kv_given = true;
            proxy.kv_from_workers = value == "worker";
            proxy.kv_require_every_worker = false;
            proxy.kv_bytes_per_token = proxy.kv_from_workers ? 0U :
                static_cast<std::uint64_t>(number(name, value, 0, std::numeric_limits<long long>::max()));
        }
        else if (name == "--max-queued") proxy.max_queued = static_cast<std::size_t>(number(name, value, 0, 1 << 24));
        else if (name == "--queue-timeout-ms") proxy.queue_timeout_ms = static_cast<int>(number(name, value, 0, 3600000));
        else if (name == "--queue-aging-tokens-per-ms") proxy.queue_aging_tokens_per_ms = real(name, value, 0.0, 1e9);
        else if (name == "--cohort-dilation") proxy.cohort_dilation = real(name, value, 0.0, 1e3);
        else if (name == "--guard-min-prefix-tokens") proxy.guard_min_prefix_tokens =
            static_cast<std::uint64_t>(number(name, value, 0, std::numeric_limits<long long>::max()));
        else if (name == "--guard-cost-ratio") proxy.guard_cost_ratio = real(name, value, 1e-6, 1e6);
        else if (name == "--estimator-warmup-samples") proxy.estimator_warmup_samples =
            static_cast<std::uint32_t>(number(name, value, 0, 1 << 20));
        else if (name == "--estimator-stale-placements") proxy.estimator_stale_placements =
            static_cast<std::uint32_t>(number(name, value, 0, 1 << 20));
        else if (name == "--affinity-entries") proxy.affinity_entries = static_cast<std::size_t>(number(name, value, 1, 1 << 24));
        else if (name == "--max-connections") c.server.max_connections = static_cast<unsigned>(number(name, value, 1, 65535));
        else if (name == "--status-target") proxy.status_target = std::string(value);
        else if (name == "--description") c.description_path = std::string(value);
        else if (name == "--placement") {
            if (value != "replica") throw std::invalid_argument("--placement requires replica");
            c.explicit_replica = true;
        } else if (name == "--profile") c.tier = std::string(value);
        else throw std::invalid_argument("unknown option " + std::string(arg));
    }
    // The preset first, then every switch the command line states.
    if (c.preset == router_options::Preset::optimal) {
        if (!idle_given) proxy.idle_timeout_ms = 60000;
        proxy.work = WorkPolicy::priced;
        proxy.idle_peer_guard = true;
        proxy.slot_cap = true;
        if (!kv_given) {
            proxy.kv_from_workers = true;
            proxy.kv_require_every_worker = true;
        }
    }
    proxy.policy_preset = std::string(router_options::preset_name(c.preset));
    if (work) proxy.work = *work;
    if (guard) proxy.idle_peer_guard = *guard;
    if (cap) proxy.slot_cap = *cap;
    if (escape) proxy.session_escape_when_full = *escape;
    if (proxy.cluster) {
        const bool valid_replicas = proxy.cluster->memory_fit_single_node
            ? (proxy.replicas.size() >= 2U && proxy.replicas.size() <= ReplicaRouter::kMaxReplicas)
            : (proxy.replicas.size() == 1U);
        if (!valid_replicas)
            throw std::invalid_argument("--adaptive-cluster: need at least two whole workers or one sharded leader");
        if (!proxy.slot_cap || proxy.work != WorkPolicy::priced || proxy.cohort_dilation != 0 ||
            !(proxy.queue_aging_tokens_per_ms > 0))
            throw std::invalid_argument("--adaptive-cluster: need priced work, slot cap, positive aging and no scalar dilation");
        if (proxy.cluster->arrival_gather_ms && (proxy.max_queued < 2 ||
            proxy.cluster->arrival_gather_ms > static_cast<unsigned>(proxy.queue_timeout_ms / 2)))
            throw std::invalid_argument("--adaptive-cluster: gather needs two queue places and at most half the timeout");
    }
    return c;
}

Json router_policy_json(const RouterCommandLine& command) {
    const auto& p = command.proxy;
    Json out = Json::object();
    out.set("policy_preset", Json(p.policy_preset));
    out.set("allow_heterogeneous", Json(p.allow_heterogeneous));
    if (p.cluster) out.set("adaptive_cluster", cluster_policy_json(*p.cluster));
    out.set("work_policy", Json(std::string(work_policy_name(p.work))));
    out.set("idle_peer_guard", Json(p.idle_peer_guard));
    out.set("slot_cap", Json(p.slot_cap));
    out.set("session_escape_when_full", Json(p.session_escape_when_full));
    out.set("kv_reservation", Json(p.kv_bytes_per_token ? "config" : !p.kv_from_workers ? "off"
        : p.kv_require_every_worker ? "worker-if-every-worker-publishes" : "worker"));
    if (p.kv_bytes_per_token) out.set("kv_bytes_per_token", Json(p.kv_bytes_per_token));
    out.set("cohort_dilation", Json(p.cohort_dilation));
    out.set("guard_cost_ratio", Json(p.guard_cost_ratio));
    out.set("guard_min_prefix_tokens", Json(p.guard_min_prefix_tokens));
    out.set("max_queued", p.max_queued == ReplicaProxyConfig::kAutoMaxQueued ? Json("auto")
        : Json(static_cast<std::uint64_t>(p.max_queued)));
    out.set("queue_timeout_ms", Json(static_cast<std::uint64_t>(p.queue_timeout_ms)));
    out.set("idle_timeout_ms", Json(static_cast<std::uint64_t>(p.idle_timeout_ms)));
    out.set("queue_aging_tokens_per_ms", Json(p.queue_aging_tokens_per_ms));
    out.set("block_bytes", Json(static_cast<std::uint64_t>(p.block_bytes)));
    out.set("affinity_entries", Json(static_cast<std::uint64_t>(p.affinity_entries)));
    out.set("poll_ms", Json(static_cast<std::uint64_t>(command.poll_ms)));
    out.set("replicas", Json(static_cast<std::uint64_t>(p.replicas.size())));
    return out;
}

std::string_view router_usage() noexcept {
    return
        "usage: strix-router --replica http://HOST:PORT [--replica ...] [options]\n"
        "  --listen HOST:PORT        address to serve on (default 127.0.0.1:8090)\n"
        "  --pair                    route a model across 2..64 running replicas\n"
        "  --adaptive-cluster FILE   identity-pinned v1 JSON prices for 2..64 replicas or one sharded leader\n"
        "  --allow-heterogeneous     admit replicas with differing execution_identity (e.g. CUDA + HIP); requires\n"
        "                            matching model and distinct worker instances (default off)\n"
        "  --print-effective-config  print the resolved placement policy (and, with --description, the replica\n"
        "                            admission) without connecting to the workers\n"
        "  --preset optimal|incumbent  policy preset (default optimal). optimal = --work-aware=priced\n"
        "                            --idle-peer-guard --slot-cap and the workers' published KV credit while every\n"
        "                            healthy worker publishes one; incumbent = the earlier counting placement.\n"
        "                            An explicit switch below wins over the preset\n"
        "  --work-aware[=tokens]     place by outstanding token estimates\n"
        "  --work-aware=priced       place by expected milliseconds: prefill and decode ledgers priced with live\n"
        "                            time-to-first-token and per-event estimates from SSE streams (default)\n"
        "  --no-work-aware           count requests (the incumbent preset)\n"
        "  --idle-peer-guard         an idle replica takes a shared-prefix request from a busy one (default;\n"
        "                            --no-idle-peer-guard = off)\n"
        "  --guard-min-prefix-tokens N  shortest matched prefix a busy replica keeps despite an idle peer (default 0:\n"
        "                            one --block-bytes block with --work-aware=priced, 16 blocks otherwise)\n"
        "  --guard-cost-ratio X      priced: ... while its prefill-side cost is below X times the idle peer's\n"
        "                            (default 0.85; the decode both would pay is not compared)\n"
        "  --slot-cap                never place more generations on a worker than its slots_total; the rest wait\n"
        "                            in the admission queue (default; --no-slot-cap = off)\n"
        "  --session-escape-when-full  when a pinned session's holder is full and another replica is idle,\n"
        "                            move full-prompt requests to the idle peer (default off)\n"
        "  --max-queued N            requests that may wait for a slot, 0 = none (default: 4 x healthy slots)\n"
        "  --queue-timeout-ms N      longest wait for a slot before 503 + Retry-After (default 30000)\n"
        "  --queue-aging-tokens-per-ms X  queue order: prompt tokens minus X per waited ms (default 8); a short\n"
        "                            prompt's head start is bounded by half the queue timeout\n"
        "  --cohort-dilation X       priced policy: decode slowdown per request already decoding on a replica,\n"
        "                            as measured for this deployment (default 0 = no cohort term)\n"
        "  --estimator-warmup-samples N  samples discarded after a start, replacement or recovery (default 1)\n"
        "  --estimator-stale-placements N  placements after which an unsampled estimate is retried, 0 = never\n"
        "                            (default 32)\n"
        "  --kv-bytes-per-token N|worker  KV reserved per estimated token; 0 = none; worker = the\n"
        "                            value the workers publish in their status capacity (the default preset\n"
        "                            uses it only while every healthy worker publishes one), none when\n"
        "                            they publish none\n"
        "  --poll-ms N               status poll period per replica set (default 250)\n"
        "  --connect-timeout-ms N    connect timeout to a replica (default 2000)\n"
        "  --idle-timeout-s N        longest silence accepted from a replica, 0 = none (default 0)\n"
        "  --block-bytes N           prompt block size of the prefix affinity (default 1024)\n"
        "  --affinity-entries N      affinity table slots (default 4096)\n"
        "  --max-connections N       concurrent client connections (default 256)\n"
        "  --status-target PATH      replica status route (default /api/status)\n"
        "  --description PATH        model TOML: admit the replicas only if its [multi_device] resolves the\n"
        "                            replica form for this many endpoints (same resolver as strix run/serve --device-count N)\n"
        "  --placement replica      select the declared replica form explicitly\n"
        "  --profile exact|fast|turbo  tier of that admission (default: the model's presets.default)\n"
        "Value options also accept --name=value. `strix serve MODEL --pair --replica URL --replica URL -- OPTIONS`\n"
        "forwards every option above except --listen, --replica, --pair, --description, --profile and\n"
        "--print-effective-config, which the launcher sets.\n"
        "Placement: named session, then longest shared prompt prefix (unless that replica is more than one\n"
        "request busier), then least busy. The placement policies above change the last two steps.\n"
        "Router routes: GET /router/status, GET /health.\n";
}

int run_replica_router(const RouterCommandLine& command, std::ostream& out, std::ostream& err,
                       std::atomic<bool>* external_stop) {
    if (command.help) { out << router_usage(); return 0; }
    const auto& proxy_config = command.proxy;
    const auto& server_config = command.server;
    const auto& description_path = command.description_path;
    std::optional<strix::profile::Name> tier;
    if (!command.tier.empty()) tier = strix::profile::parse_tier(command.tier);
    if (proxy_config.pair && (proxy_config.replicas.size() < 2U || description_path.empty()))
        throw std::invalid_argument("--pair requires a model description and at least two --replica endpoints");
    if (proxy_config.replicas.empty()) { out << router_usage(); return 2; }
    if (proxy_config.replicas.size() > ReplicaRouter::kMaxReplicas)
        throw std::invalid_argument("at most 64 replicas");
    if (description_path.empty()) {
        if (tier) throw std::invalid_argument("--profile needs --description");
        if (command.explicit_replica) throw std::invalid_argument("--placement needs --description");
    }
    if (proxy_config.cluster) {
        for (const auto warning : cluster_price_warnings(*proxy_config.cluster))
            err << "strix-router: warning: " << warning << '\n';
    }
    if (command.print && description_path.empty()) {
        // The placement policy alone: nothing to admit without a model description.
        auto effective = Json::object();
        effective.set("router", router_policy_json(command));
        out << effective.dump() << '\n';
        return 0;
    }
    ReplicaProxy proxy(proxy_config);
    if (!description_path.empty()) {
        const auto preset = strix::profile::resolve_replica_router(strix::model_description::load(description_path),
            tier, static_cast<std::uint32_t>(proxy_config.replicas.size()), command.explicit_replica);
        if (proxy_config.cluster && preset.requested != proxy_config.cluster->tier)
            throw std::invalid_argument("--adaptive-cluster: profile differs from the resolved model preset");
        if (command.print) {
            auto effective = preset.config;
            if (proxy_config.pair) effective.set("pair_decode", Json("replica"));
            effective.set("router", router_policy_json(command));
            out << effective.dump() << '\n';
            return 0;
        }
        proxy.admit_distinct_workers();
        out << "effective-multi-device " << preset.config.find("multi_device")->dump() << std::endl;
    } else if (proxy_config.cluster) {
        proxy.admit_distinct_workers();
    } else {
        proxy.refresh();
    }
    HttpServer server(server_config,
        [&](const HttpRequest& request, HttpResponseWriter& response) {
            proxy.handle(request, response);
        });
    server.listen();
    std::atomic<bool>& stop = external_stop ? *external_stop : g_stop;
    if (!external_stop) {
        g_stop.store(false);
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
    }
    const int poll_ms = command.poll_ms;
    std::thread poller([&] {
        while (!stop.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
            if (stop.load()) break;
            proxy.refresh();
        }
        server.stop();
    });
    std::size_t healthy = 0;
    for (const auto& s : proxy.states()) healthy += s.healthy ? 1U : 0U;
    out << "strix-router listening on " << server_config.bind_address << ":" << server.port() << ", "
        << healthy << "/" << proxy_config.replicas.size() << " replicas healthy" << std::endl;
    out << "strix-router policy " << router_policy_json(command).dump() << std::endl;
    server.serve();
    stop.store(true);
    poller.join();
    return 0;
}

} // namespace strix::serve
