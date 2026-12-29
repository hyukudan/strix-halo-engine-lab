// strix-router places API requests across independent workers, an admitted
// dual-role pair or a sharded leader. Physical ownership stays on the workers.
// The command line (option table, policy presets) is shared with the launchers: strix/serve/router_cli.hpp.

#include "strix/model_description.hpp"
#include "strix/profile/model_preset.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/replica_proxy.hpp"
#include "strix/serve/router_cli.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

} // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string_view> args(argv + 1, argv + argc);
        const auto command = strix::serve::parse_router_command_line(args);
        if (command.help) { std::cout << strix::serve::router_usage(); return 0; }
        const auto& proxy_config = command.proxy;
        const auto& server_config = command.server;
        const auto& description_path = command.description_path;
        std::optional<strix::profile::Name> tier;
        if (!command.tier.empty()) tier = strix::profile::parse_tier(command.tier);
        if (proxy_config.pair && (proxy_config.replicas.size() < 2U || description_path.empty()))
            throw std::invalid_argument("--pair requires a model description and at least two --replica endpoints");
        if (proxy_config.replicas.empty()) { std::cout << strix::serve::router_usage(); return 2; }
        if (proxy_config.replicas.size() > strix::serve::ReplicaRouter::kMaxReplicas)
            throw std::invalid_argument("at most 64 replicas");
        if (description_path.empty()) {
            if (tier) throw std::invalid_argument("--profile needs --description");
            if (command.explicit_replica) throw std::invalid_argument("--placement needs --description");
        }
        if (proxy_config.cluster) {
            for (const auto warning : strix::serve::cluster_price_warnings(*proxy_config.cluster))
                std::cerr << "strix-router: warning: " << warning << '\n';
        }
        if (command.print && description_path.empty()) {
            // The placement policy alone: nothing to admit without a model description.
            auto effective = strix::serve::Json::object();
            effective.set("router", strix::serve::router_policy_json(command));
            std::cout << effective.dump() << '\n';
            return 0;
        }
        strix::serve::ReplicaProxy proxy(proxy_config);
        if (!description_path.empty()) {
            const auto preset = strix::profile::resolve_replica_router(strix::model_description::load(description_path),
                tier, static_cast<std::uint32_t>(proxy_config.replicas.size()), command.explicit_replica);
            if (proxy_config.cluster && preset.requested != proxy_config.cluster->tier)
                throw std::invalid_argument("--adaptive-cluster: profile differs from the resolved model preset");
            if (command.print) {
                auto effective = preset.config;
                if (proxy_config.pair) effective.set("pair_decode", strix::serve::Json("replica"));
                effective.set("router", strix::serve::router_policy_json(command));
                std::cout << effective.dump() << '\n';
                return 0;
            }
            proxy.admit_distinct_workers();
            std::cout << "effective-multi-device " << preset.config.find("multi_device")->dump() << std::endl;
        } else if (proxy_config.cluster) {
            proxy.admit_distinct_workers();
        } else {
            proxy.refresh();
        }
        strix::serve::HttpServer server(server_config,
            [&](const strix::serve::HttpRequest& request, strix::serve::HttpResponseWriter& response) {
                proxy.handle(request, response);
            });
        server.listen();
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        const int poll_ms = command.poll_ms;
        std::thread poller([&] {
            while (!g_stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
                if (g_stop.load()) break;
                proxy.refresh();
            }
            server.stop();
        });
        std::size_t healthy = 0;
        for (const auto& s : proxy.states()) healthy += s.healthy ? 1U : 0U;
        std::cout << "strix-router listening on " << server_config.bind_address << ":" << server.port() << ", "
                  << healthy << "/" << proxy_config.replicas.size() << " replicas healthy" << std::endl;
        std::cout << "strix-router policy " << strix::serve::router_policy_json(command).dump() << std::endl;
        server.serve();
        g_stop.store(true);
        poller.join();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "strix-router: " << e.what() << "\n";
        return 1;
    }
}
