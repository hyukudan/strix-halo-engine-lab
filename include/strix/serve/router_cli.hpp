#pragma once

// strix-router's command line parsed into the proxy and listener configuration (the option table and the presets
// are strix/serve/router_options.hpp). Shared by the router binary and its tests, so the preset and the explicit
// switches resolve in one place.

#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/replica_proxy.hpp"
#include "strix/serve/router_options.hpp"

#include <atomic>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>

namespace strix::serve {

struct RouterCommandLine {
    ReplicaProxyConfig proxy;
    HttpServerConfig server;
    int poll_ms = 250;
    std::string description_path;
    std::string tier;              // --profile word, parsed by the caller's model preset resolver; empty: unset
    bool explicit_replica = false; // --placement replica
    bool print = false;            // --print-effective-config
    bool help = false;
    router_options::Preset preset = router_options::Preset::optimal;
};

// Parses argv[1..] (`args` excludes the program name). The preset fills every policy whose own switch was not given;
// an explicit switch wins whatever its position. Throws std::invalid_argument naming the option.
[[nodiscard]] RouterCommandLine parse_router_command_line(std::span<const std::string_view> args);

// The resolved placement policy (the members GET /router/status reports for it), for --print-effective-config.
[[nodiscard]] Json router_policy_json(const RouterCommandLine& command);

// The help text of strix-router.
[[nodiscard]] std::string_view router_usage() noexcept;

// Runs the replica router front end for a parsed command line. When external_stop is null, SIGINT/SIGTERM
// handlers are installed to request shutdown; otherwise the caller owns signal handling and shutdown.
int run_replica_router(const RouterCommandLine& command, std::ostream& out, std::ostream& err,
                       std::atomic<bool>* external_stop = nullptr);

} // namespace strix::serve
