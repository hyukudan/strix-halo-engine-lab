#pragma once

#include "chat_runner.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/serve/session_runtime.hpp"
#include <cstddef>
#include <cstdint>

namespace strix::gemma4::engine {

// Family composition of production serve::ApiService and SessionRuntime.
// Chat jobs use the shared session owner; feature exports share backend access.
// Socket handling stays in src/serve.
// Owning, trusted library metadata. No request wire/session identity inference.
struct TurnCacheRequest {
    session::TurnMetadata metadata;
    strix::serve::CacheRetention retention = strix::serve::CacheRetention::retain;
};
struct TurnCacheConfig {
    session::Policy policy = [] { session::Policy p; p.enabled=false; return p; }();
    // Finite payload ceiling per entry and separate cache-work allocation budget.
    // The latter covers eager copies for all configured slots, not process RSS.
    std::uint64_t max_state_bytes = 0, max_transient_bytes = 0;
    std::function<std::optional<TurnCacheRequest>(const strix::serve::HttpRequest&, const ChatRequest&)> request;
};
class Api {
public:
    enum class Owner { standalone, external };
    Api(Backend& backend, std::shared_ptr<const gemma4::serve::Tokenizer> tokenizer,
        DraftFactory drafts = {}, DraftMode mode = DraftMode::automatic, std::string model = "nemotron-bolt-e4b",
        Request defaults = {}, strix::serve::DeploymentCallbacks deployment = {}, Owner owner = Owner::standalone, TurnCacheConfig turn_cache = {},
        std::size_t slots = 0);
    ~Api();
    void handle(const strix::serve::HttpRequest& request, strix::serve::HttpResponseWriter& writer);
    strix::serve::SessionRuntime& runtime();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Chat jobs that decode together in serve: STRIX_G4_SERVE_SLOTS (1..8, default 8), or 1 with
// STRIX_G4_SERVE_BATCH=0 (one chat job at a time). Api's `slots` argument (a deployment plan's) replaces the variable.
[[nodiscard]] std::size_t serve_slots(std::size_t requested = 0, bool single_pass = false);
[[nodiscard]] std::size_t serve_slots(std::size_t requested, const Backend& backend, bool has_drafts);
// One-line startup diagnostic when a HIP device backend runs the legacy SessionEngine/Coordinator route instead of
// configure_packed() (empty for packed backends or non-device backends).
[[nodiscard]] std::string legacy_serve_route_notice(const Backend& backend, std::size_t slots);
// Slots of the shared-decoder cohort routes: one native frame by default, up to Gemma4CohortDecoder::kPassRows on request.
[[nodiscard]] std::size_t cohort_serve_slots(std::size_t requested = 0);
// The prompt prefix cache of the serve routes, one pair of switches for the Coordinator route and the cohort route:
// STRIX_G4_SERVE_PREFIX (default on; 0 = off) and STRIX_G4_SERVE_PREFIX_MB (default 4096). Off when serve batching
// is off, as on the Coordinator route.
struct ServePrefixPolicy {
    bool enabled = false;
    std::size_t max_entries = 16;
    std::uint64_t max_bytes = 0;
};
[[nodiscard]] ServePrefixPolicy serve_prefix_policy();
ChatRequest parse_chat_request(const strix::serve::Json& json, DraftMode default_mode = DraftMode::automatic,
    const Request& defaults = {});

} // namespace strix::gemma4::engine
