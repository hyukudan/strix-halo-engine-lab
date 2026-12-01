#pragma once
// ERNIE 5.5 Flash Preview serve binding: the family's options, its shared-API binding and its ServiceFactory for strix-serve.
//
// ONE RESOLVER: the native rank (apps/ernie_rank_main.hip) and the service read --rank / --model / --port / --ctx through
// the same pair::take_pair_option + pair::resolve_settings (include/strix/ernie/pair_session.hpp), and the cohort
// schedule through pair::cohort_config. Rank 0 is the HTTP leader on the shared CohortSession, rank 1 the follower role
// of the shared shell (pair::follow, the wire of the command line).
// Request-level values (sampling, stop, reasoning) are resolved per request by the shared HTTP layer (src/serve/api.cpp);
// nothing here is a second defaults branch. EXACT: greedy (the verify protocol returns the follower's ids).
#include "strix/ernie/serve_slots.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/ernie_chat.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/run.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <span>
#include <string>

namespace strix::ernie::serve_engine {

namespace sv = strix::serve;

inline constexpr const char* kFamily = "ernie";   // registry family and ServiceFactory key

inline constexpr std::uint32_t kCohortSlots = 8U;

struct Options {
    std::uint32_t world = 2U;                // --world 1|2: one node (the whole model) or the layer pair
    bool prefix_reuse = true;                // --prefix-cache on|off (--world 1 only)
    std::uint32_t session_cache_mb = 0U;
    std::optional<sv::CohortCliOptions> session_cli;
    pair::Settings pair;                    // --rank / --model / --port / --ctx (the native rank's parser)
    std::string tokenizer;                  // --tokenizer PATH: default MODEL/tokenizer.json
    std::string prompt_u32;                 // raw token input for the served route's one-shot CLI
    std::uint32_t max_tokens = pair::kDefaultMaxTokens;  // --max-tokens N: default reply cap (shared ApiConfig)
    std::string model_id;                   // --model-id NAME: the id the API reports (default: the chat binding's)
    bool max_tokens_given = false;
    std::uint32_t slots = kCohortSlots;
    bool slots_given = false;
    bool pair_decode_batch = false;        // explicit pending device identity and throughput receipts
    bool print_effective_config = false;    // --print-effective-config
    bool help = false;                      // --help
};

// The family argument parser (argument 0 is NOT a program name). Throws std::invalid_argument on an unknown option,
// a missing value or a malformed number.
[[nodiscard]] Options parse_options(std::span<const std::string> args);
// The tokenizer file the leader loads.
[[nodiscard]] std::string tokenizer_path(const Options&);
// The effective values, each with its origin, plus the context limits (labelled) and the levers where serving differs.
[[nodiscard]] sv::Json effective_config(const Options&);
// Fills the family hooks of the shared HTTP layer from the options (shared chat binding first).
void bind_api(sv::ApiConfig&, const Options&, std::shared_ptr<const sv::BpeTokenizer>);
[[nodiscard]] const char* usage();

// The leader's cohort: the engine declares its backend (the resident pair slots as a shared FixedKvCohort, the drafter
// bound as lane data) and the shared server owns everything else: queue, CohortSession (scheduling, lone-lane
// speculation), HTTP. The scheduling values are pair::cohort_config, the command line's own resolver.
struct LeaderAssets {
    std::shared_ptr<const sv::BpeTokenizer> tokenizer;
    std::unique_ptr<sv::CohortBackend> backend;
    sv::CohortConfig config;
    sv::CohortRetention retention;
    std::function<std::shared_ptr<const sv::CohortTurn>(const sv::GenerationJob&)> turn;
    std::chrono::microseconds arrival_gather{sv::CohortSessionHooks::kArrivalGather};
    bool greedy_id_only = false;
    std::function<void()> abort;   // a failed request leaves the pair link out of step: stop it (optional)
};
struct SessionAssets {
    LeaderAssets leader;                 // rank 0
    std::function<int()> follow;         // rank 1: the protocol loop until the lead is done
};

// The shared owner of a leader: queue + CohortSession over the engine's backend (no ERNIE scheduling).
class CohortOwner {
public:
    explicit CohortOwner(LeaderAssets& assets);
    [[nodiscard]] sv::GenerationQueue& queue() { return queue_; }
    [[nodiscard]] sv::CohortSession& session() { return session_; }
private:
    static sv::CohortSessionHooks hooks(LeaderAssets&);
    sv::GenerationQueue queue_;
    sv::CohortSession session_;
};

using SessionAssetLoader = std::function<SessionAssets(const Options&, const TokenSamplerOptions&)>;
void install_session_service(sv::ServiceFactories& factories, SessionAssetLoader loader);
void install_session_service(sv::ServiceFactories& factories);
#ifdef STRIX_ERNIE_SERVE_HIP
SessionAssets load_hip_service(const Options&, const TokenSamplerOptions&);
#endif

}  // namespace strix::ernie::serve_engine
