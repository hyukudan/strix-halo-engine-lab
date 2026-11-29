#pragma once
// ERNIE 5.5 Flash Preview serve binding: the family's options, its shared-API binding and its ServiceFactory for strix-serve.
//
// ONE RESOLVER: the native rank (apps/ernie_rank_main.hip) and the service read --rank / --model / --port / --ctx through
// the same pair::take_pair_option + pair::resolve_settings (include/strix/ernie/pair_session.hpp). The pair runs the shared
// session protocol there (lead_generate / follow): rank 0 is the HTTP leader, rank 1 the follower role of the shared shell.
// Request-level values (sampling, stop, reasoning) are resolved per request by the shared HTTP layer (src/serve/api.cpp);
// nothing here is a second defaults branch. EXACT: greedy unless the request samples (shared sampler, lead side).
#include "strix/ernie/pair_session.hpp"
#include "strix/serve/api.hpp"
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

struct Options {
    pair::Settings pair;                    // --rank / --model / --port / --ctx (the native rank's parser)
    std::string tokenizer;                  // --tokenizer PATH: default MODEL/tokenizer.json
    std::uint32_t max_tokens = pair::kDefaultMaxTokens;  // --max-tokens N: default reply cap (shared ApiConfig)
    std::string model_id;                   // --model-id NAME: the id the API reports (default: the chat binding's)
    bool max_tokens_given = false;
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
void bind_api(sv::ApiConfig&, const Options&, std::shared_ptr<const sv::BpeTokenizer>, const sv::SessionRuntime&);
[[nodiscard]] const char* usage();

struct SessionAssets {
    std::shared_ptr<const sv::BpeTokenizer> tokenizer;   // leader
    std::unique_ptr<sv::GenerationEngine> engine;        // leader: generates over the pair
    std::function<int()> follow;                         // follower: the protocol loop until the lead is done
};
using SessionAssetLoader = std::function<SessionAssets(const Options&, const TokenSamplerOptions&)>;
void install_session_service(sv::ServiceFactories& factories, SessionAssetLoader loader);
void install_session_service(sv::ServiceFactories& factories);
#ifdef STRIX_ERNIE_SERVE_HIP
SessionAssets load_hip_service(const Options&, const TokenSamplerOptions&);
#endif

}  // namespace strix::ernie::serve_engine
