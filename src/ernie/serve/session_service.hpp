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
#include "strix/session/kv_precision.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>

namespace strix::weight::rot_lut::family { struct Binding; }

namespace strix::ernie::serve_engine {

namespace sv = strix::serve;

inline constexpr const char* kFamily = "ernie";   // registry family and ServiceFactory key

inline constexpr std::uint32_t kCohortSlots = 8U;

// Resident KV rows of the default launch (kCohortSlots lanes of pair::kContextLimit positions): the per-rank cache
// budget the served default runs with. Without --slots, a longer --ctx keeps this budget with fewer lanes instead of
// collapsing to one serialized lane: lanes = budget / ctx, clamped to 1..kCohortSlots (32K: 4, 64K: 2, 128K+: 1).
// Both ranks resolve the same value from the same options (agree_cohort refuses a mismatch). --slots N overrides it.
inline constexpr std::uint64_t kResidentRowBudget = std::uint64_t{kCohortSlots} * pair::kContextLimit;
[[nodiscard]] constexpr std::uint32_t auto_slots(std::uint32_t context) noexcept {
    if (context == 0U) return kCohortSlots;
    const auto lanes = kResidentRowBudget / context;
    return lanes == 0U ? 1U : lanes > kCohortSlots ? kCohortSlots : static_cast<std::uint32_t>(lanes);
}

struct Options {
    std::uint32_t world = 2U;                // --world 1|2: one node (the whole model) or the layer pair
    bool prefix_reuse = true;                // --prefix-cache on|off (one node, and both ranks of the layer pair)
    bool prefix_reuse_given = false;         // --prefix-cache was on the command line
    std::uint32_t session_cache_mb = 0U;
    std::optional<sv::CohortCliOptions> session_cli;
    pair::Settings pair;                    // --rank / --model / --port / --ctx (the native rank's parser)
    session::kv_precision::Resolution kv;
    std::string tokenizer;                  // --tokenizer PATH: default MODEL/tokenizer.json
    std::string prompt_u32;                 // raw token input for the served route's one-shot CLI
    std::uint32_t max_tokens = pair::kDefaultMaxTokens;  // --max-tokens N: default reply cap (shared ApiConfig)
    std::string model_id;                   // --model-id NAME: the id the API reports (default: the chat binding's)
    bool max_tokens_given = false;
    std::uint32_t slots = kCohortSlots;
    bool slots_given = false;
    bool lane_speculation = false;
    // draft_lanes: with lane speculation, the DSpark proposals of a round's lanes run in shared drafter passes (one
    // multi-lane pass, one pair message on the layer pair). Resolved by resolve_draft_lanes; both ranks agree it in the
    // cohort hello. STRIX_ERNIE_DSPARK_LANES=0 restores one drafter pass per lane.
    bool draft_lanes = false;
    sv::ServedMixedRounds mixed_rounds;
    // --pair-decode-batch on|off. Not given: on for the layer pair with two or more slots (packed rounds: one forward
    // per rank for every ready lane), off otherwise. `off` restores one physical decode row per pass.
    bool pair_decode_batch = false;
    bool pair_decode_batch_given = false;
    // --pair-decode-shape grouped|rotated|auto (rank 0, packed rounds). grouped stays the default: the ids identity of
    // rotated against grouped rounds is a device check (src/ernie/serve/hip_session.hip, kDecodeRowsInvariant).
    std::string pair_decode_shape = "grouped";
    // --pair-layout layer-cut|tensor|auto (--world 2; --layer-cut and --tp are the native rank's spellings). layer-cut:
    // the 22 / 21 pair with resident lanes. tensor: both ranks run all layers of one lane, every HTTP request as the
    // native tensor-parallel request (--slots 1; match both ranks). auto: tensor when the launch has one lane and
    // only TP-compatible options, else layer-cut. layer-cut stays the default until the served two-rank identity
    // receipt of the tensor route exists.
    std::string pair_layout = "layer-cut";
    bool tensor_pair = false;               // resolved: this launch serves the tensor-parallel pair
    bool print_effective_config = false;    // --print-effective-config
    bool help = false;                      // --help
};

// The family argument parser (argument 0 is NOT a program name). Throws std::invalid_argument on an unknown option,
// a missing value or a malformed number.
[[nodiscard]] Options parse_options(std::span<const std::string> args);
// The draft_lanes value of a launch: lane speculation with two or more slots and the DSpark arm (auto or dspark), the
// switch STRIX_ERNIE_DSPARK_LANES (default on), and the row sweeps whose per-row bits the lane pass keeps (decoded_tile
// off; on, the switch is declined by name). Lookup drafting and one-slot launches have no lane pass to share.
[[nodiscard]] bool resolve_draft_lanes(const Options&, std::ostream& declines);
// Why this launch cannot serve the tensor-parallel pair (nullptr: it can). Both ranks evaluate it on the same options.
[[nodiscard]] const char* tensor_pair_refusal(const Options&);
// The tokenizer file the leader loads.
[[nodiscard]] std::string tokenizer_path(const Options&);
[[nodiscard]] session::Identity local_state_identity(const Options&, std::string_view rot_lut_tag);
// The effective values, each with its origin, plus the context limits (labelled) and the levers where serving differs.
[[nodiscard]] sv::Json effective_config(const Options&);
// Whether aligned prompt and reply reuse runs on this route, and why not when it does not. One node and the layer pair
// (--world 2: both ranks keep each lane's rows and resume in step, negotiated in the cohort hello) reuse exact rows; the
// tensor-parallel pair and approximate prefill carry nothing, so --prefix-cache on (the default) has no effect there:
// `ignored` says the option asked for reuse the route cannot give. Effective config and /v1/capabilities report it;
// prefix_cache_notice is the startup line (empty when reuse runs or was switched off by the operator).
struct PrefixCacheStatus {
    bool active = false;
    bool ignored = false;
    const char* reason = "";
};
[[nodiscard]] PrefixCacheStatus prefix_cache_status(const Options&);
[[nodiscard]] std::string prefix_cache_notice(const Options&);
[[nodiscard]] sv::Json prefix_cache_capability(const Options&);  // the prefix_cache object of /v1/capabilities
// The rot_lut object of the effective config and /v1/capabilities for a requested pack path (STRIX_ROT_LUT_PACK; empty:
// off): whether a pack is requested, the stage this route evaluates from it and the rank that binds it, or the decline
// / refusal by name. Inspection reads the pack index only; checkpoint and payload verification remain load-time gates.
// A loaded service supplies its verified binding so capabilities report the actual tag and consumed stage.
[[nodiscard]] sv::Json rot_lut_status(const Options&, const std::string& pack,
                                    const ::strix::weight::rot_lut::family::Binding* bound = nullptr);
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
    bool greedy_id_only = true;    // greedy requests read the follower's ids, not its score rows (--greedy-id-only 0)
    std::function<void()> abort;   // a failed request leaves the pair link out of step: stop it (optional)
    // Readiness of the pair behind the backend (optional; any thread): false once a pair step failed and the link was
    // aborted. The leader then answers /health with "failed" (503) instead of staying "ok" while every request throws.
    std::function<bool()> healthy;
    std::optional<sv::Json> rot_lut;  // verified load-time status for /v1/capabilities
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
