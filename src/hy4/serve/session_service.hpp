#pragma once
// Hy4-flash serve binding: the family's options, its shared-API binding and its ServiceFactory for strix-serve.
//
// ONE RESOLVER: the native rank and the service use the same profile parser and resolver.
// strix-serve passes the arguments after `--` verbatim. Host inspection has no device facts.
// Request-level values (reasoning effort, sampling, stop, tool grammar) are resolved per request by the shared HTTP layer
// (src/serve/api.cpp) from the ApiConfig that bind_api fills; nothing here is a second defaults branch.
#include "strix/hy4/placement_policy.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/cluster_handoff.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/hy4_chat.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/run.hpp"
#include "strix/session/kv_precision.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <string>

namespace strix::gguf { struct FileInfo; }

namespace strix::hy4::serve {

namespace sv = strix::serve;

inline constexpr const char* kFamily = "hy4_flash";       // registry family and ServiceFactory key
inline constexpr const char* kArchitecture = "hy_v4_flash";  // GGUF general.architecture

struct Options {
    ::strix::profile::Inputs profile;         // same profile and explicit lever inputs as the native rank
    ::strix::session::kv_precision::Resolution kv;
    std::string gguf;                       // --gguf PATH: first part of the pack (tokenizer, chat template, weights)
    std::string vision;                     // --vision PATH: checkpoint dir (config.json + safetensors), shard or GGUF mmproj
    std::string prompt_u32;                 // one greedy request through the selected serving backend
    std::uint64_t ctx = 0;                  // --ctx N: context cap; 0 = model default_context or the pack's context_length
    std::optional<std::uint64_t> default_context;  // optional root default_context from models/*.toml
    std::optional<std::uint32_t> prompt_rows;
    std::optional<bool> head_q8;
    std::uint32_t max_tokens = 4096;        // --max-tokens N: default reply cap (shared ApiConfig::default_max_tokens)
    std::string model_id = "hy4-flash";     // --model-id NAME: the id the API reports
    bool ctx_given = false, max_tokens_given = false, model_id_given = false;
    bool print_effective_config = false;    // --print-effective-config: print effective_config and exit
    bool help = false;                      // --help
    bool no_mtp = false;                    // --no-mtp: the shared speculation opt-out (as the native rank)
    std::string dfly;                       // --dfly FILE|beside|off (empty: discover beside the pack)
    // Registry-derived [drafter.policy] block settings (populated by strix-serve from the selected model description,
    // independent of the user-visible --model-id alias).
    std::optional<bool> block_drafter_policy_enabled;
    std::string block_drafter_policy_sidecar;
    // --slots N: concurrent requests on one forward (shared slot cohort, every row bitwise its slot alone). 1 = one lane,
    // requests queue. N > 1 keeps the per-lane MTP chain and offers DFly2 when one lane is active.
    std::uint32_t slots = 1;
    bool slots_given = false;
    bool lane_speculation = false;
    sv::ServedMixedRounds mixed_rounds;
    std::uint32_t pair_cut = 0, prefix_cache_mb = 0;
    std::optional<unsigned> pair_rank;
    std::uint16_t pair_port = 29651;
    std::string peer, transport;
    bool sessions = false;
    bool tensor_pair = false;               // --tp2: one whole-model lane, collectively decoded
    // --tp2 only: STRIX_HY4_TP_SERVE_SPEC (default on). 0 = the served tensor lane decodes plain while one node keeps
    // its speculative default (the tensor pair's own rollback; --no-mtp / STRIX_MTP=0 still turn every route off).
    bool tp_speculation = true;
    // --tp2 only: STRIX_HY4_TP_DEVICE_EXCHANGE (default off). 1 = open_device_link(..., true) so DeviceExchange can be
    // A/B'd cleanly with STRIX_TP_CHANNEL=0 and STRIX_DIST_ROUTE_HOST_MAX_BYTES=0.
    bool tp_device_exchange = false;
    // --tp2 only: prompt prefill route (auto | one | stages | ring). Default: auto (context-parallel window ring when
    // >= 2 full prompt windows of >= 256 rows, else one-node prefill on each rank). Also STRIX_HY4_TP_PREFILL_ROUTE.
    std::string prefill_route = "auto";
    bool prefill_route_given = false, prefill_route_from_env = false;
    // --tp2 dual-role (C=1 TP2 <-> C=2 DP2, 0 B wire, 0 weight reload):
    // --cluster-group NAME binds ClusterHandoff on both ranks (requires !tp_ep2_active() and full local drafters on
    // both ranks when speculation is enabled). --cluster-leader-url URL is rank 1's control path to rank 0 for split.
    std::string cluster_group;
    std::string cluster_leader_url;
};

// The family argument parser (argument 0 is NOT a program name). Throws std::invalid_argument on an unknown option,
// a missing value or a malformed number.
[[nodiscard]] Options parse_options(std::span<const std::string> args);

// What the pack contributes without device work (header read only): its chat dialect and context length.
struct PackFacts {
    sv::Hy4ChatDialect dialect{};          // official ":opensource" release when no pack is given
    bool dialect_from_pack = false;
    std::uint64_t context_length = 0;       // 0 = unknown (no pack)
    bool next_token_block = false;          // <arch>.nextn_predict_layers > 0: the pack ships the MTP drafter block
    // The model's sampling card: generation_config.json, or the pack's general.sampling.* when present. Documented in the
    // effective config; requests use them only when the client sends them (the default stays exact greedy).
    double card_temperature = 0.9, card_top_p = 1.0;
    std::int64_t card_top_k = -1;
    bool card_from_pack = false;
};
[[nodiscard]] PackFacts pack_facts(const Options& options, const gguf::FileInfo& info);
[[nodiscard]] PackFacts read_pack_facts(const Options& options);
// Resolved serving context: explicit CLI --ctx wins (0 restores the pack's full context_length);
// otherwise the model TOML's optional default_context applies; otherwise the pack's context_length.
[[nodiscard]] std::uint64_t effective_context(const Options& options, const PackFacts& pack) noexcept;

// The served decode route of a whole-model lane (one node, or a --tp2 rank): the native rank's shared speculation
// decision (--no-mtp / STRIX_MTP=0 opt out), plus the tensor pair's own switch (source "tp-serve-opt-out"). The layer
// pair holds no whole model and reports the CLI opt-out source. The effective configuration and the loader read this.
[[nodiscard]] ::strix::session::SpeculationDecision served_speculation(const Options& options, const PackFacts& pack);

// Inspection and the device loader use the same physical capacity and draft
// policy. Only the HTTP tensor leader runs drafts, even with both ranks verifying.
struct ServedDecode {
    ::strix::session::SpeculationDecision speculation;
    std::uint32_t verify_rows;
    bool wide_cohort, mtp, drafts_here;
    [[nodiscard]] bool load_mtp() const { return mtp && drafts_here; }
    [[nodiscard]] std::uint64_t tensor_contract() const {
        return (speculation.enabled ? 1ULL : 0ULL) | (mtp ? 2ULL : 0ULL);
    }
};
[[nodiscard]] ServedDecode served_decode(const Options& options, const PackFacts& pack);
// Dual-role TP2 <-> DP2 admission contracts (shared by hip_session.cpp and host unit tests):
// - hy4_tp_replica_plan sets whole_weights = !tp_ep2_active so ClusterReplicaPlan::complete() cleanly refuses
//   dual-role whenever EP2 sharding dropped half of the trunk experts.
// - hy4_tp_whole_drafter enforces full local drafters (MTP + DFly2 when expected) on both ranks so C=2 (DP2, 1+1)
//   runs full TURBO + DFly2 on both nodes, never plain decode on rank 1.
[[nodiscard]] sv::ClusterReplicaPlan hy4_tp_replica_plan(
    std::uint64_t execution_fp, std::uint64_t layout_fp, bool tp_ep2_active) noexcept;
[[nodiscard]] bool hy4_tp_whole_drafter(
    bool speculative, bool mtp_expected, bool has_nextn, bool dfly_expected, bool has_dfly) noexcept;
inline constexpr bool kSerialSamples = true;

// The effective values, each with its origin, plus every lever where serving differs from the CLI and why.
[[nodiscard]] sv::Json effective_config(const Options& options, const PackFacts& pack);

// Fills the family hooks of the shared HTTP layer (renderer, parser, tool marker, stop, thinking, sampling policy,
// and optional served vision adapter). When vision_adapter is null, ApiConfig::vision and capabilities are unchanged.
void bind_api(sv::ApiConfig& config, const Options& options, const PackFacts& pack,
              std::shared_ptr<sv::ApiMediaAdapter> vision_adapter = {}, std::string vision_arithmetic = {},
              std::function<void(std::uint64_t)> vision_on_epoch = {});

[[nodiscard]] const char* usage();
// prompt_slice: the verify rows (kMaxVerifyRows) or, with the pair's prompt windows, the context (a whole prompt is one
// lone piece, the one-node slot serve's rule).
[[nodiscard]] sv::CohortConfig layer_pair_schedule(sv::PrefillGroupPolicy grouping, bool burst,
                                                   std::uint32_t prompt_slice);

struct SessionAssets {
    std::unique_ptr<sv::SessionService> pair;
    std::shared_ptr<const sv::ApiTokenizer> tokenizer;
    std::unique_ptr<sv::GenerationEngine> engine;  // one lane (--slots 1)
    // --slots N > 1: the shared cohort backend over the slots of one forward (owned by `owner`) and its scheduling.
    std::shared_ptr<void> owner;
    sv::CohortBackend* cohort = nullptr;
    sv::CohortConfig cohort_config{};
    std::uint64_t context_tokens = 0;
    std::uint32_t vocab = 0;  // prompt ids below it (the cohort validates jobs before they reach a slot)
    // Shared KV home (one-node retention, --prefix-cache-mb / --sessions). identity.known() == false: off.
    sv::CohortRetention retention{};
    std::uint64_t max_session_state_bytes = 0;
    std::string retention_topology;
    // Replica router admission (serve::worker_execution_identity text); empty = the loader publishes none.
    std::string execution_identity;
    // Served vision (--vision PATH, one-node only). Null/empty when vision is off (text-only path unchanged).
    std::shared_ptr<sv::ApiMediaAdapter> vision_adapter;
    std::string vision_arithmetic;
    std::function<void(std::uint64_t)> vision_on_epoch;
    std::function<void(const sv::GenerationJob&, sv::CohortRequest&)> prepare_embeds;
    std::function<void(std::uint64_t)> withdraw_embeds;
};
using SessionAssetLoader = std::function<SessionAssets(const Options&, const PackFacts&)>;
[[nodiscard]] sv::Json placement_config(const model_description::ModelDescription&, const md::Query&);
void install_session_service(sv::ServiceFactories& factories, SessionAssetLoader loader);
void install_session_service(sv::ServiceFactories& factories);
#ifdef STRIX_HY4_SERVE_HIP
SessionAssets load_hip_service(const Options&, const PackFacts&);
#endif
#ifdef STRIX_HY4_SERVE_CUDA
SessionAssets load_cuda_service(const Options&, const PackFacts&);
#endif

// GGUF admission (strix/model_family_registry.hpp) for architecture hy_v4_flash, validated by the pack's tensor naming
// map resolver (strix/weight/tensor_map.hpp hy4_flash_map). Idempotent.
void register_family();

}  // namespace strix::hy4::serve
