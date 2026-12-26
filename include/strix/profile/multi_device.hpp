#pragma once

#include "strix/engine_profile.hpp"
#include "strix/dist/mesh.hpp"
#include "strix/model_description.hpp"
#include "strix/serve/json.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Multi-device placement as model DATA: the [multi_device] section of a model TOML, resolved once by the shared
// profile resolver for the CLI, the server and the replica router (one function, one effective config).
//
//   [multi_device]
//   version = 1
//   default = "replica"          # form used when no regime matches; "single" when absent
//   fallback = "single"          # form used when the default cannot run (too few devices, tier); "single" when absent
//   order = ["short", "long"]    # regime evaluation order; required when there is more than one regime
//
//   [multi_device.forms.replica]    ranks (minimum devices), objective
//   [multi_device.forms.layers]     ranks, axis, cut or cuts, components, window_rows, state, wire
//   [multi_device.forms.tensor]     ranks, stages, components, expert_partition, expert_shares, wire,
//                                   rows_per_message, draft_placement, draft_rank
//   [multi_device.forms.hybrid_ep_tp] same fields as tensor, expert_partition = "expert_ids";
//                                      optional expert_schedule = "route-balanced" (explicit placement only)
//   [multi_device.forms.speculation] ranks, draft_placement, draft_rank, wire, rows_per_message
//   [multi_device.forms.prefill_decode] two whole-model ranks, reference wire
//   [multi_device.forms.ring]       ranks, window_rows, wire (context-parallel window ring prefill)
//
//   [multi_device.regimes.NAME]     phase, min/max_prompt_rows, min/max_context_tokens,
//                                   min/max_ready_requests, min_tier, prefer,
//                                   wire, lever, enabled
//
// A model without the section resolves `single`: nothing a launcher passes to an engine changes. Forms that are not
// declared are unavailable. The wire `reference` keeps every site's native exact contract (BF16 joins stay BF16, FP32
// partials stay FP32); narrower wires (fp16, fp8-*) are FAST / TURBO data and never resolve under EXACT. A regime
// whose `enabled = false` is kept as data (awaiting its receipt) and never selected.
namespace strix::device { struct Topology; }
namespace strix::pair::partition { struct Cluster; }
namespace strix::profile::multi_device {

// Rank-ordered host cost inputs. An unpriced rank or a missing required link is an error.
[[nodiscard]] pair::partition::Cluster partition_cluster(const device::Topology& topology);

enum class Form { single, replica, layers, tensor, speculation, hybrid_ep_tp, rotated, grouped, rows, prefill_decode, ring };
enum class Phase { request, prefill, decode };
enum class ExpertSchedule { incumbent, route_balanced };

[[nodiscard]] std::string_view form_name(Form) noexcept;
[[nodiscard]] std::optional<Form> parse_form(std::string_view) noexcept;
[[nodiscard]] std::string_view phase_name(Phase) noexcept;
// True for a wire that keeps the reference bits (reference, bf16-exact).
[[nodiscard]] bool exact_wire(std::string_view wire) noexcept;

struct FormSpec {
    Form form = Form::single;
    std::uint32_t ranks = 1;              // single: 1; replica: minimum devices; layers/tensor/speculation: ranks used
    std::string wire = "reference";
    std::uint32_t draft_rank = 0;
    std::string draft_placement = "none";
    ExpertSchedule expert_schedule = ExpertSchedule::incumbent;
    std::map<std::string, serve::Json, std::less<>> fields;   // every validated key, for the effective config
    std::vector<std::uint32_t> cuts;       // explicit layer boundaries for N stages
};

struct Regime {
    std::string name;
    Phase phase = Phase::request;
    std::optional<std::uint64_t> min_prompt_rows, max_prompt_rows, min_ready_requests, max_ready_requests;
    std::optional<std::uint64_t> min_context_tokens, max_context_tokens;
    Name min_tier = Name::standard;
    std::vector<Form> prefer;
    std::string wire;                     // "" = the form's wire
    std::string lever;                    // nonempty: requires a matching measured band for this regime
    bool enabled = true;
    bool measured = false;
    std::optional<std::uint32_t> ranks;    // receipt world, or the available world for an unmeasured regime
};

struct LegacySwitch {
    std::string env, key;
};

struct Policy {
    std::int64_t version = 0;             // 0 = the model declares no [multi_device] section
    Form default_form = Form::single;
    Form fallback = Form::single;
    std::map<Form, FormSpec> forms;       // always holds single
    std::vector<Regime> regimes;          // evaluation order
    std::vector<LegacySwitch> legacy;     // [multi_device.legacy_env]: this model's engine-read switches
};

// Throws std::invalid_argument naming the offending key.
[[nodiscard]] Policy parse_policy(const model_description::ModelDescription&);

// The deployment's measured comparison is scoped to a single pair, link and layout.
struct PrefillDecodeBand {
    Name tier = Name::standard;
    std::uint64_t min_active_decodes = 0, max_active_decodes = 0;
    double p95_ttft_ms = 0, ttft_limit_ms = 0, p99_itl_ratio = 0;
};

struct BandReceipt {
    std::string id, model, lever, pair, link, layout, device;
    std::uint64_t min_context = 0, max_context = 0;
    std::uint64_t min_prompt_rows = 0, max_prompt_rows = 0;
    std::uint64_t min_decode_tokens = 0, max_decode_tokens = 0;
    double speedup = 0, single_speedup = 0, noise = 0;
    std::uint32_t ranks = 2;
    std::optional<PrefillDecodeBand> prefill_decode{};
};
[[nodiscard]] BandReceipt load_band_receipt(const std::string& path);

struct Execution {
    std::string model, pair, link, layout, device;
    std::uint64_t context = 0, decode_tokens = 0;  // context 0: unknown for a bounded regime
    const BandReceipt* receipt = nullptr;
};

// Set by the request scheduler after checking residency, native state compatibility and slot capacity.
struct PrefillDecodeAdmission {
    bool compatible_whole_models = false;
    bool producer_available = false;
    bool decode_slot_reserved = false;
    std::uint64_t active_decodes = 0;
};

struct Query {
    Name tier = Name::standard;
    Phase phase = Phase::request;
    std::optional<std::uint64_t> prompt_rows;   // unknown: a regime with a row bound does not match
    std::uint64_t ready_requests = 1;
    std::uint32_t devices = 1;                  // whole-model capable devices available to this launch
    Execution execution;
    bool rank_executor = false;   // native binding executes both layer and tensor pair forms
    std::optional<Form> placement;              // explicit --placement: wins or refuses, never silently replaced
    std::shared_ptr<const device::Topology> topology;
    std::string asset;                        // checkpoint for the N-rank cost model
    std::optional<PrefillDecodeAdmission> prefill_decode{};
};

// Common launch input for CLI and server. An N-node topology supplies the world when --device-count is omitted.
void configure_topology(Query&, std::string_view path, std::optional<std::uint32_t> devices = {},
                        std::string_view rank = {}, std::span<const std::string> arguments = {});

struct LegacyOverride {
    std::string env, value, key;
};

struct Decision {
    Form form = Form::single;
    std::uint32_t ranks = 1;
    std::string wire = "reference";
    std::string rule = "absent";                // absent | explicit | regime:NAME | default | fallback
    std::string reason;
    std::string ladder_reference;
    std::vector<LegacyOverride> legacy;
    serve::Json partitions;                    // predictions by phase and concurrency, absent on the legacy route
    std::vector<std::uint32_t> cuts;
    ExpertSchedule expert_schedule = ExpertSchedule::incumbent;
    [[nodiscard]] serve::Json json(const Policy&, const Query&) const;
};

// Explicit placement > first matching enabled regime (in `order`) whose preferred form can run > default > fallback
// > single. An explicit placement that cannot run throws std::invalid_argument with the reason.
[[nodiscard]] Decision select(const Policy&, const Query&);

// The model's legacy inventory: its own engine-read switches, each with the [multi_device] key planned to replace it
// (declared by the model under [multi_device.legacy_env]; no model's names live in this code). They still act inside the
// engines that read them (no kit breaks) and no resolver reads the planned keys yet, so the resolver only lists the set
// ones of the selected model in the effective JSON (env, value, read by the engine); it names no key until it is read.
[[nodiscard]] std::vector<LegacyOverride> legacy_overrides(const Policy&, const Lookup& env = {});

// Inspection and execution are distinct. Inspection (--print-effective-config, --dry-run) reports any selected form
// (Decision::json names who executes it). A launch is admitted only for the form its entry point executes:
//   engine  one engine process (strix run / serve, strix-serve, a native backend launcher) executes `single`;
//   router  strix-router, which holds the whole-model endpoints, executes `replica`;
//   prefill_decode  a scheduler with compatible whole-model peers and a reserved import slot.
// Anything else throws std::invalid_argument with the rule and reason (a replica launch outside the router is told
// to start one worker per endpoint and the router). No executed form carries a bit-changing wire.
enum class Executor { engine, router, prefill_decode, rank_engine };
[[nodiscard]] std::string_view executed_by(Form) noexcept;
void admit(const Decision&, Executor);

// One call for every launcher: parse + select + legacy report.
[[nodiscard]] Decision resolve(const model_description::ModelDescription&, const Query&, const Lookup& env = {});
[[nodiscard]] Decision resolve(const model_description::ModelDescription&, const Policy&, const Query&, const Lookup& env = {});

// Pair startup agreement. Each rank resolves its placement from its own inputs (receipt, flags), so a stale or missing
// receipt on one rank would start the two ranks on different forms. Before the first collective of the chosen form the
// ranks exchange this vote (the decided form plus an FNV-1a 64 of the ladder reference) over the host link and refuse
// on any difference. Same-host binaries only: the vote is raw bytes in host order.
inline constexpr std::uint32_t kPlacementVoteMagic = 0x504c5631U;  // "PLV1"
struct PlacementVote {
    std::uint32_t magic = kPlacementVoteMagic;
    std::uint32_t form = 0;
    std::uint64_t reference = 0;
};
static_assert(sizeof(PlacementVote) == 16U);
[[nodiscard]] constexpr std::uint64_t placement_reference_hash(std::string_view reference) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char c : reference) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    return h;
}
[[nodiscard]] constexpr PlacementVote placement_vote(Form form, std::string_view ladder_reference) noexcept {
    return {kPlacementVoteMagic, static_cast<std::uint32_t>(form), placement_reference_hash(ladder_reference)};
}
// N-rank vote includes the chosen layout, so equal forms with different stage boundaries cannot agree.
[[nodiscard]] PlacementVote placement_vote(const Decision&);
void agree_placement(const PlacementVote&, std::uint32_t rank, std::uint32_t world, const dist::PeerExchange&);
// exchange(out, in) sends this rank's 16 bytes and receives the peer's (dist::Transport::exchange on the host link).
// Throws std::runtime_error naming both decisions when the peer's vote differs or is not a vote.
template<class Exchange>
void agree_placement(const PlacementVote& mine, Exchange&& exchange) {
    PlacementVote peer{};
    exchange(std::as_bytes(std::span(&mine, 1)), std::as_writable_bytes(std::span(&peer, 1)));
    if (peer.magic != kPlacementVoteMagic)
        throw std::runtime_error("pair placement agreement: the peer sent no placement vote (different build or route)");
    if (peer.form == mine.form && peer.reference == mine.reference) return;
    const auto name = [](std::uint32_t f) {
        return f <= static_cast<std::uint32_t>(Form::ring) ? std::string(form_name(static_cast<Form>(f)))
                                                                  : "form#" + std::to_string(f);
    };
    throw std::runtime_error("pair placement agreement: this rank decided " + name(mine.form) + " (reference fnv " +
                             std::to_string(mine.reference) + "), the peer decided " + name(peer.form) +
                             " (reference fnv " + std::to_string(peer.reference) +
                             "); give both ranks the same deployment receipt and placement");
}

} // namespace strix::profile::multi_device
