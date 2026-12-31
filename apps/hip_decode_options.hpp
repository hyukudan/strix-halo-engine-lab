#include "strix/deploy/resident_pair.hpp"
#include "strix/pair/mode.hpp"
#include "strix/pair/disaggregate_serve.hpp"
#include "strix/ctx_exact_memory.hpp"
#include "strix/q4k_a8_runtime.hpp"
#include "strix/deploy/binding.hpp"
#include "strix/serve/serve_config.hpp"
#pragma once
#include "strix/env_flags.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/rotary_descriptor.hpp"
#include "strix/qsa_committed_pool.hpp"
#include <iostream>
#include "strix/serve/state_cache_stats.hpp"
#include "strix/qwen/cache_admission.hpp"
#include "strix/profiles/qwen.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "strix/levers.hpp"

#include "qwen_prefill_options.hpp"
#include "strix/decode_execution_options.hpp"
#include "strix/known_prefill_limits.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/ple_reclaim.hpp"
#include "strix/decode_numerical_profile.hpp"
#include "strix/gdn_recurrent_layout.hpp"
#include "strix/gdn_recurrent_storage.hpp"
#include "strix/known_window_output_policy.hpp"
#include "strix/session_snapshot.hpp"
#include "strix/hip_model_residency.hpp"
#include "strix/qpersist.hpp"
#include "strix/raw_baseline_recording.hpp"
#include "strix/final_generation_state_export.hpp"
#include "strix/model_contract.hpp"
#include "strix/session/kv_virtual_config.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/wave_router_contract.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <memory>
#include "strix/token_sampling.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/sampling_cli.hpp"
#include "strix/qwen35/mtp/mtp_draft_profiles.hpp"
#include "strix/onfly_i4.hpp"
#include "strix/qwen_onfly_i4.hpp"
#include "strix/rot_lut_manifest_plan.hpp"
#include "strix/moe_w4a4_images.hpp"
#include "strix/moe/h32_image.hpp"
#include "qwen_mtp_bundle.hpp"
#include "strix/qwen35/mtp/mtp_draft_discovery.hpp"
#include "strix/spec/draft/drafter_discovery.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/spec/verify/wide_window.hpp"
#include "strix/spec/mtp/mtp_depth_window_controller.hpp"
#include "strix/spec/lookup/history_copy.hpp"
#include "strix/paged_levers.hpp"
#include "strix/profiles/qwen_drafter.hpp"
#include "strix/spec/mtp/mtp_depth_window_controller.hpp"
#include "strix/spec/mtp/mtp_decode_policy.hpp"
#include "strix/spec/mtp/mtp_depth_policy.hpp"
#include "strix/spec/mtp/mtp_window_schedule.hpp"
#include "strix/spec/mtp/mtp_confidence_depth.hpp"
#include "strix/spec/mtp/hip_mtp_draft_head.hpp"
#include "strix/spec/mtp/mtp_draft_head_memory.hpp"
#include <cerrno>
#include <charconv>
#include <fstream>
#include <functional>
#include <iterator>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <locale>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <span>
#include <utility>
#include "strix/qsa_shape.hpp"
#include "strix/qwen_lever_capability.hpp"
#include "strix/hc_split_geometry.hpp"
#include "strix/qwen_weight_packs.hpp"

namespace strix::session { class EmbedTable; }
namespace strix::vision { struct EncoderConfig; struct EncoderWeights; class EncoderBackend; }
namespace strix::decode_cli {
// One image request of a serving route (Options::image_request_scope): (prompt with virtual ids, its table, open
// here) -> the resolved vocabulary ids and the backend's image prompt of that request (it carries the request's prefix
// cache / session key, vision::image_cache_key: same images at the same positions share, text never matches).
// open_here: its hooks open on the calling thread for the prompt's lifetime (single-request route, named turns);
// false: deferred, the batch runner uploads it at admission and enters it per slot step.
struct ImageRequestPrompt {
    std::vector<std::uint32_t> tokens;
    std::shared_ptr<void> prompt;
};
using ImageRequestScope = std::function<ImageRequestPrompt(std::span<const std::uint32_t>,
    const std::shared_ptr<const strix::session::EmbedTable>&, bool open_here)>;
}  // namespace strix::decode_cli

namespace strix::decode_cli {
inline std::uint64_t parse_u64(
    std::string_view text,
    const char* name) {
    if (text.empty()) {
        throw std::invalid_argument(
            std::string(name) +
            " must not be empty");
    }
    std::uint64_t value = 0;
    for (const char character : text) {
        if (character < '0' ||
            character > '9') {
            throw std::invalid_argument(
                std::string(name) +
                " must be an unsigned integer");
        }
        const auto digit =
            static_cast<std::uint64_t>(
                character - '0');
        if (value >
            (std::numeric_limits<
                 std::uint64_t>::max() -
             digit) /
                10ULL) {
            throw std::overflow_error(
                std::string(name) +
                " overflows uint64");
        }
        value =
            value * 10ULL +
            digit;
    }
    return value;
}

inline double parse_double(
    std::string_view text,
    const char* name) {
    if (text.empty()) {
        throw std::invalid_argument(
            std::string(name) +
            " must not be empty");
    }
    std::string copy(text);
    char* end = nullptr;
    errno = 0;
    const auto value =
        std::strtod(
            copy.c_str(),
            &end);
    if (errno != 0 ||
        end == copy.c_str() ||
        *end != '\0' ||
        !std::isfinite(value)) {
        throw std::invalid_argument(
            std::string(name) +
            " must be a finite number");
    }
    return value;
}

enum class OptimizationProfile { automatic, manual };
inline OptimizationProfile parse_optimization_profile(std::string_view value) {
    if (value == "auto") return OptimizationProfile::automatic;
    if (value == "manual") return OptimizationProfile::manual;
    throw std::invalid_argument("--optimization-profile requires auto or manual");
}
struct OptimizationProfileResolution {
    std::string requested = "auto";
    std::string selected = "manual";
    std::string reason = "not-resolved";
    bool automatic_applied = false;
    // Startup receipt of the capability path (strix/qwen_lever_capability.hpp); empty on the qualified Flash Next path.
    std::string capability_receipt;
    // Startup receipt of the tiled prompt capability (STRIX_QWEN_PROMPT_CAPABILITY); empty when the switch is off.
    std::string prompt_capability_receipt;
};
// Local, externally pinned MTP assets and independent replay evidence are
// mandatory. None of these fields is an execution/qualification override.
struct MtpCliOptions {
    bool enabled=false,supplied=false,metadata_only=false;
    std::string sidecar,sidecar_logical_name,sidecar_sha256,target_sha256,target_content,golden,golden_sha256;
    // Developer route: write a SELF-generated (not independent) golden of the
    // native forward over the prompt rows, then exit; never admits generation.
    std::string golden_dump;
    std::string repository,revision,source_path,converter_sha256,norm_converter_sha256,converter_revision;
    std::string conversion,normalized_rounding,projection_rounding,sidecar_residency;
    std::uint64_t sidecar_bytes=0,header_bytes=0,sidecar_retained_bytes=0,sidecar_setup_bytes=0;
    std::uint64_t golden_max_bytes=0,replay_host_bytes=0,runtime_bytes=0,target_capture_bytes=0;
    bool runtime_automatic=false; // only the automatically discovered bundle may grow its runtime budget
    std::uint64_t policy_identity=0;
    std::uint32_t candidate_depth=0,window_rows=0;
    // Adaptive verifier: several prefix owners (window_rows is the largest) and the
    // draft early-stop probability (negative = unset: 0.5 with a row set, else 0).
    std::vector<std::uint32_t> window_rows_set;
    double spec_min_p=-1.0;
    std::optional<double> confidence_cut;
    spec::MtpConfidenceDepth confidence_depth;
    spec::MtpDecodePolicy decode_policy, shared_decode_policy;
    std::uint64_t window_arena_bytes=0,window_capture_bytes=0,window_checkpoint_bytes=0,window_total_bytes=0,window_history_intervals=0;
    // The bundle's history bound grows with context (mtp_payload::history_intervals) unless the
    // command line names --mtp-window-history-intervals, which stays a hard ceiling.
    bool history_automatic=false;
    double max_hidden_error=0.0,max_logit_error=0.0;
    bool window_expert_union=false;
    std::uint64_t window_expert_union_bytes=0;
    bool window_expert_union_bytes_explicit=false;
    bool window_hyper_mix=false;
    bool window_qsa_rows=false;
    // Longest-accepted-prefix windows: deferred GDN commit + per-row PLE snapshots, no checkpoint.
    bool window_prefix=false;
    // Draft-only head/chain controls: they change acceptance, never target output.
    bool draft_chain=false,draft_exact=false,draft_q4=false;
    HipMtpDraftHeadIu4 draft_head_iu4=HipMtpDraftHeadIu4::off;
    // Context n-gram extension of the draft chain inside the verify windows (greedy only, D-047/D-055):
    // --mtp-ngram-draft[=on] requires it (errors where it is not admissible), =off disables it, and the
    // default (=auto) runs it wherever it is admissible: its learned per-request gate stays closed unless
    // the output copies the context.
    bool ngram_draft=false,ngram_off=false;
    // Greedy lookup draft (history copy): opt-in, STRIX_MTP_HISTORY_COPY=gpu (FAST / TURBO greedy native windows).
    lookup::HistoryCopyMode history_copy=lookup::history_copy_default;
    bool history_copy_ordinary_controller=true;
    // Opt-in draft sources and schedules of the greedy window route (FAST / TURBO; drafts only, the target verifies
    // every row): the paged-history trigram lookup (STRIX_PAGED_TRIGRAM_LOOKUP=1), the burst depth selector
    // (STRIX_MTP_BURST_DEPTH=1, the model's [drafter.policy.burst]) and a block drafter checkpoint checked against
    // the model's [drafter.policy.block_contract] (--block-drafter-file FILE.gguf / STRIX_BLOCK_DRAFTER_FILE).
    lookup::PagedLookupMode paged_lookup=lookup::paged_lookup_default;
    bool paged_lookup_oracle=false; // STRIX_PAGED_TRIGRAM_LOOKUP_ORACLE=1 (diagnostic): device rows against the host statement
    bool burst_depth=false;
    profile::drafter::MtpFeedback burst_feedback{};
    std::string block_drafter;
    // =ctx / =copy (experimental, never by default): the context drafter (strix/mtp_context_draft.hpp) replaces
    // the extension, required like =on; copy also lets long context spans replace confident drafts.
    bool ngram_context=false,ngram_copy_edit=false;
    bool ngram_lookup_first=false;
    // =wide: the extension as =on for every ordinary cycle, plus the copy context drafter only observing and proposing
    // --mtp-copy-wide-rows cycles (no ordinary cycle changes). The served default (copy_wide_default) sets the same
    // observing drafter without forcing the extension.
    bool ngram_wide_only=false;
    // --mtp-copy-wide-rows N[,M] (0 = off; a descending list of distinct sizes from 32 and 16): with =copy or =wide on
    // the tiled MTP prompt, a cycle whose context span is long, unanimous and confident verifies N-1 copied tokens in
    // one N-row tiled known forward (the N-row tiled tail owner, all-rows heads) instead of the 8-row verify window,
    // trying the largest size first (src/spec/wide_copy_cycle.hpp). Empty = off. Absent: off on the CLI, the served
    // default on --http-serve (apply_mtp_copy_wide_default).
    std::vector<std::uint32_t> copy_wide_rows;
    // --mtp-copy-wide-rows auto: the sizes come from the shared wide-window rule (strix/spec/wide_window.hpp) over this
    // backend's measured table (hip_qwen_wide_copy_table); copy_wide_reason holds the rule's line per size.
    bool copy_wide_auto=false;
    std::string copy_wide_reason;
    // The served default resolved the auto sizes (no --mtp-ngram-draft and no --mtp-copy-wide-rows was given).
    bool copy_wide_default=false;
    // The command named an n-gram mode / a wide size list (either one keeps the served default out).
    bool ngram_mode_explicit=false,copy_wide_explicit=false;
    // --mtp-draft-profile NAME: a qualified draft (strix/mtp_draft_profiles.hpp) whose identity and
    // provenance pins fill the sidecar options that are not given (a given pin must agree).
    // Default dynamic context vocabulary reserved for compact/subset MTP draft heads (with explicit =0 rollback).
    static constexpr std::uint32_t kDefaultDraftContextVocab = 4096U;
    std::string draft_profile;
    std::string draft_vocab;
    std::uint32_t draft_context_vocab=0;
    bool draft_context_vocab_explicit=false;
    // Tiled MTP prompt (--known-prefix-window with the tiled prefill): the golden covers only the
    // first calibration_rows prompt pairs, replayed serially before the tiled prefill (0: default 8).
    std::uint32_t calibration_rows=0;
    // Several independent requests in one process (the positional prompt and --mtp-golden are
    // request 0): each has its own target state, MTP runtime, captures and window owners over the
    // shared model. lockstep verifies the drafts of all active requests with cohort windows;
    // sequential runs the requests one after another, each exactly as alone.
    struct CohortRequest {std::vector<std::uint32_t> tokens;std::string golden,golden_sha256;};
    std::vector<CohortRequest> cohort;
    std::string cohort_mode;
    // Sampled decoding (temperature > 0, identity sampling-v1): seeded and reproducible.
    // Temperature 0 (the default) keeps greedy selection unchanged.
    double sample_temperature=0.0,sample_top_p=1.0,sample_min_p=0.0;
    std::uint32_t sample_top_k=0;
    std::uint64_t sample_seed=0;
    bool sample_options=false;
    bool sample_speculation=true;       // off: no drafts, plain sampling from the target
    bool sample_timing_schedule=false;  // adaptive: measured-cost owner choice (not reproducible)
    std::uint32_t sample_repeats=1;     // independent requests with seeds seed..seed+N-1
    TokenSamplerOptions sampler_options{SampledAcceptance::coupled};
};
inline TokenSamplingPolicy mtp_sampling_policy(const MtpCliOptions& m) noexcept {
    return {static_cast<float>(m.sample_temperature),m.sample_top_k,static_cast<float>(m.sample_top_p),
        static_cast<float>(m.sample_min_p),m.sample_seed};
}
inline bool mtp_sampling(const MtpCliOptions& m) noexcept {return m.sample_temperature>0.0;}
// The one sampler of a Qwen MTP request: the command line (decode bridge, cohort) and the HTTP cohort build it here,
// with the acceptance rule resolved at startup (coupled unless STRIX_MTP_SAMPLED_ACCEPT names rejection).
[[nodiscard]] inline std::shared_ptr<TokenSampler> make_mtp_sampler(const TokenSamplingPolicy& policy, const MtpCliOptions& m) {
    return std::make_shared<TokenSampler>(policy, m.sampler_options);
}
// This is execution evidence: a configured owner alone is not an attempted
// native window (EOS, remaining budget/context and history can choose serial).
// Without --mtp-spec-min-p a profiled draft (by sidecar SHA-256, D-055) uses its own value, any other
// sidecar 0.5; a single target window (no row set) does not stop the chain early.
inline float mtp_draft_min_probability(const MtpCliOptions& m) {
    if(mtp_depth_controller_enabled() && mtp_sampling(m))
        throw std::invalid_argument("depth MTP controller requires greedy selection");
    if(m.decode_policy.confidence_cut && !m.window_rows_set.empty() && (m.runtime_automatic || m.spec_min_p<0.0))
        return mtp_depth_domain_min_probability(*m.decode_policy.confidence_cut);
    if(m.spec_min_p>=0.0) return static_cast<float>(m.spec_min_p);
    if(m.window_rows_set.empty()) return 0.0F;
    const auto* profile=find_mtp_draft_profile_by_sha256(m.sidecar_sha256);
    return mtp_depth_domain_min_probability(mtp_draft_backend_min_probability(profile,MtpDraftBackend::hip));
}
// Depth-1 (k = 1 -> R2 verify) minimum probability: where HIP's R2 verify owner already pads a plain R1
// row to 2 rows, honor the model policy's lower depth1_confidence_cut (<= 0.35) on implicit min-p runs
// while keeping confidence_cut (0.75/0.80) for depth >= 2 entering R4/R8.
inline float mtp_draft_depth1_min_probability(const MtpCliOptions& m) {
    const float base = mtp_draft_min_probability(m);
    if (m.decode_policy.depth1_confidence_cut && !m.window_rows_set.empty() &&
        (m.runtime_automatic || m.spec_min_p < 0.0))
        return std::min(base, *m.decode_policy.depth1_confidence_cut);
    return base;
}
// Storage of the drafter's projections: the profiled draft's target data (by sidecar SHA-256, like the min-p above),
// the incumbent Q4_0 copies for any other sidecar; STRIX_MTP_DRAFT_Q4_ALL=0|1 overrides. Every binding of the draft
// chain (CLI, cohort) and the prefix-state cache identity take this one value.
inline spec::MtpDraftProjections mtp_draft_projections(const MtpCliOptions& m) {
    const auto* profile=find_mtp_draft_profile_by_sha256(m.sidecar_sha256);
    return spec::resolve_mtp_draft_projections(profile?profile->target.draft_projections:spec::mtp_draft_projections_incumbent);
}
// The FAST-tier min-p of a registry drafter measured apart from its other tiers (MtpDraftProfile::
// hip_min_probability_fast), on the route it was measured on: the single-request greedy route (CLI, --http-batch 0).
// STRIX_MTP_PROFILE_MIN_P (one value for every tier) wins. The CLI and the HTTP server resolve it here after the
// product tier is known. Proposals only: emitted tokens are unchanged.
inline std::optional<float> mtp_profile_tier_min_probability(const MtpDraftProfile& draft, strix::qwen::profile::Name tier,
    bool single_request, bool greedy, bool min_p_override) noexcept {
    if(min_p_override || !greedy || draft.hip_min_probability_fast<0.0F || tier!=strix::qwen::profile::Name::fast ||
       !single_request) return std::nullopt;
    return draft.hip_min_probability_fast;
}
// Dynamic context slots reserved for a compact/subset MTP draft head: defaults to 4096 when a
// subset vocabulary or proposal cap is active, unless explicitly rolled back via --mtp-draft-context-vocab=0.
inline std::uint32_t mtp_effective_draft_context_vocab(const MtpCliOptions& options, bool has_subset) noexcept {
    if (options.draft_context_vocab_explicit) return options.draft_context_vocab;
    if (options.draft_context_vocab != 0U) return options.draft_context_vocab;
    return has_subset ? MtpCliOptions::kDefaultDraftContextVocab : 0U;
}
// Bind the shared ranking to the compact proposal head. Its row IDs still
// address the full target vocabulary and the target head keeps its own storage.
inline void apply_mtp_proposal_policy(HipMtpDraftHeadConfig& draft, const MtpCliOptions& options,
    std::span<const std::uint32_t> prompt, std::uint32_t vocabulary) {
    const auto cap = std::min(vocabulary, options.decode_policy.proposal_vocabulary_rows);
    if (!cap) return;
    const std::uint32_t requested_context = options.draft_context_vocab_explicit
        ? options.draft_context_vocab
        : (draft.context_capacity != 0U ? draft.context_capacity : mtp_effective_draft_context_vocab(options, true));
    const auto context = std::min(requested_context, cap - 1U);
    const auto* profile = find_mtp_draft_profile_by_sha256(options.sidecar_sha256);
    const auto base_cap = cap - context;
    std::vector<std::uint32_t> static_ranked;
    std::size_t control_end = 0U;
    if (profile) {
        const auto& target = profile->target;
        for (auto id = target.draft_control_first; id < target.draft_control_end; ++id) static_ranked.push_back(id);
        control_end = static_ranked.size();
    }
    static_ranked.insert(static_ranked.end(), draft.base_tokens.begin(), draft.base_tokens.end());
    if (profile && static_ranked.size() < base_cap) {
        const auto ranked_prefix = std::min(profile->target.draft_prefix_rows, cap);
        for (std::uint32_t id = 0; id < ranked_prefix; ++id) static_ranked.push_back(id);
    }
    auto canonical = spec::mtp_proposal_vocabulary(static_ranked, vocabulary, base_cap);
    // Keep canonical static order (control + core32k.bin) FIRST so HipMtpDraftHead::shared_rows(heads)
    // stays high (~28,672) across concurrent C>=2 requests, while preserving 100% prompt-token admission
    // priority ahead of the static tail by appending prompt-only IDs right before the dynamic context slots.
    std::vector<std::uint8_t> priority(vocabulary, 0U);
    std::size_t priority_count = 0U;
    for (std::size_t i = 0; i < control_end && priority_count < base_cap; ++i) {
        const auto id = static_ranked[i];
        if (id < vocabulary && !priority[id]) {
            priority[id] = 1U;
            ++priority_count;
        }
    }
    std::vector<std::uint32_t> prompt_ids;
    prompt_ids.reserve(std::min<std::size_t>(prompt.size(), base_cap));
    for (const auto id : prompt) {
        if (id >= vocabulary || priority[id]) continue;
        if (priority_count >= base_cap) break;
        priority[id] = 1U;
        ++priority_count;
        prompt_ids.push_back(id);
    }
    const std::size_t non_priority_budget = base_cap - priority_count;
    std::size_t prefix_len = 0U;
    std::size_t non_priority_used = 0U;
    while (prefix_len < canonical.size()) {
        const auto id = canonical[prefix_len];
        if (!priority[id]) {
            if (non_priority_used >= non_priority_budget) break;
            ++non_priority_used;
        }
        ++prefix_len;
    }
    std::vector<std::uint32_t> base;
    base.reserve(std::min<std::size_t>(base_cap, prefix_len + prompt_ids.size()));
    std::vector<std::uint8_t> in_prefix(vocabulary, 0U);
    for (std::size_t i = 0; i < prefix_len; ++i) {
        base.push_back(canonical[i]);
        in_prefix[canonical[i]] = 1U;
    }
    for (const auto id : prompt_ids) {
        if (!in_prefix[id]) base.push_back(id);
    }
    if (base.empty()) return;
    draft.base_tokens = std::move(base);
    draft.context_capacity = context;
    draft.full = false;
    draft.q4 = draft.q4 || options.decode_policy.proposal_q4_0;
}
// The predictor's proposal head of one request, one form for CLI single, CLI then-prompt, HTTP and batch. `base_tokens`
// is the resolved draft vocabulary. Only a greedy request binds the ranked proposal policy; a sampled request keeps the
// configured head on every route (its draft sampler is the request's own).
inline HipMtpDraftHeadConfig mtp_request_draft_head(const MtpCliOptions& options, std::span<const std::uint32_t> prompt,
    std::uint32_t vocabulary, std::vector<std::uint32_t> base_tokens, bool sampled_request) {
    HipMtpDraftHeadConfig draft;
    const bool subset = !options.draft_vocab.empty() || !base_tokens.empty() || options.draft_context_vocab != 0U;
    draft.full = !subset;
    const std::uint32_t configured_context = mtp_effective_draft_context_vocab(options, subset);
    const std::uint32_t room = base_tokens.size() < vocabulary
        ? static_cast<std::uint32_t>(vocabulary - base_tokens.size())
        : 0U;
    draft.base_tokens = std::move(base_tokens);
    draft.context_capacity = subset ? std::min(configured_context, room) : 0U;
    draft.q4 = options.draft_q4;
    if (!sampled_request) apply_mtp_proposal_policy(draft, options, prompt, vocabulary);
    return draft;
}
// Bytes of the largest draft head mtp_request_draft_head can build for one request: the configured head (sampled, or a
// greedy request whose proposal set is empty) or the proposal head of a greedy request (at most its row cap, base plus
// context). Compact rows are Q4_0 (hidden/32*18) or Q8_0 (hidden/32*34, which also bounds the smaller IU4 row).
inline std::uint64_t mtp_request_draft_head_bytes(const MtpCliOptions& options, std::uint32_t vocabulary,
    std::uint32_t hidden, bool runner_up) {
    const auto row = [&](bool q4) { return static_cast<std::uint64_t>(hidden / 32U) * (q4 ? 18U : 34U); };
    spec::MtpDraftHeadShape configured;
    const bool subset = !options.draft_vocab.empty() || options.draft_context_vocab != 0U;
    configured.full = !subset;
    configured.vocabulary = vocabulary; configured.runner_up = runner_up; configured.row_bytes = row(options.draft_q4);
    configured.capacity = std::min<std::uint64_t>(vocabulary,
        HipMtpDraftHead::vocabulary_capacity_bound(options.draft_vocab, vocabulary) +
        mtp_effective_draft_context_vocab(options, subset));
    auto bytes = spec::mtp_draft_head_bytes(configured);
    if (const auto cap = std::min(vocabulary, options.decode_policy.proposal_vocabulary_rows)) {
        spec::MtpDraftHeadShape proposal;
        proposal.capacity = cap; proposal.vocabulary = vocabulary; proposal.runner_up = runner_up;
        proposal.row_bytes = row(options.draft_q4 || options.decode_policy.proposal_q4_0);
        bytes = std::max(bytes, spec::mtp_draft_head_bytes(proposal));
    }
    return bytes;
}
inline bool mtp_history_sampling_admissible(const MtpCliOptions& m) noexcept {
    return !m.sample_options || (m.sample_speculation && !m.ngram_wide_only &&
        m.sampler_options.acceptance == SampledAcceptance::rejection);
}
// The rejection arm can bind history proposals on a sampled prefix-window route.
inline bool mtp_ngram_draft_admissible(const MtpCliOptions& m) noexcept {
    return m.draft_chain && m.window_rows && m.window_prefix &&
        (!m.sample_options || (m.ngram_draft && mtp_history_sampling_admissible(m))) &&
        !m.metadata_only && m.cohort.empty() && m.golden_dump.empty();
}
inline bool mtp_ngram_draft_requested(const MtpCliOptions& m) noexcept {
    return m.ngram_draft || (!m.ngram_off && mtp_ngram_draft_admissible(m));
}
// Prompt lookup on the batched HTTP route. A native bundle admits the default context drafter;
// explicit --mtp-ngram-draft modes and the environment still take precedence.
// STRIX_BATCH_NGRAM overrides it when set: 0 / off none, 1 / on the engine's source, ctx the context drafter with its
// default configuration when the engine mode is not a context mode, first the default context drafter with a
// full-depth lookup before predictor work in a greedy cohort. A request's "ngram_draft" field still forces it.
struct MtpBatchLookup {
    bool on = false;
    bool default_context = false; // build the default context drafter instead of the engine mode's source
    bool cohort_first = false;
};
inline MtpBatchLookup mtp_batch_lookup(const MtpCliOptions& m, const char* env, bool native_bundle = false) noexcept {
    if(env && *env) {
        const std::string_view v(env);
        if (v == "first") return {true, true, true};
        const bool context = v == "ctx";
        return {v == "1" || v == "on" || context, context && !m.ngram_context};
    }
    if (m.ngram_off) return {};
    if (m.ngram_draft) return {true, false};
    const bool use_context = native_bundle && !m.ngram_mode_explicit && mtp_ngram_draft_admissible(m);
    return {use_context, use_context};
}
// Fill the sidecar pins of --mtp-draft-profile that were not given; a given pin must agree.
inline void apply_mtp_draft_profile(MtpCliOptions& m) {
    if(m.draft_profile.empty()) return;
    const auto* p=find_mtp_draft_profile(m.draft_profile);
    if(!p) throw std::invalid_argument("unknown MTP draft profile (base, distill-d, distill-g, qwen4-1207)");
    const auto fill=[](std::string& field,std::string_view value){
        if(field.empty()) field=std::string(value);
        else if(field!=value) throw std::invalid_argument("MTP draft profile disagrees with an explicit sidecar pin");
    };
    fill(m.sidecar_logical_name,p->logical_name);fill(m.sidecar_sha256,p->sidecar_sha256);
    fill(m.repository,p->repository);fill(m.revision,p->revision);fill(m.source_path,p->source_path);
    fill(m.converter_revision,p->converter_revision);fill(m.converter_sha256,p->converter_sha256);
    fill(m.norm_converter_sha256,p->norm_converter_sha256);
    if(!m.sidecar_bytes) m.sidecar_bytes=p->sidecar_bytes;
    else if(m.sidecar_bytes!=p->sidecar_bytes) throw std::invalid_argument("MTP draft profile disagrees with an explicit sidecar pin");
}
inline std::string_view mtp_target_verification_name(std::uint64_t attempted_windows) noexcept {
    return attempted_windows ? "closed-known-window-attempted-with-serial-fallback" : "serial-target-fallback";
}
inline bool mtp_sha256_text(std::string_view value) noexcept {
    if(value.size()!=64U)return false;
    bool nonzero=false;
    for(char ch:value){if(!((ch>='0'&&ch<='9')||(ch>='a'&&ch<='f')||(ch>='A'&&ch<='F')))return false;nonzero=nonzero||ch!='0';}
    return nonzero;
}
struct Options {
    std::optional<strix::qwen::profile::Name> product_profile_requested;
    strix::qwen::profile::Inputs product_profile_inputs;
    strix::qwen::profile::Resolution product_profile;
    strix::profile::moe_expansion::Request moe_request{};
    bool target_only_requested = false;
    // Device class (architecture) and the device product identity (device/hip_cost_identity.hpp) the profile ladder reads.
    std::string profile_device_class, profile_device_product;
    // The promotion scope of this run (pack content identity, route cli / serve, ranks), read once in parse_options and only
    // when the run spells the promotion key (a sealed Qwen promotion row or STRIX_PROMOTION_KEY=1). Empty: no promotion row decides.
    strix::profile::PromotionScope promotion;
    std::string mtp_bundle_path;
    // A bundle synthesized from a registry drafter has no file: its options (one argument per line) stand in for
    // the file's text wherever the bundle is identified again (calibration golden identity).
    std::string mtp_bundle_synthesized;
    // The bundle was selected on the native (non-YaRN) route; the automatic prompt route may keep it.
    bool mtp_native_bundle = false;
    std::string yarn_decode_source = "explicit";
    bool early_setup = true;
    bool eager_code_load = true;
    bool qwen_router_bf16 = true;
    // FAST decode dense weights (profile row decode_q6p): load-time Q6P32 copies, resolved by initialize_prefill_config.
    bool qwen_decode_q6p = false;
    // decode_q6p=2: q6p32-mse-v2 copies (uniform-weight rounding) of the dense roles only; the head stays Q8_0.
    bool qwen_decode_q6p_v2 = false;
    bool qwen_head_q4 = false;  // TURBO: load-time q4_g64 copy of the Q8_0 LM head (row head_q4)
    bool qwen_decode_iu4 = false;
    // FAST decode residual precision (profile row decode_f32_residual): FP32 HC streams and FP32 router input.
    bool qwen_decode_f32_residual = false;
    // Route decision of that row (strix::residual_precision::resolve): deciding route and, when declined, the reason.
    std::string qwen_decode_f32_residual_route, qwen_decode_f32_residual_reason;
    std::string qwen_decode_q4_pack, qwen_decode_q4_tap;
    bool qwen_hc_q4_only = false;
    // rot-lut pack (strix/rot_lut_manifest_plan.hpp): as typed (CLI) and as resolved by initialize_prefill_config
    // (CLI + environment; rot_lut_source is the checkpoint the pack is bound to, the model file unless given).
    strix::rot_lut_manifest::Request rot_lut_request;
    std::string rot_lut_pack, rot_lut_source;
    // TURBO+ onfly INT4 weights: as typed (CLI) and as resolved by initialize_prefill_config (CLI + environment).
    strix::onfly_i4::Request turbo_request;
    strix::onfly_i4::Resolved turbo;
    bool baseline = false;
    std::string suppressed_yarn_request;
    bool print_effective_config = false;
    std::string deploy_file;
    bool deploy_check = false;
    std::shared_ptr<const strix::deploy::Spec> deployment_spec;
    std::optional<strix::deploy::resident::Form> pair_form;
    std::optional<strix::pair::StartupMode> pair_mode;
    bool print_model_graph = false, print_plan = false;
    bool print_cache_family = false;
    strix::RotaryDescriptor rotary = strix::RotaryDescriptor::native();
    std::uint64_t native_positions = strix::RotaryDescriptor::original_max;
    [[nodiscard]] std::uint64_t position_limit() const { return rotary.position_limit(native_positions); }
    bool prefill_exact_fp16 = false;
    unsigned prefill_disabled = 0U;
    std::size_t q8_planes4_tensors = 0U;
    std::optional<unsigned> resolved_prefill_option_mask;
    std::optional<std::uint32_t> resolved_qsa_prefill_budget;
    bool automatic_prefill = false;
    bool route_owned = false;
    // Graph memory ceilings constrain the decode owner only. Any other
    // route-owning option still excludes an automatic lockstep prompt.
    bool graph_budget_only = false;
    bool route_owned_beyond_mtp = false; // route_owned by an option outside mtp_window_organization_option (or by export)
    // route_owned_beyond_mtp without the --http-* serving options (transport, limits, defaults, slot cap): the served
    // single route owns only the MTP route plus its HTTP front end (qwen_decode_q4_cli onfly_iu4 admission).
    bool route_owned_beyond_serve = false;
    bool yarn_mtp_draft_top2=false,yarn_mtp_q4_all=true,yarn_mtp_greedy_rows=true,yarn_mtp_pipeline=true;
    bool yarn_mtp_pool_off = false;
    bool ple_rolling_explicit_opt_in = false, qsa_mtp_pool_explicit_opt_in = false;
    bool mtp_cli_phase_retirement = true;
    bool prefill_profile_automatic = false;
    bool prefill_profile_deferred = false;
    std::set<std::string> disabled_prefill_features;
    std::set<std::string> supplied_options;
    MtpCliOptions mtp;
    bool moe_shared_overlap = false;
    bool moe_token_cost_policy = false;
    std::uint64_t moe_overlap_arena_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    bool moe_overlap_budget_explicit = false;
    bool batched_moe_activation = false;
    bool prepared_eager = false;
    bool gpu_greedy_token = false;
    bool execution_inventory = false;
    bool host_dispatch_telemetry = false;
    bool execution_telemetry_trace = false;
    OptimizationProfile optimization_profile = OptimizationProfile::automatic;
    // STRIX_QWEN_LEVER_CAPABILITY read once by parse_options (nullopt = the tier decides; off = tester's off switch).
    std::optional<qwen_lever::Mode> lever_capability;
    // STRIX_QWEN_LEVER_EXT read once by parse_options (default all; 0 = off); the resolver turns the admitted ones into the
    // three switches below (EXACT, bitwise their incumbent paths).
    qwen_lever::Extensions lever_ext;
    bool hc_q8_injection = false;
    bool hc_lane_chain_projection = false;
    // FAST-identity capability lever (resolve_capability_profile, Mode::fast only): the HC down/inject projections run
    // the eager FP32 split-K form (single row and known-window rows) at a compiled split-K geometry
    // (strix/hc_split_geometry.hpp). The catalog takes it as splitk_hyper_projection; EXACT keeps the lane chains.
    bool hc_splitk_capability = false;
    bool moe_wave_rows = false;
    // STRIX_QWEN_MOE_WAVE_PAIR read once by parse_options (unset / 0 = off, the default; 1 = on): moe-wave-rows with
    // two output rows per wave (bitwise the one-row wave path). Applies only where moe_wave_rows is admitted.
    bool moe_wave_pair_request = false;
    bool moe_wave_pair = false;
    bool moe_h32_stage_request = false;
    bool moe_h32_stage = false;
    bool moe_decode_dot2 = false;
    bool qsa_decode_split_k = false;
    // Set by resolve_capability_profile when the capability set applied: widens the Q5_1 slot-parallel admission from
    // the Flash Next layer map to the contract envelope (moe_q4k_a8::validate_slot_parallel_manifest).
    bool lever_capability_applied = false;
    // STRIX_QWEN_PROMPT_CAPABILITY (read once by parse_options; default ON, 0 = off): a capability-path contract may take
    // the automatic tiled prompt route (CLI, served, pair) when qwen_lever::prompt_capability admits its rows families.
    bool prompt_capability = false;
    // Set by resolve_capability_profile: the prompt capability admitted this file (switch on), and the two EXACT
    // prompt-organization items the decode capability admitted (wave8 LM head pair, wave8 QSA output).
    bool prompt_rows_admitted = false;
    // STRIX_QWEN_PROMPT_GROUPED_MOE (read once by parse_options; absent = default on) and its resolution on the EXACT
    // capability profile (no A8 arithmetic): the prompt route plans the routed experts as the exact known-window union.
    std::optional<bool> prompt_grouped_moe_request;
    std::optional<bool> prompt_moe_wmma_request;  // unset: regime auto-select (qwen_lever::prompt_moe_wmma_auto)
    std::optional<bool> prompt_moe_bf16_code_request;
    bool prompt_moe_bf16_code_schedule_request = false;
    std::uint32_t prompt_moe_components = 0U;
    bool prompt_moe_wmma_bf16_request = false;
    bool prompt_grouped_moe = false;
    // STRIX_QWEN_PROMPT_MOE_WMMA=1 (FAST/TURBO tier only, unqualified): the grouped prompt MoE runs on the K-quant FP16
    // WMMA envelope instead of the exact chain (fast component kFastPrefillMoeKQuant). Never on EXACT/quality.
    bool prompt_moe_wmma = false;
    // prompt_moe_wmma came from the regime auto-select (no switch, no operand request): HTTP requests shorter than its
    // bound withdraw it per request (qwen_lever::prompt_moe_wmma_request_withdrawn, resolve_http_prefill_policy).
    bool prompt_moe_wmma_auto_selected = false;
    // STRIX_MOE_EXPERT_GEMM=w4a4 on the routed prompt MoE (the grouped WMMA prompt MoE of the capability route, or the
    // fast-prefill MoE of the qualified route): the shared expert GEMM table's integer W4A4 body (Body::grouped_iu4a4) on
    // load-time images of the routed experts, under the model's [moe.a4_policy] recipe. STRIX_MOE_W4A4_ARM=p1 (default) |
    // p3 | p2 picks the arm, STRIX_MOE_W4A4_ACT=policy (default) | rot | h128 | plain the form, STRIX_MOE_W4A4_SMOOTH
    // the calibration moments of the smoothing folds (fast components kFastPrefillMoeW4a4*). Never on EXACT/quality.
    bool prompt_moe_w4a4_request = false, prompt_moe_w4a4_act_given = false;
    strix::moe_core::expert_gemm::W4a4Activation prompt_moe_w4a4_form = strix::moe_core::expert_gemm::W4a4Activation::h128;
    strix::moe_core::expert_gemm::W4a4Arm prompt_moe_w4a4_arm = strix::moe_core::expert_gemm::W4a4Arm::p1;
    std::string prompt_moe_w4a4_smooth, prompt_moe_w4a4_receipt;
    // STRIX_MOE_W4A4_IMAGE=stream (default) | resident: the rot form's streamed image (steps + folds resident, codes encoded
    // per pass into one layer scratch) or the whole resident image.
    bool prompt_moe_w4a4_stream = true;
    bool prompt_moe_w4a4 = false;
    // TURBO prompt MoE on load-time H32 IQ4_NL images of the stored experts (STRIX_MOE_H32_IMAGE=1; resolve_prompt_moe_h32):
    // the loader builds the images (HipModelResidency::prepare_moe_h32), the K-quant prompt envelope runs the shared H32
    // FP16 WMMA kernels on them with FP32 raw slot dots. Decode keeps the stored experts.
    bool prompt_moe_h32 = false;
    std::string prompt_moe_h32_receipt;
    // STRIX_PREFILL_QSA_EIGHT_HEADS and STRIX_QWEN_CAPABILITY_PROMPT_F16 follow the shared prompt policy.
    std::optional<bool> prompt_qsa_eight_heads_request;
    bool prompt_qsa_eight_heads = false;
    // resolution (resolve_capability_profile): the kFastPrefillCap* families whose kernels admit the contract geometry
    // run the FP16 WMMA prompt arithmetic on explicit request in FAST or TURBO.
    std::optional<bool> capability_prompt_f16_request;
    std::optional<bool> capability_prompt_q8_bf16_request;
    bool capability_prompt_q8_bf16_epoch_request = false;
    std::optional<bool> capability_prompt_hc_down_i8_request;
    std::optional<bool> capability_prompt_hc_inject_norm_request;
    bool capability_prompt_hc_next_inject_request = false;
    // STRIX_PREFILL_TAIL_MASK32=1 (read once by parse_options): tail-mask32-v1, TURBO only, with the admitted dense FP16
    // families; the incumbent exact-rows tail otherwise (the receipt names the decline).
    bool capability_prompt_tail_mask32_request = false;
    // STRIX_QPF2K_ROUTER_WMMA=1 (read once by parse_options): router-bf16-wmma-v1, FAST/TURBO explicit opt-in; the FP32
    // lane-chain router logits otherwise (the receipt names the decline).
    bool capability_prompt_router_wmma_request = false;
    std::uint32_t capability_prompt_f16 = 0;
    std::string capability_prompt_f16_receipt;
    bool prompt_moe_wmma_bf16 = false;
    bool capability_wave8_lm_head = false;
    bool capability_wave8_qsa_output = false;
    strix::DecodeNumericalProfile numerical_profile = strix::DecodeNumericalProfile::exact_v5;
    bool numerical_profile_explicit = false;
    // Prompt prefill arithmetic (--prefill-numerical-profile). Absent: the prefill uses
    // numerical_profile. Decode and MTP windows always use numerical_profile.
    std::optional<strix::DecodeNumericalProfile> prefill_numerical_profile;
    // --prefill-fast-components hc,dense,moe,qsa,router: the components a fast prefill profile runs (all by default).
    std::optional<std::uint32_t> prefill_fast_components;
    std::optional<bool> prefill_moe_route_bf16_requested;
    bool prefill_moe_direct_b_requested = false, prefill_moe_direct_b = false;
    std::string prefill_moe_direct_b_reason = "off";
    std::uint64_t prefill_moe_direct_b_bytes = 0;
    bool prefill_moe_route_bf16 = false;
    std::string prefill_moe_route_bf16_reason = "off";
    bool profile_explicit = false;
    bool any_low_level_flag = false;
    bool context_explicit = false;
    bool unqualified_context = false; // lab: qualified profiles at a context other than 8192
    std::string model_path;
    std::vector<std::uint32_t> tokens;
    std::uint64_t context_tokens = 128;
    strix::HipModelResidencyMode residency =
        strix::HipModelResidencyMode::
            registered_file_mapping;
    strix::HipModelCopyTier model_copy_tier = strix::HipModelCopyTier::none;
    bool model_copy_tier_explicit = false;
    std::optional<std::uint64_t> model_copy_payload_bytes;
    std::optional<std::uint64_t> model_retained_budget, model_setup_peak_budget;
    std::uint64_t coalesce_gap_bytes = 4096;
    bool planned_ple_io = false;
    bool ple_paged = false;
    bool parallel_hyper_mix = false;
    bool staged_hyper_projections = false;
    bool fused_staged_hyper_mix = false;
    bool typed_hyper_projection = false;
    bool prefetch_typed_hyper_rows = false;
    bool prefetch_q8_hyper_output = false;
    bool lane_chain_hyper_output = false;
    bool prefetch_hc_projection_next_tile = false;
    bool virtual_q8_lm_head = false;
    bool prefetch_q8_lm_head = false;
    bool wave8_q8_lm_head = false;
    bool wave8_q8_gdn_input = false;
    bool wave8_q8_gdn_output = false;
    bool wave8_q8_qsa_output = false;
    bool parallel_moe_router = false;
    bool staged_moe_router_logits = false;
    bool virtual_q8_gdn_input = false;
    bool ranked_moe_router_topk = false;
    bool wave_moe_router_topk = false;
    bool q4k_a8g32_gate_up = false;
    bool grouped_exact_q51_down = false;
    bool q51_slot_parallel_down = false;
    bool deferred_moe_status = false;
    bool prefetch_q8_gdn_input = false;
    bool prefetch_q8_qsa_input = false;
    bool prefetch_q8_shared_expert = false;
    bool virtual_q8_gdn_output = false;
    std::uint64_t ple_max_rows_per_io = 4;
    std::uint64_t ple_max_inflight_ios = 4;
    unsigned ple_paged_inflight_ios = 0; // zero keeps the paged reader pool's automatic limit
    std::string reference_path;
    double max_logit_abs_error = 1e-3;
    std::uint64_t generate_tokens = 0;
    std::optional<std::uint32_t> eos_token;
    bool prefix_cache_roundtrip = false;
    std::string raw_recording_path;
    std::string validation_final_state_path;
    std::uint64_t validation_final_state_maximum_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    bool validation_final_state_budget_explicit = false;
    std::uint64_t raw_maximum_bytes = 8ULL * 1024 * 1024 * 1024;
    strix::RawBaselineStatePolicy raw_state_policy = strix::RawBaselineStatePolicy::final;
    bool raw_policy_supplied = false;
    strix::DecodeExecutionOptions execution;
    bool gdn_islands = false;
    bool known_prefix_window = false;
    strix::HipGdnRecurrentLayout gdn_recurrent_layout = strix::HipGdnRecurrentLayout::baseline;
    bool gdn_recurrent_layout_explicit = false;
    bool qsa_hierarchical_selection = false;
    std::uint32_t qsa_gqa_heads_per_block = 1;
    bool qsa_gqa_explicit = false;
    bool prompt_lookup = false;
    std::uint32_t prompt_lookup_depth = 2;
    bool prompt_lookup_depth_explicit = false;
    std::vector<std::string> serving_prefix_files;
    std::uint32_t serving_concurrency = 1;
    std::uint32_t serving_tensor_cohort_rows = 1;
    bool serving_tensor_cohort_explicit = false;
    std::uint64_t serving_memory_budget = 0, serving_request_budget = 0, serving_headroom = 0;
    bool serving_concurrency_explicit = false, serving_memory_explicit = false;
    bool serving_request_explicit = false, serving_headroom_explicit = false;
    strix::GdnRecurrentStorage gdn_recurrent_storage = strix::GdnRecurrentStorage::key_value;
    bool gdn_recurrent_storage_explicit = false;
    strix::AttentionKvStorage attention_kv_storage = strix::AttentionKvStorage::bf16;
    bool attention_kv_storage_explicit = false;
    // --kv (and its serve-config key `kv`): the shared KV precision toggle; --attention-kv-storage is its legacy spelling.
    strix::session::KvVirtualOptions virtual_kv{};
    strix::session::kv_precision::Request kv_request;
    strix::session::kv_precision::Resolution kv;  // resolved with the product tier at the end of parse_options
    // The fast prefill QSA kernels read kv-int8-tok-v1 through their int8 loaders: STRIX_QSA_FAST_INT8=1, or the TURBO
    // tier default (the tier that picked int8 KV also takes the int8 fast prefill attention).
    bool qsa_fast_int8 = false;
    std::uint32_t known_prefix_rows = 2;
    bool known_prefix_rows_explicit = false;
    std::uint32_t ple_cpu_helper_threads = 0;
    bool ple_cpu_helper_threads_explicit = false;
    std::vector<std::uint32_t> logprob_token_ids;
    bool teacher_forced_score = false;
    bool teacher_prompt_route = false;
    std::string teacher_logits_path;
    // The turbo preset's model file (--turbo-profile-model, strix/turbo.hpp): applied to model_path at parse time; the
    // pack id the file's admission must return (--turbo-profile-model-pack), and the note when the file was absent.
    std::string turbo_profile_model, turbo_profile_model_pack, turbo_profile_model_note;
    // --teacher-logits-rows PATH: ascending row positions (whitespace-separated decimals) the teacher
    // logits file keeps (TMLLOG02); every row is still scored. Quality kits: spread prompt positions.
    std::vector<std::uint64_t> teacher_logits_rows;
    bool teacher_logits_rows_supplied = false;
    // Dense Q6P32 pack of an emulated checkpoint (strix/hip_q6p_pack.hpp).
    std::string dense_q6p_pack_path;
    std::string dense_trellis_pack_path;
    bool known_prefix_expert_union = false;
    // Router + combine/inject rows entries in the known-prefix or MTP window.
    bool known_window_router_rows = false;
    // Known-prefix windows also use the verify window's deferred GDN, per-row PLE, router rows and
    // combine/inject rows; each window commits all its rows and flushes before returning.
    bool known_prefix_full_rows = false;
    // --known-prefix-full-rows typed on the command line (the automatic and YaRN routes set the rows themselves).
    bool known_prefix_full_rows_explicit = false;
    std::string offline_tuning_cache_path;
    std::string offline_compile_provenance_path;
    strix::KnownWindowOutputPolicy known_prefix_output_policy = strix::KnownWindowOutputPolicy::all_rows;
    bool known_prefix_output_policy_explicit = false;
    bool prompt_lookup_adaptive = false;
    strix::SessionSnapshotPolicy prompt_lookup_snapshot = strix::SessionSnapshotPolicy::full_components;
    std::uint64_t prompt_lookup_snapshot_bytes = 0;
    bool prompt_lookup_snapshot_explicit = false, prompt_lookup_snapshot_bytes_explicit = false;
    bool device_queue_trace = false;
    std::uint32_t known_prefix_prefill_rows = 0;
    // Qwen pair: the CLI resolves the stage boundary and prompt route before creating the tiled owners.
    strix::pair::StageCut qwen_pair_cut;
    bool qwen_pair_fixed_tiles = false;
    bool qwen_pair_native_tail = false;
    // Qwen pair frame schedule (qwen_pp::resolve_pair_route; 0: every seam frame is one tile, the incumbent): rows of a
    // seam frame run as a partial block of the tile owner, and of the short first frame.
    std::uint32_t qwen_pair_frame_rows = 0, qwen_pair_first_frame_rows = 0;
    // The prompt prefix qwen_pp::resolve_pair_route chose (with its reason
    // literal); the MTP hand-off runs this route instead of deciding again.
    std::uint64_t qwen_pair_prefix = 0;
    const char* qwen_pair_reason = "single-short";
    // Smaller tiled blocks (descending) for the remainder after the last complete T-row block; by default the
    // sizes of default_known_prefill_tail_rows below T (D-056), none with `--known-prefix-tail-rows none`.
    std::vector<std::uint32_t> known_prefix_tail_rows;
    // tail sizes added only because --mtp-copy-wide-rows verifies on them (not requested or chosen for prompts)
    std::vector<std::uint32_t> known_prefix_wide_only_tail_rows;
    bool known_prefix_tail_rows_off = false;
    // STRIX_QPF2K_SCHED bit 8: the smallest default tail size before pruning (MTP capture-slot bound; 0 = unused)
    std::uint32_t known_prefix_tail_capture_rows = 0;
    // STRIX_QPF2K_SCHED bit 8: the configured default tail ladder before pruning (S3 eligibility); empty = the owners'
    std::vector<std::uint32_t> known_prefix_ladder_tail_rows;
    bool known_prefix_prefill_explicit = false;
    std::uint64_t known_prefill_workspace_budget = 0, known_prefill_metadata_budget = 0;
    std::uint64_t known_prefill_uma_budget = 0, known_prefill_host_headroom = 0;
    bool known_prefill_workspace_explicit = false, known_prefill_metadata_explicit = false;
    bool known_prefill_uma_explicit = false, known_prefill_headroom_explicit = false;
    bool serve_prefill_host_pressure = false;
    std::uint64_t ple_cache_rows = 0, ple_cache_budget_bytes = 0;
    bool ple_cache_rows_explicit = false, ple_cache_budget_explicit = false;
    std::uint64_t serving_cache_entries = 0, serving_cache_snapshot_bytes = 0;
    std::uint64_t serving_cache_capture_peak_bytes = 0, serving_cache_max_prefix_tokens = 0;
    bool serving_cache_entries_explicit = false, serving_cache_snapshot_explicit = false;
    bool serving_cache_peak_explicit = false, serving_cache_tokens_explicit = false;
    std::uint32_t serving_prefill_rows = 0;
    std::uint64_t serving_prefill_workspace_budget = 0, serving_prefill_metadata_budget = 0;
    bool serving_prefill_explicit = false, serving_prefill_workspace_explicit = false, serving_prefill_metadata_explicit = false;
    // Block-boundary prefix state cache on the tiled known-prefix prefill (docs/engine/serving/prefix-state-cache.md).
    // A positive host budget enables it; everything else is optional.
    std::shared_ptr<StateCacheStatsMirror> state_cache_stats = std::make_shared<StateCacheStatsMirror>();
    std::shared_ptr<CachePolicyActivation> cache_activation=std::make_shared<CachePolicyActivation>();
    std::function<void()> cache_readiness_recheck;
    // Automatic single-route admission, invoked with all ordinary owners resident.
    std::function<void()> cache_attach_ready, cache_attach_rollback;
    unsigned prefix_batch_cert = 0; // 0 off, 1 strict L0, 2 capture-only, 3 explicit unqualified L1 (also restores a grouped / cohort suffix that runs the cold units)
    // Batch restore admits only the solo suffix class (qwen_suffix_solo_class): no nested prompts, no prompt groups,
    // no prompt-window cohorts. resolve_batch_cache_scheduler finalizes this after HTTP slot admission.
    bool batch_cache_solo = false;
    // Explicit L1 keeps prompt groups and window cohorts but never nests a prompt (nesting is outside the L1 contract:
    // qwen_l1_cross_owner_capture_eligible, the L1 restore refusal). Reason "l1-restore-nest-off".
    bool batch_cache_l1_nest_off = false;
    std::string batch_cache_solo_reason = "not-batch";
    bool prefix_cache = true;
    bool prefix_cache_contract = false;
    bool prefix_cache_inflight = true, prefix_cache_disk = true, prefix_cache_durable = true;
    bool prefix_fair_reclaim_idle = true; // Retention policy only; excluded from execution records.
    // Where the in-flight joining policy came from: default, cli, env, baseline or prefix-cache-off.
    std::string prefix_cache_inflight_source = "default";
    std::string prefix_cache_retention = "fair", prefix_cache_source = "off", prefix_cache_reason = "not-serving";
    std::uint64_t prefix_cache_host_bytes = 0;
    std::uint64_t prefix_cache_staging_bytes = 0; // 0: one T-block of rows plus fixed registry

    std::string session_save, session_load, session_then_prompt, session_logits;
    bool session_tiled_suffix = false, session_mtp_fixed = false;
    bool session_tiled_suffix_requested = false, session_mtp_fixed_requested = false;
    std::string session_modes_suppression;
    bool session_live_control = false, session_validate_only = false, session_options_requested = false;
    std::uint64_t session_first_generate = 0, session_capture_host_bytes = 8ULL << 30;
    std::string session_effective_cli;
    // session_effective_cli without per-run outputs, prompts and HTTP front-end settings: the policy part of the
    // persisted window-cost table key (cost_table_cache.hpp).
    std::string cost_table_cli;
    std::string session_dir;
    bool session_management_requested = false;
    bool session_cache = true, session_disk = true;
    std::uint64_t session_disk_bytes = 0;
    std::string session_off_reason, session_disk_off_reason;
    std::uint64_t session_ram_bytes = 0, session_max_parked = 0;
    std::string prefix_cache_dir;
    std::uint64_t prefix_cache_disk_bytes = 0;
    std::uint64_t prefix_cache_every = 0;  // 0: every max(T, 4096) tokens, rounded to a multiple of T
    // --prefix-cache-block-rows N (0: T): the cache's segment and checkpoint unit. N < T (dividing T): checkpoints also
    // at the tail blocks' boundaries that are multiples of N, so large prefill blocks keep a fine resume granularity.
    std::uint64_t prefix_cache_block_rows = 0;
    bool prefix_cache_block_rows_explicit = false;
    std::vector<std::string> prefix_cache_then_prompts;
    bool prefix_cache_disk_bytes_explicit = false, prefix_cache_every_explicit = false;
    // HTTP serving (docs/engine/serving/serving.md): after the MTP calibration replay the process serves
    // OpenAI/Anthropic-compatible requests until SIGINT/SIGTERM. The command-line prompt is the
    // calibration prompt only. Port 0 binds any free port (printed on stderr).
    bool http_serve = false;
    bool http_auto_calibration = false;
    bool http_constraints = true;
    bool http_selection_mtp = true;
    bool http_selection_fast = true;
    bool http_logprobs = true, http_logit_transforms = true;
    bool http_thinking_budget = true;
    bool http_anthropic_thinking_budget_enforce = false;  // --http-anthropic-thinking-budget enforce|note
    std::uint32_t http_port = 8080;
    std::string http_bind = "127.0.0.1";
    // The served model name (/api/status, /v1/models, receipts). Without --http-model-id the launcher replaces this
    // Flash Next name by the described contract the model file resolves to (ModelContract::name).
    std::string http_model_id = "qwen3.8-flash-next";
    bool http_model_id_explicit = false;
    // Per idle, already built slot. Includes only the target KV allocation.
    std::optional<std::uint64_t> http_slot_kv_bytes{};
    std::string http_api_key_file;
    std::string release_manifest; // optional verified asset bundle, rooted beside the manifest
    bool http_responses = true, http_capabilities = true, http_stream_receipts = true;
    double http_sse_keepalive = 10.0;
    double http_sse_progress_interval = 1.0;
    // The requested override and the policy resolved from the startup arguments.
    std::optional<std::string> http_sampling;
    std::string_view http_sampling_policy = "greedy"; // explicit: pinned before admission; omitted: set by admit_http_batch_slots
    // 0: one request at a time (each from the single request state). 1..8: batched decoding with that many
    // request slots: requests are admitted between decode cycles and decoded together (cohort windows).
    std::uint32_t http_batch = 0; // resolved route: zero selects the single adapter
    bool http_batch_explicit = false;
    std::uint32_t http_batch_cap = 0;
    // Batched HTTP scheduler (--serve-route auto|private|cohort): "private" = MtpBatchRunner's own cycle; "cohort" = the
    // shared multi-request decoder (serve::CohortDecoder through serve::CohortSession, apps/hip_mtp_cohort_backend.hpp);
    // "auto" (the default) = serve_route_cohort(): the cohort where it serves what the private route serves.
    std::string_view serve_route = "auto";
    bool http_build_slots_at_admission = false;
    std::string http_slot_reason;
    std::uint32_t http_default_max_tokens = 4096;
    std::uint32_t http_max_queue = 65536;
    std::uint32_t http_max_connections = 4096;
    // --rtx-state-import: opt-in /admin/rtx-import/* routes; a request whose prompt starts with a parked imported
    // state starts from it (docs/rtx-state-import.md). Batched import requires an explicit slot cap.
    bool rtx_state_import = false;
    std::uint64_t rtx_state_import_position = 0; // CPU-validated CLI prefix boundary.
    std::string rtx_state_import_file;  // CLI canonical JSON/bin pair; shares the import registry.
    // --rtx-prefill URL: opt-in automatic prefill offload to a remote RTX prefill service (empty: off).
    // Implies --rtx-state-import. Falls back cleanly to local prefill if unreachable or declined.
    std::string rtx_prefill_url;
    std::string rtx_prefill_handoff;
    std::uint32_t rtx_prefill_min_tokens = 2048;
    // --image-rows FILE (repeatable, prompt order): the images of the prompt (embed rows files of strix-qwen4-vision;
    // the prompt holds their image placeholder runs, see strix-qwen4-vision expand). Eager execution; multi-axis rotary
    // rows (strix/vision/image_prompt.hpp).
    std::vector<std::string> image_rows;
    // --vision MMPROJ.gguf (--http-serve): image_url content parts through the shared media bridge (Qwen4 projector).
    std::string vision_projector;
    // --dflash DIR: the block drafter's directory (config.json + model.safetensors) for the acceptance arm of the
    // serial route (qwen_dflash_binding.hpp). Empty: no drafter is loaded, no tap is taken, no step is wrapped.
    std::string dflash_directory;
    // --dflash-rot-lut PACK: rot-lut images of the drafter's projection matrices, coded from DIR/model.safetensors
    // (strix/spec/dflash/rot_lut_projector.hpp). Empty: the drafter's BF16 matrices.
    std::string dflash_rot_lut_pack;
    // --dflash-speculate: the drafter's block feeds the MTP route's verify window (speculation arm; every emitted id
    // stays the target's greedy selection). Default with --dflash under --profile fast / turbo on the MTP route.
    bool dflash_speculate = false;
    // --dflash-score-only: the acceptance arm (proposals scored, never verified); the serial route (--no-mtp).
    bool dflash_score_only = false;
    // --dflash-tap stream0|mean|block-input: which H-wide row of a tapped layer the drafter reads
    // (strix/spec/target_tap.hpp; qwen_dflash_binding.hpp). Empty: the model's declared row
    // ([drafter.policy] block_drafter_tap), stream0 for a model that declares none.
    std::string dflash_tap;
    // --dflash-head auto|stored: the head the drafter scores its proposal rows through. auto (and empty): the image
    // the target bound for its own output head when there is one (rot-lut pack), otherwise the stored head read in
    // place. stored: always the stored head. Drafts only: the target verifies every emitted id.
    std::string dflash_head;
    // Set by the engine setup when the serving route can run image prompts: resolves a request's virtual ids into
    // vocabulary ids and returns the backend's image prompt of that request (vision::plan_image_prompt; open on the
    // calling thread, or deferred for the batch runner).
    ImageRequestScope image_request_scope;
    std::uint32_t image_hidden = 0;  // LM hidden width the projector must feed
    // The device tower of --vision (empty: the shared host reference).
    std::function<std::unique_ptr<vision::EncoderBackend>(const vision::EncoderConfig&, const vision::EncoderWeights&)> image_tower_backend;
    // --rtx-state-import-decode-threads N: background workers that decode X-Chunk-Encoding: bp-v1 chunks (the
    // connection thread decodes too; created on the first encoded chunk).
    std::uint32_t rtx_state_import_decode_threads = 4;
};

// Qualification only: the bound production MTP command, independent of the
// storage/certificate identity. Q4 weights derive from the pinned sidecar bytes;
// auto vocabulary contents are checked separately before constructing FAMILY.
// The greedy verify-window route the opt-in draft sources bind (history copy, paged lookup, burst depth).
inline bool mtp_draft_source_window(const Options& o) noexcept {
    return o.mtp.enabled && o.mtp.draft_chain && o.mtp.window_prefix && o.mtp.window_rows &&
        !o.baseline && !o.mtp.metadata_only && o.mtp.golden_dump.empty() && o.rotary.mode()!=RotaryMode::yarn;
}
inline lookup::paged_engine::Admission mtp_paged_lookup_admission(const Options& o) noexcept {
    return lookup::paged_engine::resolve(o.mtp.paged_lookup,
        paged_levers::lookup_tier_admitted(o.product_profile.profile,o.baseline),mtp_draft_source_window(o),
        o.mtp.window_rows,!mtp_sampling(o.mtp),o.mtp.history_copy_ordinary_controller);
}
inline serve::Json mtp_paged_lookup_policy(const Options& o) {
    const auto admission=mtp_paged_lookup_admission(o);
    auto json=serve::Json::object();
    json.set("requested",serve::Json(o.mtp.paged_lookup==lookup::PagedLookupMode::on?"on":"off"));
    json.set("admitted",serve::Json(admission==lookup::paged_engine::Admission::on));
    json.set("reason",serve::Json(std::string(lookup::paged_engine::admission_name(admission))));
    json.set("identity",serve::Json(std::string(lookup::device_paged_lookup_identity)));
    return json;
}
// `model_declares`: the contract has a [drafter.policy.burst] (strix::qwen::drafter::burst_depth_policy).
inline spec::dflash::BurstDepthAdmission mtp_burst_depth_admission(const Options& o,bool model_declares) noexcept {
    return spec::dflash::resolve_burst_depth(o.mtp.burst_depth,
        paged_levers::lookup_tier_admitted(o.product_profile.profile,o.baseline),mtp_draft_source_window(o),
        !mtp_sampling(o.mtp),o.mtp.history_copy_ordinary_controller,model_declares);
}
// The model is not known where the effective configuration is printed: `reason` on is "on where the model declares
// [drafter.policy.burst]"; the bound route records the model's own answer (startup line, decline record).
inline serve::Json mtp_burst_depth_policy(const Options& o) {
    const auto admission=mtp_burst_depth_admission(o,true);
    auto json=serve::Json::object();
    json.set("requested",serve::Json(o.mtp.burst_depth));
    json.set("admitted",serve::Json(admission==spec::dflash::BurstDepthAdmission::on));
    json.set("reason",serve::Json(std::string(spec::dflash::burst_depth_admission_name(admission))));
    json.set("needs",serve::Json("drafter.policy.burst"));
    json.set("identity",serve::Json(std::string(spec::dflash::burst_depth_identity)));
    if(o.mtp.burst_feedback.requested) {
        const bool eligible=o.mtp.burst_feedback.eligible && admission==spec::dflash::BurstDepthAdmission::on;
        auto feedback=serve::Json::object();
        feedback.set("requested",serve::Json(true));
        feedback.set("eligible",serve::Json(eligible));
        feedback.set("identity",serve::Json(std::string(spec::dflash::burst_feedback_identity)));
        feedback.set("reason",serve::Json(eligible ? "needs-priced-solo-verify" : "burst-not-admitted"));
        json.set("survival_feedback",std::move(feedback));
    }
    return json;
}
inline serve::Json mtp_block_drafter_policy(const Options& o) {
    auto json=serve::Json::object();
    json.set("requested",serve::Json(!o.mtp.block_drafter.empty()));
    json.set("tier_admitted",serve::Json(paged_levers::lookup_tier_admitted(o.product_profile.profile,o.baseline)));
    json.set("needs",serve::Json("drafter.policy.block_contract"));
    json.set("contract",serve::Json(std::string(spec::dflash::block_drafter_contract_identity)));
    return json;
}

inline lookup::HistoryCopyAdmission mtp_history_copy_admission(const Options& o) noexcept {
    const auto tier=o.product_profile.profile;
    const bool native_window=mtp_draft_source_window(o);
    return lookup::resolve_history_copy(o.mtp.history_copy,
        tier==decltype(o.product_profile.profile)::fast || tier==decltype(o.product_profile.profile)::turbo,
        native_window,!mtp_sampling(o.mtp),o.mtp.history_copy_ordinary_controller);
}

inline const char* mtp_history_copy_reason(lookup::HistoryCopyAdmission admission) noexcept {
    using enum lookup::HistoryCopyAdmission;
    switch(admission) {
    case off: return "off";
    case tier: return "tier";
    case route: return "route";
    case selection: return "selection";
    case controller: return "controller";
    case gpu: return "admitted-for-greedy-prefix-windows";
    }
    return "route";
}

inline serve::Json mtp_history_copy_policy(const Options& o) {
    const auto admission=mtp_history_copy_admission(o);
    auto json=serve::Json::object();
    json.set("requested",serve::Json(o.mtp.history_copy==lookup::HistoryCopyMode::gpu?"gpu":"off"));
    json.set("admitted",serve::Json(admission==lookup::HistoryCopyAdmission::gpu));
    json.set("reason",serve::Json(mtp_history_copy_reason(admission)));
    json.set("identity",serve::Json(std::string(lookup::history_copy_identity)));
    return json;
}

inline bool cache_mtp_contract_qualified(const Options& o) {
    const auto& m=o.mtp;
    return m.enabled==true &&
        !spec::configured_mtp_depth_policy().fixed() &&
        m.metadata_only==false &&
        m.draft_chain==true &&
        m.draft_exact==false &&
        m.draft_q4==true &&
        m.draft_context_vocab==4096 &&
        m.candidate_depth==7 &&
        m.window_rows==8 &&
        m.spec_min_p==0.7 &&
        m.window_prefix==true &&
        m.window_expert_union==true &&
        m.window_hyper_mix==true &&
        m.window_qsa_rows==true &&
        m.window_arena_bytes==2147483648ULL &&
        m.window_capture_bytes==67108864 &&
        m.window_checkpoint_bytes==8589934592ULL &&
        m.window_total_bytes==17179869184ULL &&
        m.window_history_intervals==8192 &&
        m.window_expert_union_bytes==65536 &&
        m.window_expert_union_bytes_explicit &&
        m.calibration_rows==0 &&
        m.policy_identity==1 &&
        m.ngram_draft==false &&
        m.ngram_off==false &&
        // the served wide copy default is part of the bound command (its tokens are the ordinary windows' tokens)
        (m.copy_wide_default || (m.ngram_context==false && m.ngram_copy_edit==false && m.ngram_wide_only==false &&
            m.copy_wide_rows.empty())) &&
        m.sample_options==false &&
        m.sample_temperature==0 &&
        m.sample_top_p==1 &&
        m.sample_min_p==0 &&
        m.sample_top_k==0 &&
        m.sample_seed==0 &&
        m.sample_speculation==true &&
        m.sample_timing_schedule==false &&
        m.sample_repeats==1 &&
        m.max_hidden_error==0 &&
        m.max_logit_error==0 &&
        m.sidecar_bytes==2786568256ULL &&
        m.header_bytes==33554432 &&
        m.sidecar_retained_bytes==3221225472ULL &&
        m.sidecar_setup_bytes==4294967296ULL &&
        m.golden_max_bytes==6442450944ULL &&
        m.replay_host_bytes==6442450944ULL &&
        m.runtime_bytes==134217728 &&
        m.target_capture_bytes==268435456 &&
        m.window_rows_set==std::vector<std::uint32_t>{2,4,8} &&
        m.cohort.empty() && m.cohort_mode.empty() &&
        m.golden_dump.empty() && m.draft_profile.empty() && m.draft_vocab.starts_with("auto:") &&
        m.draft_vocab.size()>5 && m.sidecar_residency=="register" &&
        !o.rtx_state_import && o.rtx_state_import_decode_threads==4 &&
        !::strix::levers::raw("STRIX_RTX_EXPORT_STATE");
}

// One T4096 tile is the measured boundary for resident PLE on the native MTP CLI.
inline constexpr std::size_t kMtpCopyWideCliPromptMax = 4096U;
[[nodiscard]] inline bool short_native_mtp_prompt(const Options& options) noexcept {
    return !options.http_serve && options.mtp.enabled && options.mtp_native_bundle &&
        !options.tokens.empty() && options.tokens.size() <= kMtpCopyWideCliPromptMax;
}

// Prefix-cache requests may restore or replace the original prompt in this process.
// Keep their public prompt-wide PLE path until rolling owners are rebuilt per prompt.
// CLI file import restores the prefix once; suffix rows use the same exact reader
// as fresh prefill, with absolute positions and the restored prefix hash context.
[[nodiscard]] inline bool ple_rolling_default_qualified(const Options& options) noexcept {
    // Keep short native MTP prompts resident even if the optional wide verifier is unavailable.
    if (short_native_mtp_prompt(options)) return false;
    return !options.mtp.enabled || options.rotary.mode()!=RotaryMode::yarn ||
        ((options.rotary.factor()==2U && options.context_tokens<=524288U) ||
         (options.rotary.factor()==4U && options.context_tokens<=1048576U));
}
[[nodiscard]] inline bool ple_rolling_prompt_supported(const Options& options) noexcept {
    if (!ple_rolling_default_qualified(options) && !options.ple_rolling_explicit_opt_in) return false;
    return !options.prefix_cache_host_bytes && options.prefix_cache_dir.empty() &&
        options.prefix_cache_then_prompts.empty() &&
        (!options.rtx_state_import || (!options.http_serve && !options.rtx_state_import_file.empty()));
}

// Shared by runtime setup, pre-HIP admission and the inactive witness.
template<class Get>
[[nodiscard]] inline std::string_view ple_mtp_lease_inactive_reason(Get get) noexcept {
    const auto disabled = [](const char* value) { return value && value[0] == '0'; };
    if (disabled(get("STRIX_PLE_ROLLING"))) return "rolling-disabled";
    if (!ctx_exact_memory_enabled(get,"STRIX_PLE_ROLLING")) return "exact-memory-disabled";
    const char* controller = get("STRIX_MTP_CONTROLLER");
    if (controller && std::string_view(controller) == "depth") return "mtp-depth-controller";
    if (controller && std::string_view(controller) == "survival") return "mtp-survival-controller";
    return {};
}
[[nodiscard]] inline std::string_view ple_mtp_lease_inactive_reason() noexcept {
    return ple_mtp_lease_inactive_reason([](const char* name) { return strix::envcfg::lookup_unrecorded(name); });
}

[[nodiscard]] inline std::string_view ple_reclaim_inactive_reason(const Options& options,
    const HipModelResidencyPolicy& policy, bool graph_mode, bool leased_mtp = false) noexcept {
    if (!options.session_load.empty() || options.session_live_control || !options.session_then_prompt.empty())
        return "session-continuation";
    if (options.residency != HipModelResidencyMode::registered_file_mapping) return "residency-not-register";
    if (policy.copy_tier != HipModelCopyTier::none) return "model-copy-tier";
    if (policy.promote_file_backed_candidates) return "model-promotion";
    if (graph_mode) return "graph-mode";
    if (!options.known_prefix_prefill_rows) return "untiled-prompt";
    if (options.tokens.empty()) return "empty-prompt";
    if (options.http_serve) return "http-serving";
    if (!options.mtp.cohort.empty()) return "mtp-cohort";
    if (!options.serving_prefix_files.empty()) return "serving-prefix-files";
    if (options.mtp.enabled) {
        if (options.session_mtp_fixed) return "session-fixed-mtp";
        if (options.mtp.metadata_only) return "mtp-metadata-only";
        if (!options.mtp.golden_dump.empty() && options.rotary.mode()!=RotaryMode::yarn) return "mtp-golden-dump";
        if (options.mtp.sample_timing_schedule) return "mtp-sample-timing-schedule";
        if (!options.mtp.copy_wide_rows.empty()) return "mtp-copy-wide-rows";
        if (options.prefix_cache_host_bytes || !options.prefix_cache_dir.empty()) return "prefix-cache-restore";
        if (options.rtx_state_import && (options.http_serve || options.rtx_state_import_file.empty())) return "rtx-state-import";
        if (!ple_rolling_prompt_supported(options))
            return short_native_mtp_prompt(options) ? "short-native-mtp-prompt" :
                "unqualified-route-requires-STRIX_PLE_ROLLING=1";
        if (!options.raw_recording_path.empty()) return "raw-recording";
        if (!options.validation_final_state_path.empty()) return "validation-final-state";
        if (!leased_mtp) {
            const auto reason = ple_mtp_lease_inactive_reason();
            return reason.empty() ? "mtp-leases-required" : reason;
        }
    }
    if (options.planned_ple_io) return "planned-ple-io";
    return {};
}

[[nodiscard]] inline std::string ple_reclaim_inactive_witness(const Options& options,
    const HipModelResidencyPolicy& policy, bool graph_mode) {
    const auto reason = ple_reclaim_inactive_reason(options, policy, graph_mode, ple_mtp_lease_inactive_reason().empty());
    return "ple-rolling: inactive; " + std::string(reason.empty() ? "platform-unsupported" : reason) + "\n";
}

[[nodiscard]] inline bool ple_reclaim_route_supported(const Options& options,
    const HipModelResidencyPolicy& policy, bool graph_mode, bool leased_mtp = false) noexcept {
    return ple_reclaim_inactive_reason(options, policy, graph_mode, leased_mtp).empty();
}

// Auto skips unsupported routes; explicit =1 refuses with the same reason.
[[nodiscard]] inline ple_reclaim::Mode ple_reclaim_mode(const Options& options,
    const HipModelResidencyPolicy& residency_policy, bool graph_mode) {
    const auto mode = ple_reclaim::requested();
    if (mode == ple_reclaim::Mode::off) return mode;
    const bool leased_mtp = ple_mtp_lease_inactive_reason().empty();
    const auto reason = ple_reclaim_inactive_reason(options, residency_policy, graph_mode, leased_mtp);
    if (!reason.empty()) {
        if (mode == ple_reclaim::Mode::required)
            throw std::invalid_argument("STRIX_PLE_RECLAIMABLE=1 requires an admitted eager tiled CLI route; inactive: " +
                std::string(reason));
        return ple_reclaim::Mode::off;
    }
#if !defined(__linux__)
    if (mode == ple_reclaim::Mode::automatic) return ple_reclaim::Mode::off;
#endif
    if (options.mtp.enabled && (options.tokens.size() > options.context_tokens ||
        options.generate_tokens > options.context_tokens - options.tokens.size()))
        throw std::invalid_argument("MTP rolling admission requires prompt + reserved generation <= allocated context");
    return mode;
}

// Known-prefix plain greedy continuation (no MTP, sampling, scoring, serving,
// lookup, RAW/reference/final-state evidence): the shared device argmax
// (HipGreedyOutput: first-max, all-finite status) replaces the per-step
// full-vocabulary D2H + host first-max. Same ids by construction; runtime
// full-logit consumers (digest/bitcalc env) are excluded at the call site.
[[nodiscard]] inline bool plain_device_greedy(const Options& o) noexcept {
    return o.generate_tokens && !o.mtp.enabled && !o.mtp.supplied &&
        !mtp_sampling(o.mtp) && !o.http_serve && !o.prompt_lookup && o.serving_prefix_files.empty() &&
        !o.teacher_forced_score && o.logprob_token_ids.empty() && o.raw_recording_path.empty() &&
        o.reference_path.empty() && o.validation_final_state_path.empty() && !o.prefix_cache_roundtrip &&
        o.session_save.empty() && o.session_load.empty() && !o.session_live_control && !o.session_management_requested &&
        o.execution.mode == strix::DecodeExecutionMode::eager &&
        o.execution.integer_head == strix::DecodeIntegerHead::none;
}

[[nodiscard]] inline bool known_prefix_device_greedy(const Options& o) noexcept {
    return o.known_prefix_window && plain_device_greedy(o);
}

// The wrapper can omit a terminal stateless head without allocating a GPU
// selector. Only the explicit known-prefix state-only route needs that seam
// independently of token-output mode; all other CPU/RAW routes stay unchanged.
[[nodiscard]] inline bool needs_generation_output_dispatcher(const Options& options) noexcept {
    return options.gpu_greedy_token || (options.known_prefix_window &&
        options.known_prefix_output_policy == strix::KnownWindowOutputPolicy::state_only);
}

inline void validate_serving_prefix_cache_limits(const Options& options) {
    const bool any_serving_cache_limit = options.serving_cache_entries_explicit || options.serving_cache_snapshot_explicit ||
        options.serving_cache_peak_explicit || options.serving_cache_tokens_explicit ||
        options.serving_cache_entries || options.serving_cache_snapshot_bytes ||
        options.serving_cache_capture_peak_bytes || options.serving_cache_max_prefix_tokens;
    if (any_serving_cache_limit && (options.serving_prefix_files.empty() ||
        !options.serving_cache_entries_explicit || !options.serving_cache_snapshot_explicit ||
        !options.serving_cache_peak_explicit || !options.serving_cache_tokens_explicit ||
        !options.serving_cache_entries || !options.serving_cache_snapshot_bytes ||
        !options.serving_cache_capture_peak_bytes || !options.serving_cache_max_prefix_tokens ||
        options.serving_cache_entries > std::numeric_limits<std::size_t>::max() ||
        options.serving_cache_max_prefix_tokens > options.context_tokens))
        throw std::invalid_argument("serving prefix cache requires serving files and all four positive explicit bounded limits");
}

// The documented MTP window organization (docs/getting-started/engine-reference.md "Command line", groups 1-4,
// and the known-prefix window options of docs/engine/prefill/known-prefix-prefill.md): the group 3 and 4 --mtp*
// options listed one by one, the kernel organization the windows require and the known-prefix window, router-row
// and budget options. A request that adds nothing beyond these still owns only the MTP route
// (route_owned_beyond_mtp stays false). Every other --mtp* option of the parser (golden dump, metadata only,
// sampling, n-gram modes, copy-wide rows, calibration rows, cohorts, draft profile/exact, bundle, prefill gate,
// adaptive/k/spec) owns a route of its own.
inline bool mtp_native_history_option(std::string_view argument,const char* acceptance) noexcept {
    if (argument=="--mtp-ngram-draft=first") return true;
    if (!acceptance || std::string_view(acceptance)!="rejection") return false;
    return argument=="--mtp-ngram-draft" || argument=="--mtp-ngram-draft=on" ||
        argument=="--mtp-ngram-draft=ctx" || argument=="--mtp-ngram-draft=copy";
}
inline bool mtp_window_organization_option(std::string_view argument) {
    if (mtp_native_history_option(argument,envcfg::lookup_unrecorded("STRIX_MTP_SAMPLED_ACCEPT"))) return true;
    const auto key = argument.substr(0, argument.find('='));
    for (const std::string_view option : {
        // 3. MTP sidecar, provenance and budgets.
        "--mtp", "--mtp-sidecar", "--mtp-sidecar-logical-name", "--mtp-sidecar-sha256", "--mtp-sidecar-bytes",
        "--mtp-target-sha256", "--mtp-target-content",
        "--mtp-source-repository", "--mtp-source-revision", "--mtp-source-path",
        "--mtp-converter-revision", "--mtp-converter-sha256", "--mtp-norm-converter-sha256", "--mtp-conversion",
        "--mtp-normalized-rounding", "--mtp-projection-rounding", "--mtp-sidecar-residency",
        "--mtp-header-bytes", "--mtp-sidecar-retained-bytes", "--mtp-sidecar-setup-bytes",
        "--mtp-golden", "--mtp-golden-sha256", "--mtp-golden-max-bytes",
        "--mtp-replay-host-bytes", "--mtp-runtime-bytes", "--mtp-target-capture-bytes",
        "--mtp-policy-id", "--mtp-candidate-depth", "--mtp-max-hidden-error", "--mtp-max-logit-error",
        // 4. Speculative decode.
        "--mtp-target-window-rows", "--mtp-target-window-rows-set",
        "--mtp-window-arena-bytes", "--mtp-window-capture-bytes", "--mtp-window-checkpoint-bytes", "--mtp-window-total-bytes",
        "--mtp-window-history-intervals", "--mtp-window-expert-union", "--mtp-window-expert-union-bytes",
        "--mtp-window-prefix", "--mtp-window-hyper-mix", "--mtp-window-qsa-rows",
        "--mtp-draft-chain", "--mtp-spec-min-p", "--mtp-confidence-cut", "--mtp-draft-q4", "--mtp-draft-vocab", "--mtp-draft-context-vocab"})
        if (key == option) return true;
    for (const std::string_view option : {
        "--q51-slot-parallel-down", "--batched-moe-activation", "--q4k-a8g32-gate-up", "--grouped-exact-q51-down",
        "--deferred-moe-status", "--parallel-moe-router", "--wave-moe-router-topk",
        "--virtual-q8-gdn-input", "--prefetch-q8-gdn-input", "--virtual-q8-gdn-output",
        "--wave8-q8-gdn-input", "--wave8-q8-gdn-output", "--wave8-q8-qsa-output",
        "--prefetch-q8-lm-head", "--wave8-q8-lm-head", "--virtual-q8-lm-head",
        "--prefetch-q8-qsa-input", "--prefetch-q8-shared-expert",
        "--parallel-hyper-mix", "--staged-hyper-projections", "--fused-staged-hyper-mix",
        "--typed-fused-hyper-projections", "--prefetch-typed-hyper-rows",
        "--prefetch-q8-hyper-output", "--lane-chain-hyper-output",
        "--known-prefix-window", "--known-prefix-full-rows", "--known-prefix-expert-union", "--known-window-router-rows",
        "--known-prefix-prefill-rows", "--known-prefix-tail-rows", "--known-prefix-output-policy",
        "--known-prefix-workspace-budget-bytes", "--known-prefix-host-metadata-budget-bytes",
        "--known-prefix-uma-budget-bytes", "--known-prefix-host-headroom-bytes"})
        if (key == option) return true;
    return false;
}
inline bool is_low_level_optimization_option(std::string_view argument) {
    for (const std::string_view option : {
        "--parallel-hyper-mix", "--staged-hyper-projections", "--fused-staged-hyper-mix",
        "--typed-fused-hyper-projections", "--prefetch-typed-hyper-rows",
        "--prefetch-q8-hyper-output", "--lane-chain-hyper-output", "--virtual-q8-lm-head",
        "--parallel-moe-router", "--ranked-moe-router-topk", "--wave-moe-router-topk",
        "--virtual-q8-gdn-input", "--prefetch-q8-gdn-input", "--virtual-q8-gdn-output",
        "--q4k-a8g32-gate-up", "--grouped-exact-q51-down", "--deferred-moe-status",
        "--prefetch-q8-qsa-input", "--prefetch-q8-shared-expert", "--planned-ple-io",
        "--ple-max-rows-per-io", "--ple-max-inflight-ios", "--coalesce-gap"})
        if (argument == option) return true;
    return false;
}

// Selective backing does not select arithmetic or turn off automatic organization.
inline void validate_model_copy_cli(const Options& o) {
    switch (o.model_copy_tier) {
    case HipModelCopyTier::none:
        if (o.model_copy_payload_bytes)
            throw std::invalid_argument("model copy payload requires a selective model copy tier");
        return;
    case HipModelCopyTier::normalization:
    case HipModelCopyTier::hot_nonexpert: break;
    case HipModelCopyTier::experts:
        if (o.coalesce_gap_bytes)
            throw std::invalid_argument("expert model copy requires --coalesce-gap 0");
        break;
    default: throw std::invalid_argument("unknown model copy tier");
    }
    if (!o.model_copy_payload_bytes || !*o.model_copy_payload_bytes ||
        !o.model_retained_budget || !*o.model_retained_budget ||
        !o.model_setup_peak_budget || !*o.model_setup_peak_budget)
        throw std::invalid_argument("selective model copy requires positive exact payload, retained and setup-peak budgets");
    if (o.residency != HipModelResidencyMode::registered_file_mapping)
        throw std::invalid_argument("selective model copy requires register residency");
    if (o.execution.mode != DecodeExecutionMode::eager)
        throw std::invalid_argument("selective model copy requires eager execution");
    if (o.mtp.enabled || o.mtp.supplied)
        throw std::invalid_argument("selective model copy excludes MTP options");
    if (!o.serving_prefix_files.empty() || o.serving_concurrency != 1 || o.serving_tensor_cohort_rows != 1 ||
        o.serving_prefill_rows || o.serving_concurrency_explicit || o.serving_tensor_cohort_explicit ||
        o.serving_memory_explicit || o.serving_request_explicit || o.serving_headroom_explicit ||
        o.serving_cache_entries_explicit || o.serving_cache_snapshot_explicit || o.serving_cache_peak_explicit ||
        o.serving_cache_tokens_explicit || o.serving_prefill_explicit || o.serving_prefill_workspace_explicit ||
        o.serving_prefill_metadata_explicit)
        throw std::invalid_argument("selective model copy excludes serving options");
    if (o.execution.integer_head != DecodeIntegerHead::none)
        throw std::invalid_argument("selective model copy excludes integer head");
    if (!o.offline_tuning_cache_path.empty() || !o.offline_compile_provenance_path.empty())
        throw std::invalid_argument("selective model copy excludes offline tuning and compile provenance");
    if (o.known_prefix_window || o.known_prefix_rows_explicit || o.known_prefix_output_policy_explicit ||
        o.known_prefix_expert_union || o.known_prefix_prefill_rows || o.known_prefix_prefill_explicit || o.known_prefill_workspace_explicit ||
        o.known_prefill_metadata_explicit || o.known_prefill_uma_explicit || o.known_prefill_headroom_explicit)
        throw std::invalid_argument("selective model copy excludes known-prefix window and prefill");
    if (o.prompt_lookup || o.prompt_lookup_depth_explicit || o.prompt_lookup_adaptive ||
        o.prompt_lookup_snapshot_explicit || o.prompt_lookup_snapshot_bytes_explicit)
        throw std::invalid_argument("selective model copy excludes prompt lookup");
    if (o.prefix_cache_roundtrip)
        throw std::invalid_argument("selective model copy excludes prefix cache roundtrip");
    if (o.gpu_greedy_token)
        throw std::invalid_argument("selective model copy excludes GPU greedy token output");
    if (o.planned_ple_io || o.ple_cpu_helper_threads_explicit || o.ple_cache_rows_explicit || o.ple_cache_budget_explicit)
        throw std::invalid_argument("selective model copy excludes planned PLE IO");
    // Explicit expert backing can compose with the two screened fast recipes.
    // Admission does not qualify their combination; compare each recipe against
    // its own unchanged-backing baseline before any performance adoption.
    const bool expert_recipe = o.model_copy_tier == HipModelCopyTier::experts &&
        (o.numerical_profile == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_v1 ||
         o.numerical_profile == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1);
    if (o.numerical_profile != DecodeNumericalProfile::exact_v5 && !expert_recipe)
        throw std::invalid_argument("selective model copy requires exact-v5 or an admitted explicit expert recipe");
}

// An experimental layout composes only with an explicit complete manual
// organization; it never changes automatic profile eligibility or defaults.
inline bool explicit_transposed_gdn_islands(const Options& options) {
    return options.gdn_islands && options.gdn_recurrent_layout == HipGdnRecurrentLayout::transposed &&
        options.gdn_recurrent_layout_explicit && options.profile_explicit &&
        options.optimization_profile == OptimizationProfile::manual &&
        options.gdn_recurrent_storage == GdnRecurrentStorage::key_value;
}
inline bool transposed_gdn_island_numerical_recipe(const Options& options) {
    return explicit_transposed_gdn_islands(options) && options.numerical_profile_explicit &&
        (options.numerical_profile == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_v1 ||
         options.numerical_profile == DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_v1);
}

// The requested tier against the final numerical recipes (decode and prompt prefill) after every route rule ran: the
// shared explicit admission of the decode_numerical_profile row (strix::profile::explicit_admission). EXACT admits
// only the reference recipe of a supported route (exact-v5, or the dense-A8 recipe the automatic, MTP and YaRN prompt
// routes run as their EXACT reference); every other recipe changes bits and is refused before any device work.
// The tier an admission judges: the resolved product profile once it exists, else the requested tier (no --profile:
// the implicit FAST preset).
inline strix::qwen::profile::Name admission_tier(const Options& options) {
    if (!options.product_profile.entries.empty()) return options.product_profile.profile;
    return options.product_profile_requested.value_or(strix::qwen::profile::kImplicit);
}
// The routes whose EXACT reference recipe is the dense-A8 recipe (the row's exact_reference): the automatic tiled
// prompt route (resolve_prompt_route, the HTTP server adoption and the YaRN route set it), the MTP windows and the
// known-prefix full-row windows that compile the same operators. Plain serial C1 decode keeps exact-v5.
inline bool dense_a8_reference_route(const Options& o) {
    return o.automatic_prefill || o.mtp.enabled || (o.known_prefix_window && o.known_prefix_full_rows);
}
// The explicit lossy switches that no profile column selects, through the same shared explicit admission
// (strix::profile::explicit_admission): the alternate integer LM head (all three modes), the H32 prompt MoE images and
// the integer W4A4 / fused expert body. EXACT refuses each; FAST / TURBO run it only under pending admission.
inline const char* integer_head_word(DecodeIntegerHead head) {
    switch (head) {
    case DecodeIntegerHead::a8_iu8: return "a8-iu8";
    case DecodeIntegerHead::a4_iu8: return "a4-iu8";
    case DecodeIntegerHead::a4_iu4: return "a4-iu4";
    case DecodeIntegerHead::none: break;
    }
    return "none";
}
inline void require_integer_head_tier(const Options& options) {
    if (options.execution.integer_head == DecodeIntegerHead::none) return;
    const char* pending = strix::qwen::profile::environment(options.product_profile_inputs.env, "STRIX_QWEN_PROFILE_ALLOW_PENDING");
    const bool allow = options.product_profile_inputs.allow_pending || (pending && std::string_view(pending) == "1");
    const auto tier = admission_tier(options);
    // EXACT / quality: the shared admission refuses every integer head (the row's reference is none).
    strix::qwen::profile::require_explicit_admission(tier, "integer_lm_head", integer_head_word(options.execution.integer_head),
        allow, options.product_profile_inputs);
    // The row is a native option (this parser owns --integer-lm-head), so FAST / TURBO keep the adapter's admission,
    // which is the pending one: no column selects an integer head and its fidelity gates have not run.
    if (!allow)
        throw std::invalid_argument(std::string("--integer-lm-head ") + integer_head_word(options.execution.integer_head) +
            " is an unqualified candidate (fidelity gates pending); it runs only under --allow-pending "
            "(STRIX_QWEN_PROFILE_ALLOW_PENDING=1)");
}
// The values of STRIX_MOE_H32_IMAGE / STRIX_MOE_EXPERT_GEMM as the process or the server request carries them (null: unset).
inline void require_prompt_moe_switch_tier(const Options& options, const char* h32, const char* expert_gemm,
                                           bool pending_allowed) {
    const auto tier = admission_tier(options);
    const bool allow = pending_allowed || options.product_profile_inputs.allow_pending;
    if (h32 != nullptr && h32[0] == '1')
        strix::qwen::profile::require_explicit_admission(tier, "moe_h32_image", "1", allow, options.product_profile_inputs);
    if (expert_gemm != nullptr && expert_gemm[0] != 0)
        strix::qwen::profile::require_explicit_admission(tier, "moe_expert_gemm", expert_gemm, allow,
                                                         options.product_profile_inputs);
}
// `route_resolved`: the route is final (apply_numerical_profile), so the dense-A8 reference is admitted under EXACT
// only on a route above; at startup parsing the route is not resolved yet and the row's declaration applies.
inline void require_numerical_recipe_tier(const Options& options, bool route_resolved = false) {
    namespace qp = strix::qwen::profile;
    std::array<qp::Lever, 1> row{};
    for (const auto& lever : qp::levers()) if (lever.name == "decode_numerical_profile") row[0] = lever;
    if (route_resolved && !dense_a8_reference_route(options)) row[0].exact_reference = {};
    const auto tier = admission_tier(options);
    const bool allow = options.product_profile_inputs.allow_pending;
    qp::require_explicit_admission(tier, "decode_numerical_profile", numerical_profile_name(options.numerical_profile),
        allow, {}, row);
    if (options.prefill_numerical_profile)
        qp::require_explicit_admission(tier, "decode_numerical_profile",
            numerical_profile_name(*options.prefill_numerical_profile), allow, {}, row);
    require_integer_head_tier(options);  // the final head choice: at parse time and with the final route
}

// Arithmetic overlays never silently replace the selected submission profile.
inline void validate_numerical_profile_cli(const Options& options) {
    if (options.numerical_profile == DecodeNumericalProfile::exact_v5) return;
    if (options.execution.mode != DecodeExecutionMode::eager ||
        options.execution.integer_head != DecodeIntegerHead::none ||
        // Prefix-accepting MTP windows reproduce each row's serial arithmetic (split-K HC rows are
        // byte-exact), so they may run under an arithmetic profile.
        ((options.mtp.enabled || options.mtp.supplied) && !options.mtp.window_prefix) ||
        // Known-prefix windows with the full row set compile the same operators as the prefix-accepting
        // MTP window, so they run under an arithmetic profile too; the older partial sets do not.
        ((options.known_prefix_window || options.known_prefix_rows_explicit || options.known_prefix_expert_union) &&
            !options.known_prefix_full_rows) || (options.known_prefix_prefill_rows && !options.known_prefix_full_rows) ||
        options.prompt_lookup ||
        !options.serving_prefix_files.empty() || options.serving_concurrency != 1 ||
        options.serving_tensor_cohort_rows != 1 || options.serving_prefill_rows ||
        options.prefix_cache_roundtrip || options.gpu_greedy_token ||
        options.moe_token_cost_policy || (options.gdn_recurrent_layout != HipGdnRecurrentLayout::baseline &&
            !transposed_gdn_island_numerical_recipe(options)) ||
        options.gdn_recurrent_storage != GdnRecurrentStorage::key_value ||
        options.qsa_hierarchical_selection || options.qsa_gqa_heads_per_block != 1 ||
        options.prefetch_hc_projection_next_tile || options.ranked_moe_router_topk ||
        !options.offline_tuning_cache_path.empty() || !options.offline_compile_provenance_path.empty())
        throw std::invalid_argument("numerical profile requires ordinary eager floating C1 execution without alternate controllers or layouts");
    // GDN islands capture the incumbent R1 projection kernels; dense A8 replaces them.
    if (numerical_profile_dense_a8(options.numerical_profile) && options.gdn_islands)
        throw std::invalid_argument("dense A8 numerical profile excludes GDN islands");
}

// The resolved capability prompt MoE bits (K-quant envelope, BF16 code operands) plus the compact BF16 slot dots.
inline std::uint32_t prompt_moe_components(const Options& options) noexcept {
    return options.prompt_moe_components |
        (options.prompt_moe_wmma && options.prompt_moe_wmma_bf16 && !options.prompt_moe_h32 ? strix::kFastPrefillMoeKQuantBF16 : 0U) |
        (options.prompt_moe_wmma && options.prompt_moe_h32 ? strix::kFastPrefillMoeH32Image : 0U);
}

// prompt_moe_components plus the FP16 eight-head prefill attention bit.
inline std::uint32_t capability_prompt_components(const Options& options) noexcept {
    return prompt_moe_components(options) | (options.prompt_qsa_eight_heads ? strix::kFastPrefillQsaEightHeads : 0U);
}

inline strix::moe_w4a4::Request prompt_moe_w4a4_plan_request(const Options& options) noexcept {
    return {options.prompt_moe_w4a4_arm, options.prompt_moe_w4a4_act_given, options.prompt_moe_w4a4_form,
            !options.prompt_moe_w4a4_smooth.empty(), options.prompt_moe_w4a4_stream};
}
// The identity bits of the resolved body: its form and arm (prompt_moe_w4a4 is set by the resolver of the route that
// runs it: resolve_capability_profile for the grouped WMMA prompt MoE, resolve_fast_prefill_moe_w4a4 for the fast-prefill MoE).
inline std::uint32_t prompt_moe_w4a4_components(const Options& options) noexcept {
    namespace g = strix::moe_core::expert_gemm;
    return !options.prompt_moe_w4a4 ? 0U :
        (options.prompt_moe_w4a4_form == g::W4a4Activation::plain ? strix::kFastPrefillMoeW4a4Plain :
         options.prompt_moe_w4a4_form == g::W4a4Activation::rot ? strix::kFastPrefillMoeW4a4Rot : strix::kFastPrefillMoeW4a4H128) |
        (options.prompt_moe_w4a4_arm == g::W4a4Arm::p2 ? strix::kFastPrefillMoeW4a4P2 :
         options.prompt_moe_w4a4_arm == g::W4a4Arm::p3 ? strix::kFastPrefillMoeW4a4P3 : 0U);
}
// H32 IQ4_NL expert images of the capability prompt MoE (TURBO; STRIX_MOE_H32_IMAGE, default off until gate v2 TURBO
// and a measured prefill gain): the K-quant prompt envelope must own the prompt MoE, the file's experts must have a
// reference dequant (not already H32) and the W4A4 body must not own the layers. The envelope runs FP32 raw slot dots on
// this route (the H32 down has no BF16 slot writer), so the BF16 slot image bit is cleared. Returns the receipt word.
inline std::string resolve_prompt_moe_h32(Options& options, const ModelManifest& manifest, bool requested) {
    options.prompt_moe_h32 = false;
    if (!requested) return options.prompt_moe_h32_receipt = {};
    const char* why = options.product_profile.profile != strix::qwen::profile::Name::turbo ? "tier (TURBO only)" :
        !options.prompt_moe_wmma || !(options.prompt_moe_components & strix::kFastPrefillMoeKQuant) ? "no K-quant prompt envelope" :
        options.prompt_moe_w4a4 ? "W4A4 body owns the prompt MoE" : nullptr;
    std::size_t layers = 0;
    if (!why) {
        layers = strix::moe_core::h32::image_layers(manifest).size();
        if (layers == 0U) why = "no routed expert layer with a reference dequant format";
    }
    if (!why) {
        options.prompt_moe_h32 = true;
        options.prompt_moe_wmma_bf16 = false;
        options.prompt_moe_components &= ~strix::kFastPrefillMoeKQuantBF16;
    }
    options.prompt_moe_h32_receipt = why ? std::string(" moe_h32_image=declined (") + why + ")" :
        std::string(" moe_h32_image=") + std::string(strix::moe_core::h32::version) + "-" + std::to_string(layers) +
            "-layers-unqualified";
    return options.prompt_moe_h32_receipt;
}
// Resolution shared by both routes: the plan of the manifest under the request decides; the resolved form (the policy's
// unless one was typed) is what the identity and the loader use. Returns the receipt word.
inline std::string resolve_prompt_moe_w4a4(Options& options, const ModelManifest& manifest, bool route_runs_it, const char* no_route) {
    options.prompt_moe_w4a4 = false;
    if (!options.prompt_moe_w4a4_request) return {};
    const auto plan = strix::moe_w4a4::plan(manifest, prompt_moe_w4a4_plan_request(options));
    options.prompt_moe_w4a4 = route_runs_it && !plan.layers.empty();
    if (options.prompt_moe_w4a4) {
        options.prompt_moe_w4a4_form = plan.recipe.activation;
        // The W4A4 body owns the prompt MoE (as the H32 image does): it writes FP32 raw slot dots, so the envelope's
        // compact BF16 slot image is off where it runs (known_rows enqueue_prefill_w4a4 refuses it).
        options.prompt_moe_wmma_bf16 = false;
        options.prompt_moe_components &= ~strix::kFastPrefillMoeKQuantBF16;
    }
    namespace a4 = strix::lowprec::a4;
    options.prompt_moe_w4a4_receipt = options.prompt_moe_w4a4 ?
        std::string(" moe_w4a4=") + std::string(strix::moe_w4a4::i4::word(options.prompt_moe_w4a4_arm)) + "-" +
            a4::identity(strix::moe_w4a4::i4::effective(plan.recipe, a4::Projection::gate_up)).data() + "/" +
            a4::identity(strix::moe_w4a4::i4::effective(plan.recipe, a4::Projection::down)).data() +
            (plan.recipe.activation == strix::moe_w4a4::i4::Activation::rot ?
                 (options.prompt_moe_w4a4_stream ? "-image-stream" : "-image-resident") : "") + "-unqualified" :
        !route_runs_it ? std::string(" moe_w4a4=declined-") + no_route : std::string(" moe_w4a4=declined (") + plan.refusal + ")";
    return options.prompt_moe_w4a4_receipt;
}
// The resolved prefill/decode arithmetic pair. Without --prefill-numerical-profile the prefill
// runs the decode profile, so every existing route keeps its single-profile behaviour.
inline strix::NumericalProfilePair numerical_profile_pair(const Options& options) noexcept {
    const auto prefill = options.prefill_numerical_profile.value_or(options.numerical_profile);
    return {prefill, options.numerical_profile,
        (strix::numerical_profile_fast_prefill(prefill) ? (options.prefill_fast_components.value_or(strix::kFastPrefillAll) |
            (options.prefill_moe_route_bf16 ? strix::kFastPrefillMoeRouteBF16 : 0U)) : 0U) |
        capability_prompt_components(options) |
        // The W4A4 body needs the route it rides in the same set (fast_prefill_moe_w4a4_admitted).
        (options.prompt_moe_wmma || (strix::numerical_profile_fast_prefill(prefill) &&
            (options.prefill_fast_components.value_or(strix::kFastPrefillAll) & strix::kFastPrefillMoe) != 0U)
            ? prompt_moe_w4a4_components(options) : 0U) |
        (options.capability_prompt_f16 & strix::kFastPrefillCapWmma)};
}

// MTP calibration records the numerical identity of the target that produced
// the hidden rows. A native-width target keeps the original profile bytes.
inline std::uint64_t mtp_target_profile_identity(DecodeNumericalProfile profile, moe::Expansion plan) noexcept {
    return numerical_profile_identity(profile) ^ moe::expansion_identity(plan);
}

// A split pair is admitted only where the code runs it: the tiled known-prefix prefill
// (full rows), the serial MTP prompt, or the tiled MTP prompt (the serving route: its tiled
// blocks run the prefill profile, its calibration rows, serial suffix and decode the decode
// profile), with a decode profile whose dense-A8 sibling is the prefill profile. Everything
// else keeps one profile for both phases.
// The resolved prefill option mask, or the environment/CLI resolution when the effective config has not set it yet.
inline unsigned effective_prefill_option_mask(const Options& options) {
    return options.resolved_prefill_option_mask.value_or(strix::resolve_prefill_options(
        [](const char* name) { return strix::envcfg::lookup_unrecorded(name); }, options.prefill_exact_fp16, options.prefill_disabled));
}

inline void validate_prefill_numerical_profile_cli(const Options& options) {
    const auto pair = numerical_profile_pair(options);
    if (strix::numerical_profile_fast_prefill(options.numerical_profile))
        throw std::invalid_argument("fast prefill profiles are prefill-only (--prefill-numerical-profile)");
    if (options.prefill_fast_components && !strix::numerical_profile_fast_prefill(pair.prefill))
        throw std::invalid_argument("--prefill-fast-components requires a fast prefill numerical profile");
    if (!pair.split()) return;
    if ((!options.numerical_profile_explicit && !options.automatic_prefill) || !strix::numerical_profile_pair_admitted(pair))
        throw std::invalid_argument("prefill numerical profile may differ from an explicit --numerical-profile only in "
            "the dense A8 projections (q5k-a8-gateup profiles with and without +dense-a8), or be "
            "fast-prefill-f16wmma-v1 paired with hc-splitk-f32+q51-q80-a8-down+q5k-a8-gateup+dense-a8-v1");
    const auto option_mask = effective_prefill_option_mask(options);
    // The default drafter bundle keeps the automatic prompt route's own prefill options: MTP replaces only the
    // decode rows, which are verified against the target from the state those blocks produce.
    const bool governed_mtp = options.mtp.enabled && !(options.mtp_native_bundle && options.automatic_prefill);
    if (governed_mtp && (pair.fast_components & strix::kFastPrefillHc) &&
        (option_mask & strix::prefill_option_bit(strix::PrefillOption::hc_output_wmma)))
        throw std::invalid_argument("MTP fast HC output WMMA is unqualified; use --prefill-disable hc_output_wmma");
    if (governed_mtp && (pair.fast_components & strix::kFastPrefillQsa) &&
        (option_mask & strix::prefill_option_bit(strix::PrefillOption::qsa_attend_tr8)))
        throw std::invalid_argument("MTP QSA TR=8 attend is unqualified; use --prefill-disable qsa_attend_tr8");
    if (governed_mtp && (pair.fast_components & strix::kFastPrefillQsa) &&
        (option_mask & strix::prefill_option_bit(strix::PrefillOption::qsa_kv_f16v)))
        throw std::invalid_argument("MTP QSA FP16-V attend image is unqualified; use --prefill-disable qsa_kv_f16v");
    if (governed_mtp && strix::index_wmma_unqualified_route(option_mask, pair.fast_components))
        throw std::invalid_argument((option_mask & strix::prefill_option_bit(strix::PrefillOption::index_score_wmma)) ?
            "MTP index score WMMA is unqualified; use --prefill-disable index_proj_wmma,index_score_wmma" :
            "MTP index projection WMMA is unqualified; use --prefill-disable index_proj_wmma");
    const bool tiled = options.known_prefix_window && options.known_prefix_prefill_rows && options.known_prefix_full_rows;
    if (!tiled && !options.mtp.enabled)
        throw std::invalid_argument("prefill numerical profile requires a prefill route: the tiled known-prefix "
            "prefill (--known-prefix-prefill-rows with --known-prefix-full-rows), the MTP prompt, or both (tiled MTP prompt)");
    if (options.model_copy_tier != strix::HipModelCopyTier::none ||
        options.gdn_islands || options.prepared_eager || options.moe_shared_overlap || options.mtp.metadata_only)
        throw std::invalid_argument("prefill numerical profile excludes model copy tiers, GDN islands, "
            "prepared/overlapped serial execution and MTP metadata diagnostics");
}

// Context can change only after immutable model/profile admission. Roundtrip
// validates the resolved prefix capacity; generation may stop at the existing
// context_capacity boundary before reaching the requested token count.
inline void validate_resolved_prefix_roundtrip(const Options& options) {
    if (!options.prefix_cache_roundtrip) return;
    validate_decode_prefix_roundtrip(options.tokens.size(), options.context_tokens,
                                    options.generate_tokens);
}

// New organizations overlay the resolved base; the base's qualification does
// not qualify the overlay. Manual/fallback modes must supply prerequisites.
inline void validate_resolved_q8_weight_projection_organization(const Options& options) {
    if (options.wave8_q8_gdn_output && !options.virtual_q8_gdn_output)
        throw std::invalid_argument("wave8 Q8 GDN output requires virtual Q8 GDN output");
    if (options.prefetch_q8_lm_head && !options.virtual_q8_lm_head)
        throw std::invalid_argument("prefetch Q8 LM head requires resolved virtual Q8 LM head");
    if (options.wave8_q8_lm_head && !options.prefetch_q8_lm_head)
        throw std::invalid_argument("wave8 Q8 LM head requires explicit prefetch Q8 LM head");
    if (options.wave8_q8_gdn_input && (!options.virtual_q8_gdn_input || !options.prefetch_q8_gdn_input))
        throw std::invalid_argument("wave8 Q8 GDN input requires resolved virtual and prefetch Q8 input");
}

inline void validate_resolved_hc_projection_next_tile(const Options& options) {
    if (!options.prefetch_hc_projection_next_tile) return;
    if (!options.parallel_hyper_mix || !options.staged_hyper_projections || !options.fused_staged_hyper_mix ||
        !options.typed_hyper_projection || !options.prefetch_typed_hyper_rows ||
        options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none)
        throw std::invalid_argument("HC next-tile prefetch requires resolved parallel/staged/fused/typed/row-prefetch eager execution");
}

inline void validate_resolved_q51_slot_parallel_down(const Options& options) {
    if (options.q51_slot_parallel_down &&
        (!options.grouped_exact_q51_down || !options.q4k_a8g32_gate_up ||
         options.execution.mode != strix::DecodeExecutionMode::eager ||
         options.execution.integer_head != strix::DecodeIntegerHead::none))
        throw std::invalid_argument("slot-parallel Q5_1 down requires resolved grouped eager A8 execution");
}

// Explicit per-backend helper cap overlays the resolved PLE choice; never
// selects the planned backend or disables another requested optimization.
inline void validate_resolved_device_queue_trace(const Options& options) {
    if (!options.device_queue_trace) return;
    if (!options.host_dispatch_telemetry || !options.deferred_moe_status ||
        options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none || !options.serving_prefix_files.empty() ||
        options.known_prefix_window || options.prompt_lookup || options.prefix_cache_roundtrip)
        throw std::invalid_argument("device queue trace requires host telemetry and eager D1 C1 without graph, integer, serving, known-prefix, lookup or cache roundtrip");
}

inline void validate_resolved_ple_cache(const Options& options) {
    if (!(options.ple_cache_rows_explicit || options.ple_cache_budget_explicit ||
          options.ple_cache_rows || options.ple_cache_budget_bytes)) return;
    if (!options.ple_cache_rows_explicit || !options.ple_cache_budget_explicit ||
        !options.ple_cache_rows || !options.ple_cache_budget_bytes)
        throw std::invalid_argument("PLE cache requires both positive explicit row and byte limits");
    if (!options.planned_ple_io)
        throw std::invalid_argument("PLE row cache requires resolved planned PLE I/O");
}

inline void validate_resolved_ple_cpu_helpers(const Options& options) {
    if (options.ple_cpu_helper_threads > 8U ||
        (options.ple_cpu_helper_threads_explicit && options.ple_cpu_helper_threads == 0U))
        throw std::invalid_argument("PLE CPU helper threads must be 1 through 8 when explicit");
    if (options.ple_cpu_helper_threads && !options.planned_ple_io)
        throw std::invalid_argument("PLE CPU helper threads require resolved planned PLE I/O");
}

inline void validate_resolved_requested_logprobs(const Options& options, std::uint64_t vocabulary) {
    if (options.logprob_token_ids.empty()) return;
    if (!options.generate_tokens || options.gpu_greedy_token || options.known_prefix_window || options.prompt_lookup ||
        !options.serving_prefix_files.empty() || options.prefix_cache_roundtrip ||
        !options.raw_recording_path.empty() || !options.reference_path.empty())
        throw std::invalid_argument("requested logprobs require serial full-output generation without scalar, window, lookup, serving, cache, RAW or reference modes");
    if (!vocabulary || vocabulary > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("requested logprobs require a uint32 vocabulary");
    if (options.logprob_token_ids.size() > 64U || options.context_tokens > options.position_limit() ||
        options.context_tokens > 1048576U / options.logprob_token_ids.size())
        throw std::invalid_argument("requested logprob receipt exceeds bounded row/value capacity");
    for (const auto id : options.logprob_token_ids)
        if (id >= vocabulary) throw std::invalid_argument("requested logprob token exceeds model vocabulary");
}

// Teacher-forced scoring runs on the serial eager route, or on the tiled known-prefix prefill with
// every row's head (all-rows output policy): complete T-row blocks are scored as they commit and
// the unpadded suffix rows serially.
[[nodiscard]] inline bool teacher_forced_tiled(const Options& options) noexcept {
    return options.teacher_forced_score && options.known_prefix_window && options.known_prefix_full_rows &&
        options.known_prefix_prefill_rows;
}

inline void validate_teacher_forced_score(const Options& options) {
    if (!options.teacher_logits_path.empty() && !options.teacher_forced_score)
        throw std::invalid_argument("teacher logits file requires teacher-forced score");
    if (options.teacher_logits_rows_supplied && options.teacher_logits_path.empty())
        throw std::invalid_argument("teacher logits rows require a teacher logits file");
    if (!options.teacher_forced_score) return;
    if ((options.known_prefix_window || options.known_prefix_prefill_rows || options.known_prefix_expert_union ||
         options.known_prefix_full_rows) &&
        (!teacher_forced_tiled(options) || options.known_prefix_output_policy != strix::KnownWindowOutputPolicy::all_rows))
        throw std::invalid_argument("teacher-forced score over a known prefix requires the tiled prefill "
            "(--known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows T) with the all-rows output policy");
    if (options.generate_tokens != 1 || options.tokens.size() < 2 || options.tokens.size() > options.position_limit() ||
        options.execution.mode != DecodeExecutionMode::eager || options.execution.integer_head != DecodeIntegerHead::none ||
        !options.logprob_token_ids.empty() || options.gpu_greedy_token || options.mtp.enabled || options.mtp.supplied ||
        options.prompt_lookup || !options.serving_prefix_files.empty() || options.prefix_cache_roundtrip ||
        !options.raw_recording_path.empty() || !options.validation_final_state_path.empty() ||
        !options.reference_path.empty() || options.moe_token_cost_policy)
        throw std::invalid_argument("teacher-forced score requires at least two teacher inputs and generate 1 in serial eager full-output diagnostic mode");
}

inline void validate_resolved_teacher_forced_score(const Options& options, std::uint64_t vocabulary) {
    validate_teacher_forced_score(options);
    if (!options.teacher_forced_score) return;
    if (!vocabulary || vocabulary > std::numeric_limits<std::uint32_t>::max() ||
        options.tokens.size() > options.context_tokens)
        throw std::invalid_argument("teacher-forced score vocabulary or context is invalid");
    for (const auto token : options.tokens)
        if (token >= vocabulary) throw std::invalid_argument("teacher input exceeds model vocabulary");
}

// MTP decode after the tiled known-prefix prefill of the prompt (calibration replay on the prompt head).
[[nodiscard]] inline bool mtp_tiled_prompt(const Options& o) noexcept {
    return o.mtp.enabled && o.known_prefix_window && o.known_prefix_full_rows && o.known_prefix_prefill_rows;
}
// Tile geometry is checked after the prompt resolver, which also handles implicit MTP bundles.
inline void validate_mtp_pair_handoff_request(const Options& o) {
    if (mtp_sampling(o.mtp) || o.mtp.sample_repeats != 1U || o.session_management_requested ||
        o.session_mtp_fixed || o.mtp.metadata_only || !o.mtp.golden_dump.empty() || !o.mtp.cohort.empty() ||
        o.tokens.empty())
        throw std::invalid_argument("pair handoff MTP requires one fresh greedy CLI request");
}
// One closed CLI prompt. Replayed, segmented and reusable owners keep their legacy layout/lifetime.
[[nodiscard]] inline bool mtp_single_prompt_cli(const Options& o) noexcept {
    return mtp_tiled_prompt(o) && !o.http_serve && o.mtp.cohort.empty() && o.mtp.copy_wide_rows.empty() &&
        o.mtp.sample_repeats == 1U && !o.session_management_requested && !o.session_mtp_fixed &&
        !o.rtx_state_import && !o.prefix_cache_roundtrip && !o.prefix_cache_host_bytes &&
        o.prefix_cache_dir.empty() && o.prefix_cache_then_prompts.empty() && !o.prompt_lookup &&
        !o.teacher_forced_score && o.execution.mode == DecodeExecutionMode::eager &&
        o.known_prefix_output_policy == KnownWindowOutputPolicy::terminal_row;
}
[[nodiscard]] inline bool mtp_prompt_phase_separation(const Options& o) noexcept {
    return o.mtp_cli_phase_retirement && mtp_single_prompt_cli(o) && o.rotary.mode()==RotaryMode::yarn &&
        !o.mtp.metadata_only && o.mtp.golden_dump.empty() && !o.tokens.empty() && o.tokens.size()%128U==0U;
}
[[nodiscard]] inline bool compact_prompt_memory(const Options& o) noexcept {
    return !o.http_serve && (!o.mtp.enabled || mtp_single_prompt_cli(o));
}
// A target-only HTTP experiment uses the same eager serial owner as the CLI.
// Confirm the binding against the loaded model before constructing that owner.
[[nodiscard]] inline bool serial_moe_http(const Options& o) noexcept {
    return o.http_serve && o.target_only_requested && o.moe_request.numeric() && !o.mtp.enabled;
}
// Resolve from the trained contract before planning. An explicit native k is a
// bypass, including when a drafter was discovered in the normal way. MTP's
// proposals retain their trained width. Only target rows inherit this plan.
inline void bind_moe_expansion(Options& o, const ModelContract& model) {
    auto& width = o.product_profile.moe_expansion;
    if (!o.moe_request.given()) {
        width = {};
        return;
    }
    width = strix::profile::moe_expansion::resolve(o.moe_request, model.name, "hip",
        model.num_experts_per_token, model.num_experts, model.norm_topk_probability);
    if (!width.active() && !serial_moe_http(o)) return;
    if (!width.bound)
        throw std::invalid_argument("--moe-topk target-only HTTP requires the Qwen4-35B-A3B HIP binding");
    if (!o.dflash_directory.empty() || o.prompt_lookup)
        throw std::invalid_argument("--moe-topk supports only native MTP or target-only generation");
    width.mtp = o.mtp.enabled;
    if (o.execution.mode != DecodeExecutionMode::eager || o.teacher_prompt_route ||
        o.prefill_numerical_profile || o.prefill_fast_components ||
        o.numerical_profile != DecodeNumericalProfile::exact_v5 || o.q4k_a8g32_gate_up || o.rotary.mode() != RotaryMode::native)
        throw std::invalid_argument("--moe-topk requires eager execution with native rotary and BF16 expert inputs");
    if (o.serving_concurrency != 1 || o.serving_tensor_cohort_rows != 1 || !o.serving_prefix_files.empty() ||
        o.deployment_spec || o.pair_form || o.pair_mode || !o.image_rows.empty() || !o.vision_projector.empty())
        throw std::invalid_argument("--moe-topk requires a single-device text target");
    if (o.rtx_state_import || !o.rtx_state_import_file.empty() || o.session_management_requested || o.session_options_requested ||
        !o.session_save.empty() || !o.session_load.empty() || !o.session_dir.empty() || o.prefix_cache_roundtrip ||
        o.prefix_cache_host_bytes || o.prefix_batch_cert || !o.prefix_cache_dir.empty() || o.prefix_cache_contract ||
        (o.supplied_options.contains("--prefix-cache") && o.prefix_cache) ||
        (o.supplied_options.contains("--session-cache") && o.session_cache) ||
        !o.reference_path.empty() || !o.raw_recording_path.empty() || o.print_cache_family)
        throw std::invalid_argument("--moe-topk excludes prefix and session caches, state import, capture and replay");
    if (o.print_model_graph || o.print_plan)
        throw std::invalid_argument("--moe-topk execution policy requires --print-effective-config for inspection");
    // Keep the untiled serial control unless the caller asked for windows.
    if (!o.mtp.enabled && !o.known_prefix_window) o.prompt_capability = false;
    o.prefix_cache = false;
    o.session_cache = false;
}
[[nodiscard]] inline bool http_prefill_pending(const Options& o) noexcept {
    return o.http_serve && !serial_moe_http(o) && !o.known_prefix_prefill_rows && !o.known_prefix_prefill_explicit &&
        !o.known_prefix_rows_explicit;
}
[[nodiscard]] inline std::uint32_t mtp_calibration_rows(const Options& o) noexcept {
    return o.mtp.calibration_rows ? o.mtp.calibration_rows : 8U;
}
// Deterministic fallback calibration tokens when --http-serve runs MTP without
// --prompt-ids or positional token IDs. All IDs stay in [1, 127] (ordinary ASCII
// tokens valid in every Qwen and test vocabulary, avoiding token 0 and high
// special IDs) with deterministic mixing so MoE routers see varied inputs.
[[nodiscard]] inline std::vector<std::uint32_t> default_http_mtp_calibration_tokens(
    std::uint32_t calibration_rows) {
    const std::size_t count = static_cast<std::size_t>(calibration_rows) + 1U;
    std::vector<std::uint32_t> ids;
    ids.reserve(count);
    constexpr std::uint64_t kSpan = 127U;
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        ids.push_back(static_cast<std::uint32_t>(1U + ((state >> 33U) % kSpan)));
    }
    return ids;
}

[[nodiscard]] inline bool prefix_state_cache_requested(const Options& o) noexcept {
    return o.prefix_cache_host_bytes || !o.prefix_cache_dir.empty() || o.prefix_cache_disk_bytes_explicit ||
        o.prefix_cache_every_explicit || (o.prefix_cache && !o.prefix_cache_then_prompts.empty());
}
[[nodiscard]] inline bool mtp_cli_cache_followups(const Options& o) noexcept {
    return !o.http_serve && o.mtp.enabled && !o.prefix_cache_then_prompts.empty();
}
[[nodiscard]] inline std::string_view cache_contract_miss_reason(const Options& o) {
    return o.cache_activation->prefix ? std::string_view("prefix-no-compatible-checkpoint")
                                      : std::string_view(o.cache_activation->reason);
}

// Persistent pooled index keys for eager serial decode (STRIX_QSA_DECODE_POOL, qpf2k::long_context_item_enabled policy):
// only where one process appends to one session state allocation. Excluded: graph mode, MTP (windows/rollback), HTTP
// serving, prompt lookup, prefix-cache roundtrip, the prefix state cache (resets and refills the same state allocation
// for follow-up prompts), serving prefixes, teacher scoring and hierarchical selection.
// Why the route is off (the policy suppression or the first excluded route), or null when it is on.
[[nodiscard]] inline const char* qsa_decode_pool_route_suppression(const Options& o, bool gsq) noexcept {
    if (const char* why = qpf2k::long_context_item_suppression("STRIX_QSA_DECODE_POOL", gsq)) return why;
    if (o.baseline) return "baseline";
    if (o.execution.mode == DecodeExecutionMode::graph) return "graph";
    if (o.mtp.enabled || o.mtp.supplied || !o.mtp.cohort.empty()) return "mtp";
    if (o.http_serve) return "http";
    if (o.prompt_lookup) return "prompt-lookup";
    if (o.prefix_cache_roundtrip) return "prefix-roundtrip";
    if (prefix_state_cache_requested(o)) return "prefix-state-cache";
    if (!o.serving_prefix_files.empty()) return "serving-prefix";
    if (o.teacher_forced_score) return "teacher";
    if (o.qsa_hierarchical_selection) return "hierarchical-selection";
    return nullptr;
}
[[nodiscard]] inline bool qsa_decode_pool_route(const Options& o, bool gsq) noexcept {
    return !qsa_decode_pool_route_suppression(o, gsq);
}
// One policy decision for admission and the launcher catalog; disabled routes retain the FP32 format.
[[nodiscard]] inline bool qsa_decode_pool_bf16(const Options& o, bool gsq = qpf2k::gsq_model) noexcept {
    return qsa_decode_pool_route(o, gsq) && qpf2k::long_context_item_enabled("STRIX_QSA_DECODE_POOL_BF16", gsq);
}
[[nodiscard]] inline std::uint64_t qsa_decode_pool_key_bytes(const Options& o, bool gsq = qpf2k::gsq_model) noexcept {
    return qsa_decode_pool_bf16(o, gsq) ? sizeof(std::uint16_t) : sizeof(float);
}
// Device bytes of that pool at the session context: one pooled key per complete block per QSA layer, plus the
// decode selection's 4-block maxima row (at least 16384 floats).
[[nodiscard]] inline std::uint64_t qsa_decode_pool_bytes(const Options& o, const ModelContract& model, bool gsq = qpf2k::gsq_model) noexcept {
    const auto blocks = o.context_tokens / model.indexer_compress_ratio;
    const auto groups = std::max<std::uint64_t>((blocks + 3U) / 4U, 16384U);
    return model.full_attention_layers * blocks * model.indexer_head_dim * qsa_decode_pool_key_bytes(o, gsq) + groups * sizeof(float);
}

// Separate admission from the append-only serial route. All consumers of this route
// borrow one request owner; wide/cohort/graph and explicit FP32 remain historical.
[[nodiscard]] inline const char* qsa_mtp_pool_decline(const Options& o,bool gsq=false) noexcept {
    if (!o.mtp.enabled) return "not-mtp";
    if (o.yarn_mtp_pool_off) return "disabled";
    if (!qpf2k::long_context_item_enabled("STRIX_QSA_MTP_POOL",gsq) || o.baseline) return "disabled";
    const bool qualified_rotary=o.rotary.mode()!=RotaryMode::yarn ||
        (o.rotary.factor()==2U && o.context_tokens<=524288U) || (o.rotary.factor()==4U && o.context_tokens<=1048576U);
    const bool qualified_cli=!o.http_serve && o.session_load.empty() && o.session_save.empty() &&
        !o.session_live_control && o.session_then_prompt.empty() && !o.session_mtp_fixed &&
        !o.session_management_requested && !o.prefix_cache_host_bytes && o.prefix_cache_dir.empty() &&
        o.prefix_cache_then_prompts.empty() && o.serving_prefix_files.empty() && !o.rtx_state_import && !o.prefix_cache_roundtrip &&
        o.mtp.sample_repeats==1U && qualified_rotary;
    // HTTP serving, the single runner and every batch slot alike: each request owner holds its own service (one
    // per slot, charged per slot in the capacity fit), every admitted request starts a fresh epoch (batch
    // admission and cancellation included), the in-memory prefix-cache restore hook invalidates both domains and
    // the cohort cycle of concurrent slots scores each member from its own owner. Sessions, nested scheduling,
    // disk prefix restore and state import keep the explicit opt-in. YaRN HTTP (single route only) takes the
    // CLI's factor band, so the same request resolves the same pool route on both; YaRN batch slots keep the opt-in.
    // The CLI --prefix-cache-then-prompt turn loop (MTP) is that same per-request runner: it resolves the HTTP single
    // route's pool. Its turns share one in-memory store (the restore hook invalidates the pool); disk restore stays opt-in.
    const bool then_turn_loop=!o.http_serve && !o.prefix_cache_then_prompts.empty();
    const bool qualified_http=(o.http_serve || then_turn_loop) && !o.session_live_control &&
        o.session_load.empty() && o.session_save.empty() && o.session_then_prompt.empty() && !o.session_mtp_fixed &&
        !o.session_management_requested && o.prefix_cache_dir.empty() &&
        o.serving_prefix_files.empty() && !o.rtx_state_import && !o.prefix_cache_roundtrip &&
        o.mtp.sample_repeats==1U && (o.http_batch ? o.rotary.mode()!=RotaryMode::yarn : qualified_rotary);
    const char* explicit_on=::strix::levers::raw("STRIX_QSA_MTP_POOL");
    if (!qualified_cli && !qualified_http && !o.qsa_mtp_pool_explicit_opt_in &&
        !(explicit_on && std::string_view(explicit_on)=="1"))
        return "unqualified-route-requires-STRIX_QSA_MTP_POOL=1";
    if (!qpf2k::long_context_item_enabled("STRIX_QSA_DECODE_POOL_BF16",gsq)) return "bf16-disabled";
    if (o.execution.mode==DecodeExecutionMode::graph || o.qsa_hierarchical_selection) return "unsupported-control";
    // Wide copy cycles compose: their tiled owner never leases the pool (committed_pool is bound only on non-prefill
    // owners), the next verify window leases certified at the new frontier and the lazy build refills the gap from
    // the tiled rows' raw bytes; an abandoned cycle leaves only non-committed blocks behind. The CLI cohort keeps the
    // decline (its planner charges one pool for every member).
    if (!o.mtp.cohort.empty()) return "unconverted-writer-span";
    if (o.rotary.mode()==RotaryMode::yarn &&
        (!o.context_tokens || o.context_tokens>o.rotary.effective_max() ||
         o.rotary.factor()!=(o.context_tokens<=524288U?2U:4U))) return "unqualified-rotary";
    if (!o.mtp.window_rows || o.mtp.window_rows>8 || !o.mtp.window_qsa_rows || o.mtp.candidate_depth>8 ||
        o.mtp.metadata_only || !o.mtp.golden_dump.empty()) return "unconverted-route";
    return nullptr;
}
[[nodiscard]] inline bool qsa_mtp_pool_route(const Options& o,bool gsq=false) noexcept {
    return qsa_mtp_pool_decline(o,gsq)==nullptr;
}
// Window-cost table key (hip_decode_token_main.cpp -> mtp_cost_table_configuration): false for an option (name before
// any '=') that does not change what the table persists, the wall of an ordinary 1/2/4/8-row verify window. Prompts,
// per-run outputs and HTTP front-end settings; and the drafting sources: --mtp-ngram-draft changes which candidates fill
// a window, not its cost, and the wide copy cycles of --mtp-copy-wide-rows never sample a window cost
// (skip_cycle_sample) while the owners' compiled plans stay keyed by their kernel-plan / execution identities. Keyed
// apart, the opt-in wide route read its own younger table (8K served prose 34.8 vs 37.3 tok/s, then equal).
[[nodiscard]] inline bool cost_table_key_option(std::string_view name) noexcept {
    static constexpr std::string_view skip[]{"--prompt-ids", "--seqs-file", "--json", "--qual-dump", "--session-dump",
        "--state-out", "--logprob-token", "--chat-logits", "--http-api-key-file", "--http-bind", "--http-model-id",
        "--http-max-connections", "--http-max-queue", "--http-sse-keepalive", "--http-sse-progress-interval",
        "--http-stream-receipts", "--mtp-ngram-draft", "--mtp-copy-wide-rows", "--image-rows", "--vision",
        "--block-drafter-file"};
    for (const auto s : skip) if (s == name) return false;
    return true;
}
[[nodiscard]] inline std::uint64_t qsa_mtp_pool_bytes(const Options& o,const ModelContract& model,bool gsq=false) {
    // Any model whose QSA layers fit the service's target roles (Qwen3.8: 12, Qwen4: 10) with the compiled indexer geometry.
    if (!qsa_mtp_pool_route(o,gsq) || !mtp_qsa_pool_target_layers_admitted(model.full_attention_layers) ||
        model.indexer_head_dim!=128 ||
        model.indexer_n_heads!=4 || model.indexer_compress_ratio!=4) return 0;
    return mtp_qsa_pool_plan(o.context_tokens).reserved_bytes;
}

// The prefix state cache restores and captures whole tiled blocks: it runs only on the tiled
// known-prefix prefill (full rows, a terminal head for generation) of an ordinary request.
inline void validate_prefix_state_cache(const Options& o) {
    // Contract mode validates the optional owner after the cold route is resolved.
    // MTP follow-ups run on the CLI single-request route through the HTTP single runner's per-request path
    // (also as the OFF control, which keeps the same turns without a store).
    if (!o.prefix_cache_then_prompts.empty() && o.mtp.enabled &&
        (o.http_serve || !o.mtp.cohort.empty() || o.session_management_requested || o.session_mtp_fixed))
        throw std::invalid_argument("MTP --prefix-cache-then-prompt runs on the CLI single-request route only");
    if (o.prefix_cache_then_prompts.size() > 64U)
        throw std::invalid_argument("at most 64 --prefix-cache-then-prompt requests");
    if ((o.prefix_cache_contract && o.prefix_cache_then_prompts.empty()) || !prefix_state_cache_requested(o)) return;
    if (!o.prefix_cache_host_bytes && !o.prefix_cache_contract && (o.prefix_cache || !mtp_cli_cache_followups(o)))
        throw std::invalid_argument("prefix state cache options require a positive --prefix-cache-host-bytes");
    if (!o.known_prefix_window || !o.known_prefix_full_rows || !o.known_prefix_prefill_rows)
        throw std::invalid_argument("prefix state cache requires the tiled known-prefix prefill "
            "(--known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows T)");
    if (!o.generate_tokens || o.known_prefix_output_policy == strix::KnownWindowOutputPolicy::state_only ||
        o.teacher_forced_score || ((o.mtp.enabled || o.mtp.supplied) && !mtp_tiled_prompt(o)) || o.prompt_lookup || o.prefix_cache_roundtrip ||
        !o.serving_prefix_files.empty() || !o.raw_recording_path.empty() || !o.validation_final_state_path.empty() ||
        !o.reference_path.empty() || !o.logprob_token_ids.empty() || o.gpu_greedy_token)
        throw std::invalid_argument("prefix state cache requires a generating tiled request without teacher forcing, MTP, "
            "lookup, serving, recording, reference, logprob or scalar-output modes");
    if (o.prefix_cache_disk_bytes_explicit && o.prefix_cache_dir.empty())
        throw std::invalid_argument("--prefix-cache-disk-bytes requires --prefix-cache-dir");
    if (o.prefix_cache_block_rows && ((!o.prefix_cache_host_bytes && !o.prefix_cache_contract) || o.prefix_cache_block_rows % 8U ||
        o.known_prefix_prefill_rows % o.prefix_cache_block_rows))
        throw std::invalid_argument("--prefix-cache-block-rows needs the prefix cache and a multiple of 8 dividing --known-prefix-prefill-rows");
    const std::uint64_t cache_unit = o.prefix_cache_block_rows ? o.prefix_cache_block_rows : o.known_prefix_prefill_rows;
    if (o.prefix_cache_every_explicit && (!o.prefix_cache_every || o.prefix_cache_every % cache_unit))
        throw std::invalid_argument("--prefix-cache-every must be a positive multiple of --known-prefix-prefill-rows (or of --prefix-cache-block-rows)");
}

inline constexpr const char* release_manifest_mode_error =
    "--release-manifest requires --http-serve without cohort, sample-repeat, "
    "file-backed multi-input modes or offline compile provenance";

// Reject before parsing any file-backed cohort tokens, regardless of option order.
inline void validate_release_manifest_arguments(int argc, char** argv) {
    bool release = false, http = false, extra = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view argument = argv[i];
        const auto name = argument.substr(0, argument.find('='));
        release = release || name == "--release-manifest";
        http = http || name == "--http-serve";
        for (const auto* option : {"--mtp-cohort-request", "--mtp-cohort-mode", "--mtp-sample-repeats",
             "--serve-prefix-u32le", "--prefix-cache-then-prompt", "--offline-compile-provenance"})
            extra = extra || name == option;
    }
    if (release && (!http || extra)) throw std::invalid_argument(release_manifest_mode_error);
}

// Release binding supports one HTTP startup calibration, not file-backed request collections.
inline void validate_release_manifest(const Options& o) {
    if (o.release_manifest.empty()) return;
    if (!o.http_serve || !o.mtp.cohort.empty() || !o.mtp.cohort_mode.empty() ||
        o.mtp.sample_repeats != 1 || o.supplied_options.contains("--mtp-sample-repeats") ||
        !o.serving_prefix_files.empty() || !o.prefix_cache_then_prompts.empty() ||
        !o.offline_compile_provenance_path.empty())
        throw std::invalid_argument(release_manifest_mode_error);
}

// Why the shared speculation default did not select MTP for the command being parsed ("" when it did): the
// batched HTTP route names it, because the missing windows/draft chain it reports are the MTP bundle's options.
inline std::string& speculation_default_note() { thread_local std::string note; return note; }
// Resolve compatibility before route-dependent validation. A cap never enables missing prerequisites.
inline std::string http_batch_incompatibility(const Options& o) {
    if (o.rtx_state_import && !o.http_batch_explicit) return "state import batch needs an explicit slot cap";
    if (!o.mtp.window_prefix || !o.mtp.draft_chain ||
        o.mtp.window_rows_set != std::vector<std::uint32_t>{2U, 4U, 8U})
        return "missing prefix windows, draft chain or rows 2,4,8";
    return {};
}
[[nodiscard]] inline bool resident_pair_requested(const Options& o) {
    return o.pair_form && deploy::resident::split_state(*o.pair_form);
}

[[nodiscard]] inline bool resident_layer_pair(const Options& o) {
    return o.pair_form == deploy::resident::Form::layer_pair_serve;
}

// --pair-mode=disaggregate on the HTTP server: rank 0 serves and decodes, both ranks prefill an admitted prompt and
// rank 1 hands its state over (strix/pair/disaggregate_serve.hpp). It shares the resident layer pair's serving envelope.
[[nodiscard]] inline bool disaggregate_http_requested(const Options& o) {
    return o.http_serve && o.pair_mode == pair::StartupMode::disaggregate;
}

// The serial target-only pair HTTP executors: one fresh greedy request at a time, rank 0 owns the listener.
[[nodiscard]] inline bool serial_pair_http(const Options& o) {
    return resident_pair_requested(o) || disaggregate_http_requested(o);
}

// Populate deterministic startup calibration tokens (and a minimal positive
// startup budget if --generate was omitted) when --http-serve runs MTP without
// explicit --prompt-ids or positional token IDs. Explicit tokens are untouched.
inline void apply_http_mtp_auto_calibration(Options& options) {
    if (!options.http_serve || !options.mtp.enabled || serial_pair_http(options) || serial_moe_http(options) ||
        options.print_model_graph || options.print_plan || !options.reference_path.empty() ||
        !options.serving_prefix_files.empty())
        return;
    if (options.tokens.empty()) {
        options.tokens = default_http_mtp_calibration_tokens(mtp_calibration_rows(options));
        options.http_auto_calibration = true;
    }
    if (options.generate_tokens == 0U) options.generate_tokens = 1U;
}

// Why the HTTP disaggregate executor cannot serve this launch ("" when it can). The pair-mode decision carries it as
// the refusal of an explicit --pair-mode=disaggregate, in inspection and on both live ranks.
[[nodiscard]] inline std::string disaggregate_executor_refusal(const Options& o) {
    using pair::disaggregate::Requirement;
    const Requirement requirements[] = {
        {o.http_serve, "the handoff executor serves HTTP (--http-serve); one CLI prompt uses the pair prefill launch "
                       "(STRIX_QWEN_PF_PIPE=1 STRIX_QWEN_PF_PIPE_DECODE=1)"},
        {!o.mtp.enabled && !o.mtp.supplied, "HTTP disaggregate decodes target-only; pass --no-mtp"},
        {o.http_batch == 0U && o.http_batch_cap <= 1U && !o.http_build_slots_at_admission,
         "HTTP disaggregate serves one request at a time; pass --http-batch 0"},
        {o.known_prefix_prefill_rows != 0U && o.known_prefix_window && o.known_prefix_full_rows &&
             o.known_prefix_output_policy != strix::KnownWindowOutputPolicy::state_only,
         "HTTP disaggregate needs a tiled prefill plan with terminal logits "
         "(--known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows T)"},
        {o.execution.mode == strix::DecodeExecutionMode::eager && o.execution.integer_head == strix::DecodeIntegerHead::none,
         "HTTP disaggregate runs the eager target route (no graph or integer head)"},
        {o.rotary.mode() == strix::RotaryMode::native, "HTTP disaggregate runs native rotary (no YaRN)"},
        {!o.session_options_requested && !o.rtx_state_import && !o.prompt_lookup && o.image_rows.empty(),
         "HTTP disaggregate serves fresh text prompts (no sessions, state import, prompt lookup or vision)"},
        {!o.supplied_options.contains("--prefix-cache-host-bytes") && !o.prefix_cache_roundtrip,
         "HTTP disaggregate has no prefix-cache owner; clear --prefix-cache-host-bytes"},
    };
    return pair::disaggregate::executor_refusal(requirements);
}

inline void resolve_http_route(Options& o) {
    if (!o.http_serve) return;
    if (serial_pair_http(o)) {
        const std::string form = resident_pair_requested(o) ? "layer-pair-serve" : "--pair-mode=disaggregate";
        if (o.http_batch_cap > 1 || o.http_build_slots_at_admission)
            throw std::invalid_argument(form + " supports one HTTP slot");
        if (o.http_sampling && *o.http_sampling != "greedy" && *o.http_sampling != "reject")
            throw std::invalid_argument(form + " serves greedy requests");
        o.http_batch = 0;
        o.http_slot_reason = resident_pair_requested(o) ? "resident pair C1" : "disaggregate pair C1";
        o.http_sampling_policy = o.http_sampling == "greedy" ? "greedy" : "reject";
        o.http_constraints = o.http_thinking_budget = o.http_logprobs = o.http_logit_transforms = false;
        return;
    }
    o.http_slot_reason = http_batch_incompatibility(o);
    if (serial_moe_http(o)) {
        if (o.http_batch_cap || o.http_build_slots_at_admission)
            throw std::invalid_argument("--moe-topk target-only serving requires one serial request (--http-batch 0)");
        o.http_batch = 0;
        o.http_slot_reason = "serial MoE target";
        o.http_selection_mtp = false;
    } else if (o.http_batch_explicit && !o.http_batch_cap) {
        o.http_batch = 0;
        o.http_slot_reason = "explicit single route";
    } else if (!o.http_slot_reason.empty()) {
        if (o.http_batch_explicit) {
            const auto& note = speculation_default_note();
            throw std::invalid_argument("--http-batch: " + o.http_slot_reason +
                (note.empty() || o.mtp.enabled ? std::string{} : " (the MTP default was not selected: " + note +
                 "; the served command needs the drafter beside the model and a calibration prompt of at least 17 ids)"));
        }
        o.http_batch = 0;
    } else {
        o.http_batch = o.http_batch_cap ? o.http_batch_cap : 1U;
        o.http_slot_reason = "capacity pending measured startup";
    }
    if (o.http_sampling == "greedy") o.http_sampling_policy = "greedy";
    else if ((!o.http_sampling || o.http_sampling == "sample") &&
             !o.session_live_control && !o.session_management_requested && !o.rtx_state_import &&
             o.rotary.mode() != RotaryMode::yarn)
        o.http_sampling_policy = "sample";
    else o.http_sampling_policy = "reject";
}

// Whether the HTTP route is KNOWN to be the single-request runner from the parsed options alone, before drafter
// discovery and the memory fit: resolve_http_route sets http_batch = 0 (resident pair, --http-batch 0 in any numeric
// spelling, state import without a slot cap) or admit_http_batch_slots returns 0 at every capacity (live session
// control). This lets the synthesized bundle use the correct window policy before the fit.
[[nodiscard]] inline bool http_route_known_single(const Options& o) noexcept {
    return o.http_serve && (serial_pair_http(o) || serial_moe_http(o) || (o.http_batch_explicit && !o.http_batch_cap) ||
                            (o.rtx_state_import && !o.http_batch_explicit) || o.session_live_control);
}

// The server-level request contract of an HTTP worker: the switches that decide, for one identical request, which
// tokens it returns or whether it is refused (sampling policy and acceptance, default max tokens, constrained output,
// selection routes, thinking budget, logit transforms, logprobs). Appended to the published execution identity, so
// a replica router admits only workers that would answer the same request the same way. Call after admission
// (http_sampling_policy is final there).
[[nodiscard]] inline std::string http_request_contract(const Options& o) {
    unsigned flags = 0;
    unsigned bit = 0;
    for (const bool on : {o.http_constraints, o.http_selection_mtp, o.http_selection_fast, o.http_logprobs,
                          o.http_logit_transforms, o.http_thinking_budget, o.http_anthropic_thinking_budget_enforce})
        flags |= (on ? 1U : 0U) << bit++;
    return "req-" + std::string(o.http_sampling_policy) + "-a" +
        std::to_string(static_cast<unsigned>(o.mtp.sampler_options.acceptance)) + "-m" +
        std::to_string(o.http_default_max_tokens) + "-f" + std::to_string(flags) +
        // the context a request must fit and its output is clamped to (ApiService max_tokens): workers that differ here
        // answer the same request differently (cx-pairrev3 HIGH 3)
        "-c" + std::to_string(o.context_tokens) + "-" + o.http_model_id;
}

// Whether the resolved target head has the multi-row greedy form the window verifier attaches (hip_mtp_window_verifier.hip:
// the virtual Q8 LM head, with row prefetch on the server). A K-quant head (UD's Q6_K) has none.
[[nodiscard]] inline bool mtp_window_multi_row_head(const Options& o) noexcept {
    return o.virtual_q8_lm_head && (!o.http_serve || o.prefetch_q8_lm_head);
}
// Whether the batched HTTP runners may verify on this head (spec::mtp_cohort_verify_admitted, the predicate the window
// verifier applies before the cohort executes). Resolved after the model capability, before listen.
[[nodiscard]] inline bool http_cohort_verify_admitted(const Options& o) {
    return strix::spec::mtp_cohort_verify_admitted(
        strix::spec::mtp_greedy_rows_mode(strix::envcfg::text("STRIX_MTP_GREEDY_ROWS")), mtp_window_multi_row_head(o));
}
// Admission chooses the runner. Both native runners can sample an ordinary request. A head the cohort verify cannot
// serve keeps the single runner (automatic capacity) or refuses an explicit slot cap, naming the capability, before listen.
[[nodiscard]] inline std::uint32_t admit_http_batch_slots(Options& o, std::uint32_t capacity, bool deployment_planned) {
    bool cohort = capacity && o.http_batch && !o.session_live_control &&
        (capacity > 1U || ((o.http_batch_explicit || deployment_planned) && o.http_batch_cap == 1U));
    if (cohort && o.mtp.enabled && !http_cohort_verify_admitted(o)) {
        if (o.http_batch_explicit)
            throw std::invalid_argument("--http-batch: " + std::string(strix::spec::mtp_cohort_verify_decline) +
                                        " (use --http-batch 0)");
        cohort = false;
        o.http_slot_reason = std::string(strix::spec::mtp_cohort_verify_decline);
    }
    if (!cohort && o.http_build_slots_at_admission)
        throw std::runtime_error("--http-slot-build admission requires a cohort; measured capacity selects the single route");
    return cohort ? capacity : 0U;
}

// The HTTP cohort's sampler of one request: the job's resolved sampling (null at temperature 0, error set when the
// policy is refused) with the startup acceptance rule, the same TokenSampler the command line builds (make_mtp_sampler).
[[nodiscard]] inline std::shared_ptr<TokenSampler> make_http_mtp_sampler(const serve::SamplingParameters& s, std::string& error,
                                                                         const Options& o) {
    return serve::make_job_sampler(s, error, o.mtp.sampler_options);
}

// The command line's sampling settings as one request's sampling fields (the seed is the CLI seed, every turn).
[[nodiscard]] inline serve::SamplingParameters mtp_cli_sampling_parameters(const MtpCliOptions& m) noexcept {
    serve::SamplingParameters s;
    s.temperature = m.sample_temperature; s.top_p = m.sample_top_p; s.top_k = m.sample_top_k;
    s.min_p = m.sample_min_p; s.seed = m.sample_seed; s.seeded = true;
    return s;
}

// One turn of the CLI --prefix-cache-then-prompt loop: its own request sampler through the HTTP single runner's
// constructor (make_http_mtp_sampler), null at temperature 0. Never shared between turns.
[[nodiscard]] inline std::shared_ptr<TokenSampler> make_cli_turn_sampler(const Options& o, std::string& error) {
    return make_http_mtp_sampler(mtp_cli_sampling_parameters(o.mtp), error, o);
}

// --serve-route auto (the default): batched HTTP serving runs the cohort route (same ids as the private route for
// greedy, sampled - coupled acceptance, per seed - and selection requests; qflash_fix4 t21c/t22/t23 on Qwen Flash) unless
// the deployment needs what only the private route serves: live session control or session management routes,
// slots built at admission. Per-request copy_rows / window_rows are refused on the cohort route (--serve-route private
// keeps them). --serve-route private|cohort pins the route.
[[nodiscard]] inline bool serve_route_cohort(const Options& o) noexcept {
    if (o.serve_route == "cohort") return true;
    if (o.serve_route != "auto") return false;
    // --vision: auto keeps image requests on the private batch route (per-slot image scopes, MtpBatchRunner);
    // --serve-route cohort serves them too (per-lane scopes, HipMtpCohortBackend).
    return o.http_serve && o.http_batch && !o.session_live_control && !o.session_management_requested &&
           !o.http_build_slots_at_admission && o.vision_projector.empty();
}

// HTTP serving runs the tiled MTP route after one calibration replay.
inline void validate_http_serve(const Options& o, bool defer_prefill = false) {
    if (o.http_build_slots_at_admission && (!o.http_serve || !o.http_batch))
        throw std::invalid_argument("--http-slot-build admission requires batched HTTP serving");
    if (o.serve_route == "cohort" && (!o.http_serve || !o.http_batch || o.session_live_control))
        throw std::invalid_argument("--serve-route cohort requires batched HTTP serving without live session control");
    if (o.rtx_state_import && o.rtx_state_import_file.empty() && !o.http_serve)
        throw std::invalid_argument("--rtx-state-import requires --http-serve (the tiled MTP prompt)");
    if (!o.rtx_prefill_url.empty()) {
        if (!o.http_serve) throw std::invalid_argument("--rtx-prefill requires --http-serve");
        if (!o.rtx_prefill_url.starts_with("http://") || o.rtx_prefill_url.size() <= 7U)
            throw std::invalid_argument("--rtx-prefill URL must start with http://");
        if (!o.rtx_prefill_handoff.empty() && (!o.rtx_prefill_handoff.starts_with("http://") || o.rtx_prefill_handoff.size() <= 7U))
            throw std::invalid_argument("--rtx-prefill-handoff URL must start with http://");
        if (!o.rtx_prefill_min_tokens)
            throw std::invalid_argument("--rtx-prefill-min-tokens must be positive");
    }
    if (!o.rtx_state_import_file.empty()) {
        for (const auto& flag : o.supplied_options)
            if (flag.starts_with("--http-") || flag == "--rtx-state-import")
                throw std::invalid_argument("--rtx-state-import-file refuses HTTP-only features");
        if (o.http_serve || o.http_batch || o.session_options_requested || o.prompt_lookup ||
            o.prefix_cache_roundtrip || prefix_state_cache_requested(o) || !o.serving_prefix_files.empty() ||
            o.teacher_forced_score || o.execution.mode != DecodeExecutionMode::eager)
            throw std::invalid_argument("--rtx-state-import-file requires a fresh single-request eager CLI route");
    }
    if (o.rtx_state_import_decode_threads > 64U) throw std::invalid_argument("--rtx-state-import-decode-threads is 0..64");
    if (!o.http_serve) return;
    const char* pair = ::strix::levers::raw("STRIX_QWEN_PF_PIPE");
    if ((pair && std::string_view(pair) == "1") ||
        (o.deployment_spec && deploy::staged_topology(o.deployment_spec->topology)))
        throw std::invalid_argument("Qwen pipeline is a CLI prefill/handoff route; HTTP pipeline is unavailable");
    if (!serial_pair_http(o) && !serial_moe_http(o) && ((!defer_prefill && !mtp_tiled_prompt(o)) || !o.mtp.enabled || !o.mtp.golden_dump.empty() || o.mtp.metadata_only))
        throw std::invalid_argument("--http-serve requires the tiled MTP route (--mtp with a calibration golden, "
            "--known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows T)");
    if (o.http_port > 65535U || o.http_bind.empty() || o.http_model_id.empty() || !o.http_default_max_tokens ||
        !std::isfinite(o.http_sse_progress_interval) || o.http_sse_progress_interval < 0.0 ||
        !std::isfinite(o.http_sse_keepalive) || o.http_sse_keepalive < 0.0 || !o.http_max_queue || !o.http_max_connections ||
        (o.http_sampling && *o.http_sampling != "greedy" && *o.http_sampling != "reject" && *o.http_sampling != "sample"))
        throw std::invalid_argument("--http-* values: port <= 65535, non-empty bind/model id, positive limits, batch cap or 0, "
            "sampling greedy|reject|sample, keepalive/progress seconds >= 0");
    if (o.http_sampling == "sample" && o.http_sampling_policy != "sample")
        throw std::invalid_argument("--http-sampling sample is unavailable with live sessions, state import or YaRN");
    if (o.http_batch && (!o.mtp.window_prefix || !o.mtp.draft_chain || o.mtp.window_rows_set != std::vector<std::uint32_t>{2U, 4U, 8U}))
        throw std::invalid_argument("--http-batch requires prefix windows over the row set 2,4,8 and the draft chain");
}

// Default tail blocks of the tiled prefill (D-056). Without them, a prompt shorter than T, or the remainder after the
// last complete T-row block, runs as serial rows (a 1K prompt with T = 2048: about 45 s instead of about 1.5 s). The
// sizes below T are used, largest first; fewer than 16 remaining rows stay serial. A tail block runs the tiled
// prefill arithmetic of a T-row block over fewer rows. `--known-prefix-tail-rows LIST` replaces the set and
// `--known-prefix-tail-rows none` keeps the remainder serial.
inline constexpr std::array<std::uint32_t, 4> default_known_prefill_tail_rows{1024U, 256U, 64U, 16U};
// The resolved prompt route decides the served wide copy default (apply_mtp_copy_wide_default): when the route has no
// tiled tail block of a default size (explicit tails, a 2048-row fallback tile, an untiled prompt) or runs the baseline,
// the default is withdrawn entirely and the command runs exactly as without it; it never turns into a startup error.
// Explicit --mtp-copy-wide-rows keeps its own validation. Not decided while the HTTP prefill is still pending.
// The wide copy cycle is a decode-time accelerator of a live request: a calibration golden dump (one prompt, no
// request) never runs it, and validate_mtp_cli refuses --mtp-copy-wide-rows together with a golden dump. A server's
// first start generates the missing golden through such a dump of its own options, so the dump copy drops the cycle.
inline void withdraw_mtp_copy_wide(Options& options, const char* reason) {
    auto& m = options.mtp;
    m.copy_wide_rows.clear();
    m.ngram_context = m.ngram_copy_edit = m.ngram_wide_only = false;
    m.copy_wide_auto = m.copy_wide_default = false;
    m.copy_wide_reason = reason;
}
inline void settle_mtp_copy_wide_default(Options& options) {
    auto& m = options.mtp;
    if (!m.copy_wide_default || http_prefill_pending(options)) return;
    const auto& tails = options.known_prefix_tail_rows;
    const bool kept = !options.baseline && mtp_tiled_prompt(options) &&
        std::all_of(m.copy_wide_rows.begin(), m.copy_wide_rows.end(),
            [&](std::uint32_t rows) { return std::find(tails.begin(), tails.end(), rows) != tails.end(); });
    if (kept) return;
    withdraw_mtp_copy_wide(options, "served default withdrawn: the resolved prompt route has no tiled tail block of the wide size");
}
inline void apply_default_known_prefill_tail_rows(Options& options, const char* schedule) {
    if (!options.known_prefix_tail_rows.empty() || options.known_prefix_tail_rows_off || !options.known_prefix_window ||
        (!options.known_prefix_prefill_explicit && !options.automatic_prefill) || !options.known_prefix_full_rows ||
        (options.teacher_forced_score && !options.teacher_prompt_route) ||
        options.known_prefix_output_policy == strix::KnownWindowOutputPolicy::state_only)
        return;
    for (const auto rows : default_known_prefill_tail_rows)
        if (rows < options.known_prefix_prefill_rows) options.known_prefix_tail_rows.push_back(rows);
    // STRIX_QPF2K_SCHED bit 8 (lazy tail owners): a single CLI request whose prompt is known here keeps only the default
    // tail sizes its block ladder uses (each tail owner holds its own arena: up to 1.36 GB + 47.6 MB of plan metadata at
    // T = 8192). The ladder (T blocks, then the largest tail that fits, then < 16 serial rows; with bit 4 balanced blocks
    // and no tails) is the same on the pf cursor and the tiled MTP prompt. Not with anything that can start the prompt
    // elsewhere or run other prompts (serving, cohorts, prefix caches / imports, wide copy cycles, lookup).
    if (const char* v = (schedule ? schedule : ::strix::qpf2k::raw("STRIX_QPF2K_SCHED")); !strix::qpf2k::suppressed(strix::qpf2k::Item::sched) && v && (std::strtoul(v, nullptr, 0) & 8UL) != 0UL &&
        !options.tokens.empty() && !options.session_options_requested && options.session_save.empty() && options.session_load.empty() &&
        options.session_then_prompt.empty() && options.session_logits.empty() && !options.session_live_control &&
        !options.session_validate_only && !options.session_first_generate &&
        !options.http_serve && options.mtp.cohort.empty() && options.serving_prefix_files.empty() &&
        options.mtp.copy_wide_rows.empty() && !options.prefix_cache_roundtrip && !options.prefix_cache_host_bytes &&
        options.prefix_cache_dir.empty() && !options.prefix_cache_block_rows && options.prefix_cache_then_prompts.empty() &&
        !options.rtx_state_import && !options.prompt_lookup && !::strix::levers::raw("STRIX_RTX_EXPORT_STATE") && !::strix::levers::raw("STRIX_MTP_TILED_START") && !::strix::levers::raw("STRIX_MTP_WIDE_COST")) {
        // Balanced blocks (bit 16) and merged tails (bit 4) apply only where both drivers apply them: terminal-row
        // output, no all-rows heads (the defaults path already excludes teacher forcing and state-only).
        const auto bits = std::strtoul(v, nullptr, 0);
        const bool terminal = options.teacher_prompt_route ||
            options.known_prefix_output_policy == strix::KnownWindowOutputPolicy::terminal_row;
        const bool balanced = (bits & 16UL) != 0UL && terminal &&
            strix::known_prefill_balanced_eligible(options.tokens.size(), options.known_prefix_prefill_rows,
                options.known_prefix_tail_rows);
        // The drivers decide the plan from the configured ladder, not from the pruned owner list.
        options.known_prefix_ladder_tail_rows = options.known_prefix_tail_rows;
        // The tiled MTP prompt sizes its capture slots by the smallest tail size (the serial remainder bound):
        // keep the bound of the full default list whatever is pruned.
        options.known_prefix_tail_capture_rows = options.known_prefix_tail_rows.empty() ? 0U : options.known_prefix_tail_rows.back();
        const std::uint64_t t = options.known_prefix_prefill_rows;
        // Balanced: the ladder's units off the 128-row grid run the last m mod 128 rows; otherwise the ladder after the T
        // blocks, without the units bit 4 merges into the T owner.
        const std::uint64_t left = balanced ? options.tokens.size() % strix::known_prefill_balanced_granule : options.tokens.size() % t;
        // Bit 256 (prompt packet): every unit the ladder uses after the T blocks runs in the T owner's one partial block.
        // Only when the drivers will run it (the admitted READY option): an explicit bit with the option off must not
        // prune tail owners the ladder still needs. The default-on packet keeps these owners (memory only).
        const bool packet = !balanced && (bits & strix::known_prefill_sched_packet_bit) != 0UL && terminal &&
            strix::prompt_packet_admitted(numerical_profile_pair(options).fast_components,
                effective_prefill_option_mask(options));
        const bool merged = !balanced && ((bits & 4UL) != 0UL || packet) && terminal;
        std::vector<std::uint32_t> used;
        std::uint64_t m = left;
        for (const auto rows : options.known_prefix_tail_rows)
            if (m >= rows) {
                if (!merged || !strix::known_prefill_tail_absorbed(left, t, options.known_prefix_tail_rows, rows, packet)) used.push_back(rows);
                m %= rows;
            }
        options.known_prefix_tail_rows = used;
        if (used.empty()) options.known_prefix_tail_rows_off = true;
        return;
    }
    // --mtp-copy-wide-rows: each wide size runs on a tail owner of exactly that many rows (descending order kept).
    auto& tails = options.known_prefix_tail_rows;
    for (const auto wide : options.mtp.copy_wide_rows)
        if (wide < options.known_prefix_prefill_rows && std::find(tails.begin(), tails.end(), wide) == tails.end()) {
            tails.insert(std::upper_bound(tails.begin(), tails.end(), wide, std::greater<std::uint32_t>()), wide);
            options.known_prefix_wide_only_tail_rows.push_back(wide);
        }
}
inline void apply_mtp_copy_wide_default(Options& o,
    bool serve_switch = strix::envcfg::flag("STRIX_MTP_SERVE_WIDE", true));

inline void apply_default_known_prefill_tails(Options& options, const char* schedule = nullptr,
    bool wide_switch = strix::envcfg::flag("STRIX_MTP_SERVE_WIDE", true)) {
    if (!options.http_serve && options.mtp_native_bundle && mtp_tiled_prompt(options))
        apply_mtp_copy_wide_default(options, wide_switch);
    apply_default_known_prefill_tail_rows(options, schedule);
    settle_mtp_copy_wide_default(options);
}

// Whether a tail owner of `rows` tiles prompts. Under a split prefill profile the wide copy cycle verifies on its own
// decode-profile owners (tiled.wide), so a tail size added only for it stays out of prompt tiling: the prompt is cut
// exactly as without --mtp-copy-wide-rows (same blocks, same numerics, same tokens). Without a split profile the wide
// cycle verifies on these tail owners, which then also tile prompts (as before).
[[nodiscard]] inline bool known_prefix_tail_tiles_prompts(const Options& options, std::uint32_t rows, bool split_prefill_profile) {
    const auto& w = options.known_prefix_wide_only_tail_rows;
    return !split_prefill_profile || std::find(w.begin(), w.end(), rows) == w.end();
}

inline void settle_known_prefill_prompt_ladder(Options& options) {
    // A configured ladder may include pruned owners that are needed to prove the row classes.
    if (!options.known_prefix_ladder_tail_rows.empty()) return;
    const bool split = numerical_profile_pair(options).split();
    for (const auto rows : options.known_prefix_tail_rows)
        if (known_prefix_tail_tiles_prompts(options, rows, split))
            options.known_prefix_ladder_tail_rows.push_back(rows);
}

inline void validate_known_prefill_options(const Options& options) {
    if (options.known_prefix_prefill_rows > 8192U && options.known_prefix_prefill_rows % 32U)
        throw std::invalid_argument("--known-prefix-prefill-rows above 8192 must be a multiple of 32");
    const bool any = options.known_prefix_prefill_explicit || options.known_prefix_prefill_rows || !options.known_prefix_tail_rows.empty() ||
        options.known_prefill_workspace_explicit || options.known_prefill_metadata_explicit ||
        options.known_prefill_uma_explicit || options.known_prefill_headroom_explicit;
    if (!any) return;
    if (!options.known_prefix_window || (!options.known_prefix_prefill_explicit && !options.automatic_prefill) ||
        options.known_prefix_prefill_rows < 16U || options.known_prefix_prefill_rows > strix::known_prefill_max_rows ||
        options.known_prefix_rows_explicit || options.prompt_lookup ||
        (!options.automatic_prefill && (!options.known_prefill_workspace_explicit || !options.known_prefill_metadata_explicit ||
        !options.known_prefill_uma_explicit || !options.known_prefill_headroom_explicit)) ||
        !options.known_prefill_workspace_budget || options.known_prefill_metadata_budget < 2U || !options.known_prefill_uma_budget)
        throw std::invalid_argument("known prefill requires explicit T" + strix::known_prefill_rows_range() +
            ", window, all budgets/headroom and no small-row or lookup selector");
    if (options.known_prefix_output_policy == strix::KnownWindowOutputPolicy::state_only && options.generate_tokens)
        throw std::invalid_argument("tiled state-only prefill cannot generate without a terminal output frontier");
    // STRIX_QPF2K_SCHED bits 4/16 (merged / balanced blocks) are bitwise only where a dense row's form does not depend on its
    // launch's row count: the dense8 component picks G64 or dense A8 by launch size (hip_dense_f16_wmma.hpp launch_prefill).
    if (const char* v = ::strix::qpf2k::raw("STRIX_QPF2K_SCHED"); !strix::qpf2k::suppressed(strix::qpf2k::Item::sched) && v && (std::strtoul(v, nullptr, 0) & 20UL) != 0UL &&
        (numerical_profile_pair(options).fast_components & strix::kFastPrefillDense8) != 0U)
        throw std::invalid_argument("STRIX_QPF2K_SCHED bits 4/16 (merged / balanced prefill blocks) exclude the dense8 prefill component");
    // Bit 256 (prompt packet) moves the ladder's off-grid tail rows into the T block's forms: never on the exact prompt
    // arithmetic (the EXACT reference is the ladder), fail closed instead of silently changing its bits.
    if (const char* v = ::strix::qpf2k::raw("STRIX_QPF2K_SCHED"); !strix::qpf2k::suppressed(strix::qpf2k::Item::sched) && v &&
        (std::strtoul(v, nullptr, 0) & strix::known_prefill_sched_packet_bit) != 0UL && numerical_profile_pair(options).fast_components == 0U)
        throw std::invalid_argument("STRIX_QPF2K_SCHED bit 256 (prompt packet) changes prompt bits; it is refused on the exact prompt arithmetic (--profile fast or turbo)");
    if (!options.known_prefix_tail_rows.empty() && (options.known_prefix_tail_rows.front() >= options.known_prefix_prefill_rows ||
        !options.known_prefix_full_rows || (options.teacher_forced_score && !options.teacher_prompt_route) ||
        options.known_prefix_output_policy == strix::KnownWindowOutputPolicy::state_only))
        throw std::invalid_argument("known prefill tail rows require full rows, fewer rows than T and an output head");
}

inline bool exact_moe_union_arithmetic(const Options& o) {
    return !o.q4k_a8g32_gate_up && !o.grouped_exact_q51_down && !o.q51_slot_parallel_down && o.deferred_moe_status;
}

inline void validate_resolved_known_prefix_window(const Options& options) {
    validate_known_prefill_options(options);
    strix::validate_known_window_output_policy(options.known_prefix_output_policy);
    if (!options.known_prefix_window && (options.known_prefix_output_policy_explicit ||
        options.known_prefix_output_policy != strix::KnownWindowOutputPolicy::all_rows))
        throw std::invalid_argument("known-prefix output policy requires --known-prefix-window");
    if (options.known_prefix_rows != 2 && options.known_prefix_rows != 4 && options.known_prefix_rows != 8)
        throw std::invalid_argument("known-prefix rows must be 2, 4 or 8");
    if (!options.known_prefix_window) {
        if (options.known_prefix_expert_union)
            throw std::invalid_argument("known-prefix expert union requires --known-prefix-window");
        if (options.known_prefix_full_rows)
            throw std::invalid_argument("known-prefix full rows require --known-prefix-window");
        if (options.known_window_router_rows && !options.mtp.window_rows)
            throw std::invalid_argument("known-window router rows require --known-prefix-window or an MTP window");
        if (options.known_prefix_rows_explicit || options.known_prefix_rows != 2)
            throw std::invalid_argument("known-prefix rows require --known-prefix-window");
        return;
    }
    if (options.prompt_lookup) throw std::invalid_argument("known prefix and prompt lookup are separate request routes");
    // Tiled prompts own grouped block-GEMV scratch. Small expanded windows
    // use the same per-row wave buffers and retained union as MTP.
    const bool exact_prefix_union = exact_moe_union_arithmetic(options) && (options.known_prefix_prefill_rows
        ? options.prompt_grouped_moe : options.product_profile.moe_expansion.active() && options.moe_wave_rows);
    if (options.known_prefix_expert_union && !exact_prefix_union) {
        if (options.product_profile.moe_expansion.active())
            throw std::invalid_argument("--moe-topk known-prefix expert union requires exact BF16 rows with deferred status");
        if (!options.q4k_a8g32_gate_up || !options.grouped_exact_q51_down ||
            !options.q51_slot_parallel_down || !options.deferred_moe_status)
            throw std::invalid_argument("known-prefix expert union requires resolved A8/grouped Q5_1/slot-parallel/D1");
    }
    if ((!options.generate_tokens && !resident_layer_pair(options) && !disaggregate_http_requested(options) &&
         !(options.known_prefix_prefill_rows &&
          options.known_prefix_output_policy == strix::KnownWindowOutputPolicy::state_only)) ||
        options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none || options.gpu_greedy_token ||
        options.prepared_eager || options.moe_shared_overlap || options.gdn_islands || options.prefix_cache_roundtrip ||
        !options.reference_path.empty() || !options.raw_recording_path.empty() ||
        options.gdn_recurrent_layout != strix::HipGdnRecurrentLayout::baseline ||
        options.gdn_recurrent_storage != strix::GdnRecurrentStorage::key_value ||
        options.qsa_hierarchical_selection || options.qsa_gqa_heads_per_block != 1)
        throw std::invalid_argument("known-prefix window requires eager full-head generation without RAW/reference, alternate submission, cache, islands or candidate layouts");
    if (!options.deferred_moe_status || !options.virtual_q8_gdn_input || !options.prefetch_q8_gdn_input ||
        !options.virtual_q8_gdn_output || !options.wave8_q8_gdn_input || !options.wave8_q8_gdn_output)
        throw std::invalid_argument("known-prefix window requires resolved D1 and explicit paired wave8 GDN input/output");
    // Explicit full rows request the HC mixer rows of every block (KnownPrefillRequest rows_hyper_mix). The plan admits them
    // only on the parallel/staged/fused typed-Q8 HC kernel with row and output prefetch (known_hyper_rows_id). Without it
    // the plan silently fell back to the per-row loop for every row of every block; on the manual organization (explicit
    // low-level flags, as this route demands) that is the single-workgroup reference hyper_mix_kernel, about 7 ms per row
    // and mixer on gfx1151: a 2K EXACT prompt ran for more than 20 minutes and looked hung. Refused by name before the
    // model load (the MTP window's rule, issue 758): the user adds exactly the missing flags.
    if (options.known_prefix_full_rows && options.known_prefix_full_rows_explicit) {
        std::string absent;
        for (const auto& [present, flag] : std::initializer_list<std::pair<bool, const char*>>{
                 {options.parallel_hyper_mix, "--parallel-hyper-mix"}, {options.staged_hyper_projections, "--staged-hyper-projections"},
                 {options.fused_staged_hyper_mix, "--fused-staged-hyper-mix"},
                 {options.typed_hyper_projection, "--typed-fused-hyper-projections"},
                 {options.prefetch_typed_hyper_rows, "--prefetch-typed-hyper-rows"},
                 {options.prefetch_q8_hyper_output, "--prefetch-q8-hyper-output"}})
            if (!present) absent += std::string(absent.empty() ? "" : " ") + flag;
        if (!absent.empty())
            throw std::invalid_argument("known-prefix full rows require resolved HC rows; missing " + absent);
    }
}

inline void validate_resolved_serving(const Options& options) {
    if ((options.ple_cache_rows_explicit || options.ple_cache_budget_explicit) &&
        (!options.ple_cache_rows_explicit || !options.ple_cache_budget_explicit))
        throw std::invalid_argument("PLE cache requires both positive explicit row and byte limits");
    if (!options.offline_compile_provenance_path.empty() && options.offline_tuning_cache_path.empty())
        throw std::invalid_argument("offline compile provenance requires --offline-tuning-cache");
    validate_known_prefill_options(options);
    validate_serving_prefix_cache_limits(options);
    const bool any_prefill = options.serving_prefill_explicit || options.serving_prefill_workspace_explicit ||
        options.serving_prefill_metadata_explicit || options.serving_prefill_rows || options.serving_prefill_workspace_budget || options.serving_prefill_metadata_budget;
    if (any_prefill && (options.serving_prefix_files.empty() || !options.serving_prefill_explicit ||
        !options.serving_prefill_workspace_explicit || !options.serving_prefill_metadata_explicit ||
        !options.serving_prefill_workspace_budget || !options.serving_prefill_metadata_budget ||
        (options.serving_prefill_rows!=2U && options.serving_prefill_rows!=4U && options.serving_prefill_rows!=8U &&
            (options.serving_prefill_rows<16U || options.serving_prefill_rows>2048U)) || options.serving_tensor_cohort_rows!=1U))
        throw std::invalid_argument("serving prefill requires rows2/4/8 or16..2048, explicit workspace/metadata budgets and independent serving workers");
    if (any_prefill && (options.gdn_recurrent_layout != strix::HipGdnRecurrentLayout::baseline ||
        options.gdn_recurrent_storage != strix::GdnRecurrentStorage::key_value || options.qsa_hierarchical_selection ||
        options.qsa_gqa_heads_per_block != 1 || !options.wave8_q8_gdn_input || !options.wave8_q8_gdn_output ||
        !options.virtual_q8_gdn_input || !options.prefetch_q8_gdn_input || !options.virtual_q8_gdn_output))
        throw std::invalid_argument("serving prefill requires explicit paired wave8 GDN input/output and baseline recurrent/QSA layouts");
    if (options.serving_tensor_cohort_rows != 1 && options.serving_tensor_cohort_rows != 2 && options.serving_tensor_cohort_rows != 4)
        throw std::invalid_argument("serving tensor cohort rows must be1,2or4");
    if (options.serving_tensor_cohort_rows > options.serving_concurrency)
        throw std::invalid_argument("serving tensor cohort exceeds admitted serving concurrency");
    if (options.serving_prefix_files.empty()) {
        if (options.serving_tensor_cohort_explicit || options.serving_tensor_cohort_rows != 1)
            throw std::invalid_argument("tensor cohort requires --serve-prefix-u32le");
        return;
    }
    if (!options.generate_tokens || !options.tokens.empty() || !options.deferred_moe_status ||
        options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none || options.moe_shared_overlap ||
        options.gdn_islands || options.prefix_cache_roundtrip || options.known_prefix_window || options.prompt_lookup ||
        !options.reference_path.empty() || !options.raw_recording_path.empty() || !options.validation_final_state_path.empty() ||
        options.execution_inventory)
        throw std::invalid_argument("serving requires eager D1 generation from prefix files, without positional tokens, graph/integer, overlap/islands, cache, paired/prompt routes or single-session validation outputs");
    if ((options.serving_concurrency != 1 && options.serving_concurrency != 2 && options.serving_concurrency != 4) ||
        options.serving_prefix_files.size() > 64 || !options.serving_memory_budget || !options.serving_request_budget ||
        !options.serving_memory_explicit || !options.serving_request_explicit || !options.serving_headroom_explicit ||
        options.serving_headroom >= options.serving_memory_budget)
        throw std::invalid_argument("serving requires concurrency 1/2/4, at most64 requests and explicit total/request/headroom reservation bytes");
}

inline void validate_moe_token_cost_options(const Options& options) {
    if (!options.moe_token_cost_policy) return;
    if (!options.generate_tokens || !options.deferred_moe_status || !options.moe_shared_overlap ||
        options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none ||
        !options.serving_prefix_files.empty() || options.prompt_lookup || options.known_prefix_window ||
        options.prefix_cache_roundtrip || !options.raw_recording_path.empty() || !options.reference_path.empty())
        throw std::invalid_argument("observed MoE token policy requires eager generation, D1 and explicit overlap without serving, lookup, known-window, RAW, reference, roundtrip or integer modes");
}
inline void validate_prompt_lookup_snapshot_options(const Options& options) {
    strix::validate_session_snapshot_policy(options.prompt_lookup_snapshot);
    const bool selected = options.prompt_lookup_snapshot_explicit || options.prompt_lookup_snapshot_bytes_explicit ||
        options.prompt_lookup_snapshot != strix::SessionSnapshotPolicy::full_components || options.prompt_lookup_snapshot_bytes;
    if (!selected) return;
    if (!options.prompt_lookup || options.serving_prefix_files.size() || options.known_prefix_window)
        throw std::invalid_argument("snapshot policy is an explicit prompt-lookup-only option");
    if (options.prompt_lookup_snapshot == strix::SessionSnapshotPolicy::occupied_kv_v1) {
        if (!options.prompt_lookup_snapshot_explicit || !options.prompt_lookup_snapshot_bytes_explicit || !options.prompt_lookup_snapshot_bytes)
            throw std::invalid_argument("occupied KV snapshot requires explicit positive payload budget");
    } else if (options.prompt_lookup_snapshot_bytes_explicit || options.prompt_lookup_snapshot_bytes)
        throw std::invalid_argument("snapshot byte limit is reserved for explicit occupied-KV policy");
}
inline void validate_resolved_prompt_lookup(const Options& options) {
    validate_prompt_lookup_snapshot_options(options);
    if (options.prompt_lookup_adaptive && (!options.prompt_lookup || options.prompt_lookup_depth_explicit))
        throw std::invalid_argument("adaptive prompt lookup requires --prompt-lookup without an explicit fixed depth");
    if (!options.prompt_lookup) return;
    if (options.known_prefix_window || options.prompt_lookup_depth > 2 ||
        !options.generate_tokens || options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none || options.gpu_greedy_token ||
        options.prepared_eager || options.moe_shared_overlap || options.gdn_islands || options.prefix_cache_roundtrip ||
        !options.reference_path.empty() || !options.raw_recording_path.empty() ||
        options.gdn_recurrent_layout != strix::HipGdnRecurrentLayout::baseline ||
        options.gdn_recurrent_storage != strix::GdnRecurrentStorage::key_value ||
        options.qsa_hierarchical_selection || options.qsa_gqa_heads_per_block != 1)
        throw std::invalid_argument("prompt lookup requires eager generation with its own device selectors, without alternate submission/cache/RAW/reference/candidate layouts");
    if (!options.deferred_moe_status || !options.virtual_q8_gdn_input || !options.prefetch_q8_gdn_input ||
        !options.virtual_q8_gdn_output || !options.wave8_q8_gdn_input || !options.wave8_q8_gdn_output)
        throw std::invalid_argument("prompt lookup requires resolved D1 and paired wave8 GDN input/output");
}

inline void validate_resolved_qsa_gqa(const Options& options) {
    if (options.qsa_gqa_heads_per_block != 1 && options.qsa_gqa_heads_per_block != 2 && options.qsa_gqa_heads_per_block != 4)
        throw std::invalid_argument("QSA heads per block must be 1, 2 or 4");
    if (options.qsa_gqa_heads_per_block != 1 &&
        (!options.deferred_moe_status || options.execution.mode != strix::DecodeExecutionMode::eager ||
         options.execution.integer_head != strix::DecodeIntegerHead::none || options.prefix_cache_roundtrip ||
         options.context_tokens > options.position_limit()))
        throw std::invalid_argument("QSA grouped attention requires eager D1 without integer head or roundtrip and context<=" +
            std::to_string(options.position_limit()));
}

inline void validate_resolved_qsa_hierarchical_selection(const Options& options) {
    if (!options.qsa_hierarchical_selection) return;
    if (!options.deferred_moe_status || options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none || options.prefix_cache_roundtrip ||
        options.context_tokens > 131072)
        throw std::invalid_argument("hierarchical QSA requires eager D1 without integer head or roundtrip and context<=131072");
}

// kv-int8-tok-v1 is admitted on the routes whose KV writers and readers implement it and
// were checked with it: eager C1 decode (including the automatic v5 organization), the
// known-prefix windows and tiled prefill, teacher-forced scoring and prefix-accepting MTP
// windows. The served routes take the same writers and readers: the cohort / multi-slot decode
// (indexed_attention_known_window_cohort_launch: qsa2_store_int8_kernel + attend<Int8>, and the
// per-session enqueue_qsa_known_rows), serving prefill (the known-window producer), cohort MTP
// windows and the prefix state cache (whole rows sized by the layout; the cache family binds the KV
// precision). Each slot's KV is sized by the same layout (10,400 instead of 20,480 B per token), so
// the slot fit admits about twice the contexts. Everything else is rejected.
// The route this run takes without int8 KV readers, or empty when every route it takes reads kv-int8-tok-v1. The
// validator refuses an int8 request on such a route; the TURBO tier default keeps BF16 there and names it.
inline std::string_view attention_kv_int8_route_refusal(const Options& options) {
    if (options.execution.mode != strix::DecodeExecutionMode::eager) return "graph decode";
    if (options.execution.integer_head != strix::DecodeIntegerHead::none) return "integer head";
    if (options.gpu_greedy_token) return "GPU greedy token";
    if (options.prefix_cache_roundtrip) return "prefix-cache roundtrip";
    if (options.prompt_lookup) return "prompt lookup";
    if (!options.serving_prefix_files.empty()) return "serving prefix files";
    if (options.qsa_gqa_heads_per_block != 1 || options.qsa_hierarchical_selection) return "QSA GQA/hierarchical selection";
    if (!options.reference_path.empty() || !options.raw_recording_path.empty()) return "RAW/reference recording";
    if (!options.offline_tuning_cache_path.empty() || !options.offline_compile_provenance_path.empty()) return "offline tuning";
    return {};
}
inline void validate_resolved_attention_kv_storage(const Options& options) {
    if (options.attention_kv_storage == strix::AttentionKvStorage::bf16) return;
    if (options.attention_kv_storage != strix::AttentionKvStorage::int8_token)
        throw std::invalid_argument("attention KV storage must be bf16 or kv-int8-tok-v1");
    if (!attention_kv_int8_route_refusal(options).empty())
        throw std::invalid_argument("kv-int8-tok-v1 requires eager decode, known-prefix windows/prefill, MTP windows or "
            "serving without graph/integer head, GPU greedy, prefix-cache roundtrip, prompt lookup, serving prefix files, "
            "QSA GQA/hierarchical, RAW/reference or offline tuning");
    // The fast prefill QSA component reads BF16 keys and values; its identity would not describe an int8 cache.
    // The int8 loaders of the fast prefill QSA kernels (identity: fp16_rne of the dequantized value) run with
    // STRIX_QSA_FAST_INT8=1 or under the TURBO int8 tier default (options.qsa_fast_int8); otherwise it is rejected.
    if ((numerical_profile_pair(options).fast_components & strix::kFastPrefillQsa) != 0U && !options.qsa_fast_int8)
        throw std::invalid_argument("kv-int8-tok-v1 cannot run with the fast prefill QSA component (STRIX_QSA_FAST_INT8=1 admits it)");
}
// The run's KV precision for a tier: --kv when given (EXACT refuses non-native), else the tier policy (kTurboKv, data in
// the shared KV form table: TURBO reads kv-int8-tok-v1 once the table names it; EXACT and FAST BF16). A TURBO int8
// default on a route without int8 readers keeps BF16 and the receipt names the route. The product-profile resolver
// reads the same function before the KV is stored.
inline strix::session::kv_precision::Resolution qwen_tier_kv(const Options& options, strix::profile::Name tier,
    strix::session::kv_precision::TierDefault policy = strix::qwen::profile::kTurboKv) {
    namespace kvp = strix::session::kv_precision;
    auto kv = kvp::resolve(tier, options.kv_request, strix::qwen::profile::kKvCaps, policy);
    kvp::decline_tier_default(kv, attention_kv_int8_route_refusal(options), strix::qwen::profile::kKvCaps);
    return kv;
}
// The fast prefill QSA kernels read an int8 cache through their int8 loaders with STRIX_QSA_FAST_INT8=1, or when the
// TURBO tier picked the int8 KV (that tier takes the int8 fast prefill attention with it).
inline bool qwen_qsa_fast_int8(const strix::session::kv_precision::Resolution& kv) {
    return strix::qsa_fast_int8_enabled() || (kv.precision == strix::session::kv_precision::Precision::int8 &&
        kv.source == strix::session::kv_precision::Source::tier);
}

inline void validate_resolved_gdn_recurrent_storage(const Options& options) {
    strix::validate_gdn_recurrent_storage(options.gdn_recurrent_storage);
    if (options.gdn_recurrent_storage != strix::GdnRecurrentStorage::key_value &&
        (options.execution.mode != strix::DecodeExecutionMode::eager ||
         options.execution.integer_head != strix::DecodeIntegerHead::none || options.gdn_islands ||
         options.known_prefix_window || options.prompt_lookup))
        throw std::invalid_argument("GDN value-key storage requires eager C1 without graph/integer, islands or R2 routes");
}

inline void validate_resolved_gdn_recurrent_layout(const Options& options) {
    (void)strix::gdn_recurrent_layout_marker(options.gdn_recurrent_layout);
    if (options.gdn_recurrent_layout != strix::HipGdnRecurrentLayout::baseline &&
        (options.execution.mode != strix::DecodeExecutionMode::eager ||
         options.execution.integer_head != strix::DecodeIntegerHead::none ||
         (options.gdn_islands && !gdn_island_recurrent_layout_admitted(options.gdn_recurrent_layout))))
        throw std::invalid_argument("GDN recurrent LDS layout requires eager floating execution with an admitted island layout");
    if (options.gdn_islands && options.gdn_recurrent_layout == HipGdnRecurrentLayout::transposed &&
        (!explicit_transposed_gdn_islands(options) || options.mtp.enabled || options.mtp.supplied ||
         options.known_prefix_window || options.known_prefix_rows_explicit || options.known_prefix_prefill_rows ||
         options.known_prefix_expert_union || options.prompt_lookup || !options.serving_prefix_files.empty() ||
         options.serving_concurrency_explicit || options.serving_tensor_cohort_explicit ||
         options.serving_memory_explicit || options.serving_request_explicit || options.serving_headroom_explicit ||
         options.serving_cache_entries_explicit || options.serving_cache_snapshot_explicit ||
         options.serving_cache_peak_explicit || options.serving_cache_tokens_explicit ||
         options.serving_prefill_rows || options.serving_prefill_explicit ||
         options.serving_prefill_workspace_explicit || options.serving_prefill_metadata_explicit))
        throw std::invalid_argument("transposed GDN islands require explicit manual ordinary eager C1 execution");
}

inline void validate_resolved_gdn_islands(const Options& options) {
    if (!options.gdn_islands) return;
    validate_resolved_gdn_recurrent_layout(options);
    if (options.execution.mode != strix::DecodeExecutionMode::eager ||
        options.execution.integer_head != strix::DecodeIntegerHead::none || options.prefix_cache_roundtrip ||
        !gdn_island_recurrent_layout_admitted(options.gdn_recurrent_layout) ||
        options.gdn_recurrent_storage != strix::GdnRecurrentStorage::key_value ||
        (options.wave8_q8_gdn_input != options.wave8_q8_gdn_output))
        throw std::invalid_argument("GDN islands require eager floating execution without prefix roundtrip and paired wave8 GDN flags");
    if (!options.deferred_moe_status || !options.virtual_q8_gdn_input ||
        !options.prefetch_q8_gdn_input || !options.virtual_q8_gdn_output)
        throw std::invalid_argument("GDN islands require resolved D1 and virtual/prefetch input with virtual output");
}

// Measured wide copy table of the Qwen HIP route (gfx1151, one served lone request, decode profile; same binary,
// def / wide ABAB x 3, token ids equal in 24 of 24 run/prompt pairs): 8-row window 78.2 ms (code edit), 32-row tiled
// owner 166.7 ms, 16-row 142 ms (one sample). The wide cycle is all-or-nothing (src/spec/wide_copy_cycle.hpp: a rejected
// row discards the pass); about 9 of 15 long copy-edit proposals were accepted to the last row (0.60). With these the rule
// admits 32 (break-even 0.53) and refuses 16 (0.91). Re-measure after a verify-owner change or a keep_stride change.
[[nodiscard]] inline strix::spec::WideWindowTable hip_qwen_wide_copy_table() {
    strix::spec::WideWindowTable t;
    t.narrow_rows=8U;t.narrow_ms=78.2;t.wide={{32U,166.7},{16U,142.0}};t.keep_stride=0U;t.full_accept=0.60;
    return t;
}
// The wide copy default for serving and native bundle generation. An --http-serve MTP command that names neither --mtp-ngram-draft nor
// --mtp-copy-wide-rows, where n-gram drafting is admissible on the tiled prompt and no fixed-MTP session route is asked
// for, takes the auto sizes of the shared rule with the observing copy drafter of =wide. The n-gram extension keeps
// its own policy (ngram_draft stays false; the batch route resolves the context drafter separately). Per cycle, a wide forward runs only on a unanimous 16-token copy anchor of a lone greedy
// request; other cycles and requests run the ordinary windows with the same tokens. The resolved prompt route can
// still withdraw it (settle_mtp_copy_wide_default). Off: --mtp-copy-wide-rows 0, an explicit --mtp-ngram-draft mode, or
// STRIX_MTP_SERVE_WIDE=0.
inline void apply_mtp_copy_wide_default(Options& o, bool serve_switch) {
    auto& m=o.mtp;
    const bool tiled=mtp_tiled_prompt(o) || http_prefill_pending(o) || (o.mtp_native_bundle && !o.known_prefix_window);
    if ((!o.http_serve && !o.mtp_native_bundle) || !serve_switch || !m.enabled ||
        !m.golden_dump.empty() || m.ngram_mode_explicit || m.copy_wide_explicit ||
       !mtp_ngram_draft_admissible(m) || !tiled || o.session_mtp_fixed || o.baseline)
        return;
    // CLI regime: wide copy owners are not rolling-PLE writers (ple_reclaim_inactive_reason), so above one T4096 tile
    // the default keeps the rolling PLE instead (its reclaimed pages admit the T8192 prefill tile; measured 8K FAST
    // 1,430 vs 1,142 tok/s with the wide default, decode -4.5 %). Explicit --mtp-copy-wide-rows still applies.
    if (short_native_mtp_prompt(o) && o.ple_rolling_explicit_opt_in && ple_rolling_prompt_supported(o)) {
        m.copy_wide_reason="explicit rolling PLE takes precedence over automatic wide copy";
        return;
    }
    if (!o.http_serve && o.tokens.size()>kMtpCopyWideCliPromptMax && ple_rolling_prompt_supported(o)) {
        m.copy_wide_reason="cli prompt above "+std::to_string(kMtpCopyWideCliPromptMax)+" rows keeps the rolling PLE";
        return;
    }
    m.copy_wide_rows=strix::spec::wide_window_sizes(hip_qwen_wide_copy_table(),&m.copy_wide_reason);
    if(m.copy_wide_rows.empty()) return;
    m.ngram_context=m.ngram_copy_edit=m.ngram_wide_only=true;
    m.copy_wide_auto=m.copy_wide_default=true;
}
// The single resolver of the wide copy cycle (--mtp-copy-wide-rows). The CLI runs it for its one request; the
// HTTP server runs it only while exactly one request is live, and STRIX_MTP_SERVE_WIDE=0 (serve_switch=false)
// forces it off there. Returns the configured sizes (descending) or empty. Both routes call this, never the raw option.
[[nodiscard]] inline std::vector<std::uint32_t> mtp_wide_copy_rows_effective(const Options& o,
    bool serve_switch=strix::envcfg::flag("STRIX_MTP_SERVE_WIDE",true)) {
    if(!o.mtp.enabled || !o.mtp.ngram_copy_edit || o.mtp.copy_wide_rows.empty()) return {};
    if(o.mtp.draft_chain && !mtp_sampling(o.mtp) && spec::configured_mtp_depth_policy().fixed()) return {};
    if(o.http_serve && !serve_switch) return {};
    return o.mtp.copy_wide_rows;
}
inline void validate_mtp_cli(const Options& o,bool resolved=false) {
    const auto& m=o.mtp;
    // HTTP can supply its tiled owner after host memory admission. Validate the
    // calibration/asset contract here; validate_http_serve requires the owner
    // again after resolution and before device work.
    const bool tiled=mtp_tiled_prompt(o) || http_prefill_pending(o) ||
        (!resolved && o.mtp_native_bundle && !o.known_prefix_window); // the automatic prompt route tiles it
    if(!m.enabled){if(m.supplied)throw std::invalid_argument("MTP parameters require --mtp");return;}
    // A fixed depth refuses the draft readback diagnostics here (CLI and HTTP startup) for every run whose
    // cycles can be greedy; a sampled CLI run keeps the adaptive chain, so its diagnostics stay admitted.
    if(o.http_serve || !mtp_sampling(o.mtp)) spec::validate_configured_mtp_depth_policy();
    else (void)spec::configured_mtp_depth_policy();
    // The resident-window default is OFF under YaRN and under the baseline resolution: publish both before it latches.
    spec::MtpRotaryInput::publish(o.rotary.mode()==RotaryMode::yarn);
    spec::MtpBaselineInput::publish(o.baseline);
    (void)spec::mtp_resident_window_enabled();
    (void)spec::mtp_window_graph_enabled();
    if(o.execution.mode!=DecodeExecutionMode::eager || o.execution.integer_head!=DecodeIntegerHead::none ||
       o.prepared_eager || o.moe_shared_overlap || o.moe_token_cost_policy || o.gdn_islands || o.gpu_greedy_token ||
       o.prefix_cache_roundtrip || o.prompt_lookup || (o.known_prefix_window && !tiled) || !o.serving_prefix_files.empty() ||
       o.device_queue_trace || !o.reference_path.empty() || !o.raw_recording_path.empty() ||
       !o.validation_final_state_path.empty() || !o.logprob_token_ids.empty())
        throw std::invalid_argument("MTP requires its explicit raw eager target route without graph/prepared/overlap/islands/other controllers/recording");
    if(m.calibration_rows && !tiled)
        throw std::invalid_argument("MTP calibration rows require the tiled MTP prompt (--known-prefix-window with the tiled prefill)");
    if(tiled && (((!o.session_mtp_fixed || o.http_serve) && mtp_calibration_rows(o)+1U>o.tokens.size()) || m.metadata_only))
        throw std::invalid_argument("tiled MTP prompt needs more prompt tokens than calibration rows");
    if(o.tokens.size()<3U || (!tiled && o.tokens.size()>4097U) || !o.generate_tokens || o.generate_tokens>UINT32_MAX ||
       ((resolved || o.context_explicit) && (o.tokens.size()>o.context_tokens ||
        o.generate_tokens>o.context_tokens-o.tokens.size()+1U)))
        throw std::invalid_argument("MTP requires 3..4097 known prompt tokens, positive uint32 output budget and bounded target context");
    if(m.metadata_only && (!m.golden.empty() || !m.golden_sha256.empty() || !m.golden_dump.empty()))
        throw std::invalid_argument("MTP metadata diagnostic does not accept unused golden options");
    if(!m.golden_dump.empty() && (!m.golden.empty() || !m.golden_sha256.empty()))
        throw std::invalid_argument("MTP golden dump writes a golden and does not accept an input golden");
    const bool needs_golden=!m.metadata_only && m.golden_dump.empty() && o.mtp_bundle_path.empty();
    if(m.sidecar.empty() || m.sidecar_logical_name.empty() || (needs_golden && m.golden.empty()) || m.repository.empty() || m.revision.empty() || m.source_path.empty() || m.converter_revision.empty() ||
       !mtp_sha256_text(m.sidecar_sha256) || !mtp_sha256_text(m.target_sha256) || !mtp_sha256_text(m.target_content) ||
       (needs_golden && !mtp_sha256_text(m.golden_sha256)) || !mtp_sha256_text(m.converter_sha256) || !mtp_sha256_text(m.norm_converter_sha256))
        throw std::invalid_argument("MTP requires explicit local assets, full SHA256 pins and source/conversion provenance");
    if(m.conversion!="effective-norm-embedding-first-v1" ||
       (m.normalized_rounding!="fp32" && m.normalized_rounding!="bf16-rne") ||
       (m.projection_rounding!="fp32" && m.projection_rounding!="bf16-rne") ||
       (m.sidecar_residency!="register" && m.sidecar_residency!="copy"))
        throw std::invalid_argument("MTP requires explicit admitted conversion, both cast boundaries and sidecar residency");
    if(!m.sidecar_bytes || !m.header_bytes || m.header_bytes>32ULL*1024ULL*1024ULL || !m.sidecar_retained_bytes || !m.sidecar_setup_bytes ||
       !m.golden_max_bytes || !m.replay_host_bytes || !m.runtime_bytes || !m.target_capture_bytes || !m.policy_identity ||
       m.candidate_depth<1U || m.candidate_depth>8U || !std::isfinite(m.max_hidden_error) || m.max_hidden_error<0.0 ||
       !std::isfinite(m.max_logit_error) || m.max_logit_error<0.0)
        throw std::invalid_argument("MTP requires positive explicit asset/replay/runtime/capture budgets, policy identity and depth1..8");
    if(!m.window_rows_set.empty()) {
        if(m.window_rows && m.window_rows!=m.window_rows_set.back())
            throw std::invalid_argument("MTP target window rows must equal the largest row-set entry");
        if(!m.window_prefix)throw std::invalid_argument("MTP window row sets require --mtp-window-prefix");
    }
    if(m.spec_min_p>=0.0 && (!(m.spec_min_p<=1.0) || !m.draft_chain))
        throw std::invalid_argument("MTP draft minimum probability requires --mtp-draft-chain and a value in [0, 1]");
    const bool any_window=m.window_rows || m.window_arena_bytes || m.window_capture_bytes || m.window_checkpoint_bytes || m.window_total_bytes || m.window_history_intervals;
    if(any_window && ((m.window_rows!=2U && m.window_rows!=4U && m.window_rows!=8U) || !m.window_arena_bytes ||
       !m.window_capture_bytes || !m.window_checkpoint_bytes || !m.window_total_bytes || !m.window_history_intervals))
        throw std::invalid_argument("MTP closed target windows require explicit rows2/4/8 and all five positive window budgets");
    if((m.window_expert_union || m.window_expert_union_bytes_explicit || m.window_expert_union_bytes) &&
       (!m.window_expert_union || !m.window_expert_union_bytes_explicit || !m.window_expert_union_bytes ||
        !m.window_rows || m.metadata_only || m.window_expert_union_bytes>m.window_arena_bytes ||
        m.window_expert_union_bytes>m.window_total_bytes))
        throw std::invalid_argument("MTP window expert union requires an actual target window and a positive explicit budget within arena and total window budgets");
    if(m.window_hyper_mix && (!m.window_rows || m.metadata_only))
        throw std::invalid_argument("MTP window HC rows require an actual target window");
    if((m.window_qsa_rows || m.window_prefix) && (!m.window_rows || m.metadata_only))
        throw std::invalid_argument("MTP window QSA rows and prefix acceptance require an actual target window");
    if((!m.draft_vocab.empty() || m.draft_context_vocab || m.draft_context_vocab_explicit || m.draft_exact || m.draft_q4) && !m.draft_chain)
        throw std::invalid_argument("MTP draft vocabulary options require --mtp-draft-chain");
    if(m.draft_context_vocab_explicit && m.draft_context_vocab==0U && m.draft_vocab.empty() &&
       !strix::envcfg::flag("STRIX_MTP_DECODE_POLICY",false) && !strix::envcfg::flag("STRIX_MTP_FLASH_POLICY",false))
        throw std::invalid_argument("MTP draft context vocabulary cap must be 1..uint32");
    if(m.ngram_draft && (!m.draft_chain || !m.window_rows || !m.window_prefix || !mtp_history_sampling_admissible(m) ||
       m.metadata_only || !m.cohort.empty()))
        throw std::invalid_argument("--mtp-ngram-draft requires --mtp-draft-chain, prefix target windows, greedy or rejection sampling, and one request");
    if((m.ngram_lookup_first || m.confidence_cut) &&
       (!m.draft_chain || !m.window_prefix || m.metadata_only || !mtp_history_sampling_admissible(m) ||
        (m.confidence_cut && m.sample_options) || !m.golden_dump.empty() ||
        o.session_mtp_fixed || o.baseline || o.rotary.mode()!=RotaryMode::native))
        throw std::invalid_argument("MTP lookup-first requires native MTP prefix windows; confidence depth also requires greedy selection");
    if(m.confidence_cut && m.spec_min_p>=0.0)
        throw std::invalid_argument("--mtp-confidence-cut and --mtp-spec-min-p are mutually exclusive");
    if(!m.copy_wide_rows.empty()) {
        if(!m.ngram_copy_edit || !tiled || m.metadata_only || !m.golden_dump.empty())
            throw std::invalid_argument("--mtp-copy-wide-rows requires --mtp-ngram-draft=copy or =wide on the tiled MTP prompt, "
                "one request and no golden dump");
        // The HTTP route resolves its tiled prefill (and with it the tail sizes) after admission: the resolved
        // validation (validate_resolved_mtp_cli) checks the sizes then.
        if(resolved || !http_prefill_pending(o))
        for(const auto wide:m.copy_wide_rows)
            if(std::find(o.known_prefix_tail_rows.begin(),o.known_prefix_tail_rows.end(),wide)==o.known_prefix_tail_rows.end())
                throw std::invalid_argument("--mtp-copy-wide-rows requires a tiled tail block of each listed size "
                    "(--known-prefix-tail-rows including it, below --known-prefix-prefill-rows)");
    }
    if(m.draft_q4 && m.draft_vocab.empty() && !m.draft_context_vocab)
        throw std::invalid_argument("MTP draft Q4 head requires a draft vocabulary subset");
    if(m.sample_options) {
        const auto policy=mtp_sampling_policy(m);
        validate_token_sampling_policy(policy);
        const bool samples=token_sampling_enabled(policy);
        if(m.sample_temperature>0.0 && !samples)
            throw std::invalid_argument("MTP sampling temperature is too small to sample with");
        if(!samples && ((!m.sample_speculation && !o.http_serve) || m.sample_timing_schedule || m.sample_repeats!=1U))
            throw std::invalid_argument("MTP sampling schedule options require --mtp-sample-temperature above zero");
        if(samples && m.sample_speculation && !m.draft_chain)
            throw std::invalid_argument("MTP speculative sampling requires --mtp-draft-chain (or --mtp-sample-speculation off)");
        if(!m.sample_repeats || (samples && (m.metadata_only || !m.golden_dump.empty())))
            throw std::invalid_argument("MTP sampling needs a generation route and at least one request");
        if(samples && !tiled && !m.cohort.empty())
            throw std::invalid_argument("sampled cohort requests require the tiled MTP prompt");
    }
    if(m.window_rows && m.candidate_depth<m.window_rows-1U)
        throw std::invalid_argument("MTP target window requires candidate depth at least rows minus one");
    if(m.window_rows && (o.gdn_recurrent_layout!=HipGdnRecurrentLayout::baseline || o.gdn_recurrent_storage!=GdnRecurrentStorage::key_value ||
       o.qsa_hierarchical_selection || o.qsa_gqa_heads_per_block!=1U))
        throw std::invalid_argument("MTP closed target windows require baseline recurrent and QSA organizations");
    if(!m.cohort_mode.empty() && m.cohort.empty())
        throw std::invalid_argument("MTP cohort mode requires --mtp-cohort-request");
    if(!m.cohort.empty() && tiled) {
        // Tiled prompt: every request runs its prompt like a served request (calibration once, no golden).
        // A split prefill profile runs every slot's tiled blocks on the prefill profile (as a single request's).
        if(o.http_serve || !m.window_prefix || !m.draft_chain ||
           m.window_rows_set!=std::vector<std::uint32_t>{2U,4U,8U})
            throw std::invalid_argument("MTP cohort requests on the tiled prompt "
                "require prefix windows over the row set 2,4,8 and the draft chain");
        for(const auto& request:m.cohort)
            if(request.tokens.empty() || ((resolved || o.context_explicit) && (request.tokens.size()>=o.context_tokens ||
                o.generate_tokens>o.context_tokens-request.tokens.size()+1U)))
                throw std::invalid_argument("MTP cohort request on the tiled prompt requires a prompt within the context");
    } else if(!m.cohort.empty()) {
        if(m.cohort.size()>3U || m.metadata_only || !m.golden_dump.empty() || !m.window_prefix || !m.draft_chain ||
           m.window_rows_set!=std::vector<std::uint32_t>{2U,4U,8U} || o.prefill_numerical_profile.has_value())
            throw std::invalid_argument("MTP cohort requests (at most three besides the positional prompt) require prefix "
                "windows over the row set 2,4,8, the draft chain, an input golden and one numerical profile");
        for(const auto& request:m.cohort)
            if(request.tokens.size()<3U || request.tokens.size()>4097U || !mtp_sha256_text(request.golden_sha256) || request.golden.empty() ||
               ((resolved || o.context_explicit) && (request.tokens.size()>o.context_tokens ||
                o.generate_tokens>o.context_tokens-request.tokens.size()+1U)))
                throw std::invalid_argument("MTP cohort request requires 3..4097 prompt tokens within the context and a pinned golden");
    }
}
// This is the HTTP adapter that uses the shared per-member projection fallback.
inline bool qwen_iu4_http_cohort(const Options& o) noexcept {
    return o.http_serve && o.http_batch && serve_route_cohort(o) &&
        o.mtp.enabled && o.mtp.cohort.empty() && o.vision_projector.empty() &&
        !o.session_live_control && !o.session_management_requested && !o.http_build_slots_at_admission;
}
inline void validate_onfly_i4_routes(const Options& o) {
    const bool cohort = !o.mtp.cohort.empty() || (o.http_serve && o.http_batch);
    const bool admitted_iu4 = o.qwen_decode_iu4 && o.turbo.single_row && qwen_iu4_http_cohort(o);
    onfly_i4::require_serial(o.turbo.active(), cohort && !admitted_iu4);
}
// A run builds its MTP target windows only outside a golden dump and outside a fixed single-request session
// (apps/hip_mtp_decode_bridge.hpp allocate_window, apps/hip_decode_token_main.cpp window_factory_for).
inline bool mtp_builds_target_windows(const Options& o) {
    return o.mtp.enabled && o.mtp.window_rows && o.mtp.golden_dump.empty() && (!o.session_mtp_fixed || o.http_serve);
}
inline void validate_resolved_mtp_cli(const Options& o) {
    validate_onfly_i4_routes(o);
    validate_mtp_cli(o,true);
    // Each refusal names the flags whose resolved option is still off (issue 758: the user adds exactly those).
    const auto missing=[](std::initializer_list<std::pair<bool,const char*>> terms) {
        std::string names;
        for(const auto& [present,flag]:terms) if(!present) names+=std::string(names.empty()?"":" ")+flag;
        return names;
    };
    if(o.mtp.enabled && o.mtp.window_rows) {
        const auto absent=missing({{o.deferred_moe_status,"--deferred-moe-status"},{o.virtual_q8_gdn_input,"--virtual-q8-gdn-input"},
            {o.prefetch_q8_gdn_input,"--prefetch-q8-gdn-input"},{o.virtual_q8_gdn_output,"--virtual-q8-gdn-output"},
            {o.wave8_q8_gdn_input,"--wave8-q8-gdn-input"},{o.wave8_q8_gdn_output,"--wave8-q8-gdn-output"}});
        if(!absent.empty())
            throw std::invalid_argument("MTP target windows require resolved D1 and explicit paired wave8 GDN configuration; missing "+absent);
    }
    // Without any A8 / Q5_1 union arithmetic the union is the exact grouped profile (hip_moe_experts_launcher.hpp
    // moe_exact_window_rows_profile): the moe-wave-rows D1 serial chain is all it needs.
    const bool exact_union=exact_moe_union_arithmetic(o) && o.moe_wave_rows;
    if(o.mtp.enabled && o.mtp.window_expert_union && !exact_union) {
        const auto absent=missing({{o.q4k_a8g32_gate_up,"--q4k-a8g32-gate-up"},{o.grouped_exact_q51_down,"--grouped-exact-q51-down"},
            {o.q51_slot_parallel_down,"--q51-slot-parallel-down"},{o.deferred_moe_status,"--deferred-moe-status"}});
        if(!absent.empty())
            throw std::invalid_argument("MTP window expert union requires resolved A8, grouped Q5_1, slot-parallel down and D1; missing "+absent);
    }
    // The window's hyper-mix rows exist only on the parallel/staged/fused typed-Q8 HC kernel with row and output
    // prefetch (known_hyper_rows_id); without it the window refused only after the model load (issue 758).
    // Runs that build no window (golden dump, fixed single-request session) keep their earlier admission.
    const bool builds_windows=mtp_builds_target_windows(o);
    if(builds_windows && o.mtp.window_hyper_mix && (!o.parallel_hyper_mix || !o.staged_hyper_projections ||
       !o.fused_staged_hyper_mix || !o.typed_hyper_projection || !o.prefetch_typed_hyper_rows || !o.prefetch_q8_hyper_output))
        throw std::invalid_argument("MTP window hyper-mix requires resolved --parallel-hyper-mix --staged-hyper-projections "
            "--fused-staged-hyper-mix --typed-fused-hyper-projections --prefetch-typed-hyper-rows --prefetch-q8-hyper-output");
    // Every window verifies its rows with the greedy multi-row head (hip_mtp_window_verifier.hip), which exists only on
    // the virtual Q8 LM head with row prefetch (known_head_id: prefetch8 load or wave8 marker). The server builds its
    // windows at startup and refused only after the model load ("known-window greedy rows require ..."); its automatic
    // owner receives the prefetch from the shared prompt organization, an explicit T must name it. The single-request
    // command keeps its existing rule here. Unset = automatic (spec::mtp_greedy_rows_mode): a file without that head
    // (a K-quant head, e.g. UD's Q6_K) keeps the per-row selectors, same tokens; "0" keeps them everywhere; an
    // explicit other value requires greedy rows and is refused here when the head cannot serve them.
    const bool multi_row_head=mtp_window_multi_row_head(o);
    if(builds_windows && strix::spec::mtp_greedy_rows_refused(
           strix::spec::mtp_greedy_rows_mode(strix::envcfg::text("STRIX_MTP_GREEDY_ROWS")),multi_row_head))
        throw std::invalid_argument(std::string("MTP target windows require resolved --virtual-q8-lm-head")+
            (o.http_serve?" --prefetch-q8-lm-head":"")+" (greedy window rows requested by STRIX_MTP_GREEDY_ROWS; "
            "unset selects per-row selectors on this head, 0 keeps them everywhere)");
}

// YaRN serving above the native extent (opt-in: explicit --rope-yarn). The position descriptor is already data in
// every cache identity (prefix entry namespace and session numerical config: session_numerical_config; cache family
// numerical contract), so a YaRN entry never meets a native one. Admitted: the single greedy HTTP MTP route and an
// explicit prefix state cache budget (the automatic budget declines "rotary-cache-unqualified" until a receipt row
// exists). Batch/cohort serving, sampling and session save/restore keep their named refusals.
// --http-batch VALUE selects the single-request route when the value the option parser reads is zero (any spelling).
inline bool http_batch_value_single(std::string_view value) noexcept {
    try { return parse_u64(value, "HTTP batch") == 0U; } catch (const std::exception&) { return false; }
}
inline bool pinned_http_single_route(const Options& o) noexcept {
    return o.http_serve && o.http_batch_explicit && !o.http_batch_cap && !o.http_batch && !o.session_live_control;
}
inline bool yarn_admitted_serving_flag(std::string_view flag) noexcept {
    for (const std::string_view admitted : {"--http-serve","--http-batch","--http-bind","--http-port","--http-model-id",
            "--http-api-key-file","--http-max-connections","--http-max-queue","--http-default-max-tokens",
            "--http-sse-keepalive","--http-sse-progress-interval","--http-stream-receipts","--http-capabilities",
            "--http-responses","--http-thinking-budget","--http-anthropic-thinking-budget",
            "--prefix-cache","--prefix-cache-host-bytes","--prefix-cache-dir","--prefix-cache-disk","--prefix-cache-disk-bytes",
            "--prefix-cache-every","--prefix-cache-block-rows","--prefix-cache-retention","--prefix-cache-staging-bytes",
            "--prefix-cache-inflight","--prefix-cache-durable"})
        if (flag == admitted) return true;
    return false;
}
inline std::string yarn_route_refusal(const Options& o) {
    if (o.session_options_requested || !o.session_save.empty() || !o.session_load.empty())
        return "YaRN with session save/restore not yet qualified";
    if (prefix_state_cache_requested(o) && !o.prefix_cache_host_bytes)
        return "YaRN prefix state cache requires an explicit --prefix-cache-host-bytes";
    if (!o.prefix_cache_then_prompts.empty()) return "YaRN prefix state cache follow-up prompts not yet qualified";
    if (o.http_serve && !o.mtp.enabled) return "YaRN HTTP serving requires the MTP route";
    if (o.http_batch || (o.http_serve && !pinned_http_single_route(o)))
        return "YaRN HTTP serving requires the single route --http-batch 0 (batch/cohort rotary sites not audited)";
    if (o.http_serve && o.http_sampling == "sample") return "YaRN HTTP sampling not supported (greedy only)";
    if (o.mtp.enabled) {
        if(o.rotary.factor()!=(o.context_tokens<=524288U?2U:4U))
            return "YaRN MTP requires f2 at C<=524288 and f4 at C<=1048576";
        if(!o.mtp.cohort.empty() || !o.mtp.copy_wide_rows.empty() || o.mtp.sample_options ||
            o.mtp.metadata_only || o.mtp.ngram_copy_edit)
            return "YaRN MTP cohort/wide/sampling/metadata routes are not supported";
        // Explicit qualification assets remain mandatory. Only this target organization is admitted.
        for(const auto& flag:o.supplied_options) {
            if(flag.starts_with("--mtp") || flag=="--prefix-batch-cert" || flag=="--rope-yarn" || flag=="--context" || flag=="--generate" ||
               flag=="--rtx-state-import-file" || flag=="--unqualified-context" || flag=="--print-effective-config" || flag=="--prompt-ids" ||
               flag=="--profile" || flag=="--allow-pending" || flag=="--prefill-moe-route-bf16" ||
               flag=="--optimization-profile" || flag=="--known-prefix-window" || flag=="--known-prefix-full-rows" ||
               flag=="--known-prefix-expert-union" || flag=="--known-window-router-rows" ||
               flag=="--known-prefix-prefill-rows" || flag=="--known-prefix-tail-rows" ||
               flag=="--known-prefill-workspace-budget" || flag=="--known-prefill-metadata-budget" ||
               flag=="--known-prefill-uma-budget" || flag=="--known-prefill-host-headroom" ||
               flag=="--known-prefix-workspace-budget-bytes" || flag=="--known-prefix-host-metadata-budget-bytes" ||
               flag=="--known-prefix-uma-budget-bytes" || flag=="--known-prefix-host-headroom-bytes") continue;
            if(yarn_admitted_serving_flag(flag)) continue;
            const std::array canonical_flags{
                "--parallel-hyper-mix","--staged-hyper-projections","--fused-staged-hyper-mix",
                "--typed-fused-hyper-projections","--prefetch-typed-hyper-rows","--prefetch-q8-hyper-output",
                "--lane-chain-hyper-output","--prefetch-q8-qsa-input","--parallel-moe-router","--wave-moe-router-topk",
                "--virtual-q8-gdn-input","--prefetch-q8-gdn-input","--virtual-q8-gdn-output","--deferred-moe-status",
                "--prefetch-q8-shared-expert","--q4k-a8g32-gate-up","--grouped-exact-q51-down","--virtual-q8-lm-head",
                "--q51-slot-parallel-down","--batched-moe-activation","--wave8-q8-gdn-input","--wave8-q8-gdn-output",
                "--prefetch-q8-lm-head","--wave8-q8-lm-head","--wave8-q8-qsa-output","--execution-mode","--residency",
                "--numerical-profile","--prefill-numerical-profile","--known-prefix-output-policy"};
            if(std::find(canonical_flags.begin(),canonical_flags.end(),flag)!=canonical_flags.end()) continue;
            return "YaRN MTP explicit target override not supported: "+flag;
        }
    } else if(o.mtp.supplied) return "YaRN MTP parameters require --mtp";
    if (o.teacher_forced_score) return "YaRN with teacher scoring not yet qualified";
    if (o.execution.mode != DecodeExecutionMode::eager || o.gdn_islands || o.prepared_eager)
        return "YaRN graph capture path not yet qualified";
    if (o.attention_kv_storage != AttentionKvStorage::bf16) return "YaRN requires BF16 KV storage";
    if (o.prompt_lookup || o.prefix_cache_roundtrip || !o.serving_prefix_files.empty() ||
        !o.raw_recording_path.empty() || !o.validation_final_state_path.empty() || !o.reference_path.empty())
        return "YaRN requires plain serial CLI without cache, replay or recording";
    if(o.mtp.enabled && ((o.numerical_profile_explicit && o.numerical_profile!=DecodeNumericalProfile::hc_splitk_f32_q51_q80_a8_down_q5k_a8_gateup_dense_a8_v1) ||
        (o.prefill_numerical_profile && *o.prefill_numerical_profile!=DecodeNumericalProfile::fast_prefill_f16wmma_v1) ||
        (o.supplied_options.contains("--known-prefix-output-policy") && o.known_prefix_output_policy!=KnownWindowOutputPolicy::terminal_row)))
        return "YaRN MTP explicit target profile/output policy differs from the closed organization";
    if ((!o.mtp.enabled && (o.any_low_level_flag || o.route_owned || o.known_prefix_window || o.numerical_profile_explicit ||
        o.prefill_numerical_profile)) || o.residency != HipModelResidencyMode::registered_file_mapping ||
        o.execution.integer_head != DecodeIntegerHead::none || o.ple_cache_rows ||
        !o.dense_q6p_pack_path.empty() || !o.dense_trellis_pack_path.empty())
        return "YaRN explicit execution route not yet qualified";
    return {};
}
// Replication is a qualification arm. Implicit FAST speculation and automatic
// slot sizing retain the original single drafter and its memory footprint.
[[nodiscard]] inline bool replicate_dflash_slot(const Options& o, bool parallel) noexcept {
    return o.http_serve && !o.baseline && o.dflash_speculate && o.http_batch_explicit &&
           o.http_batch_cap > 1U && !parallel;
}

// Qualification live controls own their deliberate never-captured continuation only.
inline std::uint64_t ordinary_http_batch_slots(const Options& options) {
    return options.http_serve && !options.session_live_control ? options.http_batch : 0U;
}
// The tiled MTP driver runs R1 targets to completion one at a time in both
// entry points. Prompt and verify windows have their own arenas.
inline bool mtp_serial_scratch_pool(const Options& o) {
    return o.product_profile.profile == profile::Name::standard && !o.baseline &&
        o.rotary.mode() == RotaryMode::native && mtp_tiled_prompt(o) &&
        (ordinary_http_batch_slots(o) || !o.mtp.cohort.empty()) &&
        strix::envcfg::flag("STRIX_MTP_SERIAL_SCRATCH_POOL", true);
}
// STRIX_BATCH_PROMPT_SMALL=1 opts in (HTTP batch runners and CLI cohorts). Default off: under several queued long
// prompts tail-size units delayed first tokens (TTFT p50 +37 % at 4, +60 % at 8 concurrent 8.5K prompts).
inline bool batch_prompt_small(const Options&) {
    const char* value = ::strix::levers::raw("STRIX_BATCH_PROMPT_SMALL");
    return value && value[0] == '1';
}
// Cache controls own storage policy, never numerical routing or tail selection.
inline unsigned prefix_batch_cert_execution_mode(const Options& o) {
    return o.cache_activation->automatic_path ? o.cache_activation->cert_effective : o.prefix_batch_cert;
}
// Startup observer ownership is independent of storage admission and rollback.
// Match the upstream tiled route, including plain CLI, and final-only diagnostics.
inline bool cache_startup_observer_required(const Options& o, bool import_export, bool prompt_digest) {
    return cache_observer_required(o.known_prefix_prefill_rows && o.known_prefix_window,
        import_export, prompt_digest || ::strix::levers::raw("STRIX_FINAL_STATE_DIGEST"));
}
inline bool automatic_cache_work(const Options& o) {
    const auto& a=*o.cache_activation;
    return a.automatic_path && (a.automatic_qualified || a.contract_admitted) &&
        a.prefix_requested && a.suppression.empty();
}
inline bool operational_session_option(std::string_view flag) {
    flag = flag.substr(0, flag.find('='));
    return flag == "--prefix-cache-inflight" || flag == "--prefix-cache-disk" || flag == "--prefix-cache-durable" ||
        flag == "--prefix-batch-cert" || flag == "--prefix-cache-staging-bytes" || flag == "--prefix-cache" || flag == "--prefix-cache-retention" || flag == "--session-cache" || flag == "--session-disk" || flag == "--session-dir" ||
        flag == "--session-ram-bytes" || flag == "--session-disk-bytes" ||
        flag == "--session-max-parked" || flag == "--session-capture-host-bytes";
}
// One strict policy parser for CLI-only paths and effective-config resolution.
template<class Lookup>
inline void apply_prefix_cache_environment(Options& o, Lookup lookup) {
    const auto toggle=[&](bool& target,const char* flag,const char* env,std::string* source=nullptr) {
        if(o.supplied_options.contains(flag)) {if(source) *source="cli";return;}
        if(const auto v=lookup(env)) {
            if(*v!="0" && *v!="1" && *v!="off" && *v!="on")
                throw std::invalid_argument(std::string(env)+" requires 0|1|on|off");
            target=*v=="1" || *v=="on";
            if(source) *source="env";
        }
    };
    toggle(o.prefix_cache_inflight,"--prefix-cache-inflight","STRIX_PREFIX_CACHE_INFLIGHT",&o.prefix_cache_inflight_source);
    toggle(o.prefix_cache_disk,"--prefix-cache-disk","STRIX_PREFIX_CACHE_DISK");
    toggle(o.prefix_cache_durable,"--prefix-cache-durable","STRIX_PREFIX_CACHE_DURABLE");
    if (const auto v=lookup("STRIX_PREFIX_FAIR_RECLAIM_IDLE")) o.prefix_fair_reclaim_idle=*v!="0";
    const auto batch_mode=[](std::string_view v) -> unsigned {
        if(v=="0" || v=="off") return 0;
        if(v=="1" || v=="l0") return 1;
        if(v=="capture") return 2;
        if(v=="l1") return 3;
        throw std::invalid_argument("prefix batch certification requires 0|1|capture|l0|l1");
    };
    bool cert_from_environment=false;
    if (!o.supplied_options.contains("--prefix-batch-cert"))
        if(const auto v=lookup("STRIX_PREFIX_BATCH_CERT")) {
            o.prefix_batch_cert=batch_mode(*v); cert_from_environment=true;
        }
    // Reporting retains the request before legacy baseline suppression. This
    // parser is also reapplied during resolution after the raw mode was cleared.
    if(!o.cache_activation->cert_policy_parsed || cert_from_environment) {
        o.cache_activation=std::make_shared<CachePolicyActivation>(*o.cache_activation);
        o.cache_activation->cert_requested=o.prefix_batch_cert;
        o.cache_activation->cert_policy_parsed=true;
    }
    if(o.baseline) o.prefix_batch_cert=0;
    if (!o.supplied_options.contains("--prefix-cache")) {
        if (const auto v = lookup("STRIX_PREFIX_CACHE")) {
            if (*v != "0" && *v != "1" && *v != "on" && *v != "off" && *v != "contract")
                throw std::invalid_argument("STRIX_PREFIX_CACHE requires 0|1|on|off|contract");
            o.prefix_cache_contract = *v == "contract";
            o.prefix_cache = *v == "1" || *v == "on" || o.prefix_cache_contract;
        }
    }
    if (!o.supplied_options.contains("--prefix-cache-retention"))
        if (const auto v = lookup("STRIX_PREFIX_CACHE_RETENTION")) o.prefix_cache_retention = *v;
    if (!o.supplied_options.contains("--prefix-cache-staging-bytes"))
        if (const auto v=lookup("STRIX_PREFIX_CACHE_STAGING_BYTES"))
            o.prefix_cache_staging_bytes=parse_u64(*v,"prefix cache staging bytes");
    if (o.prefix_cache_retention != "fair" && o.prefix_cache_retention != "lru")
        throw std::invalid_argument("prefix cache retention requires fair|lru");
    if (const auto v = lookup("STRIX_BASELINE"); v && *v == "1") o.baseline = true;
    if(o.baseline) o.prefix_batch_cert=0;
    if (o.baseline) o.prefix_cache_retention = "lru";
    if (o.baseline) {o.prefix_cache_inflight=false;o.prefix_cache_durable=false;o.prefix_cache_inflight_source="baseline";}
    if (!o.prefix_cache) {
        // Joining follows the cache's own enablement: no cache, no joining.
        o.prefix_cache_inflight=false; o.prefix_cache_inflight_source="prefix-cache-off";
        o.prefix_cache_host_bytes = 0; o.prefix_cache_dir.clear(); o.prefix_cache_block_rows = 0;
        o.prefix_cache_disk_bytes_explicit = false; o.prefix_cache_every_explicit = false;
        // The OFF control keeps the turn list of a CLI MTP run: the same turns run without a store. Other routes
        // have no cache-less turn loop and drop the list.
        if (!mtp_cli_cache_followups(o)) o.prefix_cache_then_prompts.clear();
        o.prefix_cache_source = "off"; o.prefix_cache_reason = "disabled";
    }
}

inline std::vector<std::uint64_t> read_teacher_logits_rows(std::istream& input) {
    std::vector<std::uint64_t> rows;
    while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
        if (rows.size() == 65536U)
            throw std::invalid_argument("teacher logits rows file must list 1..65536 positions");
        // C++20 array extraction reads at most 20 characters plus the terminator.
        // Reject a longer word before consuming or allocating its remaining bytes.
        char word[21]{};
        input >> word;
        const auto next = input.peek();
        if (next != std::char_traits<char>::eof() && !std::isspace(static_cast<char>(next), input.getloc()))
            throw std::invalid_argument("teacher logits rows must be ascending decimal positions");
        const std::string_view token(word);
        std::uint64_t row = 0;
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), row);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() ||
            (!rows.empty() && row <= rows.back()))
            throw std::invalid_argument("teacher logits rows must be ascending decimal positions");
        rows.push_back(row);
    }
    if (input.bad()) throw std::invalid_argument("cannot read teacher logits rows file");
    if (rows.empty()) throw std::invalid_argument("teacher logits rows file must list 1..65536 positions");
    return rows;
}

// The serve options a --serve-config file may set for this CLI (src/serve/serve_config.cpp expands them in front of
// the command line; the parser below validates and resolves them exactly as the equivalent flags).
inline std::span<const strix::serve::config_file::Option> hip_serve_config_options() {
    using strix::serve::config_file::Kind;
    static constexpr strix::serve::config_file::Option table[] = {
        {"context", "--context", Kind::value}, {"deploy", "--deploy", Kind::value}, {"pair_form", "--pair-form", Kind::value},
        {"pair_mode", "--pair-mode", Kind::value},
        {"residency", "--residency", Kind::value},
        {"moe_topk", "--moe-topk", Kind::value},
        {"moe_norm_scale", "--moe-norm-scale", Kind::value, 0, {}, "--moe-topk"},
        {"mtp_bundle", "--mtp-bundle", Kind::path}, {"release_manifest", "--release-manifest", Kind::path},
        {"model_retained_budget", "--model-retained-budget", Kind::value}, {"model_setup_peak_budget", "--model-setup-peak-budget", Kind::value},
        {"prefill.exact_fp16", "--prefill-exact-fp16", Kind::flag, 0, "--config"},
        {"prefill.disable", "--prefill-disable", Kind::list, ',', "--config"},
        {"http.serve", "--http-serve", Kind::flag}, {"http.port", "--http-port", Kind::value}, {"http.bind", "--http-bind", Kind::value},
        {"http.q8_decode_layout", "--q8-decode-layout", Kind::value},
        {"http.model_id", "--http-model-id", Kind::value}, {"http.api_key_file", "--http-api-key-file", Kind::path},
        {"http.batch", "--http-batch", Kind::value}, {"http.slot_build", "--http-slot-build", Kind::value},
        {"http.max_queue", "--http-max-queue", Kind::value},
        {"http.max_connections", "--http-max-connections", Kind::value}, {"http.default_max_tokens", "--http-default-max-tokens", Kind::value},
        {"http.default_temperature", "--http-default-temperature", Kind::value}, {"http.default_top_k", "--http-default-top-k", Kind::value},
        {"http.default_top_p", "--http-default-top-p", Kind::value}, {"http.default_min_p", "--http-default-min-p", Kind::value},
        {"http.sampling", "--http-sampling", Kind::value}, {"http.sse_keepalive", "--http-sse-keepalive", Kind::value},
        {"http.sse_progress_interval", "--http-sse-progress-interval", Kind::value},
        {"http.responses", "--http-responses", Kind::on_off}, {"http.capabilities", "--http-capabilities", Kind::on_off},
        {"http.stream_receipts", "--http-stream-receipts", Kind::on_off}, {"http.constraints", "--http-constraints", Kind::on_off},
        {"http.logprobs", "--http-logprobs", Kind::on_off}, {"http.logit_transforms", "--http-logit-transforms", Kind::on_off},
        {"http.thinking_budget", "--http-thinking-budget", Kind::on_off}, {"http.selection_mtp", "--http-selection-mtp", Kind::on_off},
        {"http.selection_fast", "--http-selection-fast", Kind::on_off},
        {"kv", "--kv", Kind::value, 0, "--attention-kv-storage"},
    };
    return table;
}

enum class DecodeAssets { verify, defer };

// The spelling of the admitted execution of one Qwen HIP prefill (strix::profile::ladder_execution): backend, device
// product identity, priced workload (prompt, context capacity, one lane, prefill chunk and rows, generated tokens) and
// the effective timing settings outside the lever table. Empty while the device product or the prompt is unknown
// (no ordinary timing row decides such a run).
inline std::string qwen_ladder_execution(const Options& o, std::uint64_t prompt_tokens) {
    const std::uint64_t capacity = std::max<std::uint64_t>(o.context_tokens, prompt_tokens);
    const auto chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        o.known_prefix_prefill_rows ? o.known_prefix_prefill_rows : prompt_tokens, 0xFFFFFFFFULL));
    const std::string settings = "rotary-factor=" + std::to_string(o.rotary.factor()) + "|mtp=" + (o.mtp.enabled ? "1" : "0");
    return strix::profile::ladder_execution({"hip", o.profile_device_product,
        {prompt_tokens, capacity, 1U, chunk, chunk, 0U, 0U, static_cast<std::uint32_t>(o.generate_tokens)}, settings});
}
// The promotion key of the same prefill: the same backend, device product, workload and settings, plus the run scope
// (pack, route, ranks) held in Options::promotion. Empty while the scope is unknown (promotion row cannot decide).
inline std::string qwen_promotion_execution(const Options& o, std::uint64_t prompt_tokens) {
    if (!o.promotion.known()) return {};
    const std::uint64_t capacity = std::max<std::uint64_t>(o.context_tokens, prompt_tokens);
    const auto chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        o.known_prefix_prefill_rows ? o.known_prefix_prefill_rows : prompt_tokens, 0xFFFFFFFFULL));
    const std::string settings = "rotary-factor=" + std::to_string(o.rotary.factor()) + "|mtp=" + (o.mtp.enabled ? "1" : "0");
    return strix::profile::ladder_promotion_execution({"hip", o.profile_device_product,
        {prompt_tokens, capacity, 1U, chunk, chunk, 0U, 0U, static_cast<std::uint32_t>(o.generate_tokens)}, settings,
        o.promotion.scope()});
}
// Whether this run spells the promotion key: a sealed promotion row of the Qwen ladder, or STRIX_PROMOTION_KEY=1.
inline bool qwen_promotion_key_wanted(strix::profile::Name tier) {
    const char* request = strix::profile::promotion_key_request();
    return (request && std::string_view(request) == "1") ||
        std::any_of(std::begin(strix::qwen::profile::ladder_rows), std::end(strix::qwen::profile::ladder_rows),
            [tier](const auto& row) {
                using strix::profile::Name;
                return !row.promotion.empty() && (row.tier == tier || (tier == Name::turbo && row.tier == Name::fast));
            });
}
// The served single route (--http-serve resolved to http_batch == 0, no cohort) of the onfly IU4 arm. The copies are a
// process-wide address-keyed registry (q6p::iu4::register_tensor, src/hip_qwen_onfly_i4.cpp) filled at load, before any
// runner exists; the served request (hip_mtp_decode_bridge.hpp ordinary_request: run_tiled_mtp_prompt + the same
// HipMtpGreedyRuntime::cycle) launches the same projections as the CLI MTP run, so every request sees the load's choice.
inline bool qwen_decode_iu4_served_single(const Options& o) noexcept {
    return o.http_serve && !o.http_batch && o.mtp.cohort.empty();
}
// The decline reason the served route states for the IU4 arm ("" when the route is the CLI or the served single route).
inline std::string qwen_decode_iu4_served_decline(const Options& o) {
    if (!o.mtp.cohort.empty())
        return "MTP cohort windows read the IU4 copies in rows the onfly INT4 serial-equivalence gate does not cover "
               "(onfly_i4::require_serial)";
    if (o.http_serve && o.http_batch)
        return "batched HTTP serving (http_batch " + std::to_string(o.http_batch) + ") retains the native default; "
               "explicit IU4 needs shared text serving with native MTP";
    return {};
}
// The IU4 arm admits native MTP and HTTP. Batched HTTP requires explicit IU4 admission.
// The calibrated decode_q4 arm keeps its separate CLI qualification.
inline bool qwen_decode_q4_cli(const Options& o, bool onfly_iu4 = false, bool explicit_iu4 = false) {
    const char* registry = strix::profile::environment(o.product_profile_inputs.env, "STRIX_Q6P");
    const bool served = onfly_iu4 && (qwen_decode_iu4_served_single(o) ||
        (explicit_iu4 && qwen_iu4_http_cohort(o)));
    return (!registry || registry[0] != '0') && (!o.http_serve || served) && !o.deployment_spec && o.mtp.cohort.empty() &&
        (o.generate_tokens > 0U || served) &&
        !o.baseline && o.optimization_profile == OptimizationProfile::automatic && !o.any_low_level_flag &&
        (!o.route_owned || (onfly_iu4 && o.mtp.enabled &&
            !(served ? o.route_owned_beyond_serve : o.route_owned_beyond_mtp))) && !o.prompt_lookup &&
        (!o.teacher_forced_score || (onfly_iu4 && !o.teacher_prompt_route && !o.known_prefix_window)) &&
        !o.numerical_profile_explicit &&
        !o.session_options_requested && o.session_save.empty() && o.session_load.empty() && !o.rtx_state_import &&
        !prefix_state_cache_requested(o) &&
        o.dense_q6p_pack_path.empty() && o.dense_trellis_pack_path.empty() &&
        o.rotary.mode() == RotaryMode::native && o.execution.mode == DecodeExecutionMode::eager &&
        // The IU4 copies replace dense weight reads only; the attention KV form (BF16 or kv-int8-tok-v1) composes with
        // them (the joint TURBO 4-bit dense + int8 KV). The calibrated decode_q4 / q6p arms keep the native KV.
        (onfly_iu4 || !o.kv_request.value || *o.kv_request.value == session::kv_precision::Precision::bf16) &&
        (!o.mtp.enabled || (o.mtp_native_bundle && o.mtp.draft_chain && o.mtp.window_prefix &&
            !o.mtp.metadata_only && !o.mtp.draft_exact && !mtp_sampling(o.mtp)));
}
inline std::filesystem::path qwen_decode_q4_sidecar(const std::string& model_path) {
    auto pack = std::filesystem::path(model_path);
    return pack.replace_extension(strix::kQwenDecodeQ4Suffix);
}

// Price plain C1 decode with the preset's native KV and calibrated weight overlay.
// The prefill tile is outside this timing segment. Decode reads one row per step.
inline std::string qwen_decode_promotion_execution(const Options& o, std::uint64_t prompt_tokens,
    const strix::profile::turbo::Weights& weights, std::string_view q4_pack = {}) {
    namespace p = strix::profile;
    if (!o.promotion.known() || !p::full_device_product("hip", o.profile_device_product) ||
        o.promotion.route != "cli" || !p::model_preset() ||
        weights.effective != p::turbo::Source::converted || o.mtp.enabled || !o.mtp.cohort.empty() ||
        o.http_serve || o.deployment_spec || o.generate_tokens != 256U || prompt_tokens == 0 ||
        prompt_tokens > 8192U - 256U || (o.context_explicit && o.context_tokens != 8192U) ||
        o.baseline || o.optimization_profile != OptimizationProfile::automatic || o.any_low_level_flag ||
        o.route_owned || o.prompt_lookup || o.teacher_forced_score || o.prefill_exact_fp16 || o.prefill_disabled ||
        o.prefill_numerical_profile ||
        (o.kv_request.value && *o.kv_request.value != session::kv_precision::Precision::bf16) ||
        o.numerical_profile_explicit || !o.dense_q6p_pack_path.empty() ||
        !o.dense_trellis_pack_path.empty() || o.rotary.mode() != RotaryMode::native ||
        o.execution.mode != DecodeExecutionMode::eager)
        return {};
    const auto overlay = onfly_i4::resolve(o.turbo_request,
        [&](const char* key) { return p::environment(o.product_profile_inputs.env, key); },
        onfly_i4::Source::converted, weights.pack);
    const auto overlay_sha = model_content_identity_hex(pack_content_identity(overlay.pack));
    std::string settings = "kv=bf16|mtp=0|overlay=" + overlay_sha + "|groups=" +
        std::to_string(overlay.groups) + "|keep=" + overlay.keep_hex() + "|iu4-reduction=" +
        std::string(core::iu4_rows::row_reduction_contract(overlay.row_reduction.effective)) + "|iu4-decode=" +
        std::string(core::iu4_rows::single_decode_policy_name(overlay.row_decode.effective));
    if (!q4_pack.empty()) settings += "|decode-q4=" + std::string(q4_pack);
    return p::ladder_promotion_execution({"hip", o.profile_device_product,
        {prompt_tokens, 8192U, 1U, 1U, 0U, 1U, 0U, static_cast<std::uint32_t>(o.generate_tokens)},
        settings, o.promotion.scope()});
}

// The profile of one prefill of `prompt_tokens`: the CLI prompt, or one HTTP request's prompt (same code, same
// regime: phase, prompt length as context, one lane, device class, execution key).
inline strix::qwen::profile::Resolution resolve_request_product_profile(const Options& o, std::uint64_t prompt_tokens) {
    const std::string execution = qwen_ladder_execution(o, prompt_tokens);
    auto inputs = o.product_profile_inputs;
    if (prompt_tokens != 0) inputs.max_prompt_tokens = prompt_tokens;
    const std::string promotion_execution = qwen_promotion_execution(o, prompt_tokens);
    inputs.regime = strix::profile::Regime{strix::profile::Phase::prefill, prompt_tokens, 1, o.profile_device_class, execution};
    inputs.regime.promotion_execution = promotion_execution;
    auto resolution = strix::qwen::profile::resolve_requested(o.product_profile_requested, inputs);
    if (!resolution.is_turbo()) return resolution;
    // The decode promotion rows are priced with native KV: a TURBO run on the int8 tier default takes them as an
    // explicit --kv int8 run does (not at all).
    if (qwen_tier_kv(o, resolution.profile).changes_output()) return resolution;
    const auto decode_execution = qwen_decode_promotion_execution(o, prompt_tokens, resolution.weights);
    if (decode_execution.empty()) return resolution;
    inputs.decode_regime = strix::profile::Regime{strix::profile::Phase::decode, prompt_tokens, 1, o.profile_device_class};
    inputs.decode_regime->promotion_execution = decode_execution;
    std::string decode_q4_execution, decode_q4_identity;
    if (qwen_decode_q4_cli(o)) {
        const auto pack = qwen_decode_q4_sidecar(o.model_path);
        std::error_code ec;
        if (std::filesystem::is_regular_file(pack, ec)) {
            decode_q4_identity = model_content_identity_hex(pack_content_identity(pack));
            decode_q4_execution = qwen_decode_promotion_execution(o, prompt_tokens, resolution.weights, decode_q4_identity);
            inputs.decode_q4_regime = *inputs.decode_regime;
            inputs.decode_q4_regime->promotion_execution = decode_q4_execution;
        }
    }
    resolution = strix::qwen::profile::resolve_requested(o.product_profile_requested, inputs);
    if (const auto* row = resolution.find("decode_q4"); row && row->value == "1")
        resolution.decode_q4_pack_identity = std::move(decode_q4_identity);
    return resolution;
}

// The server prepares the short-prompt arithmetic owners at load. Only the
// profile-owned defaults may be withdrawn when a particular prompt is longer.
inline bool request_prefill_default(const qwen::profile::Resolution& profile, std::string_view name) {
    const auto* row = profile.find(name);
    return row && strix::profile::applied(row->status) && !row->cli_override &&
        row->value != row->lever->builtin && row->value != row->lever->off;
}

inline RequestPrefillPolicy admitted_prefill_policy(const Options& o) {
    return {o.resolved_prefill_option_mask.value_or(0U), o.resolved_qsa_prefill_budget.value_or(0U),
        o.prefill_moe_route_bf16 || (o.prompt_moe_components & kFastPrefillMoeKQuantRoute16) != 0U};
}

inline RequestPrefillPolicy resolve_http_prefill_policy(const Options& o, std::uint64_t prompt_tokens) {
    auto policy = admitted_prefill_policy(o);
    if (!o.http_serve) return policy;
    const auto request = resolve_request_product_profile(o, prompt_tokens);
    const auto withdrawn = [&](std::string_view name) {
        return request_prefill_default(o.product_profile, name) && !request_prefill_default(request, name);
    };
    if (withdrawn("qsa_budget")) policy.qsa_budget = 0U;
    if (withdrawn("gdn_fp16_chunk"))
        policy.option_mask = normalize_prefill_options(policy.option_mask & ~prefill_option_bit(PrefillOption::gdn_fp16_chunk));
    if (withdrawn("moe_route_bf16") && !o.prompt_moe_wmma_bf16) policy.moe_route_bf16 = false;
    if (qwen_lever::prompt_moe_wmma_request_withdrawn(o.prompt_moe_wmma_auto_selected, prompt_tokens))
        policy.moe_kquant_wmma = false;
    return policy;
}

// EXACT (--profile exact) runs the dense-a8 reference prefill: the product profile's prefill_f16wmma row resolved
// to its off value. The one reading of that row, shared by the CLI prompt route, the HTTP route and the YaRN route.
inline bool product_profile_prefill_f16_off(const Options& o) {
    const auto* row = o.product_profile.find("prefill_f16wmma");
    return row && strix::profile::applied(row->status) && row->value == row->lever->off;
}

// The served form (--http-serve) has no known prompt for the resolver to size a context from, so an explicit capacity
// other than the qualified 8192 implies --unqualified-context, as the CLI resolver decides beyond 8192.
inline bool served_context_implies_unqualified(const Options& o) {
    return o.http_serve && o.context_explicit && o.context_tokens != 8192U && !o.unqualified_context;
}

// Quality tier of the run (product profile, `--profile`; none = the FAST preset) for the capability default.
inline qwen_lever::Tier lever_tier(strix::profile::Name tier) noexcept {
    switch (tier) {
    case strix::profile::Name::standard: return qwen_lever::Tier::exact;
    case strix::profile::Name::quality: return qwen_lever::Tier::quality;
    case strix::profile::Name::turbo: return qwen_lever::Tier::turbo;
    case strix::profile::Name::fast: break;
    }
    return qwen_lever::Tier::fast;
}

// Peek only after the server config has expanded. Later CLI flags take precedence.
[[nodiscard]] inline std::optional<deploy::resident::Form> pair_form_option(int argc, char* const* argv) {
    std::optional<deploy::resident::Form> form;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg != "--pair-form" && !arg.starts_with("--pair-form=")) continue;
        const auto value = arg == "--pair-form" ?
            (i + 1 < argc ? std::string_view(argv[++i]) : std::string_view{}) : arg.substr(12);
        deploy::resident::Request request;
        deploy::resident::apply_field(request, "--pair-form", value);
        form = request.form;
    }
    return form;
}

// The route inputs of a command line before drafter discovery, read with the option parser's spellings: --http-serve,
// --http-batch VALUE (the parser's numeric reading; an unreadable value is left to the parser's refusal),
// --rtx-state-import, --rtx-state-import-file FILE, --session-live-control and --pair-form. Only these fields are set;
// http_route_known_single reads them exactly as it reads the fully parsed options.
[[nodiscard]] inline Options http_route_options(int argc, char* const* argv) {
    Options o;
    o.pair_form = pair_form_option(argc, argv);
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--http-serve") o.http_serve = true;
        else if (arg == "--rtx-state-import" || arg == "--rtx-state-import-file") o.rtx_state_import = true;
        else if (arg == "--rtx-prefill") {
            o.rtx_state_import = true;
            if (i + 1 < argc) ++i;
        }
        else if (arg == "--session-live-control") o.session_live_control = true;
        else if (arg == "--http-batch" || arg.starts_with("--http-batch=")) {
            const auto value = arg == "--http-batch" ? (i + 1 < argc ? std::string_view(argv[++i]) : std::string_view{})
                                                     : arg.substr(13);
            std::uint64_t cap = 0U;
            try { cap = parse_u64(value, "HTTP batch"); } catch (const std::exception&) { continue; }
            o.http_batch_explicit = true;
            o.http_batch_cap = cap ? 1U : 0U;  // zero or not is all the route reads before the fit
        }
    }
    return o;
}

// The two raw environment reads of parse_options. They stay in this header, as written before the parser moved out
// of line, so the per-file raw getenv count of the layering ratchet (tools/ci/check_layering.py) is unchanged.
inline const char* parse_options_speculation_environment() {
    return strix::envcfg::lookup_unrecorded(strix::session::speculation_environment);
}
inline std::optional<std::string_view> parse_options_prefix_cache_environment(const char* name) {
    if (const char* v = strix::envcfg::lookup_unrecorded(name)) return v;
    return std::nullopt;
}

// parse_options is defined out of line in apps/hip_decode_options.cpp, so an edit to the parser rebuilds that one
// file instead of every translation unit that includes this header. Its body reads build capabilities
// (STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME and its default, STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS), so the file is
// compiled once per capability set (cmake/StrixQwenServe.cmake: strix_qwen_cli_options, strix_qwen_cli_options_a8,
// strix_qwen_cli_options_hip) and the set is part of the symbol name: a caller built with one set cannot link the
// parser of another, it fails at link time instead of parsing with the wrong capabilities.
#if !defined(STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME)
#define STRIX_DECODE_CLI_BUILD_A8 a8none
#elif STRIX_Q4K_A8_RUNTIME_DEFAULT != 0
#define STRIX_DECODE_CLI_BUILD_A8 a8on
#else
#define STRIX_DECODE_CLI_BUILD_A8 a8off
#endif
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
#define STRIX_DECODE_CLI_BUILD_TRELLIS trellis
#else
#define STRIX_DECODE_CLI_BUILD_TRELLIS notrellis
#endif
#define STRIX_DECODE_CLI_BUILD_JOIN2(a, b) build_##a##_##b
#define STRIX_DECODE_CLI_BUILD_JOIN(a, b) STRIX_DECODE_CLI_BUILD_JOIN2(a, b)
#define STRIX_DECODE_CLI_BUILD STRIX_DECODE_CLI_BUILD_JOIN(STRIX_DECODE_CLI_BUILD_A8, STRIX_DECODE_CLI_BUILD_TRELLIS)
inline namespace STRIX_DECODE_CLI_BUILD {
Options parse_options(
    int argc,
    char** argv, bool defer_qpf2k_defaults = false, std::string bundle_path = {},
    DecodeAssets assets = DecodeAssets::verify, std::string_view device_class = {}, std::string_view device_product = {});
}  // inline namespace STRIX_DECODE_CLI_BUILD

// Both generation entry points bind the TOML for the admitted target contract.
inline void resolve_mtp_decode_policies(Options& o, const ModelContract& model) {
    auto& m = o.mtp;
    m.decode_policy = {};
    m.shared_decode_policy = {};
    if (!m.enabled || !m.draft_chain || !m.window_prefix || m.metadata_only || m.draft_exact ||
        o.baseline || o.session_mtp_fixed || o.rotary.mode() != RotaryMode::native || mtp_sampling(m))
        return;

    const auto tier = o.product_profile_requested;
    const bool candidate = (tier == qwen::profile::Name::fast || tier == qwen::profile::Name::turbo) &&
        strix::envcfg::flag("STRIX_MTP_DECODE_POLICY", false);
    // Keep the old explicit opt-in as an alias, now resolving the loaded model's rows.
    const bool legacy = strix::envcfg::flag("STRIX_MTP_FLASH_POLICY", false);
    if (!candidate && !legacy) return;

    const auto declaration = spec::mtp_decode_declaration(model.name);
    m.shared_decode_policy = spec::mtp_decode_policy(declaration, o.profile_device_class, 2U, true, true);
    const bool solo = m.cohort.empty() && (!o.http_serve || o.http_batch == 0U);
    m.decode_policy = solo ? spec::mtp_decode_policy(declaration, o.profile_device_class, 1U, true, true)
                           : m.shared_decode_policy;
    const bool confidence = strix::envcfg::flag("STRIX_MTP_DECODE_CONFIDENCE", true) &&
        (!legacy || strix::envcfg::flag("STRIX_MTP_FLASH_CONFIDENCE", true));
    const bool vocabulary = strix::envcfg::flag("STRIX_MTP_DECODE_VOCAB", true) &&
        (!legacy || strix::envcfg::flag("STRIX_MTP_FLASH_VOCAB", true));
    for (auto* policy : {&m.decode_policy, &m.shared_decode_policy}) {
        if (!confidence) {
            policy->confidence_cut.reset();
            policy->depth1_confidence_cut.reset();
        }
        if (!vocabulary) {
            policy->proposal_vocabulary_rows = 0U;
            policy->proposal_q4_0 = false;
        }
    }
}

inline constexpr std::string_view validated_model_content_identity =
    "3726d6f0d9ba30b9d655ba303595118941baeca5e6945fc8785f938e0f5455e4";

// Concurrent submission is an ordinary CPU-output generation default only (one predicate for every profile path).
// Explicit options are never disabled to make a request eligible. The caller excludes diagnostic target-input export,
// which is not in Options.
inline bool ordinary_cpu_generation(const Options& options, bool permit_generation_defaults) {
    return permit_generation_defaults && options.generate_tokens && !options.tokens.empty() &&
        !options.mtp.enabled && options.serving_prefix_files.empty() && !options.prompt_lookup && !options.known_prefix_window &&
        !options.prefix_cache_roundtrip && options.raw_recording_path.empty() && !options.gpu_greedy_token &&
        options.logprob_token_ids.empty() && !options.device_queue_trace && !options.moe_token_cost_policy && !options.ranked_moe_router_topk &&
        options.offline_tuning_cache_path.empty() && options.offline_compile_provenance_path.empty() &&
        options.gdn_recurrent_layout == HipGdnRecurrentLayout::baseline &&
        options.gdn_recurrent_storage == GdnRecurrentStorage::key_value &&
        !options.qsa_hierarchical_selection && options.qsa_gqa_heads_per_block == 1 &&
        !options.prefetch_hc_projection_next_tile && !options.prefetch_q8_lm_head && !options.wave8_q8_lm_head &&
        !options.wave8_q8_qsa_output;
}
// The receipt is model data. The explicit FAST capability set uses it to select
// the qualified prompt options alongside the A8 routed set and split-K HC.
inline bool qwen_fast_gate_v2(const ModelContract& model) noexcept { return !model.fast_gate_v2.empty(); }

// The FAST tier's default column is the gate v2 column (A8 routed gate/up + grouped Q5_1 down + split-K HC, FP16
// eight-head prefill attention, FP16 prompt program) only for a file that admits that whole measured column: the
// receipt covers those components together. A file of the same contract whose A8 admission falls to another route
// (another pack) keeps the exact set by default until its own gate; an explicit STRIX_QWEN_LEVER_CAPABILITY=fast
// still selects the column.
inline bool qwen_fast_column_admitted(const ModelContract& model, const qwen_lever::Capability& cap) noexcept {
    return qwen_fast_gate_v2(model) && cap.a8_gate_up && cap.a8_q51_down;
}
// Gate v2 receipt of the FAST prompt column without the A8 set (qwen_lever::fast_prompt_column; model data).
inline bool qwen_fast_prompt_gate_v2(const ModelContract& model) noexcept { return !model.fast_gate_v2_prompt.empty(); }
// Gate v2 receipt of the A8 envelope union prompt (qwen_lever::prompt_a8_envelope_gated; model data).
inline bool qwen_a8_envelope_gate_v2(const ModelContract& model) noexcept {
    return !model.fast_gate_v2_a8_envelope.empty();
}

// A receipt string inside a JSON string field: admission reasons are free text.
inline std::string json_safe_receipt(std::string text) {
    for (auto& c : text)
        if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20U) c = '\'';
    return text;
}

// Capability path (default: the tier's set, qwen_lever::tier_mode; STRIX_QWEN_LEVER_CAPABILITY overrides) for a described
// Qwen contract other than the qualified Flash Next content: every lever whose own startup admission accepts this file (strix/qwen_lever_capability.hpp).
// exact: only levers that are bitwise the lever-off arithmetic, so the ids equal the generic route. fast: adds the A8
// routed set (int8 activations: a FAST numerical identity, gate v2 before any default). Context is left as resolved:
// the 8,192 pin is the measured Flash Next contract, not a lever prerequisite. The same function serves the CLI, the
// HTTP server and both pair ranks (one resolver, no caller-specific input).
inline OptimizationProfileResolution resolve_capability_profile(
    Options& options, const ModelContract& model, const gguf::FileInfo& info, const ModelManifest& manifest,
    qwen_lever::Mode mode, bool has_q4k_a8_runtime, bool permit_generation_defaults) {
    OptimizationProfileResolution result;
    const auto cap = qwen_lever::capability(model, manifest, info, has_q4k_a8_runtime, options.lever_ext,
                                             options.product_profile.moe_expansion.plan);
    const auto product_tier = lever_tier(options.product_profile.profile);
    // The shared pending admission (as C64 and compact BF16 activation): unqualified candidate arms run only with it.
    const bool pending_allowed = options.product_profile_inputs.allow_pending ||
        strix::envcfg::flag("STRIX_QWEN_PROFILE_ALLOW_PENDING", false, strix::EnvFlagMatch::exact);
    const bool column_whole = qwen_fast_column_admitted(model, cap);
    if (mode == qwen_lever::Mode::fast && !options.lever_capability && product_tier == qwen_lever::Tier::fast && !column_whole)
        mode = qwen_lever::Mode::exact;   // FAST default column only where the gated column is admitted whole
    // A file the whole column does not admit takes the FAST prompt column (no A8) once the contract holds its own receipt.
    const bool prompt_column = qwen_lever::fast_prompt_column(product_tier, options.lever_capability.has_value(),
        column_whole, qwen_fast_prompt_gate_v2(model));
    result.capability_receipt = qwen_lever::receipt(mode, cap);
    if (prompt_column) result.capability_receipt += " fast-prompt-column=" + std::string(model.fast_gate_v2_prompt);
    if (!cap.hyper_parallel || !cap.router_parallel) {
        result.reason = "capability-not-admitted";
        return result;
    }
    const bool fast = mode == qwen_lever::Mode::fast;
    const bool a8 = fast && cap.a8_gate_up;
    const bool a8_down = a8 && cap.a8_q51_down;
    options.parallel_hyper_mix = true;
    options.staged_hyper_projections = true;
    options.fused_staged_hyper_mix = true;
    options.typed_hyper_projection = cap.hyper_typed;
    options.prefetch_typed_hyper_rows = cap.hyper_typed;
    options.prefetch_q8_hyper_output = cap.hyper_q8_output;
    options.lane_chain_hyper_output = cap.hyper_lane_chain;
    options.hc_q8_injection = options.lever_ext.hc_q8_inject && cap.hyper_typed;
    // Split-K HC sums each output in 16 tile chains plus an ordered tile sum, not the single ascending chain of the
    // EXACT projections: a FAST identity, so only Mode::fast (TURBO; FAST after its gate v2 receipt) takes it. It
    // replaces the lane-chain projection where the catalog binds it (eager decode: the split-K launcher is not
    // graph safe; validate_config admits one of the two projections).
    // STRIX_HC_SPLITK_DECODE=0 keeps the lane-chain projection (leave-one-out switch); =1 selects it under FAST / TURBO on
    // an exact set (qwen_lever::hc_splitk); the FAST prompt column takes it with its receipt.
    const char* splitk_raw = strix::envcfg::text("STRIX_HC_SPLITK_DECODE");
    const std::optional<bool> splitk_request = splitk_raw && *splitk_raw ?
        std::optional<bool>(strix::envcfg::parse_flag(splitk_raw, true)) : std::nullopt;
    options.hc_splitk_capability = qwen_lever::hc_splitk(splitk_request, product_tier, mode, prompt_column, pending_allowed) &&
        cap.hyper_typed && hc_split::admits(model.hidden_size, model.hc_count, model.hc_lowrank);
    options.hc_lane_chain_projection = cap.hyper_lane_projection;
    if (options.hc_splitk_capability) result.capability_receipt += " hc-splitk=fast";
    else if (splitk_request == true && !pending_allowed && mode != qwen_lever::Mode::fast && !prompt_column &&
             (product_tier == qwen_lever::Tier::fast || product_tier == qwen_lever::Tier::turbo))
        result.capability_receipt += " hc-splitk=declined:pending";
    options.moe_wave_rows = cap.moe_wave_rows;
    options.moe_wave_pair = cap.moe_wave_rows && options.moe_wave_pair_request;
    if (options.moe_wave_pair) result.capability_receipt += " moe-wave-pair=on";  // one-line receipt (default off: unchanged)
    options.moe_h32_stage = options.moe_h32_stage_request && cap.moe_wave_rows &&
        options.product_profile.profile == strix::profile::Name::turbo && qwen_packs::has_h32_experts(info);
    if (options.moe_h32_stage) result.capability_receipt += " moe-h32-decode=fp32-stage-v1";
    options.parallel_moe_router = true;
    options.deferred_moe_status = true;
    if (!options.ranked_moe_router_topk && cap.router_wave) options.wave_moe_router_topk = true;
    options.virtual_q8_lm_head = cap.lm_head_q8;
    options.virtual_q8_gdn_input = cap.gdn_input_q8;
    options.prefetch_q8_gdn_input = cap.gdn_input_q8;
    options.virtual_q8_gdn_output = cap.gdn_output_q8;
    options.prefetch_q8_qsa_input = cap.qsa_input_prefetch;
    options.prefetch_q8_shared_expert = cap.shared_expert_prefetch;
    options.q4k_a8g32_gate_up = a8;
    options.grouped_exact_q51_down = a8_down;
    options.lever_capability_applied = true;
    options.capability_wave8_lm_head = cap.lm_head_q8 && cap.lm_head_wave8;
    options.capability_wave8_qsa_output = cap.qsa_output_wave8;
    if (options.prompt_capability) {
        const auto prompt = qwen_lever::prompt_capability(model, manifest, cap);
        options.prompt_rows_admitted = prompt.admitted();
        // The expanded target must reproduce its serial prompt on every tier.
        // Select the exact grouped rows without enabling a fast prompt family.
        const auto tier = options.product_profile.moe_expansion.active() ?
            qwen_lever::Tier::exact : lever_tier(options.product_profile.profile);
        // H32 grouped rows use their own activation trait with the same basis as wave decode.
        const bool h32 = qwen_packs::has_h32_experts(info);
        // The prompt envelope's weight sets (moe_q4k_a8_contract.hpp prompt_envelope_supported): every layer a K-quant
        // triplet, or every layer Q4_K gate/up with a Q5_1 down (the f16x Q5_1 down body: FP16 products, no BF16 code
        // operand or compact BF16 activation; its BF16 slot image is the mi DA16 plain writer, moe_q51_prompt_plan.hpp).
        bool kquant_set = !h32, q51_set = !h32, any_expert = false;
        for (const auto& t : manifest.tensors) {
            const bool gate_up = t.name.ends_with(".ffn_gate_exps.weight") || t.name.ends_with(".ffn_up_exps.weight");
            const bool down = t.name.ends_with(".ffn_down_exps.weight");
            if (!gate_up && !down) continue;
            any_expert = true;
            kquant_set = kquant_set && (gate_up ? (t.ggml_type == 12U || t.ggml_type == 13U) :
                (t.ggml_type == 12U || t.ggml_type == 13U || t.ggml_type == 14U));
            q51_set = q51_set && t.ggml_type == (gate_up ? 12U : 7U);
        }
        const bool q51_down_envelope = q51_set && !kquant_set;
        const bool kquant_experts = kquant_set || q51_set;
        const bool prefill_master_off = options.prefill_exact_fp16 ||
            strix::envcfg::flag("STRIX_PREFILL_EXACT_FP16", false, strix::EnvFlagMatch::exact);
        const bool code_requested = qwen_lever::prompt_moe_bf16_code_requested(options.prompt_moe_bf16_code_request,
            tier, options.prompt_moe_bf16_code_schedule_request);
        const auto* activation_lever = options.product_profile.find("moe_kquant_bf16_activation");
        if (activation_lever && !activation_lever->value.empty() &&
            activation_lever->value != "0" && activation_lever->value != "1" && activation_lever->value != "2")
            throw std::invalid_argument("STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION must be 0, 1 or 2");
        const bool compact_activation_da16 = activation_lever && activation_lever->value == "2";
        const bool compact_activation_requested = activation_lever &&
            (activation_lever->value == "1" || compact_activation_da16) &&
            tier == qwen_lever::Tier::turbo && options.rotary.mode() != RotaryMode::yarn &&
            !prefill_master_off && kquant_experts && any_expert &&
            !code_requested && !options.prompt_moe_w4a4_request &&
            qwen_lever::kquant_prompt_triplets(model, manifest);
        const bool operand_requested = !prefill_master_off &&
            (code_requested || options.prompt_moe_wmma_bf16_request || compact_activation_requested);
        // The served form loads with max_prompt_tokens 1 (short-prompt owners); the envelope auto-select reads the
        // serving context bound instead, and each shorter request withdraws it (resolve_http_prefill_policy).
        // On the A8 envelope union the envelope's alternative is the per-token A8 row loop, not the exact grouped chain:
        // the regime auto-select holds at every prompt length there (prompt_moe_wmma_auto_tokens), never withdrawn.
        // The A8 envelope union runs by default where the contract holds its gate v2 receipt (FAST and TURBO), else
        // only under the shared pending admission (prompt_grouped_moe_a8_admitted); otherwise the A8 column keeps the
        // per-row prompt route and its incumbent bits.
        const bool a8_envelope_gate = qwen_lever::prompt_a8_envelope_gated(tier, qwen_a8_envelope_gate_v2(model));
        const bool a8_envelope_admitted = pending_allowed || a8_envelope_gate;
        const bool a8_union_envelope = a8 && a8_down && kquant_experts && any_expert && !h32 && a8_envelope_admitted;
        const auto prompt_tokens = qwen_lever::prompt_moe_wmma_auto_tokens(options.http_serve ? options.context_tokens :
            options.product_profile_inputs.max_prompt_tokens, a8_union_envelope);
        const bool wmma_allowed_for_pack = !h32 ||
            (!prefill_master_off && strix::envcfg::flag("STRIX_PREFILL_FULL_MOE", true));
        const bool requested_wmma = wmma_allowed_for_pack &&
            qwen_lever::prompt_moe_wmma_requested(options.prompt_moe_wmma_request, tier,
                prompt_tokens, kquant_experts && any_expert, operand_requested, h32);
        const bool auto_wmma = !options.prompt_moe_wmma_request &&
            qwen_lever::prompt_moe_wmma_auto(tier, prompt_tokens, kquant_experts && any_expert);
        const bool tier_admits_wmma = qwen_lever::prompt_moe_wmma(requested_wmma, true, tier);
        // H32 joins the grouped prompt (and with it the prefill union of its 201 triplet) only with the WMMA envelope:
        // without it the union never ran H32 and the steps stay on the per-token row loop. The decode lever
        // moe-wave-rows no longer sends the other files to the serial row loop (prompt_grouped_moe_kind).
        const bool grouped_kind = qwen_lever::prompt_grouped_moe_kind(h32, tier_admits_wmma, options.moe_wave_rows);
        // A8 decode keeps the grouped prompt only where the FP16 envelope owns the step (its declined rows run the A8
        // row launcher, never the exact chain): the known prefill plan marks that union a8_envelope_union.
        const bool a8_admitted = qwen_lever::prompt_grouped_moe_a8_admitted(a8, a8_down, tier_admits_wmma,
            kquant_experts && any_expert, h32, a8_envelope_admitted);
        const bool a8_envelope_pending = a8 && !a8_envelope_admitted && qwen_lever::prompt_grouped_moe_a8_envelope_eligible(
            a8_down, tier_admits_wmma, kquant_experts && any_expert, h32);
        options.prompt_grouped_moe = options.prompt_rows_admitted && grouped_kind && a8_admitted &&
            options.prompt_grouped_moe_request.value_or(true);
        options.prompt_moe_wmma = tier_admits_wmma && options.prompt_grouped_moe;
        options.prompt_moe_wmma_auto_selected = options.prompt_moe_wmma && auto_wmma && !operand_requested && !h32 &&
            !a8_union_envelope;
        options.prompt_moe_components = qwen_lever::prompt_moe_components(options.prompt_moe_wmma,
            code_requested && !prefill_master_off && !h32 && !q51_down_envelope, tier);   // BF16 codes: K-quant down only
        if (options.prompt_moe_wmma && compact_activation_requested && !q51_down_envelope)
            options.prompt_moe_components |= strix::kFastPrefillMoeKQuantBf16Activation |
                (compact_activation_da16 ? strix::kFastPrefillMoeKQuantBf16ActivationDa16 : 0U);
        // Compact BF16 slot dots: the K-quant downs write them in the envelope schedule; the Q5_1 down triplet (Qwen4) writes
        // them in the qpf2k/moe-mi DA16 down without the certificate (strix/moe_q51_prompt_plan.hpp route_bf16_refusal),
        // and a call whose schedule cannot keeps FP32 slots with a decline row. This used to clear the request on every
        // Q5_1 down file (receipt "declined-no-wmma" although the envelope ran), so the lever never reached that route.
        options.prompt_moe_wmma_bf16 = options.prompt_moe_wmma && options.prompt_moe_wmma_bf16_request &&
            !prefill_master_off && !h32;
        const bool fast_gate = (mode == qwen_lever::Mode::fast && qwen_fast_gate_v2(model)) || prompt_column;
        const bool eight_heads_auto = !options.prompt_qsa_eight_heads_request.has_value() &&
            qwen_lever::prompt_qsa_eight_heads_auto(tier, fast_gate);
        const bool eight_heads_wanted = options.prompt_qsa_eight_heads_request.value_or(eight_heads_auto);
        options.prompt_qsa_eight_heads = eight_heads_wanted && options.prompt_rows_admitted &&
            (tier == qwen_lever::Tier::fast || tier == qwen_lever::Tier::turbo) && !prefill_master_off &&
            options.attention_kv_storage == AttentionKvStorage::bf16 &&
            qsa_shape::prefill_eight_heads(model.attention_heads, model.kv_heads, model.head_dim);
        result.prompt_capability_receipt = qwen_lever::prompt_receipt(true, prompt, options.prompt_grouped_moe);
        if (a8_envelope_pending) result.prompt_capability_receipt += " moe_union=a8-envelope-gate-v2-pending";
        // Step scope (STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS, the same reader as the known prefill plan): a scoped union
        // runs the envelope only on full-T steps of at least that many rows and the A8 row launcher below it.
        const std::uint32_t a8_envelope_min_rows = q51_known_rows::a8_envelope_min_rows_requested();
        if (options.prompt_grouped_moe && a8 && a8_envelope_min_rows != 0U)
            result.prompt_capability_receipt += " moe_union=a8-envelope-scoped a8_envelope_min_rows=" +
                std::to_string(a8_envelope_min_rows) + " a8_envelope_below=a8-rows";
        else if (options.prompt_grouped_moe && a8)   // declined rows: the A8 row launcher
            result.prompt_capability_receipt += auto_wmma && a8_union_envelope ?
                " moe_union=a8-envelope moe_wmma_regime=a8-all-lengths" : " moe_union=a8-envelope";
        if (options.prompt_grouped_moe && a8 && a8_envelope_gate)
            result.prompt_capability_receipt += " a8_envelope_gate=" + std::string(model.fast_gate_v2_a8_envelope);
        if (requested_wmma)
            result.prompt_capability_receipt += options.prompt_moe_wmma ?
                (h32 ? (tier == qwen_lever::Tier::turbo ? " moe_wmma=h32-iq4-nl-f16-turbo-unqualified" :
                                                        " moe_wmma=h32-iq4-nl-f16-fast-unqualified") :
                       q51_down_envelope ? (auto_wmma ? " moe_wmma=q4k-q51-f16-fast-auto-8k" : " moe_wmma=q4k-q51-f16-fast-unqualified") :
                       auto_wmma ? " moe_wmma=kquant-f16-fast-auto-8k" : " moe_wmma=kquant-f16-fast-unqualified") :
                tier_admits_wmma ? " moe_wmma=declined-no-grouped-moe" : " moe_wmma=declined-tier";
        if (code_requested)
            result.prompt_capability_receipt += (options.prompt_moe_components & strix::kFastPrefillMoeBf16Code)
                ? " moe_operand=moe-kquant-bf16-code-v1" : " moe_operand=declined";
        if (eight_heads_wanted)
            result.prompt_capability_receipt += options.prompt_qsa_eight_heads ?
                (!eight_heads_auto ? " qsa_eight_heads=fp16-v1-candidate" :
                 tier == qwen_lever::Tier::turbo ? " qsa_eight_heads=fp16-v1-turbo-default" :
                                                   " qsa_eight_heads=fp16-v1-fast-gate-v2-explicit-column") :
                " qsa_eight_heads=declined";
        // The integer W4A4 body rides that route: same tiers, and only where the loader will build images.
        result.prompt_capability_receipt += resolve_prompt_moe_w4a4(options, manifest, options.prompt_moe_wmma, "no-wmma-prompt-moe");
        options.capability_prompt_f16 = 0;
        options.capability_prompt_f16_receipt.clear();
        // An explicit FP16 prompt on FAST is qualified only with the model's gate v2 prompt receipt (fast_gate); without
        // it the arithmetic is an unqualified candidate and runs only under the shared pending admission.
        if (options.capability_prompt_f16_request == true && tier == qwen_lever::Tier::fast && !fast_gate &&
            !pending_allowed)
            throw std::invalid_argument("STRIX_QWEN_CAPABILITY_PROMPT_F16=1 on --profile fast without this model's gate v2 "
                "prompt receipt is an unqualified candidate; it runs only under --allow-pending "
                "(STRIX_QWEN_PROFILE_ALLOW_PENDING=1)");
        const bool q8_bf16_requested = qwen_lever::prompt_q8_bf16_requested(options.capability_prompt_q8_bf16_request,
            tier, options.capability_prompt_q8_bf16_epoch_request);
        const bool q8_bf16 = !prefill_master_off && q8_bf16_requested &&
            qwen_lever::prompt_f16(options.capability_prompt_f16_request.value_or(true), tier, fast_gate);
        // FP16 WMMA prompt arithmetic of dense and HC families: the tier default (TURBO; FAST with the gate v2 receipt).
        const bool all_f16 = qwen_lever::prompt_f16(options.capability_prompt_f16_request, tier, fast_gate) || q8_bf16;
        const auto hc = qwen_lever::prompt_hc_requests(options.capability_prompt_hc_down_i8_request,
            options.capability_prompt_hc_inject_norm_request, tier, options.capability_prompt_hc_next_inject_request,
            all_f16);
        const bool hc_f16 = (hc.down_i8 || hc.inject_norm) &&
            qwen_lever::prompt_f16(options.capability_prompt_f16_request.value_or(true), tier, fast_gate);
        if (!prefill_master_off && options.prompt_rows_admitted && (all_f16 || hc_f16)) {
            const auto f16 = qwen_lever::prompt_f16_families(model, prompt, cap);
            options.capability_prompt_f16 = all_f16 ? f16.families : (f16.families & strix::kFastPrefillCapHc);
            if (all_f16) options.capability_prompt_f16_receipt = "prompt_f16=explicit" + f16.receipt;
            else options.capability_prompt_f16_receipt = (options.capability_prompt_f16 != 0U)
                ? "prompt_f16=hc-only" : "prompt_f16=declined-hc-family";
        } else if (options.capability_prompt_f16_request == false) {
            options.capability_prompt_f16_receipt = "prompt_f16=off-explicit";
        } else if (options.capability_prompt_f16_request == true) {
            options.capability_prompt_f16_receipt = prefill_master_off ? "prompt_f16=declined-master-off" :
                options.prompt_rows_admitted ? "prompt_f16=declined-tier" : "prompt_f16=declined-prompt-rows";
        }
        if (q8_bf16 && options.capability_prompt_f16 != 0U) {
            options.capability_prompt_f16 |= strix::kFastPrefillCapQ8Bf16;
            options.capability_prompt_f16_receipt += " q8_operand=bf16-code-k32-v1";
        } else if (q8_bf16_requested || options.capability_prompt_q8_bf16_epoch_request) {
            if (!options.capability_prompt_f16_receipt.empty()) options.capability_prompt_f16_receipt += " ";
            options.capability_prompt_f16_receipt += "q8_operand=declined";
        }
        if (hc.down_i8) {
            const bool admitted = (options.capability_prompt_f16 & strix::kFastPrefillCapHc) != 0U;
            if (admitted) options.capability_prompt_f16 |= strix::kFastPrefillCapHcDownI8;
            if (!options.capability_prompt_f16_receipt.empty()) options.capability_prompt_f16_receipt += " ";
            options.capability_prompt_f16_receipt += admitted ? "hc_down=hc-down-q8-a8-k32-v1:launcher-gated" :
                "hc_down=declined:requires-capability-hc-wmma-and-master-on";
        }
        if (hc.inject_norm) {
            const bool enabled = (options.capability_prompt_f16 & strix::kFastPrefillCapHc) != 0U;
            if (enabled) options.capability_prompt_f16 |= strix::kFastPrefillCapHcInjectNorm;
            if (!options.capability_prompt_f16_receipt.empty()) options.capability_prompt_f16_receipt += " ";
            options.capability_prompt_f16_receipt += enabled ? "hc_inject_norm=launcher-gated:hc-inject-norm-v1" :
                prefill_master_off ? "hc_inject_norm=declined:master-off" : "hc_inject_norm=declined:requires-capability-hc";
            if (enabled && (options.capability_prompt_f16 & strix::kFastPrefillCapHcDownI8))
                options.capability_prompt_f16_receipt += " hc_fold_down=launcher-gated:hc-fold-a8-k32-v2";
        }
        // tail-mask32-v1: TURBO explicit opt-in over the admitted dense families (GDN / shared expert bind the tail).
        if (options.capability_prompt_tail_mask32_request) {
            constexpr std::uint32_t tail_families = strix::kFastPrefillCapGdn | strix::kFastPrefillCapShared;
            const bool master = options.prefill_exact_fp16 ||
                strix::envcfg::flag("STRIX_PREFILL_EXACT_FP16", false, strix::EnvFlagMatch::exact);
            // Qualification pending: the shared pending admission gates it like every other candidate arm.
            const bool pending = options.product_profile_inputs.allow_pending ||
                strix::envcfg::flag("STRIX_QWEN_PROFILE_ALLOW_PENDING", false, strix::EnvFlagMatch::exact);
            const bool admitted = tier == qwen_lever::Tier::turbo && !master && pending &&
                (options.capability_prompt_f16 & tail_families) != 0U;
            if (admitted) options.capability_prompt_f16 |= strix::kFastPrefillCapTailMask32;
            if (!options.capability_prompt_f16_receipt.empty()) options.capability_prompt_f16_receipt += " ";
            options.capability_prompt_f16_receipt += admitted ? "prompt_tail=tail-mask32-v1" :
                tier != qwen_lever::Tier::turbo ? "prompt_tail=declined-tier" :
                !pending ? "prompt_tail=declined-pending" :
                master ? "prompt_tail=declined-master" : "prompt_tail=declined-no-f16";
        }
        // router-bf16-wmma-v1: FAST/TURBO explicit opt-in, independent of the FP16 families (BF16 activations and router).
        if (options.capability_prompt_router_wmma_request) {
            const bool tier_admits = tier == qwen_lever::Tier::fast || tier == qwen_lever::Tier::turbo;
            // An expanded route keeps the lane chains (the launcher refuses the WMMA router with an expansion).
            const bool expansion = options.product_profile.moe_expansion.active();
            const bool admitted = tier_admits && !prefill_master_off && options.prompt_rows_admitted && !expansion;
            if (admitted) options.capability_prompt_f16 |= strix::kFastPrefillCapRouter;
            if (!options.capability_prompt_f16_receipt.empty()) options.capability_prompt_f16_receipt += " ";
            options.capability_prompt_f16_receipt += admitted ? "router_wmma=router-bf16-wmma-v1-unqualified" :
                !tier_admits ? "router_wmma=declined-tier" : expansion ? "router_wmma=declined-moe-expansion" :
                prefill_master_off ? "router_wmma=declined-master-off" : "router_wmma=declined-prompt-rows";
        }
        if (!options.capability_prompt_f16_receipt.empty())
            result.prompt_capability_receipt += " " + options.capability_prompt_f16_receipt;
        if (options.prompt_moe_wmma_bf16_request)
            result.prompt_capability_receipt += options.prompt_moe_wmma_bf16 ?
                (q51_down_envelope ? " moe_wmma_rawdots=bf16-q51-da16-unqualified" : " moe_wmma_rawdots=bf16-unqualified") :
                prefill_master_off ? " moe_wmma_rawdots=declined-exact-prefill" :
                h32 ? " moe_wmma_rawdots=declined-h32" : " moe_wmma_rawdots=declined-no-wmma";
    }
    result.automatic_applied = true;
    const std::string base = fast && options.product_profile.moe_expansion.active() ?
        "capability-fast-reference-moe-v1" : fast ? "capability-fast-a8-v1" : "capability-exact-v1";
    result.selected = base;
    result.reason = std::string("capability-") + std::string(qwen_lever::mode_name(mode));
    if (ordinary_cpu_generation(options, permit_generation_defaults)) {
        options.q51_slot_parallel_down = a8_down;
        options.batched_moe_activation = a8;
        const bool wave8_gdn = cap.gdn_input_wave8 && cap.gdn_output_wave8;  // islands need the pair
        options.wave8_q8_gdn_input = wave8_gdn;
        options.wave8_q8_gdn_output = wave8_gdn;
        options.gdn_islands = wave8_gdn && cap.gdn_input_q8 && cap.gdn_output_q8 &&
            !numerical_profile_dense_a8(options.numerical_profile);
        options.prepared_eager = true;
        options.moe_shared_overlap = true;
        options.prefetch_q8_lm_head = cap.lm_head_wave8;
        options.wave8_q8_lm_head = cap.lm_head_wave8;
        options.wave8_q8_qsa_output = cap.qsa_output_wave8;
        result.selected = base + "-output";
        result.reason += "-ordinary-cpu-generation";
    }
    return result;
}

inline OptimizationProfileResolution resolve_optimization_profile(
    Options& options, const ModelContract& model, const gguf::FileInfo& info,
    const ModelManifest& manifest, std::string_view content_identity,
    bool has_q4k_a8_runtime, bool permit_generation_defaults = true, bool resident_graph_prompt = false) {
    OptimizationProfileResolution result;
    const auto fallback = [&](std::string reason) {
        result.reason = std::move(reason);
        return result;
    };
    if (options.optimization_profile == OptimizationProfile::manual) {
        result.requested = "manual";
        return fallback("explicit-manual");
    }
    if (options.any_low_level_flag && !options.profile_explicit)
        return fallback("explicit-low-level-options");
    if (options.execution.mode != DecodeExecutionMode::eager)
        return fallback("execution-mode-not-qualified");
    if (options.execution.integer_head != DecodeIntegerHead::none)
        return fallback("integer-head-explicit");
    if (options.residency != HipModelResidencyMode::registered_file_mapping &&
        !(resident_graph_prompt && options.residency == HipModelResidencyMode::resident_copy &&
          model.name == model_data::qwen4_35b_a3b::name && !options.mtp.enabled && !permit_generation_defaults))
        return fallback("residency-not-qualified");
    if (!options.reference_path.empty())
        return fallback("explicit-replay-reference");
    // STRIX_GSQ_Q20_A8=1: the operator admits a GSQ-RCO file (or a GSQ/production composite) to the same
    // bundle; its non-Q8 tensors run the GSQ kernels (own numerical identities and CPU oracles).
    const char* gsq_admit = ::strix::levers::raw("STRIX_GSQ_Q20_A8");
    // Every other described Qwen contract takes the capability path BY DEFAULT: the tier's lever set (qwen_lever::tier_mode:
    // EXACT/quality -> exact set, FAST -> the gate v2 column where the file admits it whole (qwen_fast_column_admitted),
    // else the exact set, TURBO -> + A8 routed set).
    // STRIX_QWEN_LEVER_CAPABILITY=0 is the off switch, exact|fast an explicit set. The qualified Flash Next content
    // never enters; another Flash Next file keeps the reasons below unless the switch names a set explicitly. A contract
    // the capability does not admit (no hyper-connections / no router, e.g. dense) falls through to the reasons below
    // when the set came from the tier, so its resolution is unchanged; only the receipt is added.
    const bool qualified_flash_next = model.is_qwen38_flash_next() &&
        (content_identity == validated_model_content_identity || (gsq_admit && std::string_view(gsq_admit) == "1"));
    const auto lever_mode = options.lever_capability ? *options.lever_capability :
        model.is_qwen38_flash_next() ? qwen_lever::Mode::off :
        qwen_lever::tier_mode(lever_tier(options.product_profile.profile), qwen_fast_gate_v2(model));
    if (!qualified_flash_next && lever_mode != qwen_lever::Mode::off) {
        // Planned PLE IO is an explicit operator organization, not a lever profile (same reason as the qualified path).
        if (options.planned_ple_io)
            return fallback("planned-ple-io-explicit");
        auto capability = resolve_capability_profile(options, model, info, manifest, lever_mode, has_q4k_a8_runtime,
            permit_generation_defaults);
        if (capability.automatic_applied || options.lever_capability) return capability;
        result.capability_receipt = std::move(capability.capability_receipt);
    }
    if (!has_q4k_a8_runtime)
        return fallback("a8-runtime-not-built");
    if (content_identity != validated_model_content_identity && !(gsq_admit && std::string_view(gsq_admit) == "1"))
        return fallback("checkpoint-content-not-qualified");
    if (options.context_explicit && options.context_tokens != 8192 && !options.unqualified_context)
        return fallback("context-not-qualified");
    if (options.planned_ple_io)
        return fallback("planned-ple-io-explicit");
    const auto canonical = ModelContract::qwen38_flash_next();
    if (!model.validate().empty() || model.hidden_size != canonical.hidden_size ||
        model.hidden_layers != canonical.hidden_layers || model.vocab_size != canonical.vocab_size ||
        model.hc_count != canonical.hc_count || model.hc_lowrank != canonical.hc_lowrank ||
        model.num_experts != canonical.num_experts ||
        model.num_experts_per_token != canonical.num_experts_per_token ||
        model.moe_intermediate_size != canonical.moe_intermediate_size ||
        model.shared_expert_intermediate_size != canonical.shared_expert_intermediate_size ||
        model.full_attention_interval != canonical.full_attention_interval)
        return fallback("model-contract-not-qualified");
    try {
        validate_wave_router_model_inputs(info);
        validate_wave_router_manifest(manifest);
        if (manifest.layout_identity == 0 ||
            model_manifest_layout_identity(manifest) != manifest.layout_identity)
            return fallback("manifest-layout-not-qualified");
        validate_wave_router_selection_contract(model.num_experts, model.num_experts_per_token,
                                               true, false);
    } catch (const std::invalid_argument&) {
        return fallback("router-contract-not-qualified");
    }
    // The measured grouped A8 profile is a separate numerical identity. Its
    // allowlist is this exact content identity, not all same-shaped checkpoints.
    options.parallel_hyper_mix = true;
    options.staged_hyper_projections = true;
    options.fused_staged_hyper_mix = true;
    options.virtual_q8_lm_head = true;
    options.parallel_moe_router = true;
    options.virtual_q8_gdn_input = true;
    options.prefetch_q8_gdn_input = true;
    options.typed_hyper_projection = true;
    options.prefetch_typed_hyper_rows = true;
    options.q4k_a8g32_gate_up = true;
    options.grouped_exact_q51_down = true;
    options.prefetch_q8_hyper_output = true;
    options.lane_chain_hyper_output = true;
    options.virtual_q8_gdn_output = true;
    options.prefetch_q8_qsa_input = true;
    options.prefetch_q8_shared_expert = true;
    options.deferred_moe_status = true;
    // This policy candidate requires fresh automatic-profile qualification.
    // Explicit ranked routing keeps its requested algorithm. Otherwise the
    // exact wave replacement is the qualified faster selection.
    if (!options.ranked_moe_router_topk) options.wave_moe_router_topk = true;
    if (!options.unqualified_context || (!options.context_explicit && !options.http_serve))
        options.context_tokens = 8192;
    result.automatic_applied = true;
    result.selected = options.ranked_moe_router_topk ? "canonical-a8-ranked-qsa-hc-shared-deferred-v3" :
                                                    "canonical-a8-wave-qsa-hc-shared-deferred-v3";
    result.reason = options.ranked_moe_router_topk ? "explicit-ranked-router" : "qualified-checkpoint";
    // Keep the existing v3 policy for other controllers/intents or additional numerical choices.
    if (ordinary_cpu_generation(options, permit_generation_defaults)) {
        options.q51_slot_parallel_down = true;
        options.batched_moe_activation = true;
        options.wave8_q8_gdn_input = true;
        options.wave8_q8_gdn_output = true;
        // GDN islands capture the incumbent projections; the dense A8 profile runs without them.
        options.gdn_islands = !numerical_profile_dense_a8(options.numerical_profile);
        options.prepared_eager = true;
        options.moe_shared_overlap = true;
        options.prefetch_q8_lm_head = true;
        options.wave8_q8_lm_head = true;
        options.wave8_q8_qsa_output = true;
        result.selected = "canonical-a8-wave-qsa-hc-shared-output-v5";
        result.reason = "qualified-ordinary-cpu-generation";
    }
    return result;
}

inline void apply_model_copy_profile(const Options& options, OptimizationProfileResolution& resolution) {
    validate_model_copy_cli(options);
    if (options.model_copy_tier != HipModelCopyTier::none)
        resolution.selected += "+model-copy-tier:" + std::string(hip_model_copy_tier_name(options.model_copy_tier));
}

// Apply only after the organization selector. Explicit diagnostic/manual
// callers may supply the same complete organization; missing prerequisites
// fail rather than being enabled or disabled by an arithmetic choice.
inline void apply_numerical_profile(
    const Options& options, const ModelContract& model, const ModelManifest& manifest,
    std::string_view content_identity, bool has_q4k_a8_runtime,
    OptimizationProfileResolution& resolution) {
    require_numerical_recipe_tier(options, true);
    if (options.numerical_profile == DecodeNumericalProfile::exact_v5) return;
    validate_model_copy_cli(options);
    validate_numerical_profile_cli(options);
    if (numerical_profile_name(options.numerical_profile).empty())
        throw std::invalid_argument("unknown numerical profile");
    const auto canonical = ModelContract::qwen38_flash_next();
    // STRIX_GSQ_Q20_A8=1 admits GSQ-RCO content to the same profile (as in resolve_optimization_profile).
    const char* gsq_admit = ::strix::levers::raw("STRIX_GSQ_Q20_A8");
    const bool gsq_content = gsq_admit && std::string_view(gsq_admit) == "1";
    if (!has_q4k_a8_runtime)
        throw std::invalid_argument("numerical profile requires the Q4K A8 runtime: this build lacks it, configure with "
            "-DSTRIX_ENABLE_EXPERIMENTAL_Q4K_A8_RUNTIME=ON");
    // The Qwen4 capability column already admits grouped float Q5_1. Change only
    // its down arithmetic, preserving the resolved HC choice and serial organization.
    if (model.name == model_data::qwen4_35b_a3b::name) {
        const auto tier = lever_tier(admission_tier(options));
        const auto recipe = options.hc_splitk_capability ?
            DecodeNumericalProfile::hc_splitk_f32_q51_a8_down_v1 : DecodeNumericalProfile::q51_a8_down_v1;
        if ((tier != qwen_lever::Tier::fast && tier != qwen_lever::Tier::turbo) ||
            !options.product_profile_inputs.allow_pending || !options.numerical_profile_explicit ||
            options.numerical_profile != recipe || !options.lever_capability_applied ||
            !options.q4k_a8g32_gate_up || !options.grouped_exact_q51_down || !options.q51_slot_parallel_down ||
            !options.batched_moe_activation || !options.deferred_moe_status || !options.prepared_eager ||
            options.mtp.enabled || options.known_prefix_window || !model.validate().empty() ||
            !manifest.layout_identity || model_manifest_layout_identity(manifest) != manifest.layout_identity)
            throw std::invalid_argument("Qwen4 A8 down requires FAST/TURBO --allow-pending, serial Q4_K/Q5_1 "
                "capability and --numerical-profile " + std::string(numerical_profile_name(recipe)));
        moe_q4k_a8::validate_uniform_q51(model, moe_q4k_a8::classify_runtime_manifest(model, manifest));
        validate_prefill_numerical_profile_cli(options);
        resolution.selected += "+" + std::string(numerical_profile_name(recipe));
        return;
    }
    if ((content_identity != validated_model_content_identity && !gsq_content) ||
        !model.validate().empty() || model.hidden_size != canonical.hidden_size ||
        model.hidden_layers != canonical.hidden_layers || model.vocab_size != canonical.vocab_size ||
        model.hc_count != canonical.hc_count || model.hc_lowrank != canonical.hc_lowrank ||
        model.moe_intermediate_size != canonical.moe_intermediate_size ||
        model.num_experts != canonical.num_experts || model.num_experts_per_token != canonical.num_experts_per_token ||
        (options.context_tokens != 8192 && !options.unqualified_context) || !manifest.layout_identity ||
        model_manifest_layout_identity(manifest) != manifest.layout_identity)
        throw std::invalid_argument("numerical profile requires the admitted canonical content, model and context");
    if (options.residency != HipModelResidencyMode::registered_file_mapping ||
        !options.parallel_hyper_mix || !options.staged_hyper_projections || !options.fused_staged_hyper_mix ||
        !options.typed_hyper_projection || !options.prefetch_typed_hyper_rows ||
        !options.prefetch_q8_hyper_output || !options.lane_chain_hyper_output ||
        !options.q4k_a8g32_gate_up || !options.grouped_exact_q51_down || !options.q51_slot_parallel_down ||
        !options.batched_moe_activation || !options.deferred_moe_status || !options.wave_moe_router_topk ||
        !options.virtual_q8_gdn_input || !options.prefetch_q8_gdn_input || !options.virtual_q8_gdn_output ||
        !options.wave8_q8_gdn_input || !options.wave8_q8_gdn_output || !options.prefetch_q8_qsa_input ||
        !options.prefetch_q8_shared_expert || !options.virtual_q8_lm_head || !options.prefetch_q8_lm_head ||
        !options.wave8_q8_lm_head || !options.wave8_q8_qsa_output ||
        (!options.mtp.window_prefix && !options.known_prefix_full_rows &&
            (!options.prepared_eager || !options.moe_shared_overlap ||
             options.gdn_islands == numerical_profile_dense_a8(options.numerical_profile))))
        throw std::invalid_argument("numerical profile requires the resolved full v5 organization without implicit flag changes");
    resolution.selected += "+" + std::string(numerical_profile_name(options.numerical_profile));
    validate_prefill_numerical_profile_cli(options);
    if (numerical_profile_pair(options).split())
        resolution.selected += "+prefill:" + std::string(numerical_profile_name(*options.prefill_numerical_profile));
}

} // namespace strix::decode_cli
