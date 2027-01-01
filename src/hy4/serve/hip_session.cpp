#include "hy4/serve/session_service.hpp"

#include "strix/hy4/hf_assets.hpp"
#include "strix/hy4/tensor_source.hpp"

#include "hy4/hip/cohort_backend.hpp"
#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_prime.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "hy4/hy4_rot_lut.hpp"
#include "hy4/hy4_speculation.hpp"
#include "hy4/serve/lane_request.hpp"
#ifdef STRIX_HY4_SERVE_VISION
#include "hy4/serve/hy4_serve_vision.hpp"
#ifdef STRIX_HY4_SERVE_VISION_HIP
#include "strix/vision/hip_tower.hpp"
#endif
#endif
#include "strix/engram/row_reader.hpp"
#include "strix/profile/split_phase_cost.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/serve/cluster_handoff.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/serve/hip_tp_gather.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/hy4/profile_options.hpp"
#include "strix/pair/handshake_hip.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#include "strix/pair/link.hpp"
#include "strix/pair/tp_inputs.hpp"
#include "strix/serve/packed_layer_stage.hpp"
#include "strix/serve/pair_cohort_service.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include "strix/serve/tokenizer.hpp"
#include "strix/weight_pack.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace strix::hy4::serve {
namespace {
namespace hb = hipbind;
namespace rows = hb::rows;

// One whole-model forward owns one KV lane. The shared cohort decoder
// owns admission, stop handling, and the request's LaneSpeculator.
//
// Roles. solo: one node, one Lane per request (Engine). tensor_lead / tensor_follow: the --tp2 ranks, one Lane for the
// service's life behind ReplicatedCohort. Rank 0 owns the drafters: the next-token block runs its one-node form there
// (Forward::nextn_rows outside set_nextn_tp: no gather), DFly2 and lookup likewise, and the drafts reach rank 1 only as
// verify rows (strix-hy4-rank --tp-rank with STRIX_HY4_TP_DRAFT=0). Both ranks hold the same speculative flag (pair
// hello), so every verify / commit is the same collective forward_rows / commit_rows on both. The plain step that prices
// the verify seeds is collective under TP: both ranks run it once at start-up with the measured link (price_collective;
// no prompt runs a pricing collective), and the one-node lane prices at its speculation start. Drafters are rebuilt at
// every later prompt (the solo Lane's per-request lifetime); the request's sampler binding ends with its prompt or its
// release (LaneRequest), so a greedy request after a sampled one starts from the first maximum on both ranks.
class Lane final : public sv::CohortBackend {
public:
    enum class Role { solo, tensor_lead, tensor_follow };
    static bool skip_dead_heads() {
        static const bool enabled = envcfg::flag("STRIX_HY4_HIP_SKIP_DEAD_HEADS", false);
        return enabled;
    }
    struct TpPrime {
        sv::HipTpGather* gather = nullptr;
        unsigned rank = 0;
        std::string route = "auto";
        std::string pack;
    };
    // window_band: the longest prompt that takes the prompt windows (hy4 profile prompt_window_band); a longer one
    // runs the verify rows. Unbounded for every route that resolved its cells at its longest prompt.
    Lane(hb::Forward& forward, const hb::ForwardOptions& options, bool speculative, Role role = Role::solo,
         std::uint64_t window_band = ::strix::hy4::profile::kNoPromptBound, double* cached_solo_step_ms = nullptr)
        : forward_(forward), options_(options), speculative_(speculative), role_(role), window_band_(window_band),
          cached_solo_step_ms_(cached_solo_step_ms) {}
    void set_tp_prime(TpPrime prime) { tp_prime_ = std::move(prime); }

    std::uint32_t lanes() const override { return 1U; }
    std::uint32_t rows_per_forward() const override { return speculative_ ? rows::kMaxVerifyRows : 1U; }
    std::uint32_t max_positions() const override { return options_.context; }
    bool prefill_emits_first() const override { return true; }
    bool supports_final_logits() const override { return true; }
    bool reads_window_rows() const override { return true; }
    bool samples_on_device() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t) override { return anchor_; }
    void bind_lane(std::uint32_t, std::uint64_t request_id, std::span<const std::uint32_t>) override {
        request_id_ = request_id;
    }
    void bind_sampler(std::uint32_t, const std::shared_ptr<TokenSampler>& sampler) override {
        request_.bind_sampler(sampler);
    }
    void bind_score_selection(std::uint32_t) override { request_.bind_score_selection(); }
    // All lanes cap speculation at the current position, including requests that fill the context.
    std::uint32_t max_window(std::uint32_t lane) const override {
        if (!speculative_) return CohortBackend::max_window(lane);
        return speculative_window(forward_.position(), rows::kMaxVerifyRows, options_.context);
    }
    std::span<const float> read_final_logits(std::uint32_t) override {
        return verified_ ? target_->logits(last_row_) : request_.prompt_logits();
    }
    std::span<const float> read_row_logits(std::uint32_t, std::uint32_t row) override {
        return target_->logits(row);
    }

    std::uint32_t sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) override {
        if (verified_) return sample_row(lane, last_row_, sampler, position);
        return sampler.decide(read_final_logits(lane), position, nullptr).token;
    }
    std::uint32_t sample_row(std::uint32_t lane, std::uint32_t row, TokenSampler& sampler,
                             std::uint64_t position) override {
        std::uint32_t id{};
        if (!forward_.sample_verify_rows(row, sampler, position, std::span(&id, 1)))
            return sampler.decide(read_row_logits(lane, row), position, nullptr).token;
        sampler.count(TokenDecision{id});
        return id;
    }
    bool sample_window(std::uint32_t, TokenSampler& sampler, std::uint64_t first,
                       std::span<std::uint32_t> ids) override {
        return forward_.sample_verify_rows(0U, sampler, first, ids);
    }

    // TP: the prompt's forward is the only collective here (window ring when admitted, else one-node prefill on each
    // rank). Everything rank-local that can fail (the request's sampler, the drafters' allocations, the prompt feed)
    // runs before it; a failure after ReplicatedCohort published the call aborts the link (rank 1 leaves its gathers),
    // while a mid-ring client cancellation unwinds cooperatively over the ring without aborting the pair link.
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        prefill_impl(lane, tokens, first, nullptr);
    }
    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const sv::CohortPrefillScope& scope) override {
        prefill_impl(lane, tokens, first, scope.cancelled);
    }

    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (groups.size() != 1U || groups.front().lane != 0U)
            throw std::logic_error("Hy4 forward requires one verify group");
        verified_ = speculative_ || groups.front().reads_scores;
        if (verified_) {
            last_row_ = static_cast<std::uint32_t>(tokens.size() - 1U);
            target_->verify_rows(tokens, greedy_, false, groups.front().reads_scores);
            std::ranges::copy(greedy_, top.begin());
        } else {
            top.front() = forward_.step_greedy(tokens.front());
            last_top_ = top.front();
        }
    }

    void commit(std::span<const std::uint32_t> keep) override {
        if (verified_) {
            if (keep.front() > 0U && keep.front() <= greedy_.size()) last_top_ = greedy_[keep.front() - 1U];
            target_->commit(keep.front());
        }
        verified_ = false;
    }
    // A failed decision after a verify (or a lane released mid-window) leaves no pending rows for the next pass. Rank 1
    // replays both (ReplicatedCohort records), so the ranks stay at the same position.
    void discard_verify() override {
        forward_.discard_rows();
        verified_ = false;
    }
    void release(std::uint32_t) override {
        request_.release();
        forward_.sync();
        feed_.reset();
        target_.reset();
        dfly_.reset();
        mtp_.reset();
        forward_.discard_rows();
        forward_.reset();
        verified_ = false;
        active_.store(false, std::memory_order_release);
        request_id_ = 0U;
        prompt_digest_ = 0U;
        last_top_ = 0U;
    }
    // Retires rank 1's duplicate shadow replica strictly after ClusterOwnership::local publication (noexcept).
    void retire_shadow() noexcept {
        active_.store(false, std::memory_order_release);
        verified_ = false;
        request_id_ = 0U;
        prompt_digest_ = 0U;
        last_top_ = 0U;
        forward_.reset();
    }
    [[nodiscard]] bool active() const noexcept { return active_.load(std::memory_order_acquire); }
    [[nodiscard]] std::optional<sv::ClusterCheckpoint> checkpoint(
        std::uint64_t execution_fp, std::uint64_t layout_fp) const {
        if (verified_ || forward_.tp_ep2_active()) return std::nullopt;
        if (!active()) return sv::ClusterCheckpoint{0U, 0U, execution_fp, layout_fp};
        const auto frontier = forward_.position();
        if (frontier == 0U) return std::nullopt;
        const auto fnv_mix = [](std::uint64_t h, std::uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
            return h;
        };
        std::uint64_t state = fnv_mix(14695981039346656037ULL, layout_fp);
        for (const auto tok : forward_.token_history()) state = fnv_mix(state, tok);
        if (state == 0U) state = 1U;
        std::uint64_t cont = fnv_mix(14695981039346656037ULL, last_top_);
        cont = fnv_mix(cont, frontier);
        cont = fnv_mix(cont, speculative_ ? 1ULL : 0ULL);
        if (cont == 0U) cont = 1U;
        const std::uint64_t req = request_id_ != 0U ? request_id_ : prompt_digest_;
        if (req == 0U) return std::nullopt;
        return sv::ClusterCheckpoint{req, frontier, execution_fp, layout_fp, state, cont, 1U};
    }

    spec::ChainDrafter* lane_chain_drafter(std::uint32_t, std::uint32_t, std::uint64_t) override {
        return mtp_ ? &mtp_->chain() : nullptr;
    }
    std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t, std::uint32_t anchor, std::uint64_t) override {
        const bool pair = role_ != Role::solo && forward_.tp_world() == 2U;
        if (!pair) price_step(anchor);  // TP2: priced once at start-up; one-node / DP2: priced once and cached
        if (!dfly_) return {};
        const auto& prices = active_prices();
        dfly_->chain().enable_logit_offset();
        const auto block_prices = rows::block_options(prices);
        auto block = rows::block_arm(dfly_->chain(), dfly_->chain().policy(), block_prices,
            [this](std::uint64_t position, std::uint32_t width) { return forward_.dfly_room(position, width); },
            mtp_.has_value(), pair);
        if (mtp_) {
            auto arms = rows::ordered_arms({&mtp_->chain(), "mtp"}, std::move(block), prompt_tokens_, pair);
            return {std::move(arms[0]), std::move(arms[1])};
        }
        return {block, rows::block_lookup_fallback(block)};
    }
    void tune_lane_speculation(spec::BlockConfig& config) const override {
        rows::tune_drafter(config, active_prices());
    }
    void seed_lane_speculation(spec::BlockDrafter& drafter) const override {
        const auto& prices = active_prices();
        rows::seed_drafter(drafter, prices, mtp_ ? std::span<const double>(prices.chain_survival) : std::span<const double>{});
    }

    // TP (both ranks, the same point, before the service starts): the Arbiter's verify seeds from the plain step and
    // the measured link, as the native rank seeds them (apps/hy4_rank_main.cpp: every rank reads half of every weight,
    // plus the step's gathers at the agreed trip). Priced once per service; the online fit refines it per pass.
    double price_collective(double trip_ms, std::uint32_t gathers) {
        forward_.sync();
        forward_.reset();
        const double best = spec::probe_verify_step(forward_, 0U).value();
        forward_.reset();
        rows::seed_spec_options(prices_, best, 2U, trip_ms, gathers, {}, forward_.has_int4_experts(), /*online_fit=*/true);
        return best;
    }

    [[nodiscard]] const char* drafters() const {
        if (!speculative_) return "none";
        if (role_ == Role::tensor_follow) return "rank0";
        return options_.nextn ? (forward_.has_dfly() ? "mtp+dfly+lookup" : "mtp+lookup")
                              : (forward_.has_dfly() ? "dfly+lookup" : "lookup");
    }

private:
    std::optional<std::pair<hb::prime::Route, hb::prime::PairPrime>> routed_prime(
        std::size_t prompt_len, const std::function<bool()>* cancelled) const {
        if (forward_.tp_world() != 2U) return std::nullopt;
        if (!tp_prime_ || tp_prime_->gather == nullptr || options_.prompt_rows == 0U) return std::nullopt;
        hb::prime::PairPrime sp;
        sp.host_transport = [g = tp_prime_->gather]() -> dist::Transport& { return g->host_transport(); };
        sp.rank = tp_prime_->rank;
        sp.route = tp_prime_->route;
        sp.pack = tp_prime_->pack;
        sp.rows = options_.prompt_rows;
        if (cancelled && *cancelled) sp.cancelled = *cancelled;
        const auto route = hb::prime::route_for(forward_, prompt_len, sp);
        if (route == hb::prime::Route::one) return std::nullopt;
        const std::uint32_t pw = forward_.window_rows(static_cast<std::uint32_t>(prompt_len));
        if (route == hb::prime::Route::ring && !pair::ring::admits(pw, hb::prime::ring_width(pw, sp.rows))) return std::nullopt;
        if (route == hb::prime::Route::stages && pw == 0U) return std::nullopt;
        return std::make_pair(route, std::move(sp));
    }
    void prefill_impl(std::uint32_t, std::span<const std::uint32_t> tokens, bool first,
                      const std::function<bool()>* cancelled) {
        const auto selection = request_.take_prompt();
        if (!first) throw std::logic_error("Hy4 requires a whole-prompt prefill");
        forward_.sync();  // the old drafters' device buffers may still have queued work (a cancelled window)
        make_drafters(selection.target_only());
        prompt_tokens_ = tokens.size();
        verified_ = false;
        forward_.discard_rows();
        forward_.reset();
        auto* feed = feed_ ? static_cast<rows::PromptFeed*>(&*feed_)
                   : mtp_ ? static_cast<rows::PromptFeed*>(&*mtp_) : static_cast<rows::PromptFeed*>(dfly_ ? &*dfly_ : nullptr);
        std::vector<float> exact;
        const auto* logits = &exact;
        if (options_.prompt_rows != 0U && tokens.size() <= window_band_) {
            if (auto prime = routed_prime(tokens.size(), cancelled)) {
                std::vector<std::uint32_t> prompt(tokens.begin(), tokens.end());
                auto res = hb::prime::run(prime->first, forward_, prompt, feed, prime->second);
                if (res.cancelled) {
                    anchor_ = 0U;
                    return;
                }
                exact = std::move(res.logits);
            } else {
                if (feed) feed->install(tokens);
                logits = &forward_.prefill({tokens.begin(), tokens.end()});
            }
        } else {
            if (feed) feed->install(tokens);
            exact = rows::prefill_verify_rows(forward_, tokens, rows::kMaxVerifyRows, feed != nullptr,
                                              tokens.size() > 32568U && skip_dead_heads());
        }
        request_.remember(selection, *logits);
        anchor_ = prompt_anchor(*logits, selection.sampler.get(), tokens.size());
        last_top_ = selection.sampler ? prompt_anchor(*logits, nullptr, tokens.size()) : anchor_;
        const std::uint64_t seq = forward_.tp_world() == 2U ? ++joint_prefill_seq_ : ++local_prefill_seq_;
        std::uint64_t pd = 14695981039346656037ULL ^ seq;
        pd *= 1099511628211ULL;
        for (const auto tok : tokens) {
            pd ^= tok;
            pd *= 1099511628211ULL;
        }
        prompt_digest_ = pd != 0U ? pd : 1U;
        active_.store(true, std::memory_order_release);
        if (feed) {
            feed->finish_prompt(anchor_);
            if (mtp_) mtp_->chain().settle_prompt();
        }
    }
    void make_drafters(bool target_only) {
        feed_.reset();
        target_.reset();
        dfly_.reset();
        mtp_.reset();
        const bool drafts = speculative_ && role_ != Role::tensor_follow && !target_only;
        if (drafts && options_.nextn) mtp_.emplace(forward_);
        if (drafts && forward_.has_dfly()) dfly_.emplace(forward_, 0U);
        if (mtp_ && dfly_) feed_.emplace(forward_, *mtp_, *dfly_);
        target_.emplace(forward_, mtp_ ? &mtp_->chain() : nullptr);
    }
    [[nodiscard]] const rows::SpecOptions& active_prices() const noexcept {
        return (role_ != Role::solo && forward_.tp_world() == 2U) ? prices_ : solo_prices_;
    }
    // One node: the Arbiter's verify seeds from the plain step measured once per service (cached across HTTP requests).
    void price_step(std::uint32_t anchor) {
        double step_ms = 0.0;
        if (cached_solo_step_ms_ != nullptr && *cached_solo_step_ms_ > 0.0) {
            step_ms = *cached_solo_step_ms_;
        } else {
            step_ms = spec::probe_verify_step(forward_, anchor).value();
            if (cached_solo_step_ms_ != nullptr) *cached_solo_step_ms_ = step_ms;
        }
        rows::seed_spec_options(solo_prices_, step_ms, 1U, 0.0, 0U, {}, forward_.has_int4_experts(), /*online_fit=*/true);
    }

    hb::Forward& forward_;
    const hb::ForwardOptions& options_;
    bool speculative_;
    Role role_;
    std::optional<rows::MtpSource<hb::Forward>> mtp_;
    std::optional<rows::DflySource<hb::Forward>> dfly_;
    std::optional<rows::ArmsFeed<hb::Forward>> feed_;
    std::optional<rows::RowsTarget<hb::Forward>> target_;
    rows::SpecOptions prices_;
    rows::SpecOptions solo_prices_;
    std::vector<std::uint32_t> greedy_;
    LaneRequest request_;
    bool verified_ = false;
    std::atomic<bool> active_{false};
    std::uint32_t last_row_ = 0;
    std::uint64_t prompt_tokens_ = 0;
    std::uint64_t request_id_ = 0;
    std::uint64_t joint_prefill_seq_ = 0;
    std::uint64_t local_prefill_seq_ = 0;
    std::uint64_t prompt_digest_ = 0;
    std::uint32_t anchor_ = 0;
    std::uint32_t last_top_ = 0;
    std::uint64_t window_band_ = ::strix::hy4::profile::kNoPromptBound;
    double* cached_solo_step_ms_ = nullptr;
    std::optional<TpPrime> tp_prime_;
};

class Engine final : public sv::GenerationEngine {
    hb::ForwardOptions options_;
    hb::Forward forward_;
    bool speculation_;
    std::string block_source_;
    std::uint64_t window_band_;
    double cached_solo_step_ms_ = 0.0;
#ifdef STRIX_HY4_SERVE_VISION
    std::optional<PromptEmbeds> vision_embeds_;
    std::array<std::uint8_t, 32> mrope_axis_{};
#endif

public:
    Engine(hb::ForwardOptions options, bool speculation, std::string block_source,
           std::uint64_t window_band = ::strix::hy4::profile::kNoPromptBound
#ifdef STRIX_HY4_SERVE_VISION
           , std::optional<VisionConfig> vision_config = std::nullopt
#endif
           )
        : options_(std::move(options)), forward_(options_), speculation_(speculation),
          block_source_(std::move(block_source)), window_band_(window_band)
#ifdef STRIX_HY4_SERVE_VISION
          , vision_embeds_(vision_config ? std::optional<PromptEmbeds>(*vision_config) : std::nullopt)
          , mrope_axis_(vision_config ? ::strix::hy4::mrope_axis(*vision_config) : std::array<std::uint8_t, 32>{})
#endif
    {}

    std::uint64_t context_tokens() const override { return options_.context; }
    bool supports_sampling() const override { return kSerialSamples; }
    bool supports_logit_transforms() const override { return true; }
    bool supports_sampled_transforms() const override { return kSerialSamples; }
    bool supports_thinking_budget() const override { return true; }
    bool supports_sampled_thinking_budget() const override { return kSerialSamples; }
#ifdef STRIX_HY4_SERVE_VISION
    bool supports_embed_rows() const override { return vision_embeds_.has_value(); }
#endif
    std::vector<std::string> constraint_execution_routes() const override { return {"serial-host"}; }

    sv::GenerationStats generate(sv::GenerationJob& job) override {
        sv::GenerationStats stats;
        stats.prompt_tokens = job.prompt.size();
        if (job.prompt.size() >= options_.context || job.prompt.empty() || job.max_tokens == 0U) {
            stats.finish = "context";
            return stats;
        }
        const auto available = options_.context - static_cast<std::uint32_t>(job.prompt.size());
        const auto length = std::min(available, job.max_tokens);
        const bool speculative = speculation_ && length > 1U;  // Lane::max_window caps each round.
        Lane lane(forward_, options_, speculative, Lane::Role::solo, window_band_, &cached_solo_step_ms_);
        sv::CohortConfig config;
        config.context_draft = false;  // the LaneSpeculator owns lookup alongside the model arms
        config.max_draft = 0;
        config.prompt_slice = options_.context;
        config.lane_speculation.enabled = speculative;
        config.sampled_drafts = speculative;
        sv::CohortDecoder decoder(lane, config);

        sv::CohortRequest request;
        sv::bind_cohort_generation(job, request);
        struct SlotImageGuard {
            hb::Forward& fwd;
            bool bound = false;
            ~SlotImageGuard() {
                if (bound) try { fwd.clear_slot_image(0U); } catch (...) {}
            }
        } image_guard{forward_, false};
        if (job.embeds) {
#ifdef STRIX_HY4_SERVE_VISION
            if (!vision_embeds_) throw std::invalid_argument("hy4_flash requires --vision for image prompts");
            auto plan = vision_embeds_->plan(job.prompt, job.embeds, options_.context);
            if (!plan.empty()) {
                forward_.bind_slot_image(0U, plan, mrope_axis_);
                image_guard.bound = true;
            }
            request.prompt = std::move(plan.tokens);
#else
            throw std::invalid_argument("hy4_flash built without vision serving support");
#endif
        }
        request.sampler_options.acceptance = SampledAcceptance::coupled;
        std::shared_ptr<sv::LogitTransformSelection> transform_selection;
        if (const auto* spec = job.constraint.get(); spec != nullptr) {
            if (spec->program || spec->logprobs)
                throw std::invalid_argument("hy4_flash does not execute JSON grammar constraints or logprobs");
            if (spec->thinking || spec->transform.active()) {
                transform_selection = std::make_shared<sv::LogitTransformSelection>(
                    job.constraint, request.prompt.size(), sv::make_job_sampler(job.sampling, request.sampler_options));
                request.selection = transform_selection;
                request.selection_reads_logits = true;
                request.sampling = {};  // LogitTransformSelection owns every draw (penalties / logit_bias / thinking-budget-v1)
            }
        }
        if (available < job.max_tokens) request.context_tokens = available;
        request.cancelled = job.client_gone;
        request.publish = job.on_tokens;
        if (job.on_admitted) job.on_admitted();
        decoder.submit(std::move(request));
        decoder.run();
        const auto result = decoder.take_finished().front();
        if (!result.error.empty()) throw std::runtime_error(result.error);
        stats.finish = result.finish;
        stats.generated_tokens = result.ids.size();
        if (transform_selection)
            stats.constraint = transform_selection->verdict(result.finish, false, result.drafted > 0U);
        stats.prefill_ms = decoder.prompt_ms();
        stats.decode_ms = decoder.decode_ms();
        stats.cycles = result.steps;
        stats.proposed = result.drafted;
        stats.accepted = result.accepted;
        stats.sampling = result.sampling;
        if (!result.sampling_receipt.empty())
            stats.engine_extra.emplace_back("sampling_receipt", result.sampling_receipt);
        stats.engine_extra.emplace_back("hy4_speculation", speculative ? "true" : "false");
        stats.engine_extra.emplace_back("hy4_drafters", sv::Json(std::string(lane.drafters())).dump());
        stats.engine_extra.emplace_back("hy4_block_source", sv::Json(block_source_).dump());
        if (!result.lane_speculation.empty())
            stats.engine_extra.emplace_back("lane_speculation", result.lane_speculation);
        return stats;
    }
};
// --slots N > 1: one forward with N slots behind the shared slot cohort (hy4/hip/cohort_backend.hpp).
struct SlotService {
    hb::ForwardOptions options;
    hb::Forward forward;
    hb::HipCohortBackend backend;
#ifdef STRIX_HY4_SERVE_VISION
    struct ImagePlanEntry {
        std::uint64_t request_id = 0;
        strix::vision::ImagePromptPlan plan;
    };
    struct ImageState {
        PromptEmbeds embeds;
        std::array<std::uint8_t, 32> axis{};
        std::unordered_map<const strix::session::EmbedTable*, ImagePlanEntry> plans;
        std::unordered_map<std::uint64_t, const strix::session::EmbedTable*> by_request;
        explicit ImageState(const VisionConfig& cfg) : embeds(cfg), axis(::strix::hy4::mrope_axis(cfg)) {}
    };
    std::unique_ptr<ImageState> image_state;
#endif
    SlotService(hb::ForwardOptions o, std::uint32_t lanes, std::uint32_t prefill_rows, bool group_prompts)
        : options(std::move(o)), forward(options), backend(forward, lanes, prefill_rows, group_prompts, options.wide_cohort) {}
};
class PairStage {
public:
    static constexpr std::uint32_t kMaxSlotWindow = rows::kMaxVerifyRows;
    explicit PairStage(hb::Forward& forward)
        : forward_(forward), prefill_cap_(forward.prompt_windows() ? forward.max_positions() : rows::kMaxVerifyRows) {}

    std::uint32_t vocab() const { return forward_.config().vocab; }
    void configure_slots(std::uint32_t n) { forward_.configure_slots(n, prefill_cap_); }
    void reset_slot(std::uint32_t lane) { forward_.reset_slot(lane); }
    void release_slot(std::uint32_t) {}  // the next first prompt or restore seats the lane
    void commit_slots(std::span<const std::uint32_t> keep) { forward_.commit_slots(keep.data()); }

    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> picks) {
        prompt_ = false;
        (void)forward_.forward_slots(groups.data(), static_cast<std::uint32_t>(groups.size()), ids.data(), eager);
        if (forward_.has_head()) std::ranges::copy(forward_.rows_greedy(), picks.begin());
    }
    // Prompt windows (prompt_rows > 0 on both stages): a lone prompt piece runs over this stage's layer range unit by
    // unit, each unit's X rows crossing the seam (PackedLayerStage); the head stage picks the piece's last row by the
    // first-max rule from its logits (the one-node slot engine's rule, hy4_hip_rows.hpp SlotEngine).
    bool prompt_units_on() const { return forward_.prompt_windows(); }
    template <class Seam>
    void prompt_units(const session::SlotRows& piece, std::span<const std::uint32_t> ids, std::span<std::uint32_t> picks,
                      Seam& seam) {
        prompt_ = false;
        const hb::Forward::SeamHand hand{[&seam](std::span<std::byte> in) { seam.receive(in); },
                                         [&seam](std::span<const std::byte> out) { seam.send(out); }};
        forward_.forward_slot_prompt(piece, ids.data(), hand);
        prompt_ = true;
        if (!forward_.has_head()) return;
        const auto& logits = forward_.slot_prompt_logits();
        if (logits.size() != vocab() || picks.empty()) throw std::logic_error("hy4 pair: prompt piece logits");
        picks.back() = static_cast<std::uint32_t>(std::ranges::max_element(logits) - logits.begin());
    }
    std::size_t hidden_row_bytes() const { return forward_.seam_fp32_row_bytes(); }
    void export_hidden(float* out, std::uint32_t rows) { forward_.export_slot_hidden(out, rows); }
    void import_hidden(const float* in, std::uint32_t rows) { forward_.import_slot_hidden(in, rows); }
    void read_slot_logits(std::uint32_t row, std::span<float> out) {
        if (prompt_) {  // only a piece's last row is asked (PackedSlotCohort::read_final_logits)
            const auto& logits = forward_.slot_prompt_logits();
            std::copy_n(logits.begin(), std::min(out.size(), logits.size()), out.begin());
            return;
        }
        forward_.read_f32(forward_.rows_logits_device() + std::size_t{row} * vocab(), out.size(), out.data());
    }
    std::size_t packed_slot_state_bytes(std::uint32_t rows) const { return forward_.slot_state_bytes(rows); }
    void export_packed_slot(std::uint32_t lane, std::uint32_t rows, std::span<std::byte> state) {
        forward_.export_slot_state(lane, rows, state);
    }
    void import_packed_slot(std::uint32_t lane, std::uint32_t rows, std::span<const std::byte> state) {
        forward_.import_slot_state(lane, rows, state);
    }

private:
    hb::Forward& forward_;
    std::uint32_t prefill_cap_;
    bool prompt_ = false;  // the last pass was a windowed prompt piece
};

struct PairAssets {
    std::shared_ptr<dist::Transport> link;
    hb::Forward forward;
    PairStage stage;
    sv::PackedLayerStage<PairStage> layer;
    sv::PackedSlotCohort<sv::PackedLayerStage<PairStage>> backend;

    PairAssets(std::shared_ptr<dist::Transport> transport, const hb::ForwardOptions& options, std::uint32_t slots)
        : link(std::move(transport)), forward(options), stage(forward), layer(stage, *link, forward.has_head()),
          backend(layer, slots, std::max(rows::kMaxVerifyRows, options.verify_rows), options.context) {}
};

// Replica router admission (serve::worker_execution_identity): every GGUF part (the pair hello's model identity), the
// requested profile, the resolution fingerprint and the route, so two workers admit each other only on equal tokens.
std::string router_identity(const Options& options, const ModelContentIdentity& model, std::uint64_t profile,
                            const std::string& route, const std::string& rot_lut = {}) {
    char fingerprint[17];
    std::snprintf(fingerprint, sizeof fingerprint, "%016llx", static_cast<unsigned long long>(profile));
    return sv::worker_execution_identity("hy4", model_content_identity_hex(model),
        options.profile.profile ? ::strix::profile::name(*options.profile.profile) : "default",
        std::string("profile=") + fingerprint + "|route=" + route + rot_lut);
}

SessionAssets load_pair_service(const Options& options, const PackFacts& pack, hb::ForwardOptions native,
                                std::uint64_t profile, std::uint32_t prompt_rows) {
    const auto rank = options.pair_rank.value();
    const auto layers = load_hy4_config(native.parts.front()).layers;
    if (options.pair_cut >= layers) throw std::invalid_argument("--pair-cut must leave Hy4 layers on both ranks");
    native.first = rank == 0U ? 0U : options.pair_cut;
    native.last = rank == 0U ? options.pair_cut : layers;
    native.prompt_rows = prompt_rows;  // 0: the verify rows (hy4 profile pair_prompt_rows)
    native.head_q8 = false;
    const auto model = build_model_content_identity(::strix::hy4::hy4_model_content_files(native.parts));
    if (!options.peer.empty()) pair::set_env("HY4_SERVE_PEER", options.peer.c_str());
    if (!options.transport.empty()) pair::set_env("HY4_SERVE_TRANSPORT", options.transport.c_str());
    std::shared_ptr<dist::Transport> link = pair::open_link(rank, "HY4_SERVE", options.pair_port);
    const dist::PairAbortOnUnwind abort(link.get(), rank);
    auto local = std::make_shared<PairAssets>(link, native, options.slots);
    auto hello = pair::native_hello(0x48345331U, rank);
    hello.model_sha256 = model.bytes;
    hello.profile = profile;
    hello.placement = options.pair_cut;
    hello.contract[0] = layers;
    hello.contract[1] = local->forward.seam_row_bytes();
    hello.contract[2] = prompt_rows;  // both stages run the same prompt plan
    hello.contract[3] = native.prompt_window_band;
    (void)sv::agree_pair_cohort(local->backend, *link, hello);
    const auto grouping = sv::PrefillGroupPolicy::from_process_env();
    const auto width = rows::kMaxVerifyRows;
    const auto row_limit = local->backend.rows_per_forward();
    const bool windows = prompt_rows != 0U;
    // Prompt windows: a whole prompt is one lone piece (the one-node slot serve's rule: the same window plan, no rider
    // or group); else short verify-row passes that may group and ride.
    auto passes = windows ? sv::packed_short_prompt_passes(std::max(native.context, row_limit), width, 0U, false, false)
                          : sv::packed_short_prompt_passes(std::max(width, row_limit), width, 0U, true, true, {1U, 0U});
    if (windows) passes.group_reason = "hy4-solo-tiled-prefill";
    const auto group_policy = sv::bind_pair_packed_prompts(local->backend, *link, grouping, passes);
    sv::ReplicaOptions replica;
    replica.collective_reads = true;
    SessionAssets assets;
    if (rank == 1U) {
        assets.pair = std::make_unique<sv::PairCohortFollower>(local->backend, *link, replica, local);
        return assets;
    }
    const auto schedule = layer_pair_schedule(group_policy, local->backend.prompt_group_capacity().burst_rows != 0U,
                                              windows ? native.context : width);
    sv::CohortSessionHooks hooks;
    hooks.shared_thinking_budget = true;
    hooks.validate = [vocab = local->stage.vocab()](const sv::GenerationJob& job) {
        if (job.copy_rows || job.window_rows || job.prompt.size() < 2U ||
            std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid Hy4 pair prompt or per-request row override");
    };
    if (grouping.groups()) hooks.arrival_gather = std::chrono::milliseconds(2);
    sv::ApiConfig api;
    bind_api(api, options, pack);
    api.engine_description = windows ? "HIP Hy4 prompt-window layer pair" : "HIP Hy4 verify-row layer pair";
    api.status_slots = options.slots;
    {
        const auto id = router_identity(options, model, profile, "layers:" + std::to_string(options.pair_cut) + ":rows:" +
                                                                 std::to_string(prompt_rows),
                                        ::strix::hy4::rot_lut_route(native.rot_lut.get()));
        api.deployment.execution_identity = [id] { return id; };
    }
    api.request_timings = true;
    api.strict_context_limit = true;
    api.capabilities_extra = [common = std::move(api.capabilities_extra), cut = options.pair_cut,
                              groups = grouping.groups() && !windows, prompt_rows](sv::Json& out) {
        common(out);
        out.set("layer_cut", sv::Json(std::uint64_t{cut}));
        out.set("prompt_window_rows", sv::Json(std::uint64_t{prompt_rows}));
        out.set("prefill_group_rows", sv::Json(std::uint64_t{groups ? rows::kMaxVerifyRows : 0U}));
    };
    if (options.prefix_cache_mb != 0U) {
        const auto topology = "layers:" + std::to_string(options.pair_cut) +
                              (windows ? ":windows:" + std::to_string(prompt_rows) : std::string{});
        hooks.retention.identity = {model_content_identity_hex(model), std::to_string(profile), "hy4-slots-v1-" + topology, 1};
        hooks.retention.policy.max_entries = 64U;
        hooks.retention.policy.max_bytes = std::uint64_t{options.prefix_cache_mb} << 20U;
        if (options.sessions)
            sv::bind_pair_turns(hooks, api, topology, "hy4-chat", local->forward.slot_state_bytes(native.context));
    }
    auto tokenizer = std::make_shared<sv::BpeApiTokenizer>(::strix::hy4::load_hy4_tokenizer(options.gguf));
    auto service = std::make_unique<sv::PairCohortService>(local->backend, *link, schedule, std::move(hooks), replica,
                        std::move(api), sv::ApiTokenizerBinding(std::move(tokenizer)), 64U, std::function<bool()>{}, local);
    if (!options.prompt_u32.empty())
        std::cout << service->generate_tokens(options.prompt_u32, options.max_tokens, sv::hy4_stop_tokens).dump() << '\n';
    assets.pair = std::move(service);
    return assets;
}
// One whole-model lane on each rank. PairCohortService owns the queue and
// ReplicatedCohort sends the same work to the follower before joins can start.
// Under dual-role (--cluster-group), rank 1 also owns an independent solo Lane
// sharing the exact same Forward (with full TURBO + DFly2 + MTP drafters) for
// C=2 (DP2, 0 B wire, 0 weight reload) epochs fenced by ClusterHandoff.
struct TensorAssets {
    std::uint32_t rank = 0;
    hb::ForwardOptions options;
    hb::Forward forward;
    std::optional<sv::HipTpGather> gather;
    double cached_solo_step_ms = 0.0;
    Lane lane;
    std::optional<Lane> local_lane;
    std::atomic<bool> slot_reserved{false};
    std::atomic<bool> joint_reserved{false};
    std::atomic<std::uint64_t> local_live{0};
    std::atomic<std::uint64_t> published_epoch{0};
    std::atomic<sv::ClusterOwnership> published_ownership{sv::ClusterOwnership::joint};

    TensorAssets(hb::ForwardOptions native, bool speculative, std::uint32_t r, std::uint64_t window_band,
                 bool dual_role)
        : rank(r), options(std::move(native)), forward(options),
          lane(forward, options, speculative, r == 0U ? Lane::Role::tensor_lead : Lane::Role::tensor_follow,
               window_band, &cached_solo_step_ms) {
        if (dual_role && r == 1U)
            local_lane.emplace(forward, options, speculative, Lane::Role::solo, window_band, &cached_solo_step_ms);
    }
};

std::uint64_t fnv1a_nonzero(std::string_view text) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const unsigned char ch : text) {
        h ^= ch;
        h *= 1099511628211ULL;
    }
    return h != 0U ? h : 1U;
}

std::pair<std::uint64_t, std::uint64_t> pack_instance_id(std::string_view hex) {
    if (hex.size() != 32U) throw std::logic_error("worker_instance_id must be 32 hex chars");
    const auto parse_half = [](std::string_view s) {
        std::uint64_t v = 0;
        for (const char c : s) {
            v <<= 4U;
            if (c >= '0' && c <= '9') v |= static_cast<std::uint64_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint64_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint64_t>(c - 'A' + 10);
            else throw std::logic_error("worker_instance_id contains non-hex char");
        }
        return v;
    };
    return {parse_half(hex.substr(0U, 16U)), parse_half(hex.substr(16U, 16U))};
}

std::string unpack_instance_id(std::uint64_t hi, std::uint64_t lo) {
    char buf[33]{};
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(hi), static_cast<unsigned long long>(lo));
    return std::string(buf);
}

std::uint64_t random_nonzero_u64() {
    std::random_device rd;
    std::uint64_t v = (static_cast<std::uint64_t>(rd()) << 32U) | static_cast<std::uint64_t>(rd());
    return v != 0U ? v : 1U;
}

SessionAssets load_tensor_service(const Options& options, const PackFacts& pack, hb::ForwardOptions native,
                                  std::uint64_t profile, ::strix::profile::Name profile_tier, const ServedDecode& decode,
                                  std::uint64_t window_band) {
    const bool speculative = decode.speculation.enabled;
    const auto rank = options.pair_rank.value();
    const bool dual_role = !options.cluster_group.empty();
    const auto model = build_model_content_identity(::strix::hy4::hy4_model_content_files(native.parts));
    auto local = std::make_shared<TensorAssets>(std::move(native), speculative, rank, window_band, dual_role);
    if (!options.peer.empty()) pair::set_env("HY4_SERVE_PEER", options.peer.c_str());
    if (!options.transport.empty()) pair::set_env("HY4_SERVE_TRANSPORT", options.transport.c_str());
    else if (options.tp_device_exchange) pair::set_env("HY4_SERVE_TRANSPORT", "usb4gpu");
    const bool use_channel = envcfg::flag("STRIX_TP_CHANNEL", true);
    auto opened = pair::open_device_link(rank, "HY4_SERVE", options.pair_port, options.tp_device_exchange);
    const bool direct_open = opened.direct != nullptr;
    const std::string transport_receipt = opened.receipt;
    local->gather.emplace(std::move(opened), rank, std::size_t{2} << 20U, local->forward.stream_handle(), use_channel);
    auto& transport = local->gather->host_transport();
    const dist::PairAbortOnUnwind abort(&transport, rank);
    const bool tp_turbo = profile_tier == ::strix::profile::Name::turbo;
    const bool tp_fast = profile_tier == ::strix::profile::Name::fast || tp_turbo;
    std::string peer_instance;
    std::uint64_t cluster_generation = 0;
    {
        if (!transport.supports_peer_abort()) throw std::invalid_argument("TP2 serving requires peer cancellation");
        auto hello = pair::native_hello(0x48345431U, rank);  // H4T1
        hello.model_sha256 = model.bytes;
        hello.profile = profile;
        hello.route = md::phase_route_fingerprint(options.prefill_route, "");
        hello.placement = static_cast<std::uint32_t>(md::Form::tensor);
        hello.context = local->lane.max_positions();
        hello.slots = local->lane.lanes();
        hello.max_rows = local->lane.rows_per_forward();
        hello.transport_capabilities = transport.verifies_delivery() ? 0x80000000U : 0U;
        const std::uint64_t group_contract = dual_role ? (fnv1a_nonzero(options.cluster_group) << 2ULL) : 0ULL;
        const std::uint64_t dual_bits = dual_role
            ? (1024ULL | (local->forward.has_nextn() ? 2048ULL : 0ULL) | (local->forward.has_dfly() ? 4096ULL : 0ULL))
            : 0ULL;
        const bool pf_w4a4 = envcfg::strict_flag("STRIX_HY4_PF_W4A4_INT4", false);
        const std::uint64_t pf_bits = ::strix::hy4::profile::tp_prefill_hello_bits(
            pf_w4a4,
            pf_w4a4 ? envcfg::text("STRIX_HY4_PF_W4A4_RULE") : nullptr,
            envcfg::strict_flag("STRIX_HY4_PF_ROUTER_BF16_HILO", false));
        hello.contract = {local->options.prompt_rows, local->options.verify_rows,
                          envcfg::flag("STRIX_HY4_TP_JOIN_BF16", true), hb::rows::expert_union_enabled(),
                          envcfg::flag("STRIX_HY4_VERIFY_WINDOW", true), envcfg::flag("STRIX_ENGRAM_WINDOW_READ", true),
                          envcfg::flag("STRIX_INDEX_GROUP_WINDOW", true),
                          // Agree on the pair's route. Classic TP2 loads drafters on rank 0; dual-role loads on both.
                          decode.tensor_contract() | group_contract,
                          (use_channel ? 1ULL : 0ULL) | (direct_open ? 2ULL : 0ULL) |
                              (hb::rows::tp_verify_split_head_enabled() ? 4ULL : 0ULL) |
                              (hb::rows::tp_int8_wire_enabled(tp_turbo) ? 8ULL : 0ULL) |
                              (hb::rows::tp_engram_shard_enabled() ? 16ULL : 0ULL) |
                              (envcfg::flag("STRIX_HY4_ENGRAM_ASYNC", true) ? 32ULL : 0ULL) |
                              (engram::cache_i8_bf16_enabled() ? 64ULL : 0ULL) |
                              (::strix::q6p::kernels_enabled() ? 128ULL : 0ULL) |
                              (hb::rows::tp_allreduce85_enabled(tp_fast) ? 256ULL : 0ULL) |
                              (hb::rows::tp_ep2_enabled() ? 512ULL : 0ULL) | dual_bits | pf_bits |
                              (hb::prime::ring_auto_width() ? 1ULL << 17U : 0ULL) |
                              (Lane::skip_dead_heads() ? 1ULL << 18U : 0ULL) |
                              (envcfg::flag("STRIX_HY4_HIP_TAIL_VERIFY", false) ? 1ULL << 19U : 0ULL),
                          local->options.prompt_window_band};
        if (dual_role) {
            const auto [id_hi, id_lo] = pack_instance_id(sv::worker_instance_id());
            hello.offers[0] = id_hi;
            hello.offers[1] = id_lo;
            hello.offers[2] = rank == 0U ? random_nonzero_u64() : 0U;
        }
        const auto peer_hello = pair::exchange_hello(hello, [&](auto out, auto in) { transport.exchange(out, in); });
        if (dual_role) {
            peer_instance = unpack_instance_id(peer_hello.offers[0], peer_hello.offers[1]);
            cluster_generation = rank == 0U ? hello.offers[2] : peer_hello.offers[2];
            if (peer_instance.empty() || peer_instance == sv::worker_instance_id() || cluster_generation == 0U)
                throw std::runtime_error("hy4 serve tp2 dual-role: invalid peer instance or cluster generation");
        }
    }
    local->lane.set_tp_prime({&*local->gather, rank, options.prefill_route, model_content_identity_hex(model)});
    std::string priced;
    if (speculative) {  // both ranks, the same collectives at the same point: link probe and agreement, then the step
        const auto cost = local->gather->measure_link();
        local->forward.enable_tp(rank, local->gather->callback(), tp_turbo, tp_fast);
        const auto trip_ms = pair::tp::trip_cost(cost).latency_ms;
        const auto gathers = local->forward.tp_gathers_per_step();
        const double step_ms = local->lane.price_collective(trip_ms, gathers);
        priced = " priced step_ms=" + std::to_string(step_ms) + " trip_ms=" + std::to_string(trip_ms) +
                 " gathers=" + std::to_string(gathers) + " link=" + cost.describe();
    } else {
        local->forward.enable_tp(rank, local->gather->callback(), tp_turbo, tp_fast);
    }
    const auto gather_route_key = std::string(pair::gather_route_key(local->gather->route()));
    const auto gather_route_label = local->gather->route_label();
    const std::uint64_t nextn_mib = local->forward.nextn_bytes() >> 20U;
    const std::uint64_t dfly_mib = local->forward.dfly_bytes() >> 20U;
    const char* active_drafters = (dual_role && rank == 1U && local->local_lane)
        ? local->local_lane->drafters() : local->lane.drafters();
    std::cout << "hy4 serve tp2 rank=" << rank << " route=" << gather_route_label
              << (transport_receipt.empty() ? std::string{} : " transport=" + transport_receipt)
              << " slots=1 speculation="
              << (speculative ? "on drafters=" + std::string(active_drafters) : std::string("off")) << priced
              << " prompt="
              << (local->options.prompt_rows != 0U ? "windows rows=" + std::to_string(local->options.prompt_rows)
                                                   : std::string("verify-rows"))
              << " prefill_route=" << options.prefill_route
              << " head=" << (local->options.head_q8 ? "q8" : "exact")
              << (dual_role ? " cluster_group=" + options.cluster_group +
                              " drafter_mib=" + std::to_string(nextn_mib + dfly_mib) +
                              " (mtp=" + std::to_string(nextn_mib) + " dfly=" + std::to_string(dfly_mib) + ")"
                            : std::string{})
              << '\n';
    SessionAssets assets;
    sv::ReplicaOptions replica{};  // the TP head already gathers complete logits on both ranks
    if (!dual_role && rank == 1U) {
        assets.pair = std::make_unique<sv::PairCohortFollower>(local->lane, transport, replica, local);
        return assets;
    }
    sv::CohortConfig schedule;
    schedule.prompt_slice = local->options.context;
    schedule.context_draft = false;  // the LaneSpeculator owns lookup alongside the model arms (as the solo Engine)
    schedule.max_draft = 0;
    schedule.lane_speculation.enabled = speculative;
    // Greedy lanes draft. A sampled request keeps one row per pass: its coupled acceptance is a per-request option the
    // replicated session does not carry yet.
    schedule.sampled_drafts = false;
    sv::CohortSessionHooks hooks;
    hooks.shared_thinking_budget = true;
    hooks.validate = [vocab = local->forward.config().vocab](const sv::GenerationJob& job) {
        if (job.copy_rows || job.window_rows || job.prompt.empty() ||
            std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid Hy4 TP2 prompt or per-request row override");
    };
    sv::ApiConfig api;
    bind_api(api, options, pack);
    api.engine_description = dual_role ? "HIP Hy4 dual-role tensor/DP pair" : "HIP Hy4 tensor pair";
    api.status_slots = 1U;
    const auto execution_id = router_identity(options, model, profile, "tensor");
    api.deployment.execution_identity = [execution_id] { return execution_id; };
    api.request_timings = true;
    api.strict_context_limit = true;
    api.capabilities_extra = [common = std::move(api.capabilities_extra), drafters = std::string(active_drafters),
                              prefill_route = options.prefill_route, gather_route_key, gather_route_label,
                              dual_role, nextn_bytes = local->forward.nextn_bytes(),
                              dfly_bytes = local->forward.dfly_bytes()](sv::Json& out) {
        common(out);
        out.set("placement", sv::Json("tensor"));
        out.set("gather_route", sv::Json(gather_route_key));
        out.set("gather_route_label", sv::Json(gather_route_label));
        out.set("prefill_route", sv::Json(prefill_route));
        out.set("hy4_drafters", sv::Json(drafters));
        if (dual_role) {
            out.set("dual_role", sv::Json(true));
            out.set("drafter_nextn_bytes", sv::Json(nextn_bytes));
            out.set("drafter_dfly_bytes", sv::Json(dfly_bytes));
        }
    };
    if (dual_role) {
        const auto exec_fp = fnv1a_nonzero(execution_id);
        const auto layout_fp = fnv1a_nonzero(local->forward.state_layout());
        const auto resident = hy4_tp_replica_plan(exec_fp, layout_fp, local->forward.tp_ep2_active());
        if (!resident.complete()) {
            throw std::invalid_argument(
                "hy4 serve tp2 dual-role: refused because tp_ep2_active() sharded trunk experts "
                "(whole local weights required for C=1 TP2 <-> C=2 DP2 switching)");
        }
        const bool whole_drafter = hy4_tp_whole_drafter(
            speculative, decode.mtp, local->forward.has_nextn(),
            !local->options.dfly.empty(), local->forward.has_dfly());
        const std::uint64_t kv_per_slot = local->forward.slot_state_bytes(local->options.context);
        hooks.live_requests = [local](std::uint64_t live) {
            local->local_live.store(live, std::memory_order_release);
        };
        api.deployment.capacity_provider = [local, rank, kv_per_slot]() -> sv::ServeCapacity {
            if (rank == 0U) {
                const std::uint64_t busy =
                    (local->slot_reserved.load(std::memory_order_acquire) ||
                     local->local_live.load(std::memory_order_acquire) != 0U) ? 1U : 0U;
                return sv::fixed_slot_capacity(1U, busy, 0U, kv_per_slot);
            }
            const auto epoch_before = local->published_epoch.load(std::memory_order_acquire);
            const auto own = local->published_ownership.load(std::memory_order_acquire);
            const bool shadow = (own == sv::ClusterOwnership::joint) && local->lane.active();
            const auto epoch_after = local->published_epoch.load(std::memory_order_acquire);
            if (own == sv::ClusterOwnership::joint && shadow && epoch_before == epoch_after) {
                auto cap = sv::fixed_slot_capacity(1U, 1U, 0U, kv_per_slot);
                cap.shadow_slots = 1U;
                cap.shadow_kv_bytes = kv_per_slot;
                cap.shadow_epoch = epoch_before;
                return cap;
            }
            const std::uint64_t busy =
                (local->slot_reserved.load(std::memory_order_acquire) ||
                 local->local_live.load(std::memory_order_acquire) != 0U) ? 1U : 0U;
            return sv::fixed_slot_capacity(1U, busy, 0U, kv_per_slot);
        };
        sv::ClusterHandoffHooks handoff_hooks;
        handoff_hooks.quiesce = [local, rank, exec_fp, layout_fp](sv::ClusterOwnership target)
            -> std::optional<sv::ClusterCheckpoint> {
            if (rank == 1U && target == sv::ClusterOwnership::joint) {
                if (local->slot_reserved.load(std::memory_order_acquire) ||
                    local->local_live.load(std::memory_order_acquire) != 0U ||
                    (local->local_lane && local->local_lane->active()))
                    return std::nullopt;
                local->forward.sync();
                if (local->forward.tp_ep2_active()) return std::nullopt;
                return sv::ClusterCheckpoint{0U, 0U, exec_fp, layout_fp};
            }
            if (rank == 0U && target == sv::ClusterOwnership::local &&
                local->joint_reserved.load(std::memory_order_acquire) && !local->lane.active())
                return std::nullopt;
            local->forward.sync();
            return local->lane.checkpoint(exec_fp, layout_fp);
        };
        handoff_hooks.stage = [local](sv::ClusterOwnership target, std::uint64_t epoch) {
            local->forward.stage_tp_world(target == sv::ClusterOwnership::local, epoch);
        };
        handoff_hooks.context = local.get();
        handoff_hooks.publish = [](void* ctx, sv::ClusterOwnership target, std::uint64_t epoch) noexcept {
            auto* ta = static_cast<TensorAssets*>(ctx);
            const bool to_local = target == sv::ClusterOwnership::local;
            ta->forward.publish_tp_world(to_local, epoch);
            if (ta->rank == 1U && to_local) ta->lane.retire_shadow();
            ta->published_epoch.store(epoch, std::memory_order_release);
            ta->published_ownership.store(target, std::memory_order_release);
        };
        handoff_hooks.abort = [local] {
            if (local->gather) local->gather->host_transport().abort("hy4 tp2 cluster handoff aborted");
        };

        sv::ClusterAdmission admission;
        admission.peer_instance = peer_instance;
        admission.timeout = std::chrono::seconds(10);
        admission.reserve = [local](sv::ClusterOwnership reserved_for, const sv::HttpRequest&) -> std::shared_ptr<void> {
            bool expected = false;
            if (!local->slot_reserved.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
                return {};
            local->joint_reserved.store(reserved_for == sv::ClusterOwnership::joint, std::memory_order_release);
            return std::shared_ptr<void>(local.get(), [local](void*) noexcept {
                local->joint_reserved.store(false, std::memory_order_release);
                local->slot_reserved.store(false, std::memory_order_release);
            });
        };
        if (rank == 1U) {
            const auto leader_url = sv::parse_http_url(options.cluster_leader_url);
            const std::uint16_t leader_port = static_cast<std::uint16_t>(std::stoul(leader_url.port));
            const std::string group = options.cluster_group;
            const std::string self_id = sv::worker_instance_id();
            admission.request_split = [leader_host = leader_url.host, leader_port, group, self_id](
                                          std::chrono::milliseconds timeout) -> bool {
                sv::HttpClientRequest req;
                req.host = leader_host;
                req.port = leader_port;
                req.method = "POST";
                req.target = "/admin/cluster/split";
                req.headers.emplace_back("Content-Type", "application/json");
                const int ms = static_cast<int>(std::clamp<std::int64_t>(timeout.count(), 100, 60000));
                req.connect_timeout_ms = std::min(ms, 3000);
                req.idle_timeout_ms = ms;
                sv::Json payload = sv::Json::object();
                payload.set("peer", sv::Json(self_id));
                payload.set("group", sv::Json(group));
                payload.set("timeout_ms", sv::Json(static_cast<std::uint64_t>(ms)));
                const std::string body = payload.dump();
                req.body = body;
                std::string reply;
                const auto res = sv::http_fetch(req, reply, 65536U);
                return res.ok && res.head.status == 200;
            };
        }
        sv::ClusterWorker worker{
            options.cluster_group, rank, 1U, profile_tier,
            profile_tier == ::strix::profile::Name::standard, true};
        sv::CohortReplicaOwner owner{
            api.deployment, std::move(worker), cluster_generation, resident,
            std::move(handoff_hooks), std::move(admission), whole_drafter};
        sv::bind_cohort_ownership(replica, transport, std::move(owner), rank, 1U, speculative, execution_id);
        if (rank == 0U) {
            const auto handoff = replica.handoff;
            const std::string expected_peer = peer_instance;
            const std::string expected_group = options.cluster_group;
            api.engine_routes = [handoff, expected_peer, expected_group](
                                    const sv::HttpRequest& req, sv::HttpResponseWriter& res) -> bool {
                if (req.method != "POST" || req.path != "/admin/cluster/split") return false;
                try {
                    const auto parsed = sv::parse_json(req.body);
                    const auto* peer = parsed.find("peer");
                    const auto* group = parsed.find("group");
                    if (!peer || !peer->is_string() || peer->as_string() != expected_peer ||
                        !group || !group->is_string() || group->as_string() != expected_group) {
                        res.send(403, "application/json", "{\"ok\":false,\"error\":\"peer or group mismatch\"}");
                        return true;
                    }
                    std::int64_t timeout_ms = 10000;
                    if (const auto* t = parsed.find("timeout_ms"); t && t->is_number())
                        timeout_ms = std::clamp<std::int64_t>(t->as_int(), 100, 60000);
                    const bool ok = handoff->request(sv::ClusterOwnership::local, std::chrono::milliseconds(timeout_ms));
                    sv::Json out = sv::Json::object();
                    out.set("ok", sv::Json(ok));
                    out.set("epoch", sv::Json(handoff->epoch()));
                    res.send(ok ? 200 : 409, "application/json", out.dump());
                } catch (const std::exception&) {
                    res.send(400, "application/json", "{\"ok\":false,\"error\":\"invalid split control request\"}");
                }
                return true;
            };
        }
    }
    auto tokenizer = std::make_shared<sv::BpeApiTokenizer>(::strix::hy4::load_hy4_tokenizer(options.gguf));
    if (dual_role && rank == 1U) {
        assets.pair = std::make_unique<sv::PairCohortDualFollower>(
            local->lane, *local->local_lane, transport, schedule, std::move(hooks), replica,
            std::move(api), sv::ApiTokenizerBinding(std::move(tokenizer)), 64U, std::function<bool()>{}, local);
        return assets;
    }
    auto service = std::make_unique<sv::PairCohortService>(local->lane, transport, schedule, std::move(hooks), replica,
                        std::move(api), sv::ApiTokenizerBinding(std::move(tokenizer)), 64U, std::function<bool()>{}, local);
    if (!options.prompt_u32.empty())
        std::cout << service->generate_tokens(options.prompt_u32, options.max_tokens, sv::hy4_stop_tokens).dump() << '\n';
    assets.pair = std::move(service);
    return assets;
}
} // namespace

SessionAssets load_hip_service(const Options& options, const PackFacts& pack) {
    const auto decode = served_decode(options, pack);
    const auto context = effective_context(options, pack);
    if (context == 0U || context > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("hy4_flash serve needs a valid --ctx or GGUF context_length");

    hipDeviceProp_t prop{};
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&prop, device) != hipSuccess)
        throw std::runtime_error("hy4_flash serve could not query the selected HIP device");
    namespace hp = ::strix::hy4::profile;
    // Price the largest admitted prompt when sizing a persistent forward.
    const auto topology = options.pair_cut ? hp::Topology::pair : hp::Topology::one_node;
    hp::Regime regime{hp::device_of(prop.gcnArchName), topology, context - 1U};
    regime.tensor_split = options.tensor_pair;  // the same admission as the native rank's --tp-rank
    regime.slots = options.slots;  // expanded prompt attention is qualified for a single slot
    auto resolved = hp::resolve(regime, options.profile);
    // Persistent serving forward (--slots 1..N, --tp2, --pair-cut): each request picks its prompt route by its actual
    // prompt length, so the prompt-window cells resolve at the longest prompt of their gate band instead of being
    // declined for every request when --ctx exceeds 32,568 (or is omitted and defaults to the pack's 256K context).
    // Adopted only when nothing but prompt-window cells changes; STRIX_HY4_SERVE_PROMPT_BAND=0 restores the full-ctx check.
    std::uint64_t window_band = hp::kNoPromptBound;
    if (const auto band = hp::prompt_window_band(regime.device, topology);
        band != 0U && regime.prompt_tokens > band && !options.prompt_rows.has_value() &&
        ::strix::envcfg::flag("STRIX_HY4_SERVE_PROMPT_BAND", true)) {
        auto banded_regime = regime;
        banded_regime.prompt_tokens = band;
        auto banded = hp::resolve(banded_regime, options.profile);
        if (hp::differs_only_in_prompt_windows(*resolved, *banded)) {
            resolved = std::move(banded);
            window_band = band;
            std::cerr << "hy4 serve prompt windows: prompts up to " << band << " tokens (the gate band); longer "
                         "prompts of context " << context << " take the verify rows\n";
        }
    }
    hb::ForwardOptions native;
    native.context = static_cast<std::uint32_t>(context);
    native.prompt_window_band = window_band == hp::kNoPromptBound ? 0U : window_band;
    native.verify_rows = decode.verify_rows;
    if (::strix::hy4::is_hf_checkpoint_path(options.gguf)) native.parts.emplace_back(options.gguf);
    else for (const auto& part : weight_pack::gguf_parts(options.gguf)) native.parts.emplace_back(part);
    // hy4.1 HIP binds checked dense, head and routed expert (275/325) weights
    // on one node or with --pair-cut. A bound route excludes --tp2.
    native.rot_lut = ::strix::hy4::forward_rot_lut_pack(native.parts, resolved->resolution.profile, std::cerr);
    if (options.tensor_pair && native.rot_lut && !::strix::hy4::rot_lut_route(native.rot_lut.get()).empty())
        throw std::invalid_argument("--tp2 does not bind STRIX_ROT_LUT_PACK: one node or --pair-cut");
    // The other shared multipliers (paged KV, burst gear, paged lookup) have no binding here: refused or recorded.
    ::strix::hy4::require_unbound_levers(resolved->resolution.profile, std::cerr);
    const auto load_profile = forward_profile(resolved->resolution);
    native.prompt_rows = options.prompt_rows.value_or(load_profile.prompt_rows.value_or(native.prompt_rows));
    native.head_q8 = options.head_q8.value_or(load_profile.head_q8.value_or(native.head_q8));
    native.decode_iu4 = load_profile.decode_iu4;
    native.decode_q6 = load_profile.decode_q6;
    native.moe_route_bf16 = load_profile.moe_route_bf16;
    native.prefill_expert_a8 = resolved->prefill_expert_a8;
    native.prefill_moe_w4a4 = resolved->prefill_moe_w4a4;
    native.prompt_q8_f16 = load_profile.prompt_q8_f16;
    native.pf_router_wmma = load_profile.pf_router_wmma;
    const bool exact = resolved->resolution.profile == ::strix::profile::Name::standard;
    if (options.pair_cut != 0U) {
        sv::CohortConfig pair_schedule;
        (void)sv::bind_served_mixed_rounds(pair_schedule, options.mixed_rounds, options.slots, exact,
                                          "hy4-layer-pair-no-drafter");
        ::strix::profile::apply(resolved->resolution);
        const auto pair_rows = hp::pair_prompt_rows(resolved->resolution.profile, native.prompt_rows,
                                                    native.prompt_q8_f16, options.prompt_rows.has_value());
        std::cerr << "hy4 serve layer pair prompt="
                  << (pair_rows != 0U ? "windows rows=" + std::to_string(pair_rows) : std::string("verify-rows"))
                  << (native.prompt_q8_f16 ? " q8-f16" : "") << '\n';
        native.wide_cohort = decode.wide_cohort;
        return load_pair_service(options, pack, std::move(native), resolved->resolution.fingerprint(), pair_rows);
    }
    // Both drafters are rank-local in HTTP. Target verification stays collective.
    const bool enabled = decode.speculation.enabled;
    native.nextn = decode.load_mtp();
    const bool drafts_here = decode.drafts_here;
    const auto block_policy = options.block_drafter_policy_enabled
        ? ::strix::hy4::BlockDrafterPolicy{*options.block_drafter_policy_enabled, options.block_drafter_policy_sidecar}
        : ::strix::hy4::block_drafter_policy(options.model_id);
    const auto drafter = resolve_block_drafter(
        drafts_here ? options.dfly : "off", native.parts.front(), enabled,
        block_policy);
    if (!enabled && !options.dfly.empty() && options.dfly != "off")
        throw std::invalid_argument("--dfly needs speculative decode");
    if (drafts_here && options.dfly == "beside" && !drafter.enabled())
        throw std::invalid_argument(block_policy.block
            ? "--dfly beside needs a DFly2 shard beside the pack"
            : "--dfly beside is disabled by this model's drafter policy (block=false)");
    native.dfly = drafter.path;
    if (options.tensor_pair) {
        // Rank 1 runs odd windows in the window ring and exports their teacher hidden rows to rank 0's drafters.
        native.prompt_hidden = enabled && native.prompt_rows != 0U && options.prefill_route != "one";
        sv::report_serial_prefill_group(sv::PrefillGroupPolicy::from_process_env(), options.slots,
                                       "hy4-tensor-pair-one-slot");
        sv::CohortConfig pair_schedule;
        (void)sv::bind_served_mixed_rounds(pair_schedule, options.mixed_rounds, options.slots, exact,
                                          "hy4-tensor-pair-one-slot");
        ::strix::profile::apply(resolved->resolution);
        return load_tensor_service(options, pack, std::move(native), resolved->resolution.fingerprint(),
                                   resolved->resolution.profile, decode, window_band);
    }
    ::strix::profile::apply(resolved->resolution);
    std::string execution_identity;
    std::string model_hex;
    {
        const auto model = build_model_content_identity(::strix::hy4::hy4_model_content_files(native.parts));
        model_hex = model_content_identity_hex(model);
        execution_identity = router_identity(options, model, resolved->resolution.fingerprint(), "one-node",
                                             ::strix::hy4::rot_lut_route(native.rot_lut.get()));
    }
    auto tokenizer = std::make_shared<sv::BpeApiTokenizer>(::strix::hy4::load_hy4_tokenizer(options.gguf));
#ifdef STRIX_HY4_SERVE_VISION
    std::shared_ptr<VisionStack> vision_stack;
    if (!options.vision.empty()) {
        const std::filesystem::path vision_path =
            (options.vision == "auto") ? std::filesystem::path(options.gguf) : std::filesystem::path(options.vision);
        vision::TowerRequest tower_req;
#ifdef STRIX_HY4_SERVE_VISION_HIP
        tower_req.device_linked = true;
#endif
        tower_req.reference_tier = exact;
        tower_req.cpu = vision::tower_cpu_from_env();
        vision::DeviceTowerFactory device_factory;
#ifdef STRIX_HY4_SERVE_VISION_HIP
        device_factory = &vision::make_hip_tower;
#endif
        const sv::media::Limits media_limits;
        vision::DecodeLimits decode_limits;
        decode_limits.max_bytes = media_limits.max_image_bytes;
        decode_limits.max_pixels = media_limits.max_pixels;
        vision_stack = make_vision_stack_from_path(
            vision_path, [tok = tokenizer](const std::string& text) { return tok->encode(text, true); },
            decode_limits, tower_req, device_factory, VisionRecipe{}, pack.dialect.suffix);
        std::cerr << "hy4 serve vision on (" << vision_stack->encoder->arithmetic() << " tower: "
                  << vision_stack->tower.reason << ")\n";
        execution_identity += "|vision=" + vision_stack->bridge->identity();
    }
    const auto attach_vision = [&](SessionAssets& assets) {
        if (!vision_stack) return;
        assets.vision_adapter = std::shared_ptr<sv::ApiMediaAdapter>(vision_stack, vision_stack->bridge.get());
        assets.vision_arithmetic = vision_stack->encoder->arithmetic();
        assets.vision_on_epoch = [](std::uint64_t) {};
    };
#else
    if (!options.vision.empty())
        throw std::invalid_argument("--vision: built without Hy4 vision serving libraries");
#endif
    if (options.slots > 1U || options.prefix_cache_mb != 0U) {
        native.wide_cohort = decode.wide_cohort;
        // a whole prompt is one piece (the lone serve's Forward::prefill over the same windows: ids equal per lane)
        const std::uint32_t prefill_rows = native.context;
        const auto grouping = sv::PrefillGroupPolicy::from_process_env();
        auto slots = std::make_shared<SlotService>(std::move(native), options.slots, prefill_rows, grouping.groups());
        slots->backend.set_drafting(enabled);
        // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): after the prompt passes the HipCohortBackend set.
        const auto phase = sv::co_forward_phase_program(resolved->resolution.profile, {});
        slots->backend.cohort().set_phase_program(phase);
        sv::print_co_forward_receipt(stderr, "hy4", phase, slots->backend.cohort().forward_prompt_rows().phase_programs);
        SessionAssets assets;
        assets.tokenizer = std::move(tokenizer);
        assets.execution_identity = execution_identity;
        assets.cohort = &slots->backend.cohort();
#ifdef STRIX_HY4_SERVE_VISION
        if (vision_stack) {
            attach_vision(assets);
            slots->image_state = std::make_unique<SlotService::ImageState>(vision_stack->model);
            auto* state = slots->image_state.get();
            const std::uint64_t max_pos = slots->options.context;
            assets.prepare_embeds = [state, max_pos](const sv::GenerationJob& job, sv::CohortRequest& request) {
                if (!job.embeds) return;
                auto plan = state->embeds.plan(job.prompt, job.embeds, max_pos);
                request.embeds = job.embeds;
                request.prompt = plan.tokens;
                state->plans[job.embeds.get()] = {request.id, std::move(plan)};
                state->by_request[request.id] = job.embeds.get();
            };
            assets.withdraw_embeds = [state](std::uint64_t request_id) {
                const auto it = state->by_request.find(request_id);
                if (it == state->by_request.end()) return;
                state->plans.erase(it->second);
                state->by_request.erase(it);
            };
            slots->backend.cohort().set_embed_binder(
                [fwd = &slots->forward, state](std::uint32_t slot,
                                               const std::shared_ptr<const strix::session::EmbedTable>& table) {
                    if (!table) {
                        fwd->clear_slot_image(slot);
                        return;
                    }
                    const auto it = state->plans.find(table.get());
                    if (it == state->plans.end()) {
                        fwd->clear_slot_image(slot);
                        return;
                    }
                    fwd->bind_slot_image(slot, it->second.plan, state->axis);
                    state->by_request.erase(it->second.request_id);
                    state->plans.erase(it);
                });
        }
#endif
        assets.cohort_config.context_draft = enabled && draft_data::lookup;
        assets.cohort_config.lane_speculation.enabled = enabled;
        // round (one rows pass for every lane) or lanes (each lane's own speculator step) per live count, measured
        assets.cohort_config.lane_speculation.select_by_live =
            enabled && !options.lane_speculation && slots->backend.select_by_live();
        if (slots->options.wide_cohort) {
            assets.cohort_config.max_draft = enabled ? rows::kMaxVerifyRows - 1U : 0U;
            assets.cohort_config.price_mixed_rows = enabled && !options.mixed_rounds.requested;
        }
        assets.cohort_config.prompt_slice = prefill_rows;
        const auto* proposal_refusal = !slots->options.nextn ? "hy4-mtp-weights-unavailable"
            : !slots->backend.supports_round_drafts() ? "hy4-mtp-round-unavailable" : nullptr;
        const bool batch = sv::bind_served_mixed_rounds(assets.cohort_config, options.mixed_rounds, options.slots,
                                                      exact, options.slots == 1U ? "one-slot" : nullptr, proposal_refusal);
        assets.cohort_config.prompt_group = grouping;
        assets.cohort_config.burst_admission = assets.cohort->prompt_group_capacity().members > 1U;
        assets.cohort_config.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
        if (options.mixed_rounds.requested)
            slots->backend.set_round_drafts(batch, assets.cohort_config.trace_steps);
        if (options.prefix_cache_mb != 0U) {
            const std::string route_tag = std::string("one-node")
                + (slots->options.prompt_rows != 0U ? ":windows:" + std::to_string(slots->options.prompt_rows) : std::string{})
                + (slots->forward.has_nextn() ? ":mtp" : std::string{})
                + (slots->forward.has_dfly() ? ":dfly" : std::string{});
            const std::string format_tag = "hy4-slots-v2-" + route_tag
                + ::strix::hy4::rot_lut_route(slots->options.rot_lut.get());
            assets.retention.identity = {model_hex, std::to_string(resolved->resolution.fingerprint()), format_tag, 1};
            assets.retention.policy.max_entries = 64U;
            assets.retention.policy.max_bytes = std::uint64_t{options.prefix_cache_mb} << 20U;
            assets.retention_topology = route_tag;
            if (options.sessions) {
                const std::uint64_t draft_extra = slots->forward.has_nextn()
                    ? std::uint64_t{slots->forward.config().hidden} * sizeof(float) + 64U : 0U;
                assets.max_session_state_bytes = slots->forward.slot_state_bytes(slots->options.context) + draft_extra;
            }
        }
        assets.context_tokens = slots->options.context;
        assets.vocab = slots->forward.config().vocab;
        assets.owner = std::move(slots);
        return assets;
    }
    sv::report_serial_prefill_group(sv::PrefillGroupPolicy::from_process_env(), options.slots, "one-slot");
    sv::CohortConfig solo_schedule;
    (void)sv::bind_served_mixed_rounds(solo_schedule, options.mixed_rounds, options.slots, exact, "one-slot");
    SessionAssets assets;
    assets.tokenizer = std::move(tokenizer);
    assets.execution_identity = std::move(execution_identity);
#ifdef STRIX_HY4_SERVE_VISION
    attach_vision(assets);
    assets.engine = std::make_unique<Engine>(
        std::move(native), enabled, std::string(spec::drafter_source_name(drafter.source)), window_band,
        vision_stack ? std::optional<VisionConfig>(vision_stack->model) : std::nullopt);
#else
    assets.engine = std::make_unique<Engine>(std::move(native), enabled, std::string(spec::drafter_source_name(drafter.source)),
                                             window_band);
#endif
    return assets;
}
} // namespace strix::hy4::serve
