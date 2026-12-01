#include "hy4/serve/session_service.hpp"

#include "hy4/hip/cohort_backend.hpp"
#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "hy4/hy4_speculation.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/hy4/profile_options.hpp"
#include "strix/pair/handshake_hip.hpp"
#include "strix/pair/link.hpp"
#include "strix/serve/packed_layer_stage.hpp"
#include "strix/serve/pair_cohort_service.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/tokenizer.hpp"
#include "strix/weight_pack.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace strix::hy4::serve {
namespace {
namespace hb = hipbind;
namespace rows = hb::rows;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

// One whole-model forward owns one KV lane. The shared cohort decoder
// owns admission, stop handling, and the request's LaneSpeculator.
class Lane final : public sv::CohortBackend {
public:
    Lane(hb::Forward& forward, const hb::ForwardOptions& options, bool speculative)
        : forward_(forward), options_(options), speculative_(speculative) {
        if (speculative_ && options_.nextn) mtp_.emplace(forward_);
        if (speculative_ && forward_.has_dfly()) dfly_.emplace(forward_, 0U);
        if (mtp_ && dfly_) feed_.emplace(forward_, *mtp_, *dfly_);
        target_.emplace(forward_, mtp_ ? &mtp_->chain() : nullptr);
    }

    std::uint32_t lanes() const override { return 1U; }
    std::uint32_t rows_per_forward() const override { return speculative_ ? rows::kMaxVerifyRows : 1U; }
    std::uint32_t max_positions() const override { return options_.context; }
    bool prefill_emits_first() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t) override { return anchor_; }

    void prefill(std::uint32_t, std::span<const std::uint32_t> tokens, bool first) override {
        if (!first) throw std::logic_error("Hy4 requires a whole-prompt prefill");
        prompt_tokens_ = tokens.size();
        forward_.sync();
        forward_.reset();
        auto* feed = feed_ ? static_cast<rows::PromptFeed*>(&*feed_)
                   : mtp_ ? static_cast<rows::PromptFeed*>(&*mtp_) : static_cast<rows::PromptFeed*>(dfly_ ? &*dfly_ : nullptr);
        if (feed) feed->install(tokens);
        std::vector<float> exact;
        const auto* logits = &exact;
        if (options_.prompt_rows != 0U) logits = &forward_.prefill({tokens.begin(), tokens.end()});
        else exact = rows::prefill_verify_rows(forward_, tokens, rows::kMaxVerifyRows, feed != nullptr);
        anchor_ = static_cast<std::uint32_t>(std::ranges::max_element(*logits) - logits->begin());
        if (feed) feed->finish_prompt(anchor_);
    }

    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (groups.size() != 1U || groups.front().lane != 0U)
            throw std::logic_error("Hy4 forward requires one verify group");
        if (speculative_) {
            target_->verify(tokens, greedy_);
            std::ranges::copy(greedy_, top.begin());
        } else {
            top.front() = forward_.step_greedy(tokens.front());
        }
    }

    void commit(std::span<const std::uint32_t> keep) override {
        if (speculative_) target_->commit(keep.front());
    }
    void release(std::uint32_t) override {}

    spec::ChainDrafter* lane_chain_drafter(std::uint32_t, std::uint32_t, std::uint64_t) override {
        return mtp_ ? &mtp_->chain() : nullptr;
    }
    std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t, std::uint32_t anchor, std::uint64_t) override {
        double best = std::numeric_limits<double>::infinity();
        for (unsigned trial = 0; trial < 2U; ++trial) {
            const auto begin = Clock::now();
            (void)forward_.step_greedy(anchor);
            best = std::min(best, elapsed(begin));
            forward_.rewind();
        }
        rows::seed_spec_options(prices_, best);
        if (!dfly_) return {};
        const auto block_prices = rows::block_options(prices_);
        dfly_->price_confidence(block_prices.verify_ms, block_prices.chain_flush_ms);
        auto block = rows::block_arm(dfly_->chain(), dfly_->chain().policy(), block_prices,
            [this](std::uint64_t position, std::uint32_t width) { return forward_.dfly_room(position, width); },
            mtp_.has_value());
        if (mtp_) {
            auto arms = rows::ordered_arms({&mtp_->chain(), "mtp"}, std::move(block), prompt_tokens_, false);
            return {std::move(arms[0]), std::move(arms[1])};
        }
        return {block, rows::block_lookup_fallback(block)};
    }
    void tune_lane_speculation(spec::BlockConfig& config) const override {
        rows::tune_drafter(config, prices_);
    }
    void seed_lane_speculation(spec::BlockDrafter& drafter) const override {
        rows::seed_drafter(drafter, prices_, mtp_ ? std::span<const double>(prices_.chain_survival) : std::span<const double>{});
    }

private:
    hb::Forward& forward_;
    const hb::ForwardOptions& options_;
    bool speculative_;
    std::optional<rows::MtpSource<hb::Forward>> mtp_;
    std::optional<rows::DflySource<hb::Forward>> dfly_;
    std::optional<rows::ArmsFeed<hb::Forward>> feed_;
    std::optional<rows::RowsTarget<hb::Forward>> target_;
    rows::SpecOptions prices_;
    std::vector<std::uint32_t> greedy_;
    std::uint64_t prompt_tokens_ = 0;
    std::uint32_t anchor_ = 0;
};

class Engine final : public sv::GenerationEngine {
    hb::ForwardOptions options_;
    hb::Forward forward_;
    bool speculation_;
    std::string block_source_;

public:
    Engine(hb::ForwardOptions options, bool speculation, std::string block_source)
        : options_(std::move(options)), forward_(options_), speculation_(speculation),
          block_source_(std::move(block_source)) {}

    std::uint64_t context_tokens() const override { return options_.context; }

    sv::GenerationStats generate(sv::GenerationJob& job) override {
        sv::GenerationStats stats;
        stats.prompt_tokens = job.prompt.size();
        if (job.prompt.size() >= options_.context || job.prompt.empty() || job.max_tokens == 0U) {
            stats.finish = "context";
            return stats;
        }
        const auto available = options_.context - static_cast<std::uint32_t>(job.prompt.size());
        const auto length = std::min(available, job.max_tokens);
        const bool speculative = speculation_ && length > 1U && available - length >= rows::kMaxVerifyRows;
        Lane lane(forward_, options_, speculative);
        sv::CohortConfig config;
        config.context_draft = false;  // the LaneSpeculator owns lookup alongside the model arms
        config.max_draft = 0;
        config.prompt_slice = options_.context;
        config.lane_speculation.enabled = speculative;
        sv::CohortDecoder decoder(lane, config);

        sv::CohortRequest request;
        request.prompt = job.prompt;
        request.max_tokens = job.max_tokens;
        if (available < job.max_tokens) request.context_tokens = available;
        request.stop = job.stop_tokens;
        request.cancelled = job.client_gone;
        request.publish = job.on_tokens;
        if (job.on_admitted) job.on_admitted();
        decoder.submit(std::move(request));
        decoder.run();
        const auto result = decoder.take_finished().front();
        if (!result.error.empty()) throw std::runtime_error(result.error);
        stats.finish = result.finish;
        stats.generated_tokens = result.ids.size();
        stats.prefill_ms = decoder.prompt_ms();
        stats.decode_ms = decoder.decode_ms();
        stats.cycles = result.steps;
        stats.proposed = result.drafted;
        stats.accepted = result.accepted;
        stats.engine_extra.emplace_back("hy4_speculation", speculative ? "true" : "false");
        const char* arms = "none";
        if (speculative) arms = options_.nextn ? (forward_.has_dfly() ? "mtp+dfly+lookup" : "mtp+lookup")
                                               : (forward_.has_dfly() ? "dfly+lookup" : "lookup");
        stats.engine_extra.emplace_back("hy4_drafters", sv::Json(std::string(arms)).dump());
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
    SlotService(hb::ForwardOptions o, std::uint32_t lanes, std::uint32_t prefill_rows, bool group_prompts)
        : options(std::move(o)), forward(options), backend(forward, lanes, prefill_rows, group_prompts) {}
};
class PairStage {
public:
    explicit PairStage(hb::Forward& forward) : forward_(forward) {}

    std::uint32_t vocab() const { return forward_.config().vocab; }
    void configure_slots(std::uint32_t n) { forward_.configure_slots(n, rows::kMaxVerifyRows); }
    void reset_slot(std::uint32_t lane) { forward_.reset_slot(lane); }
    void release_slot(std::uint32_t) {}  // the next first prompt or restore seats the lane
    void commit_slots(std::span<const std::uint32_t> keep) { forward_.commit_slots(keep.data()); }

    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> picks) {
        (void)forward_.forward_slots(groups.data(), static_cast<std::uint32_t>(groups.size()), ids.data(), eager);
        if (forward_.has_head()) std::ranges::copy(forward_.rows_greedy(), picks.begin());
    }
    std::size_t hidden_row_bytes() const { return forward_.seam_row_bytes(); }
    void export_hidden(float* out, std::uint32_t rows) { forward_.export_slot_hidden(out, rows); }
    void import_hidden(const float* in, std::uint32_t rows) { forward_.import_slot_hidden(in, rows); }
    void read_slot_logits(std::uint32_t row, std::span<float> out) {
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
};

struct PairAssets {
    std::shared_ptr<dist::Transport> link;
    hb::Forward forward;
    PairStage stage;
    sv::PackedLayerStage<PairStage> layer;
    sv::PackedSlotCohort<sv::PackedLayerStage<PairStage>> backend;

    PairAssets(std::shared_ptr<dist::Transport> transport, const hb::ForwardOptions& options, std::uint32_t slots)
        : link(std::move(transport)), forward(options), stage(forward), layer(stage, *link, forward.has_head()),
          backend(layer, slots, rows::kMaxVerifyRows, options.context) {}
};

SessionAssets load_pair_service(const Options& options, const PackFacts& pack, hb::ForwardOptions native,
                                std::uint64_t profile) {
    const auto rank = options.pair_rank.value();
    const auto layers = Config::from_gguf(native.parts.front()).layers;
    if (options.pair_cut >= layers) throw std::invalid_argument("--pair-cut must leave Hy4 layers on both ranks");
    native.first = rank == 0U ? 0U : options.pair_cut;
    native.last = rank == 0U ? options.pair_cut : layers;
    native.prompt_rows = 0U;
    native.head_q8 = false;
    std::vector<ModelContentFile> files;
    for (std::size_t i = 0; i < native.parts.size(); ++i)
        files.push_back({std::to_string(i), native.parts[i]});
    const auto model = build_model_content_identity(files);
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
    (void)sv::agree_pair_cohort(local->backend, *link, hello);
    const auto grouping = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const auto* value = envcfg::text(name);
        return std::string(value ? value : "");
    }, sv::PrefillGroupPolicy::Mode::automatic);
    const auto width = rows::kMaxVerifyRows;
    const auto group_policy = sv::bind_pair_packed_prompts(local->backend, *link, grouping,
        sv::packed_short_prompt_passes(width, width, 0U, true, true, {1U, 0U}));
    sv::ReplicaOptions replica;
    replica.collective_reads = true;
    SessionAssets assets;
    if (rank == 1U) {
        assets.pair = std::make_unique<sv::PairCohortFollower>(local->backend, *link, replica, local);
        return assets;
    }
    sv::CohortConfig schedule;
    schedule.prompt_slice = rows::kMaxVerifyRows;
    schedule.prompt_slice_decoding = rows::kMaxVerifyRows;
    schedule.prompt_share = 0;
    schedule.prompt_group = group_policy;
    schedule.burst_admission = local->backend.prompt_group_capacity().burst_rows != 0U;
    schedule.forward_prompts = true;
    schedule.context_draft = false;
    schedule.max_draft = 0;
    schedule.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
    sv::CohortSessionHooks hooks;
    hooks.validate = [vocab = local->stage.vocab()](const sv::GenerationJob& job) {
        if (job.copy_rows || job.window_rows || job.prompt.size() < 2U ||
            std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid Hy4 pair prompt or per-request row override");
    };
    if (grouping.groups()) hooks.arrival_gather = std::chrono::milliseconds(2);
    sv::ApiConfig api;
    bind_api(api, options, pack);
    api.engine_description = "HIP Hy4 verify-row layer pair";
    api.status_slots = options.slots;
    api.request_timings = true;
    api.strict_context_limit = true;
    api.capabilities_extra = [cut = options.pair_cut, groups = grouping.groups()](sv::Json& out) {
        out.set("layer_cut", sv::Json(std::uint64_t{cut}));
        out.set("prefill_group_rows", sv::Json(std::uint64_t{groups ? rows::kMaxVerifyRows : 0U}));
    };
    if (options.prefix_cache_mb != 0U) {
        const auto topology = "layers:" + std::to_string(options.pair_cut);
        hooks.retention.identity = {model_content_identity_hex(model), std::to_string(profile), "hy4-slots-v1-" + topology, 1};
        hooks.retention.policy.max_entries = 64U;
        hooks.retention.policy.max_bytes = std::uint64_t{options.prefix_cache_mb} << 20U;
        if (options.sessions)
            sv::bind_pair_turns(hooks, api, topology, "hy4-chat", local->forward.slot_state_bytes(native.context));
    }
    auto tokenizer = std::make_shared<sv::BpeApiTokenizer>(sv::BpeTokenizer::load_gguf(options.gguf));
    auto service = std::make_unique<sv::PairCohortService>(local->backend, *link, schedule, std::move(hooks), replica,
                        std::move(api), sv::ApiTokenizerBinding(std::move(tokenizer)), 64U, std::function<bool()>{}, local);
    if (!options.prompt_u32.empty())
        std::cout << service->generate_tokens(options.prompt_u32, options.max_tokens, sv::hy4_stop_tokens).dump() << '\n';
    assets.pair = std::move(service);
    return assets;
}
} // namespace

SessionAssets load_hip_service(const Options& options, const PackFacts& pack) {
    const auto context = options.ctx ? options.ctx : pack.context_length;
    if (context == 0U || context > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("hy4_flash serve needs a valid --ctx or GGUF context_length");

    hipDeviceProp_t prop{};
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&prop, device) != hipSuccess)
        throw std::runtime_error("hy4_flash serve could not query the selected HIP device");
    namespace hp = ::strix::hy4::profile;
    // Price the largest admitted prompt when sizing a persistent forward.
    const auto topology = options.pair_cut ? hp::Topology::pair : hp::Topology::one_node;
    const auto resolved = hp::resolve({hp::device_of(prop.gcnArchName), topology, context - 1U}, options.profile);
    hb::ForwardOptions native;
    native.context = static_cast<std::uint32_t>(context);
    native.verify_rows = rows::kMaxVerifyRows;
    for (const auto& part : weight_pack::gguf_parts(options.gguf)) native.parts.emplace_back(part);
    const auto load_profile = forward_profile(resolved->resolution);
    native.prompt_rows = options.prompt_rows.value_or(load_profile.prompt_rows.value_or(native.prompt_rows));
    native.head_q8 = options.head_q8.value_or(load_profile.head_q8.value_or(native.head_q8));
    native.decode_iu4 = load_profile.decode_iu4;
    native.prefill_expert_a8 = resolved->prefill_expert_a8;
    if (options.pair_cut != 0U) {
        ::strix::profile::apply(resolved->resolution);
        return load_pair_service(options, pack, std::move(native), resolved->resolution.fingerprint());
    }
    SpeculationRun run;
    run.block_in_pack = pack.next_token_block;
    run.no_mtp = options.no_mtp;
    run.environment = envcfg::text(::strix::session::speculation_environment);
    const bool enabled = speculation(run).enabled;
    native.nextn = enabled && draft_data::mtp && pack.next_token_block;
    const auto drafter = resolve_block_drafter(
        options.slots > 1U ? "off" : options.dfly, native.parts.front(), enabled);
    if (options.dfly == "beside" && !drafter.enabled())
        throw std::invalid_argument("--dfly beside needs speculation and a DFly2 shard beside the pack");
    if (!enabled && !options.dfly.empty() && options.dfly != "off")
        throw std::invalid_argument("--dfly needs speculative decode");
    native.dfly = drafter.path;
    ::strix::profile::apply(resolved->resolution);
    auto tokenizer = std::make_shared<sv::BpeApiTokenizer>(sv::BpeTokenizer::load_gguf(options.gguf));
    if (options.slots > 1U) {  // DFly2's rows alias one sequence's caches: the slots draft with the MTP chain per lane
        // a whole prompt is one piece (the lone serve's Forward::prefill over the same windows: ids equal per lane)
        const std::uint32_t prefill_rows = native.context;
        const auto grouping = sv::PrefillGroupPolicy::from_env([](const char* name) {
            const auto* value = envcfg::text(name);
            return std::string(value ? value : "");
        });
        auto slots = std::make_shared<SlotService>(std::move(native), options.slots, prefill_rows, grouping.groups());
        slots->backend.set_drafting(enabled);
        SessionAssets assets;
        assets.tokenizer = std::move(tokenizer);
        assets.cohort = &slots->backend.cohort();
        assets.cohort_config.context_draft = enabled && draft_data::lookup;
        assets.cohort_config.lane_speculation.enabled = enabled;
        // round (one rows pass for every lane) or lanes (each lane's own speculator step) per live count, measured
        assets.cohort_config.lane_speculation.select_by_live = enabled && slots->backend.select_by_live();
        assets.cohort_config.prompt_slice = prefill_rows;
        assets.cohort_config.prompt_group = grouping;
        assets.cohort_config.burst_admission = assets.cohort->prompt_group_capacity().members > 1U;
        assets.cohort_config.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
        assets.context_tokens = slots->options.context;
        assets.vocab = slots->forward.config().vocab;
        assets.owner = std::move(slots);
        return assets;
    }
    SessionAssets assets;
    assets.tokenizer = std::move(tokenizer);
    assets.engine = std::make_unique<Engine>(std::move(native), enabled, std::string(spec::drafter_source_name(drafter.source)));
    return assets;
}
} // namespace strix::hy4::serve
