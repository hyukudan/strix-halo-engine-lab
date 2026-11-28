#include "hy4/serve/session_service.hpp"

#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "hy4/hy4_speculation.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/tokenizer.hpp"
#include "strix/weight_pack.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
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
        auto block = rows::block_arm(dfly_->chain(), rows::block_options(prices_),
            [this](std::uint64_t position, std::uint32_t width) { return forward_.dfly_room(position, width); },
            mtp_.has_value());
        if (mtp_) return {{&mtp_->chain(), "mtp"}, std::move(block)};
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
    const auto resolved = hp::resolve({hp::device_of(prop.gcnArchName), hp::Topology::one_node, context - 1U}, options.profile);
    hb::ForwardOptions native;
    native.context = static_cast<std::uint32_t>(context);
    native.verify_rows = rows::kMaxVerifyRows;
    for (const auto& part : weight_pack::gguf_parts(options.gguf)) native.parts.emplace_back(part);
    if (const auto* value = resolved->find("prompt_rows"); value && ::strix::profile::applied(value->status))
        native.prompt_rows = static_cast<std::uint32_t>(std::stoul(value->value));
    if (const auto* value = resolved->find("head_q8"); value && ::strix::profile::applied(value->status))
        native.head_q8 = value->value == "1";
    native.prompt_rows = options.prompt_rows.value_or(native.prompt_rows);
    native.head_q8 = options.head_q8.value_or(native.head_q8);
    SpeculationRun run;
    run.block_in_pack = pack.next_token_block;
    run.no_mtp = options.no_mtp;
    run.environment = envcfg::text(::strix::session::speculation_environment);
    const bool enabled = speculation(run).enabled;
    native.nextn = enabled && draft_data::mtp && pack.next_token_block;
    const auto drafter = resolve_block_drafter(options.dfly, native.parts.front(), enabled);
    if (options.dfly == "beside" && !drafter.enabled())
        throw std::invalid_argument("--dfly beside needs speculation and a DFly2 shard beside the pack");
    if (!enabled && !options.dfly.empty() && options.dfly != "off")
        throw std::invalid_argument("--dfly needs speculative decode");
    native.dfly = drafter.path;
    ::strix::profile::apply(resolved->resolution);
    auto tokenizer = std::make_shared<sv::BpeApiTokenizer>(sv::BpeTokenizer::load_gguf(options.gguf));
    return {std::move(tokenizer), std::make_unique<Engine>(std::move(native), enabled,
        std::string(spec::drafter_source_name(drafter.source)))};
}
} // namespace strix::hy4::serve
