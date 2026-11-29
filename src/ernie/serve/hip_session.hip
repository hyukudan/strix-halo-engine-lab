// ERNIE serve device binding: the pair session protocol (include/strix/ernie/pair_session.hpp) over the HIP rank
// (src/ernie/hip/rank_device.hpp), the same classes the native rank runs. Rank 0 = engine of the HTTP leader, rank 1 =
// the follower loop. Nothing here is resident between requests except the weights of the rank itself.
#include "ernie/hip/dspark_binding.hpp"
#include "ernie/serve/session_service.hpp"
#include "strix/ernie/pair_speculation.hpp"
#include "strix/pair/link.hpp"
#include "strix/serve/job_sampling.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <utility>

namespace strix::ernie::serve_engine {
namespace {

class Engine final : public sv::GenerationEngine {
    device::HipRank rank_;
    std::unique_ptr<dist::Transport> link_;
    std::uint32_t context_;
    pair::Settings settings_;  // the prompt window: --prefill-window or --window-costs (prompt_window)
    unsigned requests_ = 0;
    TokenSamplerOptions sampler_options_;
    std::string draft_;

public:
    Engine(const Options& options, const TokenSamplerOptions& sampler)
        : rank_(0U, options.pair.model, options.pair.context), context_(options.pair.context), settings_(options.pair),
          sampler_options_(sampler), draft_(options.pair.draft) {
        link_ = ::strix::pair::open_link(0U, "ERNIE", options.pair.port);
    }
    ~Engine() override {
        try { pair::lead_done(*link_); } catch (const std::exception&) {}  // the follower leaves its loop; a dead link is fine
    }

    std::uint64_t context_tokens() const override { return context_; }
    bool supports_sampling() const override { return true; }

    sv::GenerationStats generate(sv::GenerationJob& job) override {
        sv::GenerationStats stats;
        stats.prompt_tokens = job.prompt.size();
        const auto sampler = sv::make_job_sampler(job.sampling, sampler_options_);
        pair::LeadRequest request;
        request.prompt = job.prompt;
        request.max_tokens = job.max_tokens;
        request.stops = job.stop_tokens;
        request.chat = requests_++;
        request.context = context_;
        request.window = pair::prompt_window(settings_, request.prompt.size());
        if (sampler)
            request.sample = [sampler](std::span<const float> logits, std::uint64_t position) {
                return sampler->decide(logits, position, nullptr).token;
            };
        request.publish = [&](std::span<const std::uint32_t> tokens) { return !job.on_tokens || job.on_tokens(tokens); };
        if (job.on_admitted) job.on_admitted();
        const auto result = pair::generate(rank_, *link_, request, draft_);
        stats.generated_tokens = result.generated;
        stats.cycles = result.cycles;
        stats.prefill_ms = result.ttft_ms;
        stats.decode_ms = result.total_ms - result.ttft_ms;
        stats.finish = result.finish;
        if (sampler) stats.sampling = "sampling-v1";
        if (!result.speculation.empty()) stats.engine_extra.emplace_back("lane_speculation", result.speculation);
        stats.engine_extra.emplace_back("ernie_pair", "true");
        return stats;
    }
};

}  // namespace

SessionAssets load_hip_service(const Options& options, const TokenSamplerOptions& sampler) {
    SessionAssets assets;
    if (options.pair.rank == 1U) {
        assets.follow = [options] {
            device::HipRank rank(1U, options.pair.model, options.pair.context);
            device::DsparkBinding draft(rank, options.pair.draft);
            auto link = ::strix::pair::open_link(1U, "ERNIE", options.pair.port);
            std::printf("ernie rank 1 ready layers [%u, %u) device GiB=%.2f\n", rank.first(), rank.last(),
                        double(rank.weights().device_bytes()) / 1073741824.0);
            std::fflush(stdout);
            const auto steps = pair::follow(rank, *link, draft.hooks());
            std::printf("ernie rank 1 done steps=%llu\n", static_cast<unsigned long long>(steps));
            return 0;
        };
        return assets;
    }
    assets.tokenizer = sv::load_ernie_tokenizer(tokenizer_path(options));
    assets.engine = std::make_unique<Engine>(options, sampler);
    std::printf("ernie rank 0 ready context %u\n", options.pair.context);
    std::fflush(stdout);
    return assets;
}

}  // namespace strix::ernie::serve_engine
