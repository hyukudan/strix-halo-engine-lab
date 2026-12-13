#include "../src/qwen35/cuda/cohort_backend.hpp"
#include "strix/device/cuda_enumerator.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/run.hpp"

#include <atomic>
#include <charconv>
#include <csignal>
#include <iostream>
#include <string_view>

namespace {
namespace q = strix::qwen35;
namespace sv = strix::serve;

std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop(int) { stopping.store(true, std::memory_order_relaxed); }

struct Options {
    std::string model;
    sv::HttpServerConfig http;
    q::EngineOptions engine;
    std::uint32_t slots = 8;
    bool draft = true, mixed = true, trace = false;
};

std::uint32_t number(std::string_view text, std::string_view flag) {
    std::uint32_t result = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), result);
    if (ec != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument(std::string(flag) + " expects an unsigned integer");
    return result;
}

Options parse(int argc, char** argv) {
    Options o;
    o.engine.turbo_weights = q::TurboWeights::automatic;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto next = [&]() -> std::string_view {
            if (++i == argc) throw std::invalid_argument(std::string(flag) + " needs a value");
            return argv[i];
        };
        if (flag == "--model") o.model = next();
        else if (flag == "--slots") o.slots = number(next(), flag);
        else if (flag == "--context") o.engine.max_positions = number(next(), flag);
        else if (flag == "--bind") o.http.bind_address = next();
        else if (flag == "--port") {
            const auto port = number(next(), flag);
            if (port > 65535U) throw std::invalid_argument("--port exceeds 65535");
            o.http.port = static_cast<std::uint16_t>(port);
        } else if (flag == "--no-draft") o.draft = false;
        else if (flag == "--no-mtp") o.engine.load_mtp = false;
        else if (flag == "--no-graphs") o.engine.use_graphs = false;
        else if (flag == "--separate-prefill") o.mixed = false;
        else if (flag == "--trace-steps") o.trace = true;
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    const auto slot_limit = q::cuda_cohort_slot_limit();
    if (o.model.empty() || o.engine.max_positions == 0U || o.slots == 0U || o.slots > slot_limit)
        throw std::invalid_argument("--model, positive --context, and --slots in 1.." + std::to_string(slot_limit) + " are required");
    if (!o.draft) o.engine.load_mtp = false;
    return o;
}

sv::CohortConfig schedule(q::CudaCohortBackend& backend, const Options& options) {
    backend.drafts().set_drafting(options.draft);
    sv::CohortConfig config;
    config.prompt_slice = backend.rows_per_forward();
    config.prompt_group = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const auto* value = strix::envcfg::text(name);
        return std::string(value ? value : "");
    }).sized_to_pass_if_requested(backend.rows_per_forward());
    config.burst_admission = config.prompt_group.groups();
    config.forward_prompts = options.mixed;
    config.context_draft = options.draft;
    if (!options.draft) config.max_draft = 0;
    config.price_mixed_rows = options.draft && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false);
    config.trace_steps = options.trace;
    return config;
}

sv::CohortSessionHooks session_hooks(std::uint32_t vocab, bool trace) {
    sv::CohortSessionHooks hooks;
    hooks.validate = [vocab](const sv::GenerationJob& job) {
        if (job.copy_rows || job.window_rows)
            throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
        if (job.prompt.size() < 2U || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid dense prompt token IDs");
    };
    if (trace) hooks.annotate = [](const sv::GenerationJob&, const sv::CohortResult& result, sv::GenerationStats& stats) {
        auto ids = sv::Json::array();
        for (auto id : result.ids) ids.push(std::uint64_t(id));
        stats.engine_extra.emplace_back("generated_ids", ids.dump());
    };
    return hooks;
}

class DenseService final : public sv::SessionService {
public:
    explicit DenseService(const Options& options)
        : tokenizer_(sv::BpeTokenizer::load_gguf(options.model)),
          engine_(q::CudaEngine::from_gguf(options.model, options.engine)),
          slots_(*engine_), backend_(q::cuda_cohort_backend(slots_, options.slots)), queue_(64),
          session_(queue_, backend_, schedule(backend_, options), session_hooks(engine_->config().vocab, options.trace)),
          api_(api_config(options), tokenizer_, queue_, backend_.max_positions(), backend_.supports_final_logits()) {}

    sv::SessionRuntime& runtime() override { return session_.runtime(); }
    bool stop_requested() const noexcept override { return stopping.load(std::memory_order_relaxed); }
    void listening(const sv::HttpServerConfig&, std::uint16_t port) override {
        std::cerr << "CUDA Qwen dense cohort listening on port " << port << '\n';
    }
    void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& response) override {
        api_.handle(request, response);
    }

private:
    sv::ApiConfig api_config(const Options& options) {
        sv::ApiConfig config;
        session_.configure_api(config);
        config.model_id = "qwen3.8-27b";
        config.engine_description = "CUDA dense packed CohortDecoder";
        config.default_temperature = 0.0;
        config.request_timings = true;
        config.stop_tokens = {tokenizer_->eos_token()};
        config.capabilities_extra = [cohort = std::move(config.capabilities_extra), mixed = options.mixed,
                                     draft = options.draft, mtp = engine_->has_mtp(), identity = engine_->identity(),
                                     row_limit = backend_.rows_per_forward(), engine_options = engine_->options(),
                                     lane_spec = options.draft && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false)](sv::Json& value) {
            cohort(value);
            value.set("mixed_prefill", mixed);
            value.set("row_limit", std::uint64_t(row_limit));
            value.set("identity", identity);
            const auto drafter = !draft ? "off" : mtp ? "mtp+context" : "context";
            value.set("drafter", drafter);
            value.set("route_key", q::effective_route_key(engine_options, drafter));
            value.set("lane_speculation", lane_spec);
        };
        return config;
    }

    std::shared_ptr<const sv::BpeTokenizer> tokenizer_;
    std::unique_ptr<q::CudaEngine> engine_;
    q::CudaCohortSlots slots_;
    q::CudaCohortBackend backend_;
    sv::GenerationQueue queue_;
    sv::CohortSession session_;
    sv::ApiService api_;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto cli = strix::device::take_command_line(argc, argv);
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "strix-cuda-qwen35-serve --model FILE [--slots N] [--context N] [--bind ADDRESS] [--port N]"
                         " [--no-draft] [--no-mtp] [--no-graphs] [--separate-prefill] [--trace-steps]"
                         " [--devices FILE] [--device-id ID]\n"
                         "Accepts native GGUF and converted Strix NVFP4 GGUF models.\n";
            return 0;
        }
        const auto options = parse(argc, argv);
        strix::device::Request device;
        device.select = cli.select;
        device.profile = cli.profile;
        (void)strix::device::bind_cuda(std::move(device), cli.devices_path);
        DenseService service(options);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        sv::serve_session(options.http, service, true);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "strix-cuda-qwen35-serve: " << error.what() << '\n';
        return 1;
    }
}
