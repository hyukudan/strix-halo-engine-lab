#include "../src/qwen35/cuda/cohort_backend.hpp"
#include "strix/device/cuda_enumerator.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/qwen35/serve_policy.hpp"
#include "strix/serve/cli_options.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/run.hpp"

#include <atomic>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <span>
#include <string_view>

namespace {
namespace q = strix::qwen35;
namespace sv = strix::serve;

std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop(int) { stopping.store(true, std::memory_order_relaxed); }

struct Options : sv::PackedServeOptions {
    q::EngineOptions engine;
};

Options parse(int argc, char** argv) {
    Options o;
    o.engine.turbo_weights = q::TurboWeights::automatic;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto next = strix::cli::value_after(argc, argv, i);
        if (o.read(flag, next, o.engine.max_positions)) continue;
        if (flag == "--profile") {
            if (std::string_view(next()) != "fast")
                throw std::invalid_argument("CUDA dense serving supports only --profile fast");
        } else if (flag == "--preset-kv") {
            if (std::string_view(next()) != "native")
                throw std::invalid_argument("CUDA dense serving supports only native KV");
        } else if (flag == "--no-mtp") o.engine.load_mtp = false;
        else if (flag == "--no-graphs") o.engine.use_graphs = false;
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
    hooks.validate = [vocab](const sv::GenerationJob& job) { q::cuda_packed.validate(job, vocab); };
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
        if (std::error_code missing; !options.model.empty() && std::filesystem::exists(options.model, missing)) {
            const auto drafter = !options.draft ? "off" : engine_->has_mtp() ? "mtp+context" : "context";
            auto values = sv::Json::object();
            values.set("mixed_prefill", sv::Json(options.mixed));
            values.set("identity", engine_->identity());
            values.set("drafter", sv::Json(drafter));
            values.set("route_key", sv::Json(q::effective_route_key(engine_->options(), drafter)));
            values.set("lane_speculation", sv::Json(options.draft && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false)));
            const auto text = values.dump();
            sv::bind_worker_execution_identity(config.deployment, "qwen35",
                strix::model_content_identity_hex(strix::pack_content_identity(options.model)), "fast",
                "cfg=" + strix::model_content_identity_hex(strix::sha256_bytes_fast(std::as_bytes(std::span(text)))));
        }
        config.model_id = "qwen3.8-27b";
        config.engine_description = "CUDA dense packed CohortDecoder";
        q::cuda_packed.bind(config, *tokenizer_);
        config.request_timings = true;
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
