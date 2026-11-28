#include "strix/qwen35/hip_engine.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/run.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <csignal>
#include <iostream>
#include <string_view>
#include <utility>

namespace {
namespace q = strix::qwen35;
namespace sv = strix::serve;

std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop(int) { stopping.store(true, std::memory_order_relaxed); }

struct Options {
    std::string model;
    sv::HttpServerConfig http;
    q::HipEngineOptions engine;
    std::uint32_t slots = 8;
    bool draft = true, mixed = true, trace = false;
};

std::uint32_t number(std::string_view text, std::string_view option) {
    std::uint32_t value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument(std::string(option) + " expects an unsigned integer");
    return value;
}

Options parse(int argc, char** argv) {
    Options o;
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
        else if (flag == "--separate-prefill") o.mixed = false;
        else if (flag == "--linear-kv") o.engine.packed_paged_kv = false;
        else if (flag == "--trace-steps") o.trace = true;
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    if (o.model.empty() || o.engine.max_positions == 0 || o.slots == 0 || o.slots > q::HipEngine::max_rows())
        throw std::invalid_argument("--model, positive --context, and --slots in 1..16 are required");
    o.engine.prefill_rows = q::HipEngine::max_rows();
    return o;
}

sv::CohortConfig schedule(const Options& o) {
    sv::CohortConfig config;
    config.prompt_slice = q::HipEngine::max_rows();
    config.prompt_share = 0;
    config.forward_prompts = o.mixed;
    config.context_draft = o.draft;
    if (!o.draft) config.max_draft = 0;
    config.trace_steps = o.trace;
    return config;
}

class DenseService final : public sv::SessionService {
public:
    explicit DenseService(const Options& o)
        : tokenizer_(sv::BpeTokenizer::load_gguf(o.model)), engine_(q::HipEngine::from_gguf(o.model, o.engine)),
          backend_(*engine_, o.slots, q::HipEngine::max_rows(), o.engine.max_positions), queue_(64),
          session_(queue_, backend_, schedule(o), [vocab = engine_->vocab()](const sv::GenerationJob& job) {
              if (job.copy_rows || job.window_rows)
                  throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
              if (job.prompt.empty() || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
                  throw std::invalid_argument("invalid dense prompt token IDs");
          }),
          api_(api_config(o), tokenizer_, queue_, o.engine.max_positions, backend_.supports_final_logits()) {}

    sv::SessionRuntime& runtime() override { return session_.runtime(); }
    bool stop_requested() const noexcept override { return stopping.load(std::memory_order_relaxed); }
    void listening(const sv::HttpServerConfig&, std::uint16_t port) override {
        std::cerr << "Qwen dense cohort listening on port " << port << std::endl;
    }
    void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& response) override {
        api_.handle(request, response);
    }

private:
    sv::ApiConfig api_config(const Options& o) {
        sv::ApiConfig config;
        session_.configure_api(config);
        config.model_id = "qwen3.8-27b";
        config.engine_description = "HIP dense packed CohortDecoder";
        config.default_temperature = 0.0;
        config.request_timings = true;
        config.stop_tokens = {tokenizer_->eos_token()};
        config.capabilities_extra = [cohort = std::move(config.capabilities_extra), mixed = o.mixed, draft = o.draft,
                                     paged = o.engine.packed_paged_kv](sv::Json& value) {
            cohort(value);
            value.set("scheduler", "cohort");
            value.set("mixed_prefill", mixed);
            value.set("kv_layout", paged ? "paged" : "linear");
            value.set("drafter", draft ? "context" : "off");
        };
        return config;
    }

    std::shared_ptr<const sv::BpeTokenizer> tokenizer_;
    std::unique_ptr<q::HipEngine> engine_;
    sv::PackedSlotCohort<q::HipEngine> backend_;
    sv::GenerationQueue queue_;
    sv::CohortSession session_;
    sv::ApiService api_;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "strix-hip-qwen35-serve --model FILE [--slots N] [--context N] [--bind ADDRESS] [--port N]"
                         " [--no-draft] [--separate-prefill] [--linear-kv] [--trace-steps]\n";
            return 0;
        }
        const auto options = parse(argc, argv);
        DenseService service(options);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        sv::serve_session(options.http, service, true);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "strix-hip-qwen35-serve: " << error.what() << '\n';
        return 1;
    }
}
