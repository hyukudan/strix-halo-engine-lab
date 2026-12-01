#include "strix/env_flags.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/pair/link.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/packed_layer_stage.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/pair_cohort_service.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <csignal>
#include <iostream>
#include <memory>
#include <string_view>
#include <utility>

namespace {
namespace q = strix::qwen35;
namespace sv = strix::serve;

std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop(int) { stopping.store(true, std::memory_order_relaxed); }

struct Options {
    std::string model, prompt_u32;
    sv::HttpServerConfig http;
    q::HipEngineOptions engine;
    sv::PrefillGroupPolicy prompt_groups;
    std::uint32_t slots = 8, pair_cut = 0, prefix_cache_mb = 0, max_tokens = 4096;
    std::uint16_t pair_port = 29650;
    bool sessions = false;
    q::HipDenseSpecArgs spec;
    bool draft = true, mixed = true, trace = false;
};

// Per-lane MTP drafts of the packed cohort: the model's MTP layer (in the GGUF) on each slot's own MTP cache, every
// asked lane drafted in one MTP round (HipEngine::mtp_slot_rows).
using Drafts = sv::SlotMtpDrafts<q::HipEngine, q::HipChainDev>;
static_assert(strix::spec::MtpRoundEngine<q::HipEngine>, "HipEngine: MTP round hook");

std::uint32_t number(std::string_view text, std::string_view option) {
    std::uint32_t value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument(std::string(option) + " expects an unsigned integer");
    return value;
}

Options parse(int argc, char** argv) {
    Options o;
    constexpr auto group_rows = sv::PrefillGroupPolicy::kDefaultMaxRows;
    o.prompt_groups = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const char* value = strix::envcfg::text(name);
        return std::string(value ? value : "");
    }, sv::PrefillGroupPolicy::Mode::automatic, group_rows + 1U);
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto next = [&]() -> std::string_view {
            if (++i == argc) throw std::invalid_argument(std::string(flag) + " needs a value");
            return argv[i];
        };
        if (flag == "--model") o.model = next();
        else if (flag == "--prompt-u32") {
            o.prompt_u32 = next();
            if (o.prompt_u32.empty()) throw std::invalid_argument("--prompt-u32 needs a path");
        } else if (flag == "--max-tokens") {
            o.max_tokens = number(next(), flag);
            if (o.max_tokens == 0U) throw std::invalid_argument("--max-tokens must be positive");
        } else if (flag == "--slots") o.slots = number(next(), flag);
        else if (flag == "--packed-rows") o.engine.packed_rows = number(next(), flag);
        else if (flag == "--context") o.engine.max_positions = number(next(), flag);
        else if (flag == "--pair-cut") {
            o.pair_cut = number(next(), flag);
            if (o.pair_cut == 0U) throw std::invalid_argument("--pair-cut must be positive");
        } else if (flag == "--pair-port") {
            const auto port = number(next(), flag);
            if (port == 0 || port > 65535U) throw std::invalid_argument("--pair-port expects 1..65535");
            o.pair_port = static_cast<std::uint16_t>(port);
        } else if (flag == "--prefix-cache-mb") o.prefix_cache_mb = number(next(), flag);
        else if (flag == "--sessions") o.sessions = true;
        else if (flag == "--bind") o.http.bind_address = next();
        else if (flag == "--port") {
            const auto port = number(next(), flag);
            if (port > 65535U) throw std::invalid_argument("--port exceeds 65535");
            o.http.port = static_cast<std::uint16_t>(port);
        } else if (flag == "--no-draft") o.draft = false;
        else if (flag == "--no-mtp" || flag == "--mtp") {
            (void)q::parse_hip_dense_spec_arg(std::string(flag), [&] { return std::string(next()); }, o.spec);
        }
        else if (flag == "--separate-prefill") o.mixed = false;
        else if (flag == "--linear-kv") o.engine.packed_paged_kv = false;
        else if (flag == "--group-rows") {
            o.prompt_groups.max_rows = number(next(), flag);
            o.prompt_groups.mode = o.prompt_groups.max_rows == 0U
                ? sv::PrefillGroupPolicy::Mode::off : sv::PrefillGroupPolicy::Mode::automatic;
        }
        else if (flag == "--trace-steps") o.trace = true;
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    if (o.engine.packed_rows != q::HipEngine::max_rows() && o.engine.packed_rows != 32U)
        throw std::invalid_argument("--packed-rows expects 16 or 32");
    if (o.model.empty() || o.engine.max_positions == 0 || o.slots == 0 || o.slots > o.engine.packed_rows)
        throw std::invalid_argument("--model, positive --context, and --slots within the packed row limit are required");
    if (o.pair_cut != 0U && (o.slots < 2U || !o.engine.packed_paged_kv))
        throw std::invalid_argument("the layer pair needs two or more slots and paged KV");
    if ((o.prefix_cache_mb != 0U || o.sessions) && o.pair_cut == 0U)
        throw std::invalid_argument("packed lane retention requires --pair-cut");
    if (o.sessions && o.prefix_cache_mb == 0U)
        throw std::invalid_argument("--sessions requires --prefix-cache-mb");
    // Paged K/V uses the packed width. Linear K/V can use the exact wide
    // prefill window when a prompt runs alone.
    if (o.engine.packed_paged_kv) o.engine.prefill_rows = o.engine.packed_rows;
    if (o.slots > 1U && o.prompt_groups.groups()) {
        const auto slot_rows = std::uint64_t{o.slots} * o.engine.max_positions;
        o.engine.slot_group_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>({o.prompt_groups.max_rows, group_rows, slot_rows}));
    }
    return o;
}

using Backend = sv::PackedSlotCohort<q::HipEngine, Drafts>;

sv::CohortConfig schedule(Backend& backend, const q::HipEngine& engine, const Options& o, const q::HipDenseSpecPlan& spec) {
    const auto solo = engine.slot_prompt_rows();
    const auto decode = o.engine.packed_rows;
    // EXACT prefill may be cut at any row. Paged KV already uses the decode-sized solo slice.
    const bool cuttable = solo > decode;
    const auto passes = sv::packed_short_prompt_passes(solo, decode, engine.slot_group_rows(),
        o.slots > 1U && o.prompt_groups.groups(), o.mixed, {cuttable ? 1U : 0U, 0U});
    backend.set_prompt_passes(passes);
    sv::CohortConfig config;
    config.prompt_slice = solo;
    config.prompt_slice_decoding = cuttable ? decode : 0U;
    config.prompt_group = o.prompt_groups;
    config.burst_admission = passes.group_rows != 0U;
    config.prompt_share = 0;
    config.forward_prompts = o.mixed;
    config.context_draft = !spec.speculation_off;
    if (spec.speculation_off) config.max_draft = 0;
    config.trace_steps = o.trace;
    return config;
}

class DenseService final : public sv::SessionService {
public:
    explicit DenseService(const Options& o)
        : spec_(q::resolve_hip_dense_spec(o.model, o.spec, !o.draft)),
          tokenizer_(sv::BpeTokenizer::load_gguf(o.model)), engine_(load(o, spec_)),
          backend_(*engine_, o.slots, o.engine.packed_rows, o.engine.max_positions,
                   Drafts::Declared{q::HipEngine::mtp_max_rows(), strix::model_data::qwen3_8_27b::drafter::arms}),
          queue_(64),
          session_(queue_, backend_, schedule(backend_, *engine_, o, spec_), [vocab = engine_->vocab()](const sv::GenerationJob& job) {
              if (job.copy_rows || job.window_rows)
                  throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
              if (job.prompt.empty() || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
                  throw std::invalid_argument("invalid dense prompt token IDs");
          }),
          api_(api_config(o), tokenizer_, queue_, o.engine.max_positions, backend_.supports_final_logits()) {}

    sv::SessionRuntime& runtime() override { return session_.runtime(); }
    bool stop_requested() const noexcept override { return stopping.load(std::memory_order_relaxed); }
    void listening(const sv::HttpServerConfig&, std::uint16_t port) override {
        std::cerr << "Qwen dense cohort listening on port " << port
                  << " packed_rows=" << backend_.rows_per_forward() << std::endl;
    }
    void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& response) override {
        api_.handle(request, response);
    }
    [[nodiscard]] sv::Json generate_tokens(const Options& o) {
        const std::uint32_t stop_ids[] = {tokenizer_->eos_token()};
        return sv::run_token_cli(runtime(), queue_, o.prompt_u32, o.max_tokens, stop_ids);
    }

private:
    // The MTP layer rides in the IU4 pack (blk.<layers>.nextn.*): loaded before the slots are configured.
    static std::unique_ptr<q::HipEngine> load(const Options& o, const q::HipDenseSpecPlan& spec) {
        auto engine = q::HipEngine::from_gguf(o.model, o.engine);
        if (!spec.mtp_source.empty()) engine->load_mtp(spec.mtp_source);
        return engine;
    }

    sv::ApiConfig api_config(const Options& o) {
        sv::ApiConfig config;
        session_.configure_api(config);
        config.model_id = "qwen3.8-27b";
        config.engine_description = "HIP dense packed CohortDecoder";
        config.default_temperature = 0.0;
        config.default_max_tokens = o.max_tokens;
        config.request_timings = true;
        config.stop_tokens = {tokenizer_->eos_token()};
        config.capabilities_extra = [cohort = std::move(config.capabilities_extra), mixed = o.mixed, draft = !spec_.speculation_off,
                                     mtp = engine_->has_mtp(), paged = o.engine.packed_paged_kv,
                                     group_rows = backend_.prompt_group_capacity().burst_rows](sv::Json& value) {
            cohort(value);
            value.set("scheduler", "cohort");
            value.set("mixed_prefill", mixed);
            value.set("kv_layout", paged ? "paged" : "linear");
            value.set("prefill_group_rows", sv::Json(static_cast<std::uint64_t>(group_rows)));
            value.set("drafter", !draft ? "off" : mtp ? "mtp+context" : "context");
        };
        return config;
    }

    const q::HipDenseSpecPlan spec_;
    std::shared_ptr<const sv::BpeTokenizer> tokenizer_;
    std::unique_ptr<q::HipEngine> engine_;
    Backend backend_;
    sv::GenerationQueue queue_;
    sv::CohortSession session_;
    sv::ApiService api_;
};
void serve_pair(const Options& options) {
    namespace pair = strix::pair;
    const auto rank = pair::env_rank("STRIX_QWEN35_SERVE");
    const auto spec = q::resolve_hip_dense_layer_spec(options.model, options.spec, !options.draft);
    const auto layers = q::config_from_gguf(strix::gguf::read_file(options.model)).layers;
    if (options.pair_cut >= layers) throw std::invalid_argument("--pair-cut must leave layers on both ranks");
    auto local_options = options.engine;
    local_options.layer_begin = rank == 0U ? 0U : options.pair_cut;
    local_options.layer_end = rank == 0U ? options.pair_cut : layers;
    const auto model = strix::sha256_file_content(options.model);
    auto engine = q::HipEngine::from_gguf(options.model, local_options);
    auto link = pair::open_link(rank, "STRIX_QWEN35_SERVE", options.pair_port);
    const strix::dist::PairAbortOnUnwind abort(link.get(), rank);
    sv::PackedLayerStage stage(*engine, *link, rank == 1U);
    const auto rows = options.engine.packed_rows;
    sv::PackedSlotCohort backend(stage, options.slots, rows, options.engine.max_positions);

    auto hello = engine->pair_hello(0x51333553U, rank);
    hello.model_sha256 = model.bytes;
    hello.placement = options.pair_cut;
    hello.contract[0] = layers;
    hello.contract[1] = engine->hidden_row_bytes();
    hello.contract[2] = engine->vocab();
    hello.contract[3] = strix::envcfg::flag("STRIX_DECODE_FUSE", true);
    hello.contract[4] = strix::envcfg::flag("STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH", false);
    hello.offers[0] = engine->slot_group_rows();
    hello.offers[1] = engine->packed_slot_state_bytes(local_options.max_positions);
    const auto peer = sv::agree_pair_cohort(backend, *link, hello);

    const auto wide_rows = static_cast<std::uint32_t>(std::min(hello.offers[0], peer.offers[0]));
    const auto grouping = sv::bind_pair_packed_prompts(backend, *link, options.prompt_groups,
        sv::packed_short_prompt_passes(rows, rows, wide_rows, true, options.mixed, {1U, 0U}));
    const auto group_rows = backend.prompt_group_capacity().burst_rows;
    sv::ReplicaOptions replica;
    replica.collective_reads = true;
    if (rank != 0U) {
        (void)sv::follow_cohort(backend, *link, replica);
        return;
    }

    sv::CohortConfig config;
    config.prompt_slice = rows;
    config.prompt_slice_decoding = rows;
    config.prompt_share = 0;
    config.prompt_group = grouping;
    config.burst_admission = group_rows != 0U;
    config.forward_prompts = options.mixed;
    config.context_draft = !spec.speculation_off;
    if (spec.speculation_off) config.max_draft = 0;
    config.trace_steps = options.trace;

    const auto tokenizer = sv::BpeTokenizer::load_gguf(options.model);
    sv::ApiConfig api;
    api.model_id = "qwen3.8-27b";
    api.engine_description = "HIP exact packed layer pair";
    api.default_temperature = 0.0;
    api.default_max_tokens = options.max_tokens;
    api.request_timings = true;
    api.stop_tokens = {tokenizer->eos_token()};
    api.capabilities_extra = [cut = options.pair_cut, group_rows, draft = config.context_draft](sv::Json& out) {
        out.set("layer_cut", sv::Json(std::uint64_t{cut}));
        out.set("prefill_group_rows", sv::Json(std::uint64_t{group_rows}));
        out.set("kv_layout", "paged");
        out.set("drafter", draft ? "context" : "off");
    };

    sv::CohortSessionHooks hooks;
    hooks.validate = [vocab = engine->vocab()](const sv::GenerationJob& job) {
        if (job.copy_rows || job.window_rows)
            throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
        if (job.prompt.empty() || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid dense prompt token IDs");
    };
    if (group_rows != 0U) hooks.arrival_gather = std::chrono::milliseconds(2);
    if (options.prefix_cache_mb != 0U) {
        const auto topology = "layers:" + std::to_string(options.pair_cut);
        hooks.retention.identity = {strix::model_content_identity_hex(model), "exact", "dense-paged-pair-v1-" + topology, 1};
        hooks.retention.policy.max_entries = 64U;
        hooks.retention.policy.max_bytes = std::uint64_t{options.prefix_cache_mb} << 20U;
        if (options.sessions)
            sv::bind_pair_turns(hooks, api, topology, "qwen-dense-chat", hello.offers[1]);
    }
    sv::PairCohortService service(backend, *link, config, std::move(hooks), replica, std::move(api), tokenizer, 64,
                                  [] { return stopping.load(std::memory_order_relaxed); });
    if (!options.prompt_u32.empty()) {
        const std::uint32_t stop_ids[] = {tokenizer->eos_token()};
        std::cout << service.generate_tokens(options.prompt_u32, options.max_tokens, stop_ids).dump() << '\n';
        return;
    }
    auto http = options.http;
    service.configure_listener(http);
    sv::serve_session(http, service, true);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "strix-hip-qwen35-serve --model FILE [--slots N] [--packed-rows 16|32] [--context N] [--bind ADDRESS] [--port N]"
                         " [--no-draft] [--no-mtp | --mtp auto|off|FILE] [--separate-prefill] [--linear-kv] [--group-rows N] [--trace-steps]\n"
                         "One request through the same scheduler: --prompt-u32 FILE [--max-tokens N]\n"
                         "Pair: --pair-cut L --rank 0|1 [--transport usb4auto|tcp] [--peer HOST] [--pair-port N]"
                         " [--prefix-cache-mb N] [--sessions]\n";
            return 0;
        }
        const bool pair = std::ranges::any_of(std::span(argv + 1, static_cast<std::size_t>(argc - 1)),
                                              [](const char* arg) { return std::string_view(arg) == "--pair-cut"; });
        const auto kept = pair ? strix::pair::strip_flags(argc, argv, "STRIX_QWEN35_SERVE") : std::vector<char*>{};
        const auto options = parse(argc, argv);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        if (pair) {
            serve_pair(options);
        } else {
            DenseService service(options);
            if (!options.prompt_u32.empty())
                std::cout << service.generate_tokens(options).dump() << '\n';
            else
                sv::serve_session(options.http, service, true);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "strix-hip-qwen35-serve: " << error.what() << '\n';
        return 1;
    }
}
