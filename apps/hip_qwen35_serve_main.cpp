#if defined(STRIX_QWEN_VISION_SERVE)
#include "qwen/vision/qwen_image_binding.hpp"
#include "qwen/vision/qwen_serve_vision.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/image_prompt.hpp"
#endif
#include "strix/env_flags.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/pair/link.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/decode_attn_core.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/qwen35/hip_loop_cli.hpp"
#include "strix/qwen35/hip_loop_pair.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/qwen35/serve_policy.hpp"
#include "strix/serve/cli_options.hpp"
#include "strix/serve/strix_parity_policy.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/hip_tp_gather.hpp"
#include "strix/serve/native_loop_service.hpp"
#include "strix/serve/packed_layer_stage.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/pair_cohort_service.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/serial_slot.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/serve/serial_tp.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "hip_qwen35_serve_policy.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <csignal>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "strix/qwen35/hip_slot_policy.hpp"

namespace {
namespace q = strix::qwen35;
namespace sv = strix::serve;

std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop(int) { stopping.store(true, std::memory_order_relaxed); }

struct Options : sv::PackedServeOptions {
    std::string prompt_u32;
    std::string vision;  // --vision FILE: Qwen3.8-27B BF16 safetensors (model.visual.*) or GGUF mmproj
    q::HipEngineOptions engine;
    sv::PrefillGroupPolicy prompt_groups;
    std::uint32_t pair_cut = 0, prefix_cache_mb = 0, max_tokens = 4096;
    std::uint16_t pair_port = 29650;
    bool sessions = false, tensor_pair = false;
    std::vector<double> tp_rates;
    q::HipDenseSpecArgs spec;
    bool inspect = false;
    q::PrefillFlags prefill;
    q::hip_profile::KvFlags kv;
    // Looped depth on one logical lane, with replicated prefill for a tensor pair.
    sv::LoopCliArgs loop;
    // --profile: the tier of a looped depth, read and admitted as the decode command line does
    // (q::resolve_hip_loop_arithmetic; unset: STRIX_PROFILE). The native depth resolves only quality.
    std::optional<strix::profile::Name> profile;
    bool explicit_packed_rows = false, explicit_group_rows = false;
};

// Per-lane MTP drafts of the packed cohort: the model's MTP layer (in the GGUF) on each slot's own MTP cache, every
// asked lane drafted in one MTP round (HipEngine::mtp_slot_rows).
using Drafts = sv::SlotMtpDrafts<q::HipEngine, q::HipChainDev>;
static_assert(strix::spec::MtpRoundEngine<q::HipEngine>, "HipEngine: MTP round hook");

Options parse(int argc, char** argv) {
    Options o;
    constexpr auto group_rows = sv::PrefillGroupPolicy::kDefaultMaxRows;
    o.prompt_groups = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const char* value = strix::envcfg::text(name);
        return std::string(value ? value : "");
    }, sv::PrefillGroupPolicy::Mode::automatic, group_rows + 1U);
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto next = strix::cli::value_after(argc, argv, i);
        const auto number = [flag](std::string_view text) { return Options::number(text, flag); };
        if (o.read(flag, next, o.engine.max_positions) || sv::read_pair_capacity(o, flag, next, number) ||
            o.loop.read(flag, next)) continue;
        if (flag == "--print-effective-config") o.inspect = true;
        else if (q::hip_profile::take_kv_flag(flag, [&] { return std::string(next()); }, o.kv)) {}
        else if (q::hip_profile::take_window_flag(q::hip_profile::App::decode, flag, [&] {
                     const auto width = number(next());
                     if (!width) throw std::invalid_argument("the prompt window must be positive");
                     return width;
                 }, o.prefill)) {}
        else if (flag == "--prompt-u32") sv::read_prompt_path(o.prompt_u32, next());
        else if (flag == "--vision") o.vision = next();
        else if (flag == "--max-tokens") {
            o.max_tokens = number(next());
            if (!o.max_tokens) throw std::invalid_argument("--max-tokens must be positive");
        } else if (flag == "--profile") {
            if (o.profile) throw std::invalid_argument("duplicate --profile");
            o.profile = strix::profile::parse(next());
        }
        else if (flag == "--packed-rows") {
            o.engine.packed_rows = number(next());
            o.explicit_packed_rows = true;
        }
        else if (flag == "--tp-pair") o.tensor_pair = true;
        else if (flag == "--tp-rates") o.tp_rates = sv::serial_tp_rates(next());
        else if (flag == "--pair-port") {
            const auto port = number(next());
            if (port == 0 || port > 65535U) throw std::invalid_argument("--pair-port expects 1..65535");
            o.pair_port = static_cast<std::uint16_t>(port);
        } else if (flag == "--no-mtp" || flag == "--mtp") {
            (void)q::parse_hip_dense_spec_arg(std::string(flag), [&] { return std::string(next()); }, o.spec);
        }
        else if (flag == "--linear-kv") o.engine.packed_paged_kv = false;
        else if (flag == "--group-rows") {
            o.explicit_group_rows = true;
            o.prompt_groups.max_rows = number(next());
            o.prompt_groups.mode = o.prompt_groups.max_rows == 0U
                ? sv::PrefillGroupPolicy::Mode::off : sv::PrefillGroupPolicy::Mode::automatic;
        }
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    // The CLI apps' one resolver (decode / spec pass their profile, cohort and this server have none: FAST column).
    o.engine.decode_attn_core = q::decode_attn_core::resolve(std::nullopt);
    o.engine.packed_rows = sv::bind_wide_cohort_rows("STRIX_QWEN_HIP_WIDE_ROWS", o.engine.packed_rows, 64U, o.explicit_packed_rows,
        o.tensor_pair ? "fixed-tensor-pair-width" : nullptr);
    if (!q::HipEngine::supports_packed_rows(o.engine.packed_rows))
        throw std::invalid_argument("--packed-rows expects 16, 32 or 64");
    if (o.model.empty() || o.engine.max_positions == 0)
        throw std::invalid_argument("--model and positive --context are required");
    if ((o.prefix_cache_mb != 0U || o.sessions) && o.pair_cut == 0U)
        throw std::invalid_argument("packed lane retention requires --pair-cut");
    if (o.sessions && o.prefix_cache_mb == 0U)
        throw std::invalid_argument("--sessions requires --prefix-cache-mb");
    if (o.slots > 1U && o.prompt_groups.groups()) {
        const auto slot_rows = std::uint64_t{o.slots} * o.engine.max_positions;
        o.engine.slot_group_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>({o.prompt_groups.max_rows, group_rows, slot_rows}));
    }
    // A prompt that runs alone takes the exact wide prefill window: the session kernels on linear K/V, the grouped
    // pass of one member on paged K/V (q::resolve_slot_prompt_windows; the engine keeps the packed width where it
    // does not admit that pass). The layer pair negotiates its group width and the BF16 attention core covers
    // packed-width groups only, so both keep the packed width. STRIX_QWEN35_PAGED_PREFILL_WIDE=0 restores it.
    const bool wide_paged = o.pair_cut == 0U && !o.engine.decode_attn_core &&
        strix::envcfg::flag("STRIX_QWEN35_PAGED_PREFILL_WIDE", true);
    const auto windows = q::resolve_slot_prompt_windows(o.engine.prefill_rows, o.engine.packed_rows,
        o.engine.slot_group_rows, o.engine.packed_paged_kv, wide_paged);
    o.engine.prefill_rows = windows.prefill_rows;
    o.engine.slot_group_rows = windows.group_rows;
    return o;
}

using Backend = sv::PackedSlotCohort<q::HipEngine, Drafts>;

using q::dense_job_hooks;

sv::CohortConfig schedule(Backend& backend, const q::HipEngine& engine, const Options& o, const q::HipDenseSpecPlan& spec) {
    const auto solo = engine.slot_prompt_rows();
    const auto decode = o.engine.packed_rows;
    // EXACT prefill may be cut at any row. A paged engine without the wide window has the decode-sized solo slice.
    const bool cuttable = o.engine.wide_exact && solo > decode;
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
    config.sampled_drafts = !spec.speculation_off;
    if (spec.speculation_off) config.max_draft = 0;
    config.price_mixed_rows = !spec.speculation_off && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false);
    // The Qwen 27B receipt kept C16 and favored plain at C32 (42.7 vs 41.0 tok/s, same IDs).
    sv::bind_lane_spec_regime(config, 16U, spec.speculation_off ? "drafts-disabled" :
        !engine.has_mtp() ? "no-resident-mtp" : nullptr);
    config.trace_steps = o.trace;
    return config;
}

class DenseService final : public sv::SessionService {
public:
#if defined(STRIX_QWEN_VISION_SERVE)
    struct ImagePlanEntry {
        std::uint64_t request_id = 0;
        strix::vision::ImagePromptPlan plan;
    };
    struct ImagePlanState {
        std::unordered_map<const strix::session::EmbedTable*, ImagePlanEntry> plans;
        std::unordered_map<std::uint64_t, const strix::session::EmbedTable*> by_request;
        std::unique_ptr<strix::qwen_vision::ServeVisionStack> stack;
    };
#endif

    explicit DenseService(const Options& o)
        : spec_(q::resolve_hip_dense_spec(o.model, o.spec, !o.draft)),
          tokenizer_(sv::BpeTokenizer::load_gguf(o.model)), engine_(load(o, spec_)),
#if defined(STRIX_QWEN_VISION_SERVE)
          vision_(init_vision(o)),
#endif
          backend_(*engine_, o.slots, o.engine.packed_rows, o.engine.max_positions,
                   Drafts::Declared{q::HipEngine::mtp_max_rows(), strix::model_data::qwen3_8_27b::drafter::arms}),
          queue_(64),
          session_(queue_, backend_, schedule(backend_, *engine_, o, spec_), make_hooks(o)),
          api_(api_config(o), tokenizer_, queue_, o.engine.max_positions, backend_.supports_final_logits()) {
#if !defined(STRIX_QWEN_VISION_SERVE)
        if (!o.vision.empty())
            throw std::invalid_argument("--vision: built without the Qwen vision serving libraries");
#endif
    }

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
        return sv::run_token_cli(runtime(), queue_, o.prompt_u32, o.max_tokens, q::hip_packed.stops(*tokenizer_));
    }

private:
    // The MTP layer rides in the IU4 pack (blk.<layers>.nextn.*): loaded before the slots are configured.
    static std::unique_ptr<q::HipEngine> load(const Options& o, const q::HipDenseSpecPlan& spec) {
        auto engine = q::HipEngine::from_gguf(o.model, o.engine);
        if (!spec.mtp_source.empty()) engine->load_mtp(spec.mtp_source);
        return engine;
    }

    sv::CohortSessionHooks make_hooks(const Options& o) {
        auto hooks = q::dense_packed_job_hooks(engine_->vocab());
#if defined(STRIX_QWEN_VISION_SERVE)
        if (vision_) {
            hooks.embed_rows = true;
            const auto max_positions = o.engine.max_positions;
            hooks.prepare = [prev = std::move(hooks.prepare), state = vision_.get(), max_positions](
                                const sv::GenerationJob& job, sv::CohortRequest& request) {
                if (prev) prev(job, request);
                if (!job.embeds) return;
                auto plan = strix::vision::plan_image_prompt(
                    job.prompt, job.embeds, strix::qwen_vision::qwen38_27b_image_prompt_binding(), max_positions);
                state->plans[job.embeds.get()] = {request.id, std::move(plan)};
                state->by_request[request.id] = job.embeds.get();
            };
            hooks.withdraw = [state = vision_.get()](std::uint64_t request_id) {
                const auto it = state->by_request.find(request_id);
                if (it == state->by_request.end()) return;
                state->plans.erase(it->second);
                state->by_request.erase(it);
            };
            backend_.set_embed_binder([engine = engine_.get(), state = vision_.get()](
                                          std::uint32_t slot, const std::shared_ptr<const strix::session::EmbedTable>& table) {
                if (!table) {
                    engine->clear_slot_image(slot);
                    return;
                }
                const auto it = state->plans.find(table.get());
                if (it == state->plans.end()) {
                    engine->clear_slot_image(slot);
                    return;
                }
                engine->bind_slot_image(slot, it->second.plan, strix::qwen_vision::qwen38_27b_rotary_axis());
                state->by_request.erase(it->second.request_id);
                state->plans.erase(it);
            });
        }
#else
        (void)o;
#endif
        return hooks;
    }

#if defined(STRIX_QWEN_VISION_SERVE)
    std::unique_ptr<ImagePlanState> init_vision(const Options& o) {
        if (o.vision.empty()) return {};
        auto state = std::make_unique<ImagePlanState>();
        sv::media::Limits limits;
        state->stack = strix::qwen_vision::make_qwen38_serve_vision_stack(
            o.vision, [tok = tokenizer_](const std::string& text) { return tok->encode(text); },
            engine_->config().hidden, limits,
            [](const strix::vision::EncoderConfig& c, const strix::vision::EncoderWeights& w)
                -> std::unique_ptr<strix::vision::EncoderBackend> {
                std::string why;
                if (!strix::vision::hip_supported(c, &why))
                    throw std::runtime_error("--vision: tower not supported on the device: " + why);
                strix::vision::EncoderOptions opt;
                opt.packed_cell_projector = true;
                auto e = std::make_unique<strix::vision::Encoder>(c, opt);
                e->load(w);
                return e;
            },
            true);
        std::cerr << "Qwen dense vision on (" << state->stack->encoder->arithmetic() << " tower)" << std::endl;
        return state;
    }
#endif

    sv::ApiConfig api_config(const Options& o) {
        sv::ApiConfig config;
        session_.configure_api(config);
        if (std::error_code missing; !o.model.empty() && std::filesystem::exists(o.model, missing)) {
            auto values = sv::Json::object();
            if (!o.engine.wide_exact) values.set("fast_slot_rows", sv::Json(std::uint64_t{o.engine.prefill_rows}));
            values.set("mixed_prefill", sv::Json(o.mixed));
            values.set("kv_layout", sv::Json(o.engine.packed_paged_kv ? "paged" : "linear"));
            values.set("drafter", sv::Json(spec_.speculation_off ? "off" : engine_->has_mtp() ? "mtp+context" : "context"));
            values.set("lane_speculation", sv::Json(!spec_.speculation_off && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false)));
#if defined(STRIX_QWEN_VISION_SERVE)
            values.set("vision", sv::Json(vision_ && vision_->stack));
#endif
            const auto text = values.dump();
            const auto tier = strix::profile::name(o.engine.profile);
            std::string levers = "cfg=" + strix::model_content_identity_hex(strix::sha256_bytes_fast(std::as_bytes(std::span(text))));
            if (const auto sigma = engine_->screen_head_rot_sigma()) {
                std::ostringstream rs;
                rs << std::fixed << std::setprecision(2) << *sigma;
                levers += ",rot=" + rs.str();
            }
            sv::bind_worker_execution_identity(config.deployment, "qwen35",
                strix::model_content_identity_hex(strix::pack_content_identity(o.model)), tier, levers);
        }
        config.model_id = "qwen3.8-27b";
        config.engine_description = "HIP dense packed CohortDecoder";
        q::hip_packed.bind(config, *tokenizer_);
        config.default_max_tokens = o.max_tokens;
        config.request_timings = true;
        bool has_vision = false;
#if defined(STRIX_QWEN_VISION_SERVE)
        if (vision_ && vision_->stack) {
            config.vision.adapters = {vision_->stack->bridge};
            config.vision.on_epoch = [](std::uint64_t) {};
            has_vision = true;
        }
#endif
        config.capabilities_extra = [cohort = std::move(config.capabilities_extra), mixed = o.mixed, draft = !spec_.speculation_off,
                                     mtp = engine_->has_mtp(), paged = o.engine.packed_paged_kv,
                                     lane_spec = !spec_.speculation_off && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false),
                                     group_rows = backend_.prompt_group_capacity().burst_rows,
                                     has_vision](sv::Json& value) {
            cohort(value);
            value.set("scheduler", "cohort");
            value.set("mixed_prefill", mixed);
            value.set("kv_layout", paged ? "paged" : "linear");
            value.set("prefill_group_rows", sv::Json(static_cast<std::uint64_t>(group_rows)));
            value.set("drafter", !draft ? "off" : mtp ? "mtp+context" : "context");
            value.set("lane_speculation", lane_spec);
            value.set("vision", has_vision);
        };
        return config;
    }

    const q::HipDenseSpecPlan spec_;
    std::shared_ptr<const sv::BpeTokenizer> tokenizer_;
    std::unique_ptr<q::HipEngine> engine_;
#if defined(STRIX_QWEN_VISION_SERVE)
    std::unique_ptr<ImagePlanState> vision_;
#endif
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
    hello.contract[4] = strix::envcfg::flag("STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH", true);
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
    config.price_mixed_rows = !spec.speculation_off && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false);
    sv::bind_lane_spec_regime(config, 16U, "no-resident-mtp-on-layer-pair");
    config.trace_steps = options.trace;

    const auto tokenizer = sv::BpeTokenizer::load_gguf(options.model);
    sv::ApiConfig api;
    api.model_id = "qwen3.8-27b";
    api.engine_description = "HIP exact packed layer pair";
    q::hip_layer_pair.bind(api, *tokenizer);
    api.default_max_tokens = options.max_tokens;
    api.request_timings = true;
    if (std::error_code missing; !options.model.empty() && std::filesystem::exists(options.model, missing)) {
        auto values = sv::Json::object();
        values.set("layer_cut", sv::Json(std::uint64_t{options.pair_cut}));
        values.set("mixed_prefill", sv::Json(options.mixed));
        values.set("kv_layout", sv::Json("paged"));
        values.set("drafter", sv::Json(config.context_draft ? "context" : "off"));
        values.set("lane_speculation", sv::Json(config.price_mixed_rows));
        const auto text = values.dump();
        const auto tier = strix::profile::name(options.engine.profile);
        std::string levers = "cfg=" + strix::model_content_identity_hex(strix::sha256_bytes_fast(std::as_bytes(std::span(text))));
        if (const auto sigma = engine->screen_head_rot_sigma()) {
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(2) << *sigma;
            levers += ",rot=" + rs.str();
        }
        sv::bind_worker_execution_identity(api.deployment, "qwen35",
            strix::model_content_identity_hex(strix::pack_content_identity(options.model)), tier, levers);
    }
    api.capabilities_extra = [cut = options.pair_cut, group_rows, draft = config.context_draft,
                              lane_spec = config.price_mixed_rows](sv::Json& out) {
        out.set("layer_cut", sv::Json(std::uint64_t{cut}));
        out.set("prefill_group_rows", sv::Json(std::uint64_t{group_rows}));
        out.set("kv_layout", "paged");
        out.set("drafter", draft ? "context" : "off");
        out.set("lane_speculation", lane_spec);
    };

    auto hooks = dense_job_hooks(engine->vocab(), q::hip_layer_pair);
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
        std::cout << service.generate_tokens(options.prompt_u32, options.max_tokens, q::hip_layer_pair.stops(*tokenizer)).dump() << '\n';
        return;
    }
    auto http = options.http;
    service.configure_listener(http);
    sv::serve_session(http, service, true);
}

// A single serial lane owns all visits. With TP it executes the prompt on both
// ranks and compacts every visit once before the first verification window.
template <bool Committed>
struct DenseSerialPhases {
    static constexpr bool committed_rows = Committed;
    // SerialSlot consumes eager prompt pieces and compacts local state only.
    static constexpr bool layer_state_handoff = false;
    sv::HipTpGather* gather;
    void begin_prompt(q::HipEngine& engine) const {
        if (gather) engine.begin_tp_prompt();
        else engine.reset();
    }
    void begin_decode(q::HipEngine& engine) const { if (gather) engine.begin_tp_decode(); }
    void score_demand(q::HipEngine& engine, bool read) const {
        if (gather) engine.set_tp_score_demand(read);
    }
    void recover_scores(q::HipEngine& engine, q::HipEngine::Rows& window, unsigned count) const {
        if (gather) engine.recover_tp_scores(window, count);
    }
    void finish_decode() const { if (gather) gather->finish(); }
};

template <bool Committed>
void serve_serial(const Options& options, const sv::LoopCliSetup& loop, const q::HipLoopArithmetic& arithmetic,
                  const q::HipDenseSpecPlan& spec, std::shared_ptr<const sv::BpeTokenizer> tokenizer) {
    namespace pair = strix::pair;
    const auto rank = options.tensor_pair ? pair::env_rank("STRIX_QWEN35_SERVE") : 0U;
    auto engine = q::HipEngine::from_gguf(options.model, options.engine);
    const auto rows = q::HipEngine::max_rows();
    const auto prompt_rows = engine->prefill_rows();
    const bool drafts = loop.looped() && !spec.speculation_off;
    const auto plan = q::hip_loop_receipt(loop, arithmetic, spec, options.tensor_pair);
    q::HipLoopLoad loaded;
    if (loop.looped()) {
        loaded = q::load_hip_loop(*engine, loop, options.loop, options.model);
        std::cerr << loaded.engine_line << '\n' << "loop-plan " << plan.dump() << std::endl;
        if (const auto warning = loop.startup_warning(); !warning.empty()) std::cerr << warning << std::endl;
    }

    std::optional<sv::HipTpGather> gather;
    const bool use_channel = options.tensor_pair && strix::envcfg::flag("STRIX_TP_CHANNEL", true);
    if (options.tensor_pair) {
        auto opened = pair::open_device_link(rank, "STRIX_QWEN35_SERVE", options.pair_port, false);
        const auto capacity = std::size_t{rows} * engine->vocab() * sizeof(float);
        gather.emplace(std::move(opened), rank, capacity, engine->stream_handle(), use_channel);
    }
    const strix::dist::PairAbortOnUnwind abort(gather ? &gather->host_transport() : nullptr, rank);
    if (drafts && rank == 0U) engine->load_loop_mtp(spec.mtp_source, loop.spec);
    sv::SerialSlot slot(*engine, DenseSerialPhases<Committed>{gather ? &*gather : nullptr});
    sv::PackedSlotCohort<decltype(slot), Drafts> backend(slot, 1U, rows, options.engine.max_positions,
        Drafts::Declared{q::HipEngine::mtp_max_rows(), strix::model_data::qwen3_8_27b::drafter::arms});
    const bool cuttable = options.engine.wide_exact || prompt_rows <= rows;
    backend.set_prompt_passes(sv::packed_short_prompt_passes(std::max(rows, prompt_rows), rows, 0U, false, false,
                                                              {cuttable ? 1U : 0U, 0U}));
    const sv::ReplicaOptions replica;
    if (gather) {
        auto& link = gather->host_transport();
        auto hello = engine->pair_hello(loop.looped() ? 0x51334C54U : 0x51335454U, rank);
        if (loop.looped()) {
            hello.model_sha256 = q::hip_loop_assets(options.model, loaded, spec).bytes;
            q::bind_hip_loop_pair(hello, loop, arithmetic,
                                  {options.tp_rates, prompt_rows, options.engine.wide_exact, use_channel, false, drafts});
        } else {
            hello.model_sha256 = strix::sha256_file_content(options.model).bytes;
            hello.contract[0] = engine->config().layers;
            hello.contract[1] = engine->vocab();
            hello.contract[2] = prompt_rows;
            hello.contract[3] = std::bit_cast<std::uint64_t>(options.tp_rates[0]);
            hello.contract[4] = std::bit_cast<std::uint64_t>(options.tp_rates[1]);
            hello.contract[5] = strix::envcfg::flag("STRIX_TP_F16_GATHER", true);
            hello.contract[6] = use_channel;
            hello.contract[7] = strix::envcfg::flag("STRIX_DECODE_FUSE", true);
            hello.contract[8] = options.engine.prefill_liveness;
        }
        const auto* refusal = pair::layers::tp_prefill_split_refusal(
            strix::envcfg::flag("STRIX_TP_PREFILL_SPLIT", true), loop.looped(), engine->config().layers,
            DenseSerialPhases<Committed>::layer_state_handoff);
        if (!refusal) throw std::logic_error("serial TP split prefill requires a bound prompt executor");
        std::cerr << "HTTP TP rank=" << rank << " prefill=replicated split_declined=" << refusal << std::endl;
        sv::agree_serial_tp(backend, link, hello);
        sv::require_faster_serial_tp(*gather, link, [&] { return q::hip_dense_measure_pass(*engine, 0U); },
            [&] { engine->enable_tp(rank, options.tp_rates, gather->callback(), false); }, std::cerr);
        std::cerr << engine->tp_receipt() << std::endl;
        if (rank != 0U) {
            (void)sv::follow_cohort(backend, link, replica);
            return;
        }
    }

    auto config = sv::serial_tp_schedule(prompt_rows, drafts);
    sv::bind_lane_spec_regime(config, 16U, drafts ? nullptr : loop.looped() ? "depth-adapter" : "no-resident-mtp-on-tensor-pair");
    config.trace_steps = options.trace;
    if (!tokenizer) tokenizer = sv::BpeTokenizer::load_gguf(options.model);
    const auto policy = loop.looped() ? q::hip_loop : q::hip_tensor_pair;
    auto hooks = dense_job_hooks(engine->vocab(), policy);
    if (drafts) hooks.prepare = [](const sv::GenerationJob&, sv::CohortRequest& request) {
        request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
    };
    if (loop.looped()) {
        // Each request states the rows its extrapolation ran on; a prompt that closes the thinking block leaves none.
        // The prompt rows are the ones the engine ran: the lane is reset only by the next request, so at this point the
        // engine's committed positions are this request's prompt frontier plus the ids it was fed. A request cancelled
        // inside its prompt (or refused before it ran: no lane) does not count the thinking rows of the unexecuted rest.
        hooks.annotate = [&loop, &engine](const sv::GenerationJob& job, const sv::CohortResult& result,
                                         sv::GenerationStats& stats) {
            const auto executed = result.lane == UINT32_MAX
                ? std::size_t{0} : std::min<std::size_t>(job.prompt.size(), engine->committed());
            const auto account = loop.account(std::span(job.prompt).first(executed), result.ids);
            stats.engine_extra.emplace_back("loop_thinking", loop.account_json(account).dump());
            if (const auto warning = loop.account_warning(account); !warning.empty())
                std::cerr << warning << " (request " << result.id << ")" << std::endl;
        };
    }
    sv::ApiConfig api;
    api.model_id = "qwen3.8-27b";
    api.engine_description = loop.looped() ? "HIP dense looped depth (serial lane)" : "HIP dense serial tensor pair";
    policy.bind(api, *tokenizer);
    api.default_max_tokens = options.max_tokens;
    api.request_timings = true;
    if (std::error_code missing; !options.model.empty() && std::filesystem::exists(options.model, missing)) {
        auto values = sv::Json::object();
        values.set("placement", sv::Json(options.tensor_pair ? "tensor" : "single"));
        if (!options.engine.wide_exact) values.set("fast_slot_rows", sv::Json(std::uint64_t{prompt_rows}));
        values.set("kv_layout", sv::Json("linear"));
        values.set("drafter", sv::Json(drafts ? "mtp+context" : "off"));
        if (loop.looped()) values.set("loop", plan);
        const auto text = values.dump();
        const auto tier = strix::profile::name(options.engine.profile);
        std::string levers = "cfg=" + strix::model_content_identity_hex(strix::sha256_bytes_fast(std::as_bytes(std::span(text))));
        if (const auto sigma = engine->screen_head_rot_sigma()) {
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(2) << *sigma;
            levers += ",rot=" + rs.str();
        }
        sv::bind_worker_execution_identity(api.deployment, "qwen35",
            strix::model_content_identity_hex(strix::pack_content_identity(options.model)), tier, levers);
    }
    api.capabilities_extra = [plan, looped = loop.looped(), pair_on = options.tensor_pair, drafts](sv::Json& out) {
        out.set("placement", pair_on ? "tensor" : "single");
        out.set("kv_layout", "linear");
        out.set("drafter", drafts ? "mtp+context" : "off");
        if (looped) {
            out.set("scheduler", "cohort");
            out.set("loop", plan);
        }
    };
    if (gather) {
        sv::PairCohortService service(backend, gather->host_transport(), config, std::move(hooks), replica, std::move(api),
                                      tokenizer, 64, [] { return stopping.load(std::memory_order_relaxed); });
        if (!options.prompt_u32.empty()) {
            std::cout << service.generate_tokens(options.prompt_u32, options.max_tokens, policy.stops(*tokenizer)).dump() << '\n';
            return;
        }
        auto http = options.http;
        service.configure_listener(http);
        sv::serve_session(http, service, true);
        return;
    }
    sv::GenerationQueue queue(64);
    sv::CohortSession session(queue, backend, config, std::move(hooks));
    session.configure_api(api);
    sv::ApiService service_api(std::move(api), tokenizer, queue, options.engine.max_positions,
                               backend.supports_final_logits());
    if (!options.prompt_u32.empty()) {
        std::cout << sv::run_token_cli(session.runtime(), queue, options.prompt_u32, options.max_tokens,
                                       policy.stops(*tokenizer)).dump() << '\n';
        return;
    }
    sv::NativeLoopService::Bindings bindings;
    bindings.handle = [&service_api](const sv::HttpRequest& request, sv::HttpResponseWriter& response) {
        service_api.handle(request, response);
    };
    bindings.listening = [passes = loop.decision.passes](const sv::HttpServerConfig&, std::uint16_t port) {
        std::cerr << "Qwen dense looped depth listening on port " << port << " passes=" << passes << std::endl;
    };
    bindings.stop_requested = [] { return stopping.load(std::memory_order_relaxed); };
    sv::NativeLoopService service(session.runtime(), std::move(bindings));
    sv::serve_session(options.http, service, true);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "strix-hip-qwen35-serve --model FILE [--vision FILE] [--slots N] [--packed-rows 16|32|64] [--context N] [--bind ADDRESS] [--port N]"
                         " [--no-draft] [--no-mtp | --mtp auto|off|FILE] [--separate-prefill] [--linear-kv] [--group-rows N] [--trace-steps]\n"
                         "FAST solo prompts: --profile fast --linear-kv --packed-rows 16 --wide 512 (no grouped or mixed prompts)\n"
                         "Looped depth (one serial lane): [--profile exact|fast|quality] [--loop N|auto] --loop-spec MODEL.toml"
                         " [--loop-adapter FILE] [--loop-think OPEN,CLOSE|off] [--wide N|--wide-exact N]"
                         " [--kv native|bf16|int8|int4] [--decode-attn exact|split] [--kv-bf16-tail N] [--print-effective-config]\n"
                         "One request through the same scheduler: --prompt-u32 FILE [--max-tokens N]\n"
                         "Pair: --pair-cut L --rank 0|1 [--transport usb4auto|tcp] [--peer HOST] [--pair-port N]"
                         " [--prefix-cache-mb N] [--sessions]\n"
                         "Tensor pair: --tp-pair --rank 0|1 --tp-rates G0,G1 (native depth also needs --slots 1 --linear-kv --no-draft)"
                         " [--transport usb4auto|tcp] [--peer HOST] [--pair-port N]\n";
            return 0;
        }
        const bool pair = std::ranges::any_of(std::span(argv + 1, static_cast<std::size_t>(argc - 1)),
                                              [](const char* arg) {
                                                  const std::string_view word(arg);
                                                  return word == "--pair-cut" || word == "--tp-pair";
                                              });
        const auto kept = pair ? strix::pair::strip_flags(argc, argv, "STRIX_QWEN35_SERVE") : std::vector<char*>{};
        auto options = parse(argc, argv);
        // The model's vocabulary is read only if the thinking ids must be found (a looped depth that extrapolates).
        std::shared_ptr<const sv::BpeTokenizer> tokenizer;
        const auto tier = sv::loop_cli_tier(options.profile);
        options.engine.profile = tier.value_or(strix::profile::Name::standard);
        const auto loop = sv::resolve_loop_cli(options.loop, tier, [&](std::string_view text) {
            if (options.inspect && !std::filesystem::is_regular_file(options.model)) return UINT32_MAX;
            if (!tokenizer) tokenizer = sv::BpeTokenizer::load_gguf(options.model);
            return tokenizer->find(text);
        });
        if (!loop.looped() && options.prefill.width && !options.prefill.exact) {
            if (!options.explicit_group_rows) options.engine.slot_group_rows = 0;
            q::bind_fast_slot_window(options.engine, tier.value_or(strix::profile::Name::fast),
                                     options.prefill.width, options.tensor_pair || options.pair_cut != 0U);
            options.prompt_groups.mode = sv::PrefillGroupPolicy::Mode::off;
            options.mixed = false;
            std::cerr << "FAST linear slot prefill 512, exact packed decode 16, grouped and mixed prompts off\n";
        }
        (void)sv::resolve_strix_parity({
            .slots = loop.looped() && !options.explicit_slots ? 1U : options.slots,
            .packed_rows = options.engine.packed_rows,
            .prefill_rows = options.engine.prefill_rows,
            .group_rows = options.engine.slot_group_rows,
            .paged_kv = options.engine.packed_paged_kv,
            .draft = options.draft,
            .tp_pair = options.tensor_pair,
            .tp_rates = options.tp_rates,
            .pair_cut = options.pair_cut,
            .mtp_asset = options.spec.mtp != "auto" && options.spec.mtp != "off",
            .vision = !options.vision.empty(),
            .looped = loop.looped()});
        // Before any load: a setting the looped lane cannot honor is refused by name, never accepted and dropped.
        q::admit_hip_loop_serve(loop, {.layer_pair = options.pair_cut != 0U, .tensor_pair = options.tensor_pair,
                                       .slots = options.explicit_slots ? options.slots : 1U,
                                       .packed_rows = options.explicit_packed_rows,
                                       .group_rows = options.explicit_group_rows,
                                       .prefix_cache = options.prefix_cache_mb != 0U,
                                       .sessions = options.sessions, .tier = tier});
        if (!loop.looped() && ((options.prefill.width && options.engine.wide_exact) || options.inspect || options.kv.kv.given() ||
                               options.kv.walk != q::hip_profile::DecodeWalk::tier || options.kv.bf16_tail))
            throw std::invalid_argument("this server's window, KV, attention and inspection options require a looped depth");
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        if (loop.looped()) {
            strix::profile::Inputs inputs;
            inputs.profile = tier;
            const auto arithmetic = q::resolve_hip_loop_arithmetic(loop, inputs, options.prefill, options.kv);
            // The serial server uses the complete draft head on the resident MTP cache.
            const auto spec = q::resolve_hip_loop_spec(loop, options.model, options.spec, !options.draft, false);
            const auto plan = q::hip_loop_receipt(loop, arithmetic, spec, options.tensor_pair);
            if (q::hip_profile::finish(q::hip_profile::App::decode, arithmetic.prefill, options.inspect,
                                       &arithmetic.decode_kv.kv, plan.dump())) return 0;
            q::HipEngineOptions engine;
            engine.profile = arithmetic.prefill.base_profile();
            engine.loop_adapter = true;
            const auto& kv = arithmetic.decode_kv;
            engine.decode_kv = kv.kv8 ? q::DecodeKv::kv8 : kv.kv4 ? q::DecodeKv::kv4 :
                               kv.split ? q::DecodeKv::split : q::DecodeKv::exact;
            engine.kv_bf16_tail = kv.bf16_tail;
            engine.max_positions = options.engine.max_positions;
            engine.packed_paged_kv = false;
            q::hip_profile::apply_window(q::hip_profile::App::decode, arithmetic.prefill, options.prefill);
            q::apply_prefill_flags(options.prefill, q::HipEngine::max_rows(), engine);
            options.engine = engine;
            if (spec.speculation_off) serve_serial<true>(options, loop, arithmetic, spec, std::move(tokenizer));
            else serve_serial<false>(options, loop, arithmetic, spec, std::move(tokenizer));
        } else if (options.tensor_pair) {
            serve_serial<false>(options, loop, {}, {}, std::move(tokenizer));
        } else if (pair) {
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
