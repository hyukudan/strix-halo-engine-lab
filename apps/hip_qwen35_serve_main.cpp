#include "strix/env_flags.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/pair/link.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/decode_attn_core.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/qwen35/hip_loop_cli.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/hip_tp_gather.hpp"
#include "strix/serve/native_loop_service.hpp"
#include "strix/serve/packed_layer_stage.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/pair_cohort_service.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/serial_slot.hpp"
#include "strix/serve/serial_tp.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "strix/serve/stop_tokens.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <csignal>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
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
    bool sessions = false, tensor_pair = false;
    std::vector<double> tp_rates;
    q::HipDenseSpecArgs spec;
    bool draft = true, mixed = true, trace = false;
    // Looped depth (strix/serve/loop_cli.hpp, the decode command line's flags): one serial lane, EXACT base.
    sv::LoopCliArgs loop;
    // --profile: the tier of a looped depth, read and admitted as the decode command line does
    // (q::resolve_hip_loop_arithmetic; unset: STRIX_PROFILE). The native depth resolves only quality.
    std::optional<strix::profile::Name> profile;
    bool explicit_slots = false, explicit_packed_rows = false, explicit_group_rows = false;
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
        } else if (flag == "--slots") {
            o.slots = number(next(), flag);
            o.explicit_slots = true;
        } else if (o.loop.read(flag, next)) {
        } else if (flag == "--profile") {
            if (o.profile) throw std::invalid_argument("duplicate --profile");
            o.profile = strix::profile::parse(next());
        }
        else if (flag == "--packed-rows") {
            o.engine.packed_rows = number(next(), flag);
            o.explicit_packed_rows = true;
        }
        else if (flag == "--context") o.engine.max_positions = number(next(), flag);
        else if (flag == "--tp-pair") o.tensor_pair = true;
        else if (flag == "--tp-rates") o.tp_rates = sv::serial_tp_rates(next());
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
            o.explicit_group_rows = true;
            o.prompt_groups.max_rows = number(next(), flag);
            o.prompt_groups.mode = o.prompt_groups.max_rows == 0U
                ? sv::PrefillGroupPolicy::Mode::off : sv::PrefillGroupPolicy::Mode::automatic;
        }
        else if (flag == "--trace-steps") o.trace = true;
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    // The CLI apps' one resolver (decode / spec pass their profile, cohort and this server have none: FAST column).
    o.engine.decode_attn_core = q::decode_attn_core::resolve(std::nullopt);
    o.engine.packed_rows = sv::bind_wide_cohort_rows("STRIX_QWEN_HIP_WIDE_ROWS", o.engine.packed_rows, 64U, o.explicit_packed_rows,
        o.tensor_pair ? "fixed-tensor-pair-width" : nullptr);
    if (!q::HipEngine::supports_packed_rows(o.engine.packed_rows))
        throw std::invalid_argument("--packed-rows expects 16, 32 or 64");
    if (o.model.empty() || o.engine.max_positions == 0 ||
        o.slots == 0 || o.slots > std::min(o.engine.packed_rows, q::HipEngine::max_packed_slots()))
        throw std::invalid_argument("--model, positive --context, and --slots within both packed limits are required");
    if (o.pair_cut != 0U && (o.slots < 2U || !o.engine.packed_paged_kv))
        throw std::invalid_argument("the layer pair needs two or more slots and paged KV");
    if ((o.prefix_cache_mb != 0U || o.sessions) && o.pair_cut == 0U)
        throw std::invalid_argument("packed lane retention requires --pair-cut");
    if (o.sessions && o.prefix_cache_mb == 0U)
        throw std::invalid_argument("--sessions requires --prefix-cache-mb");
    if (o.tensor_pair && (o.pair_cut != 0U || o.slots != 1U || o.engine.packed_paged_kv || o.draft ||
                          o.tp_rates.empty() || o.engine.packed_rows != q::HipEngine::max_rows() ||
                          (o.spec.mtp != "auto" && o.spec.mtp != "off")))
        throw std::invalid_argument("--tp-pair requires --slots 1 --linear-kv --no-draft --tp-rates G0,G1 "
                                    "and the native packed width, without a layer cut or MTP asset");
    if (!o.tensor_pair && !o.tp_rates.empty())
        throw std::invalid_argument("--tp-rates requires --tp-pair");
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

// A chat turn of the family ends on <|im_end|>, the pack's tokenizer EOS is <|endoftext|>: every route stops on both
// (strix/serve/stop_tokens.hpp), so neither marker is decoded past or leaks into a reply.
std::vector<std::uint32_t> dense_stop_tokens(const sv::BpeTokenizer& tokenizer) {
    auto stops = sv::chatml_stop_tokens(tokenizer);
    if (stops.empty()) throw std::invalid_argument("the model's tokenizer names no end token");
    return stops;
}

sv::CohortSessionHooks dense_job_hooks(std::uint32_t vocab) {
    sv::CohortSessionHooks hooks;
    hooks.validate = [vocab](const sv::GenerationJob& job) {
        if (job.copy_rows || job.window_rows)
            throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
        if (job.prompt.empty() || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid dense prompt token IDs");
    };
    return hooks;
}

sv::CohortConfig schedule(Backend& backend, const q::HipEngine& engine, const Options& o, const q::HipDenseSpecPlan& spec) {
    const auto solo = engine.slot_prompt_rows();
    const auto decode = o.engine.packed_rows;
    // EXACT prefill may be cut at any row. A paged engine without the wide window has the decode-sized solo slice.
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
    explicit DenseService(const Options& o)
        : spec_(q::resolve_hip_dense_spec(o.model, o.spec, !o.draft)),
          tokenizer_(sv::BpeTokenizer::load_gguf(o.model)), engine_(load(o, spec_)),
          backend_(*engine_, o.slots, o.engine.packed_rows, o.engine.max_positions,
                   Drafts::Declared{q::HipEngine::mtp_max_rows(), strix::model_data::qwen3_8_27b::drafter::arms}),
          queue_(64),
          session_(queue_, backend_, schedule(backend_, *engine_, o, spec_), [vocab = engine_->vocab()] {
              auto hooks = dense_job_hooks(vocab);
              hooks.prepare = [](const sv::GenerationJob&, sv::CohortRequest& request) {
                  request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
              };
              return hooks;
          }()),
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
        return sv::run_token_cli(runtime(), queue_, o.prompt_u32, o.max_tokens, dense_stop_tokens(*tokenizer_));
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
        config.infer_filter_temperature = true;
        config.default_max_tokens = o.max_tokens;
        config.request_timings = true;
        config.stop_tokens = dense_stop_tokens(*tokenizer_);
        config.capabilities_extra = [cohort = std::move(config.capabilities_extra), mixed = o.mixed, draft = !spec_.speculation_off,
                                     mtp = engine_->has_mtp(), paged = o.engine.packed_paged_kv,
                                     lane_spec = !spec_.speculation_off && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false),
                                     group_rows = backend_.prompt_group_capacity().burst_rows](sv::Json& value) {
            cohort(value);
            value.set("scheduler", "cohort");
            value.set("mixed_prefill", mixed);
            value.set("kv_layout", paged ? "paged" : "linear");
            value.set("prefill_group_rows", sv::Json(static_cast<std::uint64_t>(group_rows)));
            value.set("drafter", !draft ? "off" : mtp ? "mtp+context" : "context");
            value.set("lane_speculation", lane_spec);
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
    config.price_mixed_rows = !spec.speculation_off && strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false);
    sv::bind_lane_spec_regime(config, 16U, "no-resident-mtp-on-layer-pair");
    config.trace_steps = options.trace;

    const auto tokenizer = sv::BpeTokenizer::load_gguf(options.model);
    sv::ApiConfig api;
    api.model_id = "qwen3.8-27b";
    api.engine_description = "HIP exact packed layer pair";
    api.default_temperature = 0.0;
    api.default_max_tokens = options.max_tokens;
    api.request_timings = true;
    api.stop_tokens = dense_stop_tokens(*tokenizer);
    api.capabilities_extra = [cut = options.pair_cut, group_rows, draft = config.context_draft,
                              lane_spec = config.price_mixed_rows](sv::Json& out) {
        out.set("layer_cut", sv::Json(std::uint64_t{cut}));
        out.set("prefill_group_rows", sv::Json(std::uint64_t{group_rows}));
        out.set("kv_layout", "paged");
        out.set("drafter", draft ? "context" : "off");
        out.set("lane_speculation", lane_spec);
    };

    auto hooks = dense_job_hooks(engine->vocab());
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
        std::cout << service.generate_tokens(options.prompt_u32, options.max_tokens, dense_stop_tokens(*tokenizer)).dump() << '\n';
        return;
    }
    auto http = options.http;
    service.configure_listener(http);
    sv::serve_session(http, service, true);
}

struct DenseTpPhases {
    sv::HipTpGather& gather;
    void begin_prompt(q::HipEngine& engine) const { engine.begin_tp_prompt(); }
    void begin_decode(q::HipEngine& engine) const { engine.begin_tp_decode(); }
    void finish_decode() const { gather.finish(); }
};

void serve_tensor_pair(const Options& options) {
    namespace pair = strix::pair;
    const auto rank = pair::env_rank("STRIX_QWEN35_SERVE");
    auto engine = q::HipEngine::from_gguf(options.model, options.engine);
    auto opened = pair::open_device_link(rank, "STRIX_QWEN35_SERVE", options.pair_port, false);
    const auto use_channel = strix::envcfg::flag("STRIX_TP_CHANNEL", true);
    const auto rows = q::HipEngine::max_rows();
    // The full-vocabulary logits are gathered in the decode pass and then read on rank 0.
    const auto gather_capacity = std::size_t{rows} * engine->vocab() * sizeof(float);
    sv::HipTpGather gather(std::move(opened), rank, gather_capacity, engine->stream_handle(), use_channel);
    auto& link = gather.host_transport();
    const strix::dist::PairAbortOnUnwind abort(&link, rank);

    sv::SerialSlot slot(*engine, DenseTpPhases{gather});
    sv::PackedSlotCohort backend(slot, 1U, rows, options.engine.max_positions);
    const auto prompt_rows = engine->prefill_rows();
    backend.set_prompt_passes(sv::packed_short_prompt_passes(prompt_rows, rows, 0U, false, false, {1U, 0U}));
    auto hello = engine->pair_hello(0x51335453U, rank);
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
    sv::agree_serial_tp(backend, link, hello);

    sv::require_faster_serial_tp(gather, link, [&] { return q::hip_dense_measure_pass(*engine, 0U); },
        [&] { engine->enable_tp(rank, options.tp_rates, gather.callback(), true); }, std::cerr);

    const sv::ReplicaOptions replica;
    if (rank != 0U) {
        (void)sv::follow_cohort(backend, link, replica);
        return;
    }

    auto config = sv::serial_tp_schedule(prompt_rows);
    sv::bind_lane_spec_regime(config, 16U, "no-resident-mtp-on-tensor-pair");
    config.trace_steps = options.trace;
    const auto tokenizer = sv::BpeTokenizer::load_gguf(options.model);
    sv::ApiConfig api;
    api.model_id = "qwen3.8-27b";
    api.engine_description = "HIP dense serial tensor pair";
    api.default_temperature = 0.0;
    api.default_max_tokens = options.max_tokens;
    api.request_timings = true;
    api.stop_tokens = dense_stop_tokens(*tokenizer);
    api.capabilities_extra = [](sv::Json& out) {
        out.set("placement", "tensor");
        out.set("kv_layout", "linear");
        out.set("drafter", "off");
    };
    sv::PairCohortService service(backend, link, config, dense_job_hooks(engine->vocab()), replica, std::move(api),
                                  tokenizer, 64, [] { return stopping.load(std::memory_order_relaxed); });
    if (!options.prompt_u32.empty()) {
        std::cout << service.generate_tokens(options.prompt_u32, options.max_tokens, dense_stop_tokens(*tokenizer)).dump() << '\n';
        return;
    }
    auto http = options.http;
    service.configure_listener(http);
    sv::serve_session(http, service, true);
}
// Looped depth (--loop): the engine runs a looped window as one committed window over the whole model, so the server
// binds it as one serial lane (SerialSlot with committed rows) under the target-only schedule: one request at a time,
// one target row per step, no drafts. Sampling, stop ids, logit transforms and the API are the shared cohort session's.
struct LoopedPhases {
    static constexpr bool committed_rows = true;
    void begin_prompt(q::HipEngine& engine) const { engine.reset(); }
    void begin_decode(q::HipEngine&) const {}
    void finish_decode() const {}
};

void serve_looped(const Options& options, const sv::LoopCliSetup& loop, const q::HipLoopArithmetic& arithmetic,
                  std::shared_ptr<const sv::BpeTokenizer> tokenizer) {
    // The engine's own defaults are the EXACT class (exact decode walk and KV, exact wide prompt windows): the base
    // the depth adapter runs on, and the only arithmetic the shared resolver admits for a looped depth (checked here
    // against what it resolved). No slots are configured, so none of the packed-cohort options apply.
    if (arithmetic.prefill.base_profile() != strix::profile::Name::standard || arithmetic.decode_kv.split ||
        arithmetic.decode_kv.shadow() || arithmetic.decode_kv.bf16_tail)
        throw std::logic_error("looped depth: the resolved arithmetic is not the engine's EXACT class");
    q::HipEngineOptions engine_options;
    engine_options.max_positions = options.engine.max_positions;
    auto engine = q::HipEngine::from_gguf(options.model, engine_options);
    const auto loaded = q::load_hip_loop(*engine, loop, options.loop, options.model);
    std::cerr << loaded.engine_line << '\n'
              << "loop: --loop " << loop.decision.value.word << " -> " << loop.decision.passes << " passes ("
              << loop.decision.reason << "), schedule " << loop.decision.plan.order() << ", adapter " << loaded.adapter
              << ", thinking rows " << loop.think_source << '\n'
              << "loop-plan " << loop.receipt("exact").dump() << std::endl;
    if (const auto warning = loop.startup_warning(); !warning.empty()) std::cerr << warning << std::endl;

    sv::SerialSlot slot(*engine, LoopedPhases{});
    const auto rows = q::HipEngine::max_rows();
    sv::PackedSlotCohort backend(slot, 1U, rows, engine_options.max_positions);
    const auto prompt_rows = engine->prefill_rows();
    backend.set_prompt_passes(sv::packed_short_prompt_passes(prompt_rows, rows, 0U, false, false, {1U, 0U}));
    auto config = sv::serial_tp_schedule(prompt_rows);  // target-only: no drafts, prompts outside the decode forward
    sv::bind_lane_spec_regime(config, 16U, "depth-adapter");
    config.trace_steps = options.trace;

    if (!tokenizer) tokenizer = sv::BpeTokenizer::load_gguf(options.model);
    auto hooks = dense_job_hooks(engine->vocab());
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
    sv::GenerationQueue queue(64);
    sv::CohortSession session(queue, backend, config, std::move(hooks));
    sv::ApiConfig api;
    session.configure_api(api);
    api.model_id = "qwen3.8-27b";
    api.engine_description = "HIP dense looped depth (serial lane)";
    api.infer_filter_temperature = true;
    api.default_max_tokens = options.max_tokens;
    api.request_timings = true;
    api.stop_tokens = dense_stop_tokens(*tokenizer);
    api.capabilities_extra = [cohort = std::move(api.capabilities_extra), plan = loop.receipt("exact")](sv::Json& out) {
        if (cohort) cohort(out);
        out.set("scheduler", "cohort");
        out.set("kv_layout", "linear");
        out.set("drafter", "off");
        out.set("loop", plan);
    };
    sv::ApiService service_api(std::move(api), tokenizer, queue, engine_options.max_positions,
                               backend.supports_final_logits());
    if (!options.prompt_u32.empty()) {
        std::cout << sv::run_token_cli(session.runtime(), queue, options.prompt_u32, options.max_tokens,
                                       dense_stop_tokens(*tokenizer)).dump() << '\n';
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
            std::cout << "strix-hip-qwen35-serve --model FILE [--slots N] [--packed-rows 16|32|64] [--context N] [--bind ADDRESS] [--port N]"
                         " [--no-draft] [--no-mtp | --mtp auto|off|FILE] [--separate-prefill] [--linear-kv] [--group-rows N] [--trace-steps]\n"
                         "Looped depth (one serial lane, EXACT base, no drafts): [--profile exact|quality] --loop N|auto --loop-spec MODEL.toml"
                         " [--loop-adapter FILE] [--loop-think OPEN,CLOSE|off]\n"
                         "One request through the same scheduler: --prompt-u32 FILE [--max-tokens N]\n"
                         "Pair: --pair-cut L --rank 0|1 [--transport usb4auto|tcp] [--peer HOST] [--pair-port N]"
                         " [--prefix-cache-mb N] [--sessions]\n"
                         "Tensor pair: --tp-pair --rank 0|1 --slots 1 --linear-kv --no-draft --tp-rates G0,G1"
                         " [--transport usb4auto|tcp] [--peer HOST] [--pair-port N]\n";
            return 0;
        }
        const bool pair = std::ranges::any_of(std::span(argv + 1, static_cast<std::size_t>(argc - 1)),
                                              [](const char* arg) {
                                                  const std::string_view word(arg);
                                                  return word == "--pair-cut" || word == "--tp-pair";
                                              });
        const auto kept = pair ? strix::pair::strip_flags(argc, argv, "STRIX_QWEN35_SERVE") : std::vector<char*>{};
        const auto options = parse(argc, argv);
        // The model's vocabulary is read only if the thinking ids must be found (a looped depth that extrapolates).
        std::shared_ptr<const sv::BpeTokenizer> tokenizer;
        const auto tier = sv::loop_cli_tier(options.profile);
        const auto loop = sv::resolve_loop_cli(options.loop, tier, [&](std::string_view text) {
            if (!tokenizer) tokenizer = sv::BpeTokenizer::load_gguf(options.model);
            return tokenizer->find(text);
        });
        if (!loop.looped() && options.profile && *options.profile != strix::profile::Name::quality)
            throw std::invalid_argument("--profile: this server resolves only quality at the native depth "
                                        "(a tier is the looped depth's)");
        // Before any load: a setting the looped lane cannot honor is refused by name, never accepted and dropped.
        q::admit_hip_loop_serve(loop, {.pair = pair,
                                       .slots = options.explicit_slots,
                                       .packed_rows = options.explicit_packed_rows,
                                       .group_rows = options.explicit_group_rows,
                                       .prefix_cache = options.prefix_cache_mb != 0U,
                                       .sessions = options.sessions,
                                       .mtp = options.spec.mtp});
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        if (loop.looped()) {
            // Use the decode CLI's profile, prefill and KV admission before constructing the engine.
            strix::profile::Inputs inputs;
            inputs.profile = tier;
            const auto arithmetic = q::resolve_hip_loop_arithmetic(true, inputs, {}, {});
            serve_looped(options, loop, arithmetic, std::move(tokenizer));
        } else if (options.tensor_pair) {
            serve_tensor_pair(options);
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
