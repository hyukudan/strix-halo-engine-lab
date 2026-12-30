#include "hy4/serve/session_service.hpp"

#include "strix/hy4/hf_assets.hpp"
#include "strix/serve/cli_options.hpp"
#include "strix/serve/model_service.hpp"
#include "strix/weight/gguf_metadata.hpp"
#include "hy4/hy4_speculation.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/hy4/profile_options.hpp"
#include "strix/env_flags.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/model_family_registry.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/serve/media.hpp"
#include "strix/serve/serial_session_service.hpp"
#include "strix/serve/stop_tokens.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "strix/weight/tensor_map.hpp"
#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix::hy4::serve {
namespace {

template <class T>
T number(const std::string& flag, const std::string& text) {
    const auto value = core::parse_number<T>(text);
    if (!value) throw std::invalid_argument(flag + " needs a non-negative integer, got '" + text + "'");
    return *value;
}

std::string origin(bool given, const char* otherwise) { return given ? "cli" : otherwise; }

void validate_context(const Options& options, std::uint64_t pack_context_length) {
    if (!pack_context_length) return;
    if (options.ctx_given) {
        if (options.ctx > pack_context_length) {
            throw std::invalid_argument("--ctx " + std::to_string(options.ctx) +
                                        " exceeds the pack's context_length " +
                                        std::to_string(pack_context_length));
        }
        return;
    }
    if (options.default_context && *options.default_context > pack_context_length) {
        throw std::invalid_argument("default_context " + std::to_string(*options.default_context) +
                                    " exceeds the pack's context_length " +
                                    std::to_string(pack_context_length));
    }
}

sv::Json entry(sv::Json value, std::string from) {
    auto e = sv::Json::object();
    e.set("value", std::move(value));
    e.set("origin", sv::Json(std::move(from)));
    return e;
}

sv::Json strings(const std::vector<std::string>& values) {
    auto a = sv::Json::array();
    for (const auto& v : values) a.push(sv::Json(v));
    return a;
}

std::vector<std::string> thinking_off(const sv::Hy4ChatDialect& dialect) {
    // The template closes the reasoning block at once for no_think (render_hy4_chat); every other effort opens it.
    std::vector<std::string> off;
    if (std::find(dialect.efforts.begin(), dialect.efforts.end(), "no_think") != dialect.efforts.end()) off.emplace_back("no_think");
    return off;
}

struct Prepared {
    Options options;
    PackFacts pack;
};

constexpr sv::ModelServiceBinding<Prepared> binding{kFamily, "--gguf"};

sv::ApiConfig api_config(const Prepared& p, const SessionAssets& assets) {
    sv::ApiConfig config;
    bind_api(config, p.options, p.pack, assets.vision_adapter, assets.vision_arithmetic, assets.vision_on_epoch);
    config.status_slots = p.options.slots;
    config.strict_context_limit = true;
    if (!assets.execution_identity.empty())
        config.deployment.execution_identity = [id = assets.execution_identity] { return id; };
    return config;
}

class CohortService final : public sv::SessionService {
    SessionAssets assets_;
    sv::GenerationQueue queue_;
    sv::CohortSession cohort_;
    sv::ApiService api_;
    std::optional<int> startup_;

    sv::ApiConfig configure(const Prepared& p) {
        auto config = api_config(p, assets_);
        if (p.options.sessions && assets_.retention.identity.known()) config.sessions_enabled = true;
        cohort_.configure_api(config);
        return config;
    }

    static sv::CohortSessionHooks make_hooks(const Prepared& p, const SessionAssets& assets) {
        sv::CohortSessionHooks hooks;
        hooks.shared_thinking_budget = true;
        const bool has_vision = static_cast<bool>(assets.vision_adapter);
        if (has_vision) {
            hooks.embed_rows = true;
            hooks.prepare = assets.prepare_embeds;
            hooks.withdraw = assets.withdraw_embeds;
        }
        if (assets.cohort_config.sampled_drafts) {
            hooks.prepare = [prepare = std::move(hooks.prepare)](const sv::GenerationJob& job, sv::CohortRequest& request) {
                if (prepare) prepare(job, request);
                request.sampler_options.acceptance = SampledAcceptance::coupled;
            };
        }
        hooks.validate = [vocab = assets.vocab, has_vision](const sv::GenerationJob& job) {
            if (job.copy_rows) throw std::invalid_argument("hy4_flash slots do not support copy_rows");
            if (job.window_rows) throw std::invalid_argument("hy4_flash slots do not support window_rows");
            if (job.embeds && !has_vision)
                throw std::invalid_argument("hy4_flash slots require --vision for image prompts");
            if (job.prompt.size() < 2U) throw std::invalid_argument("invalid hy4_flash prompt");
            if (job.embeds) {
                job.embeds->validate(job.prompt);
                if (vocab != 0U && std::ranges::any_of(job.prompt, [vocab](auto id) {
                        return !session::is_embed_id(id) && id >= vocab;
                    }))
                    throw std::invalid_argument("invalid hy4_flash prompt");
            } else if (vocab != 0U && std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; })) {
                throw std::invalid_argument("invalid hy4_flash prompt");
            }
        };
        if (assets.retention.identity.known()) {
            hooks.retention = assets.retention;
            if (p.options.sessions) {
                if (assets.max_session_state_bytes == 0U)
                    throw std::invalid_argument("named Hy4 sessions require bounded lane retention");
                hooks.retention.policy.completed_turns = true;
                hooks.retention.prefixes_with_turns = true;
                const auto topology = assets.retention_topology.empty() ? std::string("one-node")
                                                                        : assets.retention_topology;
                const auto max_bytes = assets.max_session_state_bytes;
                hooks.turn = [topology, max_bytes](const sv::GenerationJob& job) -> std::shared_ptr<const sv::CohortTurn> {
                    const auto& id = job.session_id.empty() ? job.session : job.session_id;
                    if (id.empty()) return {};
                    return std::make_shared<sv::CohortTurn>(
                        sv::CohortTurn{{id, "hy4-chat", topology, {}}, max_bytes});
                };
            }
        }
        return hooks;
    }

public:
    CohortService(const Prepared& p, SessionAssets assets)
        : assets_(std::move(assets)), queue_(std::max(64U, p.options.slots)),
          cohort_(queue_, *assets_.cohort, assets_.cohort_config, make_hooks(p, assets_)),
          api_(configure(p), sv::ApiTokenizerBinding(assets_.tokenizer), queue_, assets_.context_tokens,
               assets_.cohort->supports_final_logits()) {
        if (!p.options.prompt_u32.empty()) {
            std::cout << sv::run_token_cli(runtime(), queue_, p.options.prompt_u32, p.options.max_tokens,
                                          sv::hy4_stop_tokens).dump() << '\n';
            startup_ = 0;
        }
    }

    sv::SessionRuntime& runtime() override { return cohort_.runtime(); }
    std::optional<int> startup() override { return startup_; }
    void configure_listener(sv::HttpServerConfig& config) const override {
        config.max_connections = std::max(config.max_connections, 2U * assets_.cohort->lanes());
    }
    void handle(const sv::HttpRequest& request, sv::HttpResponseWriter& response) override {
        api_.handle(request, response);
    }
};

}  // namespace

Options parse_options(std::span<const std::string> arguments) {
    Options o;
    session::kv_precision::Request kv_request;
    o.mixed_rounds = sv::resolve_served_mixed_rounds("STRIX_HY4_LANE_SPEC", "STRIX_HY4_ROUND_PROPOSER");
    o.lane_speculation = o.mixed_rounds.enabled;
    std::vector<std::string> args(arguments.begin(), arguments.end());
    apply_model_preset(args);  // no --profile: the model preset (TURBO), as the native rank and `strix run`
    const auto overrides = take_profile_options(args, o.profile);
    o.prompt_rows = overrides.prompt_rows;
    o.head_q8 = overrides.head_q8;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        const auto value = cli::value_after(args, i);
        if (session::kv_precision::take(a, value, kv_request)) continue;
        const auto count = [&a](const std::string& text) { return number<std::uint32_t>(a, text); };
        const auto max_slots = o.lane_speculation ? hipbind::rows::kMaxServeSlots : hipbind::rows::kMaxVerifyRows;
        if (sv::read_service_option(o, a, value, count, max_slots) || sv::read_pair_capacity(o, a, value, count))
            continue;
        if (a == "--gguf") o.gguf = value();
        else if (a == "--vision") {
            o.vision = value();
            if (o.vision.empty()) throw std::invalid_argument("--vision requires a checkpoint dir, safetensors shard, or GGUF path");
        }
        else if (a == "--ctx") { o.ctx = number<std::uint64_t>(a, value()); o.ctx_given = true; }
        else if (::strix::session::speculation_opt_out_argument(a)) o.no_mtp = true;
        else if (a == "--dfly") {
            o.dfly = value();
            if (o.dfly.empty()) throw std::invalid_argument("--dfly takes FILE, beside or off");
        } else if (a == "--tp2") o.tensor_pair = true;
        else if (a == "--rank") {
            o.pair_rank = number<unsigned>(a, value());
            if (*o.pair_rank > 1U) throw std::invalid_argument("--rank expects 0 or 1");
        } else if (a == "--pair-port") {
            o.pair_port = number<std::uint16_t>(a, value());
            if (o.pair_port == 0U) throw std::invalid_argument("--pair-port must be positive");
        } else if (a == "--peer") o.peer = value();
        else if (a == "--transport") {
            o.transport = value();
            if (o.transport != "tcp" && o.transport != "usb4auto" && o.transport != "usb4gpu")
                throw std::invalid_argument("--transport expects tcp, usb4auto or usb4gpu");
        } else if (a == "--prefill-route") {
            o.prefill_route = value();
            o.prefill_route_given = true;
        } else if (a == "--cluster-group") {
            o.cluster_group = value();
            if (o.cluster_group.empty()) throw std::invalid_argument("--cluster-group must be non-empty");
        } else if (a == "--cluster-leader-url") {
            o.cluster_leader_url = value();
            if (o.cluster_leader_url.empty()) throw std::invalid_argument("--cluster-leader-url must be non-empty");
        } else throw std::invalid_argument("unknown hy4_flash option: " + a + " (see --help)");
    }
    namespace kvf = session::kv_forms;
    o.kv = kvf::resolve(kvf::Engine::hy4, kvf::Backend::hip,
                        o.profile.profile.value_or(::strix::profile::Name::standard), kv_request);
    if (o.pair_cut != 0U && !o.dfly.empty() && o.dfly != "off")
        throw std::invalid_argument("--dfly FILE or beside requires a whole-model rank");
    if (!o.vision.empty() && (o.pair_cut != 0U || o.tensor_pair))
        throw std::invalid_argument("--vision requires one-node serving (no --pair-cut or --tp2)");
    const auto tier = o.profile.profile.value_or(::strix::profile::Name::standard);
    const bool exact_tier = tier == ::strix::profile::Name::standard;
    const bool lossy_tier = tier == ::strix::profile::Name::fast || tier == ::strix::profile::Name::turbo;
    const auto valid_prefill_route = [](std::string_view r) {
        return r == "auto" || r == "one" || r == "stages" || r == "ring";
    };
    if (o.prefill_route_given && !o.tensor_pair)
        throw std::invalid_argument("--prefill-route requires --tp2");
    if (!o.cluster_group.empty() && !o.tensor_pair)
        throw std::invalid_argument("--cluster-group requires --tp2");
    if (!o.cluster_leader_url.empty()) {
        if (!o.tensor_pair || o.cluster_group.empty() || o.pair_rank != 1U)
            throw std::invalid_argument("--cluster-leader-url requires --tp2 --rank 1 --cluster-group");
        (void)sv::parse_http_url(o.cluster_leader_url);
    }
    if (o.tensor_pair) {
        // One whole-model lane per rank: prompts with >= 2 full windows run the shared context-parallel window ring
        // under --prefill-route auto (or one-node prefill on shorter prompts / --prefill-route one), then every decode
        // step or verify pass is collective. The tier, the prompt window and the head copy are the one-node cells the
        // native rank's --tp-rank reads. Speculation is the native rank's exact default with the drafters on rank 0
        // (the one-node next-token block, DFly2 when found, lookup) and every verify pass on both ranks: the ids of
        // plain greedy decode. STRIX_HY4_TP_SERVE_SPEC=0 restores the plain tensor lane.
        if (!o.pair_rank || o.pair_cut != 0U || o.slots != 1U || o.prefix_cache_mb != 0U || o.sessions)
            throw std::invalid_argument("--tp2 requires --rank 0|1 and one slot, without layer-cut or session retention");
        if (!exact_tier && !lossy_tier)
            throw std::invalid_argument("--tp2 requires --profile exact, fast or turbo");
        if (!o.prefill_route_given) {
            if (const char* env_route = envcfg::text("STRIX_HY4_TP_PREFILL_ROUTE"); env_route && *env_route) {
                o.prefill_route = env_route;
                o.prefill_route_from_env = true;
            }
        }
        if (!valid_prefill_route(o.prefill_route))
            throw std::invalid_argument("--prefill-route expects auto, one, stages or ring");
        o.tp_speculation = envcfg::flag("STRIX_HY4_TP_SERVE_SPEC", true);
        o.tp_device_exchange = envcfg::flag("STRIX_HY4_TP_DEVICE_EXCHANGE", false);
        if (o.transport == "usb4gpu" && !o.tp_device_exchange)
            throw std::invalid_argument("--transport usb4gpu requires STRIX_HY4_TP_DEVICE_EXCHANGE=1");
        if (!o.cluster_group.empty() && o.pair_rank == 1U && o.cluster_leader_url.empty())
            throw std::invalid_argument("--cluster-group on --rank 1 requires --cluster-leader-url");
    }
    if (o.pair_cut != 0U) {
        if (o.transport == "usb4gpu")
            throw std::invalid_argument("--transport usb4gpu requires --tp2");
        const auto max_pair_slots = o.lane_speculation ? hipbind::rows::kMaxServeSlots : hipbind::rows::kMaxVerifyRows;
        if (!o.pair_rank || o.slots < 2U || o.slots > max_pair_slots)
            throw std::invalid_argument("Hy4 pair requires --rank 0|1 and --slots 2.." + std::to_string(max_pair_slots));
        if (!exact_tier && !lossy_tier)
            throw std::invalid_argument("Hy4 pair requires --profile exact, fast or turbo");
        // EXACT keeps the verify rows; FAST / TURBO admit the prompt windows (profile pair_prompt_rows).
        if (exact_tier && o.prompt_rows.value_or(0U) != 0U)
            throw std::invalid_argument("Hy4 pair --prompt-rows requires --profile fast or turbo (EXACT keeps verify-row prefill)");
        // The head stage of the served pair reads the exact head in every tier: record that in the resolution, so the
        // effective configuration and the profile fingerprint of both ranks state what runs.
        if (o.head_q8.value_or(false))
            throw std::invalid_argument("Hy4 pair requires the exact head (--head-q8 0)");
        if (lossy_tier && !o.head_q8) o.profile.cli.emplace_back("head_q8", "0");
        if (o.sessions && o.prefix_cache_mb == 0U)
            throw std::invalid_argument("--sessions requires --prefix-cache-mb");
    } else if (!o.tensor_pair) {
        if (o.sessions && o.prefix_cache_mb == 0U)
            throw std::invalid_argument("--sessions requires --prefix-cache-mb");
        if (o.pair_rank || !o.peer.empty() || !o.transport.empty())
            throw std::invalid_argument("pair flags require --pair-cut or --tp2");
    }
    if (o.pair_rank == 1U && o.transport == "tcp" && o.peer.empty())
        throw std::invalid_argument("TCP rank 1 needs --peer HOST");
    return o;
}

PackFacts read_pack_facts(const Options& options) {
    if (options.gguf.empty()) return {};
    if (::strix::hy4::is_hf_checkpoint_path(options.gguf)) {
        const auto hf = ::strix::hy4::load_hf_checkpoint_assets(options.gguf);
        PackFacts facts;
        facts.dialect = hf.chat_dialect;
        facts.dialect_from_pack = true;
        if (hf.eos_token_id != sv::hy4_stop_tokens[0]) {
            throw std::invalid_argument(options.gguf + ": eos_token_id differs from the template's " +
                                        std::to_string(sv::hy4_stop_tokens[0]));
        }
        facts.context_length = hf.context_length;
        facts.next_token_block = hf.num_nextn_predict_layers > 0U;
        if (hf.temperature) { facts.card_temperature = *hf.temperature; facts.card_from_pack = true; }
        if (hf.top_p) { facts.card_top_p = *hf.top_p; facts.card_from_pack = true; }
        if (hf.top_k) { facts.card_top_k = *hf.top_k; facts.card_from_pack = true; }
        validate_context(options, facts.context_length);
        return facts;
    }
    return pack_facts(options, gguf::read_file(options.gguf));
}

PackFacts pack_facts(const Options& options, const gguf::FileInfo& info) {
    PackFacts facts;
    const weight::GgufMetadata fields{info};
    if (!fields.architecture_is(kArchitecture))
        throw std::invalid_argument(options.gguf + ": not a " + std::string(kArchitecture) + " pack");
    const auto tmpl = fields.text("tokenizer.chat_template");
    if (!tmpl) throw std::invalid_argument(options.gguf + ": the pack carries no tokenizer.chat_template");
    facts.dialect = sv::hy4_chat_dialect(*tmpl);
    facts.dialect_from_pack = true;
    if (const auto* eos = info.find_metadata("tokenizer.ggml.eos_token_id")) {
        if (!eos->unsigned_value && !eos->signed_value)
            throw std::invalid_argument(options.gguf + ": eos_token_id must be an integer");
        // The GGUF reader has already extended the scalar to its signed or unsigned 64-bit field.
        const auto raw = eos->signed_value ? static_cast<std::uint64_t>(*eos->signed_value) : *eos->unsigned_value;
        if (sv::metadata_token_id(raw, sizeof(raw), eos->signed_value.has_value()) != sv::hy4_stop_tokens[0])
            throw std::invalid_argument(options.gguf + ": eos_token_id differs from the template's " +
                                        std::to_string(sv::hy4_stop_tokens[0]));
    }
    if (const auto* ctx = info.find_metadata(std::string(kArchitecture) + ".context_length"); ctx && ctx->unsigned_value)
        facts.context_length = *ctx->unsigned_value;
    if (const auto* nextn = info.find_metadata(std::string(kArchitecture) + ".nextn_predict_layers"); nextn && nextn->unsigned_value)
        facts.next_token_block = *nextn->unsigned_value > 0U;
    if (const auto* t = info.find_metadata("general.sampling.temp"); t && t->floating_value) {
        facts.card_temperature = *t->floating_value;
        facts.card_from_pack = true;
    }
    if (const auto p = fields.real("general.sampling.top_p")) {
        facts.card_top_p = *p;
        facts.card_from_pack = true;
    }
    if (const auto* k = info.find_metadata("general.sampling.top_k"); k && (k->signed_value || k->unsigned_value)) {
        facts.card_top_k = k->signed_value ? *k->signed_value : static_cast<std::int64_t>(*k->unsigned_value);
        facts.card_from_pack = true;
    }
    validate_context(options, facts.context_length);
    return facts;
}

std::uint64_t effective_context(const Options& options, const PackFacts& pack) noexcept {
    if (options.ctx_given) return options.ctx ? options.ctx : pack.context_length;
    if (options.default_context) return *options.default_context;
    return options.ctx ? options.ctx : pack.context_length;
}

::strix::session::SpeculationDecision served_speculation(const Options& options, const PackFacts& pack) {
    ::strix::hy4::SpeculationRun run;
    run.block_in_pack = pack.next_token_block;
    run.no_mtp = options.no_mtp || options.pair_cut != 0U;
    run.environment = ::strix::envcfg::text(::strix::session::speculation_environment);
    auto decision = ::strix::hy4::speculation(run);
    if (decision.enabled && options.tensor_pair && !options.tp_speculation) {
        decision.enabled = false;
        decision.source = "tp-serve-opt-out";
        decision.report_fallback = false;
    }
    return decision;
}

ServedDecode served_decode(const Options& options, const PackFacts& pack) {
    const auto decision = served_speculation(options, pack);
    // Disabling drafts can decline mixed speculation. It cannot shrink an
    // admitted target-only batch below the number of independent anchors.
    const bool pair_wide = options.pair_cut != 0U && options.lane_speculation && options.slots > hipbind::rows::kMaxVerifyRows;
    const bool wide = pair_wide || (options.lane_speculation && options.slots > 1U && options.pair_cut == 0U &&
        (!options.mixed_rounds.requested || decision.enabled || options.slots > hipbind::rows::kMaxVerifyRows));
    const auto rows = pair_wide ? options.slots
                    : wide ? hipbind::rows::serve_verify_rows(options.slots) : hipbind::rows::kMaxVerifyRows;
    if (options.slots > rows) throw std::invalid_argument("Hy4 slots exceed the resolved verify capacity");
    const bool dual_role = !options.cluster_group.empty();
    return {decision, rows, wide, decision.enabled && pack.next_token_block && draft_data::mtp,
            !options.tensor_pair || options.pair_rank.value_or(0U) == 0U || dual_role};
}

sv::ClusterReplicaPlan hy4_tp_replica_plan(
    std::uint64_t execution_fp, std::uint64_t layout_fp, bool tp_ep2_active) noexcept {
    sv::ClusterReplicaPlan plan;
    plan.execution = execution_fp;
    plan.layout = layout_fp;
    plan.whole_weights = !tp_ep2_active;
    plan.whole_kv = true;
    plan.whole_recurrent = true;
    return plan;
}

bool hy4_tp_whole_drafter(
    bool speculative, bool mtp_expected, bool has_nextn, bool dfly_expected, bool has_dfly) noexcept {
    if (!speculative) return true;
    if (mtp_expected && !has_nextn) return false;
    if (dfly_expected && !has_dfly) return false;
    return true;
}

sv::Json effective_config(const Options& options, const PackFacts& pack) {
    auto values = sv::Json::object();
    values.set("gguf", entry(options.gguf.empty() ? sv::Json() : sv::Json(options.gguf), options.gguf.empty() ? "unset" : "cli"));
    if (!options.vision.empty()) values.set("vision", entry(sv::Json(options.vision), "cli"));
    const std::uint64_t ctx = effective_context(options, pack);
    const char* ctx_origin = options.ctx_given && options.ctx ? "cli"
                           : !options.ctx_given && options.default_context ? "model"
                           : pack.context_length ? "pack"
                           : "unresolved";
    values.set("ctx", entry(sv::Json(ctx), ctx_origin));
    values.set("max_tokens", entry(sv::Json(std::uint64_t{options.max_tokens}), origin(options.max_tokens_given, "builtin")));
    values.set("model_id", entry(sv::Json(options.model_id), origin(options.model_id_given, "builtin")));
    values.set("slots", entry(sv::Json(std::uint64_t{options.slots}), origin(options.slots_given, "builtin")));
    if (options.tensor_pair) {
        values.set("placement", entry(sv::Json("tensor"), "cli"));
        values.set("rank", entry(sv::Json(std::uint64_t{options.pair_rank.value()}), "cli"));
        values.set("prefill_route", entry(sv::Json(options.prefill_route),
                                          options.prefill_route_given ? "cli"
                                          : options.prefill_route_from_env ? "env STRIX_HY4_TP_PREFILL_ROUTE"
                                                                           : "builtin"));
        values.set("device_exchange", entry(sv::Json(options.tp_device_exchange),
                                            options.tp_device_exchange ? "env STRIX_HY4_TP_DEVICE_EXCHANGE" : "builtin"));
        if (!options.cluster_group.empty()) {
            values.set("cluster_group", entry(sv::Json(options.cluster_group), "cli"));
            if (!options.cluster_leader_url.empty())
                values.set("cluster_leader_url", entry(sv::Json(options.cluster_leader_url), "cli"));
        }
    }
    if (options.pair_cut != 0U) {
        values.set("pair_cut", entry(sv::Json(std::uint64_t{options.pair_cut}), "cli"));
        values.set("rank", entry(sv::Json(std::uint64_t{options.pair_rank.value()}), "cli"));
        values.set("prefix_cache_mb", entry(sv::Json(std::uint64_t{options.prefix_cache_mb}), "pair"));
        values.set("sessions", entry(sv::Json(options.sessions), "pair"));
    } else if (!options.tensor_pair && options.prefix_cache_mb != 0U) {
        values.set("prefix_cache_mb", entry(sv::Json(std::uint64_t{options.prefix_cache_mb}), "cli"));
        values.set("sessions", entry(sv::Json(options.sessions), options.sessions ? "cli" : "builtin"));
    }
    auto dialect = sv::Json::object();
    dialect.set("suffix", sv::Json(pack.dialect.suffix));
    dialect.set("efforts", strings(pack.dialect.efforts));
    values.set("chat_dialect", entry(std::move(dialect), pack.dialect_from_pack ? "pack" : "builtin (official release)"));

    auto request = sv::Json::object();
    request.set("reasoning_effort", sv::Json("request value, else the template default high; none / enable_thinking false = no_think"));
    request.set("thinking_off_efforts", strings(thinking_off(pack.dialect)));
    auto stop = sv::Json::array();
    for (const auto id : sv::hy4_stop_tokens) stop.push(sv::Json(std::uint64_t{id}));
    request.set("stop_tokens", std::move(stop));
    request.set("tool_grammar", sv::Json("shared chat_kit key/value parser with the dialect's spellings (parse_hy4_output)"));
    auto sampling = sv::Json::object();
    sampling.set("default", sv::Json("greedy (exact)"));
    sampling.set("policy", sv::Json("sampling-v1"));
    const bool cohort_logits = options.slots > 1U || options.tensor_pair || options.prefix_cache_mb != 0U;
    sampling.set("engine_samples", sv::Json(cohort_logits || kSerialSamples));
    sampling.set("logit_transforms", sv::Json(true));
    sampling.set("thinking_budget", sv::Json(true));
    if (options.sessions) sampling.set("named_sessions_greedy_only", sv::Json(true));
    auto card = sv::Json::object();
    card.set("temperature", sv::Json(pack.card_temperature));
    card.set("top_p", sv::Json(pack.card_top_p));
    card.set("top_k", sv::Json(pack.card_top_k));
    sampling.set("card", entry(std::move(card), pack.card_from_pack ? "pack general.sampling" : "builtin generation_config.json"));
    sampling.set("rule", sv::Json("temperature 0 selects the first maximum; temperature > 0 uses the shared sampler"));
    request.set("sampling", std::move(sampling));

    auto serve_only = sv::Json::array();
    const auto lever = [&](const char* name, const char* reason) {
        auto l = sv::Json::object();
        l.set("lever", sv::Json(name));
        l.set("reason", sv::Json(reason));
        serve_only.push(std::move(l));
    };
    lever("bind/port/api_key", "strix-serve shell options (before --): listener and authentication only, no effect on tokens");
    lever("http_slots", options.slots > 1U || options.prefix_cache_mb != 0U
                            ? "requests share the packed slot cohort"
                            : "one shared session owner serializes generation requests");

    auto out = sv::Json::object();
    out.set("family", sv::Json(kFamily));
    out.set("architecture", sv::Json(kArchitecture));
    out.set("values", std::move(values));
    out.set("request", std::move(request));
    out.set("serve_only", std::move(serve_only));
    const auto topology = options.pair_cut ? profile::Topology::pair : profile::Topology::one_node;
    profile::Regime regime{profile::Device::unknown, topology, ctx};
    regime.tensor_split = options.tensor_pair;
    regime.slots = options.slots;
    const auto resolved = profile::resolve(regime, options.profile);
    out.set("profile", sv::parse_json(resolved->resolution.json()));
    // Present only when a tier cell is declined by the serving shape (absent: the incumbent document, byte for byte).
    auto declines = sv::Json::array();
    if (const auto declined = profile::pf_mha_slot_decline(*resolved); !declined.empty()) {
        auto decline = sv::Json::object();
        decline.set("lever", sv::Json("pf_mha"));
        decline.set("reason", sv::Json(declined));
        declines.push(std::move(decline));
    }
    // The decode route the native rank resolves for a whole-model request (one node or a TP rank): the same decision.
    const auto decode = served_decode(options, pack);
    const auto& decision = decode.speculation;
    auto speculation = sv::Json::object();
    speculation.set("enabled", sv::Json(decision.enabled));
    speculation.set("source", sv::Json(std::string(decision.source)));
    speculation.set("exact", sv::Json(true));
    const bool price = decode.wide_cohort && decision.enabled && (!options.mixed_rounds.requested ||
        (options.mixed_rounds.price_rows && resolved->resolution.profile != ::strix::profile::Name::standard));
    speculation.set("shared_row_cost", sv::Json(price));
    speculation.set("verify_round_rows", sv::Json(std::uint64_t{decode.verify_rows}));
    const auto block_policy = options.block_drafter_policy_enabled
        ? ::strix::hy4::BlockDrafterPolicy{*options.block_drafter_policy_enabled, options.block_drafter_policy_sidecar}
        : ::strix::hy4::block_drafter_policy(options.model_id);
    const auto block = ::strix::hy4::resolve_block_drafter(
        options.pair_cut != 0U || !decode.drafts_here ? "off" : options.dfly, options.gguf, decision.enabled,
        block_policy);
    speculation.set("mtp", sv::Json(decode.mtp));
    speculation.set("lookup", sv::Json(decision.enabled && draft_data::lookup));
    if (hipbind::rows::suffix_tail_enabled()) speculation.set("suffix_tail", sv::Json(true));
    if (hipbind::rows::miss_budget_enabled()) speculation.set("miss_budget", sv::Json(true));
    speculation.set("block_source", sv::Json(std::string(::strix::spec::drafter_source_name(block.source))));
    if (options.slots > 1U && block.enabled()) {
        speculation.set("block_max_live", sv::Json(std::uint64_t{1}));
        auto decline = sv::Json::object();
        decline.set("lever", sv::Json("dfly"));
        decline.set("regime", sv::Json("decode with more than one active lane"));
        decline.set("effective", sv::Json("off"));
        decline.set("reason", sv::Json(dfly_live_decline));
        declines.push(std::move(decline));
    }
    if (declines.size()) out.set("profile_declines", std::move(declines));
    out.set("kv", sv::parse_json(options.kv.json()));
    if (options.tensor_pair) {
        // Rank 0 drafts in joint TP2 (one-node next-token block, DFly2, lookup); both ranks run every verify pass.
        // With --cluster-group (dual-role TP2 <-> DP2), BOTH ranks load full drafters so split C=2 runs full TURBO + DFly2.
        if (!options.cluster_group.empty()) {
            speculation.set("drafter_rank", sv::Json("both"));
            speculation.set("whole_drafter_required", sv::Json(decision.enabled));
        } else {
            speculation.set("drafter_rank", sv::Json(std::uint64_t{0}));
        }
        speculation.set("mtp_resident", sv::Json(decode.load_mtp()));
        speculation.set("sampled_drafts", sv::Json(false));
        speculation.set("tp_switch", entry(sv::Json(options.tp_speculation),
                                           options.tp_speculation ? "builtin" : "env STRIX_HY4_TP_SERVE_SPEC"));
    }
    out.set("speculation", std::move(speculation));
#ifdef STRIX_HY4_SERVE_HIP
    out.set("device", sv::Json("hip (host inspection)"));
#elif defined(STRIX_HY4_SERVE_CUDA)
    out.set("device", sv::Json("cuda (host inspection)"));
#else
    out.set("device", sv::Json("host inspection only"));
#endif
    return out;
}

sv::CohortConfig layer_pair_schedule(sv::PrefillGroupPolicy grouping, bool burst, std::uint32_t prompt_slice) {
    sv::CohortConfig schedule;
    schedule.prompt_slice = prompt_slice;
    schedule.prompt_share = 0;
    schedule.prompt_group = grouping;
    schedule.burst_admission = burst;
    schedule.forward_prompts = true;
    schedule.context_draft = false;
    schedule.max_draft = 0;
    schedule.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
    return schedule;
}

void bind_api(sv::ApiConfig& config, const Options& options, const PackFacts& pack,
              std::shared_ptr<sv::ApiMediaAdapter> vision_adapter, std::string vision_arithmetic,
              std::function<void(std::uint64_t)> vision_on_epoch) {
    const bool has_vision = static_cast<bool>(vision_adapter);
    if (has_vision) {
        config.vision.adapters = {std::move(vision_adapter)};
        config.vision.media.fetch = sv::media::fetch_policy_from_env();
        config.vision.on_epoch = vision_on_epoch ? std::move(vision_on_epoch) : [](std::uint64_t) {};
    }
    config.capabilities_extra = [kv = sv::parse_json(options.kv.json()), has_vision,
                                 vision_arithmetic = std::move(vision_arithmetic)](sv::Json& out) {
        out.set("kv", kv);
        if (has_vision) {
            auto v = sv::Json::object();
            v.set("enabled", sv::Json(true));
            if (!vision_arithmetic.empty()) v.set("arithmetic", sv::Json(vision_arithmetic));
            out.set("vision", std::move(v));
        }
    };
    config.model_id = options.model_id;
    config.default_max_tokens = options.max_tokens;
    config.default_thinking = true;  // the generation prompt opens the reasoning block (effort high)
    config.thinking_off_efforts = thinking_off(pack.dialect);
    config.sampling_policy = "reject";
    const auto dialect = pack.dialect;
    config.chat_renderer = [dialect](const sv::ChatTemplateInput& in) { return sv::render_hy4_chat(in, dialect); };
    config.output_parser = [dialect](const std::string& text, bool thinking, const sv::Json& tools) {
        return sv::parse_hy4_output(text, thinking, tools, dialect);
    };
    config.tool_call_marker = sv::hy4_tool_marker;
    config.reasoning_end_marker = dialect.reasoning_end();
    config.stop_tokens.assign(sv::hy4_stop_tokens.begin(), sv::hy4_stop_tokens.end());
}

const char* usage() {
    return "hy4_flash family options (strix-serve --model hy4_flash -- OPTIONS):\n"
           "  --gguf PATH               first part of the Hy4-flash pack (tokenizer, chat template, weights)\n"
           "  --vision PATH             image tower (checkpoint dir, safetensors shard, or GGUF mmproj; one node)\n"
           "  --ctx N                   context cap (default: model default_context, else the pack's context_length)\n"
           "  --max-tokens N            default reply cap (default 4096)\n"
           "  --model-id NAME           model id reported by the API (default hy4-flash)\n"
           "  --profile exact|fast|turbo  execution tier (none: the FAST preset; exact: the reference)\n"
           "  --baseline                use exact when no execution tier is given\n"
           "  --kv native|bf16          use the native BF16 latent KV cache\n"
           "  --prompt-rows N --head-q8 0|1  explicit profile overrides\n"
           "  --no-mtp                  plain decode instead of the exact speculative default (also STRIX_MTP=0)\n"
           "  --dfly FILE|beside|off    override automatic DFly2 discovery beside the pack\n"
           "  --slots N                 concurrent requests on one forward (default 1, DFly2 with one active lane)\n"
           "  STRIX_HY4_LANE_SPEC=1     up to 64 slots with shared MTP and verify rows (one node and layer pair)\n"
           "  --prompt-u32 FILE         run one greedy request using this server's route and exit\n"
           "  --pair-cut L --rank 0|1   layer pair with 2..8 slots (up to 64 with STRIX_HY4_LANE_SPEC=1) and exact head:\n"
           "                            verify-row prefill, or prompt windows under --profile fast|turbo with --prompt-rows N\n"
           "  --tp2 --rank 0|1          tensor pair with one slot: exact speculative decode, drafters on rank 0\n"
           "                            (--profile, --prompt-rows, --head-q8 and --dfly as on one node;\n"
           "                            --prefill-route auto|one|stages|ring, also STRIX_HY4_TP_PREFILL_ROUTE;\n"
           "                            STRIX_HY4_TP_SERVE_SPEC=0 decodes plain;\n"
           "                            STRIX_HY4_TP_DEVICE_EXCHANGE=1 enables usb4gpu DeviceExchange A/B;\n"
           "                            --cluster-group NAME [--cluster-leader-url URL] enables detachable dual-role\n"
           "                            C=1 (TP2) <-> C=2 (DP2, 0 B wire, 0 weight reload, full drafters on both ranks))\n"
           "  --transport usb4auto|usb4gpu|tcp --peer HOST --pair-port N\n"
           "  --prefix-cache-mb N [--sessions]  lane retention budget (one node and layer pair)\n"
           "  --print-effective-config  print the effective values and the serve-only levers, then exit\n";
}

sv::Json placement_config(const model_description::ModelDescription& model, const md::Query& query) {
    return resolve_pair_placement(model, query).json(md::parse_policy(model), query);
}

void install_session_service(sv::ServiceFactories& factories) {
#ifdef STRIX_HY4_SERVE_HIP
    install_session_service(factories, load_hip_service);
#elif defined(STRIX_HY4_SERVE_CUDA)
    install_session_service(factories, load_cuda_service);
#else
    install_session_service(factories, {});
#endif
}

void install_session_service(sv::ServiceFactories& factories, SessionAssetLoader loader) {
    auto f = binding.factory([](const sv::ServiceSelection& s, Prepared& p) {
        p.options = parse_options(s.arguments);
        if (!p.options.model_id_given && !s.model.name.empty()) p.options.model_id = s.model.name;
        p.options.default_context = model_description::default_context(s.description);
        if (!p.options.ctx_given && p.options.default_context) p.options.ctx = *p.options.default_context;
        const auto bp = ::strix::hy4::block_drafter_policy(
            s.description, !s.model.name.empty() ? std::string_view(s.model.name) : std::string_view(s.model.id));
        p.options.block_drafter_policy_enabled = bp.block;
        p.options.block_drafter_policy_sidecar = bp.block_sidecar;
        p.pack = read_pack_facts(p.options);
    }, usage, [](const Prepared& p) { return effective_config(p.options, p.pack); });
    f.create = [loader = std::move(loader)](const sv::ServiceSelection& s) -> std::unique_ptr<sv::SessionService> {
        const auto& p = binding.prepared(s);
        if (p.options.gguf.empty()) throw std::invalid_argument("hy4_flash serve requires --gguf PATH");
        if (!loader) throw std::runtime_error("hy4_flash device binding requires a build with STRIX_FAMILY_HY4=ON or STRIX_ENABLE_CUDA_HY4=ON");
        md::Query q;
        q.phase = md::Phase::decode;
        if (p.options.tensor_pair) {
            q.devices = 2U;
            q.rank_executor = true;
            q.placement = md::Form::tensor;
            (void)resolve_pair_placement(s.description, q);
        } else {
            md::admit(resolve_pair_placement(s.description, q), md::Executor::engine);
        }
        session::kv_precision::emit_receipt(p.options.kv);
        auto assets = loader(p.options, p.pack);
        if (assets.pair) return std::move(assets.pair);
        if ((!assets.engine && !assets.cohort) || !assets.tokenizer)
            throw std::logic_error("incomplete Hy4 serve assets");
        if (assets.cohort) return std::make_unique<CohortService>(p, std::move(assets));
        auto service = std::make_unique<sv::SerialSessionService>(api_config(p, assets), std::move(assets.tokenizer),
                                                                  std::move(assets.engine));
        if (!p.options.prompt_u32.empty())
            std::cout << service->generate_tokens(p.options.prompt_u32, p.options.max_tokens,
                                                  sv::hy4_stop_tokens).dump() << '\n';
        return service;
    };
    factories.install(kFamily, std::move(f));
    register_family();  // a program serving hy4_flash admits its packs
}

void register_family() {
    const auto& map = weight::tensor_map::hy4_flash_map();
    const auto resolve = [&map](const gguf::FileInfo& info) {
        weight::tensor_map::Model model;
        std::string error;
        if (!map.model(info, model, error)) throw std::invalid_argument("hy4_flash: " + error);
        return model;
    };
    ModelFamily family;
    family.name = kFamily;
    family.architectures = {std::string(map.architecture)};
    family.validate = [resolve](const gguf::FileInfo& info) { (void)resolve(info); };
    family.describe = [resolve](const gguf::FileInfo& info) {
        using weight::tensor_map::Sym;
        const auto m = resolve(info);
        const auto v = [&m](Sym s) { return std::to_string(m.value[static_cast<std::size_t>(s)]); };
        return std::string(kFamily) + ": " + std::to_string(m.blocks) + " blocks, hidden " + v(Sym::hidden) + ", " + v(Sym::experts) +
               " experts, vocab " + v(Sym::vocab) + ", " + std::to_string(info.tensors.size()) + " tensors in this part";
    };
    family.reader_limits = [&map] {
        gguf::Limits limits;
        limits.max_retained_array_elements = map.retained_array_elements;
        return limits;
    };
    if (!model_family_registered(kFamily)) register_model_family(std::move(family));
}

}  // namespace strix::hy4::serve
