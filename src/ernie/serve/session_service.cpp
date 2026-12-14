#include "ernie/serve/session_service.hpp"

#include "strix/serve/serial_session_owner.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <utility>

namespace strix::ernie::serve_engine {
namespace {

sv::Json entry(sv::Json value, const char* from) {
    auto e = sv::Json::object();
    e.set("value", std::move(value));
    e.set("origin", sv::Json(std::string(from)));
    return e;
}

struct Prepared final : sv::ServicePreparation {
    Options options;
};

const Prepared& prepared(const sv::ServiceSelection& selection) {
    const auto p = std::dynamic_pointer_cast<const Prepared>(selection.preparation);
    if (!p) throw std::invalid_argument("ernie service has not passed validation");
    return *p;
}

// Replica router admission (serve::bind_worker_execution_identity): the checkpoint content (persistent digest cache, a
// warm start reads metadata only), the resolved profile and every value of this route that changes tokens.
void bind_router_identity(sv::ApiConfig& config, const Options& options) {
    if (std::error_code missing; options.pair.model.empty() || !std::filesystem::exists(options.pair.model, missing)) return;
    auto values = sv::Json::object();
    values.set("product_profile", sv::parse_json(pair::profile_json(options.pair)));
    values.set("kv", sv::parse_json(options.kv.json()));
    values.set("world", sv::Json(std::uint64_t{options.world}));
    values.set("pair_decode_batch", sv::Json(options.pair_decode_batch));
    values.set("pair_decode_shape", sv::Json(options.pair_decode_shape));
    values.set("lane_speculation", sv::Json(options.lane_speculation));
    const auto text = values.dump();
    sv::bind_worker_execution_identity(config.deployment, "ernie",
        model_content_identity_hex(pack_content_identity(options.pair.model)),
        profile::name(options.pair.product.profile),
        "cfg=" + model_content_identity_hex(sha256_bytes_fast(std::as_bytes(std::span(text)))));
}

// A follower never generates: its queue owner exists only because the shell's runtime needs one.
class FollowerEngine final : public sv::GenerationEngine {
public:
    sv::GenerationStats generate(sv::GenerationJob&) override { throw std::logic_error("ernie follower does not generate"); }
    std::uint64_t context_tokens() const override { return pair::kContextLimit; }
};

class LeaderService final : public sv::SessionService {
    LeaderAssets assets_;
    CohortOwner owner_;
    sv::ApiService api_;
    std::optional<int> startup_;

    static sv::ApiConfig api_config(const Options& options, const LeaderAssets& assets, const sv::CohortSession& session) {
        sv::ApiConfig config;
        bind_api(config, options, assets.tokenizer);
        if (assets.rot_lut) {
            config.capabilities_extra = [extra = std::move(config.capabilities_extra), rot_lut = *assets.rot_lut](sv::Json& out) {
                if (extra) extra(out);
                out.set("rot_lut", rot_lut);
            };
        }
        session.configure_api(config);
        config.sessions_enabled = static_cast<bool>(assets.turn);
        bind_router_identity(config, options);
        return config;
    }
public:
    LeaderService(const Options& options, LeaderAssets assets)
        : assets_(std::move(assets)), owner_(assets_),
          api_(api_config(options, assets_, owner_.session()), assets_.tokenizer, owner_.queue(),
               assets_.backend->max_positions(), assets_.backend->supports_final_logits()) {
        if (!options.prompt_u32.empty()) {
            const auto config = api_config(options, assets_, owner_.session());
            std::cout << sv::run_token_cli(runtime(), owner_.queue(), options.prompt_u32, options.max_tokens,
                                          config.stop_tokens).dump() << '\n';
            startup_ = 0;
        } else if (options.session_cli) {
            const auto result = sv::run_cohort_cli(owner_.session(), owner_.queue(), *options.session_cli,
                [this](const std::string& id) {
                    sv::GenerationJob job;
                    job.session_id = id;
                    return assets_.turn ? assets_.turn(job) : nullptr;
                });
            const bool control = !options.session_cli->control_output.empty();
            const bool equal = result.suffix_matches_after_restore(pair::kPoolRows);
            const char* verdict = !control ? "NO-REFERENCE" : !result.restored ? "MISS" : equal ? "EQUAL" : "DIFFER";
            std::printf("ernie session restored %llu rows, suffix ids %s\n",
                        static_cast<unsigned long long>(result.restored), verdict);
            startup_ = !control || equal ? 0 : 1;
        }
    }
    std::optional<int> startup() override { return startup_; }
    sv::SessionRuntime& runtime() override { return owner_.session().runtime(); }
    void handle(const sv::HttpRequest& r, sv::HttpResponseWriter& w) override {
        // The provider latches a broken pair. Set the API state before handling each request, including concurrent
        // health probes, so /health returns 503 as soon as the pair has failed.
        if (assets_.healthy && !assets_.healthy()) api_.set_state("failed");
        api_.handle(r, w);
    }
};

class FollowerService final : public sv::SessionService {
    SessionAssets assets_;
    FollowerEngine engine_;
    sv::GenerationQueue queue_;
    sv::SerialSessionOwner owner_;
public:
    explicit FollowerService(SessionAssets assets) : assets_(std::move(assets)), owner_(queue_, engine_) {}
    sv::ServiceRole role() const noexcept override { return sv::ServiceRole::follower; }
    int follow() override { return assets_.follow(); }
    sv::SessionRuntime& runtime() override { return owner_.runtime(); }
    void handle(const sv::HttpRequest&, sv::HttpResponseWriter&) override { throw std::logic_error("ernie follower serves no HTTP"); }
};

}  // namespace

sv::CohortSessionHooks CohortOwner::hooks(LeaderAssets& assets) {
    sv::CohortSessionHooks h;
    h.retention = assets.retention;
    h.turn = assets.turn;
    h.arrival_gather = assets.arrival_gather;
    h.validate = [](const sv::GenerationJob& job) {
        if (job.prompt.empty()) throw std::invalid_argument("ERNIE: empty prompt");
        if (std::ranges::any_of(job.prompt, [](std::uint32_t id) { return id >= draft_data::dims::vocab; }))
            throw std::invalid_argument("ERNIE: prompt token outside the vocabulary");
        if (job.copy_rows) throw std::invalid_argument("ERNIE serving does not support copy_rows");
        if (job.window_rows) throw std::invalid_argument("ERNIE serving does not support window_rows");
    };
    h.prepare = [](const sv::GenerationJob&, sv::CohortRequest& request) {
        request.sampler_options.acceptance = SampledAcceptance::coupled;
    };
    h.finalize_scores = [ids_only = assets.greedy_id_only](sv::CohortOutput output, auto& traits) {
        traits = {output == sv::CohortOutput::sampled ? 2U :
                  output == sv::CohortOutput::greedy && ids_only ? 0U : 1U};
    };
    if (assets.abort)
        h.finished = [abort = assets.abort](const sv::GenerationJob&, const sv::CohortResult& result) {
            if (result.finish == "error") abort();
        };
    return h;
}

CohortOwner::CohortOwner(LeaderAssets& assets)
    : session_(queue_, *assets.backend, assets.config, hooks(assets)) {}

Options parse_options(std::span<const std::string> arguments) {
    Options o;
    session::kv_precision::Request kv_request;
    o.mixed_rounds = sv::resolve_served_mixed_rounds("STRIX_ERNIE_LANE_SPEC", "STRIX_ERNIE_ROUND_PROPOSER");
    o.lane_speculation = o.mixed_rounds.enabled;
    std::vector<std::string> args(arguments.begin(), arguments.end());
    pair::resolve_profile(args, o.pair);
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (pair::take_pair_option(args, i, o.pair)) continue;
        const auto& a = args[i];
        const auto value = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw std::invalid_argument(a + " needs a value");
            return args[++i];
        };
        if (session::kv_precision::take(a, value, kv_request)) continue;
        if (a == "--world" || a == "--session-cache-mb") {
            const auto& text = value();
            std::uint32_t n = 0;
            const auto* end = text.data() + text.size();
            const auto [ptr, ec] = std::from_chars(text.data(), end, n);
            if (a == "--session-cache-mb") {
                if (ec != std::errc{} || ptr != end) throw std::invalid_argument(a + " needs a nonnegative integer");
                o.session_cache_mb = n;
            } else {
                if (ec != std::errc{} || ptr != end || n == 0U || n > 2U)
                    throw std::invalid_argument(a + " needs an integer in 1..2");
                o.world = n;
            }
        } else if (a == "--prefix-cache") {
            const auto& mode = value();
            if (mode != "on" && mode != "off") throw std::invalid_argument("--prefix-cache needs on or off");
            o.prefix_reuse = mode == "on";
            o.prefix_reuse_given = true;
        } else if (a == "--pair-decode-batch") {
            const auto& mode = value();
            if (mode != "on" && mode != "off") throw std::invalid_argument(a + " needs on or off");
            o.pair_decode_batch = mode == "on";
            o.pair_decode_batch_given = true;
        } else if (a == "--pair-decode-shape") {
            const auto& mode = value();
            if (mode != "grouped" && mode != "rotated" && mode != "auto")
                throw std::invalid_argument(a + " needs grouped, rotated or auto");
            o.pair_decode_shape = mode;
        } else if (a == "--pair-layout") {
            const auto& mode = value();
            if (mode != "layer-cut" && mode != "tensor" && mode != "auto")
                throw std::invalid_argument(a + " needs layer-cut, tensor or auto");
            o.pair_layout = mode;
        } else if (a == "--tp" || a == "--layer-cut") {
            o.pair_layout = a == "--tp" ? "tensor" : "layer-cut";
        } else if (a == "--session-prompt" || a == "--session-suffix" || a == "--session-save" ||
                   a == "--session-load" || a == "--session-output" || a == "--session-control-output") {
            if (!o.session_cli) o.session_cli.emplace();
            auto& cli = *o.session_cli;
            const auto& path = value();
            if (path.empty()) throw std::invalid_argument(a + " needs a path");
            if (a == "--session-prompt") cli.prompt = path;
            else if (a == "--session-suffix") cli.suffix = path;
            else if (a == "--session-save") cli.save = path;
            else if (a == "--session-load") cli.load = path;
            else if (a == "--session-output") cli.output = path;
            else cli.control_output = path;
        } else if (a == "--prompt-u32") {
            o.prompt_u32 = value();
            if (o.prompt_u32.empty()) throw std::invalid_argument("--prompt-u32 needs a path");
        } else if (a == "--tokenizer") o.tokenizer = value();
        else if (a == "--max-tokens" || a == "--slots") {
            const auto& text = value();
            std::uint32_t n = 0;
            const auto* end = text.data() + text.size();
            const auto [ptr, ec] = std::from_chars(text.data(), end, n);
            if (text.empty() || ec != std::errc{} || ptr != end || n == 0U)
                throw std::invalid_argument(a + " needs a positive integer, got '" + text + "'");
            if (a == "--slots") {
                const auto max_slots = o.lane_speculation ? pair::kServeSlots : kCohortSlots;
                if (n > max_slots) throw std::invalid_argument("--slots must be 1.." + std::to_string(max_slots));
                o.slots = n;
                o.slots_given = true;
            } else {
                o.max_tokens = n;
                o.max_tokens_given = true;
            }
        } else if (a == "--model-id") {
            o.model_id = value();
            if (o.model_id.empty()) throw std::invalid_argument("--model-id must not be empty");
        } else if (a == "--print-effective-config") o.print_effective_config = true;
        else if (a == "--help" || a == "-h") o.help = true;
        else throw std::invalid_argument("unknown ernie option: " + a + " (see --help)");
    }
    // Automatic lanes: the default resident row budget at any --ctx (auto_slots); the explicit tensor layout serves one.
    if (!o.slots_given) o.slots = o.pair_layout == "tensor" && o.world == 2U ? 1U : auto_slots(o.pair.context);
    if (o.mixed_rounds.requested && (o.slots < 2U || o.pair.draft_depth == 0U || pair::draft_mode(o.pair) == "off"))
        o.lane_speculation = false;
    // Packed pair rounds are the default wherever they apply (the layer pair with two or more slots); both ranks
    // resolve the same plan from the same options and agree it in the cohort hello (pair::agree_cohort).
    if (!o.pair_decode_batch_given) o.pair_decode_batch = o.world == 2U && o.slots >= 2U;
    if (o.pair_decode_batch && (o.world != 2U || o.slots < 2U))
        throw std::invalid_argument("--pair-decode-batch on needs --world 2 and at least two slots");
    if (o.pair_decode_shape != "grouped" && !o.pair_decode_batch)
        throw std::invalid_argument("--pair-decode-shape rotated|auto needs --pair-decode-batch on");
    if (o.world == 1U) {
        if (o.pair.rank == 1U) throw std::invalid_argument("--world 1 needs rank 0");
        o.pair.rank = 0U;
    }
    if (o.world != 1U && (o.session_cache_mb != 0U || o.session_cli))
        throw std::invalid_argument("--session-cache-mb and the session CLI need --world 1");
    pair::resolve_prefill_iu4(o.pair);
    // The served layout. An explicit tensor request that the launch cannot serve is an error; auto keeps the layer pair.
    {
        const char* const refusal = tensor_pair_refusal(o);
        if (o.pair_layout == "tensor" && refusal != nullptr)
            throw std::invalid_argument(std::string("--pair-layout tensor ") + refusal);
        o.tensor_pair = o.pair_layout != "layer-cut" && refusal == nullptr;
    }
    // One node with resident reuse or named sessions keeps exact KV rows: a prefill tile a tier column admitted as
    // provisional is declined there by name (an explicit tile request keeps its incumbent effect: reuse is reported off).
    if (o.world == 1U && (o.prefix_reuse || o.session_cache_mb != 0U || o.session_cli))
        (void)pair::decline_provisional_prefill(
            o.pair, "exact KV retention on one node (--prefix-cache / --session-cache-mb) keeps the incumbent prefill rows",
            std::cerr);
    if (o.session_cache_mb != 0U && o.pair.approximate_prefill())
        throw std::invalid_argument("--session-cache-mb requires exact KV rows");
    if (o.session_cli) {
        if (!o.prompt_u32.empty()) throw std::invalid_argument("--prompt-u32 conflicts with the named-session CLI");
        const auto& cli = *o.session_cli;
        if (o.session_cache_mb == 0U || cli.prompt.empty() == cli.load.empty())
            throw std::invalid_argument("session CLI needs --session-cache-mb and exactly one of --session-prompt or --session-load");
        o.session_cli->generate = o.max_tokens;
        o.session_cli->suffix_generate = o.max_tokens;
    }
    namespace kvf = session::kv_forms;
    o.kv = kvf::resolve(kvf::Engine::ernie, kvf::Backend::hip, o.pair.product.profile, kv_request);
    // draft_lanes last: it reads the final decoded_tile (one node with exact KV retention may have declined it above).
    o.draft_lanes = resolve_draft_lanes(o, std::cerr);
    return o;
}

bool resolve_draft_lanes(const Options& o, std::ostream& declines) {
    const auto mode = pair::draft_mode(o.pair);
    if (!o.lane_speculation || o.slots < 2U || o.pair.draft_depth == 0U ||
        (mode != "auto" && mode != dspark_declaration.id) || !envcfg::flag("STRIX_ERNIE_DSPARK_LANES", true))
        return false;
    if (o.pair.decoded_tile) {
        // Launches of more than 16 rows take the decoded tile: a lane's proposals would leave its one-lane bits.
        (void)profile::record_decline({"STRIX_ERNIE_DSPARK_LANES", "1", "0", profile::DeclineOrigin::backend,
                                       profile::decline_regime("decode", o.pair.context, o.slots),
                                       "decoded-tile-changes-lane-pass-rows"}, declines);
        return false;
    }
    return true;
}

const char* tensor_pair_refusal(const Options& o) {
    if (o.world != 2U) return "needs --world 2";
    if (o.slots != 1U) return "serves one lane (--slots 1)";
    if (o.lane_speculation) return "does not run grouped lane speculation";
    if (!o.pair.expert_pack.empty()) return "does not read an expert pack";
    if (o.pair.prefill_iu4.any()) return "does not run the integer prefill tiles";
    if (o.pair.decoded_tile) return "runs the checkpoint-order rows (no --decoded-tile)";
    if (o.pair.window_given || !o.pair.window_costs.empty()) return "has no layer pipeline windows";
    return nullptr;
}

std::string tokenizer_path(const Options& options) {
    if (!options.tokenizer.empty()) return options.tokenizer;
    return options.pair.model + "/tokenizer.json";
}

session::Identity local_state_identity(const Options& options, std::string_view rot_lut_tag) {
    const auto& settings = options.pair;
    // Process-local residency never crosses a reload. Persisted turns must
    // distinguish changed content even when the asset paths are unchanged.
    auto model = settings.model;
    if (options.session_cache_mb != 0U) {
        model = model_content_identity_hex(pack_content_identity(settings.model));
        if (!settings.expert_pack.empty())
            model += "|experts=" + model_content_identity_hex(pack_content_identity(settings.expert_pack));
        if (!options.tokenizer.empty())
            model += "|tokenizer=" + model_content_identity_hex(sha256_file_content(options.tokenizer));
    }
    const auto arithmetic = std::string(profile::name(settings.product.profile)) + "|" + pair::kIndexPolicy + "|" +
                            std::to_string(pair::pair_arithmetic(settings, rot_lut_tag));
    return {std::move(model), arithmetic,
            "ernie-kv-v2-local|" + std::to_string(settings.context) + "|" + options.kv.json(), 1U};
}

PrefixCacheStatus prefix_cache_status(const Options& options) {
    if (!options.prefix_reuse) return {false, false, "off (--prefix-cache off)"};
    if (options.world == 2U && options.tensor_pair)
        return {false, true, "off (tensor layout): the tensor-parallel pair restarts its attention caches for every request"};
    if (options.pair.approximate_prefill())
        return {false, true, "off (approximate prefill): reuse needs exact KV rows"};
    if (options.world == 2U) return {true, false, "on (layer pair: both ranks keep each lane's rows, resumed in step)"};
    return {true, false, "on"};
}

std::string prefix_cache_notice(const Options& options) {
    const auto status = prefix_cache_status(options);
    if (!status.ignored) return {};
    std::string line = options.prefix_reuse_given ? "ernie: warning: --prefix-cache on has no effect: prefix_cache "
                                                  : "ernie: prefix_cache ";
    return line + status.reason;
}

sv::Json prefix_cache_capability(const Options& options) {
    const auto status = prefix_cache_status(options);
    auto cache = sv::Json::object();
    cache.set("active", sv::Json(status.active));
    cache.set("reason", sv::Json(std::string(status.reason)));
    return cache;
}

sv::Json rot_lut_status(const Options& options, const std::string& pack, const rot_lut_family::Binding* bound) {
    auto out = sv::Json::object();
    out.set("tag", sv::Json());  // no identity until a pack index or a verified binding supplies it
    out.set("switch", sv::Json(std::string(::strix::weight::rot_lut::family::kPackEnv)));
    out.set("requested", sv::Json(!pack.empty()));
    const auto state = [&](const char* status, std::string reason) {
        out.set("status", sv::Json(status));
        out.set("reason", sv::Json(std::move(reason)));
    };
    if (pack.empty()) {
        state("off", "no pack requested: the incumbent weights");
        return out;
    }
    out.set("pack", sv::Json(pack));
    ::strix::weight::LowbitPack index;
    ::strix::weight::rot_lut::PackSummary summary;
    bool head = false;
    if (bound != nullptr) {
        summary = bound->summary;
        head = bound->consumes(rot_lut_family::Stage::head);
    } else {
        if (const auto status = ::strix::weight::LowbitPack::inspect(pack, index); !status) {
            state("refused", status.detail);
            return out;
        }
        if (const auto status = ::strix::weight::rot_lut::summarise(index, summary); !status) {
            state("refused", status.detail);
            return out;
        }
        const auto schema = checkpoint_schema_inventory();
        for (const auto& matrix : index.entries())
            if (rot_lut_stage(schema, matrix.tensor) == rot_lut_family::Stage::head) head = true;
    }
    out.set("tag", sv::Json(summary.tag));
    out.set("verified", sv::Json(bound != nullptr));
    out.set("first_gate", sv::Json(std::string(summary.first_gate)));
    const auto tier = options.pair.product.profile;
    if (const auto refusal = rot_lut_family::tier_refusal(summary.first_gate, summary.tag, tier, false); !refusal.empty()) {
        state("refused", refusal);
    } else if (options.world == 2U && options.tensor_pair) {
        state("declined", "the tensor-parallel pair has no rot-lut stage form: every stage stays on the incumbent weights");
    } else if (!head) {
        state("declined", "the pack has no head entry; dense and moe have no rot-lut stage form");
    } else {
        // The head form only: the rank that owns the whole head evaluates the vocabulary projection from the pack.
        state(bound != nullptr ? "bound" : "pending-load",
              bound != nullptr ? "verified head pack agreed between ranks" : "index inspected; checkpoint and payload verification pending load");
        out.set("stage", sv::Json("head"));
        out.set("bound_rank", sv::Json(std::uint64_t{options.world == 1U ? 0U : 1U}));
    }
    return out;
}

sv::Json effective_config(const Options& options) {
    auto values = sv::Json::object();
    values.set("world", sv::Json(std::uint64_t{options.world}));
    values.set("session_cache_mb", sv::Json(std::uint64_t{options.session_cache_mb}));
    const auto prefix_cache = prefix_cache_status(options);
    values.set("prefix_cache", sv::Json(prefix_cache.active));
    values.set("prefix_cache_reason", sv::Json(std::string(prefix_cache.reason)));
    values.set("prefix_cache_requested", entry(sv::Json(options.prefix_reuse), options.prefix_reuse_given ? "cli" : "builtin"));
    values.set("prefill_program", sv::Json(std::to_string(pair::prompt_program(options.pair))));
    // The prefill arithmetic this route runs (after any decline of a provisional cell; the product profile lists those).
    values.set("decoded_tile", sv::Json(options.pair.decoded_tile));
    values.set("prompt_e4m3_f16", sv::Json(options.pair.prompt_e4m3_f16));
    values.set("index_bf16", sv::Json(options.pair.decoded_tile && options.pair.index_bf16));
    // A bound rot-lut pack changes every logit of the head: the route's status is part of the effective config.
    values.set("rot_lut", rot_lut_status(options, ::strix::weight::rot_lut::family::pack_from_environment()));
    if (options.pair.prefill_iu4.any()) {
        values.set("prefill_iu4_layers", entry(sv::Json(std::uint64_t{options.pair.prefill_iu4.gate_up}), "env"));
        values.set("prefill_iu4_down_layers", entry(sv::Json(std::uint64_t{options.pair.prefill_iu4.down}), "env"));
    }
    values.set("rank", entry(options.pair.rank > 1U ? sv::Json() : sv::Json(std::uint64_t{options.pair.rank}),
                             options.pair.rank > 1U ? "unset" : "cli"));
    values.set("model", entry(options.pair.model.empty() ? sv::Json() : sv::Json(options.pair.model),
                              options.pair.model.empty() ? "unset" : "cli"));
    values.set("port", entry(sv::Json(std::uint64_t{options.pair.port}), options.pair.port == pair::kDefaultPort ? "builtin" : "cli"));
    values.set("ctx", entry(sv::Json(std::uint64_t{options.pair.context}), options.pair.context_given ? "cli" : "builtin"));
    values.set("prefill_window", entry(sv::Json(std::uint64_t{options.pair.window}),
                                       options.pair.window_given ? "cli" : "builtin"));
    const auto draft = pair::draft_decision(options.pair, envcfg::lookup_unrecorded(session::speculation_environment));
    values.set("draft", entry(sv::Json(draft.enabled ? options.pair.draft : "off"),
                              draft.enabled ? (options.pair.draft_given ? "cli" : "model") : draft.source.data()));
    values.set("http_slots", entry(sv::Json(std::uint64_t{options.slots}), options.slots_given ? "cli" : "builtin"));
    values.set("http_slots_rule", sv::Json(std::string(options.slots_given ? "--slots" :
        options.pair_layout == "tensor" && options.world == 2U ? "tensor layout: one lane" : "resident row budget / ctx, 1..8")));
    values.set("pair_decode_batch", sv::Json(options.pair_decode_batch));
    values.set("pair_decode_shape", sv::Json(options.pair_decode_shape));
    values.set("pair_layout", entry(sv::Json(std::string(options.world == 1U ? "one-node" : options.tensor_pair ? "tensor" : "layer-cut")),
                                    options.pair_layout == "layer-cut" ? "builtin" : options.pair_layout == "auto" ? "auto" : "cli"));
    values.set("max_tokens", entry(sv::Json(std::uint64_t{options.max_tokens}), options.max_tokens_given ? "cli" : "builtin"));
    values.set("tokenizer", entry(sv::Json(tokenizer_path(options)), options.tokenizer.empty() ? "model dir" : "cli"));

    values.set("profile", entry(sv::Json(std::string(profile::name(options.pair.product.profile))), "resolved"));
    values.set("expert_pack", entry(sv::Json(options.pair.expert_pack),
                                    options.pair.expert_pack.empty() ? "checkpoint" : "cli"));

    auto limits = sv::Json::object();
    limits.set("context_positions", sv::Json(std::uint64_t{options.pair.context}));
    limits.set("reason", sv::Json("--ctx (default " + std::to_string(pair::kContextLimit) + ", model maximum " +
                                  std::to_string(pair::kContextMax) + "): both ranks size their attention caches by it at "
                                  "load; a prompt of this many tokens or more is refused as context"));
    limits.set("rows_per_window", sv::Json(std::uint64_t{pair::kMaxRows}));
    limits.set("resident_row_budget", sv::Json(std::uint64_t{kResidentRowBudget}));
    limits.set("verify_round_rows", sv::Json(std::uint64_t{options.lane_speculation ? pair::serve_verify_rows(options.slots)
                                                                                  : pair::kVerifyRows}));

    auto request = sv::Json::object();
    auto sampling = sv::Json::object();
    sampling.set("default", sv::Json("greedy (exact)"));
    sampling.set("engine_samples", sv::Json(true));
    sampling.set("rule", sv::Json("temperature 0 selects the first maximum; temperature > 0 uses the shared sampler"));
    request.set("sampling", std::move(sampling));
    request.set("greedy_scores", sv::Json(options.pair.greedy_id_only ? "ids only" : "full scores"));
    request.set("prompt", sv::Json("chat template, or /v1/completions with a token-id prompt and return_token_ids"));

    auto serve_only = sv::Json::array();
    const auto lever = [&](const char* name, const char* reason) {
        auto l = sv::Json::object();
        l.set("lever", sv::Json(name));
        l.set("reason", sv::Json(reason));
        serve_only.push(std::move(l));
    };
    lever("bind/port/api_key", "strix-serve shell options (before --): listener and authentication only, no effect on tokens");
    if (options.world == 1U) {
        lever("http_slots", "shared CohortSession on one resident rank with independent KV histories and grouped forward rounds");
        lever("prefix_cache", "the shared lane home can retain aligned prompt and reply inputs in their resident slots");
        lever("schedule", options.lane_speculation ? "shared cost policy for drafts on every live slot" :
              "pair::cohort_config: model draft on slot zero with the same draft limit as the native rank");
        if (options.draft_lanes)
            lever("draft_lanes", "the DSpark proposals of a round's lanes in shared drafter passes (same ids per lane)");
    } else {
        lever("http_slots", options.pair_decode_batch ? "shared CohortSession over packed pair decode rounds"
            : "shared CohortSession over resident pair lanes, one physical decode row per pass");
        if (prefix_cache_status(options).active)
            lever("prefix_cache", "both ranks keep each lane's rows; a request that shares an aligned prefix with the lane's "
                                  "last prompt and reply resumes there on both ranks (CohortOp::resume) and prefills the suffix");
        else
            lever("per-request reset", "attention caches restart at position 0 for every request; nothing is carried between requests");
        lever("schedule", options.lane_speculation ? "negotiated grouped verify with independent prefixes" :
              "pair::cohort_config: whole prompt in one pipeline call and the same draft limit as the native rank");
        if (options.draft_lanes)
            lever("draft_lanes", "one propose_round message and shared drafter passes on rank 1 (same ids per lane)");
    }

    auto out = sv::Json::object();
    out.set("family", sv::Json(kFamily));
    out.set("lane_speculation", sv::Json(options.lane_speculation));
    out.set("draft_lanes", sv::Json(options.draft_lanes));
    out.set("product_profile", sv::parse_json(pair::profile_json(options.pair)));
    out.set("kv", sv::parse_json(options.kv.json()));
    out.set("values", std::move(values));
    out.set("limits", std::move(limits));
    out.set("request", std::move(request));
    out.set("serve_only", std::move(serve_only));
#ifdef STRIX_ERNIE_SERVE_HIP
    out.set("device", sv::Json("hip (host inspection)"));
#else
    out.set("device", sv::Json("host inspection only"));
#endif
    return out;
}

void bind_api(sv::ApiConfig& config, const Options& options, std::shared_ptr<const sv::BpeTokenizer> tokenizer) {
    if (!tokenizer) throw std::invalid_argument("ERNIE: serving requires a tokenizer");
    sv::bind_ernie_chat(config, std::move(tokenizer));
    if (!options.model_id.empty()) config.model_id = options.model_id;
    config.default_max_tokens = options.max_tokens;
    config.strict_context_limit = true;
    config.capabilities_extra = [batch = options.pair_decode_batch, shape = options.pair_decode_shape,
                                 slots = options.slots, world = options.world,
                                 lane_spec = options.lane_speculation, draft_lanes = options.draft_lanes,
                                 kv = sv::parse_json(options.kv.json()),
                                 prefix_cache = prefix_cache_capability(options),
                                 rot_lut = rot_lut_status(options,
                                     ::strix::weight::rot_lut::family::pack_from_environment())](sv::Json& out) {
        out.set("prefix_cache", prefix_cache);
        out.set("rot_lut", rot_lut);
        out.set("pair_decode_batch", sv::Json(batch));
        out.set("pair_decode_shape", sv::Json(shape));
        out.set("kv", kv);
        if (lane_spec) {
            out.set("verify_round_rows", sv::Json(std::uint64_t{pair::serve_verify_rows(slots)}));
            out.set("draft_lanes", sv::Json(draft_lanes));
        }
        out.set("decode_batch_max_lanes", sv::Json(std::uint64_t{world == 1U || batch ? slots : 1U}));
    };
}

const char* usage() {
    return "ernie family options (strix-serve --model ernie-5.5-flash-preview --asset RANK_DIR -- OPTIONS):\n"
           "  --world 1|2               one node with the whole model, or the layer pair (default 2)\n"
           "  --prefix-cache on|off     aligned resident prompt and reply reuse (default on); --world 2: both ranks\n"
           "                            keep each lane's rows (match both ranks; the tensor layout keeps nothing)\n"
           "  --session-cache-mb N      bounded host RAM for named sessions, --world 1 (default 0)\n"
           "  --session-prompt FILE | --session-load DIR  run a named-session CLI test and exit\n"
           "  --session-save DIR       save the first turn of the session CLI\n"
           "  --session-suffix FILE    run a follow-up from raw u32 tokens\n"
           "  --session-output PATH    write the CLI follow-up IDs and digest\n"
           "  --session-control-output PATH  compare CLI follow-up against a cold run\n"
           "  --rank 0|1                rank 0 = HTTP leader (layers 0-21), rank 1 = follower (layers 22-42 + head)\n"
           "  --model DIR               this rank's checkpoint copy (set by --asset)\n"
           "  --tokenizer PATH          tokenizer.json (default MODEL/tokenizer.json; leader)\n"
           "  --port P                  pair link port for ERNIE_TRANSPORT=tcp (default 47731)\n"
           "  --ctx N                   positions per request = cache size of both ranks (default 16384, at most 1048576)\n"
           "  --max-tokens N            default reply cap (default 64)\n"
           "  --prompt-u32 FILE         run one greedy request using this server's route and exit\n"
           "  --slots N                 resident pair lanes (1..8; auto keeps the 8 x 16K row budget: 8 through\n"
           "                            16K, 4 at 32K, 2 at 64K, else 1; tensor layout 1); match both ranks\n"
           "  STRIX_ERNIE_LANE_SPEC=1   up to 32 slots with grouped verification on one node or both ranks\n"
           "  STRIX_ERNIE_DSPARK_LANES=0  one DSpark pass per drafting lane (default: the lanes of a round share\n"
           "                            the drafter passes; match both ranks)\n"
           "  --pair-decode-batch on|off  pack decode rows into one forward per rank, match both ranks (default on\n"
           "                            with --world 2 and two or more slots; off = one row per pass)\n"
           "  --pair-decode-shape grouped|rotated|auto  rank 0 with packed rounds: one round (default), two cohorts\n"
           "                            per step, or chosen from measured stage times\n"
           "  --pair-layout layer-cut|tensor|auto  --world 2: the 22/21 layer pair (default), or both ranks on all\n"
           "                            layers of one lane (tensor: --slots 1, match both ranks; --tp / --layer-cut\n"
           "                            are accepted). auto = tensor with one lane and TP-compatible options\n"
           "  --profile exact|fast|turbo fast is the default\n"
           "  --kv native|bf16         use the native BF16 KV cache\n"
           "  --prefill-window ROWS     fixed width fallback, 2048 by default\n"
           "  --draft MODE              auto (default), lookup, dspark or off; greedy requests only (also --no-mtp or STRIX_MTP=0)\n"
           "  --draft-depth N           maximum draft tokens (0 disables drafting; default 7)\n"
           "  --greedy-id-only 0|1      send IDs alone for plain greedy requests (default 1, 0 = full score rows)\n"
           "  --compact-head 0|1        read resident greedy picks and only the requested score rows (default 0)\n"
           "  --hca-group-sweep 0|1     group independent HCA output projections on the exact sweep (default 0)\n"
           "  --decoded-tile 0|1        shared projection tiles, grouped MXFP4 experts and the flash attend on prompt\n"
           "                            windows; FAST/TURBO only, default 0 until its timing receipt is registered\n"
           "  --prompt-e4m3-f16 0|1     E4M3 projection tiles on prompt windows; FAST/TURBO only, default 0\n"
           "  --index-bf16 0|1          BF16 tensor scores of the sparse index under --decoded-tile; FAST/TURBO only,\n"
           "                            default 0. --allow-pending runs all three as one benchmark arm\n"
           "  --expert-grouping 0|1    group MXFP4 experts when the decoded tile is eligible (default 1)\n"
           "  --expert-pack FILE        checked SP2 sidecar under TURBO\n"
           "  --model-id NAME           model id reported by the API\n"
           "  --print-effective-config  print the effective values and the limits, then exit\n"
           "Start both ranks together; transport: ERNIE_TRANSPORT=usb4auto|tcp (ERNIE_PEER on rank 1 for tcp).\n";
}

void install_session_service(sv::ServiceFactories& factories) {
#ifdef STRIX_ERNIE_SERVE_HIP
    install_session_service(factories, load_hip_service);
#else
    install_session_service(factories, {});
#endif
}

void install_session_service(sv::ServiceFactories& factories, SessionAssetLoader loader) {
    sv::ServiceFactory f;
    f.asset_option = "--model";
    f.validate = [](const sv::ServiceSelection& s) {
        auto p = std::make_shared<Prepared>();
        p->options = parse_options(s.arguments);
        s.preparation = std::move(p);
    };
    f.early_exit = [](const sv::ServiceSelection& s, std::ostream& out) -> std::optional<int> {
        const auto& p = prepared(s);
        if (p.options.help) { out << usage(); return 0; }
        if (p.options.print_effective_config) { out << effective_config(p.options).dump() << '\n'; return 0; }
        return std::nullopt;
    };
    f.inspect = [](const sv::ServiceSelection& s, std::ostream& out) {
        out << s.model.id << '\t' << s.model.name << '\t' << s.model.description << '\n'
            << effective_config(prepared(s).options).dump() << '\n';
    };
    f.create = [loader = std::move(loader)](const sv::ServiceSelection& s) -> std::unique_ptr<sv::SessionService> {
        const auto& p = prepared(s);
        pair::resolve_settings(p.options.pair);
        if (!loader) throw std::runtime_error("ernie device binding requires a build with the ERNIE HIP rank");
        session::kv_precision::emit_receipt(p.options.kv);
        if (const auto notice = prefix_cache_notice(p.options); !notice.empty()) std::cerr << notice << '\n';
        auto assets = loader(p.options, s.sampler_options);
        if (p.options.pair.rank == 1U) {
            if (!assets.follow) throw std::logic_error("incomplete ERNIE follower assets");
            return std::make_unique<FollowerService>(std::move(assets));
        }
        if (!assets.leader.backend || !assets.leader.tokenizer) throw std::logic_error("incomplete ERNIE serve assets");
        assets.leader.greedy_id_only = p.options.pair.greedy_id_only;
        return std::make_unique<LeaderService>(p.options, std::move(assets.leader));
    };
    factories.install(kFamily, std::move(f));
}

}  // namespace strix::ernie::serve_engine
