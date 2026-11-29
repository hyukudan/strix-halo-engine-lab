#include "ernie/serve/session_service.hpp"

#include "strix/serve/serial_session_owner.hpp"

#include <charconv>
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

// A follower never generates: its queue owner exists only because the shell's runtime needs one.
class FollowerEngine final : public sv::GenerationEngine {
public:
    sv::GenerationStats generate(sv::GenerationJob&) override { throw std::logic_error("ernie follower does not generate"); }
    std::uint64_t context_tokens() const override { return pair::kContextLimit; }
};

class LeaderService final : public sv::SessionService {
    SessionAssets assets_;
    sv::GenerationQueue queue_;
    sv::SerialSessionOwner owner_;
    sv::ApiService api_;

    static sv::ApiConfig api_config(const Options& options, const SessionAssets& assets, const sv::SessionRuntime& runtime) {
        sv::ApiConfig config;
        bind_api(config, options, assets.tokenizer, runtime);
        return config;
    }
public:
    LeaderService(const Options& options, SessionAssets assets)
        : assets_(std::move(assets)), owner_(queue_, *assets_.engine),
          api_(api_config(options, assets_, owner_.runtime()), assets_.tokenizer, queue_, assets_.engine->context_tokens(),
               assets_.engine->supports_sampling()) {}
    sv::SessionRuntime& runtime() override { return owner_.runtime(); }
    void handle(const sv::HttpRequest& r, sv::HttpResponseWriter& w) override { api_.handle(r, w); }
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

Options parse_options(std::span<const std::string> args) {
    Options o;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (pair::take_pair_option(args, i, o.pair)) continue;
        const auto& a = args[i];
        const auto value = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw std::invalid_argument(a + " needs a value");
            return args[++i];
        };
        if (a == "--tokenizer") o.tokenizer = value();
        else if (a == "--max-tokens") {
            const auto& text = value();
            std::uint32_t n = 0;
            const auto* end = text.data() + text.size();
            const auto [ptr, ec] = std::from_chars(text.data(), end, n);
            if (text.empty() || ec != std::errc{} || ptr != end || n == 0U)
                throw std::invalid_argument("--max-tokens needs a positive integer, got '" + text + "'");
            o.max_tokens = n;
            o.max_tokens_given = true;
        } else if (a == "--model-id") {
            o.model_id = value();
            if (o.model_id.empty()) throw std::invalid_argument("--model-id must not be empty");
        } else if (a == "--print-effective-config") o.print_effective_config = true;
        else if (a == "--help" || a == "-h") o.help = true;
        else throw std::invalid_argument("unknown ernie option: " + a + " (see --help)");
    }
    return o;
}

std::string tokenizer_path(const Options& options) {
    if (!options.tokenizer.empty()) return options.tokenizer;
    return options.pair.model + "/tokenizer.json";
}

sv::Json effective_config(const Options& options) {
    auto values = sv::Json::object();
    values.set("rank", entry(options.pair.rank > 1U ? sv::Json() : sv::Json(std::uint64_t{options.pair.rank}),
                             options.pair.rank > 1U ? "unset" : "cli"));
    values.set("model", entry(options.pair.model.empty() ? sv::Json() : sv::Json(options.pair.model),
                              options.pair.model.empty() ? "unset" : "cli"));
    values.set("port", entry(sv::Json(std::uint64_t{options.pair.port}), options.pair.port == pair::kDefaultPort ? "builtin" : "cli"));
    values.set("ctx", entry(sv::Json(std::uint64_t{options.pair.context}), options.pair.context_given ? "cli" : "builtin"));
    values.set("prefill_window", entry(sv::Json(std::uint64_t{options.pair.window}),
                                       options.pair.window == pair::kDefaultWindow ? "builtin" : "cli"));
    values.set("draft", entry(sv::Json(options.pair.draft),
                              options.pair.draft_given ? "cli" : "model"));
    values.set("max_tokens", entry(sv::Json(std::uint64_t{options.max_tokens}), options.max_tokens_given ? "cli" : "builtin"));
    values.set("tokenizer", entry(sv::Json(tokenizer_path(options)), options.tokenizer.empty() ? "model dir" : "cli"));

    auto limits = sv::Json::object();
    limits.set("context_positions", sv::Json(std::uint64_t{options.pair.context}));
    limits.set("reason", sv::Json("--ctx (default " + std::to_string(pair::kContextLimit) + ", model maximum " +
                                  std::to_string(pair::kContextMax) + "): both ranks size their attention caches by it at "
                                  "load; a prompt of this many tokens or more is refused as context"));
    limits.set("rows_per_window", sv::Json(std::uint64_t{pair::kMaxRows}));

    auto request = sv::Json::object();
    auto sampling = sv::Json::object();
    sampling.set("default", sv::Json("greedy (exact)"));
    sampling.set("engine_samples", sv::Json(true));
    sampling.set("rule", sv::Json("temperature 0 is the follower id (first maximum); temperature > 0 returns the vocabulary row "
                                  "to the lead, which samples it with the shared sampler (strix/serve/job_sampling.hpp)"));
    request.set("sampling", std::move(sampling));
    request.set("prompt", sv::Json("chat template, or /v1/completions with a token-id prompt and return_token_ids"));

    auto serve_only = sv::Json::array();
    const auto lever = [&](const char* name, const char* reason) {
        auto l = sv::Json::object();
        l.set("lever", sv::Json(name));
        l.set("reason", sv::Json(reason));
        serve_only.push(std::move(l));
    };
    lever("bind/port/api_key", "strix-serve shell options (before --): listener and authentication only, no effect on tokens");
    lever("http_slots", "one shared session owner serializes generation requests (one resident rank pair)");
    lever("per-request reset", "attention caches restart at position 0 for every request; nothing is carried between requests");

    auto out = sv::Json::object();
    out.set("family", sv::Json(kFamily));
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

void bind_api(sv::ApiConfig& config, const Options& options, std::shared_ptr<const sv::BpeTokenizer> tokenizer,
              const sv::SessionRuntime& runtime) {
    if (!tokenizer) throw std::invalid_argument("ERNIE: serving requires a tokenizer");
    runtime.configure_api(config);
    sv::bind_ernie_chat(config, std::move(tokenizer));
    if (!options.model_id.empty()) config.model_id = options.model_id;
    config.default_max_tokens = options.max_tokens;
    config.status_slots = 1;
    config.strict_context_limit = true;
}

const char* usage() {
    return "ernie family options (strix-serve --model ernie-5.5-flash-preview --asset RANK_DIR -- OPTIONS):\n"
           "  --rank 0|1                rank 0 = HTTP leader (layers 0-21), rank 1 = follower (layers 22-42 + head)\n"
           "  --model DIR               this rank's checkpoint copy (set by --asset)\n"
           "  --tokenizer PATH          tokenizer.json (default MODEL/tokenizer.json; leader)\n"
           "  --port P                  pair link port for ERNIE_TRANSPORT=tcp (default 47731)\n"
           "  --ctx N                   positions per request = cache size of both ranks (default 16384, at most 1048576)\n"
           "  --max-tokens N            default reply cap (default 64)\n"
           "  --draft MODE              auto (default), lookup, dspark or off; greedy requests only\n"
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
        auto assets = loader(p.options, s.sampler_options);
        if (p.options.pair.rank == 1U) {
            if (!assets.follow) throw std::logic_error("incomplete ERNIE follower assets");
            return std::make_unique<FollowerService>(std::move(assets));
        }
        if (!assets.engine || !assets.tokenizer) throw std::logic_error("incomplete ERNIE serve assets");
        return std::make_unique<LeaderService>(p.options, std::move(assets));
    };
    factories.install(kFamily, std::move(f));
}

}  // namespace strix::ernie::serve_engine
