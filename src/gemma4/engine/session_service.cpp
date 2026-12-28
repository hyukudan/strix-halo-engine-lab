#include "session_service.hpp"
#include "runtime.hpp"
#include "cohort_decoder.hpp"
#include "gemma4/model/description.hpp"
#ifdef STRIX_G4_COHORT_SERVICE
#include "gemma4/engine/cohort_service.hpp"
#endif
#include "strix/env_flags.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/model_sampling.hpp"
#include "strix/serve/model_service.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/request_fields.hpp"
#include <iostream>
#include <ostream>
#include <cstdio>
#include <string>
#include <vector>

namespace strix::gemma4::engine {
namespace {
struct Prepared {
    ServePreparation value;
    bool explicit_route = false;
    bool cohort = false;
#ifdef STRIX_G4_COHORT_SERVICE
    std::string prompt_u32;
#endif
    void inspect(const SessionAssets& assets,std::ostream& out) const {
        const auto slots=cohort ? value.deployment_slots : serve_slots(value.deployment_slots,*assets.backend,bool(assets.drafts));
        auto config=effective_config(*assets.backend,value.options.request,bool(assets.drafts),slots);
        config.set("serve_route",cohort ? "cohort" : assets.backend->uses_packed_serve() ? "packed" : "coordinator");
        out<<config.dump()<<'\n';
    }
};
constexpr strix::serve::ModelServiceBinding<Prepared> binding{"Gemma4", {}};
class Service final : public strix::serve::SessionService {
    SessionAssets assets_;
    ServePreparation settings_;
    Api api_;
public:
    Service(const ServePreparation& p,SessionAssets assets)
        :assets_(std::move(assets)),settings_(p),api_(*assets_.backend,assets_.tokenizer,assets_.drafts,p.options.request.dflash,
            "nemotron-bolt-e4b",p.options.request,
            router_deployment(p.deployment,*assets_.backend,p.options.request,bool(assets_.drafts),strix::profile::name(p.options.profile.name)),
            Api::Owner::external,{},p.deployment_slots) {}
    strix::serve::SessionRuntime& runtime() override {return api_.runtime();}
    void configure_listener(strix::serve::HttpServerConfig& config) const override {
        if(settings_.bind_given)config.bind_address=settings_.options.bind;
        if(settings_.port_given)config.port=settings_.options.port;
    }
    void handle(const strix::serve::HttpRequest& r,strix::serve::HttpResponseWriter& w) override {api_.handle(r,w);}
};
// Opt-in route: the same backend and drafter served by the shared multi-request decoder
// (serve::CohortDecoder) through serve::FixedKvCohort and serve::CohortSession. Each lane runs its solo rows
// (cohort_decoder.hpp). Served here: chat / completions, greedy and sampled requests, the engine drafter with the
// shared draft multipliers around it (burst gear, paged lookup: multipliers.hpp), stop ids, cancellation, up to
// Gemma4CohortDecoder::kPassRows lanes, the prompt prefix cache (STRIX_G4_SERVE_PREFIX, the Coordinator route's
// switch; retained where prefill rows equal decode rows) and phase-program co-forward (STRIX_SERVE_CO_FORWARD=1,
// FAST / TURBO). Not served on this route (refused or absent; the default route keeps them): the thinking_budget
// continuation, the complete-turn cache, input continuation and the features route.
struct CohortChat final : strix::serve::GenerationContext {
    DraftMode mode = DraftMode::automatic;
    std::vector<std::uint32_t> stops;
    bool starts_in_reasoning = false;
    bool skeleton_safe() const noexcept override { return true; }
};
struct CohortParts {
    std::unique_ptr<Gemma4Cohort> backend;
    strix::serve::CohortConfig config;
    const Gemma4CohortDecoder* decoder = nullptr;  // owned by backend
};
CohortParts cohort_parts(Backend& backend,DraftFactory drafts,std::size_t slots,std::uint32_t draft_k) {
    auto decoder=std::make_unique<Gemma4CohortDecoder>(backend,std::move(drafts),draft_k);
    const auto prefix=serve_prefix_policy();
    decoder->set_prefix_policy({prefix.enabled,prefix.max_entries,prefix.max_bytes});
    const auto* adapter=decoder.get();
    auto config=cohort_config(backend,*decoder);
    const auto lanes=std::uint32_t(slots);
    // One native frame per forward; a round of up to kPassRows rows (lanes and their draft rows) spans several frames.
    return {std::make_unique<Gemma4Cohort>(std::move(decoder),backend.config().max_positions,
        Gemma4CohortDecoder::kFrameRows,lanes,Gemma4Cohort::PrefillPolicy{},Gemma4CohortDecoder::kPassRows),std::move(config),adapter};
}
class CohortService final : public strix::serve::SessionService {
    using Json = strix::serve::Json;
    SessionAssets assets_;
    ServePreparation settings_;
    gemma4::serve::Adapter adapter_;
    std::string model_="nemotron-bolt-e4b";
    strix::serve::GenerationQueue queue_;
    CohortParts parts_;
    strix::serve::CohortSession cohort_;
    strix::serve::ApiService api_;
    static std::shared_ptr<CohortChat> chat(const strix::serve::GenerationJob& job) {
        auto t=std::dynamic_pointer_cast<CohortChat>(job.family_context);
        if(!t)throw std::invalid_argument("Gemma4 cohort route requires its request context");
        return t;
    }
    static strix::serve::CohortSessionHooks hooks(const Backend& backend) {
        strix::serve::CohortSessionHooks h;
        h.validate=[](const strix::serve::GenerationJob& job) {
            const auto context=chat(job);
            if(job.prompt.size()<2U || job.stop_tokens!=context->stops)
                throw std::invalid_argument("Gemma4 cohort prompt or stops differ from admission");
        };
        h.prepare=[](const strix::serve::GenerationJob& job,strix::serve::CohortRequest& request) {
            // The one-row transform owner selects after reading the logits. Never
            // prime or publish a draft context from the untransformed winner.
            const bool transformed=job.constraint && job.constraint->transform.active();
            request.traits=cohort_traits(job.prompt,job.max_tokens,job.sampling.temperature>0,
                                         transformed ? DraftMode::off : chat(job)->mode);
        };
        const auto identity=backend.identity();
        if (const auto* form=identity.find("decode_attention")) {
            h.annotate=[value=form->dump()](const strix::serve::GenerationJob&,const strix::serve::CohortResult&,
                                            strix::serve::GenerationStats& stats) {
                stats.engine_extra.emplace_back("decode_attention",value);
            };
        }
        return h;
    }
    strix::serve::ApiConfig api_config() {
        using namespace strix::serve;
        const auto& defaults=settings_.options.request;
        ApiConfig c;
        cohort_.configure_api(c);
        c.deployment=router_deployment(settings_.deployment,*assets_.backend,defaults,bool(assets_.drafts),
                                       strix::profile::name(settings_.options.profile.name));
        c.model_id=model_;c.default_thinking=false;
        c.reasoning_end_marker="<channel|>";
        c.chat_extension_fields={"dflash","chat_template_kwargs","enable_thinking","preserve_thinking","conversational_mode"};
        c.default_max_tokens=std::uint32_t(defaults.max_tokens);
        configure_serial_sampling(c,defaults.sampling.policy(),defaults.sampling.explicit_temperature);
        c.minimum_prompt_tokens=2;
        c.strict_request_json=true;
        c.request_timings=true;c.strict_context_limit=true;c.chat_id_prefix="chatcmpl-g4-";
        c.tool_call_marker="<|tool_call>";
        c.stop_tokens=adapter_.stop_ids();
        const auto cohort_extra=c.capabilities_extra;
        c.capabilities_extra=[cohort_extra,this](Json& out) {
            if(cohort_extra)cohort_extra(out);
            out.set("identity",*effective_config(*assets_.backend,settings_.options.request,bool(assets_.drafts)).find("decode_identity"));
            out.set("serve_route",Json("cohort"));
            const auto identity=assets_.backend->identity();
            if(const auto* form=identity.find("decode_attention")) out.set("decode_attention",*form);
            out.set("draft_window_max",std::uint64_t(parts_.config.max_draft));
            out.set("draft_multi_lane",parts_.config.lane_speculation.batch_verify);
            out.set("pass_rows",std::uint64_t(Gemma4CohortDecoder::kPassRows));
            out.set("frame_rows",std::uint64_t(Gemma4CohortDecoder::kFrameRows));
            const auto& policy=parts_.decoder->prefix_policy();
            // effective: states are retained only where prefill rows equal decode rows (cohort_decoder.hpp).
            out.set("prefix_cache",Json(Json::Object{{"requested",policy.enabled},
                {"effective",policy.enabled && policy.max_bytes != 0U && policy.max_entries != 0U &&
                    assets_.backend->prefill_matches_decode()},
                {"max_bytes",policy.max_bytes},{"max_entries",std::uint64_t(policy.max_entries)}}));
        };
        c.validate_request=[this](const HttpRequest&,const Json& body) {
            if(const auto* m=body.find("model"); m && m->is_string() && m->as_string()!=model_)
                throw RequestFieldError("model","unknown model");
            if(body.find("thinking_budget"))
                throw RequestFieldError("thinking_budget","thinking_budget is not served by the cohort route");
            if(const auto* d=body.find("dflash")) {
                if(!d->is_string() || (d->as_string()!="off" && d->as_string()!="auto" && d->as_string()!="on"))
                    throw RequestFieldError("dflash","the cohort route serves dflash off, auto or on");
            }
        };
        c.prepare_chat=[this](const Json& body) {
            Json family=Json::object();
            for(const auto* name:{"messages","tools","tool_choice","enable_thinking","preserve_thinking",
                "conversational_mode","chat_template_kwargs","dflash","max_tokens","max_completion_tokens"})
                if(const auto* v=body.find(name))family.set(name,*v);
            const auto request=parse_chat_request(family,settings_.options.request.dflash,settings_.options.request);
            const auto prepared=adapter_.prepare(request.input);
            auto t=std::make_shared<CohortChat>();t->mode=request.generation.dflash;t->stops=prepared.stop_ids;
            t->starts_in_reasoning=prepared.starts_in_reasoning;
            ApiChatPrompt out;out.tokens=prepared.ids;out.thinking=prepared.starts_in_reasoning;
            out.tools=request.input.tools;out.context=t;return out;
        };
        c.prepare_job=[this](const HttpRequest&,const Json& body,GenerationJob& job) {
            auto t=std::dynamic_pointer_cast<CohortChat>(job.family_context);
            if(!t) {
                t=std::make_shared<CohortChat>();t->mode=settings_.options.request.dflash;t->stops=adapter_.stop_ids();
                if(const auto* d=body.find("dflash"))t->mode=d->as_string()=="off"?DraftMode::off:
                    d->as_string()=="on"?DraftMode::on:DraftMode::automatic;
            }
            if(t->mode==DraftMode::on && (!parts_.config.max_draft || !dflash::enabled_from_environment()))
                throw RequestFieldError("dflash","DFlash on requires a drafter. Set dflash to off or auto.");
            job.stop_tokens=t->stops;job.family_context=t;
            job.output=adapter_.incremental_output(t->starts_in_reasoning);
            job.output->skeleton_safe=!body.find("tools") && !body.find("tool_choice");
        };
        return c;
    }
public:
    CohortService(const ServePreparation& p,SessionAssets assets)
        :assets_(std::move(assets)),settings_(p),adapter_(assets_.tokenizer),
         parts_(cohort_parts(*assets_.backend,assets_.drafts,p.deployment_slots,p.options.request.draft_k)),
         cohort_(queue_,*parts_.backend,parts_.config,hooks(*assets_.backend)),
         api_(api_config(),strix::serve::ApiTokenizerBinding(gemma4::serve::api_tokenizer(assets_.tokenizer)),queue_,
              parts_.backend->max_positions(),parts_.backend->supports_final_logits()) {
        // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt rides the step where the lanes verify.
        const auto phase=strix::serve::co_forward_phase_program(p.options.profile.name,{});
        parts_.backend->set_phase_program(phase);
        strix::serve::print_co_forward_receipt(stderr,"gemma4",phase,parts_.backend->forward_prompt_rows().phase_programs);
        std::cerr<<"strix-gemma4-serve: cohort route, "<<parts_.backend->lanes()<<" lanes\n";
    }
    strix::serve::SessionRuntime& runtime() override {return cohort_.runtime();}
    void configure_listener(strix::serve::HttpServerConfig& config) const override {
        if(settings_.bind_given)config.bind_address=settings_.options.bind;
        if(settings_.port_given)config.port=settings_.options.port;
    }
    void handle(const strix::serve::HttpRequest& r,strix::serve::HttpResponseWriter& w) override {api_.handle(r,w);}
};
}
void install_session_service(strix::serve::ServiceFactories& factories) { install_session_service(factories,{}); }
void install_session_service(strix::serve::ServiceFactories& factories,SessionAssetLoader loader) {
    if(!loader)loader=[](const Options& options){auto assets=std::make_shared<Runtime>(options);
        return SessionAssets{assets,assets->backend.get(),assets->tokenizer,assets->drafts};};
    auto f = binding.factory([](const strix::serve::ServiceSelection& s, Prepared& p) {
        (void)validate_model_description(s.description);
        std::vector<std::string> args{"strix-serve"};
        for (std::size_t i = 0; i < s.arguments.size(); ++i) {
            const auto& arg = s.arguments[i];
#ifdef STRIX_G4_COHORT_SERVICE
            if (arg == "--serve-route" || arg == "--prompt-u32") {
                if (++i == s.arguments.size() || s.arguments[i].empty())
                    throw std::invalid_argument(arg + " needs a value");
                const auto& val = s.arguments[i];
                if (arg == "--prompt-u32") p.prompt_u32 = val;
                else {
                    if (val != "cohort" && val != "coordinator")
                        throw std::invalid_argument("--serve-route needs coordinator or cohort");
                    p.explicit_route = true;
                    p.cohort = val == "cohort";
                }
                continue;
            }
#endif
            args.push_back(arg);
        }
        std::vector<char*> argv;
        for(auto& arg:args)argv.push_back(arg.data());
        if (!p.explicit_route) p.cohort=strix::env_flag_default_off("STRIX_G4_SERVE_COHORT");
        p.value=prepare_serve(int(argv.size()),argv.data(),p.cohort);
#ifdef STRIX_G4_COHORT_SERVICE
        if (p.value.options.help)
            p.value.output += "strix-serve: --serve-route coordinator|cohort (default coordinator)\n"
                "  cohort accepts --dflash on|auto with fixed decode attention, or --dflash off for plain completions\n"
                "  --prompt-u32 FILE runs one greedy request with --serve-route cohort --dflash off\n";
        if (!p.prompt_u32.empty() && (!p.cohort || p.value.options.request.dflash != DraftMode::off))
            throw std::invalid_argument("--prompt-u32 requires --serve-route cohort --dflash off");
#endif
        if(!p.value.options.help && !p.value.exit_code && !p.value.options.inspect && p.value.options.tokenizer.empty())
            throw std::invalid_argument("serve requires --tokenizer");
    });
    f.early_exit=[loader](const strix::serve::ServiceSelection& s,std::ostream& out)->std::optional<int> {
        const auto& p=binding.prepared(s).value;
        if(p.exit_code){out<<p.output;return p.exit_code;}
        if(p.options.inspect){binding.prepared(s).inspect(loader(p.options),out);return 0;}
        return std::nullopt;
    };
    f.inspect=[loader](const strix::serve::ServiceSelection& s,std::ostream& out) {
        const auto& p = binding.prepared(s).value;
        auto options=p.options;options.inspect=true;
        binding.prepared(s).inspect(loader(options),out);
    };
    f.create=[loader](const strix::serve::ServiceSelection& s) -> std::unique_ptr<strix::serve::SessionService> {
        const auto& family = binding.prepared(s);
        const auto& p = family.value;
        auto assets=loader(p.options);
        if(!assets.owner || !assets.backend || !assets.tokenizer)throw std::invalid_argument("incomplete Gemma4 service assets");
        if (family.cohort) {
#ifdef STRIX_G4_COHORT_SERVICE
            if (!family.prompt_u32.empty())
                return make_cohort_service(p, std::move(assets), family.prompt_u32);
#endif
            return std::make_unique<CohortService>(p, std::move(assets));
        }
        return std::make_unique<Service>(p,std::move(assets));};
    factories.install("gemma4",std::move(f));
}
} // namespace strix::gemma4::engine
